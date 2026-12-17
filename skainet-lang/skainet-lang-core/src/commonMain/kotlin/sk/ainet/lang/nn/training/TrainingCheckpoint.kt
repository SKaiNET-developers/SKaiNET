package sk.ainet.lang.nn.training

import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.optim.ChangedSetting
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.OptimizerState
import sk.ainet.lang.nn.optim.STEP_COUNT
import sk.ainet.lang.nn.optim.StatefulOptimizer
import sk.ainet.lang.nn.topology.DeclaredParameterData
import sk.ainet.lang.nn.topology.ModelTensors
import sk.ainet.lang.nn.topology.ModuleBuffer
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.isDeclaredOnly
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.snapshot
import sk.ainet.lang.types.DType

/** What a [TrainingCheckpoint] holds. */
public enum class CheckpointContent {
    /** Everything a run needs to continue: parameters, buffers and the state of the optimizer. */
    TRAINING,

    /** Parameters and buffers. Enough to use the model, not enough to continue its training unchanged. */
    WEIGHTS,
}

/**
 * A training run at the end of an epoch, as data (SKEEP-011). [checkpoint] takes one, [restore] puts it back.
 *
 * Tensors are keyed by their place in the model, for example `model.conv1.weight`. A default layer name contains
 * the layer's position, so a checkpoint fits only a model built by the same code; layers with an explicit `id`
 * keep their key when other layers are added.
 *
 * Not included: the architecture, which is the code that builds the model, and the state of random generators. A
 * model with dropout continues correctly but not identically.
 *
 * @property epoch the last finished epoch; 0 before the first one
 * @property parameters every parameter of the model, frozen ones included
 * @property buffers the tensors layers keep without training them, such as a running mean. A buffer that has no
 *   value yet is left out.
 * @property optimizer the state of the optimizer, or `null` for [CheckpointContent.WEIGHTS]
 * @property metadata whatever the program wants to keep with it
 */
public class TrainingCheckpoint(
    public val epoch: Int,
    public val parameters: Map<TensorId, Tensor<*, *>>,
    public val buffers: Map<TensorId, Tensor<*, *>>,
    public val optimizer: OptimizerState?,
    public val metadata: Map<String, String> = emptyMap(),
) {
    init {
        require(epoch >= 0) { "epoch must not be negative, found $epoch" }
    }
}

/**
 * What [restore] did.
 *
 * @property epoch the last finished epoch. Continue with `firstEpoch = epoch + 1`.
 * @property optimizerRestored `false` when the checkpoint had weights only
 * @property changedSettings the optimizer settings that differ from the saved run. The ones in the code apply.
 */
public class RestoreReport(
    public val epoch: Int,
    public val optimizerRestored: Boolean,
    public val changedSettings: List<ChangedSetting>,
)

/**
 * A copy of this run after [epoch], which later training does not change.
 *
 * Nothing calls this on its own, because it has a price: the copy is as large as the weights and, with
 * [CheckpointContent.TRAINING], the optimizer's tensors. With Adam that is about three times the weights.
 * Quantized weights are shared and not copied, since training never changes them.
 *
 * ```kotlin
 * val saved = run.checkpoint(epoch = 10)
 * // ... more training ...
 * run.restore(saved)
 * ```
 *
 * @param epoch the last finished epoch
 * @throws IllegalArgumentException if two tensors of the model have the same id, if the optimizer has a parameter
 *   that is not in the model, or if [include] asks for the state of an optimizer that is not a [StatefulOptimizer]
 */
public fun <T : DType, V> TrainingRunner<T, V>.checkpoint(
    epoch: Int,
    include: CheckpointContent = CheckpointContent.TRAINING,
    metadata: Map<String, String> = emptyMap(),
): TrainingCheckpoint {
    val tensors = ModelTensors.of(model, MODEL_ROOT)
    val state = when (include) {
        CheckpointContent.WEIGHTS -> null
        CheckpointContent.TRAINING -> {
            val stateful = requireNotNull(optimizer as? StatefulOptimizer) {
                "${noState(optimizer)}. Use CheckpointContent.WEIGHTS to save the model without it."
            }
            stateful.exportState(tensors::idOf).snapshot()
        }
    }
    return tensors.toCheckpoint(epoch, state, metadata)
}

/**
 * A copy of the weights and buffers of this model, as [CheckpointContent.WEIGHTS] of a run. For a model that is
 * finished, or that has no [TrainingRunner].
 *
 * @param epoch the last finished epoch, if it matters
 * @throws IllegalArgumentException if two tensors of the model have the same id
 */
public fun <T : DType, V> Module<T, V>.checkpoint(
    epoch: Int = 0,
    metadata: Map<String, String> = emptyMap(),
): TrainingCheckpoint = ModelTensors.of(this, MODEL_ROOT).toCheckpoint(epoch, optimizer = null, metadata)

private fun ModelTensors.toCheckpoint(epoch: Int, optimizer: OptimizerState?, metadata: Map<String, String>): TrainingCheckpoint {
    val values = LinkedHashMap<TensorId, Tensor<*, *>>()
    for ((id, buffer) in buffers) buffer.value?.let { values[id] = it.snapshot() }
    return TrainingCheckpoint(
        epoch = epoch,
        parameters = parameters.mapValues { (_, parameter) -> parameter.value.snapshot() },
        buffers = values,
        optimizer = optimizer,
        metadata = metadata.toMap(),
    )
}

/**
 * Puts the model and the optimizer back to [checkpoint], learning rate included. The tensors are copied, so the
 * same checkpoint can be restored again after more training.
 *
 * Everything is checked first: missing and unexpected tensors, shapes, dtypes and the kind of optimizer. Nothing
 * is converted. A buffer the checkpoint does not have is emptied, as in a new layer.
 *
 * A checkpoint with weights only resets the optimizer: its averages are dropped and its step count starts at 0,
 * while the learning rate stays. An optimizer that is not a [StatefulOptimizer] cannot be reset and keeps what it
 * has.
 *
 * @return what was restored, and the optimizer settings that differ from the saved run
 * @throws IllegalArgumentException if [checkpoint] does not fit. The message lists every problem, and the model
 *   and the optimizer are as before.
 */
public fun <T : DType, V> TrainingRunner<T, V>.restore(checkpoint: TrainingCheckpoint): RestoreReport {
    val tensors = ModelTensors.of(model, MODEL_ROOT)
    val problems = ArrayList<String>()
    problems += parameterProblems(tensors.parameters, checkpoint.parameters)
    problems += bufferProblems(tensors.buffers, checkpoint.buffers)

    // The optimizer checks its own state and changes nothing when that fails. When it succeeds and the model does
    // not fit, it goes back to the state it had.
    val stateful = optimizer as? StatefulOptimizer
    val saved = checkpoint.optimizer
    var changed = emptyList<ChangedSetting>()
    if (saved != null && stateful == null) {
        problems += noState(optimizer)
    } else if (stateful != null) {
        try {
            val previous = stateful.exportState(tensors::idOf)
            changed = stateful.restoreState(saved?.snapshot() ?: previous.reset(), tensors::idOf)
            if (problems.isNotEmpty()) stateful.restoreState(previous, tensors::idOf)
        } catch (e: IllegalArgumentException) {
            problems += e.message.orEmpty().lines().joinToString("\n  ")
        }
    }
    requireFits(problems, checkpoint, "run")
    tensors.assign(checkpoint)
    return RestoreReport(checkpoint.epoch, optimizerRestored = saved != null, changedSettings = changed)
}

/**
 * Puts the weights and buffers of [checkpoint] into this model. The state of an optimizer in it is ignored, so a
 * checkpoint of a run can be used for inference.
 *
 * The same checks apply as for a run, and the tensors are copied.
 *
 * @throws IllegalArgumentException if [checkpoint] does not fit. The message lists every problem, and the model is
 *   as before.
 */
public fun <T : DType, V> Module<T, V>.restore(checkpoint: TrainingCheckpoint) {
    val tensors = ModelTensors.of(this, MODEL_ROOT)
    requireFits(
        parameterProblems(tensors.parameters, checkpoint.parameters) + bufferProblems(tensors.buffers, checkpoint.buffers),
        checkpoint,
        "model",
    )
    tensors.assign(checkpoint)
}

private fun requireFits(problems: List<String>, checkpoint: TrainingCheckpoint, target: String) {
    require(problems.isEmpty()) {
        problems.joinToString(separator = "\n", prefix = "The checkpoint of epoch ${checkpoint.epoch} does not fit this $target:\n") { "- $it" }
    }
}

private fun ModelTensors.assign(checkpoint: TrainingCheckpoint) {
    for ((id, parameter) in parameters) parameter.assign(checkpoint.parameters.getValue(id))
    for ((id, buffer) in buffers) buffer.assign(checkpoint.buffers[id])
}

/** The first segment of every id. It is fixed, so that the name of the root module does not matter. */
private const val MODEL_ROOT: String = "model"

private fun noState(optimizer: Optimizer): String =
    "The state of ${optimizer::class.simpleName} can't be saved or restored, because it is not a StatefulOptimizer"

private fun OptimizerState.snapshot(): OptimizerState =
    OptimizerState(type, values, slots.mapValues { (_, tensors) -> tensors.mapValues { it.value.snapshot() } }, settings)

/** This state before the first step, with the same learning rate. */
private fun OptimizerState.reset(): OptimizerState =
    OptimizerState(type, values.mapValues { (name, value) -> if (name == STEP_COUNT) 0.0 else value }, emptyMap(), settings)

private fun parameterProblems(
    expected: Map<TensorId, ModuleParameter<*, *>>,
    saved: Map<TensorId, Tensor<*, *>>,
): List<String> {
    val problems = ArrayList<String>()
    for ((id, parameter) in expected) {
        val tensor = saved[id]
        if (tensor == null) {
            problems += "$id is missing"
        } else {
            val current = parameter.value
            // A parameter that is only declared may not have its dtype yet.
            problems += tensorProblems(id, tensor, current.shape, current.takeUnless { parameter.isDeclaredOnly })
        }
    }
    (saved.keys - expected.keys).forEach { problems += "$it is not a parameter of the model" }
    return problems
}

private fun bufferProblems(expected: Map<TensorId, ModuleBuffer<*, *>>, saved: Map<TensorId, Tensor<*, *>>): List<String> {
    val problems = ArrayList<String>()
    for ((id, tensor) in saved) {
        val buffer = expected[id]
        if (buffer == null) {
            problems += "$id is not a buffer of the model"
        } else {
            problems += tensorProblems(id, tensor, buffer.shape, buffer.value)
        }
    }
    return problems
}

private fun tensorProblems(id: TensorId, saved: Tensor<*, *>, shape: Shape, current: Tensor<*, *>?): List<String> {
    val problems = ArrayList<String>()
    if (saved.shape != shape) problems += "$id has shape ${saved.shape}, the model has $shape"
    // Neither may a saved one, when the checkpoint is of a model that never ran.
    if (current != null && saved.data !is DeclaredParameterData<*, *> && saved.dtype != current.dtype) {
        problems += "$id has dtype ${saved.dtype.simpleName}, the model has ${current.dtype.simpleName}"
    }
    return problems
}

@Suppress("UNCHECKED_CAST")
private fun ModuleParameter<*, *>.assign(saved: Tensor<*, *>) {
    // A declared tensor has no ops to compute with, so the saved tensor's are used.
    val ops = if (isDeclaredOnly) saved.ops else value.ops
    (this as ModuleParameter<DType, Any?>).value = (saved as Tensor<DType, Any?>).snapshot(ops)
}

@Suppress("UNCHECKED_CAST")
private fun ModuleBuffer<*, *>.assign(saved: Tensor<*, *>?) {
    val ops = value?.ops ?: saved?.ops
    (this as ModuleBuffer<DType, Any?>).value = if (saved == null || ops == null) null else (saved as Tensor<DType, Any?>).snapshot(ops)
}
