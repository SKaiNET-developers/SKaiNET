package sk.ainet.test.groundtruth

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.adadelta
import sk.ainet.lang.nn.optim.adagrad
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.optim.adamax
import sk.ainet.lang.nn.optim.clipGradNorm
import sk.ainet.lang.nn.optim.clipGradValue
import sk.ainet.lang.nn.optim.laprop
import sk.ainet.lang.nn.optim.rmsprop
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32

/**
 * An optimizer case: one value, the gradient of every step, and the value the reference
 * optimizer (`torch.optim`) holds after every step.
 *
 * In the fixture, `general.name` is `optimizer.<name>`, `input_0` is the value before the first
 * step, `input_1 … input_n` are the gradients of step 1 … n, and `result` holds the value after
 * every step, stacked along a new first dimension. The gradients are given, so the case tests
 * the update rule alone, without a model, a loss or autograd.
 */
public data class GroundTruthOptimizerCase(
    /** The optimizer's name, e.g. `"rmsprop"` for `general.name = "optimizer.rmsprop"`. */
    val optimizerName: String,
    val start: GroundTruthTensor,
    /** One gradient per step, in step order, each with the shape of [start]. */
    val gradients: List<GroundTruthTensor>,
    /** The value after every step: shape `[steps, *start.shape]`. */
    val expected: GroundTruthTensor,
    /** The fixture's `op.*` values. */
    val params: Map<String, Any>,
    val source: GroundTruthTestCase,
)

/** Outcome of [OptimizerExecutor.validate] for one case. */
public data class OptimizerValidationResult(
    val success: Boolean,
    val case: GroundTruthOptimizerCase,
    /** The comparison of all steps, or `null` when the case could not be run. */
    val comparison: ComparisonResult?,
    val errorMessage: String? = null,
) {
    public fun toReport(): String {
        val source = case.source.sourcePath?.substringAfterLast('/') ?: case.source.description
        val status = if (success) "PASSED" else "FAILED"
        val detail = errorMessage
            ?: "${case.gradients.size} step(s), max abs diff ${comparison?.maxAbsDiff}, max rel diff ${comparison?.maxRelDiff}"
        return "$status optimizer.${case.optimizerName} [$source] ${case.source.description}: $detail"
    }
}

/** Prefix of `general.name` that marks an optimizer case. */
public const val OPTIMIZER_CASE_PREFIX: String = "optimizer."

/**
 * This case as an optimizer case, or `null` when it is not one. Fails when the inputs are not
 * `input_0 … input_n` with at least one gradient, when a gradient does not have the shape of
 * the value, or when the result is not one value per step.
 */
public fun GroundTruthTestCase.toOptimizerCase(): GroundTruthOptimizerCase? {
    if (!operationName.startsWith(OPTIMIZER_CASE_PREFIX)) return null
    val where = sourcePath ?: description

    val ordered = inputs.entries
        .map { (name, tensor) ->
            val index = name.removePrefix("input_").toIntOrNull()
            require(name.startsWith("input_") && index != null) {
                "Optimizer case $where: input '$name' is not named input_<n>"
            }
            index to tensor
        }
        .sortedBy { it.first }
    require(ordered.size >= 2) {
        "Optimizer case $where: needs a value and at least one gradient, found ${ordered.size} input(s)"
    }
    ordered.forEachIndexed { position, (index, _) ->
        require(index == position) { "Optimizer case $where: input_$position is missing" }
    }

    val start = ordered.first().second
    val gradients = ordered.drop(1).map { it.second }
    for (gradient in gradients) {
        require(gradient.shape == start.shape) {
            "Optimizer case $where: gradient '${gradient.name}' has shape ${gradient.shape}, the value has ${start.shape}"
        }
    }
    val trajectory = Shape(*(intArrayOf(gradients.size) + start.shape.dimensions))
    require(expectedOutput.shape == trajectory) {
        "Optimizer case $where: result must hold the value after every step, shape $trajectory, " +
            "found ${expectedOutput.shape}"
    }

    return GroundTruthOptimizerCase(
        optimizerName = operationName.removePrefix(OPTIMIZER_CASE_PREFIX),
        start = start,
        gradients = gradients,
        expected = expectedOutput,
        params = rawOpParams,
        source = this,
    )
}

/**
 * Runs a [GroundTruthOptimizerCase] on a SKaiNET [Optimizer]: builds the optimizer from the
 * case's parameters, registers one parameter with the case's value, and for every step sets the
 * step's gradient and calls `step()`.
 *
 * `op.*` holds the arguments of the reference's constructor under their `torch.optim` names
 * (`betas` as `beta1` and `beta2`). `op.clip_grad_norm` and `op.clip_grad_value` are not arguments
 * of the optimizer: they wrap it in [clipGradNorm] and [clipGradValue]. An argument the fixture does not write has the reference's
 * default, which is stated here and does not depend on the default of the SKaiNET factory. An
 * optimizer name or a parameter that is not known fails the case with a message that names it.
 */
public class OptimizerExecutor(private val ctx: ExecutionContext) {

    /** The value after every step, in the shape of [GroundTruthOptimizerCase.expected]. */
    public fun execute(case: GroundTruthOptimizerCase): GroundTruthTensor {
        val optimizer = create(case)
        val parameter = ModuleParameter.WeightParameter("value", tensor(case.start).withRequiresGrad(true), true)
        optimizer.addParameter(parameter)

        val volume = case.start.size
        val trajectory = FloatArray(case.gradients.size * volume)
        case.gradients.forEachIndexed { step, gradient ->
            optimizer.zeroGrad()
            parameter.value.accumulateGrad(tensor(gradient), ctx.ops)
            optimizer.step(ctx)
            TensorAssertions.extractFloatData(parameter.value).copyInto(trajectory, step * volume)
        }
        return GroundTruthTensor("result", case.expected.shape, trajectory)
    }

    /**
     * Runs [case] and compares the value after every step with the reference.
     *
     * The reference computes in 32-bit floats, as the CPU backend does, so the default
     * tolerances are those of an arithmetic operation.
     */
    public fun validate(
        case: GroundTruthOptimizerCase,
        atol: Float = ToleranceConfig.STANDARD,
        rtol: Float = DEFAULT_RTOL,
    ): OptimizerValidationResult = try {
        val comparison = TensorAssertions.compare(case.expected, execute(case), atol, rtol)
        OptimizerValidationResult(
            success = comparison.success,
            case = case,
            comparison = comparison,
            errorMessage = if (comparison.success) null else comparison.toString(),
        )
    } catch (e: Exception) {
        OptimizerValidationResult(
            success = false,
            case = case,
            comparison = null,
            errorMessage = "${e::class.simpleName}: ${e.message}",
        )
    }

    /** Builds the optimizer a case names, with no parameter registered. */
    public fun create(case: GroundTruthOptimizerCase): Optimizer {
        val params = CaseParams("Optimizer '${case.optimizerName}'", case.params)
        val factory = factories[case.optimizerName]
            ?: throw IllegalArgumentException(
                "Unknown optimizer '${case.optimizerName}'. Known: ${factories.keys.sorted()}"
            )
        var optimizer = factory(params)
        // Not arguments of the optimizer: the gradient of every step is clipped before the step.
        params.double("clip_grad_norm")?.let { optimizer = optimizer.clipGradNorm(it) }
        params.double("clip_grad_value")?.let { optimizer = optimizer.clipGradValue(it) }
        params.requireAllUsed()
        return optimizer
    }

    private fun tensor(source: GroundTruthTensor): Tensor<FP32, Float> =
        ctx.fromFloatArray(source.shape, FP32::class, source.data.copyOf())

    /** `op.lr`: every optimizer case states its learning rate. */
    private fun CaseParams.lr(): Double = double("lr") ?: error("op.lr is required")

    /**
     * Optimizer name -> factory. Adding an optimizer to the harness is one entry here. The
     * values after `?:` are the defaults of `torch.optim`.
     */
    private val factories: Map<String, (CaseParams) -> Optimizer> = mapOf(
        "sgd" to { p ->
            sgd(
                lr = p.lr(),
                momentum = p.double("momentum") ?: 0.0,
                weightDecay = p.double("weight_decay") ?: 0.0,
            )
        },
        // torch.optim.Adam adds the weight decay to the gradient.
        "adam" to { p ->
            adam(
                lr = p.lr(),
                beta1 = p.double("beta1") ?: 0.9,
                beta2 = p.double("beta2") ?: 0.999,
                epsilon = p.double("eps") ?: 1e-8,
                weightDecay = p.double("weight_decay") ?: 0.0,
                decoupledWeightDecay = false,
                amsgrad = p.flag("amsgrad") ?: false,
            )
        },
        // torch.optim.AdamW applies the weight decay to the value (decoupled).
        "adamw" to { p ->
            adam(
                lr = p.lr(),
                beta1 = p.double("beta1") ?: 0.9,
                beta2 = p.double("beta2") ?: 0.999,
                epsilon = p.double("eps") ?: 1e-8,
                weightDecay = p.double("weight_decay") ?: 0.01,
                decoupledWeightDecay = true,
                amsgrad = p.flag("amsgrad") ?: false,
            )
        },
        "rmsprop" to { p ->
            rmsprop(
                lr = p.lr(),
                alpha = p.double("alpha") ?: 0.99,
                epsilon = p.double("eps") ?: 1e-8,
                momentum = p.double("momentum") ?: 0.0,
                weightDecay = p.double("weight_decay") ?: 0.0,
            )
        },
        "adagrad" to { p ->
            adagrad(
                lr = p.lr(),
                lrDecay = p.double("lr_decay") ?: 0.0,
                initialAccumulatorValue = p.double("initial_accumulator_value") ?: 0.0,
                epsilon = p.double("eps") ?: 1e-10,
                weightDecay = p.double("weight_decay") ?: 0.0,
            )
        },
        "adadelta" to { p ->
            adadelta(
                lr = p.lr(),
                rho = p.double("rho") ?: 0.9,
                epsilon = p.double("eps") ?: 1e-6,
                weightDecay = p.double("weight_decay") ?: 0.0,
            )
        },
        // Not in torch.optim: Algorithm 1 of the LaProp paper, see TS-009/laprop_reference.py.
        "laprop" to { p ->
            laprop(
                lr = p.lr(),
                beta1 = p.double("beta1") ?: 0.9,
                beta2 = p.double("beta2") ?: 0.999,
                epsilon = p.double("eps") ?: 1e-15,
                weightDecay = p.double("weight_decay") ?: 0.0,
                decoupledWeightDecay = p.flag("decoupled_weight_decay") ?: true,
            )
        },
        "adamax" to { p ->
            adamax(
                lr = p.lr(),
                beta1 = p.double("beta1") ?: 0.9,
                beta2 = p.double("beta2") ?: 0.999,
                epsilon = p.double("eps") ?: 1e-8,
                weightDecay = p.double("weight_decay") ?: 0.0,
            )
        },
    )

    public companion object {
        /** Relative tolerance for the value after a step. */
        public const val DEFAULT_RTOL: Float = 1e-5f
    }
}
