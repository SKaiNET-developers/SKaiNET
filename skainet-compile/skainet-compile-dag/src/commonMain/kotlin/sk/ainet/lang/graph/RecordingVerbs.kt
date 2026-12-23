package sk.ainet.lang.graph

import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import kotlin.random.Random

/**
 * A context for training on top of this one: it calculates with the operations of this context, is
 * in the training phase and records what gradients need.
 *
 * ```kotlin
 * val cpu = CpuExecutionContext()
 * val ctx = cpu.forTraining(seed = 42)
 * val model = sequential<FP32, Float>(ctx) { input(784); dense(128); dense(10) }
 * ```
 *
 * Build and train the model on the returned context. Use this context itself to run the trained
 * model: nothing is recorded there.
 *
 * @param seed the seed of the random numbers, such as for the initial weights of the models built
 * on the new context. `null`, the default, shares the random numbers of this context.
 * @param settings changes to the other defaults, see [RecordingSettings].
 */
public fun ExecutionContext.forTraining(
    seed: Long? = null,
    settings: RecordingSettings.() -> Unit = {},
): RecordingExecutionContext = recordingContext(Phase.TRAIN) {
    this.seed = seed
    settings()
}

/**
 * A context for export on top of this one: it calculates with the operations of this context, is in
 * the evaluation phase and builds [graph] from every operation that runs. The graph is what the
 * compilers, such as the one to StableHLO, read.
 *
 * ```kotlin
 * val ctx = cpu.forExport()
 * model.forward(example, ctx)
 * val graph = ctx.computeGraph
 * ```
 *
 * To record shapes and types without calculating, use [RecordingExecutionContext.symbolic].
 *
 * @param graph the graph to build; a new empty one by default.
 * @param settings changes to the other defaults, see [RecordingSettings].
 */
public fun ExecutionContext.forExport(
    graph: ComputeGraph = DefaultComputeGraph(),
    settings: RecordingSettings.() -> Unit = {},
): RecordingExecutionContext = recordingContext(Phase.EVAL) {
    computeGraph = graph
    settings()
}

/**
 * A recording context on top of this one, in the phase of this context: it calculates with the
 * operations of this context and can record them on a tape. This is the general form; prefer
 * [forTraining] and [forExport], which say what the recording is for.
 *
 * @param settings changes to the defaults, see [RecordingSettings].
 */
public fun ExecutionContext.recording(
    settings: RecordingSettings.() -> Unit = {},
): RecordingExecutionContext = recordingContext(phase, settings)

/** The recording context on top of this one that the three verbs share: operations, tensor storage and, unless set, the random numbers of this context. */
private fun ExecutionContext.recordingContext(
    phase: Phase,
    settings: RecordingSettings.() -> Unit,
): RecordingExecutionContext {
    val chosen = RecordingSettings(phase).apply(settings)
    val graph = chosen.computeGraph
    return RecordingExecutionContext(
        baseOps = ops,
        phase = phase,
        tensorDataFactory = tensorDataFactory,
        hooks = chosen.hooks,
        createTapeFactory = chosen.createTapeFactory,
        computeGraph = graph,
        baseSink = if (graph != null) sk.ainet.lang.trace.GraphSink(graph) else sk.ainet.lang.trace.NoOpSink,
    ).also {
        it.random = chosen.seed?.let { seed -> Random(seed) } ?: random
        it.seed = chosen.seed ?: seed
    }
}
