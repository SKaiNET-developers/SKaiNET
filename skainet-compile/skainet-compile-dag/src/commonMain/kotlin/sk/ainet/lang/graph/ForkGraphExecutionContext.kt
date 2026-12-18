package sk.ainet.lang.graph

import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.exec.GraphExecutionContext
import sk.ainet.lang.nn.hooks.ForwardHooks
import sk.ainet.tape.ExecutionTape
import kotlin.random.Random

/** The settings of [forkGraphExecutionContext]. Every one has a default. */
public class GraphExecutionContextSettings internal constructor(phase: Phase) {
    /**
     * The seed of the context's random numbers, such as for the initial weights of the models built
     * on it. `null`, the default, shares the random numbers of the context that is forked.
     */
    public var seed: Long? = null

    /**
     * Creates the tape of a recording. The default records gradients in the training phase
     * ([DefaultGradientTape]) and operations only in the evaluation phase ([DefaultExecutionTape]).
     */
    public var createTapeFactory: (GraphExecutionContext) -> ExecutionTape =
        if (phase == Phase.TRAIN) { _ -> DefaultGradientTape() } else { _ -> DefaultExecutionTape() }

    /** Forward hooks of the new context. `null`, the default, means none. */
    public var hooks: ForwardHooks? = null

    /** A graph that the new context builds while it computes. `null`, the default, means none. */
    public var computeGraph: ComputeGraph? = null
}

/**
 * A graph context that computes with the operations and the tensor storage of this context. In the
 * training phase it records gradients, so it is the context to build and train a model on:
 *
 * ```kotlin
 * val cpu = DirectCpuExecutionContext()
 * val ctx = cpu.forkGraphExecutionContext(phase = Phase.TRAIN) {
 *     seed = 42
 * }
 * ```
 *
 * Keep this context to run the trained model.
 *
 * @param phase the phase of the new context; that of this context by default.
 * @param settings changes to the defaults, see [GraphExecutionContextSettings].
 */
public fun ExecutionContext.forkGraphExecutionContext(
    phase: Phase = this.phase,
    settings: GraphExecutionContextSettings.() -> Unit = {},
): DefaultGraphExecutionContext {
    val chosen = GraphExecutionContextSettings(phase).apply(settings)
    val graph = chosen.computeGraph
    return DefaultGraphExecutionContext(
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
