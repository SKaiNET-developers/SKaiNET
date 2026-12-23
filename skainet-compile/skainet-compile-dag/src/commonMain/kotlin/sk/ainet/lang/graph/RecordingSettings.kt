package sk.ainet.lang.graph

import sk.ainet.context.Phase
import sk.ainet.lang.nn.hooks.ForwardHooks
import sk.ainet.tape.ExecutionTape

/** The settings of [forTraining], [forExport] and [recording]. Every one has a default. */
public class RecordingSettings internal constructor(phase: Phase) {
    /**
     * The seed of the context's random numbers, such as for the initial weights of the models built
     * on it. `null`, the default, shares the random numbers of the base context.
     */
    public var seed: Long? = null

    /**
     * Creates the tape of a recording. The default records gradients in the training phase
     * ([DefaultGradientTape]) and operations only in the evaluation phase ([DefaultExecutionTape]).
     */
    public var createTapeFactory: (RecordingExecutionContext) -> ExecutionTape =
        if (phase == Phase.TRAIN) { _ -> DefaultGradientTape() } else { _ -> DefaultExecutionTape() }

    /** Forward hooks of the new context. `null`, the default, means none. */
    public var hooks: ForwardHooks? = null

    /** A graph that the new context builds while it computes. `null`, the default, means none. */
    public var computeGraph: ComputeGraph? = null
}
