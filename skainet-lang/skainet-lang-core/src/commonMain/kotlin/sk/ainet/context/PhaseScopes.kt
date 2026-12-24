package sk.ainet.context

/**
 * [base] in another [phase]: layers such as dropout and batch normalization ask the phase how to
 * behave. Everything else is that of [base]. This is what [withPhase], [train] and [eval] return.
 *
 * The phase alone does not make training possible: gradients need a recording context, which
 * `forTraining()` of `skainet-compile-dag` creates.
 */
public class PhasedExecutionContext(
    private val base: ExecutionContext,
    override val phase: Phase
) : ExecutionContext by base {
    // Not delegated to base: it follows from the phase of this context.
    override val inTraining: Boolean get() = phase == Phase.TRAIN

    override fun withSeed(seed: Long): ExecutionContext = PhasedExecutionContext(base.withSeed(seed), phase)

    override fun withSchedule(schedule: sk.ainet.context.schedule.Schedule): ExecutionContext =
        PhasedExecutionContext(base.withSchedule(schedule), phase)

    override fun withTensorDataFactory(factory: sk.ainet.lang.tensor.data.TensorDataFactory): ExecutionContext =
        PhasedExecutionContext(base.withTensorDataFactory(factory), phase)
}

/**
 * This context in [phase], or this context itself when it is in that phase already.
 *
 * ```kotlin
 * val withDropout = cpu.withPhase(Phase.TRAIN)   // dropout is active; gradients are not recorded
 * ```
 */
public fun ExecutionContext.withPhase(phase: Phase): ExecutionContext =
    if (phase == this.phase) this else PhasedExecutionContext(this, phase)

/**
 * Execute the given block with the phase set to TRAIN, using a delegating context wrapper.
 * The wrapper is the context in scope of [block], so tensor expressions in it run on it.
 */
public inline fun <R> train(ctx: ExecutionContext, block: context(ExecutionContext) (ExecutionContext) -> R): R {
    val trainingCtx = PhasedExecutionContext(ctx, Phase.TRAIN)
    return context(trainingCtx) { block(trainingCtx) }
}

/**
 * Execute the given block with the phase set to EVAL, using a delegating context wrapper.
 * The wrapper is the context in scope of [block], so tensor expressions in it run on it.
 */
public inline fun <R> eval(ctx: ExecutionContext, block: context(ExecutionContext) (ExecutionContext) -> R): R {
    val evalCtx = PhasedExecutionContext(ctx, Phase.EVAL)
    return context(evalCtx) { block(evalCtx) }
}
