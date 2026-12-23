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
) : ExecutionContext {
    override val ops: sk.ainet.lang.tensor.ops.TensorOps get() = base.ops
    override val tensorDataFactory: sk.ainet.lang.tensor.data.TensorDataFactory get() = base.tensorDataFactory
    override val observers: ExecutionObserverRegistry get() = base.observers
    override val hooks: sk.ainet.lang.nn.hooks.ForwardHooks? get() = base.hooks
    override val memoryInfo: MemoryInfo get() = base.memoryInfo
    override val executionStats: ExecutionStats get() = base.executionStats
    override val random: kotlin.random.Random get() = base.random
    override val seed: Long? get() = base.seed
    override fun random(name: String): kotlin.random.Random = base.random(name)
    override val schedule: sk.ainet.context.schedule.Schedule get() = base.schedule
    override val isRecording: Boolean get() = base.isRecording
    override val memoryScope: sk.ainet.lang.memory.Scope get() = base.memoryScope
    override val traceSink: sk.ainet.lang.memory.trace.TraceSink get() = base.traceSink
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
