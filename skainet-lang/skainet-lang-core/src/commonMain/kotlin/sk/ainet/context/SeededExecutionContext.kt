package sk.ainet.context

import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.tensor.data.TensorDataFactory
import kotlin.random.Random

/**
 * [base] with a seeded [random]: everything built on this context that needs random numbers, such
 * as the initial weights of a model, takes them from it.
 *
 * The source has state. The first model built on the context gets other weights than the second,
 * and the same program gets the same weights on every run.
 */
public class SeededExecutionContext(
    private val base: ExecutionContext,
    override val random: Random,
) : ExecutionContext by base {

    override fun withSchedule(schedule: Schedule): ExecutionContext =
        SeededExecutionContext(base.withSchedule(schedule), random)

    override fun withTensorDataFactory(factory: TensorDataFactory): ExecutionContext =
        SeededExecutionContext(base.withTensorDataFactory(factory), random)
}

/**
 * This context with random numbers that follow from [seed]:
 *
 * ```kotlin
 * val seeded = ctx.withSeed(42)
 * val model = sequential<FP32, Float>(seeded) { input(2); dense(8); dense(1) }   // same weights on every run
 * ```
 *
 * The result runs the same ops as this context. It is a plain [ExecutionContext]: build the model on
 * it, and keep the original context for training when that one records gradients.
 */
public fun ExecutionContext.withSeed(seed: Long): ExecutionContext = SeededExecutionContext(this, Random(seed))
