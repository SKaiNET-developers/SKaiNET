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
 *
 * This is what [ExecutionContext.withSeed] returns for a context that cannot rebuild itself. It is a
 * plain [ExecutionContext]; the CPU context and the training context return their own kind instead.
 */
public class SeededExecutionContext private constructor(
    private val base: ExecutionContext,
    override val seed: Long,
    override val random: Random,
) : ExecutionContext by base {

    public constructor(base: ExecutionContext, seed: Long) : this(base, seed, Random(seed))

    override fun withSeed(seed: Long): ExecutionContext = SeededExecutionContext(base, seed)

    // Not delegated to base: the named sources follow from the seed of this context.
    override fun random(name: String): Random = super.random(name)

    override fun withSchedule(schedule: Schedule): ExecutionContext =
        SeededExecutionContext(base.withSchedule(schedule), seed, random)

    override fun withTensorDataFactory(factory: TensorDataFactory): ExecutionContext =
        SeededExecutionContext(base.withTensorDataFactory(factory), seed, random)
}
