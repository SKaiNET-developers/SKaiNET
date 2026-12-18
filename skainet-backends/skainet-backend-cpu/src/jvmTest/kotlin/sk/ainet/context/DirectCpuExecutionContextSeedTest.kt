package sk.ainet.context

import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.topology.assignTensorIds
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs

/** A CPU context created with a seed builds the same weights on every run, and keeps the seed. */
class DirectCpuExecutionContextSeedTest {

    private fun weights(ctx: ExecutionContext): FloatArray =
        sequential<FP32, Float>(ctx) { input(3); dense(4) }.assignTensorIds("model").tensors.entries
            .first { it.key.canonical.endsWith(".weight") }.value.data.copyToFloatArray()

    @Test
    fun create_with_a_seed_builds_the_same_weights_again() {
        val first = weights(DirectCpuExecutionContext.create(seed = 42))
        assertContentEquals(first, weights(DirectCpuExecutionContext.create(seed = 42)))
        assertFalse(first.contentEquals(weights(DirectCpuExecutionContext.create(seed = 43))))
        assertFalse(weights(DirectCpuExecutionContext.create()).contentEquals(weights(DirectCpuExecutionContext.create())))
    }

    @Test
    fun withSeed_gives_a_cpu_context_with_the_same_phase() {
        val seeded = DirectCpuExecutionContext.create(Phase.TRAIN).withSeed(42)
        assertIs<DirectCpuExecutionContext>(seeded)
        assertEquals(Phase.TRAIN, seeded.phase)
        assertContentEquals(weights(DirectCpuExecutionContext.create(seed = 42)), weights(seeded))
    }

    @Test
    fun the_seed_survives_a_change_of_schedule() {
        val seeded = DirectCpuExecutionContext.create(seed = 42)
        val other = seeded.withSchedule(sk.ainet.context.schedule.Schedule.Sequential)
        assertContentEquals(weights(DirectCpuExecutionContext.create(seed = 42)), weights(other))
    }

    @Test
    fun the_context_knows_its_seed_and_gives_named_random_numbers() {
        val seeded = DirectCpuExecutionContext.create(seed = 42)
        assertEquals(42L, seeded.seed)
        assertEquals(null, DirectCpuExecutionContext.create().seed)
        val other = seeded.withSchedule(sk.ainet.context.schedule.Schedule.Sequential)
        assertEquals(42L, other.seed)
        assertEquals(seeded.random("dropout").nextLong(), other.random("dropout").nextLong())
    }
}
