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
class CpuExecutionContextSeedTest {

    private fun weights(ctx: ExecutionContext): FloatArray =
        sequential<FP32, Float>(ctx) { input(3); dense(4) }.assignTensorIds("model").tensors.entries
            .first { it.key.canonical.endsWith(".weight") }.value.data.copyToFloatArray()

    @Test
    fun create_with_a_seed_builds_the_same_weights_again() {
        val first = weights(CpuExecutionContext.create(seed = 42))
        assertContentEquals(first, weights(CpuExecutionContext.create(seed = 42)))
        assertFalse(first.contentEquals(weights(CpuExecutionContext.create(seed = 43))))
        assertFalse(weights(CpuExecutionContext.create()).contentEquals(weights(CpuExecutionContext.create())))
    }

    @Test
    fun withSeed_gives_a_cpu_context() {
        val seeded = CpuExecutionContext.create().withSeed(42)
        assertIs<CpuExecutionContext>(seeded)
        assertEquals(Phase.EVAL, seeded.phase)
        assertContentEquals(weights(CpuExecutionContext.create(seed = 42)), weights(seeded))
    }

    @Test
    fun the_seed_survives_a_change_of_phase() {
        val seeded = CpuExecutionContext.create(seed = 42).withPhase(Phase.TRAIN)
        assertEquals(Phase.TRAIN, seeded.phase)
        assertEquals(42L, seeded.seed)
        assertContentEquals(weights(CpuExecutionContext.create(seed = 42)), weights(seeded))
    }

    @Test
    fun the_seed_survives_a_change_of_schedule() {
        val seeded = CpuExecutionContext.create(seed = 42)
        val other = seeded.withSchedule(sk.ainet.context.schedule.Schedule.Sequential)
        assertContentEquals(weights(CpuExecutionContext.create(seed = 42)), weights(other))
    }

    @Test
    fun the_context_knows_its_seed_and_gives_named_random_numbers() {
        val seeded = CpuExecutionContext.create(seed = 42)
        assertEquals(42L, seeded.seed)
        assertEquals(null, CpuExecutionContext.create().seed)
        val other = seeded.withSchedule(sk.ainet.context.schedule.Schedule.Sequential)
        assertEquals(42L, other.seed)
        assertEquals(seeded.random("dropout").nextLong(), other.random("dropout").nextLong())
    }
}
