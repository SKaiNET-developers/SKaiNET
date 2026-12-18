package sk.ainet.lang.graph

import sk.ainet.context.Phase
import sk.ainet.context.TrainingExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.topology.assignTensorIds
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs

/** A training context with a seed is still a training context, and models built on it follow the seed. */
class SeededGraphContextTest {

    private fun context() = DefaultGraphExecutionContext(
        phase = Phase.TRAIN,
        createTapeFactory = { _ -> DefaultGradientTape() },
    )

    private fun weights(ctx: sk.ainet.context.ExecutionContext): FloatArray =
        sequential<FP32, Float>(ctx) { input(3); dense(4) }.assignTensorIds("model").tensors.entries
            .first { it.key.canonical.endsWith(".weight") }.value.data.copyToFloatArray()

    @Test
    fun a_seeded_training_context_is_a_training_context_with_the_same_settings() {
        val seeded = context().withSeed(42)
        assertIs<TrainingExecutionContext>(seeded)
        assertEquals(Phase.TRAIN, seeded.phase)
    }

    @Test
    fun models_follow_the_seed_of_the_training_context() {
        assertContentEquals(weights(context().withSeed(42)), weights(context().withSeed(42)))
        assertFalse(weights(context().withSeed(42)).contentEquals(weights(context().withSeed(43))))
        assertFalse(weights(context()).contentEquals(weights(context())), "without a seed every build differs")
    }

    @Test
    fun the_seed_survives_a_change_of_schedule() {
        val seeded = context().withSeed(42)
        val rescheduled = seeded.withSchedule(seeded.schedule)
        assertContentEquals(weights(context().withSeed(42)), weights(rescheduled))
    }

    @Test
    fun the_training_factory_takes_a_seed_or_shares_the_random_numbers_of_its_base() {
        val base = context()
        val seeded = DefaultGraphExecutionContext.training(base, seed = 42)
        assertEquals(Phase.TRAIN, seeded.phase)
        assertContentEquals(weights(context().withSeed(42)), weights(seeded))
        assertContentEquals(
            weights(DefaultGraphExecutionContext.training(base.withSeed(7))),
            weights(DefaultGraphExecutionContext.training(base.withSeed(7))),
        )
    }
}
