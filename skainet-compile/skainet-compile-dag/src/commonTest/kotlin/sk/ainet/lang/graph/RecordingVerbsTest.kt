package sk.ainet.lang.graph

import sk.ainet.context.DataOnlyExecutionContext
import sk.ainet.context.Phase
import sk.ainet.context.TrainingExecutionContext
import sk.ainet.context.withPhase
import sk.ainet.lang.tensor.ops.VoidTensorOps
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** Each verb gives the phase, the tape and the graph that its name promises, and keeps what the base context has. */
class RecordingVerbsTest {

    private val base = DataOnlyExecutionContext()

    @Test
    fun forTraining_is_in_the_training_phase_with_a_gradient_tape() {
        val ctx = base.forTraining()
        assertIs<TrainingExecutionContext>(ctx)
        assertEquals(Phase.TRAIN, ctx.phase)
        assertIs<DefaultGradientTape>(ctx.createTapeFactory(ctx))
        assertNull(ctx.computeGraph)
    }

    @Test
    fun forExport_is_in_the_evaluation_phase_and_builds_the_given_graph() {
        val graph = DefaultComputeGraph()
        val ctx = base.forExport(graph)
        assertEquals(Phase.EVAL, ctx.phase)
        assertSame(graph, ctx.computeGraph)
        assertNotNull(base.forExport().computeGraph, "a graph of its own by default")
    }

    @Test
    fun recording_keeps_the_phase_of_the_base_context() {
        assertEquals(Phase.EVAL, base.recording().phase)
        assertEquals(Phase.TRAIN, base.withPhase(Phase.TRAIN).recording().phase)
        assertNull(base.recording().computeGraph)
    }

    @Test
    fun a_verb_keeps_operations_storage_and_seed_of_the_base_context() {
        val seeded = base.withSeed(42)
        val ctx = seeded.forTraining()
        assertSame(seeded.ops, ctx.baseOps)
        assertSame(seeded.tensorDataFactory, ctx.tensorDataFactory)
        assertEquals(42L, ctx.seed)
        assertEquals(7L, seeded.forTraining(seed = 7).seed, "a seed of its own wins")
    }

    @Test
    fun settings_reach_the_new_context() {
        val ctx = base.forTraining { createTapeFactory = { _ -> DefaultExecutionTape() } }
        assertTrue(ctx.createTapeFactory(ctx) !is DefaultGradientTape)
    }

    @Test
    fun symbolic_has_void_operations() {
        assertIs<VoidTensorOps>(RecordingExecutionContext.symbolic().baseOps)
        val graph = DefaultComputeGraph()
        assertSame(graph, RecordingExecutionContext.symbolic(graph).computeGraph)
    }

    @Test
    fun the_statics_for_Java_give_what_the_verbs_give() {
        assertEquals(Phase.TRAIN, RecordingExecutionContext.forTraining(base).phase)
        assertEquals(5L, RecordingExecutionContext.forTraining(base, 5L).seed)
        assertNotNull(RecordingExecutionContext.forExport(base).computeGraph)
        assertEquals(Phase.EVAL, RecordingExecutionContext.recording(base).phase)
    }

    @Test
    fun withPhase_returns_the_same_context_when_the_phase_is_the_same() {
        assertSame(base, base.withPhase(Phase.EVAL))
        assertEquals(Phase.TRAIN, base.withPhase(Phase.TRAIN).phase)
    }
}
