package sk.ainet.lang.nn.training

import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.yield
import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.operators.bind
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The training run as a flow (#1682). The reports are held to those of the sequence, which
 * [TrainingRunTest] covers; what is new is that the run gives way and can be cancelled.
 */
class TrainingFlowTest {

    private val ctx: DefaultGraphExecutionContext = run {
        val dataFactory = DenseTensorDataFactory()
        DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    /** `y = x · w` with one weight, and the phases its forward was called in. */
    private inner class OneWeight(initial: Float) : Module<FP32, Float>() {
        val weight = ModuleParameter.WeightParameter<FP32, Float>(
            "w",
            ctx.full<FP32, Float>(Shape(1, 1), FP32::class, initial).also { it.gradState.requiresGrad = true },
            true,
        )
        val phases = mutableListOf<Phase>()
        override val name: String = "one-weight"
        override val modules: List<Module<FP32, Float>> = emptyList()
        override val params: List<ModuleParameter<FP32, Float>> = listOf(weight)

        @Suppress("UNCHECKED_CAST")
        override fun forward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> {
            phases += ctx.phase
            return ctx.ops.matmul(input.bind(ctx), weight.value.bind(ctx)) as Tensor<FP32, Float>
        }
    }

    private fun scalar(value: Float): Tensor<FP32, Float> = ctx.full(Shape(1, 1), FP32::class, value)

    /** [count] batches of the task `y = 5 x`. */
    private fun batches(count: Int): List<Batch<FP32, Float>> = List(count) { scalar(1f) to scalar(5f) }

    private fun runOf(model: OneWeight = OneWeight(10f)): TrainingRunner<FP32, Float> {
        val optimizer = sgd(lr = 0.1)
        optimizer.addParameter(model.weight)
        return training {
            model { model }
            loss { MSELoss() }
            optimizer { optimizer }
        }
    }

    @Test
    fun the_flow_gives_the_epochs_of_the_sequence() = runTest {
        val expected = runOf().epochs(ctx, batches(3), validation = batches(2)).take(4).toList()
        val actual = runOf().epochFlow(ctx, batches(3), validation = batches(2)).take(4).toList()
        assertEquals(expected, actual)
        assertEquals(listOf(1, 2, 3, 4), actual.map { it.epoch })
    }

    @Test
    fun the_flow_counts_from_the_first_epoch() = runTest {
        val expected = runOf().epochs(ctx, batches(2), firstEpoch = 6).take(2).toList()
        val actual = runOf().epochFlow(ctx, batches(2), firstEpoch = 6).take(2).toList()
        assertEquals(expected, actual)
        assertEquals(listOf(6, 7), actual.map { it.epoch })
        assertFailsWith<IllegalArgumentException> { runOf().stepFlow(ctx, batches(1), firstEpoch = 0) }
    }

    @Test
    fun a_stop_inside_an_epoch_gives_the_partial_epoch_of_the_sequence() = runTest {
        val validation = Evaluation(loss = 0.0, metrics = emptyMap(), batches = 1)
        val expected = runOf().steps(ctx, batches(4))
            .stopWhen("asked to stop") { it.epoch == 2 && it.step == 2 }
            .epochs { validation }
            .toList()
        val actual = runOf().stepFlow(ctx, batches(4))
            .stopWhen("asked to stop") { it.epoch == 2 && it.step == 2 }
            .epochs { validation }
            .toList()

        assertEquals(expected, actual)
        assertEquals(listOf(true, false), actual.map { it.complete })
        assertEquals("asked to stop", actual.last().stoppedBy)
        assertEquals(null, actual.last().validation)
    }

    @Test
    fun a_stop_on_the_last_step_of_an_epoch_gives_a_complete_epoch() = runTest {
        val only = runOf().stepFlow(ctx, batches(2))
            .stopWhen("done") { it.epoch == 1 && it.endsEpoch }
            .epochs()
            .toList()
            .single()
        assertTrue(only.complete)
        assertEquals("done", only.stoppedBy)
    }

    @Test
    fun steps_cut_by_take_give_a_partial_epoch_without_a_reason() = runTest {
        val expected = runOf().steps(ctx, batches(4)).take(6).epochs().toList()
        val actual = runOf().stepFlow(ctx, batches(4)).take(6).epochs().toList()
        assertEquals(expected, actual)
        assertEquals(listOf(4, 2), actual.map { it.steps })
        assertEquals(null, actual.last().stoppedBy)
    }

    @Test
    fun untilNoImprovement_ends_the_flow_where_it_ends_the_sequence() = runTest {
        // The loss falls to zero and stays there, so the patience is used up.
        val expected = runOf().epochs(ctx, batches(1)).untilNoImprovement(patience = 2) { it.loss }.take(1000).toList()
        val flow = runOf().epochFlow(ctx, batches(1)).untilNoImprovement(patience = 2) { it.loss }.take(1000)
        val actual = flow.toList()

        assertEquals(expected, actual)
        assertTrue(actual.size < 1000)
        assertEquals("no improvement in 2 report(s)", actual.last().stoppedBy)
        assertFailsWith<IllegalArgumentException> { runOf().epochFlow(ctx, batches(1)).untilNoImprovement(0) { it.loss } }
    }

    @Test
    fun nothing_is_trained_until_the_flow_is_collected_and_every_collection_trains_on() = runTest {
        val model = OneWeight(10f)
        val flow = runOf(model).epochFlow(ctx, batches(2)).take(3)
        assertEquals(0, model.phases.size)

        val first = flow.toList()
        assertEquals(6, model.phases.size)
        val second = flow.toList()
        assertEquals(12, model.phases.size)
        assertEquals(listOf(1, 2, 3), second.map { it.epoch })
        assertTrue(second.first().loss < first.last().loss, "the second collection continues from the trained weights")
    }

    @Test
    fun other_coroutines_run_between_two_steps_on_one_thread() = runTest {
        val log = mutableListOf<String>()
        val other = launch {
            while (isActive) {
                log += "other"
                yield()
            }
        }
        runOf().stepFlow(ctx, batches(2)).take(4).collect { log += "step" }
        other.cancelAndJoin()

        assertEquals(4, log.count { it == "step" })
        for (i in 0 until log.lastIndex) {
            assertTrue(log[i] != "step" || log[i + 1] != "step", "two steps in a row at $i in $log")
        }
    }

    @Test
    fun other_coroutines_run_between_two_validation_batches() = runTest {
        var turns = 0
        val other = launch {
            while (isActive) {
                turns++
                yield()
            }
        }
        val run = runOf()
        val evaluation = run.evaluateYielding(ctx, batches(5))
        other.cancelAndJoin()

        assertEquals(run.evaluate(ctx, batches(5)), evaluation)
        assertTrue(turns >= 5, "the other coroutine had $turns turns during five batches")
    }

    @Test
    fun cancelling_ends_the_run_after_the_step_that_is_running() = runTest {
        val model = OneWeight(10f)
        var seen = 0
        val training = launch { runOf(model).stepFlow(ctx, batches(2)).onEach { seen++ }.epochs().collect { } }
        // Another coroutine, a cancel button for example, cancels after the third step.
        launch {
            while (seen < 3) yield()
            training.cancel()
        }.join()
        training.join()

        assertTrue(training.isCancelled)
        assertEquals(3, seen)
        assertEquals(3, model.phases.size, "no step was started after the cancellation")
    }
}
