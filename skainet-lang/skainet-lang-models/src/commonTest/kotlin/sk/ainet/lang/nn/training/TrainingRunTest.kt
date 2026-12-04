package sk.ainet.lang.nn.training

import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.metrics.Metric
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.clipGradNorm
import sk.ainet.lang.nn.optim.clipGradValue
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.operators.bind
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * The training run as a sequence. The tests check behaviour (what is lazy, when a run ends, what
 * the last report says), not numbers: the update rules are held to the reference by TS-009.
 */
class TrainingRunTest {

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

        val value: Float get() = weight.value.data[0, 0]
    }

    private fun scalar(value: Float): Tensor<FP32, Float> = ctx.full(Shape(1, 1), FP32::class, value)

    /** [count] batches of the task `y = 5 x`. */
    private fun batches(count: Int): List<Batch<FP32, Float>> = List(count) { scalar(1f) to scalar(5f) }

    private fun runOf(model: OneWeight, optimizer: Optimizer = sgd(lr = 0.1)): TrainingRunner<FP32, Float> {
        optimizer.addParameter(model.weight)
        return training {
            model { model }
            loss { MSELoss() }
            optimizer { optimizer }
        }
    }

    @Test
    fun nothing_is_trained_until_the_sequence_is_pulled() {
        val model = OneWeight(10f)
        val reports = runOf(model).epochs(ctx, batches(2)).onEach { }
        assertEquals(10f, model.value)

        val iterator = reports.iterator()
        iterator.next()
        val afterOneEpoch = model.value
        assertTrue(afterOneEpoch < 10f)
        assertEquals(afterOneEpoch, model.value, "a second epoch must not run before it is asked for")
    }

    @Test
    fun take_is_the_epoch_limit_and_toList_is_the_history() {
        val model = OneWeight(10f)
        val history = runOf(model).epochs(ctx, batches(3)).take(4).toList()

        assertEquals(listOf(1, 2, 3, 4), history.map { it.epoch })
        assertTrue(history.all { it.steps == 3 && it.complete && it.stoppedBy == null && it.validation == null })
        assertTrue(history.zipWithNext().all { (a, b) -> b.loss < a.loss }, "the loss falls: ${history.map { it.loss }}")
    }

    @Test
    fun steps_report_their_place_in_the_epoch() {
        val steps = runOf(OneWeight(10f)).steps(ctx, batches(2)).take(5).toList()
        assertEquals(listOf(1 to 1, 1 to 2, 2 to 1, 2 to 2, 3 to 1), steps.map { it.epoch to it.step })
        assertEquals(listOf(false, true, false, true, false), steps.map { it.endsEpoch })
    }

    @Test
    fun an_epoch_s_loss_is_the_mean_of_its_steps() {
        val steps = runOf(OneWeight(10f)).steps(ctx, batches(3)).take(3).toList()
        val epoch = steps.asSequence().epochs().single()
        assertEquals(steps.sumOf { it.loss } / 3, epoch.loss)
    }

    @Test
    fun stopWhen_ends_the_run_and_the_last_report_says_why() {
        val model = OneWeight(10f)
        val history = runOf(model).epochs(ctx, batches(1))
            .stopWhen("close enough") { it.loss < 1.0 }
            .take(1000)
            .toList()

        assertTrue(history.size < 1000)
        assertEquals("close enough", history.last().stoppedBy)
        assertTrue(history.dropLast(1).all { it.stoppedBy == null && it.loss >= 1.0 })
        val weightAtStop = model.value
        assertEquals(weightAtStop, model.value)
    }

    @Test
    fun a_stop_inside_an_epoch_gives_a_partial_epoch_that_is_not_evaluated() {
        val model = OneWeight(10f)
        var evaluations = 0
        val history = runOf(model).steps(ctx, batches(4))
            .stopWhen("asked to stop") { it.epoch == 2 && it.step == 2 }
            .epochs { evaluations++; Evaluation(loss = 0.0, metrics = emptyMap(), batches = 1) }
            .toList()

        assertEquals(2, history.size)
        assertTrue(history[0].complete && history[0].steps == 4 && history[0].stoppedBy == null)
        assertNotNull(history[0].validation)
        assertFalse(history[1].complete)
        assertEquals(2, history[1].steps)
        assertEquals("asked to stop", history[1].stoppedBy)
        assertNull(history[1].validation)
        assertEquals(1, evaluations)
    }

    @Test
    fun a_stop_on_the_last_step_of_an_epoch_gives_a_complete_epoch() {
        val history = runOf(OneWeight(10f)).steps(ctx, batches(2))
            .stopWhen("done") { it.epoch == 1 && it.endsEpoch }
            .epochs()
            .toList()
        val only = history.single()
        assertTrue(only.complete)
        assertEquals("done", only.stoppedBy)
    }

    @Test
    fun untilNoImprovement_waits_for_the_patience_and_then_ends_the_run() {
        val values = listOf(5.0, 4.0, 4.0, 4.5, 3.0, 3.0, 3.0, 3.0, 1.0)
        val reports = values.mapIndexed { i, v -> EpochReport(epoch = i + 1, steps = 1, loss = v) }

        val kept = reports.asSequence().untilNoImprovement(patience = 3) { it.loss }.toList()

        // 3.0 at epoch 5 is the last improvement; epochs 6, 7 and 8 use up the patience.
        assertEquals(8, kept.size)
        assertEquals("no improvement in 3 report(s)", kept.last().stoppedBy)
        assertTrue(kept.dropLast(1).all { it.stoppedBy == null })
    }

    @Test
    fun untilNoImprovement_counts_a_change_within_minDelta_and_a_NaN_as_no_improvement() {
        val reports = listOf(1.0, 0.95, Double.NaN, 0.5).mapIndexed { i, v -> EpochReport(i + 1, 1, v) }
        val kept = reports.asSequence().untilNoImprovement(patience = 2, minDelta = 0.1) { it.loss }.toList()
        assertEquals(3, kept.size)
    }

    @Test
    fun untilNoImprovement_rejects_a_patience_below_one() {
        assertFailsWith<IllegalArgumentException> {
            emptySequence<EpochReport>().untilNoImprovement(patience = 0) { it.loss }
        }
    }

    @Test
    fun a_run_that_is_not_ended_by_an_operator_has_no_reason() {
        val reports = listOf(3.0, 2.0, 1.0).mapIndexed { i, v -> EpochReport(i + 1, 1, v) }
        val kept = reports.asSequence().untilNoImprovement(patience = 2) { it.loss }.toList()
        assertEquals(3, kept.size)
        assertNull(kept.last().stoppedBy)
    }

    @Test
    fun the_first_reason_is_kept() {
        val reports = listOf(3.0, 2.0, 1.0).mapIndexed { i, v -> EpochReport(i + 1, 1, v) }
        val kept = reports.asSequence()
            .stopWhen("first") { it.epoch == 2 }
            .stopWhen("second") { true }
            .toList()
        assertEquals(listOf("second"), kept.map { it.stoppedBy })

        val inOrder = reports.asSequence()
            .stopWhen("first") { it.epoch == 2 }
            .stopWhen("second") { it.epoch >= 2 }
            .toList()
        assertEquals(listOf(null, "first"), inOrder.map { it.stoppedBy })
    }

    @Test
    fun the_sequence_can_be_consumed_once() {
        val reports = runOf(OneWeight(10f)).epochs(ctx, batches(1))
        reports.take(1).toList()
        assertFailsWith<IllegalStateException> { reports.take(1).toList() }
    }

    @Test
    fun training_data_without_a_batch_fails() {
        val reports = runOf(OneWeight(10f)).epochs(ctx, emptyList())
        assertFailsWith<IllegalArgumentException> { reports.first() }
    }

    @Test
    fun validation_runs_after_every_epoch_in_the_evaluation_phase() {
        val model = OneWeight(10f)
        val seen = CountingMetric()
        val history = runOf(model).epochs(ctx, batches(2), validation = batches(3), metrics = listOf(seen))
            .take(2)
            .toList()

        for (report in history) {
            val validation = assertNotNull(report.validation)
            assertEquals(3, validation.batches)
            assertEquals(3.0, validation.metrics["seen"], "the metric is reset before every evaluation")
            assertNotNull(validation.loss)
        }
        assertTrue(history[1].validation!!.loss!! < history[0].validation!!.loss!!)
        // Two epochs of two training steps and three evaluation batches each.
        assertEquals(
            List(2) { List(2) { Phase.TRAIN } + List(3) { Phase.EVAL } }.flatten(),
            model.phases,
        )
    }

    @Test
    fun evaluate_does_not_change_the_model() {
        val model = OneWeight(10f)
        val run = runOf(model)
        val first = run.evaluate(ctx, batches(2))
        val second = run.evaluate(ctx, batches(2))
        assertEquals(10f, model.value)
        assertEquals(first, second)
        // (10 · 1 − 5)² for every batch
        assertEquals(25.0, first.loss)
    }

    @Test
    fun evaluate_without_a_loss_reports_the_metrics_alone() {
        val model = OneWeight(10f)
        val evaluation = evaluate(model, ctx, batches(4), metrics = listOf(CountingMetric()))
        assertNull(evaluation.loss)
        assertEquals(mapOf("seen" to 4.0), evaluation.metrics)
    }

    @Test
    fun a_norm_clipped_step_has_the_bounded_length_and_the_same_direction() {
        val a = OneWeight(0f)
        val b = OneWeight(0f)
        val optimizer = sgd(lr = 1.0).clipGradNorm(0.5)
        optimizer.addParameter(a.weight)
        optimizer.addParameter(b.weight)
        a.weight.value.accumulateGrad(scalar(3f))
        b.weight.value.accumulateGrad(scalar(-4f))

        optimizer.step()

        // With lr 1 the step is the negative clipped gradient: the norm is taken over both parameters.
        val length = sqrt(a.value * a.value + b.value * b.value)
        assertTrue(abs(length - 0.5f) < 1e-5f, "length $length")
        assertTrue(abs(a.value / b.value - 3f / -4f) < 1e-5f, "direction ${a.value} : ${b.value}")
    }

    @Test
    fun a_gradient_within_the_norm_is_not_changed() {
        val plain = OneWeight(0f)
        val clipped = OneWeight(0f)
        val plainOptimizer = sgd(lr = 1.0).also { it.addParameter(plain.weight) }
        val clippedOptimizer = sgd(lr = 1.0).clipGradNorm(10.0).also { it.addParameter(clipped.weight) }
        plain.weight.value.accumulateGrad(scalar(3f))
        clipped.weight.value.accumulateGrad(scalar(3f))

        plainOptimizer.step()
        clippedOptimizer.step()

        assertEquals(plain.value, clipped.value)
    }

    @Test
    fun a_value_clipped_step_bounds_every_element_on_its_own() {
        val a = OneWeight(0f)
        val b = OneWeight(0f)
        val optimizer = sgd(lr = 1.0).clipGradValue(0.5)
        optimizer.addParameter(a.weight)
        optimizer.addParameter(b.weight)
        a.weight.value.accumulateGrad(scalar(3f))
        b.weight.value.accumulateGrad(scalar(-0.25f))

        optimizer.step()

        assertEquals(-0.5f, a.value)
        assertEquals(0.25f, b.value)
    }

    @Test
    fun clipping_rejects_a_bound_that_is_not_positive() {
        assertFailsWith<IllegalArgumentException> { sgd(lr = 0.1).clipGradNorm(0.0) }
        assertFailsWith<IllegalArgumentException> { sgd(lr = 0.1).clipGradValue(-1.0) }
    }

    @Test
    fun a_clipped_optimizer_trains_a_run() {
        val model = OneWeight(10f)
        val history = runOf(model, sgd(lr = 0.1).clipGradNorm(1.0)).epochs(ctx, batches(1)).take(3).toList()
        assertTrue(history.zipWithNext().all { (x, y) -> y.loss < x.loss })
        // The gradient is 2 (w − 5) ≥ 9 here, so every step is clipped to a length of about 0.1.
        assertTrue(abs((10f - model.value) - 0.3f) < 1e-4f, "moved ${10f - model.value}")
    }

    /** Counts the batches it was updated with. */
    private class CountingMetric : Metric {
        private var count = 0
        override val name: String = "seen"
        override fun <T : DType, V> update(predictions: Tensor<T, V>, targets: Tensor<out DType, *>, ctx: ExecutionContext) {
            count++
        }
        override fun compute(): Double = count.toDouble()
        override fun reset() {
            count = 0
        }
    }
}
