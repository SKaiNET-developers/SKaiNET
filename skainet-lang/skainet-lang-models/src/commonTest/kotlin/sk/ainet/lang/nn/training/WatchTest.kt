package sk.ainet.lang.nn.training

import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.graph.forTraining
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.SelectedLayer
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * What a [Watch] reports of a training step (#1826). The model is `y = x · w` with one weight, the loss the
 * squared error, so the gradient of a step is `2 (w x - y) x` and can be written down.
 */
class WatchTest {

    private val ctx: RecordingExecutionContext = CpuExecutionContext().forTraining()

    private inner class OneWeight(initial: Float) : Module<FP32, Float>() {
        val weight = ModuleParameter.WeightParameter<FP32, Float>(
            "w",
            ctx.full<FP32, Float>(Shape(1, 1), FP32::class, initial).also { it.gradState.requiresGrad = true },
            true,
        )
        override val name: String = "one-weight"
        override val modules: List<Module<FP32, Float>> = emptyList()
        override val params: List<ModuleParameter<FP32, Float>> = listOf(weight)

        @Suppress("UNCHECKED_CAST")
        override fun forward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> =
            ctx.ops.matmul(input, weight.value) as Tensor<FP32, Float>
    }

    private fun scalar(value: Float): Tensor<FP32, Float> = ctx.full(Shape(1, 1), FP32::class, value)

    private fun batches(count: Int, x: Float = 1f, y: Float = 5f): List<Batch<FP32, Float>> = List(count) { scalar(x) to scalar(y) }

    private fun runner(model: OneWeight, lr: Double = 0.1) =
        TrainingRunner(model, MSELoss(), sgd(lr = lr).also { it.addParameter(model.weight) })

    private fun watchOf(model: OneWeight, every: Int = 1, buckets: Int = 0) =
        Watch(listOf(SelectedLayer("layer", model)), every = every, histogramBuckets = buckets)

    @Test
    fun a_watched_step_reports_the_gradient_the_update_used_and_the_weight_after_it() {
        val model = OneWeight(1f)
        val report = runner(model).steps(ctx, batches(1), watchOf(model)).first()
        val w = report.watched.single()
        assertEquals("layer/w", w.name)
        // w = 1, x = 1, y = 5: gradient 2 (1 - 5) = -8; update -0.1 * -8 = +0.8; ratio 0.8 / 1.
        assertEquals(-8.0, assertNotNull(w.gradients).mean, 1e-5)
        assertEquals(1.8, assertNotNull(w.weights).mean, 1e-5)
        assertEquals(0.8, assertNotNull(w.updateRatio), 1e-5)
        assertTrue(w.isFinite)
        assertEquals(16.0, report.loss, 1e-4)
    }

    @Test
    fun the_gradients_are_cleared_after_the_step_as_without_a_watch() {
        val model = OneWeight(1f)
        runner(model).steps(ctx, batches(1), watchOf(model)).first()
        val grad = model.weight.value.grad
        assertTrue(grad == null || grad.data[0, 0] == 0f, "the gradient is cleared")
    }

    @Test
    fun a_watch_does_not_change_the_training() {
        val plain = OneWeight(1f)
        val watched = OneWeight(1f)
        val a = runner(plain).steps(ctx, batches(4)).take(8).map { it.loss }.toList()
        val b = runner(watched).steps(ctx, batches(4), watchOf(watched)).take(8).map { it.loss }.toList()
        assertEquals(a, b)
        assertEquals(plain.weight.value.data[0, 0], watched.weight.value.data[0, 0])
    }

    @Test
    fun only_the_first_step_and_every_nth_after_it_are_watched() {
        val model = OneWeight(1f)
        val reports = runner(model).steps(ctx, batches(3), watchOf(model, every = 4)).take(9).toList()
        // Counted over the run, not within an epoch: steps 1, 5 and 9.
        assertEquals(listOf(true, false, false, false, true, false, false, false, true), reports.map { it.watched.isNotEmpty() })
    }

    @Test
    fun a_watch_can_ask_for_histograms() {
        val model = OneWeight(1f)
        val w = runner(model).steps(ctx, batches(1), watchOf(model, buckets = 4)).first().watched.single()
        assertEquals(4, assertNotNull(w.weightHistogram).buckets)
        assertEquals(1L, assertNotNull(w.gradientHistogram).total)
        assertNull(runner(OneWeight(1f)).let { r -> r.steps(ctx, batches(1), watchOf(r.model as OneWeight)).first().watched.single().weightHistogram })
    }

    @Test
    fun a_run_stops_at_the_step_where_a_value_is_not_finite() {
        // A learning rate far too high: the weight grows without bound until it is not a number.
        val model = OneWeight(1f)
        val reports = runner(model, lr = 1e30).steps(ctx, batches(1, x = 1e10f), watchOf(model))
            .stopWhen("a value is not finite") { report -> report.watched.any { !it.isFinite } }
            .take(50).toList()
        assertTrue(reports.size < 50, "the run ended early, after ${reports.size} steps")
        assertEquals("a value is not finite", reports.last().stoppedBy)
        assertFalse(reports.last().watched.single().isFinite)
    }

    @Test
    fun the_flow_carries_the_same_reports() = runTest {
        val a = OneWeight(1f)
        val b = OneWeight(1f)
        val fromSequence = runner(a).steps(ctx, batches(2), watchOf(a, every = 2)).take(4).toList()
        val fromFlow = runner(b).stepFlow(ctx, batches(2), watch = watchOf(b, every = 2)).take(4).toList()
        assertEquals(fromSequence, fromFlow)
    }

    @Test
    fun all_layers_with_parameters_can_be_watched() {
        val model = OneWeight(1f)
        val watch = Watch.all(model, every = 3)
        assertEquals(listOf("one-weight"), watch.layers.map { it.path })
        assertEquals(3, watch.every)
    }

    @Test
    fun a_watch_needs_a_layer_and_a_positive_interval() {
        val model = OneWeight(1f)
        assertFailsWith<IllegalArgumentException> { Watch(emptyList()) }
        assertFailsWith<IllegalArgumentException> { watchOf(model, every = 0) }
    }
}
