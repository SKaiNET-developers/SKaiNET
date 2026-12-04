package sk.ainet.exec.metrics

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.nn.metrics.MeanAbsoluteError
import sk.ainet.lang.nn.metrics.MeanSquaredError
import sk.ainet.lang.nn.metrics.meanAbsoluteError
import sk.ainet.lang.nn.metrics.meanSquaredError
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/**
 * MAE and MSE as metrics. The values against scikit-learn are checked by the ground-truth
 * harness (suite TS-008, cases with `target_encoding = value`), on the JVM; this test holds the
 * accumulation over batches on every target.
 */
class RegressionMetricsTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)

    // The inputs are exact in binary and the sums are doubles, so only the division rounds.
    private val delta = 1e-12

    private fun tensor(vararg values: Float): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(values.size), FP32::class, values)

    private val batches = listOf(
        tensor(1f, 2f, 3f, 4f) to tensor(1.5f, 2f, 2f, 6f),
        tensor(-1f, 0.25f) to tensor(1f, 0.5f),
    )

    @Test
    fun the_mean_is_over_every_element_of_every_batch() {
        val mae = MeanAbsoluteError()
        val mse = MeanSquaredError()
        for ((predictions, targets) in batches) {
            mae.update(predictions, targets, ctx)
            mse.update(predictions, targets, ctx)
        }
        // Errors: 0.5, 0, 1, 2 and 2, 0.25. Not the mean of the two batch means.
        assertEquals(5.75 / 6, mae.compute(), delta)
        assertEquals(9.3125 / 6, mse.compute(), delta)
    }

    @Test
    fun a_metric_is_zero_before_its_first_batch_and_after_reset() {
        for (metric in listOf(meanAbsoluteError(), meanSquaredError())) {
            assertEquals(0.0, metric.compute())
            metric.update(batches[0].first, batches[0].second, ctx)
            assertTrue(metric.compute() > 0.0)
            metric.reset()
            assertEquals(0.0, metric.compute())
        }
    }

    @Test
    fun the_names_are_mae_and_mse() {
        assertEquals("mae", meanAbsoluteError().name)
        assertEquals("mse", meanSquaredError().name)
    }

    @Test
    fun predictions_and_targets_of_different_shape_are_rejected() {
        val e = assertFailsWith<IllegalArgumentException> {
            MeanAbsoluteError().update(tensor(1f, 2f), tensor(1f, 2f, 3f), ctx)
        }
        assertTrue("same shape" in e.message!!, e.message)
    }
}
