package sk.ainet.lang.nn.loss

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.nn.metrics.MeanAbsoluteError
import sk.ainet.lang.nn.metrics.MeanSquaredError
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * MSLE and MAPE against the reference: every case of ground truth suite TS-016
 * ([RegressionLossesGroundTruth]). The gradients of the suite are checked by the ground-truth
 * harness, on the JVM. The regression metrics are held to scikit-learn by TS-008 there; here
 * they are checked against the losses, which compute the same quantity.
 */
class RegressionLossesTest {

    private val ctx = DirectCpuExecutionContext()

    // The tolerances the suite states: a MAPE value is large, so it is compared relatively.
    private val atol = 1e-5f
    private val rtol = 1e-5f

    private fun tensor(t: RegressionLossesGroundTruth.Tensor): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*t.shape), FP32::class, t.data.copyOf())

    private fun tensor(vararg values: Float): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(values.size), FP32::class, values)

    private fun loss(case: RegressionLossesGroundTruth.Case): Loss = when (case.operation) {
        "msle_loss" -> MSLELoss()
        "mape_loss" -> MAPELoss()
        else -> error("TS-016 has a case for '${case.operation}', which this test does not know")
    }

    private fun reduction(case: RegressionLossesGroundTruth.Case): Reduction = when (case.strings["reduction"]) {
        "mean" -> Reduction.MEAN
        "sum" -> Reduction.SUM
        "none" -> Reduction.NONE
        else -> error("${case.name}: no reduction")
    }

    @Test
    fun every_case_matches() {
        for (case in RegressionLossesGroundTruth.cases) {
            val actual = loss(case).forward(tensor(case.inputs[0]), tensor(case.inputs[1]), ctx, reduction(case))
            val values = actual.data.copyToFloatArray()
            assertEquals(case.result.data.size, values.size, "${case.name}: size")
            for (i in values.indices) {
                val expected = case.result.data[i]
                assertTrue(
                    abs(expected - values[i]) <= atol + rtol * abs(expected),
                    "${case.name} [$i]: expected $expected, got ${values[i]}"
                )
            }
        }
    }

    @Test
    fun the_suite_covers_both_losses_with_every_reduction() {
        val covered = RegressionLossesGroundTruth.cases.map { it.operation to it.strings["reduction"] }.toSet()
        for (operation in listOf("msle_loss", "mape_loss")) {
            for (reduction in listOf("mean", "sum", "none")) {
                assertTrue((operation to reduction) in covered, "$operation with $reduction")
            }
        }
    }

    @Test
    fun mape_of_a_zero_target_is_finite() {
        val value = MAPELoss().forward(tensor(0.5f, 1f), tensor(0f, 1f), ctx).data.copyToFloatArray().single()
        assertTrue(value.isFinite() && value > 0f, "got $value")
    }

    @Test
    fun msle_does_not_tell_a_negative_prediction_from_zero() {
        val negative = MSLELoss().forward(tensor(-3f, 2f), tensor(1f, 2f), ctx).data.copyToFloatArray().single()
        val zero = MSLELoss().forward(tensor(0f, 2f), tensor(1f, 2f), ctx).data.copyToFloatArray().single()
        assertEquals(zero, negative)
    }

    @Test
    fun a_shape_mismatch_is_rejected() {
        val a = tensor(1f, 2f)
        val b = tensor(1f, 2f, 3f)
        assertFailsWith<IllegalArgumentException> { MSLELoss().forward(a, b, ctx) }
        assertFailsWith<IllegalArgumentException> { MAPELoss().forward(a, b, ctx) }
        assertFailsWith<IllegalArgumentException> { MeanAbsoluteError().update(a, b, ctx) }
        assertFailsWith<IllegalArgumentException> { MAPELoss(epsilon = 0f) }
    }

    @Test
    fun the_metrics_accumulate_over_batches_of_different_size_and_reset() {
        val batches = listOf(
            tensor(1f, 2f, 3f, 4f) to tensor(1.5f, 2f, 2f, 6f),
            tensor(-1f, 0.25f) to tensor(1f, 0.5f),
        )
        val all = tensor(1f, 2f, 3f, 4f, -1f, 0.25f) to tensor(1.5f, 2f, 2f, 6f, 1f, 0.5f)
        val mae = MeanAbsoluteError()
        val mse = MeanSquaredError()
        assertEquals(0.0, mae.compute())
        for ((p, t) in batches) {
            mae.update(p, t, ctx)
            mse.update(p, t, ctx)
        }

        // The same quantity from the losses, over all elements at once.
        val maeOnce = MAELoss().forward(all.first, all.second, ctx).data.copyToFloatArray().single()
        val mseOnce = MSELoss().forward(all.first, all.second, ctx).data.copyToFloatArray().single()
        assertTrue(abs(mae.compute() - maeOnce) <= atol, "mae ${mae.compute()} vs $maeOnce")
        assertTrue(abs(mse.compute() - mseOnce) <= atol, "mse ${mse.compute()} vs $mseOnce")
        assertEquals("mae", mae.name)
        assertEquals("mse", mse.name)

        mae.reset()
        mse.reset()
        assertEquals(0.0, mae.compute())
        assertEquals(0.0, mse.compute())
    }
}
