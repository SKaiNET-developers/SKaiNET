package sk.ainet.exec.tensor.ops

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.test.Test
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32

/**
 * `logSoftmax` where one logit dominates (#1646, softmax collapse: Barron et al. 2026,
 * arXiv:2610.31642). The largest entry is `-log1p(sum of the others)`, a small negative number,
 * and not exactly 0. The values against the float64 reference, and the gradients, are checked
 * by ground-truth suite TS-021 on the JVM; this test holds the forward on every target.
 */
class LogSoftmaxDominantLogitTest {

    private val ctx = DirectCpuExecutionContext()

    // The values in question are around 1e-8, so the comparison is relative.
    private val rtol = 1e-5

    private fun assertRelative(expected: DoubleArray, actual: FloatArray, what: String) {
        for (i in expected.indices) {
            assertTrue(
                abs(expected[i] - actual[i]) <= rtol * abs(expected[i]),
                "$what [$i]: expected ${expected[i]}, got ${actual[i]}"
            )
        }
    }

    @Test
    fun the_largest_entry_is_not_exactly_zero() {
        // The worked example of the paper: margin 17.3, above the FP32 cliff of 16.6.
        val x = ctx.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, floatArrayOf(9f, -9f, -9f))
        val y = ctx.ops.logSoftmax(x, 1).data.copyToFloatArray()
        val top = -ln1p(2 * exp(-18.0))
        assertRelative(doubleArrayOf(top, -18.0 + top, -18.0 + top), y, "logSoftmax([9, -9, -9])")
        assertTrue(y[0] < 0f, "the largest entry is below zero, got ${y[0]}")
    }

    @Test
    fun two_equal_largest_entries_share_the_mass() {
        val x = ctx.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, floatArrayOf(5f, 5f, -20f))
        val y = ctx.ops.logSoftmax(x, 1).data.copyToFloatArray()
        val lse = ln(2.0) + ln1p(exp(-25.0) / 2)
        assertRelative(doubleArrayOf(-lse, -lse, -25.0 - lse), y, "logSoftmax([5, 5, -20])")
    }

    @Test
    fun a_class_dimension_that_is_not_the_last_takes_the_same_path() {
        // [3, 2]: the classes are dimension 0, so each column is one row of logits.
        val x = ctx.fromFloatArray<FP32, Float>(Shape(3, 2), FP32::class, floatArrayOf(9f, -12f, -9f, 12f, -9f, -12f))
        val y = ctx.ops.logSoftmax(x, 0).data.copyToFloatArray()
        val first = -ln1p(2 * exp(-18.0))
        val second = -ln1p(2 * exp(-24.0))
        assertRelative(
            doubleArrayOf(first, -24.0 + second, -18.0 + first, second, -18.0 + first, -24.0 + second),
            y,
            "logSoftmax over dimension 0"
        )
    }

    @Test
    fun ordinary_values_are_unchanged() {
        val values = floatArrayOf(0.5f, -1.25f, 2f, 0f)
        val x = ctx.fromFloatArray<FP32, Float>(Shape(1, 4), FP32::class, values)
        val y = ctx.ops.logSoftmax(x, 1).data.copyToFloatArray()
        val lse = ln(values.sumOf { exp(it.toDouble()) })
        assertRelative(DoubleArray(4) { values[it] - lse }, y, "logSoftmax of ordinary values")
    }
}
