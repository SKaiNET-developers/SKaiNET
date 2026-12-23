package sk.ainet.exec.tensor.ops

import kotlin.math.abs
import kotlin.math.ln1p
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.log1p
import sk.ainet.lang.tensor.stopGradient
import sk.ainet.lang.types.FP32

/** Forward of `log1p` and `stopGradient`. Their backward rules are tested with the gradient tape. */
class Log1pStopGradientTest {

    private val ctx = CpuExecutionContext()

    // Relative, because the point of log1p is values far below 1.
    private val rtol = 1e-6

    @Test
    fun log1p_keeps_an_argument_far_below_one() {
        context(ctx) {
            val values = floatArrayOf(0f, 1e-10f, 3e-8f, 1e-4f, 0.5f, 1f, 100f, -0.5f, -1e-8f)
            val x = ctx.fromFloatArray<FP32, Float>(Shape(values.size), FP32::class, values)
            val y = x.log1p().data.copyToFloatArray()
            for (i in values.indices) {
                val expected = ln1p(values[i].toDouble())
                assertTrue(abs(expected - y[i]) <= rtol * abs(expected), "log1p(${values[i]}): expected $expected, got ${y[i]}")
            }
            // log(1 + x) would give 0 here: 1 + 3e-8 is 1 in FP32.
            assertTrue(y[2] > 0f, "log1p(3e-8) is not 0")
        }
    }

    @Test
    fun stopGradient_returns_the_values_unchanged() {
        context(ctx) {
            val values = floatArrayOf(-2f, 0f, 1.5f, 3e-8f, 1e30f, Float.POSITIVE_INFINITY)
            val x = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, values)
            val y = x.stopGradient()
            assertContentEquals(values, y.data.copyToFloatArray())
            assertTrue(y.shape == x.shape)
        }
    }
}
