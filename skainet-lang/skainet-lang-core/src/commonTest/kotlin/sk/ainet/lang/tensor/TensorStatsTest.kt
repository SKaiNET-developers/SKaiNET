package sk.ainet.lang.tensor

import sk.ainet.context.DataOnlyExecutionContext
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class TensorStatsTest {
    private val ctx = DataOnlyExecutionContext()

    private fun floats(vararg v: Float) = ctx.fromFloatArray<FP32, Float>(Shape(v.size), FP32::class, v)

    @Test
    fun minimum_maximum_mean_and_deviation() {
        // numpy: np.array([2, 4, 4, 4, 5, 5, 7, 9]).std() == 2.0
        val s = floats(2f, 4f, 4f, 4f, 5f, 5f, 7f, 9f).stats()
        assertEquals(8L, s.count)
        assertEquals(2.0, s.min); assertEquals(9.0, s.max)
        assertEquals(5.0, s.mean, 1e-12)
        assertEquals(2.0, s.std, 1e-12)
        assertTrue(s.isFinite)
        assertEquals("count=8 min=2.0000 max=9.0000 mean=5.0000 std=2.0000", s.toString())
    }

    @Test
    fun values_that_are_not_finite_are_counted_and_left_out_of_the_rest() {
        val s = floats(1f, Float.NaN, 3f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN).stats()
        assertEquals(6L, s.count)
        assertEquals(2L, s.nanCount); assertEquals(2L, s.infiniteCount)
        assertFalse(s.isFinite)
        assertEquals(1.0, s.min); assertEquals(3.0, s.max); assertEquals(2.0, s.mean, 1e-12); assertEquals(1.0, s.std, 1e-12)
        assertEquals("count=6 min=1.0000 max=3.0000 mean=2.0000 std=1.0000 nan=2 inf=2", s.toString())
    }

    @Test
    fun a_tensor_without_a_finite_value_has_no_minimum() {
        val s = floats(Float.NaN, Float.NaN).stats()
        assertTrue(s.min.isNaN() && s.max.isNaN() && s.mean.isNaN() && s.std.isNaN())
        assertEquals(2L, s.nanCount)
    }

    @Test
    fun integers_and_matrices() {
        val s = ctx.fromIntArray<Int32, Int>(Shape(2, 2), Int32::class, intArrayOf(-1, 0, 1, 4)).stats()
        assertEquals(4L, s.count)
        assertEquals(-1.0, s.min); assertEquals(4.0, s.max); assertEquals(1.0, s.mean, 1e-12)
    }

    @Test
    fun booleans_count_true_as_one() {
        val s = ctx.fromBooleanArray(Shape(4), booleanArrayOf(true, false, true, true)).stats()
        assertEquals(0.75, s.mean, 1e-12)
        assertEquals(0.0, s.min); assertEquals(1.0, s.max)
    }
}
