package sk.ainet.lang.tensor

import sk.ainet.context.DataOnlyExecutionContext
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class TensorHistogramTest {
    private val ctx = DataOnlyExecutionContext()

    private fun floats(vararg v: Float) = ctx.fromFloatArray<FP32, Float>(Shape(v.size), FP32::class, v)

    @Test
    fun buckets_of_equal_width_between_the_smallest_and_the_largest_value() {
        // numpy: np.histogram([1, 2, 1, 3, 4, 4, 4], bins=3) -> counts [2, 1, 4], edges [1, 2, 3, 4]
        val h = floats(1f, 2f, 1f, 3f, 4f, 4f, 4f).histogram(buckets = 3)
        assertContentEquals(longArrayOf(2, 1, 4), h.counts)
        assertContentEquals(doubleArrayOf(1.0, 2.0, 3.0, 4.0), h.edges)
        assertEquals(7L, h.total)
        assertEquals(3, h.buckets)
    }

    @Test
    fun the_largest_value_is_in_the_last_bucket() {
        val h = floats(0f, 10f).histogram(buckets = 5)
        assertContentEquals(longArrayOf(1, 0, 0, 0, 1), h.counts)
    }

    @Test
    fun a_range_counts_what_lies_outside_apart() {
        // numpy: np.histogram([-5, 0, 0.5, 1, 9], bins=2, range=(0, 1)) -> counts [1, 2]
        val h = floats(-5f, 0f, 0.5f, 1f, 9f).histogram(buckets = 2, range = 0.0..1.0)
        assertContentEquals(longArrayOf(1, 2), h.counts)
        assertEquals(2L, h.outsideCount)
    }

    @Test
    fun values_that_are_not_finite_are_in_no_bucket() {
        val h = floats(1f, Float.NaN, 2f, Float.POSITIVE_INFINITY).histogram(buckets = 2)
        assertContentEquals(longArrayOf(1, 1), h.counts)
        assertEquals(1L, h.nanCount)
        assertEquals(1L, h.infiniteCount)
    }

    @Test
    fun equal_values_get_one_unit_around_them() {
        // numpy: np.histogram([3, 3, 3], bins=2) -> edges [2.5, 3.0, 3.5], counts [0, 3]
        val h = floats(3f, 3f, 3f).histogram(buckets = 2)
        assertContentEquals(doubleArrayOf(2.5, 3.0, 3.5), h.edges)
        assertContentEquals(longArrayOf(0, 3), h.counts)
    }

    @Test
    fun integers_are_counted_too() {
        val h = ctx.fromIntArray<Int32, Int>(Shape(2, 2), Int32::class, intArrayOf(0, 1, 2, 3)).histogram(buckets = 3)
        assertContentEquals(longArrayOf(1, 1, 2), h.counts)
    }

    @Test
    fun it_prints_a_bar_for_each_bucket() {
        assertEquals(
            "[1.0000, 2.0000) 2 ██████████\n" +
                "[2.0000, 3.0000) 1 █████\n" +
                "[3.0000, 4.0000] 4 ████████████████████",
            floats(1f, 2f, 1f, 3f, 4f, 4f, 4f).histogram(buckets = 3).toString(),
        )
    }

    @Test
    fun it_prints_without_bars_and_names_the_values_left_out() {
        assertEquals(
            "[0.0000, 0.5000) 1\n[0.5000, 1.0000] 2\noutside=1 nan=1",
            floats(-5f, 0f, 0.5f, 1f, Float.NaN).histogram(buckets = 2, range = 0.0..1.0).render(width = 0),
        )
    }

    @Test
    fun the_number_of_buckets_and_the_range_are_checked() {
        assertFailsWith<IllegalArgumentException> { floats(1f).histogram(buckets = 0) }
        assertFailsWith<IllegalArgumentException> { floats(1f).histogram(range = 1.0..1.0) }
    }
}
