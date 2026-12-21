package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * The operations of one Int64 tensor, with or without a scalar. The values are integers that
 * neither a float32 nor a float64 can hold, so a path through floats shows.
 */
class Int64UnaryOpsTest {
    private val ctx = DirectCpuExecutionContext()
    private val ops = ctx.ops

    private fun longs(vararg values: Long): Tensor<Int64, Long> = ctx.fromLongArray(Shape(values.size), values)

    private fun check(expected: LongArray, actual: Tensor<Int64, Long>, what: String) {
        assertEquals<Any>(Int64::class, actual.dtype, "type after $what")
        assertContentEquals(expected, actual.toLongArray(), what)
    }

    private val x = longs(BIG, -BIG, 3L, -4L, 0L)

    @Test
    fun a_scalar_is_added_subtracted_and_multiplied_as_an_integer() {
        check(longArrayOf(BIG + 1, -BIG + 1, 4, -3, 1), ops.addScalar(x, 1), "addScalar")
        check(longArrayOf(BIG - 1, -BIG - 1, 2, -5, -1), ops.subScalar(x, 1), "subScalar")
        check(longArrayOf(BIG * 2, -BIG * 2, 6, -8, 0), ops.mulScalar(x, 2), "mulScalar")
        check(longArrayOf(1 - BIG, 1 + BIG, -2, 5, 1), ops.rsubScalar(1, x), "rsubScalar")
        // A Long scalar keeps every bit, too.
        check(longArrayOf(2 * BIG, 0, BIG + 3, BIG - 4, BIG), ops.addScalar(x, BIG), "addScalar of a Long")
    }

    @Test
    fun a_scalar_past_the_end_of_the_range_wraps() {
        check(longArrayOf(Long.MIN_VALUE), ops.addScalar(longs(Long.MAX_VALUE), 1), "addScalar past the end")
    }

    @Test
    fun division_by_a_scalar_cuts_toward_zero_and_by_zero_gives_zero() {
        check(longArrayOf(BIG / 2, -(BIG / 2), 1, -2, 0), ops.divScalar(x, 2), "divScalar")
        check(longArrayOf(-3, 3), ops.divScalar(longs(7L, -7L), -2), "divScalar by a negative")
        check(longArrayOf(0, 0, 0, 0, 0), ops.divScalar(x, 0), "divScalar by zero")
        check(longArrayOf(2, -2, 0), ops.rdivScalar(12, longs(5L, -5L, 0L)), "rdivScalar")
    }

    @Test
    fun abs_and_sign_keep_whole_integers() {
        check(longArrayOf(BIG, BIG, 3, 4, 0), ops.abs(x), "abs")
        check(longArrayOf(1, -1, 1, -1, 0), ops.sign(x), "sign")
        // The smallest Int64 has no positive counterpart.
        check(longArrayOf(Long.MIN_VALUE, Long.MAX_VALUE), ops.abs(longs(Long.MIN_VALUE, -Long.MAX_VALUE)), "abs at the ends")
    }

    @Test
    fun clamp_holds_integers_inside_the_bounds() {
        check(longArrayOf(5, -5, 3, -4, 0), ops.clamp(x, -5f, 5f), "clamp")
        // A bound with a fraction is the integer it holds, toward zero.
        check(longArrayOf(2, -2, 2, -2, 0), ops.clamp(x, -2.9f, 2.9f), "clamp with fractions")
        // An infinite bound is no bound.
        check(longArrayOf(BIG, 0, 3, 0, 0), ops.clamp(x, 0f, Float.POSITIVE_INFINITY), "clamp from 0 up")
    }

    @Test
    fun floor_and_ceil_leave_integers_as_they_are() {
        check(longArrayOf(BIG, -BIG, 3, -4, 0), ops.floor(x), "floor")
        check(longArrayOf(BIG, -BIG, 3, -4, 0), ops.ceil(x), "ceil")
    }

    @Test
    fun mean_is_the_exact_sum_divided_by_the_count_cut_toward_zero() {
        check(longArrayOf(BIG), ops.mean(longs(BIG - 1, BIG, BIG + 1), null), "mean of everything")
        check(longArrayOf(-1), ops.mean(longs(-4L, 1L), null), "mean cut toward zero")
        val grid = ctx.fromLongArray(Shape(2, 3), longArrayOf(BIG, BIG + 2, BIG + 4, 1L, 2L, 4L))
        check(longArrayOf(BIG + 2, 2), ops.mean(grid, 1), "mean along the last axis")
        check(longArrayOf(BIG + 2, 2), ops.mean(grid, -1), "mean along axis -1")
    }

    @Test
    fun mean_of_int64_follows_the_rule_of_int32() {
        val ints = ctx.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(-4, 1))
        assertContentEquals(floatArrayOf(-1f), ops.mean(ints, null).data.copyToFloatArray())
        assertContentEquals(longArrayOf(-1), ops.mean(longs(-4L, 1L), null).toLongArray())
    }

    @Test
    fun relu_puts_zero_in_place_of_a_negative_integer() {
        check(longArrayOf(BIG, 0, 3, 0, 0), ops.relu(x), "relu")
    }

    @Test
    fun arg_max_compares_integers_and_gives_int64_positions() {
        // 2^53 and 2^53 + 1 are one float: the larger integer is the second of the row.
        val grid = ctx.fromLongArray(Shape(2, 3), longArrayOf(BIG - 1, BIG, 0L, 7L, 7L, -BIG))
        check(longArrayOf(1, 0), ops.argMax(grid, 1), "argMax along the last axis")
        check(longArrayOf(1, 0), ops.argMax(grid, -1), "argMax along axis -1")
        check(longArrayOf(0, 0, 0), ops.argMax(grid, 0), "argMax along the first axis")
        // Of equal values the first wins.
        check(longArrayOf(0), ops.argMax(longs(5L, 5L, 5L), 0), "argMax of equal values")
        val cube = ctx.fromLongArray(Shape(2, 2, 2), longArrayOf(1, 2, 4, 3, 8, 7, 5, 6))
        check(longArrayOf(1, 1, 0, 0), ops.argMax(cube, 1), "argMax along the middle axis")
    }

    private companion object {
        /** 2^53 + 1: the first integer a float64 cannot hold. */
        const val BIG = 9_007_199_254_740_993L
    }
}
