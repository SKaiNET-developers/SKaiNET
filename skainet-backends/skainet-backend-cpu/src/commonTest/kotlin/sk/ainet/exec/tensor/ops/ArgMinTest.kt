package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/** `argMin`, the mirror of `argMax` (#1786), against positions worked out by hand. */
class ArgMinTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops get() = ctx.ops

    private fun floats(vararg dims: Int, values: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*dims), FP32::class, values)

    private fun positions(t: Tensor<Int64, Long>): List<Long> {
        val dims = t.shape.dimensions
        val at = IntArray(dims.size)
        return List(t.shape.volume) { flat ->
            var rest = flat
            for (d in dims.indices.reversed()) { at[d] = rest % dims[d]; rest /= dims[d] }
            t.data.get(*at)
        }
    }

    @Test
    fun the_last_axis_is_removed_and_the_positions_are_int64() {
        val x = floats(2, 3, values = floatArrayOf(4f, 1f, 7f, 9f, 2f, -5f))
        val r = ops.argMin(x, -1)
        assertEquals(Shape(2), r.shape)
        assertEquals<Any>(Int64::class, r.dtype)
        assertEquals(listOf(1L, 2L), positions(r))
        assertEquals(listOf(1L, 2L), positions(ops.argMin(x, 1)))
    }

    @Test
    fun equal_values_give_the_lowest_index() {
        val x = floats(1, 5, values = floatArrayOf(3f, 2f, 5f, 2f, 2f))
        assertEquals(listOf(1L), positions(ops.argMin(x, 1)))
        // -0 and 0 are equal: the first of them.
        assertEquals(listOf(0L), positions(ops.argMin(floats(3, values = floatArrayOf(0f, -0f, 1f)), 0)))
    }

    @Test
    fun the_first_and_a_middle_axis() {
        // [2, 3, 2]
        val x = floats(2, 3, 2, values = floatArrayOf(5f, 1f, 3f, 8f, 4f, 0f, 2f, 2f, 2f, 1f, 9f, 3f))
        val first = ops.argMin(x, 0)
        assertEquals(Shape(3, 2), first.shape)
        assertEquals(listOf(1L, 0L, 1L, 1L, 0L, 0L), positions(first))
        val middle = ops.argMin(x, 1)
        assertEquals(Shape(2, 2), middle.shape)
        assertEquals(listOf(1L, 2L, 0L, 1L), positions(middle))
        assertEquals(positions(middle), positions(ops.argMin(x, -2)))
    }

    @Test
    fun an_axis_of_length_one_gives_zero() {
        val x = floats(2, 1, 2, values = floatArrayOf(3f, -1f, 0f, 7f))
        val r = ops.argMin(x, 1)
        assertEquals(Shape(2, 2), r.shape)
        assertEquals(listOf(0L, 0L, 0L, 0L), positions(r))
    }

    @Test
    fun a_vector_gives_one_position() {
        val r = ops.argMin(floats(4, values = floatArrayOf(2f, 0.5f, -3f, 1f)), 0)
        assertEquals(Shape(1), r.shape)
        assertEquals(listOf(2L), positions(r))
    }

    @Test
    fun a_nan_is_never_the_smallest() {
        val nan = Float.NaN
        val x = floats(3, 3, values = floatArrayOf(nan, 2f, 1f, 4f, nan, 5f, nan, nan, nan))
        // Where every value is NaN the position is 0.
        assertEquals(listOf(2L, 0L, 0L), positions(ops.argMin(x, 1)))
        // The same along the first axis, which takes the other loop of the kernel.
        assertEquals(listOf(1L, 0L, 0L), positions(ops.argMin(x, 0)))
        // argMax follows the same rule.
        assertEquals(listOf(1L, 2L, 0L), positions(ops.argMax(x, 1)))
        assertEquals(listOf(1L, 0L, 1L), positions(ops.argMax(x, 0)))
        // Infinity is a value like another.
        val inf = floats(3, values = floatArrayOf(Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 0f))
        assertEquals(listOf(1L), positions(ops.argMin(inf, 0)))
        assertEquals(listOf(0L), positions(ops.argMax(inf, 0)))
    }

    @Test
    fun integers_are_compared_as_integers() {
        val ints = ctx.fromIntArray<Int32, Int>(Shape(2, 3), Int32::class, intArrayOf(4, -2, 7, 0, 0, -1))
        assertEquals(listOf(1L, 2L), positions(ops.argMin(ints, 1)))
        // 2^53 and 2^53 + 1 are one double; the smaller integer is the first.
        val big = 1L shl 53
        val longs = ctx.fromLongArray(Shape(3), longArrayOf(big + 1, big, big + 1))
        assertEquals(listOf(1L), positions(ops.argMin(longs, 0)))
        assertEquals(listOf(0L), positions(ops.argMax(longs, 0)))
    }

    @Test
    fun the_array_path_agrees_with_a_plain_search_on_every_axis() {
        val dims = intArrayOf(3, 4, 5)
        val values = FloatArray(60) { ((it * 37 + 11) % 23 - 11).toFloat() }
        val x = floats(*dims, values = values)
        for (axis in 0 until 3) {
            for (max in listOf(false, true)) {
                val got = positions(if (max) ops.argMax(x, axis) else ops.argMin(x, axis))
                val expected = mutableListOf<Long>()
                val other = (0 until 3).filter { it != axis }
                for (a in 0 until dims[other[0]]) for (b in 0 until dims[other[1]]) {
                    var best = 0
                    var bestValue = 0f
                    for (k in 0 until dims[axis]) {
                        val at = IntArray(3).also { it[other[0]] = a; it[other[1]] = b; it[axis] = k }
                        val v = values[(at[0] * 4 + at[1]) * 5 + at[2]]
                        if (k == 0 || (if (max) v > bestValue else v < bestValue)) { best = k; bestValue = v }
                    }
                    expected += best.toLong()
                }
                assertEquals(expected, got, "axis $axis, max $max")
            }
        }
    }

    @Test
    fun an_axis_outside_the_rank_is_refused() {
        val x = floats(2, 2, values = floatArrayOf(1f, 2f, 3f, 4f))
        assertFailsWith<IllegalArgumentException> { ops.argMin(x, 2) }
        assertFailsWith<IllegalArgumentException> { ops.argMin(x, -3) }
    }
}
