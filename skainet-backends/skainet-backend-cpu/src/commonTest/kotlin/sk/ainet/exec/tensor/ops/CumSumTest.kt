package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/** `cumSum`, the running sum along an axis (#1790), against values worked out by hand. */
class CumSumTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops get() = ctx.ops

    private fun floats(vararg dims: Int, values: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*dims), FP32::class, values)

    private fun values(t: Tensor<FP32, Float>): FloatArray = t.data.copyToFloatArray()

    private fun <V> all(t: Tensor<*, V>): List<V> {
        val dims = t.shape.dimensions
        val at = IntArray(dims.size)
        return List(t.shape.volume) { flat ->
            var rest = flat
            for (d in dims.indices.reversed()) { at[d] = rest % dims[d]; rest /= dims[d] }
            t.data.get(*at)
        }
    }

    @Test
    fun a_vector() {
        val r = ops.cumSum(floats(4, values = floatArrayOf(1f, 2f, 3f, 4f)), 0)
        assertEquals(Shape(4), r.shape)
        assertContentEquals(floatArrayOf(1f, 3f, 6f, 10f), values(r))
        assertContentEquals(floatArrayOf(1f, 3f, 6f, 10f), values(ops.cumSum(floats(4, values = floatArrayOf(1f, 2f, 3f, 4f)), -1)))
    }

    @Test
    fun the_first_the_middle_and_the_last_axis_of_three() {
        // [2, 3, 2]: 1..12
        val x = floats(2, 3, 2, values = FloatArray(12) { it + 1f })
        assertContentEquals(
            floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f, 8f, 10f, 12f, 14f, 16f, 18f), values(ops.cumSum(x, 0)),
        )
        assertContentEquals(
            floatArrayOf(1f, 2f, 4f, 6f, 9f, 12f, 7f, 8f, 16f, 18f, 27f, 30f), values(ops.cumSum(x, 1)),
        )
        assertContentEquals(
            floatArrayOf(1f, 3f, 3f, 7f, 5f, 11f, 7f, 15f, 9f, 19f, 11f, 23f), values(ops.cumSum(x, 2)),
        )
        assertContentEquals(values(ops.cumSum(x, 1)), values(ops.cumSum(x, -2)))
        assertEquals(Shape(2, 3, 2), ops.cumSum(x, 1).shape)
    }

    @Test
    fun an_axis_of_length_one_keeps_the_values() {
        val x = floats(2, 1, 2, values = floatArrayOf(3f, -1f, 0f, 7f))
        assertContentEquals(floatArrayOf(3f, -1f, 0f, 7f), values(ops.cumSum(x, 1)))
    }

    @Test
    fun the_input_is_left_as_it_was() {
        val x = floats(3, values = floatArrayOf(1f, 1f, 1f))
        ops.cumSum(x, 0)
        assertContentEquals(floatArrayOf(1f, 1f, 1f), values(x))
    }

    @Test
    fun floats_are_summed_in_order() {
        // 1e8 + 1 is 1e8 in a float: summed from the start the ones are lost one by one, and
        // the last value is 1e8, not the 1e8 + 4 a sum that pairs the small values first gives.
        val r = values(ops.cumSum(floats(5, values = floatArrayOf(1e8f, 1f, 1f, 1f, 1f)), 0))
        assertContentEquals(floatArrayOf(1e8f, 1e8f, 1e8f, 1e8f, 1e8f), r)
        // The same along an axis that is not the last, which takes the other loop.
        val columns = values(ops.cumSum(floats(5, 1, values = floatArrayOf(1e8f, 1f, 1f, 1f, 1f)), 0))
        assertContentEquals(r, columns)
    }

    @Test
    fun integers_are_summed_as_integers() {
        val ints = ctx.fromIntArray<Int32, Int>(Shape(2, 3), Int32::class, intArrayOf(1, -2, 3, 10, 20, 30))
        assertEquals(listOf(1, -1, 2, 10, 30, 60), all(ops.cumSum(ints, 1)))
        assertEquals(listOf(1, -2, 3, 11, 18, 33), all(ops.cumSum(ints, 0)))
        // Beyond 2^53 a double no longer holds every integer.
        val big = 1L shl 53
        val longs = ctx.fromLongArray(Shape(2, 2), longArrayOf(big, 1L, 1L, 1L))
        assertEquals(listOf(big, big + 1, 1L, 2L), all(ops.cumSum(longs, 1)))
        assertEquals(listOf(big, 1L, big + 1, 2L), all(ops.cumSum(longs, 0)))
    }

    @Test
    fun an_axis_outside_the_rank_is_refused() {
        val x = floats(2, 2, values = floatArrayOf(1f, 2f, 3f, 4f))
        assertFailsWith<IllegalArgumentException> { ops.cumSum(x, 2) }
        assertFailsWith<IllegalArgumentException> { ops.cumSum(x, -3) }
    }
}
