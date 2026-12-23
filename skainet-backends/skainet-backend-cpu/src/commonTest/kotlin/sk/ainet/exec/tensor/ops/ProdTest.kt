package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/** `prod`, the product of the elements (#1789), against values worked out by hand. */
class ProdTest {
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
    fun every_element_and_the_shapes_of_sum() {
        val x = floats(2, 3, values = floatArrayOf(1f, 2f, 3f, 4f, 0.5f, -1f))
        val whole = ops.prod(x, null)
        assertEquals(ops.sum(x, null).shape, whole.shape)
        assertContentEquals(floatArrayOf(-12f), values(whole))
        val rows = ops.prod(x, 1)
        assertEquals(Shape(2), rows.shape)
        assertContentEquals(floatArrayOf(6f, -2f), values(rows))
        assertContentEquals(floatArrayOf(6f, -2f), values(ops.prod(x, -1)))
        val columns = ops.prod(x, 0)
        assertEquals(Shape(3), columns.shape)
        assertContentEquals(floatArrayOf(4f, 1f, -3f), values(columns))
        assertContentEquals(floatArrayOf(4f, 1f, -3f), values(ops.prod(x, -2)))
    }

    @Test
    fun a_middle_axis() {
        // [2, 3, 2]
        val x = floats(2, 3, 2, values = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f, -1f, 0.5f, 2f, 2f, 3f, 4f))
        val r = ops.prod(x, 1)
        assertEquals(Shape(2, 2), r.shape)
        assertContentEquals(floatArrayOf(15f, 48f, -6f, 4f), values(r))
    }

    @Test
    fun zeros_and_signs() {
        val x = floats(3, 3, values = floatArrayOf(2f, 0f, 4f, 0f, 5f, 0f, -1f, -2f, -3f))
        assertContentEquals(floatArrayOf(0f, 0f, -6f), values(ops.prod(x, 1)))
        // Zero with the sign of the product of the signs: three negative values here.
        assertContentEquals(floatArrayOf(-0f), values(ops.prod(x, null)))
        // An odd number of negative values gives a negative product, an even number a positive one.
        assertContentEquals(floatArrayOf(-6f), values(ops.prod(floats(3, values = floatArrayOf(-1f, -2f, -3f)), 0)))
        assertContentEquals(floatArrayOf(2f), values(ops.prod(floats(2, values = floatArrayOf(-1f, -2f)), 0)))
    }

    @Test
    fun an_axis_of_length_one_keeps_the_values() {
        val x = floats(2, 1, 2, values = floatArrayOf(3f, -1f, 0f, 7f))
        val r = ops.prod(x, 1)
        assertEquals(Shape(2, 2), r.shape)
        assertContentEquals(floatArrayOf(3f, -1f, 0f, 7f), values(r))
    }

    @Test
    fun the_product_over_no_element_is_one() {
        val empty = floats(2, 0, values = FloatArray(0))
        assertContentEquals(floatArrayOf(1f, 1f), values(ops.prod(empty, 1)))
        assertContentEquals(floatArrayOf(1f), values(ops.prod(empty, null)))
    }

    @Test
    fun nan_and_infinity_follow_the_multiplication() {
        assertTrue(values(ops.prod(floats(3, values = floatArrayOf(1f, Float.NaN, 2f)), 0))[0].isNaN())
        assertEquals(Float.NEGATIVE_INFINITY, values(ops.prod(floats(2, values = floatArrayOf(Float.POSITIVE_INFINITY, -2f)), 0))[0])
        assertTrue(values(ops.prod(floats(2, values = floatArrayOf(Float.POSITIVE_INFINITY, 0f)), 0))[0].isNaN())
    }

    @Test
    fun integers_are_multiplied_as_integers() {
        val ints = ctx.fromIntArray<Int32, Int>(Shape(2, 3), Int32::class, intArrayOf(2, -3, 4, 7, 0, 9))
        assertEquals(listOf(-24, 0), all(ops.prod(ints, 1)))
        assertEquals(listOf(14, 0, 36), all(ops.prod(ints, 0)))
        assertEquals(listOf(0), all(ops.prod(ints, null)))
        // Beyond 2^53, where a double no longer holds every integer: 3037000500 * 3037000499.
        val longs = ctx.fromLongArray(Shape(2, 2), longArrayOf(3037000500L, 3037000499L, 3L, -5L))
        assertEquals(listOf(9223372033963249500L, -15L), all(ops.prod(longs, 1)))
        assertEquals(listOf(9111001500L, -15185002495L), all(ops.prod(longs, 0)))
        // Past the end of the range a product wraps around, as a Long does.
        val wide = ctx.fromLongArray(Shape(2), longArrayOf(Long.MAX_VALUE, 2L))
        assertEquals(listOf(Long.MAX_VALUE * 2L), all(ops.prod(wide, null)))
    }

    @Test
    fun an_axis_outside_the_rank_is_refused() {
        val x = floats(2, 2, values = floatArrayOf(1f, 2f, 3f, 4f))
        assertFailsWith<IllegalArgumentException> { ops.prod(x, 2) }
        assertFailsWith<IllegalArgumentException> { ops.prod(x, -3) }
    }
}
