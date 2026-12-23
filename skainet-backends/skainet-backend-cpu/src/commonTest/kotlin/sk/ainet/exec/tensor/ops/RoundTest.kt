package sk.ainet.exec.tensor.ops

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertSame
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * `round` on every tier (#1787): a half goes to the even neighbour, and what is whole, infinite
 * or not a number stays as it is, down to the sign of a zero. The Apple tier rounds through
 * vForce and has to give what the plain loop gives.
 */
class RoundTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops = ctx.ops

    /** NaN as one value, every other float by its bits: -0.0 is not 0.0 here. */
    private fun bits(values: FloatArray): List<Int> = values.map { if (it.isNaN()) Int.MIN_VALUE + 1 else it.toRawBits() }

    private fun round(values: FloatArray, shape: Shape = Shape(values.size)): FloatArray =
        ops.round(ctx.fromFloatArray<FP32, Float>(shape, FP32::class, values)).data.copyToFloatArray()

    @Test
    fun a_half_goes_to_the_even_neighbour() {
        val values = floatArrayOf(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, -0.5f, -1.5f, -2.5f, -3.5f, 8388606.5f, 8388607.5f)
        val expected = floatArrayOf(0f, 2f, 2f, 4f, 4f, -0f, -2f, -2f, -4f, 8388606f, 8388608f)
        assertContentEquals(bits(expected), bits(round(values)))
    }

    @Test
    fun the_nearest_whole_number_everywhere_else() {
        val values = floatArrayOf(0.49999997f, 0.50000006f, 1.4999999f, 1.5000001f, -0.49999997f, -0.50000006f, 2.3f, -2.7f, 1e-30f, -1e-30f)
        val expected = floatArrayOf(0f, 1f, 1f, 2f, -0f, -1f, 2f, -3f, 0f, -0f)
        assertContentEquals(bits(expected), bits(round(values)))
    }

    @Test
    fun whole_infinite_and_not_a_number_stay_as_they_are() {
        val values = floatArrayOf(
            0f, -0f, 1f, -1f, 8388608f, -8388608f, 16777216f, 2147483648f, -2147483648f, 3e9f, -3e9f, 1e30f,
            Float.MAX_VALUE, -Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
        )
        assertContentEquals(bits(values), bits(round(values)))
    }

    @Test
    fun many_values_in_a_grid_agree_with_the_rule() {
        // Enough values for a vector kernel to take its main loop and its tail, with halves among them.
        val random = Random(1787)
        val values = FloatArray(4 * 259) { if (it % 7 == 0) (random.nextInt(-50, 50) + 0.5f) else (random.nextFloat() - 0.5f) * 200f }
        val expected = FloatArray(values.size) {
            val v = values[it]
            val down = kotlin.math.floor(v)
            val rest = v - down
            val nearest = when {
                rest < 0.5f -> down
                rest > 0.5f -> down + 1f
                else -> if (down.toInt() % 2 == 0) down else down + 1f
            }
            // A value in (-0.5, 0) rounds to -0: the sign of the value stays.
            if (nearest == 0f && v < 0f) -0f else nearest
        }
        val result = ops.round(ctx.fromFloatArray<FP32, Float>(Shape(4, 259), FP32::class, values))
        assertEquals(Shape(4, 259), result.shape)
        assertContentEquals(bits(expected), bits(result.data.copyToFloatArray()))
    }

    @Test
    fun integers_are_whole_already() {
        val values = intArrayOf(-3, 0, 7, Int.MAX_VALUE)
        val x = ctx.fromIntArray<Int32, Int>(Shape(4), Int32::class, values)
        assertContentEquals(values.toList(), ops.round(x).data.let { d -> List(4) { d.get(it) as Int } })
        val longs = longArrayOf(-3L, 0L, (1L shl 53) + 1L)
        val y = ops.round(ctx.fromLongArray(Shape(3), longs))
        assertContentEquals(longs.toList(), List(3) { y.data.get(it) as Long })
    }
}
