package sk.ainet.exec.tensor.ops

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * `floor` and `ceil` on every tier against `kotlin.math`, bit for bit: the JVM tier rounds
 * through an int and the Apple tier through vForce, and both have to keep what the plain loop
 * keeps, down to the sign of a zero.
 */
class FloorCeilTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops = ctx.ops

    private val special = floatArrayOf(
        0f, -0f, 0.5f, -0.5f, 1f, -1f, 1.5f, -1.5f, 0.99999994f, -0.99999994f, Float.MIN_VALUE, -Float.MIN_VALUE,
        8388607.5f, -8388607.5f, 8388608f, -8388608f, 16777216f, 2147483648f, -2147483648f, 3e9f, -3e9f, 1e30f, -1e30f,
        Float.MAX_VALUE, -Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
    )

    /** NaN as one value, every other float by its bits: -0.0 is not 0.0 here. */
    private fun bits(values: FloatArray): List<Int> = values.map { if (it.isNaN()) Int.MIN_VALUE + 1 else it.toRawBits() }

    private fun check(values: FloatArray, shape: Shape = Shape(values.size)) {
        val x = ctx.fromFloatArray<FP32, Float>(shape, FP32::class, values)
        val floor = ops.floor(x)
        val ceil = ops.ceil(x)
        assertEquals(shape, floor.shape)
        assertEquals(shape, ceil.shape)
        assertContentEquals(
            bits(FloatArray(values.size) { kotlin.math.floor(values[it]) }), bits(floor.data.copyToFloatArray()),
            "floor of ${values.size} values",
        )
        assertContentEquals(
            bits(FloatArray(values.size) { kotlin.math.ceil(values[it]) }), bits(ceil.data.copyToFloatArray()),
            "ceil of ${values.size} values",
        )
    }

    @Test
    fun special_values_round_as_kotlin_math_rounds_them() {
        check(special)
        // One at a time as well: a vector kernel takes a short array through its scalar tail.
        for (value in special) check(floatArrayOf(value))
    }

    @Test
    fun every_length_around_a_vector_width_agrees_with_kotlin_math() {
        val random = Random(7)
        for (n in (1..70).toList() + listOf(127, 128, 129, 1000)) {
            check(
                FloatArray(n) {
                    when (random.nextInt(6)) {
                        0 -> special[random.nextInt(special.size)]
                        1 -> random.nextInt(-5, 6).toFloat()
                        else -> (random.nextFloat() - 0.5f) * 2000f
                    }
                },
            )
        }
    }

    @Test
    fun a_tensor_of_higher_rank_keeps_its_shape() {
        check(FloatArray(24) { it * 0.37f - 4f }, Shape(2, 3, 4))
    }

    @Test
    fun a_tensor_without_elements_stays_empty() {
        val empty = ctx.fromFloatArray<FP32, Float>(Shape(0, 3), FP32::class, FloatArray(0))
        assertEquals(Shape(0, 3), ops.floor(empty).shape)
        assertEquals(Shape(0, 3), ops.ceil(empty).shape)
    }

    @Test
    fun whole_numbers_of_an_integer_type_stay_as_they_are() {
        val ints = ctx.fromIntArray<Int32, Int>(Shape(4), Int32::class, intArrayOf(-3, 0, 7, Int.MAX_VALUE))
        val expected = listOf(-3, 0, 7, Int.MAX_VALUE)
        assertEquals(expected, List(4) { ops.floor(ints).data.get(it) })
        assertEquals(expected, List(4) { ops.ceil(ints).data.get(it) })
        assertTrue(ops.floor(ints).dtype == Int32::class)
    }
}
