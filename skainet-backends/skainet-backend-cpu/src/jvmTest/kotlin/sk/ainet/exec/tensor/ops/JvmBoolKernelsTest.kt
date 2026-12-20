package sk.ainet.exec.tensor.ops

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals

/**
 * The Vector API kernels of [JvmBoolKernels] against the scalar ones of [BoolKernels], which
 * they must agree with byte for byte: at every length around a vector width, at offsets into
 * all three arrays, and without touching anything outside the run.
 */
class JvmBoolKernelsTest {
    private val lengths = (0..70).toList() + listOf(127, 128, 129, 1000)
    private val special = floatArrayOf(0f, -0f, 1f, -1f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.MIN_VALUE)

    private fun values(count: Int, random: Random): FloatArray = FloatArray(count) {
        if (random.nextInt(4) == 0) special[random.nextInt(special.size)] else random.nextInt(-2, 3).toFloat()
    }

    /** Bytes that are true in more ways than 1: any value but 0. */
    private fun bytes(count: Int, random: Random): ByteArray = ByteArray(count) {
        if (random.nextBoolean()) 0 else random.nextInt(-128, 128).toByte()
    }

    @Test
    fun where_agrees_with_the_scalar_kernel_for_rows_and_single_values() {
        val random = Random(2)
        for (n in lengths) {
            val condition = bytes(n + 4, random)
            val a = values(n + 3, random)
            val b = values(n + 5, random)
            for (sa in 0..1) for (sb in 0..1) {
                val expected = FloatArray(n + 11) { 7f }
                val actual = FloatArray(n + 11) { 7f }
                BoolKernels.selectFloats(condition, 4, a, 3, sa, b, 5, sb, expected, 2, n)
                JvmBoolKernels.selectFloats(condition, 4, a, 3, sa, b, 5, sb, actual, 2, n)
                assertContentEquals(expected.map { it.toRawBits() }, actual.map { it.toRawBits() }, "steps $sa and $sb, $n elements")
            }
        }
    }

    @Test
    fun logic_agrees_with_the_scalar_kernels() {
        val random = Random(3)
        for (n in lengths) {
            val a = bytes(n + 3, random)
            val b = bytes(n + 5, random)
            for (op in Logic.entries) {
                val expected = ByteArray(n + 11) { 7 }
                val actual = ByteArray(n + 11) { 7 }
                BoolKernels.logic(op, a, 3, b, 5, expected, 2, n)
                JvmBoolKernels.logic(op, a, 3, b, 5, actual, 2, n)
                assertContentEquals(expected, actual, "$op, $n elements")
            }
            val expected = ByteArray(n + 11) { 7 }
            val actual = ByteArray(n + 11) { 7 }
            BoolKernels.not(a, 3, expected, 2, n)
            JvmBoolKernels.not(a, 3, actual, 2, n)
            assertContentEquals(expected, actual, "not, $n elements")
        }
    }
}
