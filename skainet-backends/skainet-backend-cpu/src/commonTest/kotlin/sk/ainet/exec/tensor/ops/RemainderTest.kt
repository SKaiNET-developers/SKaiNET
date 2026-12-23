package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/** `remainder` and `fmod` (#1788), against values worked out by hand. */
class RemainderTest {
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

    private val a = floatArrayOf(7f, -7f, 7f, -7f)
    private val b = floatArrayOf(3f, 3f, -3f, -3f)

    @Test
    fun remainder_has_the_sign_of_the_divisor() {
        assertContentEquals(floatArrayOf(1f, 2f, -2f, -1f), values(ops.remainder(floats(4, values = a), floats(4, values = b))))
        assertContentEquals(
            floatArrayOf(1.5f, 0.5f, -0.5f, -1.5f),
            values(ops.remainder(floats(4, values = floatArrayOf(5.5f, -5.5f, 5.5f, -5.5f)), floats(4, values = floatArrayOf(2f, 2f, -2f, -2f)))),
        )
    }

    @Test
    fun fmod_has_the_sign_of_the_dividend() {
        assertContentEquals(floatArrayOf(1f, -1f, 1f, -1f), values(ops.fmod(floats(4, values = a), floats(4, values = b))))
        assertContentEquals(
            floatArrayOf(1.5f, -1.5f, 1.5f, -1.5f),
            values(ops.fmod(floats(4, values = floatArrayOf(5.5f, -5.5f, 5.5f, -5.5f)), floats(4, values = floatArrayOf(2f, 2f, -2f, -2f)))),
        )
    }

    @Test
    fun a_multiple_of_the_divisor_gives_zero() {
        val x = floats(4, values = floatArrayOf(6f, -6f, 6f, -6f))
        val y = floats(4, values = b)
        // The zero has the sign of the divisor for remainder and of the dividend for fmod.
        assertContentEquals(floatArrayOf(0f, 0f, -0f, -0f), values(ops.remainder(x, y)))
        assertContentEquals(floatArrayOf(0f, -0f, 0f, -0f), values(ops.fmod(x, y)))
    }

    @Test
    fun a_float_divisor_of_zero_gives_nan_and_an_infinite_one_the_dividend() {
        val x = floats(2, values = floatArrayOf(5f, -5f))
        val zero = floats(2, values = floatArrayOf(0f, 0f))
        assertTrue(values(ops.remainder(x, zero)).all { it.isNaN() })
        assertTrue(values(ops.fmod(x, zero)).all { it.isNaN() })
        val infinite = floats(2, values = floatArrayOf(Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY))
        assertContentEquals(floatArrayOf(5f, -5f), values(ops.fmod(x, infinite)))
        assertContentEquals(floatArrayOf(5f, -5f), values(ops.remainder(x, infinite)))
    }

    @Test
    fun a_row_is_broadcast_against_a_grid() {
        val grid = floats(2, 3, values = floatArrayOf(7f, 8f, 9f, -7f, -8f, -9f))
        val row = floats(3, values = floatArrayOf(3f, 4f, 5f))
        val r = ops.remainder(grid, row)
        assertEquals(Shape(2, 3), r.shape)
        assertContentEquals(floatArrayOf(1f, 0f, 4f, 2f, 0f, 1f), values(r))
        assertContentEquals(floatArrayOf(1f, 0f, 4f, -1f, -0f, -4f), values(ops.fmod(grid, row)))
        // The other way round: the row is the dividend.
        assertContentEquals(floatArrayOf(3f, 4f, 5f, -4f, -4f, -4f), values(ops.remainder(row, grid)))
    }

    @Test
    fun integers_stay_integers() {
        val x = ctx.fromIntArray<Int32, Int>(Shape(4), Int32::class, intArrayOf(7, -7, 7, -7))
        val y = ctx.fromIntArray<Int32, Int>(Shape(4), Int32::class, intArrayOf(3, 3, -3, -3))
        assertEquals(listOf(1, 2, -2, -1), all(ops.remainder(x, y)))
        assertEquals(listOf(1, -1, 1, -1), all(ops.fmod(x, y)))
        // Beyond 2^53 a double no longer holds every integer: 2^53 + 1 is odd.
        val big = (1L shl 53) + 1
        val longs = ctx.fromLongArray(Shape(2), longArrayOf(big, -big))
        val two = ctx.fromLongArray(Shape(2), longArrayOf(2L, 2L))
        assertEquals(listOf(1L, 1L), all(ops.remainder(longs, two)))
        assertEquals(listOf(1L, -1L), all(ops.fmod(longs, two)))
    }

    @Test
    fun an_integer_divisor_of_zero_gives_the_dividend() {
        // The integer divide gives 0 for a divisor of zero, so a = (a / b) * b + remainder holds.
        val x = ctx.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(5, -5))
        val zero = ctx.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(0, 0))
        assertEquals(listOf(5, -5), all(ops.remainder(x, zero)))
        assertEquals(listOf(5, -5), all(ops.fmod(x, zero)))
        val longs = ctx.fromLongArray(Shape(2), longArrayOf(5L, -5L))
        val longZero = ctx.fromLongArray(Shape(2), longArrayOf(0L, 0L))
        assertEquals(listOf(5L, -5L), all(ops.remainder(longs, longZero)))
        assertEquals(listOf(5L, -5L), all(ops.fmod(longs, longZero)))
    }

    @Test
    fun the_two_forms_agree_with_their_definitions_on_a_grid_of_values() {
        val xs = FloatArray(41 * 9) { (it / 9 - 20) * 0.75f }
        val ys = FloatArray(41 * 9) { floatArrayOf(-4f, -2.5f, -1f, -0.5f, 0.5f, 1f, 2.5f, 3f, 4f)[it % 9] }
        val x = floats(41, 9, values = xs)
        val y = floats(41, 9, values = ys)
        val remainder = values(ops.remainder(x, y))
        val fmod = values(ops.fmod(x, y))
        for (i in xs.indices) {
            // Every value here is a multiple of 0.25, so the definitions are exact in doubles.
            val q = xs[i].toDouble() / ys[i]
            // Compared as numbers: the sign of a zero is the subject of another test.
            assertTrue((xs[i] - kotlin.math.floor(q) * ys[i]).toFloat() == remainder[i], "remainder(${xs[i]}, ${ys[i]}) = ${remainder[i]}")
            assertTrue((xs[i] - kotlin.math.truncate(q) * ys[i]).toFloat() == fmod[i], "fmod(${xs[i]}, ${ys[i]}) = ${fmod[i]}")
        }
    }

    @Test
    fun fmod_is_the_remainder_of_the_language_to_the_last_bit() {
        // The kernel does not call `%` for an ordinary quotient; it has to give the same bits.
        val special = floatArrayOf(
            0f, -0f, 1f, -1f, 0.1f, 0.3f, 3f, 7f, 2.5f, 1e-45f, 1e-40f, 1.17549435E-38f, 1e-10f, 1e10f, 16777215f, 16777216f,
            Float.MAX_VALUE, -Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
        )
        val xs = mutableListOf<Float>()
        val ys = mutableListOf<Float>()
        for (x in special) for (y in special) { xs += x; ys += y }
        val random = kotlin.random.Random(1788)
        repeat(60_000) {
            when (it % 4) {
                // Any two floats; ordinary values; exact multiples; multiples with a quotient up to 2^27.
                0 -> { xs += Float.fromBits(random.nextInt()); ys += Float.fromBits(random.nextInt()) }
                1 -> { xs += (random.nextFloat() - 0.5f) * 2000f; ys += (random.nextFloat() - 0.5f) * 20f }
                2 -> { val y = (random.nextInt(2000) - 1000) / 8f; xs += y * random.nextInt(-100000, 100000); ys += y }
                else -> { val y = Float.fromBits(random.nextInt()); xs += y * random.nextInt(1, 1 shl 24) * (1 + random.nextInt(8)); ys += y }
            }
        }
        val dividend = floats(xs.size, values = xs.toFloatArray())
        val divisor = floats(ys.size, values = ys.toFloatArray())
        val got = values(ops.fmod(dividend, divisor))
        // The operands as the tensors hold them: on JS a Float in a list is a double, which is
        // rounded to 32 bits only when it is stored in the tensor.
        val storedX = values(dividend)
        val storedY = values(divisor)
        var wrong = 0
        var first = ""
        for (i in storedX.indices) {
            val expected = storedX[i] % storedY[i]
            val same = expected.toRawBits() == got[i].toRawBits() || (expected.isNaN() && got[i].isNaN())
            if (!same) { wrong++; if (first.isEmpty()) first = "${storedX[i]} % ${storedY[i]} is $expected, got ${got[i]} ($wrong of ${storedX.size})" }
        }
        assertEquals(0, wrong, first)
    }
}
