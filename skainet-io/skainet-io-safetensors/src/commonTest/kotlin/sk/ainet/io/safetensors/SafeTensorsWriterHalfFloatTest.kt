package sk.ainet.io.safetensors

import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * `tensorF16` writes the half float NumPy writes for the same FP32 value: rounded to nearest, a
 * tie to the even neighbour. The expected bits are NumPy's (`float32.astype(float16)`, 2.4.4).
 * The writer once truncated, so every value that should round up was one step too low.
 */
class SafeTensorsWriterHalfFloatTest {

    /** FP32 bits to the half-float bits NumPy converts them to. */
    private val numpy: List<Pair<Int, Int>> = listOf(
        0x3FFFFFFF to 0x4000,           // 1.9999999: rounds up into the next power of two
        0x3F800400 to 0x3C00,           // 1.0001221: below halfway
        0x3F800C00 to 0x3C00,           // 1.0003662: below halfway
        0x3F801000 to 0x3C00,           // 1.0004883: a tie, to the even neighbour
        0x3DCCCCCD to 0x2E66,           // 0.1: rounds up
        0xBEAAAAAB.toInt() to 0xB555,   // -0.33333334
        0x477FE000 to 0x7BFF,           // 65504, the largest half float
        0x477FF000 to 0x7C00,           // 65520: halfway to the next step, which is infinity
        0x33000000 to 0x0000,           // half the smallest subnormal: a tie, to zero
        0x33000001 to 0x0001,           // just above it: the smallest subnormal
        0x38800000 to 0x0400,           // the smallest normal half float
        0x387FC000 to 0x03FF,           // just below it: a subnormal
        0x00000001 to 0x0000,           // the smallest FP32 subnormal
        0x80000000.toInt() to 0x8000,   // -0
        0x7F800000 to 0x7C00,           // infinity
        0x40490FDB to 0x4248,           // pi
    )

    @Test
    fun f16BytesAreTheHalfFloatsNumPyWrites() {
        val values = FloatArray(numpy.size) { Float.fromBits(numpy[it].first) }
        val bytes = SafeTensorsWriter.floatArrayToF16Bytes(values)
        for ((i, pair) in numpy.withIndex()) {
            val half = (bytes[2 * i].toInt() and 0xFF) or ((bytes[2 * i + 1].toInt() and 0xFF) shl 8)
            assertEquals(pair.second, half, "FP32 bits 0x${pair.first.toUInt().toString(16)}")
        }
    }
}
