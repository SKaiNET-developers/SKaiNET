package sk.ainet.lang.tensor.data

import sk.ainet.lang.memory.TernaryCodec
import sk.ainet.lang.types.Fp16Codec
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * The two places where a quantizer written in Kotlin can differ from ggml's reference by a byte:
 * a value halfway between two codes, and a block scale too small for a normal half float.
 * The whole comparison with llama.cpp is `checkQuantizeReference` of `skainet-test-groundtruth`
 * (suite TS-102); these cases are the same ones, small enough to run on every target.
 */
class GgmlQuantizerRoundingTest {

    @Test
    fun aHalfwayValueGoesAwayFromZero() {
        val expected = mapOf(
            0.5f to 1, -0.5f to -1, 1.5f to 2, -1.5f to -2, 2.5f to 3, -2.5f to -3,
            0.49999997f to 0, -0.49999997f to 0, 0.4f to 0, -0.6f to -1, 126.5f to 127, -126.5f to -127, 0f to 0,
        )
        for ((value, rounded) in expected) assertEquals(rounded, roundHalfAwayFromZero(value), "$value")
    }

    /** A block with 127 in it has the scale 1, so its values are the codes before rounding. */
    private fun blockOfScaleOne(vararg others: Float): FloatArray =
        FloatArray(32).also { block ->
            block[0] = 127f
            others.forEachIndexed { i, v -> block[1 + i] = v }
        }

    @Test
    fun q8_0RoundsLikeRoundf() {
        val bytes = Q8_0Quantizer.quantizeToBytes(blockOfScaleOne(-0.5f, 0.5f, -2.5f, 2.5f, -125.5f))
        // Two bytes of scale, then one code per value.
        assertEquals(listOf(127, -1, 1, -3, 3, -126), bytes.slice(2..7).map { it.toInt() })
    }

    @Test
    fun ternaryCodesRoundLikeLroundf() {
        // Scale 1: -0.5 becomes -1, 0.5 becomes 1, and 0.25 stays 0.
        val values = FloatArray(256).also { it[0] = 1f; it[1] = -0.5f; it[2] = 0.5f; it[3] = 0.25f }
        val decoded = TernaryCodec.decodeTq2_0(TernaryCodec.encodeTq2_0(values), values.size)
        assertEquals(listOf(1f, -1f, 1f, 0f), decoded.take(4))
    }

    @Test
    fun q4_0WritesASubnormalScaleRoundedToNearestEven() {
        // max = 8e-7, so d = -1e-7: below the smallest normal half float (6.1e-5).
        val block = FloatArray(32).also { it[0] = 8.0e-7f }
        val bytes = Q4_0Quantizer.quantizeToBytes(block)
        val half = (bytes[0].toInt() and 0xFF) or ((bytes[1].toInt() and 0xFF) shl 8)
        assertEquals(Fp16Codec.encode(8.0e-7f / -8f), half)
        // -1e-7 lies between the subnormals 1 * 2^-24 (5.96e-8) and 2 * 2^-24; the nearest is 2.
        assertEquals(0x8002, half)
    }
}
