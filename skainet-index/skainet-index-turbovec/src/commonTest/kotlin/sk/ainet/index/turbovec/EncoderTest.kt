package sk.ainet.index.turbovec

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Bit-exact parity of the encoder with turbovec 1.1.2 (upstream commit c3b043b).
 *
 * *Upstream golden*: the `calibration`, `codes` and `scales` columns of the eight rows in
 * `tests/encode_fingerprint.rs`, for the fixture of `tests/common/fingerprint.rs` (2000 rows
 * from a 64-bit LCG, calibrated from all of them). Upstream's CI asserts these on Linux x86_64,
 * macOS aarch64 and Windows x86_64. The `boundaries` and `centroids` columns are covered by
 * [LloydMaxCodebookTest]; the `file` column is the container format and is not ported yet.
 *
 * *Generated*: hashes printed by a Rust program calling the same crate on one Linux machine,
 * for small dims, small samples and rows the fixture does not contain.
 */
class EncoderTest {

    // ---- fixture of tests/common/fingerprint.rs --------------------------------------------

    private fun lcgVectors(n: Int, dim: Int, seed: ULong): FloatArray {
        var state = seed or 1uL
        return FloatArray(n * dim) {
            state = state * 6364136223846793005uL + 1442695040888963407uL
            ((state shr 32).toLong().toDouble() / 2147483648.0 - 1.0).toFloat()
        }
    }

    private fun cellSeed(dim: Int, bits: Int): ULong = 0x7B00000uL xor (dim.toULong() shl 8) xor bits.toULong()

    private fun fnv1a(bytes: ByteArray): ULong {
        var h = 0xcbf29ce484222325uL
        for (b in bytes) {
            h = h xor (b.toInt() and 0xFF).toULong()
            h *= 0x00000100000001b3uL
        }
        return h
    }

    private fun fnv1a(values: FloatArray): ULong {
        val bytes = ByteArray(values.size * 4)
        for (i in values.indices) {
            val bits = values[i].toRawBits()
            for (k in 0 until 4) bytes[4 * i + k] = (bits ushr (8 * k)).toByte()
        }
        return fnv1a(bytes)
    }

    private class Encoded(val calibration: Calibration?, val packed: ByteArray, val scales: FloatArray)

    private fun encode(encoder: Encoder, vectors: FloatArray, n: Int, calibrate: Boolean): Encoded {
        val calibration = if (calibrate) encoder.fitCalibration(vectors, n) else null
        val packed = ByteArray(n * encoder.bytesPerRow)
        val scales = FloatArray(n)
        encoder.encode(vectors, n, calibration, packed, 0, scales, 0)
        return Encoded(calibration, packed, scales)
    }

    private fun checkUpstream(dim: Int, bits: Int, calibration: ULong, codes: ULong, scales: ULong) {
        val n = 2000
        val encoder = Encoder(dim, bits)
        val got = encode(encoder, lcgVectors(n, dim, cellSeed(dim, bits)), n, calibrate = true)
        val cal = got.calibration!!
        assertEquals(calibration, fnv1a(cal.shift + cal.scale), "calibration dim=$dim bits=$bits")
        assertEquals(codes, fnv1a(got.packed), "codes dim=$dim bits=$bits")
        assertEquals(scales, fnv1a(got.scales), "scales dim=$dim bits=$bits")
    }

    // ---- upstream golden: one test per cell, so a slow target does not hit a per-test limit --

    @Test fun upstreamCell200x2() = checkUpstream(200, 2, 0x1974331dac161d9buL, 0x122b777da643eba6uL, 0x467e7fc11cbd63c8uL)
    @Test fun upstreamCell600x3() = checkUpstream(600, 3, 0x45a9253a5394ef8euL, 0x2ade4149a0363781uL, 0x1f1a60f658173d8duL)
    @Test fun upstreamCell768x4() = checkUpstream(768, 4, 0x675c5a5d5de10558uL, 0x2b6e66a18e412461uL, 0xe19782114e0d4434uL)
    @Test fun upstreamCell1000x4() = checkUpstream(1000, 4, 0xe2a3800eca61b130uL, 0xe02d8df20dcb1ddeuL, 0xd0700a74a602a059uL)
    @Test fun upstreamCell1024x3() = checkUpstream(1024, 3, 0x570b4b3ef83a267duL, 0x06a3982646ab3fb9uL, 0x647e88ac939e606euL)
    @Test fun upstreamCell1536x2() = checkUpstream(1536, 2, 0x5d9700e531f98c58uL, 0x65d6c36402627280uL, 0xd71c40bb564b1fcfuL)
    @Test fun upstreamCell1536x4() = checkUpstream(1536, 4, 0x90eec90ef20017f3uL, 0xe06d3facabb1be0euL, 0x9023d9253dbebb3auL)
    @Test fun upstreamCell3072x4() = checkUpstream(3072, 4, 0x8bb12d4a388dfa70uL, 0x2dbc750011989ee3uL, 0xc2155ee6e517cceduL)

    // ---- generated from the Rust crate -----------------------------------------------------

    /**
     * [calibration], [codes], [scales]: the first [n] fixture rows, calibrated from themselves.
     * [rawCodes], [rawScales]: the same rows without a calibration, after [specialRows].
     */
    private class Small(
        val dim: Int, val bits: Int, val n: Int, val calibration: ULong, val codes: ULong,
        val scales: ULong, val rawCodes: ULong, val rawScales: ULong,
    )

    private val small = listOf(
        Small(8, 2, 300, 0xb08e8111642092e1uL, 0xfafff1cc5f4e92cbuL, 0x2cda62639d975e59uL, 0xf7cced5da3b9ca4duL, 0x6b15aa463d1be914uL),
        Small(8, 3, 300, 0x6bb17c8d57aeb9cbuL, 0xc80826614069d81buL, 0xaaa1bd8d3b93effbuL, 0xd85303f352cad8aduL, 0x6db57fcbed0a5554uL),
        Small(8, 4, 300, 0xc378b8293f31cbabuL, 0x14949a66505c44dfuL, 0x5bbca100b3ab6521uL, 0xe1a13866cf0a436cuL, 0x6a9ff012fe62c03duL),
        Small(16, 4, 50, 0x25c90856132e8129uL, 0xa83d673a2df255abuL, 0x6e8e16e2b538b6a4uL, 0xdb22669cbf26c392uL, 0xe0ef35c128ac6389uL),
        Small(64, 3, 300, 0x64767060cabbcf93uL, 0x5321d71da70b8a37uL, 0xea6af2f767e7b9fbuL, 0x544fcba4c81e7a44uL, 0x8c5a1eb0f0fd150cuL),
        Small(128, 4, 300, 0x07481f3ccf4ca241uL, 0x01ddb3312ed9987fuL, 0x82a6ad12b2d21fbfuL, 0x1899805b1901ca95uL, 0x95a7fcc66030ad8cuL),
        Small(160, 2, 100, 0xa35bf37e33942e45uL, 0x5f187bf1fb975106uL, 0x06d2010ba92e077auL, 0x8cb98e62d24fd3e2uL, 0x78e668d96f80d128uL),
        Small(168, 4, 100, 0x40339be1894bd8b4uL, 0xb12a2899d4ab512fuL, 0x196a71df93852cf1uL, 0xcfcdfb35fec112a9uL, 0xd97608ec9eff8266uL),
        // Two rows: the smallest sample a calibration accepts.
        Small(200, 2, 2, 0x04616f0be7ced823uL, 0x2829258cf38463d7uL, 0x038969e8049896f6uL, 0xefa16e03c2add233uL, 0x707b86ba8b6ad54cuL),
        Small(1024, 4, 40, 0x60e306ba9c1d38aeuL, 0xd8b3fe5c5a1d4012uL, 0x10bcade45dbc6e2auL, 0x4eddb03cfafb8bf2uL, 0x931c9834db8adbceuL),
    )

    /** Row 0 all zero, row 1 times 1e-3; with more than three rows, row 2 times 1e6 and row 3 = e_0. */
    private fun specialRows(vectors: FloatArray, n: Int, dim: Int): FloatArray {
        val u = vectors.copyOf()
        val milli = f32(1e-3f)
        for (j in 0 until dim) {
            u[j] = 0.0f
            u[dim + j] = u[dim + j] * milli
        }
        if (n > 3) for (j in 0 until dim) {
            u[2 * dim + j] = u[2 * dim + j] * 1e6f
            u[3 * dim + j] = if (j == 0) 1.0f else 0.0f
        }
        return u
    }

    @Test
    fun generatedSmallCellsCalibrated() {
        for (s in small) {
            val encoder = Encoder(s.dim, s.bits)
            val got = encode(encoder, lcgVectors(s.n, s.dim, cellSeed(s.dim, s.bits)), s.n, calibrate = true)
            val tag = "dim=${s.dim} bits=${s.bits} n=${s.n}"
            assertEquals(s.calibration, fnv1a(got.calibration!!.shift + got.calibration.scale), "calibration $tag")
            assertEquals(s.codes, fnv1a(got.packed), "codes $tag")
            assertEquals(s.scales, fnv1a(got.scales), "scales $tag")
        }
    }

    @Test
    fun generatedSmallCellsUncalibratedWithSpecialRows() {
        for (s in small) {
            val encoder = Encoder(s.dim, s.bits)
            val rows = specialRows(lcgVectors(s.n, s.dim, cellSeed(s.dim, s.bits)), s.n, s.dim)
            val got = encode(encoder, rows, s.n, calibrate = false)
            val tag = "dim=${s.dim} bits=${s.bits} n=${s.n}"
            assertEquals(s.rawCodes, fnv1a(got.packed), "codes $tag")
            assertEquals(s.rawScales, fnv1a(got.scales), "scales $tag")
            assertEquals(0.0f, got.scales[0], "a zero row has scale 0, $tag")
        }
    }

    @Test
    fun rawValuesOfTheSmallestCell() {
        // Readable on failure, where a hash is not. dim 8, 2 bits, 300 rows.
        val encoder = Encoder(8, 2)
        val vectors = lcgVectors(300, 8, cellSeed(8, 2))
        val got = encode(encoder, vectors, 300, calibrate = true)
        assertEquals(
            listOf(3156412160u, 3173909328u, 3169019632u, 3160033824u, 1016120000u, 1028043432u, 1025869056u, 988708352u),
            got.calibration!!.shift.map { it.toRawBits().toUInt() }, "shift",
        )
        assertEquals(
            listOf(1065093804u, 1065435647u, 1065980291u, 1065143888u, 1065967475u, 1065602920u, 1065426645u, 1063536985u),
            got.calibration.scale.map { it.toRawBits().toUInt() }, "scale",
        )
        assertEquals(listOf(96, 90, 121, 144, 247, 96), got.packed.take(6).map { it.toInt() and 0xFF }, "codes")
        assertEquals(
            listOf(1065828173u, 1071218061u, 1072414102u),
            got.scales.take(3).map { it.toRawBits().toUInt() }, "scales",
        )

        val raw = encode(encoder, specialRows(vectors, 300, 8), 300, calibrate = false)
        assertEquals(listOf(255, 0, 121, 144, 243, 96, 60, 194), raw.packed.take(8).map { it.toInt() and 0xFF }, "raw codes")
        assertEquals(
            listOf(0u, 988322223u, 1237981024u, 1069771993u),
            raw.scales.take(4).map { it.toRawBits().toUInt() }, "raw scales",
        )
    }

    // ---- properties ------------------------------------------------------------------------

    @Test
    fun rowsEncodeTheSameAloneAndInABatch() {
        val (dim, bits, n) = Triple(200, 3, 40)
        val encoder = Encoder(dim, bits)
        val vectors = lcgVectors(n, dim, 99uL)
        val calibration = encoder.fitCalibration(vectors, n)

        val packed = ByteArray(n * encoder.bytesPerRow)
        val scales = FloatArray(n)
        encoder.encode(vectors, n, calibration, packed, 0, scales, 0)

        // Row by row, into the middle of larger buffers.
        val packed2 = ByteArray((n + 2) * encoder.bytesPerRow)
        val scales2 = FloatArray(n + 2)
        for (i in 0 until n) {
            val row = vectors.copyOfRange(i * dim, (i + 1) * dim)
            encoder.encode(row, 1, calibration, packed2, (i + 1) * encoder.bytesPerRow, scales2, i + 1)
        }
        assertContentEquals(packed, packed2.copyOfRange(encoder.bytesPerRow, (n + 1) * encoder.bytesPerRow))
        assertContentEquals(scales.map { it.toRawBits() }, scales2.copyOfRange(1, n + 1).map { it.toRawBits() })
    }

    @Test
    fun anIdentityCalibrationEncodesLikeNone() {
        val (dim, bits, n) = Triple(64, 4, 30)
        val encoder = Encoder(dim, bits)
        val vectors = lcgVectors(n, dim, 5uL)
        val a = encode(encoder, vectors, n, calibrate = false)
        val packed = ByteArray(n * encoder.bytesPerRow)
        val scales = FloatArray(n)
        encoder.encode(vectors, n, Calibration(FloatArray(dim), FloatArray(dim) { 1.0f }), packed, 0, scales, 0)
        assertContentEquals(a.packed, packed)
        assertContentEquals(a.scales.map { it.toRawBits() }, scales.map { it.toRawBits() })
    }

    @Test
    fun scaleIsTheNormForAGoodReconstruction() {
        // scale = norm / <unit vector, reconstruction>; for 4 bits the inner product is near 1.
        val (dim, bits, n) = Triple(768, 4, 20)
        val encoder = Encoder(dim, bits)
        val vectors = lcgVectors(n, dim, 11uL)
        val got = encode(encoder, vectors, n, calibrate = false)
        for (i in 0 until n) {
            val norm = encoder.norm(vectors, i * dim)
            val ratio = got.scales[i] / norm
            assertTrue(ratio > 0.95f && ratio < 1.1f, "row $i: scale ${got.scales[i]} norm $norm")
        }
    }

    @Test
    fun normUsesEightChains() {
        // Squares: 1e8 in chain 0, where one f32 step is 8. A 4 added to the same chain is a tie
        // and rounds back to 1e8. Fours in chains 1..7 survive:
        // ((1e8 + 4) + (4 + 4)) + ((4 + 4) + (4 + 4)) = 1e8 + 8 + 16.
        // A single running sum would lose every 4 and give 1e4 for both rows.
        val encoder = Encoder(16, 2)
        val sameChain = FloatArray(16).also { it[0] = 1e4f; it[8] = 2.0f }
        val otherChains = FloatArray(16) { if (it == 0) 1e4f else if (it < 8) 2.0f else 0.0f }
        assertEquals(1e4f, encoder.norm(sameChain, 0))
        // Built by exact additions: Kotlin/JS writes a literal like 100000024.0f as its shortest
        // decimal, 1.0000002E8, which is a different number in 64 bits.
        val sum = f32(f32(1e8f + 8.0f) + 16.0f)
        assertEquals(f32(kotlin.math.sqrt(sum)), encoder.norm(otherChains, 0))
        assertTrue(encoder.norm(otherChains, 0) > 1e4f)
    }

    @Test
    fun rejectsBadArguments() {
        val encoder = Encoder(16, 2)
        assertFailsWith<IllegalArgumentException> { encoder.fitCalibration(FloatArray(16), 1) }
        assertFailsWith<IllegalArgumentException> { encoder.fitCalibration(FloatArray(16), 2) }
        assertFailsWith<IllegalArgumentException> {
            encoder.encode(FloatArray(32), 2, null, ByteArray(encoder.bytesPerRow), 0, FloatArray(2), 0)
        }
        assertFailsWith<IllegalArgumentException> {
            encoder.encode(FloatArray(32), 2, null, ByteArray(2 * encoder.bytesPerRow), 0, FloatArray(1), 0)
        }
        assertFailsWith<IllegalArgumentException> {
            encoder.encode(FloatArray(16), 1, Calibration(FloatArray(8), FloatArray(8)), ByteArray(encoder.bytesPerRow), 0, FloatArray(1), 0)
        }
    }

    @Test
    fun codeOfCountsTheBoundariesBelowAValue() {
        fun naive(value: Float, boundaries: FloatArray): Int = boundaries.count { value > it }
        for (bits in 2..4) {
            for (dim in intArrayOf(8, 200, 768, 3072)) {
                val boundaries = LloydMaxCodebook.solve(bits, dim).boundaries
                val values = ArrayList<Float>()
                for (b in boundaries) {
                    // The boundary itself and its two neighbours among the floats.
                    values += b
                    values += Float.fromBits(b.toRawBits() + 1)
                    values += Float.fromBits(b.toRawBits() - 1)
                }
                values += listOf(
                    0.0f, -0.0f, Float.MIN_VALUE, -Float.MIN_VALUE, 1.0f, -1.0f, f32(1e30f), f32(-1e30f),
                    Float.MAX_VALUE, -Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                )
                var x = -1.5f
                while (x < 1.5f) { values += x; x = f32(x + 0.00371f) }
                for (v in values) {
                    assertEquals(naive(v, boundaries), Encoder.codeOf(v, boundaries), "bits=$bits dim=$dim value=$v")
                }
                assertEquals(0, Encoder.codeOf(Float.NaN, boundaries))
                assertEquals(0, Encoder.codeOf(Float.fromBits(0xFFC00000.toInt()), boundaries))
            }
        }
        // Equal boundaries, as a degenerate codebook could have.
        val flat = floatArrayOf(0.0f, 0.0f, 0.0f)
        for (v in floatArrayOf(-1.0f, -0.0f, 0.0f, Float.MIN_VALUE, 1.0f)) assertEquals(naive(v, flat), Encoder.codeOf(v, flat))
    }
}
