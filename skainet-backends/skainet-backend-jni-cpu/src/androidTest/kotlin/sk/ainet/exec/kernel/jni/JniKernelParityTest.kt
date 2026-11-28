package sk.ainet.exec.kernel.jni

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import sk.ainet.exec.kernel.Q4_KQ8ActivationReferenceKernel
import sk.ainet.exec.kernel.Q6_KQ8ActivationReferenceKernel
import sk.ainet.exec.kernel.ScalarBf16MatmulKernel
import sk.ainet.exec.kernel.ScalarFp16MatmulKernel
import sk.ainet.exec.kernel.ScalarMatmulKernel
import sk.ainet.exec.kernel.ScalarQ4_0MatmulKernel
import sk.ainet.exec.kernel.ScalarQ4_KMatmulKernel
import sk.ainet.exec.kernel.ScalarQ5_0MatmulKernel
import sk.ainet.exec.kernel.ScalarQ5_1MatmulKernel
import sk.ainet.exec.kernel.ScalarQ6_KMatmulKernel
import sk.ainet.exec.kernel.ScalarQ8_0MatmulKernel
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * On-device parity: the JNI kernels must agree with the commonMain scalar
 * references. Runs on any arm64-v8a device (NEON baseline or v8.2+dotprod
 * tier, whichever the loader picked) and on x86_64 emulators (scalar C
 * paths) — the same parity contract the `NativeKn*` qemu-aarch64 lane
 * enforces for the Kotlin/Native consumers of the identical C sources.
 *
 * Two parity metrics, matching the kernel algorithm (see #944):
 * - **q8_0 / q4_0**: exact-float kernels — the C dequantizes the weight and
 *   accumulates in FP32, so a per-row tolerance vs the scalar reference is
 *   right, catching any bit-level bug.
 * - **q4_K / q6_K**: the C kernels quantize the *activation* to int8 first
 *   (ggml's `block_q8_K` fast path, faithful to `ggml_vec_dot_q4_K_q8_K`),
 *   which is deliberately lossy vs the exact-float scalar reference. Per-row
 *   relative error is meaningless on zero-mean random fixtures (a row whose
 *   true value is ~0 shows unbounded relative error from a tiny absolute
 *   one); the meaningful gate is the aggregate error ENERGY,
 *   RMS(error)/RMS(signal) — the same bar the `NativeKn*` K-format tests use.
 *   A structural bridge bug (wrong offset/layout/library) blows this by
 *   orders of magnitude; the intended quantization loss stays under it.
 */
@RunWith(AndroidJUnit4::class)
class JniKernelParityTest {

    @Test
    fun provider_is_available_on_device() {
        assertTrue(
            "JNI kernel provider must be available on-device (variant=${JniKernelProvider.activeVariant})",
            JniKernelProvider.isAvailable(),
        )
        assertNotNull(JniKernels.variant)
    }

    /**
     * The two-tier loader must pick the dotprod library on hardware that
     * advertises it and the baseline elsewhere — the core of the #920
     * runtime-dispatch design. Expectation is derived from the same
     * `/proc/cpuinfo` signal the loader uses, so this passes on a dotprod
     * arm64 device (→ V82_DOTPROD) and on an x86_64 emulator (→ BASELINE)
     * without hard-coding either.
     */
    @Test
    fun loader_selects_tier_matching_cpu_features() {
        val features = runCatching {
            java.io.File("/proc/cpuinfo").useLines { lines ->
                lines.firstOrNull { it.startsWith("Features") }
            }
        }.getOrNull().orEmpty()
        val expectsDotprod = "asimddp" in features && ("asimdhp" in features || "fphp" in features)
        val expected = if (expectsDotprod) {
            JniKernels.Variant.V82_DOTPROD
        } else {
            JniKernels.Variant.BASELINE
        }
        assertEquals(
            "loader tier must match CPU features (Features='$features')",
            expected,
            JniKernels.variant,
        )
    }

    /**
     * Random block bytes with each format's FP16 scale slots pinned to 1.0,
     * mirroring the `NativeKn*` parity generators exactly (Q8_0/Q4_0 pin `d`
     * at 0-1; Q4_K pins `d`+`dMin` at 0-3; Q6_K pins `d` at bytes 208-209).
     */
    private fun randomBlocks(
        numBlocks: Int, bytesPerBlock: Int, seed: Int,
        condition: (bytes: ByteArray, base: Int) -> Unit,
    ): ByteArray {
        val rng = Random(seed)
        val bytes = ByteArray(numBlocks * bytesPerBlock)
        rng.nextBytes(bytes)
        for (block in 0 until numBlocks) {
            condition(bytes, block * bytesPerBlock)
        }
        return bytes
    }

    private fun fp16One(bytes: ByteArray, offset: Int) {
        bytes[offset] = 0x00.toByte() // FP16 1.0 = 0x3C00, LE
        bytes[offset + 1] = 0x3C.toByte()
    }

    private val conditionQ8_0: (ByteArray, Int) -> Unit = { b, base -> fp16One(b, base) }
    private val conditionQ4_0: (ByteArray, Int) -> Unit = { b, base -> fp16One(b, base) }
    private val conditionQ5_0: (ByteArray, Int) -> Unit = { b, base -> fp16One(b, base) }
    private val conditionQ5_1: (ByteArray, Int) -> Unit = { b, base -> fp16One(b, base); fp16One(b, base + 2) }
    private val conditionQ4K: (ByteArray, Int) -> Unit = { b, base -> fp16One(b, base); fp16One(b, base + 2) }
    private val conditionQ6K: (ByteArray, Int) -> Unit = { b, base -> fp16One(b, base + 208) }

    private fun run(
        inputDim: Int, outputDim: Int, seed: Int,
        blockSize: Int, bytesPerBlock: Int,
        condition: (ByteArray, Int) -> Unit,
        reference: (FloatArray, Int, ByteArray, Int, Int, Int, FloatArray, Int) -> Unit,
        jni: (FloatArray, Int, ByteArray, Int, Int, Int, FloatArray, Int) -> Unit,
    ): Pair<FloatArray, FloatArray> {
        val numBlocks = (inputDim / blockSize) * outputDim
        val packed = randomBlocks(numBlocks, bytesPerBlock, seed, condition)
        val input = FloatArray(inputDim) { Random(seed + it).nextFloat() - 0.5f }
        val refOut = FloatArray(outputDim)
        reference(input, 0, packed, 0, inputDim, outputDim, refOut, 0)
        val jniOut = FloatArray(outputDim)
        jni(input, 0, packed, 0, inputDim, outputDim, jniOut, 0)
        return refOut to jniOut
    }

    /** Exact-float parity (q8_0/q4_0): per-row absolute-or-relative tolerance. */
    private fun assertExactParity(
        inputDim: Int, outputDim: Int, seed: Int, tol: Float,
        blockSize: Int, bytesPerBlock: Int,
        condition: (ByteArray, Int) -> Unit,
        reference: (FloatArray, Int, ByteArray, Int, Int, Int, FloatArray, Int) -> Unit,
        jni: (FloatArray, Int, ByteArray, Int, Int, Int, FloatArray, Int) -> Unit,
    ) {
        val (refOut, jniOut) = run(inputDim, outputDim, seed, blockSize, bytesPerBlock, condition, reference, jni)
        for (o in 0 until outputDim) {
            val diff = abs(refOut[o] - jniOut[o])
            val rel = diff / (abs(refOut[o]) + 1e-9f)
            assertTrue(
                "row $o diverged: scalar=${refOut[o]} jni=${jniOut[o]} diff=$diff rel=$rel (variant=${JniKernels.variant})",
                diff <= tol || rel < 1e-4f,
            )
        }
    }

    /**
     * Aggregate RMS parity (q4_K/q6_K): the C kernel's int8 activation quant
     * (#944) makes per-row float parity meaningless; bound the total error
     * energy instead. Same gate as `NativeKnQ4KMatmulKernelParityTest`.
     */
    private fun assertRmsParity(
        inputDim: Int, outputDim: Int, seed: Int, tol: Float,
        blockSize: Int, bytesPerBlock: Int,
        condition: (ByteArray, Int) -> Unit,
        reference: (FloatArray, Int, ByteArray, Int, Int, Int, FloatArray, Int) -> Unit,
        jni: (FloatArray, Int, ByteArray, Int, Int, Int, FloatArray, Int) -> Unit,
    ) {
        val (refOut, jniOut) = run(inputDim, outputDim, seed, blockSize, bytesPerBlock, condition, reference, jni)
        var sqErr = 0.0
        var sqSig = 0.0
        for (o in 0 until outputDim) {
            val d = (refOut[o] - jniOut[o]).toDouble()
            sqErr += d * d
            sqSig += refOut[o].toDouble() * refOut[o].toDouble()
        }
        val rmsErr = sqrt(sqErr / outputDim)
        val rmsSig = sqrt(sqSig / outputDim)
        val relRms = rmsErr / (rmsSig + 1e-9)
        assertTrue(
            "Q8-activation RMS parity exceeded: relRms=$relRms (rmsErr=$rmsErr rmsSig=$rmsSig) " +
                "over $outputDim rows, tol=$AGG_REL_TOL (variant=${JniKernels.variant})",
            relRms < AGG_REL_TOL || rmsErr < tol,
        )
    }

    @Test
    fun q80_parity() = assertExactParity(
        1024, 64, 42, 2e-1f, 32, 34, conditionQ8_0,
        reference = ScalarQ8_0MatmulKernel::matmul, jni = JniKernels::q80Matmul,
    )

    @Test
    fun q40_parity() = assertExactParity(
        1024, 64, 7, 2e-1f, 32, 18, conditionQ4_0,
        reference = ScalarQ4_0MatmulKernel::matmul, jni = JniKernels::q40Matmul,
    )

    @Test
    fun q50_parity() = assertExactParity(
        1024, 64, 11, 2e-1f, 32, 22, conditionQ5_0,
        reference = ScalarQ5_0MatmulKernel::matmul, jni = JniKernels::q50Matmul,
    )

    @Test
    fun q51_parity() = assertExactParity(
        1024, 64, 13, 2e-1f, 32, 24, conditionQ5_1,
        reference = ScalarQ5_1MatmulKernel::matmul, jni = JniKernels::q51Matmul,
    )

    @Test
    fun q4k_parity_single_block() = assertRmsParity(
        256, 16, 42, 1e-2f, 256, 144, conditionQ4K,
        reference = ScalarQ4_KMatmulKernel::matmul, jni = JniKernels::q4kMatmul,
    )

    @Test
    fun q4k_parity() = assertRmsParity(
        1024, 64, 123, 5e-2f, 256, 144, conditionQ4K,
        reference = ScalarQ4_KMatmulKernel::matmul, jni = JniKernels::q4kMatmul,
    )

    @Test
    fun q6k_parity_single_block() = assertRmsParity(
        256, 16, 42, 1e-2f, 256, 210, conditionQ6K,
        reference = ScalarQ6_KMatmulKernel::matmul, jni = JniKernels::q6kMatmul,
    )

    @Test
    fun q6k_parity() = assertRmsParity(
        1024, 64, 999, 5e-2f, 256, 210, conditionQ6K,
        reference = ScalarQ6_KMatmulKernel::matmul, jni = JniKernels::q6kMatmul,
    )

    /**
     * Tight per-row parity against [Q4_KQ8ActivationReferenceKernel] /
     * [Q6_KQ8ActivationReferenceKernel] (#944): these references perform the
     * same int8 activation quantization the JNI kernel does, so agreement
     * should be tight like the exact-float formats above — a wide
     * divergence here indicates a real kernel/bridge bug, not the expected
     * quantization loss the RMS-gated tests above absorb.
     */
    @Test
    fun q4k_parity_single_block_q8ActivationReference() = assertExactParity(
        256, 16, 42, 1e-2f, 256, 144, conditionQ4K,
        reference = Q4_KQ8ActivationReferenceKernel::matmul, jni = JniKernels::q4kMatmul,
    )

    @Test
    fun q4k_parity_q8ActivationReference() = assertExactParity(
        1024, 64, 123, 1e-2f, 256, 144, conditionQ4K,
        reference = Q4_KQ8ActivationReferenceKernel::matmul, jni = JniKernels::q4kMatmul,
    )

    @Test
    fun q6k_parity_single_block_q8ActivationReference() = assertExactParity(
        256, 16, 42, 1e-2f, 256, 210, conditionQ6K,
        reference = Q6_KQ8ActivationReferenceKernel::matmul, jni = JniKernels::q6kMatmul,
    )

    @Test
    fun q6k_parity_q8ActivationReference() = assertExactParity(
        1024, 64, 999, 1e-2f, 256, 210, conditionQ6K,
        reference = Q6_KQ8ActivationReferenceKernel::matmul, jni = JniKernels::q6kMatmul,
    )

    /**
     * ternary_f32_gemv (#1139): the vendored NeoGPU LUT kernel — exact math,
     * so parity vs the local decode reference is tight on every tier
     * (baseline-NEON arm64, v8.2 arm64, x86_64 emulator scalar). The
     * 1024-row case crosses the kernel's internal pthread threshold (512).
     */
    private fun ternaryDecode(b: Byte, lane: Int): Float =
        (((b.toInt() and 0xFF) shr (lane * 2)) and 3).toFloat() - 1f

    private fun assertTernaryF32Parity(inputDim: Int, outputDim: Int, seed: Int) {
        val rng = Random(seed)
        val input = FloatArray(inputDim) { rng.nextFloat() - 0.5f }
        val rowBytes = inputDim / 4
        val weight = ByteArray(outputDim * rowBytes).also { rng.nextBytes(it) }
        val out = FloatArray(outputDim)
        JniKernels.ternaryF32Gemv(input, 0, weight, 0, inputDim, outputDim, out, 0)
        for (o in 0 until outputDim) {
            var want = 0.0
            for (bi in 0 until rowBytes) {
                val b = weight[o * rowBytes + bi]
                for (lane in 0 until 4) want += ternaryDecode(b, lane) * input[bi * 4 + lane]
            }
            val diff = abs(want.toFloat() - out[o])
            assertTrue("[$o]: reference=$want jni=${out[o]} diff=$diff", diff <= 1e-3f)
        }
    }

    @Test
    fun ternary_f32_parity() = assertTernaryF32Parity(inputDim = 2560, outputDim = 64, seed = 21)

    @Test
    fun ternary_f32_parity_threaded_regime() = assertTernaryF32Parity(inputDim = 256, outputDim = 1024, seed = 22)

    /**
     * ternary_lmhead_stage1 (#1150): the fused 4-plane lm_head vs a local
     * reimplementation of its contract, weights from a synthetic BITNET_PLANES
     * buffer (8 planes of random codes + FP16 row scales pinned to 1.0).
     */
    @Test
    fun ternary_lmhead_parity() {
        val n = 16; val k = 256
        val rng = Random(31)
        val planeStride = n * k / 4
        val scalesOffset = 8 * planeStride
        val weight = ByteArray(scalesOffset + 2 * n)
        for (i in 0 until scalesOffset) {
            // pack four random codes {0,1,2} per byte
            var b = 0
            for (lane in 0 until 4) b = b or (rng.nextInt(3) shl (lane * 2))
            weight[i] = b.toByte()
        }
        for (o in 0 until n) { // FP16 1.0 = 0x3C00 LE
            weight[scalesOffset + o * 2] = 0x00
            weight[scalesOffset + o * 2 + 1] = 0x3C
        }
        val input = FloatArray(k) { rng.nextFloat() - 0.5f }
        val out = FloatArray(n)
        JniKernels.ternaryLmheadStage1(input, 0, weight, 0, planeStride, scalesOffset, k, n, out, 0)
        for (o in 0 until n) {
            var want = 0.0
            var w = 1.0
            for (q in 0 until 4) {
                val base = q * planeStride + o * (k / 4)
                var dot = 0.0
                for (i in 0 until k) {
                    val code = ((weight[base + i / 4].toInt() and 0xFF) shr ((i % 4) * 2)) and 3
                    dot += (code - 1) * input[i]
                }
                want += dot * w
                w /= 3.0
            }
            val diff = abs(want.toFloat() - out[o])
            assertTrue("[$o]: reference=$want jni=${out[o]} diff=$diff", diff <= 1e-3f)
        }
    }

    @Test
    fun smoke_roundtrip() {
        val input = floatArrayOf(1f, 2f, 3f, 4f)
        val output = FloatArray(4)
        JniKernels.smoke(input, output, 4)
        assertEquals(2f, output[0], 0f)
        assertEquals(8f, output[3], 0f)
    }

    // ---- Dense FP32 / FP16 / BF16 (#1275) --------------------------------------------
    // Attention's activation × activation GEMMs. Exact-float kernels: the NEON lanes may
    // reorder the FP32 accumulation, so parity vs the scalar reference is per-element
    // absolute-or-relative, like q8_0/q4_0.

    private fun assertDenseParity(ref: FloatArray, got: FloatArray) {
        for (i in ref.indices) {
            val diff = abs(ref[i] - got[i])
            val rel = diff / (abs(ref[i]) + 1e-9f)
            assertTrue(
                "[$i]: scalar=${ref[i]} jni=${got[i]} diff=$diff (variant=${JniKernels.variant})",
                diff <= 1e-4f || rel < 1e-4f,
            )
        }
    }

    @Test
    fun fp32_matmul_matchesScalar_includingOffsetsAndStrides() {
        val kernel = JniKernelProvider.matmulFp32()!!
        val m = 5
        val k = 37
        val n = 9
        val rnd = Random(11)
        // Padded parents: A stride k+3 offset 2, B stride n+1 offset 1, C stride n+2 offset 3
        // — the #1173 class of bug (offsets/strides silently ignored) fails these.
        val a = FloatArray(2 + m * (k + 3)) { rnd.nextFloat() - 0.5f }
        val b = FloatArray(1 + k * (n + 1)) { rnd.nextFloat() - 0.5f }
        val ref = FloatArray(3 + m * (n + 2)) { -7f }
        val got = ref.copyOf()

        ScalarMatmulKernel.matmul(a, 2, k + 3, b, 1, n + 1, ref, 3, n + 2, m, n, k)
        kernel.matmul(a, 2, k + 3, b, 1, n + 1, got, 3, n + 2, m, n, k)

        assertDenseParity(ref, got)
        assertEquals("offset prefix must stay untouched", -7f, got[0], 0f)
    }

    @Test
    fun fp32_matmulWt_matchesScalarOnTheTransposedWeight() {
        val kernel = JniKernelProvider.matmulFp32Wt()!!
        val m = 3
        val k = 40
        val n = 7
        val rnd = Random(13)
        val x = FloatArray(m * k) { rnd.nextFloat() - 0.5f }
        val w = FloatArray(n * k) { rnd.nextFloat() - 0.5f } // row-major [n, k]
        val wT = FloatArray(k * n)
        for (r in 0 until n) for (c in 0 until k) wT[c * n + r] = w[r * k + c]

        val ref = FloatArray(m * n)
        ScalarMatmulKernel.matmul(x, 0, k, wT, 0, n, ref, 0, n, m, n, k)
        val got = FloatArray(m * n)
        kernel.matmulWt(x, 0, w, 0, got, 0, m, n, k)

        assertDenseParity(ref, got)
    }

    private fun packNarrow(values: FloatArray, codec: sk.ainet.lang.types.NarrowFloatCodec): ByteArray {
        val bytes = ByteArray(values.size * 2)
        for (i in values.indices) {
            val bits = codec.encode(values[i])
            bytes[i * 2] = (bits and 0xFF).toByte()
            bytes[i * 2 + 1] = ((bits shr 8) and 0xFF).toByte()
        }
        return bytes
    }

    @Test
    fun fp16_matmul_matchesTheScalarReference() {
        val kernel = JniKernelProvider.matmulFp16()!!
        val m = 4
        val k = 32
        val n = 6
        val rnd = Random(17)
        val a = FloatArray(m * k) { rnd.nextFloat() - 0.5f }
        val b = packNarrow(FloatArray(k * n) { rnd.nextFloat() - 0.5f }, sk.ainet.lang.types.Fp16Codec)

        val ref = FloatArray(m * n)
        ScalarFp16MatmulKernel.matmul(a, 0, k, b, 0, n * 2, ref, 0, n, m, n, k)
        val got = FloatArray(m * n)
        kernel.matmul(a, 0, k, b, 0, n * 2, got, 0, n, m, n, k)

        assertDenseParity(ref, got)
    }

    @Test
    fun bf16_matmul_matchesTheScalarReference() {
        val kernel = JniKernelProvider.matmulBf16()!!
        val m = 4
        val k = 32
        val n = 6
        val rnd = Random(19)
        val a = FloatArray(m * k) { rnd.nextFloat() - 0.5f }
        val b = packNarrow(FloatArray(k * n) { rnd.nextFloat() - 0.5f }, sk.ainet.lang.types.Bf16Codec)

        val ref = FloatArray(m * n)
        ScalarBf16MatmulKernel.matmul(a, 0, k, b, 0, n * 2, ref, 0, n, m, n, k)
        val got = FloatArray(m * n)
        kernel.matmul(a, 0, k, b, 0, n * 2, got, 0, n, m, n, k)

        assertDenseParity(ref, got)
    }

    private companion object {
        // Aggregate Q8-activation RMS-relative-error bound (uniform-random
        // worst case) — same bar as the NativeKn* K-format parity tests.
        const val AGG_REL_TOL = 0.03
    }
}
