package sk.ainet.exec.kernel.jni

import java.io.File

/**
 * JNI surface over the shared C matmul kernels, plus the two-tier library
 * loader.
 *
 * Two `.so` variants are packaged from the same sources (see
 * `native/CMakeLists.txt`):
 *
 * - `libskainet_jni.so` — baseline `armv8-a`. NEON is architecturally
 *   guaranteed on AArch64, so this runs on every 64-bit ARM core with the
 *   NEON bodies for fp32/q8_0/q4_0/q5k (q4k/q6k fall back to scalar —
 *   their SIMD bodies need the dot-product extension).
 * - `libskainet_jni_v82.so` — `-march=armv8.2-a+fp16+dotprod`, enabling the
 *   `vdotq_s32` paths in q4k/q6k. Executing it on an armv8.0 core
 *   (Cortex-A53, early A55) would SIGILL, so it is only loaded after
 *   `/proc/cpuinfo` confirms `asimddp` (+ `asimdhp`/`fphp`).
 *
 * Exactly ONE variant is loaded per process — both export identical JNI
 * symbols, and selection-at-load is simpler and safer than symbol renaming
 * or ifunc-style per-call dispatch.
 *
 * Method names deliberately contain no underscores: JNI mangles `_` to
 * `_1` in native symbol names, a silent-mismatch trap.
 */
public object JniKernels {

    /**
     * Loaded library variant, or `null` when no variant could be loaded.
     *
     * Initialized EAGERLY in object init, not lazily: Kotlin object
     * initialization runs on first access to ANY member, so a direct call
     * to an `external` function is guaranteed to find the library loaded.
     * (A lazy property would only load when `variant` itself is read —
     * calling `smoke(...)` first would hit `UnsatisfiedLinkError`.)
     */
    public val variant: Variant? = loadVariant()

    public enum class Variant(public val libName: String) {
        /** armv8-a baseline — every AArch64 device, plus x86_64 emulators. */
        BASELINE("skainet_jni"),

        /** armv8.2+dotprod — vdotq_s32 in q4k/q6k; gated on cpuinfo. */
        V82_DOTPROD("skainet_jni_v82"),
    }

    /** Whether a kernel library is loaded and callable. */
    public val isLoaded: Boolean get() = variant != null

    private fun loadVariant(): Variant? {
        if (cpuSupportsV82()) {
            try {
                System.loadLibrary(Variant.V82_DOTPROD.libName)
                return Variant.V82_DOTPROD
            } catch (_: Throwable) {
                // Fall through to baseline — e.g. a packaging that stripped
                // the v82 lib. Never fatal.
            }
        }
        return try {
            System.loadLibrary(Variant.BASELINE.libName)
            Variant.BASELINE
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * `asimddp` is the AArch64 dot-product hwcap; `asimdhp`/`fphp` cover the
     * `+fp16` half of the `-march` the v82 lib was compiled with. Reading
     * `/proc/cpuinfo` is the classic NDK-sanctioned detection path and needs
     * no JNI (which matters: detection must happen BEFORE choosing which
     * library to load). Any read failure means "assume baseline" — never
     * SIGILL on a weird device, just slower q4k/q6k.
     */
    private fun cpuSupportsV82(): Boolean = runCatching {
        val features = File("/proc/cpuinfo").useLines { lines ->
            lines.firstOrNull { it.startsWith("Features") }
        } ?: return false
        "asimddp" in features && ("asimdhp" in features || "fphp" in features)
    }.getOrDefault(false)

    // --- JNI entry points (skainet_jni.c) ---

    /** `skainet_smoke_double`: output[i] = 2 * input[i]. Used by the availability probe. */
    public external fun smoke(input: FloatArray, output: FloatArray, length: Int)

    /**
     * `skainet_fp32_matmul` (#1275): dense row-major FP32 SGEMM `C(m,n) = A(m,k) · B(k,n)`,
     * strides in floats, the output block fully overwritten. NEON on arm64; threads over
     * output rows through the shared row pool. The activation × activation GEMMs of
     * attention (QKᵀ, AV) run here instead of the scalar Kotlin path.
     */
    public external fun fp32Matmul(
        a: FloatArray, aOffset: Int, aStride: Int,
        b: FloatArray, bOffset: Int, bStride: Int,
        output: FloatArray, outOffset: Int, outStride: Int,
        m: Int, n: Int, k: Int,
    )

    /**
     * `skainet_fp32_matmul_wt` (#1275): dense `C(m,n) = X(m,k) · Wᵀ` over a row-major
     * `[n, k]` weight — attention's `QKᵀ` shape without a transpose copy per head.
     */
    public external fun fp32MatmulWt(
        x: FloatArray, xOffset: Int,
        w: FloatArray, wOffset: Int,
        output: FloatArray, outOffset: Int,
        m: Int, n: Int, k: Int,
    )

    /**
     * `skainet_fp16_matmul` (#1275): `C(m,n) = A(m,k) · B(k,n)` with B packed IEEE binary16
     * (byte offset/stride), FP32 accumulation — whisper.cpp ships F16 GGUFs.
     */
    public external fun fp16Matmul(
        a: FloatArray, aOffset: Int, aStride: Int,
        b: ByteArray, bByteOffset: Int, bByteStride: Int,
        output: FloatArray, outOffset: Int, outStride: Int,
        m: Int, n: Int, k: Int,
    )

    /** `skainet_bf16_matmul` (#1275): as [fp16Matmul] with B packed BF16. */
    public external fun bf16Matmul(
        a: FloatArray, aOffset: Int, aStride: Int,
        b: ByteArray, bByteOffset: Int, bByteStride: Int,
        output: FloatArray, outOffset: Int, outStride: Int,
        m: Int, n: Int, k: Int,
    )

    public external fun q80Matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /**
     * `bitnet_gemv` (#1041): int8 activations with one absmax scale against canonical TQ2_0
     * ternary weights. The activation is a byte array of codes, not floats — a ternary matmul's
     * whole point is that neither operand is wide.
     */
    public external fun bitnetGemvTq20(
        activation: ByteArray, activationOffset: Int, activationScale: Float,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /**
     * `ternary_f32_gemv` (#1139): exact FP32 activations against the sequential
     * BITNET_B1_58 payload — the vendored NeoGPU LUT kernel (#1137). No scale
     * is applied; the caller owns the per-tensor scale. Needs only baseline
     * NEON, so the BASELINE library carries the full SIMD path.
     */
    public external fun ternaryF32Gemv(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /**
     * `ternary_lmhead_stage1` (#1150): fused 4-plane BITNET_PLANES lm_head — the vendored NeoGPU
     * kernel. The FP16 row scales live inside [weight] at [rowScaleByteOffset] (2-byte aligned).
     */
    public external fun ternaryLmheadStage1(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, planesByteOffset: Int, planeStrideBytes: Int, rowScaleByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    public external fun q40Matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    public external fun q50Matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    public external fun q51Matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    public external fun q4kMatmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    public external fun q5kMatmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    public external fun q6kMatmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /**
     * Row-major Q4_K matmul over a **direct** [java.nio.ByteBuffer] weight (#1189): the blocks
     * stay in canonical GGUF file order — `(o * blocksPerRow + b) * 144` from [weightByteOffset]
     * — and are read straight out of the buffer's off-heap (typically mmap'd) memory. The buffer
     * MUST be direct; a heap buffer has no native address and the call writes nothing.
     */
    public external fun q4kMatmulRmDirect(
        input: FloatArray, inputOffset: Int,
        weight: java.nio.ByteBuffer, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** Row-major Q6_K matmul over a direct ByteBuffer weight (#1189); see [q4kMatmulRmDirect]. */
    public external fun q6kMatmulRmDirect(
        input: FloatArray, inputOffset: Int,
        weight: java.nio.ByteBuffer, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** Row-major Q8_0 matmul over a direct ByteBuffer weight (#1192); see [q4kMatmulRmDirect]. */
    public external fun q80MatmulRmDirect(
        input: FloatArray, inputOffset: Int,
        weight: java.nio.ByteBuffer, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /**
     * Row-major matmuls over a **heap** `ByteArray` weight in canonical GGUF file order (#1193):
     * the same `_rm` kernels, pinned-array entry. These serve heap-staged canonical weights
     * without a prepack — the case that used to fall silently to the decoding reference.
     */
    public external fun q4kMatmulRm(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** See [q4kMatmulRm]. */
    public external fun q6kMatmulRm(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** See [q4kMatmulRm]. */
    public external fun q80MatmulRm(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** Row-major q40 matmul over a direct ByteBuffer weight (#1192); see [q4kMatmulRmDirect]. */
    public external fun q40MatmulRmDirect(
        input: FloatArray, inputOffset: Int,
        weight: java.nio.ByteBuffer, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** See [q4kMatmulRm]. */
    public external fun q40MatmulRm(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** Row-major q50 matmul over a direct ByteBuffer weight (#1192); see [q4kMatmulRmDirect]. */
    public external fun q50MatmulRmDirect(
        input: FloatArray, inputOffset: Int,
        weight: java.nio.ByteBuffer, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** See [q4kMatmulRm]. */
    public external fun q50MatmulRm(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** Row-major q51 matmul over a direct ByteBuffer weight (#1192); see [q4kMatmulRmDirect]. */
    public external fun q51MatmulRmDirect(
        input: FloatArray, inputOffset: Int,
        weight: java.nio.ByteBuffer, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** See [q4kMatmulRm]. */
    public external fun q51MatmulRm(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** Row-major q5k matmul over a direct ByteBuffer weight (#1192); see [q4kMatmulRmDirect]. */
    public external fun q5kMatmulRmDirect(
        input: FloatArray, inputOffset: Int,
        weight: java.nio.ByteBuffer, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    /** See [q4kMatmulRm]. */
    public external fun q5kMatmulRm(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    )

    // Fused dense FP32 kernels (#1276). Each returns `false` when an array could not be pinned
    // and nothing was computed. The caller has checked every range: the kernel does not.

    /** `skainet_f32_softmax_rows`: softmax, or log-softmax, of each of [rows] rows of [cols] floats. */
    public external fun f32SoftmaxRows(
        input: FloatArray, inputOffset: Int,
        output: FloatArray, outOffset: Int,
        rows: Int, cols: Int, logForm: Boolean,
    ): Boolean

    /** `skainet_f32_layer_norm` over rows of [cols] floats; [gamma] and [beta] may be absent. */
    public external fun f32LayerNorm(
        input: FloatArray, inputOffset: Int,
        gamma: FloatArray?, beta: FloatArray?,
        output: FloatArray, outOffset: Int,
        rows: Int, cols: Int, eps: Float,
    ): Boolean

    /** `skainet_f32_rms_norm` over rows of [cols] floats; [gamma] may be absent. */
    public external fun f32RmsNorm(
        input: FloatArray, inputOffset: Int,
        gamma: FloatArray?,
        output: FloatArray, outOffset: Int,
        rows: Int, cols: Int, eps: Float,
    ): Boolean

    /** `skainet_f32_sdpa`: scaled dot-product attention with the structural mask rules and a dense mask. */
    public external fun f32Sdpa(
        query: FloatArray, key: FloatArray?, value: FloatArray?, output: FloatArray,
        batch: Int, heads: Int, kvHeads: Int,
        seqQ: Int, seqKV: Int, headDim: Int,
        scale: Float, causal: Boolean, window: Int, rightContext: Int,
        keyLengths: IntArray?,
        mask: FloatArray?, maskB: Int, maskH: Int, maskQ: Int, maskK: Int,
    ): Boolean

    /** `skainet_f32_conv`: im2col into [scratch] and a matrix product, per batch and group. */
    public external fun f32Conv(
        input: FloatArray, inputOffset: Int,
        weight: FloatArray, weightOffset: Int,
        bias: FloatArray?,
        output: FloatArray, outOffset: Int,
        scratch: FloatArray,
        geometry: IntArray,
    ): Boolean

    /** `skainet_f32_unary` with the GELU op: the tanh form, or with [exact] the form with `erf`. */
    public external fun f32Gelu(
        input: FloatArray, inputOffset: Int,
        output: FloatArray, outOffset: Int,
        count: Int, exact: Boolean,
    ): Boolean
}
