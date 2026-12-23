package sk.ainet.exec.kernel

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.usePinned
import sk.ainet.backend.api.kernel.Fp32AttentionKernel
import sk.ainet.backend.api.kernel.Fp32ConvKernel
import sk.ainet.backend.api.kernel.Fp32MatmulKernel
import sk.ainet.backend.api.kernel.Fp32MatmulWtKernel
import sk.ainet.backend.api.kernel.Fp32NormKernel
import sk.ainet.backend.api.kernel.Fp32SoftmaxKernel
import sk.ainet.backend.api.kernel.KernelProvider
import sk.ainet.backend.api.kernel.KernelRegistry
import sk.ainet.backend.api.kernel.Q4KMatmulKernel
import sk.ainet.backend.api.kernel.Q4_0MatmulKernel
import sk.ainet.backend.api.kernel.Q5KMatmulKernel
import sk.ainet.backend.api.kernel.Q5_0MatmulKernel
import sk.ainet.backend.api.kernel.Q5_1MatmulKernel
import sk.ainet.backend.api.kernel.Q6KMatmulKernel
import sk.ainet.backend.api.kernel.Q8_0MatmulKernel
import sk.ainet.kernels.cinterop.skainet_fp32_matmul
import sk.ainet.kernels.cinterop.skainet_q4_0_matmul
import sk.ainet.kernels.cinterop.skainet_q4k_matmul
import sk.ainet.kernels.cinterop.skainet_q5_0_matmul
import sk.ainet.kernels.cinterop.skainet_q5_1_matmul
import sk.ainet.kernels.cinterop.skainet_q6k_matmul
import sk.ainet.kernels.cinterop.skainet_q8_0_matmul

/**
 * Kotlin/Native [KernelProvider] backed by the hand-written C kernels via
 * cinterop (static archive `libskainet_kernels.a`) — the K/N analogue of the
 * JVM `NativeKernelProvider` (FFM). Priority 100, above the commonMain scalar
 * reference (0). On `linuxArm64` the linked archive carries the NEON paths.
 *
 * **Registration is manual on K/N** (no `ServiceLoader`): a consumer calls
 * [installNativeKernels] once at startup. [Q5KMatmulKernel] (the FunctionGemma
 * Q5_K_M hot path) plus Q4_K / Q6_K / Q8_0 / Q4_0 / Q5_0 / Q5_1, dense FP32
 * SGEMM (#722), dense `x · Wᵀ`, the fused softmax, normalization and attention
 * kernels and convolution (#910) are wired; the rest cascade to the scalar provider.
 */
@OptIn(ExperimentalForeignApi::class)
public object NativeKnKernelProvider : KernelProvider {
    override val name: String = "native-cinterop"
    override val priority: Int = 100

    // Statically linked — the symbols are always present once the binary links
    // libskainet_kernels.a, so the provider is unconditionally available.
    override fun isAvailable(): Boolean = true

    // Dense FP32 SGEMM (#722): the C kernel carries NEON and runtime-dispatched
    // AVX2 paths, so linuxX64/linuxArm64 stop running dense matmul on the
    // scalar floor. On Apple, AccelerateCpuOps still serves dense FP32 through
    // its own ops path; this SPI kernel is simply also available there.
    override fun matmulFp32(): Fp32MatmulKernel = NativeKnFp32MatmulKernel

    override fun matmulQ5K(): Q5KMatmulKernel = NativeKnQ5KMatmulKernel
    override fun matmulQ4K(): Q4KMatmulKernel = NativeKnQ4KMatmulKernel
    override fun matmulQ6K(): Q6KMatmulKernel = NativeKnQ6KMatmulKernel
    override fun matmulQ8_0(): Q8_0MatmulKernel = NativeKnQ8_0MatmulKernel
    override fun matmulQ4_0(): Q4_0MatmulKernel = NativeKnQ4_0MatmulKernel
    override fun matmulQ5_0(): Q5_0MatmulKernel = NativeKnQ5_0MatmulKernel
    override fun matmulQ5_1(): Q5_1MatmulKernel = NativeKnQ5_1MatmulKernel

    // Dense `x · Wᵀ` on the weight as it is stored, and the fused row kernels (#910): the same C
    // routines the JVM provider binds through FFM.
    override fun matmulFp32Wt(): Fp32MatmulWtKernel = NativeKnFp32MatmulWtKernel
    override fun softmaxFp32(): Fp32SoftmaxKernel = NativeKnFp32SoftmaxKernel
    override fun normFp32(): Fp32NormKernel = NativeKnFp32NormKernel
    override fun attentionFp32(): Fp32AttentionKernel = NativeKnFp32AttentionKernel
    override fun convFp32(): Fp32ConvKernel = NativeKnFp32ConvKernel
}

/**
 * Register [NativeKnKernelProvider] in the process-wide [KernelRegistry]. Idempotent
 * (re-registering the same instance is a no-op). Call once at startup before any
 * `ops.matmul` on quantized weights.
 *
 * Available on every published K/N target: linuxX64/linuxArm64 and, since #959,
 * iosArm64/iosSimulatorArm64/macosArm64 — the Apple klibs embed the same C
 * kernels compiled at baseline arm64 with runtime FEAT_DotProd dispatch (#958:
 * A13+/M-series take the sdot fast path, A12 the scalar-int fallback — one
 * archive, no SIGILL). On Apple this coexists with AccelerateCpuOps, which
 * covers dense FP32; the formats are disjoint.
 *
 * For quant types without a C kernel also register the commonMain
 * `ScalarKernelProvider` (from `skainet-backend-cpu`) as the fallback — it lives
 * in a different module, so the consumer wires it:
 * `KernelRegistry.register(ScalarKernelProvider)`.
 */
public fun installNativeKernels() {
    KernelRegistry.register(NativeKnKernelProvider)
}

/**
 * Dense row-major FP32 SGEMM over `skainet_fp32_matmul` (#722): `C(m, n) = A(m, k) · B(k, n)`,
 * strides in floats, output block zeroed by the kernel. NEON on aarch64, runtime-dispatched
 * AVX2+FMA on x86_64, scalar otherwise — same C routine the JVM FFM provider uses.
 */
@OptIn(ExperimentalForeignApi::class)
public object NativeKnFp32MatmulKernel : Fp32MatmulKernel {
    override fun matmul(
        a: FloatArray, aOffset: Int, aStride: Int,
        b: FloatArray, bOffset: Int, bStride: Int,
        out: FloatArray, outOffset: Int, outStride: Int,
        m: Int, n: Int, k: Int,
    ) {
        if (m == 0 || n == 0) return
        if (k == 0) {
            // C contract: k == 0 zeros the block. Done here because pinning a
            // possibly-empty A/B is not allowed.
            for (r in 0 until m) {
                out.fill(0f, outOffset + r * outStride, outOffset + r * outStride + n)
            }
            return
        }
        a.usePinned { pa -> b.usePinned { pb -> out.usePinned { po ->
            skainet_fp32_matmul(
                pa.addressOf(0), aOffset, aStride,
                pb.addressOf(0), bOffset, bStride,
                po.addressOf(0), outOffset, outStride,
                m, n, k,
            )
        } } }
    }
}

@OptIn(ExperimentalForeignApi::class)
public object NativeKnQ4KMatmulKernel : Q4KMatmulKernel {
    private const val BLOCK_SIZE = 256
    override fun matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    ) {
        require(inputDim % BLOCK_SIZE == 0) {
            "NativeKnQ4KMatmulKernel: inputDim must be a multiple of $BLOCK_SIZE; got $inputDim"
        }
        if (outputDim == 0 || inputDim == 0) return
        input.usePinned { i -> weight.usePinned { w -> output.usePinned { o ->
            skainet_q4k_matmul(
                i.addressOf(0), inputOffset,
                w.addressOf(0).reinterpret(), weightByteOffset,
                inputDim, outputDim,
                o.addressOf(0), outputOffset,
            )
        } } }
    }
}

@OptIn(ExperimentalForeignApi::class)
public object NativeKnQ6KMatmulKernel : Q6KMatmulKernel {
    private const val BLOCK_SIZE = 256
    override fun matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    ) {
        require(inputDim % BLOCK_SIZE == 0) {
            "NativeKnQ6KMatmulKernel: inputDim must be a multiple of $BLOCK_SIZE; got $inputDim"
        }
        if (outputDim == 0 || inputDim == 0) return
        input.usePinned { i -> weight.usePinned { w -> output.usePinned { o ->
            skainet_q6k_matmul(
                i.addressOf(0), inputOffset,
                w.addressOf(0).reinterpret(), weightByteOffset,
                inputDim, outputDim,
                o.addressOf(0), outputOffset,
            )
        } } }
    }
}

@OptIn(ExperimentalForeignApi::class)
public object NativeKnQ8_0MatmulKernel : Q8_0MatmulKernel {
    private const val BLOCK_SIZE = 32
    override fun matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    ) {
        require(inputDim % BLOCK_SIZE == 0) {
            "NativeKnQ8_0MatmulKernel: inputDim must be a multiple of $BLOCK_SIZE; got $inputDim"
        }
        if (outputDim == 0 || inputDim == 0) return
        input.usePinned { i -> weight.usePinned { w -> output.usePinned { o ->
            skainet_q8_0_matmul(
                i.addressOf(0), inputOffset,
                w.addressOf(0).reinterpret(), weightByteOffset,
                inputDim, outputDim,
                o.addressOf(0), outputOffset,
            )
        } } }
    }
}

@OptIn(ExperimentalForeignApi::class)
public object NativeKnQ4_0MatmulKernel : Q4_0MatmulKernel {
    private const val BLOCK_SIZE = 32
    override fun matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    ) {
        require(inputDim % BLOCK_SIZE == 0) {
            "NativeKnQ4_0MatmulKernel: inputDim must be a multiple of $BLOCK_SIZE; got $inputDim"
        }
        if (outputDim == 0 || inputDim == 0) return
        input.usePinned { i -> weight.usePinned { w -> output.usePinned { o ->
            skainet_q4_0_matmul(
                i.addressOf(0), inputOffset,
                w.addressOf(0).reinterpret(), weightByteOffset,
                inputDim, outputDim,
                o.addressOf(0), outputOffset,
            )
        } } }
    }
}

@OptIn(ExperimentalForeignApi::class)
public object NativeKnQ5_0MatmulKernel : Q5_0MatmulKernel {
    private const val BLOCK_SIZE = 32
    override fun matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    ) {
        require(inputDim % BLOCK_SIZE == 0) {
            "NativeKnQ5_0MatmulKernel: inputDim must be a multiple of $BLOCK_SIZE; got $inputDim"
        }
        if (outputDim == 0 || inputDim == 0) return
        input.usePinned { i -> weight.usePinned { w -> output.usePinned { o ->
            skainet_q5_0_matmul(
                i.addressOf(0), inputOffset,
                w.addressOf(0).reinterpret(), weightByteOffset,
                inputDim, outputDim,
                o.addressOf(0), outputOffset,
            )
        } } }
    }
}

@OptIn(ExperimentalForeignApi::class)
public object NativeKnQ5_1MatmulKernel : Q5_1MatmulKernel {
    private const val BLOCK_SIZE = 32
    override fun matmul(
        input: FloatArray, inputOffset: Int,
        weight: ByteArray, weightByteOffset: Int,
        inputDim: Int, outputDim: Int,
        output: FloatArray, outputOffset: Int,
    ) {
        require(inputDim % BLOCK_SIZE == 0) {
            "NativeKnQ5_1MatmulKernel: inputDim must be a multiple of $BLOCK_SIZE; got $inputDim"
        }
        if (outputDim == 0 || inputDim == 0) return
        input.usePinned { i -> weight.usePinned { w -> output.usePinned { o ->
            skainet_q5_1_matmul(
                i.addressOf(0), inputOffset,
                w.addressOf(0).reinterpret(), weightByteOffset,
                inputDim, outputDim,
                o.addressOf(0), outputOffset,
            )
        } } }
    }
}
