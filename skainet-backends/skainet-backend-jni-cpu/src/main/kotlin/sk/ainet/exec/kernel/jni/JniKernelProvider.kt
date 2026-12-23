package sk.ainet.exec.kernel.jni

import sk.ainet.backend.api.kernel.Bf16MatmulKernel
import sk.ainet.backend.api.kernel.Fp16MatmulKernel
import sk.ainet.backend.api.kernel.Fp32AttentionKernel
import sk.ainet.backend.api.kernel.Fp32ConvKernel
import sk.ainet.backend.api.kernel.Fp32GeluKernel
import sk.ainet.backend.api.kernel.Fp32NormKernel
import sk.ainet.backend.api.kernel.Fp32SoftmaxKernel
import sk.ainet.backend.api.kernel.Fp32MatmulWtKernel
import sk.ainet.backend.api.kernel.KernelProvider
import sk.ainet.backend.api.kernel.Q4KMatmulKernel
import sk.ainet.backend.api.kernel.Q4_0MatmulKernel
import sk.ainet.backend.api.kernel.Q5KMatmulKernel
import sk.ainet.backend.api.kernel.Q5_0MatmulKernel
import sk.ainet.backend.api.kernel.Q5_1MatmulKernel
import sk.ainet.backend.api.kernel.Q6KMatmulKernel
import sk.ainet.backend.api.kernel.Q8_0MatmulKernel
import sk.ainet.backend.api.kernel.Fp32MatmulKernel

/**
 * Priority-100 [KernelProvider] backed by the JNI bridge to the shared C
 * kernels — the Android counterpart of the JVM's FFM `native-ffm` provider
 * (ART has no `java.lang.foreign`, so FFM can never run there).
 *
 * Availability is probed once: the two-tier loader in [JniKernels] must have
 * loaded a library variant AND the smoke kernel must round-trip correctly.
 * Every failure mode is non-fatal — the registry then cascades to the
 * scalar provider, exactly like the JVM behaves on hosts where the FFM lib
 * doesn't load.
 *
 * Discovered via `META-INF/services` ([JniKernelProviderFactory]) by the
 * ServiceLoader install in `skainet-backend-cpu`'s Android ops factory.
 */
public object JniKernelProvider : KernelProvider {

    override val name: String = "native-jni"

    override val priority: Int = 100

    /** Which library tier actually loaded — for diagnostics/field reports. */
    public val activeVariant: JniKernels.Variant? get() = JniKernels.variant

    private val available: Boolean by lazy {
        if (!JniKernels.isLoaded) return@lazy false
        runCatching {
            val input = floatArrayOf(1.0f, 2.5f, -3.0f)
            val output = FloatArray(3)
            JniKernels.smoke(input, output, 3)
            output[0] == 2.0f && output[1] == 5.0f && output[2] == -6.0f
        }.getOrDefault(false)
    }

    override fun isAvailable(): Boolean = available

    // Dense tier (#1275): attention's activation × activation GEMMs (QKᵀ, AV) and
    // F16/BF16 weights reach the NEON C kernels instead of the scalar Kotlin path.
    override fun matmulFp32(): Fp32MatmulKernel? = if (available) JniFp32Matmul else null

    override fun matmulFp32Wt(): Fp32MatmulWtKernel? = if (available) JniFp32MatmulWt else null

    // The fused row kernels and convolution (#1276). The ops class of the CPU backend asks for
    // them on every softmax over the last dimension, layer norm, RMS norm, attention, conv and GELU.
    override fun softmaxFp32(): Fp32SoftmaxKernel? = if (available) JniFp32SoftmaxKernel else null

    override fun normFp32(): Fp32NormKernel? = if (available) JniFp32NormKernel else null

    override fun attentionFp32(): Fp32AttentionKernel? = if (available) JniFp32AttentionKernel else null

    override fun convFp32(): Fp32ConvKernel? = if (available) JniFp32ConvKernel else null

    override fun geluFp32(): Fp32GeluKernel? = if (available) JniFp32GeluKernel else null

    override fun matmulFp16(): Fp16MatmulKernel? = if (available) JniFp16Matmul else null

    override fun matmulBf16(): Bf16MatmulKernel? = if (available) JniBf16Matmul else null

    override fun matmulQ8_0(): Q8_0MatmulKernel? = if (available) JniQ8_0Matmul else null

    override fun matmulQ4_0(): Q4_0MatmulKernel? = if (available) JniQ4_0Matmul else null

    override fun matmulQ4K(): Q4KMatmulKernel? = if (available) JniQ4KMatmul else null

    override fun matmulQ5K(): Q5KMatmulKernel? = if (available) JniQ5KMatmul else null

    override fun matmulQ6K(): Q6KMatmulKernel? = if (available) JniQ6KMatmul else null

    override fun matmulQ5_0(): Q5_0MatmulKernel? = if (available) JniQ5_0Matmul else null

    override fun matmulQ5_1(): Q5_1MatmulKernel? = if (available) JniQ5_1Matmul else null

    private object JniFp32Matmul : Fp32MatmulKernel {
        override fun matmul(
            a: FloatArray, aOffset: Int, aStride: Int,
            b: FloatArray, bOffset: Int, bStride: Int,
            out: FloatArray, outOffset: Int, outStride: Int,
            m: Int, n: Int, k: Int,
        ): Unit = JniKernels.fp32Matmul(
            a, aOffset, aStride, b, bOffset, bStride, out, outOffset, outStride, m, n, k
        )
    }

    private object JniFp32MatmulWt : Fp32MatmulWtKernel {
        override fun matmulWt(
            x: FloatArray, xOffset: Int,
            w: FloatArray, wOffset: Int,
            out: FloatArray, outOffset: Int,
            m: Int, n: Int, k: Int,
        ): Unit = JniKernels.fp32MatmulWt(x, xOffset, w, wOffset, out, outOffset, m, n, k)
    }

    private object JniFp16Matmul : Fp16MatmulKernel {
        override fun matmul(
            a: FloatArray, aOffset: Int, aStride: Int,
            b: ByteArray, bByteOffset: Int, bByteStride: Int,
            out: FloatArray, outOffset: Int, outStride: Int,
            m: Int, n: Int, k: Int,
        ): Unit = JniKernels.fp16Matmul(
            a, aOffset, aStride, b, bByteOffset, bByteStride, out, outOffset, outStride, m, n, k
        )
    }

    private object JniBf16Matmul : Bf16MatmulKernel {
        override fun matmul(
            a: FloatArray, aOffset: Int, aStride: Int,
            b: ByteArray, bByteOffset: Int, bByteStride: Int,
            out: FloatArray, outOffset: Int, outStride: Int,
            m: Int, n: Int, k: Int,
        ): Unit = JniKernels.bf16Matmul(
            a, aOffset, aStride, b, bByteOffset, bByteStride, out, outOffset, outStride, m, n, k
        )
    }

    private object JniQ8_0Matmul : Q8_0MatmulKernel {
        override fun matmul(
            input: FloatArray, inputOffset: Int,
            weight: ByteArray, weightByteOffset: Int,
            inputDim: Int, outputDim: Int,
            output: FloatArray, outputOffset: Int,
        ): Unit = JniKernels.q80Matmul(
            input, inputOffset, weight, weightByteOffset, inputDim, outputDim, output, outputOffset
        )
    }

    private object JniQ4_0Matmul : Q4_0MatmulKernel {
        override fun matmul(
            input: FloatArray, inputOffset: Int,
            weight: ByteArray, weightByteOffset: Int,
            inputDim: Int, outputDim: Int,
            output: FloatArray, outputOffset: Int,
        ): Unit = JniKernels.q40Matmul(
            input, inputOffset, weight, weightByteOffset, inputDim, outputDim, output, outputOffset
        )
    }

    private object JniQ5_0Matmul : Q5_0MatmulKernel {
        override fun matmul(
            input: FloatArray, inputOffset: Int,
            weight: ByteArray, weightByteOffset: Int,
            inputDim: Int, outputDim: Int,
            output: FloatArray, outputOffset: Int,
        ): Unit = JniKernels.q50Matmul(
            input, inputOffset, weight, weightByteOffset, inputDim, outputDim, output, outputOffset
        )
    }

    private object JniQ5_1Matmul : Q5_1MatmulKernel {
        override fun matmul(
            input: FloatArray, inputOffset: Int,
            weight: ByteArray, weightByteOffset: Int,
            inputDim: Int, outputDim: Int,
            output: FloatArray, outputOffset: Int,
        ): Unit = JniKernels.q51Matmul(
            input, inputOffset, weight, weightByteOffset, inputDim, outputDim, output, outputOffset
        )
    }

    private object JniQ4KMatmul : Q4KMatmulKernel {
        override fun matmul(
            input: FloatArray, inputOffset: Int,
            weight: ByteArray, weightByteOffset: Int,
            inputDim: Int, outputDim: Int,
            output: FloatArray, outputOffset: Int,
        ): Unit = JniKernels.q4kMatmul(
            input, inputOffset, weight, weightByteOffset, inputDim, outputDim, output, outputOffset
        )
    }

    private object JniQ5KMatmul : Q5KMatmulKernel {
        override fun matmul(
            input: FloatArray, inputOffset: Int,
            weight: ByteArray, weightByteOffset: Int,
            inputDim: Int, outputDim: Int,
            output: FloatArray, outputOffset: Int,
        ): Unit = JniKernels.q5kMatmul(
            input, inputOffset, weight, weightByteOffset, inputDim, outputDim, output, outputOffset
        )
    }

    private object JniQ6KMatmul : Q6KMatmulKernel {
        override fun matmul(
            input: FloatArray, inputOffset: Int,
            weight: ByteArray, weightByteOffset: Int,
            inputDim: Int, outputDim: Int,
            output: FloatArray, outputOffset: Int,
        ): Unit = JniKernels.q6kMatmul(
            input, inputOffset, weight, weightByteOffset, inputDim, outputDim, output, outputOffset
        )
    }
}

/**
 * `ServiceLoader`-friendly wrapper around [JniKernelProvider]: the service
 * machinery requires a public no-arg constructor, which a Kotlin `object`
 * does not expose. Mirrors `NativeKernelProviderFactory` on the JVM side.
 *
 * Listed in `META-INF/services/sk.ainet.backend.api.kernel.KernelProvider`;
 * `consumer-rules.pro` keeps both the entry and this class through R8.
 */
public class JniKernelProviderFactory : KernelProvider by JniKernelProvider
