package sk.ainet.exec.kernel.jni

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import sk.ainet.backend.api.kernel.KernelRegistry
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.exec.kernel.ScalarKernelProvider
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.FusedNormOps
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * On-device parity of the fused dense FP32 kernels behind JNI (#1276): softmax and log-softmax,
 * layer norm and RMS norm, scaled dot-product attention, convolution, GELU.
 *
 * Each operation is computed twice by the ops class of the CPU backend: once with only the
 * scalar provider registered, which is the Kotlin loop Android ran before, and once with the JNI
 * provider. Layer norm and RMS norm have no fused Kotlin loop (the layer composes them from
 * other operations), so they are checked against a reference in doubles written here.
 */
@RunWith(AndroidJUnit4::class)
class JniFusedKernelParityTest {
    private val ctx = DirectCpuExecutionContext()
    private val ops: TensorOps = ctx.ops

    @Before
    fun providerIsThere() {
        assertTrue("the JNI kernel provider must be available on the device", JniKernelProvider.isAvailable())
    }

    @After
    fun bothProvidersAgain() = useJni(true)

    /** Registers the scalar provider alone, or with the JNI provider above it. */
    private fun useJni(jni: Boolean) {
        KernelRegistry.clearForTesting()
        KernelRegistry.register(ScalarKernelProvider)
        if (jni) KernelRegistry.register(JniKernelProvider)
    }

    private fun floats(seed: Int, vararg dims: Int, spread: Float = 4f): Tensor<FP32, Float> {
        val rng = Random(seed)
        val shape = Shape(*dims)
        return ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { (rng.nextFloat() - 0.5f) * spread })
    }

    /** [compute] with the Kotlin loops and with the JNI kernels; the two results as arrays. */
    private fun both(compute: () -> Tensor<FP32, Float>): Pair<FloatArray, FloatArray> {
        useJni(false)
        val reference = compute().data.copyToFloatArray()
        useJni(true)
        val native = compute().data.copyToFloatArray()
        return reference to native
    }

    /** The largest difference, relative to the larger of the value and [floor]. */
    private fun worst(expected: FloatArray, actual: FloatArray, floor: Float = 1e-3f): Float {
        assertEquals("size", expected.size, actual.size)
        var w = 0f
        for (i in expected.indices) {
            assertTrue("element $i is ${actual[i]}", actual[i].isFinite() || !expected[i].isFinite())
            w = max(w, abs(expected[i] - actual[i]) / max(abs(expected[i]), floor))
        }
        return w
    }

    private fun rms(values: FloatArray): Float {
        var sum = 0.0
        for (v in values) sum += v.toDouble() * v
        return max(sqrt(sum / max(values.size, 1)).toFloat(), 1e-6f)
    }

    /**
     * The difference of every element, relative to the larger of the element and [floor]. Without
     * a [floor] that is the root mean square of the result: a sum of many terms that cancel is as
     * exact as its terms are large, not as it is small itself.
     */
    private fun assertClose(what: String, expected: FloatArray, actual: FloatArray, bound: Float, floor: Float = rms(expected)) {
        val w = worst(expected, actual, floor)
        Log.i(TAG, "parity %-34s worst relative difference %.3g (bound %.1g)".format(what, w, bound))
        assertTrue("$what: worst relative difference $w is above $bound", w <= bound)
    }

    @Test
    fun the_provider_carries_the_fused_kernels() {
        assertNotNull(JniKernelProvider.softmaxFp32())
        assertNotNull(JniKernelProvider.normFp32())
        assertNotNull(JniKernelProvider.attentionFp32())
        assertNotNull(JniKernelProvider.convFp32())
        assertNotNull(JniKernelProvider.geluFp32())
    }

    @Test
    fun softmax_and_log_softmax_match_the_kotlin_loop() {
        // 37 rows of 301: more than one chunk for the row pool, and a row that is no multiple of four.
        val x = floats(1, 37, 301, spread = 12f)
        val (soft, softNative) = both { ops.softmax(x, -1) }
        assertClose("softmax [37, 301]", soft, softNative, SOFTMAX_BOUND, floor = 1e-6f)
        val (log, logNative) = both { ops.logSoftmax(x, -1) }
        assertClose("logSoftmax [37, 301]", log, logNative, SOFTMAX_BOUND, floor = 1e-3f)
        // Each row of a softmax sums to one.
        for (r in 0 until 37) {
            var sum = 0.0
            for (c in 0 until 301) sum += softNative[r * 301 + c]
            assertEquals("row $r", 1.0, sum, 1e-5)
        }
    }

    @Test
    fun layer_norm_and_rms_norm_match_a_reference_in_doubles() {
        val rows = 29; val cols = 385; val eps = 1e-5f
        val x = floats(2, rows, cols)
        val gamma = floats(3, cols, spread = 2f)
        val beta = floats(4, cols, spread = 2f)
        val xs = x.data.copyToFloatArray(); val g = gamma.data.copyToFloatArray(); val b = beta.data.copyToFloatArray()
        val layer = FloatArray(rows * cols); val rms = FloatArray(rows * cols); val plain = FloatArray(rows * cols)
        for (r in 0 until rows) {
            var mean = 0.0; var square = 0.0
            for (c in 0 until cols) { mean += xs[r * cols + c]; square += xs[r * cols + c].toDouble() * xs[r * cols + c] }
            mean /= cols
            var variance = 0.0
            for (c in 0 until cols) { val d = xs[r * cols + c] - mean; variance += d * d }
            val inv = 1.0 / sqrt(variance / cols + eps)
            val invRms = 1.0 / sqrt(square / cols + eps)
            for (c in 0 until cols) {
                layer[r * cols + c] = ((xs[r * cols + c] - mean) * inv * g[c] + b[c]).toFloat()
                plain[r * cols + c] = ((xs[r * cols + c] - mean) * inv).toFloat()
                rms[r * cols + c] = (xs[r * cols + c] * invRms * g[c]).toFloat()
            }
        }
        useJni(true)
        val fused = ops as FusedNormOps
        val layerNative = fused.layerNorm(x, gamma, beta, eps, 1) ?: error("no layer norm kernel behind the ops class")
        assertClose("layerNorm [29, 385]", layer, layerNative.data.copyToFloatArray(), NORM_BOUND)
        assertClose("layerNorm, no gamma and beta", plain, fused.layerNorm(x, null, null, eps, 1)!!.data.copyToFloatArray(), NORM_BOUND)
        assertClose("rmsNorm [29, 385]", rms, fused.rmsNorm(x, gamma, eps, 1)!!.data.copyToFloatArray(), NORM_BOUND)
    }

    @Test
    fun attention_matches_the_kotlin_loop_with_every_kind_of_mask() {
        val q = floats(5, 2, 4, 33, 16, spread = 2f)
        val k = floats(6, 2, 4, 33, 16, spread = 2f)
        val v = floats(7, 2, 4, 33, 16, spread = 2f)
        val (plain, plainNative) = both { ops.scaledDotProductAttention(q, k, v) }
        assertClose("attention [2, 4, 33, 16]", plain, plainNative, ATTENTION_BOUND)

        val (causal, causalNative) = both { ops.scaledDotProductAttention(q, k, v, causal = true) }
        assertClose("attention, causal", causal, causalNative, ATTENTION_BOUND)

        val (window, windowNative) = both { ops.scaledDotProductAttention(q, k, v, window = 8, rightContext = 2) }
        assertClose("attention, window 8 + 2", window, windowNative, ATTENTION_BOUND)

        @Suppress("UNCHECKED_CAST")
        val lengths = ctx.fromIntArray<sk.ainet.lang.types.Int32, Int>(Shape(2), sk.ainet.lang.types.Int32::class, intArrayOf(33, 20)) as Tensor<DType, *>
        val (padded, paddedNative) = both { ops.scaledDotProductAttention(q, k, v, keyLengths = lengths) }
        assertClose("attention, key lengths", padded, paddedNative, ATTENTION_BOUND)

        val mask = floats(8, 1, 1, 33, 33, spread = 6f)
        val (masked, maskedNative) = both { ops.scaledDotProductAttention(q, k, v, mask = mask) }
        assertClose("attention, dense mask", masked, maskedNative, ATTENTION_BOUND)

        // Grouped-query heads: four query heads over two key heads.
        val k2 = floats(9, 2, 2, 33, 16, spread = 2f)
        val v2 = floats(10, 2, 2, 33, 16, spread = 2f)
        val (grouped, groupedNative) = both { ops.scaledDotProductAttention(q, k2, v2, causal = true) }
        assertClose("attention, grouped heads", grouped, groupedNative, ATTENTION_BOUND)
    }

    @Test
    fun gelu_matches_the_kotlin_loop_in_both_forms() {
        // Values from the flat tails through the bend around zero. The bound is on the difference
        // itself (the floor of 1 makes it so for the values here): far on the negative side the
        // result is `x` times a difference of two numbers near 1, so one bit of `tanh` or `erf`
        // is 1e-7 of a result that is itself close to zero.
        val x = floats(18, 41, 257, spread = 14f)
        val (tanh, tanhNative) = both { ops.gelu(x, true) }
        assertClose("gelu, tanh form", tanh, tanhNative, GELU_BOUND, floor = 1f)
        // The Kotlin loop approximates erf to 1.5e-7; the kernel calls the erf of libm.
        val (erf, erfNative) = both { ops.gelu(x, false) }
        assertClose("gelu, erf form", erf, erfNative, GELU_BOUND, floor = 1f)
    }

    @Test
    fun convolution_matches_the_kotlin_loop() {
        // The two layers of a Whisper stem, narrow: kernel 3, padding 1, stride 1 and stride 2.
        val x = floats(11, 2, 12, 101, spread = 2f)
        val w = floats(12, 24, 12, 3, spread = 1f)
        val bias = floats(13, 24, spread = 1f)
        val (one, oneNative) = both { ops.conv1d(x, w, bias, stride = 1, padding = 1) }
        assertClose("conv1d k=3 s=1 p=1", one, oneNative, CONV_BOUND)
        val (two, twoNative) = both { ops.conv1d(x, w, bias, stride = 2, padding = 1) }
        assertClose("conv1d k=3 s=2 p=1", two, twoNative, CONV_BOUND)
        val (noBias, noBiasNative) = both { ops.conv1d(x, w, null, stride = 1, padding = 0, dilation = 2) }
        assertClose("conv1d dilation 2, no bias", noBias, noBiasNative, CONV_BOUND)

        val wGroups = floats(14, 24, 4, 3, spread = 1f)
        val (grouped, groupedNative) = both { ops.conv1d(x, wGroups, bias, stride = 1, padding = 1, groups = 3) }
        assertClose("conv1d groups 3", grouped, groupedNative, CONV_BOUND)

        val image = floats(15, 2, 6, 19, 23, spread = 2f)
        val w2 = floats(16, 10, 6, 3, 3, spread = 1f)
        val bias2 = floats(17, 10, spread = 1f)
        val (plane, planeNative) = both { ops.conv2d(image, w2, bias2, stride = 2 to 1, padding = 1 to 1) }
        assertClose("conv2d 3x3 s=(2,1) p=1", plane, planeNative, CONV_BOUND)
    }

    /**
     * Times the operations of one whisper-tiny encoder layer and its stem with the Kotlin loops
     * and with the JNI kernels, and writes the times to the log (tag [TAG]). Nothing is asserted
     * on the times: an emulator and a phone differ too much for a bound that holds on both.
     */
    @Test
    fun timings_of_a_whisper_tiny_encoder_step() {
        fun time(repeats: Int, block: () -> Unit): Double {
            block()
            var best = Long.MAX_VALUE
            repeat(repeats) { val t = System.nanoTime(); block(); best = minOf(best, System.nanoTime() - t) }
            return best / 1e6
        }
        fun line(what: String, block: () -> Unit) {
            useJni(false)
            val kotlin = time(2, block)
            useJni(true)
            val native = time(5, block)
            Log.i(TAG, "timing %-40s kotlin %9.2f ms   jni %8.2f ms   %.1fx".format(what, kotlin, native, kotlin / native))
        }
        Log.i(TAG, "=== whisper-tiny encoder shapes, library tier ${JniKernelProvider.activeVariant}, ${Runtime.getRuntime().availableProcessors()} cores ===")
        val scores = floats(21, 1500, 1500, spread = 8f)
        line("softmax [1500, 1500]") { ops.softmax(scores, -1) }
        val q = floats(22, 1, 6, 1500, 64, spread = 1f)
        line("attention [1, 6, 1500, 64]") { ops.scaledDotProductAttention(q, q, q) }
        val mel = floats(23, 1, 80, 3000, spread = 2f)
        val w1 = floats(24, 384, 80, 3, spread = 0.2f)
        val b1 = floats(25, 384, spread = 0.2f)
        line("conv1d [384, 80, 3] over 3000, stride 1") { ops.conv1d(mel, w1, b1, stride = 1, padding = 1) }
        val hidden = floats(26, 1, 384, 3000, spread = 2f)
        val w2 = floats(27, 384, 384, 3, spread = 0.1f)
        line("conv1d [384, 384, 3] over 3000, stride 2") { ops.conv1d(hidden, w2, b1, stride = 2, padding = 1) }

        // Layer norm has no Kotlin loop of its own in the ops class: the kernel alone.
        val states = floats(28, 1500, 384)
        val gamma = floats(29, 384); val beta = floats(30, 384)
        useJni(true)
        val norm = time(5) { (ops as FusedNormOps).layerNorm(states, gamma, beta, 1e-5f, 1) }
        Log.i(TAG, "timing %-40s jni %8.2f ms".format("layerNorm [1500, 384]", norm))
        val mlp = floats(31, 1500, 1536)
        line("gelu [1500, 1536], tanh form") { ops.gelu(mlp, true) }
        line("gelu [1500, 1536], erf form") { ops.gelu(mlp, false) }
    }

    private companion object {
        const val TAG = "SKaiNET-1276"
        // The differences measured on arm64 are below 1e-6 (see the log lines of this test).
        const val SOFTMAX_BOUND = 1e-5f
        const val NORM_BOUND = 1e-5f
        const val ATTENTION_BOUND = 1e-5f
        const val CONV_BOUND = 1e-5f
        const val GELU_BOUND = 1e-6f
    }
}
