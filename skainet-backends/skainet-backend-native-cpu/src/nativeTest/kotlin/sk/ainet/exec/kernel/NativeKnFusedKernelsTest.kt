package sk.ainet.exec.kernel

import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertSame
import kotlin.test.assertTrue
import sk.ainet.backend.api.kernel.KernelRegistry
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * The fused row kernels and the direct `x · Wᵀ` kernel through cinterop, checked against the common
 * scalar implementation of `DefaultCpuOps` within the rounding of a vectorised accumulation. The
 * shapes leave rows and columns off a multiple of the vector width.
 */
class NativeKnFusedKernelsTest {

    // The reference must be the common loops: no provider may be registered while it computes.
    @BeforeTest
    fun setUp() = KernelRegistry.clearForTesting()

    @AfterTest
    fun tearDown() = KernelRegistry.clearForTesting()

    private val ctx = DirectCpuExecutionContext()

    /** The common scalar implementation, the reference every tier is checked against. */
    private val reference = DefaultCpuOps(DenseTensorDataFactory(), Schedule.Sequential)

    private fun fill(size: Int, seed: Int, scale: Float = 1f) = FloatArray(size) { i -> (((i * 31 + seed * 17) % 23) - 11) / 11f * scale }

    private fun tensor(shape: Shape, values: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, values)

    private fun floats(t: Tensor<*, *>) = t.data.copyToFloatArray()

    private fun assertClose(expected: FloatArray, actual: FloatArray, what: String, rel: Float = 1e-5f, abs: Float = 1e-6f) {
        assertEquals(expected.size, actual.size, "$what size")
        var maxAbs = 0f
        for (v in expected) maxAbs = maxOf(maxAbs, abs(v))
        val tol = maxAbs * rel + abs
        for (i in expected.indices) {
            assertTrue(abs(expected[i] - actual[i]) <= tol, "$what[$i]: ${actual[i]} vs ${expected[i]} (tol $tol)")
        }
    }

    @Test
    fun the_provider_carries_the_fused_kernels() {
        assertSame(NativeKnFp32SoftmaxKernel, NativeKnKernelProvider.softmaxFp32())
        assertSame(NativeKnFp32NormKernel, NativeKnKernelProvider.normFp32())
        assertSame(NativeKnFp32AttentionKernel, NativeKnKernelProvider.attentionFp32())
        assertSame(NativeKnFp32MatmulWtKernel, NativeKnKernelProvider.matmulFp32Wt())
        assertSame(NativeKnFp32ConvKernel, NativeKnKernelProvider.convFp32())
        for (op in listOf("softmax", "layer_norm", "rms_norm", "sdpa", "conv")) {
            assertTrue(NativeKnKernelProvider.supports(op, listOf("Float32")), op)
        }
        assertTrue(NativeKnKernelProvider.supports("matmul_wt", listOf("Float32", "Float32")))
    }

    @Test
    fun softmax_and_log_softmax_match_the_common_loop() {
        for ((rows, cols) in listOf(1 to 1, 3 to 5, 7 to 33, 2 to 1500)) {
            val values = fill(rows * cols, rows + cols, scale = 4f)
            val x = tensor(Shape(rows, cols), values)
            for (log in listOf(false, true)) {
                // The kernel reads from an offset and writes behind a prefix that must stay as it is.
                val padded = FloatArray(3) { 9f } + values
                val out = FloatArray(2 + rows * cols) { -99f }
                NativeKnFp32SoftmaxKernel.softmaxRows(padded, 3, out, 2, rows, cols, log)
                val want = floats(if (log) reference.logSoftmax(x, 1) else reference.softmax(x, 1))
                assertClose(want, out.copyOfRange(2, out.size), "rows=$rows cols=$cols log=$log", rel = 1e-5f, abs = 1e-5f)
                assertEquals(-99f, out[0]); assertEquals(-99f, out[1])
            }
        }
    }

    @Test
    fun log_softmax_keeps_the_largest_entry_below_zero() {
        // Softmax collapse (#1646; Barron et al. 2026, arXiv:2610.31642): x - (max + log(sum)) is
        // exactly 0 at a dominating logit, and cross-entropy then has no gradient at the target.
        // The kernel returns -log1p(sum of the others). Two rows: one dominating entry, and a tie.
        val x = floatArrayOf(9f, -9f, -9f, 5f, 5f, -20f)
        val out = FloatArray(6)
        NativeKnFp32SoftmaxKernel.softmaxRows(x, 0, out, 0, 2, 3, log = true)
        val top = -kotlin.math.ln1p(2 * kotlin.math.exp(-18.0))
        val tie = -(kotlin.math.ln(2.0) + kotlin.math.ln1p(kotlin.math.exp(-25.0) / 2))
        val expected = doubleArrayOf(top, -18.0 + top, -18.0 + top, tie, tie, -25.0 + tie)
        for (i in expected.indices) {
            assertTrue(abs(expected[i] - out[i]) <= 1e-5 * abs(expected[i]), "[$i]: expected ${expected[i]}, got ${out[i]}")
        }
        assertTrue(out[0] < 0f, "the largest entry is below zero, got ${out[0]}")
    }

    @Test
    fun log_softmax_follows_the_margin_until_the_others_underflow() {
        // One logit above 9 others by a growing margin, in a row long enough for the vector lanes
        // and at every position of the largest entry within a lane. The standard form is exactly 0
        // from a margin of about 17; the fixed form follows -log1p(9 · exp(-margin)) as long as
        // exp(-margin) is a float at all.
        for (at in 0 until 10) for (margin in 1..85) {
            val x = FloatArray(10) { if (it == at) 3f else 3f - margin }
            val out = FloatArray(10)
            NativeKnFp32SoftmaxKernel.softmaxRows(x, 0, out, 0, 1, 10, log = true)
            val expected = -kotlin.math.ln1p(9 * kotlin.math.exp(-margin.toDouble()))
            assertTrue(out[at] < 0f, "margin $margin, largest at $at: got ${out[at]}")
            assertTrue(abs(expected - out[at]) <= 1e-4 * abs(expected), "margin $margin, largest at $at: expected $expected, got ${out[at]}")
            for (i in 0 until 10) if (i != at) {
                assertTrue(abs((-margin + expected) - out[i]) <= 1e-5 * margin, "margin $margin, entry $i: got ${out[i]}")
            }
        }
    }

    @Test
    fun an_empty_call_writes_nothing() {
        val out = FloatArray(4) { -1f }
        NativeKnFp32SoftmaxKernel.softmaxRows(FloatArray(0), 0, out, 0, 0, 8, false)
        NativeKnFp32NormKernel.layerNorm(FloatArray(0), 0, null, null, out, 0, 3, 0, 1e-5f)
        NativeKnFp32NormKernel.rmsNorm(FloatArray(0), 0, null, out, 0, 0, 0, 1e-5f)
        NativeKnFp32AttentionKernel.sdpa(FloatArray(0), FloatArray(0), FloatArray(0), out, 0, 2, 2, 3, 3, 4, 1f, false, 0, 0, IntArray(0), null, null)
        NativeKnFp32MatmulWtKernel.matmulWt(FloatArray(0), 0, FloatArray(0), 0, out, 0, 0, 4, 4)
        assertTrue(out.all { it == -1f })
        // No columns to multiply: the product is zero.
        NativeKnFp32MatmulWtKernel.matmulWt(FloatArray(0), 0, FloatArray(0), 0, out, 0, 2, 2, 0)
        assertTrue(out.all { it == 0f })
    }

    @Test
    fun layer_norm_and_rms_norm_match_a_reference_in_double() {
        for ((rows, cols) in listOf(1 to 1, 4 to 7, 5 to 320, 3 to 513)) {
            val x = fill(rows * cols, 3 + cols, scale = 2f)
            val gamma = fill(cols, 5).map { it + 1.5f }.toFloatArray()
            val beta = fill(cols, 7)
            val eps = 1e-5f
            for (affine in listOf(false, true)) {
                val g = gamma.takeIf { affine }
                val b = beta.takeIf { affine }
                val layer = FloatArray(rows * cols)
                val rms = FloatArray(rows * cols)
                NativeKnFp32NormKernel.layerNorm(x, 0, g, b, layer, 0, rows, cols, eps)
                NativeKnFp32NormKernel.rmsNorm(x, 0, g, rms, 0, rows, cols, eps)
                val wantLayer = FloatArray(rows * cols)
                val wantRms = FloatArray(rows * cols)
                for (r in 0 until rows) {
                    var mean = 0.0
                    var square = 0.0
                    for (c in 0 until cols) { mean += x[r * cols + c]; square += x[r * cols + c].toDouble() * x[r * cols + c] }
                    mean /= cols
                    square /= cols
                    var variance = 0.0
                    for (c in 0 until cols) { val d = x[r * cols + c] - mean; variance += d * d }
                    variance /= cols
                    for (c in 0 until cols) {
                        val scale = if (affine) gamma[c].toDouble() else 1.0
                        val shift = if (affine) beta[c].toDouble() else 0.0
                        wantLayer[r * cols + c] = ((x[r * cols + c] - mean) / sqrt(variance + eps) * scale + shift).toFloat()
                        wantRms[r * cols + c] = (x[r * cols + c] / sqrt(square + eps) * scale).toFloat()
                    }
                }
                assertClose(wantLayer, layer, "layerNorm rows=$rows cols=$cols affine=$affine", rel = 1e-4f, abs = 1e-4f)
                assertClose(wantRms, rms, "rmsNorm rows=$rows cols=$cols affine=$affine", rel = 1e-4f, abs = 1e-4f)
            }
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun lengthsTensor(lengths: IntArray): Tensor<DType, *> =
        ctx.fromIntArray<Int32, Int>(Shape(lengths.size), Int32::class, lengths) as Tensor<DType, *>

    @Test
    fun attention_matches_the_common_kernel_with_every_mask_rule() {
        val batch = 3
        val headDim = 8
        for ((heads, kvHeads) in listOf(4 to 4, 4 to 2)) for ((seqQ, seqKV) in listOf(6 to 6, 3 to 10, 1 to 7)) for (causal in listOf(false, true)) {
            val q = fill(batch * heads * seqQ * headDim, 1)
            val k = fill(batch * kvHeads * seqKV * headDim, 2)
            val v = fill(batch * kvHeads * seqKV * headDim, 3)
            val qT = tensor(Shape(batch, heads, seqQ, headDim), q)
            val kT = tensor(Shape(batch, kvHeads, seqKV, headDim), k)
            val vT = tensor(Shape(batch, kvHeads, seqKV, headDim), v)
            for (lengths in listOf(null, intArrayOf(seqKV, (seqKV + 1) / 2, 1))) for ((window, rightContext) in listOf(0 to 0, 3 to 0, 4 to 2)) {
                val what = "heads=$heads kv=$kvHeads seqQ=$seqQ seqKV=$seqKV causal=$causal lengths=${lengths?.toList()} window=$window rc=$rightContext"
                val got = FloatArray(batch * heads * seqQ * headDim)
                NativeKnFp32AttentionKernel.sdpa(
                    q, k, v, got, batch, heads, kvHeads, seqQ, seqKV, headDim,
                    (1.0 / sqrt(headDim.toDouble())).toFloat(), causal, window, rightContext, lengths, null, null,
                )
                val want = reference.scaledDotProductAttention(
                    qT, kT, vT, mask = null, scale = 0f, causal = causal,
                    keyLengths = lengths?.let { lengthsTensor(it) }, window = window, rightContext = rightContext,
                )
                assertClose(floats(want), got, what, rel = 1e-4f, abs = 1e-5f)
            }
        }
    }

    @Test
    fun attention_adds_a_dense_mask_of_every_broadcast_shape() {
        val q = fill(2 * 4 * 5 * 16, 5)
        val k = fill(2 * 2 * 9 * 16, 6)
        val v = fill(2 * 2 * 9 * 16, 7)
        val qT = tensor(Shape(2, 4, 5, 16), q)
        val kT = tensor(Shape(2, 2, 9, 16), k)
        val vT = tensor(Shape(2, 2, 9, 16), v)
        for (dims in listOf(intArrayOf(1, 1, 1, 9), intArrayOf(1, 1, 5, 9), intArrayOf(2, 4, 5, 9))) {
            val mask = fill(dims[0] * dims[1] * dims[2] * dims[3], 8)
            val got = FloatArray(2 * 4 * 5 * 16)
            NativeKnFp32AttentionKernel.sdpa(q, k, v, got, 2, 4, 2, 5, 9, 16, 0.3f, true, 0, 0, null, mask, dims)
            val want = reference.scaledDotProductAttention(
                qT, kT, vT, mask = tensor(Shape(dims[0], dims[1], dims[2], dims[3]), mask), scale = 0.3f, causal = true,
            )
            assertClose(floats(want), got, "mask ${dims.toList()}", rel = 1e-4f, abs = 1e-5f)
        }
    }

    @Test
    fun a_large_attention_call_runs_in_the_row_pool_and_matches() {
        // 12 heads × 150 queries = 1800 rows, above the threshold at which the row pool threads.
        val q = fill(12 * 150 * 64, 9)
        val k = fill(12 * 150 * 64, 10)
        val v = fill(12 * 150 * 64, 11)
        val got = FloatArray(12 * 150 * 64)
        NativeKnFp32AttentionKernel.sdpa(q, k, v, got, 1, 12, 12, 150, 150, 64, (1.0 / sqrt(64.0)).toFloat(), true, 0, 0, null, null, null)
        val shape = Shape(1, 12, 150, 64)
        val want = reference.scaledDotProductAttention(tensor(shape, q), tensor(shape, k), tensor(shape, v), causal = true)
        assertClose(floats(want), got, "12 heads, 150 positions", rel = 1e-4f, abs = 1e-5f)
    }

    @Test
    fun matmul_wt_reads_the_weight_as_it_is_stored() {
        val m = 5; val n = 7; val k = 33
        val x = fill(2 + m * k, 12)
        val w = fill(1 + n * k, 13)
        val out = FloatArray(3 + m * n) { -99f }
        NativeKnFp32MatmulWtKernel.matmulWt(x, 2, w, 1, out, 3, m, n, k)
        val want = FloatArray(m * n)
        for (i in 0 until m) for (o in 0 until n) {
            var acc = 0.0
            for (p in 0 until k) acc += x[2 + i * k + p].toDouble() * w[1 + o * k + p]
            want[i * n + o] = acc.toFloat()
        }
        assertClose(want, out.copyOfRange(3, out.size), "x · Wᵀ")
        assertTrue(out.take(3).all { it == -99f }, "the prefix of the output stays as it is")
    }
}
