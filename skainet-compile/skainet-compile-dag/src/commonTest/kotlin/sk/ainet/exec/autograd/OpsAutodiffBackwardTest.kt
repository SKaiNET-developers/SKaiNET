package sk.ainet.exec.autograd

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.tensor.ops.RoiAlignMode
import sk.ainet.lang.tensor.ops.ScatterReduction
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.trace.GraphSink
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * Finite-difference backward parity for the autodiff-gap-closing work: the three previously
 * implemented-but-unwired activations (elu, leakyRelu, permute) and the newly-differentiable ops
 * (cos, sin, tril, gather, indexSelect, unfold, convTranspose1d). Each analytic gradient is compared
 * to central finite difference of a sum-reduced output. Tolerance is generous (FP32 noise);
 * correctness, not precision.
 */
class OpsAutodiffBackwardTest {

    private fun ctx(): DefaultGraphExecutionContext {
        val dataFactory = DenseTensorDataFactory()
        val cpuOps = DefaultCpuOps(dataFactory)
        val graph = DefaultComputeGraph()
        return DefaultGraphExecutionContext(
            baseOps = cpuOps,
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
            computeGraph = graph,
            baseSink = GraphSink(graph),
        )
    }

    private fun floatTensor(c: DefaultGraphExecutionContext, shape: Shape, values: FloatArray): Tensor<FP32, Float> =
        c.fromFloatArray(shape, FP32::class, values)

    private fun intTensor(c: DefaultGraphExecutionContext, shape: Shape, values: IntArray): Tensor<DType, Any> {
        @Suppress("UNCHECKED_CAST")
        return c.fromIntArray<Int32, Int>(shape, Int32::class, values) as Tensor<DType, Any>
    }

    private fun buf(t: Tensor<*, *>): FloatArray = (t.data as FloatArrayTensorData<*>).buffer

    private fun FloatArray.sumElems(): Float {
        var s = 0f
        for (v in this) s += v
        return s
    }

    private fun assertGradMatchesFiniteDiff(
        xShape: Shape,
        x0: FloatArray,
        eps: Float = 1e-3f,
        tol: Float = 3e-2f,
        f: (DefaultGraphExecutionContext, Tensor<FP32, Float>) -> Tensor<FP32, Float>,
    ) {
        val ctx = ctx()
        val x = floatTensor(ctx, xShape, x0.copyOf()).withRequiresGrad()
        val pair = ctx.record {
            val out = f(this, x)
            out.ops.sum(out)
        }
        val sumOutput = pair.second
        val tape = pair.first as DefaultGradientTape
        tape.computeGradients(targets = listOf(sumOutput), sources = listOf(x))
        val analyticGrad = x.grad
        assertNotNull(analyticGrad, "tape should populate x.grad")
        val analytic = buf(analyticGrad)

        for (i in x0.indices) {
            val xPlus = x0.copyOf().also { it[i] += eps }
            val xMinus = x0.copyOf().also { it[i] -= eps }
            val ctxPlus = ctx()
            val ctxMinus = ctx()
            val fPlus = buf(f(ctxPlus, floatTensor(ctxPlus, xShape, xPlus))).sumElems()
            val fMinus = buf(f(ctxMinus, floatTensor(ctxMinus, xShape, xMinus))).sumElems()
            val fdGrad = (fPlus - fMinus) / (2 * eps)
            val diff = abs(analytic[i] - fdGrad)
            assertTrue(diff <= tol, "[$i] analytic=${analytic[i]} fd=$fdGrad diff=$diff tol=$tol")
        }
    }

    // ── previously implemented-but-unwired (the silent-grad bug) ──────────────

    @Test
    fun elu_backward_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(6), floatArrayOf(-1.5f, -0.4f, 0.3f, 0.9f, -0.7f, 1.2f), tol = 1e-2f) { _, x ->
            x.ops.elu(x, alpha = 1.0f)
        }
    }

    @Test
    fun leakyRelu_backward_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(6), floatArrayOf(-1.5f, -0.4f, 0.3f, 0.9f, -0.7f, 1.2f), tol = 1e-2f) { _, x ->
            x.ops.leakyRelu(x, negativeSlope = 0.1f)
        }
    }

    @Test
    fun permute_backward_routes_axes_inverse() {
        // sum(w ⊙ permute(x)) — the constant weight makes the upstream non-uniform, so a wrong
        // inverse-axes would fail (a plain sum(permute(x)) has all-ones grad and can't detect it).
        assertGradMatchesFiniteDiff(Shape(2, 3), FloatArray(6) { (it - 2) * 0.3f }, tol = 1e-2f) { c, x ->
            val p = x.ops.permute(x, intArrayOf(1, 0)) // [2,3] -> [3,2]
            val w = floatTensor(c, Shape(3, 2), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))
            x.ops.multiply(p, w)
        }
    }

    // ── trivial new diffs ─────────────────────────────────────────────────────

    @Test
    fun sin_backward_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(5), floatArrayOf(-1f, -0.3f, 0.2f, 0.8f, 1.4f), tol = 1e-2f) { _, x -> x.ops.sin(x) }
    }

    @Test
    fun cos_backward_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(5), floatArrayOf(-1f, -0.3f, 0.2f, 0.8f, 1.4f), tol = 1e-2f) { _, x -> x.ops.cos(x) }
    }

    @Test
    fun tril_backward_masks_upper_triangle() {
        // grad of sum(tril(x)) is the lower-triangular mask — position-dependent, so a no-op
        // backward (passing the full upstream) would fail.
        assertGradMatchesFiniteDiff(Shape(3, 3), FloatArray(9) { (it - 4) * 0.2f }, tol = 1e-2f) { _, x -> x.ops.tril(x, 0) }
    }

    // ── structural new diffs (scatter-add / fold / conv-transpose) ─────────────

    @Test
    fun gather_backward_scatter_adds_rows() {
        // table [vocab=4, emb=3], indices [0,2,2,1] -> row gradients = gather counts (1,1,2,0).
        assertGradMatchesFiniteDiff(Shape(4, 3), FloatArray(12) { (it - 6) * 0.1f }) { c, x ->
            val idx = intTensor(c, Shape(4), intArrayOf(0, 2, 2, 1))
            x.ops.gather(x, idx, dim = 0)
        }
    }

    @Test
    fun indexSelect_backward_scatter_adds_along_dim() {
        // x [3,4], dim=1, indices [0,2,2] -> col gradients = select counts (1,0,2,0).
        assertGradMatchesFiniteDiff(Shape(3, 4), FloatArray(12) { (it - 6) * 0.1f }) { c, x ->
            val idx = intTensor(c, Shape(3), intArrayOf(0, 2, 2))
            x.ops.indexSelect(x, idx, dim = 1)
        }
    }

    @Test
    fun gather_backward_scatter_adds_rows_with_rank2_indices() {
        // table [vocab=4, emb=3], indices [B=2,T=2] = [[0,2],[2,1]] -> same gather counts as the
        // rank-1 case above (1,1,2,0), just batched — the shape a token-embedding lookup uses.
        // Regression: gatherBackward read indices via a single flat index, which only matches
        // rank-1 indices tensors and threw for any indices rank != 1.
        assertGradMatchesFiniteDiff(Shape(4, 3), FloatArray(12) { (it - 6) * 0.1f }) { c, x ->
            val idx = intTensor(c, Shape(2, 2), intArrayOf(0, 2, 2, 1))
            x.ops.gather(x, idx, dim = 0)
        }
    }

    @Test
    fun indexSelect_backward_scatter_adds_along_dim_with_rank2_indices() {
        // x [3,4], dim=1, indices [2,2] = [[0,2],[2,0]] -> flat index sequence [0,2,2,0],
        // batched. Same regression as gather above.
        assertGradMatchesFiniteDiff(Shape(3, 4), FloatArray(12) { (it - 6) * 0.1f }) { c, x ->
            val idx = intTensor(c, Shape(2, 2), intArrayOf(0, 2, 2, 0))
            x.ops.indexSelect(x, idx, dim = 1)
        }
    }

    @Test
    fun gather_backward_scatter_adds_rows_with_rank3_indices() {
        // table [vocab=4, emb=2], indices [2,2,2] (volume 8) -> exercises the generic
        // multi-dim branch of gatherBackward's rowOf() (upstream rank 4, not the outIdx.size==2
        // fast path the rank-1/rank-2 cases above hit), e.g. a [batch, group, seq] lookup shape.
        assertGradMatchesFiniteDiff(Shape(4, 2), FloatArray(8) { (it - 4) * 0.1f }) { c, x ->
            val idx = intTensor(c, Shape(2, 2, 2), intArrayOf(0, 3, 1, 3, 2, 0, 3, 1))
            x.ops.gather(x, idx, dim = 0)
        }
    }

    @Test
    fun gather_backward_handles_single_index() {
        // numIndices=1 boundary: the smallest possible indices tensor, shape (1,1) not (1,) —
        // still rank >= 2, still must not throw and must scatter to exactly one row.
        assertGradMatchesFiniteDiff(Shape(3, 2), FloatArray(6) { (it - 3) * 0.1f }) { c, x ->
            val idx = intTensor(c, Shape(1, 1), intArrayOf(1))
            x.ops.gather(x, idx, dim = 0)
        }
    }

    @Test
    fun unfold_backward_folds_overlapping_windows() {
        // x [6], size 3, step 1 -> 4 windows; each element's grad = number of windows covering it.
        assertGradMatchesFiniteDiff(Shape(6), FloatArray(6) { (it - 3) * 0.25f }) { _, x ->
            x.ops.unfold(x, dim = 0, size = 3, step = 1)
        }
    }

    @Test
    fun convTranspose1d_backward_matches_finite_diff() {
        // input [1,1,3], weight [in=1, outPerGroup=1, k=2], stride 1, padding 0.
        val w = floatArrayOf(0.5f, -1.2f)
        assertGradMatchesFiniteDiff(Shape(1, 1, 3), floatArrayOf(0.3f, -0.2f, 0.7f)) { c, x ->
            val wT = floatTensor(c, Shape(1, 1, 2), w)
            x.ops.convTranspose1d(x, wT, null, stride = 1, padding = 0, outputPadding = 0, dilation = 1, groups = 1)
        }
    }

    @Test
    fun convTranspose2d_backward_matches_finite_diff() {
        // input [1,1,2,2], weight [in=1, outPerGroup=1, 2x2], stride 1, padding 0.
        val w = floatArrayOf(0.5f, -1.2f, 0.8f, 0.3f)
        assertGradMatchesFiniteDiff(Shape(1, 1, 2, 2), floatArrayOf(0.3f, -0.2f, 0.7f, 0.4f)) { c, x ->
            val wT = floatTensor(c, Shape(1, 1, 2, 2), w)
            x.ops.convTranspose2d(
                x, wT, null,
                stride = 1 to 1, padding = 0 to 0, outputPadding = 0 to 0, dilation = 1 to 1, groups = 1,
            )
        }
    }

    @Test
    fun convTranspose2d_backward_stride2_padding1_matches_finite_diff() {
        // Strided + padded variant: exercises the oh/ow bounds checks in the adjoint.
        val w = floatArrayOf(0.5f, -1.2f, 0.8f, 0.3f, -0.4f, 0.9f, 0.2f, -0.6f, 1.1f)
        assertGradMatchesFiniteDiff(Shape(1, 1, 2, 2), floatArrayOf(0.3f, -0.2f, 0.7f, 0.4f)) { c, x ->
            val wT = floatTensor(c, Shape(1, 1, 3, 3), w)
            x.ops.convTranspose2d(
                x, wT, null,
                stride = 2 to 2, padding = 1 to 1, outputPadding = 1 to 1, dilation = 1 to 1, groups = 1,
            )
        }
    }

    // DARC review of convTranspose2d (#1378): the two cases above differentiate the input only,
    // with groups = 1 and dilation = 1. These cover the rest of the adjoint.

    private val ct2dInput = FloatArray(1 * 4 * 2 * 3) { ((it * 7) % 11 - 5) * 0.1f }
    private val ct2dWeight = FloatArray(4 * 2 * 2 * 2) { ((it * 5) % 13 - 6) * 0.1f }
    private val ct2dBias = floatArrayOf(0.3f, -0.1f, 0.2f, -0.4f)
    private val ct2dMix = FloatArray(4 * 5 * 6) { 1f + (it % 7) * 0.1f } // non-uniform upstream

    /** groups = 2, dilation (2, 1), stride (2, 1), padding (1, 0), bias: output [1, 4, 4, 4], weighted by [ct2dMix]. */
    private fun ct2dGrouped(c: DefaultGraphExecutionContext, x: Tensor<FP32, Float>, w: Tensor<FP32, Float>, b: Tensor<FP32, Float>): Tensor<FP32, Float> {
        val y = x.ops.convTranspose2d(
            x, w, b,
            stride = 2 to 1, padding = 1 to 0, outputPadding = 1 to 0, dilation = 2 to 1, groups = 2,
        )
        return y.ops.multiply(y, floatTensor(c, y.shape, ct2dMix.copyOf(y.shape.volume)))
    }

    @Test
    fun convTranspose2d_backward_grouped_dilated_input_gradient_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(1, 4, 2, 3), ct2dInput, tol = 1e-2f) { c, x ->
            ct2dGrouped(c, x, floatTensor(c, Shape(4, 2, 2, 2), ct2dWeight), floatTensor(c, Shape(4), ct2dBias))
        }
    }

    @Test
    fun convTranspose2d_backward_grouped_dilated_weight_gradient_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(4, 2, 2, 2), ct2dWeight, tol = 1e-2f) { c, w ->
            ct2dGrouped(c, floatTensor(c, Shape(1, 4, 2, 3), ct2dInput), w, floatTensor(c, Shape(4), ct2dBias))
        }
    }

    @Test
    fun convTranspose2d_backward_bias_gradient_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(4), ct2dBias, tol = 1e-2f) { c, b ->
            ct2dGrouped(c, floatTensor(c, Shape(1, 4, 2, 3), ct2dInput), floatTensor(c, Shape(4, 2, 2, 2), ct2dWeight), b)
        }
    }

    // ── regression: softmax/logSoftmax backward with a negative dim on rank>=3 (issue #863) ──

    @Test
    fun softmax_backward_negative_dim_rank3_matches_finite_diff() {
        // `softmax(dim = -1)` on a [2,2,3] tensor previously crashed in backward
        // because broadcastToInput skipped re-expanding the reduced (negative) axis.
        assertGradMatchesFiniteDiff(Shape(2, 2, 3), FloatArray(12) { (it - 6) * 0.2f }, tol = 1e-2f) { c, x ->
            val w = floatTensor(c, Shape(2, 2, 3), FloatArray(12) { 1f + it * 0.1f })
            x.ops.multiply(x.ops.softmax(x, dim = -1), w) // non-uniform upstream so a wrong grad is detectable
        }
    }

    @Test
    fun logSoftmax_backward_negative_dim_rank3_matches_finite_diff() {
        assertGradMatchesFiniteDiff(Shape(2, 2, 3), FloatArray(12) { (it - 6) * 0.2f }, tol = 1e-2f) { c, x ->
            val w = floatTensor(c, Shape(2, 2, 3), FloatArray(12) { 1f + it * 0.1f })
            x.ops.multiply(x.ops.logSoftmax(x, dim = -1), w)
        }
    }

    // ── regression: variance backward on rank>=3 with a reduced axis (issue #864) ──

    @Test
    fun variance_backward_rank3_matches_finite_diff() {
        // `variance(dim = 2)` on a [2,2,3] tensor previously threw "shapes cannot be
        // broadcasted" because the reduced mean/upstream were not re-expanded.
        assertGradMatchesFiniteDiff(Shape(2, 2, 3), FloatArray(12) { (it - 5) * 0.3f }, tol = 2e-2f) { c, x ->
            val v = x.ops.variance(x, dim = 2)            // [2,2]
            val w = floatTensor(c, Shape(2, 2), floatArrayOf(1f, 0.5f, 1.5f, 0.7f))
            x.ops.multiply(v, w)
        }
    }

    // ── the index operations of detection models (#1751) ──────────────────────

    private fun longTensor(c: DefaultGraphExecutionContext, shape: Shape, vararg values: Long): Tensor<DType, Any> {
        @Suppress("UNCHECKED_CAST")
        return c.fromLongArray(shape, values) as Tensor<DType, Any>
    }

    private val spread = FloatArray(12) { ((it * 7) % 12 - 5.5f) * 0.3f } // twelve distinct values, 0.3 apart

    @Test
    fun gatherElements_backward_adds_each_gradient_back_where_the_element_came_from() {
        // Row 0 reads column 3 twice, row 2 reads nothing of columns 0 and 1.
        assertGradMatchesFiniteDiff(Shape(3, 4), spread) { c, x ->
            x.ops.gatherElements(x, longTensor(c, Shape(3, 2), 3, 3, 0, 2, 3, 2), 1)
        }
        // Along the first axis, with 32-bit positions.
        assertGradMatchesFiniteDiff(Shape(3, 4), spread) { c, x ->
            x.ops.gatherElements(x, intTensor(c, Shape(2, 4), intArrayOf(0, 2, 2, 1, 1, 2, 0, 1)), 0)
        }
    }

    @Test
    fun gatherNd_backward_adds_the_slices_back_at_their_rows() {
        // Whole rows of a [3, 4] tensor, one of them twice.
        assertGradMatchesFiniteDiff(Shape(3, 4), spread) { c, x -> x.ops.gatherNd(x, longTensor(c, Shape(3, 1), 2, 0, 2), 0) }
        // Single elements.
        assertGradMatchesFiniteDiff(Shape(3, 4), spread) { c, x -> x.ops.gatherNd(x, longTensor(c, Shape(2, 2), 0, 3, 2, 1), 0) }
    }

    @Test
    fun gatherNd_backward_with_a_batch_axis_stays_in_its_batch() {
        // [2, 3, 2]: each batch reads two of its three rows; batch 1 reads row 2 twice.
        assertGradMatchesFiniteDiff(Shape(2, 3, 2), spread) { c, x ->
            x.ops.gatherNd(x, longTensor(c, Shape(2, 2, 1), 0, 1, 2, 2), 1)
        }
    }

    @Test
    fun topK_backward_sends_the_gradient_to_the_chosen_elements() {
        assertGradMatchesFiniteDiff(Shape(3, 4), spread) { _, x -> x.ops.topK(x, 2).values }
        assertGradMatchesFiniteDiff(Shape(3, 4), spread) { _, x -> x.ops.topK(x, 2, 0, false).values }
    }

    private val rows = longArrayOf(0, 1, 2, 3) // two elements of a [3, 4] tensor: [0, 1] and [2, 3]

    @Test
    fun scatterNd_backward_for_the_input() {
        for (reduction in listOf(ScatterReduction.NONE, ScatterReduction.ADD, ScatterReduction.MAX, ScatterReduction.MIN)) {
            assertGradMatchesFiniteDiff(Shape(3, 4), spread) { c, x ->
                // One update above and one below what it meets, so MAX and MIN each keep one.
                x.ops.scatterNd(x, longTensor(c, Shape(2, 2), *rows), floatTensor(c, Shape(2), floatArrayOf(5f, -5f)), reduction)
            }
        }
    }

    @Test
    fun scatterNd_backward_for_the_updates() {
        for (reduction in listOf(ScatterReduction.NONE, ScatterReduction.ADD, ScatterReduction.MAX, ScatterReduction.MIN)) {
            assertGradMatchesFiniteDiff(Shape(2), floatArrayOf(0.4f, -0.2f)) { c, updates ->
                val base = floatTensor(c, Shape(3, 4), FloatArray(12) { if (it == 1) -1f else 1f })
                updates.ops.scatterNd(base, longTensor(c, Shape(2, 2), *rows), updates, reduction)
            }
        }
        // Whole rows as updates, the same row twice: ADD gives each its gradient.
        assertGradMatchesFiniteDiff(Shape(2, 4), FloatArray(8) { it * 0.1f }) { c, updates ->
            val base = floatTensor(c, Shape(3, 4), FloatArray(12) { 1f })
            updates.ops.scatterNd(base, longTensor(c, Shape(2, 1), 1, 1), updates, ScatterReduction.ADD)
        }
    }

    private val map = FloatArray(64) { ((it * 37) % 64 - 31.5f) * 0.11f } // [2, 2, 4, 4], distinct values

    private fun roiAlignGradient(
        mode: RoiAlignMode, samplingRatio: Int = 2, aligned: Boolean = true, scale: Float = 1f,
        outH: Int = 2, outW: Int = 2,
    ) {
        assertGradMatchesFiniteDiff(Shape(2, 2, 4, 4), map) { c, x ->
            // Three regions over two pictures; the last overlaps the first and leaves the map.
            val regions = floatTensor(c, Shape(3, 4), floatArrayOf(0.3f, 0.4f, 2.9f, 3.1f, 1.1f, 0.2f, 3.6f, 2.3f, 1.5f, 1.2f, 5.5f, 4.8f))
            x.ops.roiAlign(x, regions, longTensor(c, Shape(3), 0, 1, 0), outH, outW, samplingRatio, scale, aligned, mode)
        }
    }

    @Test
    fun roiAlign_backward_spreads_the_gradient_over_the_neighbours_of_each_point() {
        roiAlignGradient(RoiAlignMode.AVERAGE)
        roiAlignGradient(RoiAlignMode.AVERAGE, samplingRatio = 0) // points chosen from the size of the region
        roiAlignGradient(RoiAlignMode.AVERAGE, aligned = false)
        roiAlignGradient(RoiAlignMode.AVERAGE, scale = 0.5f, outH = 3, outW = 1)
    }

    @Test
    fun roiAlign_backward_in_mode_max_goes_to_the_neighbour_that_won() {
        roiAlignGradient(RoiAlignMode.MAX)
        roiAlignGradient(RoiAlignMode.MAX, samplingRatio = 0, aligned = false)
    }

    // ── differentiable, rule not written yet (#1751) ──────────────────────────

    @Test
    fun backward_through_an_operation_without_a_rule_fails_and_names_the_issue() {
        // A gradient that reaches scatterNd with MULTIPLY must not be dropped without a word:
        // training would go on with a wrong gradient.
        val cases: Map<String, (DefaultGraphExecutionContext, Tensor<FP32, Float>) -> Tensor<FP32, Float>> = mapOf(
            "scatterNd" to { c, x ->
                x.ops.scatterNd(
                    x, longTensor(c, Shape(1, 2), 0, 1), floatTensor(c, Shape(1), floatArrayOf(9f)), ScatterReduction.MULTIPLY,
                )
            },
        )
        for ((name, f) in cases) {
            val ctx = ctx()
            val x = floatTensor(ctx, Shape(2, 2), floatArrayOf(1f, 2f, 3f, 4f)).withRequiresGrad()
            val pair = ctx.record {
                val out = f(this, x)
                out.ops.sum(out)
            }
            val tape = pair.first as DefaultGradientTape
            val failure = kotlin.test.assertFailsWith<UnsupportedOperationException>(name) {
                tape.computeGradients(targets = listOf(pair.second), sources = listOf(x))
            }
            assertTrue(name in failure.message!! && "#1751" in failure.message!!, "$name: ${failure.message}")
        }
    }

    @Test
    fun an_operation_without_a_rule_is_no_obstacle_where_no_gradient_reaches_it() {
        // A scatterNd with MULTIPLY on a branch the loss does not use: the loss trains as before.
        val ctx = ctx()
        val x = floatTensor(ctx, Shape(2, 2), floatArrayOf(1f, 2f, 3f, 4f)).withRequiresGrad()
        val pair = ctx.record {
            x.ops.scatterNd(
                x, longTensor(this, Shape(1, 2), 0, 1), floatTensor(this, Shape(1), floatArrayOf(9f)), ScatterReduction.MULTIPLY,
            )
            x.ops.sum(x.ops.multiply(x, x))
        }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(x))
        kotlin.test.assertContentEquals(floatArrayOf(2f, 4f, 6f, 8f), buf(assertNotNull(x.grad)))
    }
}
