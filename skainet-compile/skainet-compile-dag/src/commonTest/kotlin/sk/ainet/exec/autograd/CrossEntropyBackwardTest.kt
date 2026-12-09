package sk.ainet.exec.autograd

import kotlin.math.abs
import kotlin.math.exp
import kotlin.test.Test
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.trace.GraphSink
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * Regression for issue #862: CrossEntropyLoss must backpropagate to the
 * predictions. The index-target path used to build its result host-side (via
 * tensorDataFactory + fromData), which detached the tape and produced null /
 * zero gradients — training silently froze. The soft-target path only recorded
 * when the targets lived on the recording context.
 */
class CrossEntropyBackwardTest {

    private fun graphCtx(): DefaultGraphExecutionContext {
        val dataFactory = DenseTensorDataFactory()
        val graph = DefaultComputeGraph()
        return DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
            computeGraph = graph,
            baseSink = GraphSink(graph),
        )
    }

    private fun buf(t: Tensor<*, *>): FloatArray = (t.data as FloatArrayTensorData<*>).buffer

    private fun softmaxRow(logits: FloatArray): FloatArray {
        val m = logits.max()
        val ex = logits.map { exp((it - m).toDouble()) }
        val s = ex.sum()
        return FloatArray(logits.size) { (ex[it] / s).toFloat() }
    }

    @Test
    fun index_target_cross_entropy_backprops_to_predictions() {
        val c = graphCtx()
        val predsFlat = floatArrayOf(1f, 2f, 3f, 1f, 1f, 1f) // [2,3]
        val preds = c.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, predsFlat).withRequiresGrad()
        val targets = c.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(2, 0))

        val pair = c.record {
            CrossEntropyLoss().forward(preds, targets, this, Reduction.MEAN)
        }
        val loss = pair.second
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(preds))

        val grad = preds.grad
        assertNotNull(grad, "CrossEntropyLoss must populate preds.grad (was detached in #862)")

        // Analytic mean-CE gradient: (softmax(row) - oneHot) / N
        val n = 2
        val expected = FloatArray(6)
        val cls = intArrayOf(2, 0)
        for (row in 0 until 2) {
            val sm = softmaxRow(predsFlat.copyOfRange(row * 3, row * 3 + 3))
            for (j in 0 until 3) {
                expected[row * 3 + j] = (sm[j] - if (j == cls[row]) 1f else 0f) / n
            }
        }
        val actual = buf(grad)
        for (i in expected.indices) {
            assertTrue(abs(actual[i] - expected[i]) < 1e-4f, "[$i] expected ${expected[i]} got ${actual[i]}")
        }
    }

    @Test
    fun soft_target_cross_entropy_records_even_with_eager_targets() {
        val c = graphCtx()
        val predsFlat = floatArrayOf(1f, 3f, 2f, 0f) // [2,2]
        val preds = c.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, predsFlat).withRequiresGrad()

        // Targets created on a *separate, eager* context — the soft-target multiply
        // must still record through the predictions' ops.
        val eager = DirectCpuExecutionContext()
        val targets = eager.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, floatArrayOf(0.25f, 0.75f, 0.6f, 0.4f))

        val pair = c.record {
            CrossEntropyLoss().forward(preds, targets, this, Reduction.MEAN)
        }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(preds))

        val grad = preds.grad
        assertNotNull(grad, "soft-target CrossEntropyLoss must populate preds.grad")
        // Gradient must be non-trivial (not all zeros)
        assertTrue(buf(grad).any { abs(it) > 1e-6f }, "gradient should be non-zero")
    }

    /**
     * Softmax collapse (#1646; Barron et al. 2026, arXiv:2610.31642). With a margin above about
     * 16.6 the probability of the target rounds to 1 in FP32, and `q - 1` is exactly 0: the
     * target had no gradient and the gradients of the row summed to the missing part. The
     * values against the float64 reference are checked by ground-truth suite TS-021.
     */
    @Test
    fun a_dominating_target_keeps_its_gradient_and_the_row_sums_to_zero() {
        val c = graphCtx()
        val preds = c.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, floatArrayOf(9f, -9f, -9f)).withRequiresGrad()
        val targets = c.fromIntArray<Int32, Int>(Shape(1), Int32::class, intArrayOf(0))

        val pair = c.record { CrossEntropyLoss().forward(preds, targets, this, Reduction.MEAN) }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(preds))
        val grad = buf(assertNotNull(preds.grad))

        val small = exp(-18.0) / (1 + 2 * exp(-18.0)) // the probability of each other class
        val expected = doubleArrayOf(-2 * small, small, small)
        for (i in expected.indices) {
            assertTrue(abs(grad[i] - expected[i]) <= 1e-5 * abs(expected[i]), "grad[$i]: expected ${expected[i]}, got ${grad[i]}")
        }
        assertTrue(grad[0] < 0f, "the target has a gradient, got ${grad[0]}")
        assertTrue(abs(grad.sum()) <= 1e-5f * grad[1], "the gradients sum to zero, got ${grad.sum()}")
        // The loss is log1p of the other classes, not exactly 0.
        val loss = buf(pair.second).single()
        assertTrue(abs(loss - 2 * exp(-18.0)) <= 1e-5 * 2 * exp(-18.0), "loss: got $loss")
    }

    @Test
    fun the_gradient_of_a_dominating_softmax_entry_is_not_lost() {
        val c = graphCtx()
        val x = c.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, floatArrayOf(9f, -9f, -9f)).withRequiresGrad()
        val first = c.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, floatArrayOf(1f, 0f, 0f))

        // d softmax(x)[0] / dx
        val pair = c.record {
            val q = x.ops.softmax(x, 1)
            val picked = q.ops.multiply(q, first)
            picked.ops.sum(picked, null)
        }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(x))
        val grad = buf(assertNotNull(x.grad))

        val small = exp(-18.0) / (1 + 2 * exp(-18.0))
        val top = 1 - 2 * small
        val expected = doubleArrayOf(top * 2 * small, -top * small, -top * small)
        for (i in expected.indices) {
            assertTrue(abs(grad[i] - expected[i]) <= 1e-5 * abs(expected[i]), "grad[$i]: expected ${expected[i]}, got ${grad[i]}")
        }
    }

    /**
     * A class with a logit of -inf (a masked class) has probability 0 and log-probability -inf.
     * The loss used to multiply the log-probabilities by a one-hot, and 0 * -inf made the loss
     * and every gradient of the row NaN. Picking the target's entry gives what the class does not
     * exist would give, with a gradient of exactly 0 for the masked class.
     */
    @Test
    fun a_masked_class_leaves_loss_and_gradient_finite() {
        val c = graphCtx()
        val inf = Float.NEGATIVE_INFINITY
        val predsFlat = floatArrayOf(1f, inf, 3f, 2f, 0f, inf) // [2,3]
        val preds = c.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, predsFlat).withRequiresGrad()
        val targets = c.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(2, 0))

        val pair = c.record { CrossEntropyLoss().forward(preds, targets, this, Reduction.MEAN) }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(preds))
        val grad = buf(assertNotNull(preds.grad))

        // The same rows without the masked class.
        val first = softmaxRow(floatArrayOf(1f, 3f))
        val second = softmaxRow(floatArrayOf(2f, 0f))
        val loss = buf(pair.second).single()
        val expectedLoss = (-kotlin.math.ln(first[1].toDouble()) - kotlin.math.ln(second[0].toDouble())) / 2
        assertTrue(abs(loss - expectedLoss) < 1e-5, "loss: expected $expectedLoss, got $loss")
        val expected = floatArrayOf(first[0] / 2, 0f, (first[1] - 1f) / 2, (second[0] - 1f) / 2, second[1] / 2, 0f)
        for (i in expected.indices) {
            assertTrue(abs(grad[i] - expected[i]) < 1e-5f, "grad[$i]: expected ${expected[i]}, got ${grad[i]}")
        }
    }

    /** A target whose logit is -inf has probability 0: the loss is +inf, as in PyTorch, not NaN. */
    @Test
    fun a_masked_target_gives_an_infinite_loss() {
        val c = graphCtx()
        val preds = c.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, floatArrayOf(1f, Float.NEGATIVE_INFINITY, 0f))
        val targets = c.fromIntArray<Int32, Int>(Shape(1), Int32::class, intArrayOf(1))
        val loss = buf(CrossEntropyLoss().forward(preds, targets, c, Reduction.NONE)).single()
        assertTrue(loss == Float.POSITIVE_INFINITY, "loss: expected +inf, got $loss")
    }

    /** The target's entry is found by its row-major position, whatever the class dimension. */
    @Test
    fun the_class_dimension_need_not_be_last() {
        val c = graphCtx()
        // [3 classes, 2 samples]: column s holds the logits of sample s.
        val preds = c.fromFloatArray<FP32, Float>(Shape(3, 2), FP32::class, floatArrayOf(1f, 2f, 2f, 0f, 3f, 1f)).withRequiresGrad()
        val targets = c.fromIntArray<Int32, Int>(Shape(2), Int32::class, intArrayOf(2, 0))

        val pair = c.record { CrossEntropyLoss(dim = 0).forward(preds, targets, this, Reduction.NONE) }
        val losses = buf(pair.second)
        val first = softmaxRow(floatArrayOf(1f, 2f, 3f))
        val second = softmaxRow(floatArrayOf(2f, 0f, 1f))
        val expected = floatArrayOf(-kotlin.math.ln(first[2]), -kotlin.math.ln(second[0]))
        for (i in expected.indices) {
            assertTrue(abs(losses[i] - expected[i]) < 1e-5f, "loss[$i]: expected ${expected[i]}, got ${losses[i]}")
        }
    }
}
