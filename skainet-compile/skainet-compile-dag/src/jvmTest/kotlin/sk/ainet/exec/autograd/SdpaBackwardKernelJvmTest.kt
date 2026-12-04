package sk.ainet.exec.autograd

import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32

/**
 * The backward pass of scaled dot-product attention on the JVM CPU backend (#1636): its five batched
 * products have a kernel, so it runs with strict kernels on, and the gradients equal those of the
 * portable per-element path. [SdpaBackwardTest] holds that path to finite differences and to PyTorch.
 */
class SdpaBackwardKernelJvmTest {
    private companion object { const val STRICT = "skainet.strict.kernels" }

    private fun randn(n: Int, seed: Int): FloatArray = Random(seed).let { r -> FloatArray(n) { (r.nextFloat() * 2f - 1f) * 1.5f } }

    /** Gradients of `sum(sdpa(q, k, v) ⊙ w)` for q, k and v, computed with [ops]. */
    private fun gradients(ops: TensorOps, q: Shape, kv: Shape, causal: Boolean): List<FloatArray> {
        val c = DefaultGraphExecutionContext(baseOps = ops, phase = Phase.TRAIN, createTapeFactory = { _ -> DefaultGradientTape() })
        val xs = listOf(q, kv, kv).mapIndexed { i, s -> c.fromFloatArray<FP32, Float>(s, FP32::class, randn(s.volume, 10 + i)).withRequiresGrad() }
        val w = c.fromFloatArray<FP32, Float>(q, FP32::class, randn(q.volume, 20))
        val (tape, loss) = c.record {
            val out = c.ops.scaledDotProductAttention(xs[0], xs[1], xs[2], causal = causal)
            val weighted = out.ops.multiply(out, w)
            weighted.ops.sum(weighted)
        }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = xs)
        return xs.mapIndexed { i, x -> assertNotNull(x.grad, "input $i has no gradient").data.copyToFloatArray() }
    }

    @Test
    fun backward_runs_with_strict_kernels_and_matches_the_portable_path() {
        // (query shape, key/value shape, causal): self-attention, and grouped-query attention with two
        // query heads per key head, where the key and value broadcast over the repeat dimension.
        val cases: List<Triple<Shape, Shape, Boolean>> = listOf(
            Triple(Shape(2, 3, 20, 8), Shape(2, 3, 20, 8), false),
            Triple(Shape(2, 4, 12, 8), Shape(2, 2, 12, 8), true),
        )
        for ((q, kv, causal) in cases) {
            val expected: List<FloatArray> = gradients(DefaultCpuOps(DenseTensorDataFactory()), q, kv, causal)
            // Strict mode is read on every call, so the property can be set for this block alone.
            val before: String? = System.getProperty(STRICT)
            System.setProperty(STRICT, "true")
            val actual: List<FloatArray> = try {
                gradients(DirectCpuExecutionContext().ops, q, kv, causal)
            } finally {
                if (before == null) System.clearProperty(STRICT) else System.setProperty(STRICT, before)
            }
            for (i in expected.indices) for (j in expected[i].indices) {
                val e = expected[i][j]
                assertTrue(abs(actual[i][j] - e) <= 1e-4f * maxOf(1f, abs(e)), "$q, input $i [$j]: ${actual[i][j]} vs $e")
            }
        }
    }
}
