package sk.ainet.exec.autograd

import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOpsBase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * #1607: a projection trained on activations with batch dimensions, `[batch…, rows, k]`, gets the weight
 * gradient of the same rows as one `[rows, k]` matrix, and gets it from 2-D products only. Before, the
 * weight gradient was a batched `aᵀ · upstream` summed over the batch, which no CPU kernel serves, so
 * training such a projection ran the scalar fallback.
 */
class BatchedActivationWeightGradientTest {
    private val inFeatures = 5
    private val outFeatures = 3
    private val rows = 6

    private fun values(n: Int, seed: Int) = Random(seed).let { r -> FloatArray(n) { r.nextFloat() * 2f - 1f } }

    /** Ops that remember the ranks of every matmul they are asked for. */
    private class RecordingOps(dataFactory: DenseTensorDataFactory) : DefaultCpuOpsBase(dataFactory) {
        val matmulRanks = ArrayList<Pair<Int, Int>>()
        override fun <T : DType, V> matmul(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
            matmulRanks += a.rank to b.rank
            return super.matmul(a, b)
        }
    }

    private class Stepped(val weight: FloatArray, val bias: FloatArray, val matmulRanks: List<Pair<Int, Int>>)

    /** Weight and bias after one SGD step at learning rate 1 — the start values minus the gradients. */
    private fun stepped(inputShape: Shape): Stepped {
        val dataFactory = DenseTensorDataFactory()
        val ops = RecordingOps(dataFactory)
        val ctx = DefaultGraphExecutionContext(
            baseOps = ops,
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape() },
        )
        val linear = Linear<FP32, Float>(
            inFeatures, outFeatures, "proj",
            ctx.fromFloatArray(Shape(outFeatures, inFeatures), FP32::class, values(outFeatures * inFeatures, 1)),
            ctx.fromFloatArray(Shape(outFeatures), FP32::class, values(outFeatures, 2)),
        )
        val runner = training<FP32, Float> {
            model { linear }
            loss { MSELoss() }
            optimizer { sgd(lr = 1.0).apply { linear.trainableParameters().forEach { addParameter(it) } } }
        }
        val targetShape = Shape(*(inputShape.dimensions.copyOf(inputShape.rank - 1) + outFeatures))
        runner.step(
            ctx,
            ctx.fromFloatArray<FP32, Float>(inputShape, FP32::class, values(rows * inFeatures, 3)),
            ctx.fromFloatArray<FP32, Float>(targetShape, FP32::class, values(rows * outFeatures, 4)),
        )
        val (weight, bias) = linear.trainableParameters().partition { it.value.rank == 2 }
        return Stepped(weight.single().value.data.copyToFloatArray(), bias.single().value.data.copyToFloatArray(), ops.matmulRanks)
    }

    // The loss averages over the batch shape, which may round its last bit differently from the flat mean.
    private fun assertClose(expected: FloatArray, actual: FloatArray, what: String) {
        val worst = expected.indices.maxOf { abs(expected[it] - actual[it]) }
        assertTrue(expected.size == actual.size && worst < 1e-6f, "$what differs from the flat input's by $worst")
    }

    @Test
    fun batchDimensionsGiveTheGradientOfTheSameRowsAsAMatrix() {
        val flat = stepped(Shape(rows, inFeatures))
        for (shape in listOf(Shape(1, rows, inFeatures), Shape(2, 3, inFeatures), Shape(3, 1, 2, inFeatures))) {
            val batched = stepped(shape)
            assertClose(flat.weight, batched.weight, "the weight after one step, input $shape,")
            assertClose(flat.bias, batched.bias, "the bias after one step, input $shape,")
            val batchedProducts = batched.matmulRanks.filter { (a, b) -> a > 2 && b > 2 }
            assertTrue(batchedProducts.isEmpty(), "input $shape: the step asked for batched matmuls $batchedProducts")
        }
    }
}
