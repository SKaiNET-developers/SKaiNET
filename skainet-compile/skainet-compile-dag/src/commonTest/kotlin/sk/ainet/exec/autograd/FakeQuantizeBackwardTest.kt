package sk.ainet.exec.autograd

import kotlin.test.Test
import kotlin.test.assertContentEquals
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
import sk.ainet.lang.tensor.ops.FakeQuantMode
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.trace.GraphSink
import sk.ainet.lang.types.FP32

/**
 * `fakeQuantize` (#1505) is differentiable by a straight-through estimate: the rounding is
 * skipped on the way back, so the layers in front of a quantized activation still train.
 */
class FakeQuantizeBackwardTest {

    private fun ctx(): DefaultGraphExecutionContext {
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

    private fun values(t: Tensor<*, *>): FloatArray {
        val dims = t.shape.dimensions
        val idx = IntArray(dims.size)
        return FloatArray(t.shape.volume) {
            val v = (t.data.get(*idx) as Number).toFloat()
            for (d in dims.indices.reversed()) {
                if (++idx[d] < dims[d]) break
                idx[d] = 0
            }
            v
        }
    }

    @Test
    fun theUpstreamGradientPassesThroughUnchanged() {
        val c = ctx()
        val x = c.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(0.3f, -1.1f, 0.7f, 2.5f, 0f, -0.04f))
            .withRequiresGrad()
        val w = floatArrayOf(1f, -2f, 3f, 0.5f, 7f, -0.25f)

        val (tape, loss) = c.record {
            val q = ops.fakeQuantize(x, FakeQuantMode.I8_ABSMAX)
            // The forward value did move, so an identity gradient is the estimate, not an accident.
            assertTrue(values(q).zip(values(x)).any { (a, b) -> a != b })
            val weighted = ops.multiply(q, fromFloatArray(Shape(2, 3), FP32::class, w))
            ops.sum(weighted)
        }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(x))

        assertContentEquals(w, values(assertNotNull(x.grad, "no gradient reached the source")))
    }
}
