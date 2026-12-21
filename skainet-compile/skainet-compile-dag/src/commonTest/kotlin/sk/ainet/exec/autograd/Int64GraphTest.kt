package sk.ainet.exec.autograd

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultExecutionTape
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.trace.GraphSink
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int64

/**
 * Int64 tensors in a recorded graph (#1719): the nodes carry the element type, the graph
 * executor replays them to the eager integers, and an integer tensor gets no gradient. The
 * values are past 2^53, so a replay through floats shows.
 */
class Int64GraphTest {

    private val dataFactory = DenseTensorDataFactory()

    @Test
    fun recorded_int64_operations_replay_to_the_eager_integers() {
        val ctx = DefaultGraphExecutionContext.tape(DefaultCpuOps(dataFactory))
        val a = ctx.fromLongArray(Shape(2, 2), longArrayOf(BIG, -BIG, 3L, -4L))
        val b = ctx.fromLongArray(Shape(2), longArrayOf(1L, BIG))

        ctx.startRecording()
        val ops = ctx.ops
        val sum = ops.add(a, b)
        val larger = ops.greater(sum, a)
        val eager = ops.where(larger, ops.multiply(sum, sum), ops.subtract(a, b))
        val tape = ctx.stopRecording() as DefaultExecutionTape

        assertContentEquals(
            longArrayOf((BIG + 1) * (BIG + 1), 0L, 16L, (BIG - 4) * (BIG - 4)),
            eager.toLongArray(),
        )

        val graph = tape.toComputeGraph(synthesizeExternalInputs = true, embedConstants = false)
        assertEquals("Int64", graph.nodes.single { it.operation.name == "add" }.outputs.single().dtype)
        assertEquals("Bool", graph.nodes.single { it.operation.name == "greater" }.outputs.single().dtype)
        val select = graph.nodes.single { it.operation.name == "where" }
        assertEquals(listOf("Bool", "Int64", "Int64"), select.inputs.map { it.dtype })
        assertEquals("Int64", select.outputs.single().dtype)

        val session = ctx.session
        @Suppress("UNCHECKED_CAST")
        val inputs = mapOf(session.refOf(a).id to a, session.refOf(b).id to b) as Map<String, Tensor<DType, Any>>
        val outputs = ComputeGraphExecutor(graph, DefaultCpuOps(dataFactory)).execute<DType, Any>(inputs)

        @Suppress("UNCHECKED_CAST")
        val replayed = outputs.getValue(select.id) as Tensor<Int64, *>
        assertEquals<Any>(Int64::class, replayed.dtype)
        assertContentEquals(eager.toLongArray(), replayed.toLongArray())
    }

    @Test
    fun an_int64_tensor_gets_no_gradient_and_the_float_beside_it_does() {
        val graph = DefaultComputeGraph()
        val c = DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
            computeGraph = graph,
            baseSink = GraphSink(graph),
        )
        val x = c.fromFloatArray<FP32, Float>(Shape(4), FP32::class, floatArrayOf(1f, 2f, 3f, 4f)).withRequiresGrad()
        val steps = c.fromLongArray(Shape(4), longArrayOf(1L, 5L, 2L, 7L))
        val limit = c.fromLongArray(Shape(), longArrayOf(3L))
        val zero = c.fromFloatArray<FP32, Float>(Shape(), FP32::class, floatArrayOf(0f))

        // The integers only decide which elements count.
        val (tape, loss) = c.record { ops.sum(ops.where(ops.less(steps, limit), x, zero)) }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(x))

        assertContentEquals(floatArrayOf(1f, 0f, 1f, 0f), assertNotNull(x.grad).data.copyToFloatArray())
        assertNull(steps.grad)
        assertNull(limit.grad)
    }

    private companion object {
        /** 2^53 + 1: the first integer a float64 cannot hold. */
        const val BIG = 9_007_199_254_740_993L
    }
}
