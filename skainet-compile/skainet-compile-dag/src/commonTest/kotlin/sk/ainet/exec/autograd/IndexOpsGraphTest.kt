package sk.ainet.exec.autograd

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultExecutionTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int64

/**
 * `topK`, `gatherElements` and `gatherNd` in a recorded graph: `topK` is one node with two
 * outputs of different element types, and the graph executor replays all three to the eager
 * values.
 */
class IndexOpsGraphTest {

    private val dataFactory = DenseTensorDataFactory()

    @Test
    fun recorded_index_operations_replay_to_the_eager_values() {
        val ctx = DefaultGraphExecutionContext.tape(DefaultCpuOps(dataFactory))
        val x = ctx.fromFloatArray<FP32, Float>(Shape(2, 4), FP32::class, floatArrayOf(1f, 9f, 3f, 7f, -2f, -8f, 0f, -1f))
        val rows = ctx.fromLongArray(Shape(2, 2), longArrayOf(1L, 3L, 0L, 0L))

        ctx.startRecording()
        val ops = ctx.ops
        val top = ops.topK(x, 2, -1, true)
        // The positions of a topK read the values back, element by element.
        @Suppress("UNCHECKED_CAST")
        val again = ops.gatherElements(x, top.indices as Tensor<DType, *>, 1)
        @Suppress("UNCHECKED_CAST")
        val picked = ops.gatherNd(x, rows as Tensor<DType, *>, 0)
        val eager = ops.add(ops.add(top.values, again), ops.reshape(picked, Shape(2, 1)))
        val tape = ctx.stopRecording() as DefaultExecutionTape

        assertContentEquals(floatArrayOf(9f, 7f, 0f, -1f), top.values.data.copyToFloatArray())
        assertContentEquals(longArrayOf(1, 3, 2, 3), top.indices.toLongArray())
        assertContentEquals(floatArrayOf(9f, 7f, 0f, -1f), again.data.copyToFloatArray())
        assertContentEquals(floatArrayOf(-1f, 1f), picked.data.copyToFloatArray())

        val graph = tape.toComputeGraph(synthesizeExternalInputs = true, embedConstants = false)
        val topNode = graph.nodes.single { it.operation.name == "topK" }
        assertEquals(listOf("FP32", "Int64"), topNode.outputs.map { it.dtype })
        assertEquals(listOf(listOf(2, 2), listOf(2, 2)), topNode.outputs.map { it.shape })
        val elements = graph.nodes.single { it.operation.name == "gatherElements" }
        assertEquals(listOf("FP32", "Int64"), elements.inputs.map { it.dtype })
        val last = graph.nodes.last { it.operation.name == "add" }

        val session = ctx.session
        @Suppress("UNCHECKED_CAST")
        val inputs = mapOf(session.refOf(x).id to x, session.refOf(rows).id to rows) as Map<String, Tensor<DType, Any>>
        val outputs = ComputeGraphExecutor(graph, DefaultCpuOps(dataFactory)).execute<DType, Any>(inputs)
        assertContentEquals(eager.data.copyToFloatArray(), outputs.getValue(last.id).data.copyToFloatArray())
        assertContentEquals(floatArrayOf(17f, 13f, 1f, -1f), eager.data.copyToFloatArray())
    }
}
