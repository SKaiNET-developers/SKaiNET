package sk.ainet.io.onnx

import onnx.AttributeProto
import onnx.GraphProto
import onnx.ModelProto
import onnx.NodeProto
import onnx.TensorProto
import onnx.TensorShapeProto
import onnx.TypeProto
import onnx.ValueInfoProto
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * `TopK`, `GatherElements` and `GatherND` in a model of more than one node, where ground truth
 * suite TS-023 has one node per case: both outputs of a `TopK` are read by later nodes, the
 * shapes and types are worked out without a declaration, and what the importer does not take
 * is refused. The expected values follow the ONNX definitions and are computed by hand.
 */
class OnnxIndexOperatorsImportTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun valueInfo(name: String, type: TensorProto.DataType, vararg dims: Long) = ValueInfoProto(
        name = name,
        type = TypeProto(
            value = TypeProto.Value.TensorType(
                TypeProto.Tensor(
                    elemType = type.value,
                    shape = TensorShapeProto(
                        dim = dims.map { TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(it)) }
                    ),
                )
            )
        ),
    )

    private fun floatInput(name: String, vararg dims: Long) = valueInfo(name, TensorProto.DataType.FLOAT, *dims)
    private fun longInput(name: String, vararg dims: Long) = valueInfo(name, TensorProto.DataType.INT64, *dims)

    private fun longInit(name: String, dims: List<Long>, vararg values: Long) =
        TensorProto(name = name, dims = dims, dataType = TensorProto.DataType.INT64.value, int64Data = values.toList())

    private fun node(name: String, opType: String, inputs: List<String>, outputs: List<String>, vararg attributes: AttributeProto) =
        NodeProto(name = name, opType = opType, input = inputs, output = outputs, attribute = attributes.toList())

    private fun attr(name: String, value: Long) =
        AttributeProto(name = name, i = value, type = AttributeProto.AttributeType.INT)

    private fun floats(vararg dims: Int, values: FloatArray): Tensor<*, *> =
        ctx.fromFloatArray<FP32, Float>(Shape(*dims), FP32::class, values)

    private fun longs(vararg dims: Int, values: LongArray): Tensor<*, *> = ctx.fromLongArray(Shape(*dims), values)

    private fun view(nodes: List<NodeProto>, inputs: List<ValueInfoProto>, initializers: List<TensorProto> = emptyList()) =
        ModelProto(graph = GraphProto(node = nodes, input = inputs, initializer = initializers)).toGraphView()

    private val scores = floats(2, 4, values = floatArrayOf(1f, 9f, 3f, 7f, -2f, -8f, 0f, -1f))
    private val k2 = listOf(longInit("k", listOf(1), 2))

    @Test
    fun both_outputs_of_a_top_k_feed_later_nodes() {
        // The positions read the scores back, and the result is added to the values:
        // twice the two largest of each row.
        val view = view(
            listOf(
                node("top", "TopK", listOf("x", "k"), listOf("values", "positions")),
                node("again", "GatherElements", listOf("x", "positions"), listOf("picked"), attr("axis", 1)),
                node("sum", "Add", listOf("values", "picked"), listOf("y")),
            ),
            listOf(floatInput("x", 2, 4)),
            k2,
        )
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)

        val top = graph.nodes.single { it.id == "top" }
        assertEquals(listOf(listOf(2, 2), listOf(2, 2)), top.outputs.map { it.shape })
        assertEquals("INT64", top.outputs[1].dtype)
        assertEquals(listOf(2, 2), graph.nodes.single { it.id == "again" }.outputs.single().shape)

        val results = ComputeGraphExecutor(graph, ops).executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + ("x" to scores))
        assertContentEquals(floatArrayOf(18f, 14f, 0f, -2f), results.getValue("sum").data.copyToFloatArray())
    }

    @Test
    fun top_k_positions_are_int64_and_feed_a_gather_nd() {
        // The best position of each row, with the row in front of it, is an index row of GatherND.
        val view = view(
            listOf(
                node("top", "TopK", listOf("x", "k"), listOf("", "positions"), attr("largest", 0)),
                node("rows", "Concat", listOf("row", "positions"), listOf("pairs"), attr("axis", 1)),
                node("pick", "GatherND", listOf("x", "pairs"), listOf("y")),
            ),
            listOf(floatInput("x", 2, 4)),
            listOf(longInit("k", listOf(1), 1), longInit("row", listOf(2, 1), 0, 1)),
        )
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        assertEquals(listOf(2), graph.nodes.single { it.id == "pick" }.outputs.single().shape)

        val results = ComputeGraphExecutor(graph, ops).executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + ("x" to scores))
        assertEquals("INT64", graph.nodes.single { it.id == "top" }.outputs[1].dtype)
        // The smallest of each row.
        assertContentEquals(floatArrayOf(1f, -8f), results.getValue("pick").data.copyToFloatArray())
    }

    @Test
    fun a_top_k_without_sorting_is_taken_and_gives_the_sorted_result() {
        val view = view(
            listOf(node("y", "TopK", listOf("x", "k"), listOf("y", ""), attr("sorted", 0), attr("axis", 0))),
            listOf(floatInput("x", 2, 4)),
            listOf(longInit("k", listOf(1), 1)),
        )
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        val result = ComputeGraphExecutor(graph, ops).executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + ("x" to scores)).getValue("y")
        assertEquals(Shape(1, 4), result.shape)
        assertContentEquals(floatArrayOf(1f, 9f, 3f, 7f), result.data.copyToFloatArray())
    }

    @Test
    fun a_top_k_with_k_given_at_run_time_is_refused_at_import() {
        val view = view(
            listOf(node("y", "TopK", listOf("x", "k"), listOf("y", "positions"))),
            listOf(floatInput("x", 2, 4), longInput("k", 1)),
        )
        val problems = OnnxToComputeGraphImporter().problems(view)
        assertTrue(problems.any { "constant k" in it.reason }, "problems: $problems")
        assertFailsWith<OnnxImportException> { OnnxToComputeGraphImporter().import(view) }
    }

    @Test
    fun a_position_counts_from_the_end_and_one_outside_the_axis_is_refused_when_the_graph_runs() {
        val view = view(
            listOf(node("y", "GatherElements", listOf("x", "i"), listOf("y"), attr("axis", 1))),
            listOf(floatInput("x", 2, 4), longInput("i", 2, 1)),
        )
        val graph = OnnxToComputeGraphImporter().import(view)
        fun run(vararg positions: Long) = ComputeGraphExecutor(graph, ops)
            .executeMixed(mapOf("x" to scores, "i" to longs(2, 1, values = positions))).getValue("y")

        assertContentEquals(floatArrayOf(7f, -8f), run(-1, -3).data.copyToFloatArray())
        // The executor reports the node with the reason of the operation.
        assertTrue("index 4 at 0 is outside 0 until 4" in assertFailsWith<IllegalStateException> { run(4, 0) }.message.orEmpty())
        assertTrue("index -1 at 1 is outside 0 until 4" in assertFailsWith<IllegalStateException> { run(0, -5) }.message.orEmpty())
    }
}
