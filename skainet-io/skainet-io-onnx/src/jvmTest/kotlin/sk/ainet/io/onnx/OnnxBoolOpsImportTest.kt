package sk.ainet.io.onnx

import onnx.AttributeProto
import onnx.GraphProto
import onnx.ModelProto
import onnx.NodeProto
import onnx.TensorProto
import onnx.TensorShapeProto
import onnx.TypeProto
import onnx.ValueInfoProto
import pbandk.ByteArr
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.ComputeGraph
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The comparison and logic operators, `Where` and `Cast` to bool as nodes that run: their Bool
 * values come from a node, a graph input, an initializer or a constant folded at import.
 */
class OnnxBoolOpsImportTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun floats(vararg values: Float): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(values.size), FP32::class, values)

    private fun bools(vararg values: Boolean): Tensor<Bool, Boolean> = ctx.fromBooleanArray(Shape(values.size), values)

    private fun valueInfo(name: String, size: Long, elemType: TensorProto.DataType = TensorProto.DataType.FLOAT) =
        ValueInfoProto(
            name = name,
            type = TypeProto(
                value = TypeProto.Value.TensorType(
                    TypeProto.Tensor(
                        elemType = elemType.value,
                        shape = TensorShapeProto(
                            dim = listOf(TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(size)))
                        )
                    )
                )
            )
        )

    private fun floatInit(name: String, vararg values: Float) = TensorProto(
        name = name,
        dims = listOf(values.size.toLong()),
        dataType = TensorProto.DataType.FLOAT.value,
        floatData = values.toList(),
    )

    private fun node(opType: String, inputs: List<String>, output: String, vararg attributes: AttributeProto) =
        NodeProto(name = output, opType = opType, input = inputs, output = listOf(output), attribute = attributes.toList())

    private fun castTo(type: TensorProto.DataType) =
        AttributeProto(name = "to", i = type.value.toLong(), type = AttributeProto.AttributeType.INT)

    private fun import(graph: GraphProto): ComputeGraph {
        val view = ModelProto(graph = graph).toGraphView()
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        return OnnxToComputeGraphImporter().import(view)
    }

    /** Runs [graph] on [feeds] and the constants of the graph; the result is that of node [output]. */
    private fun run(graph: ComputeGraph, output: String, feeds: Map<String, Tensor<*, *>>): Tensor<*, *> {
        val inputs = OnnxWeightLoader.loadConstants(graph, ctx) + feeds
        return ComputeGraphExecutor(graph, ops).executeMixed(inputs).getValue(output)
    }

    private fun Tensor<*, *>.booleans(): List<Boolean> {
        assertEquals(Bool::class, dtype)
        return data.copyToFloatArray().map { it != 0f }
    }

    @Test
    fun a_comparison_with_a_constant_feeds_where_as_a_mask() {
        // y = where(x > 0, x, -1): what an exporter writes for a masked fill.
        val graph = import(
            GraphProto(
                node = listOf(
                    node("Greater", listOf("x", "zero"), "mask"),
                    node("Where", listOf("mask", "x", "fill"), "y"),
                ),
                initializer = listOf(floatInit("zero", 0f), floatInit("fill", -1f)),
                input = listOf(valueInfo("x", 4)),
                output = listOf(valueInfo("y", 4)),
            )
        )
        val mask = graph.nodes.single { it.id == "mask" }.outputs.single()
        assertEquals("Bool", mask.dtype)
        assertEquals(listOf(4), mask.shape)

        val y = run(graph, "y", mapOf("x" to floats(2f, -3f, 0f, 5f)))
        assertEquals(FP32::class, y.dtype)
        assertContentEquals(floatArrayOf(2f, -1f, -1f, 5f), y.data.copyToFloatArray())
    }

    @Test
    fun every_comparison_gives_a_bool_tensor() {
        val expected = mapOf(
            "Greater" to listOf(false, false, true),
            "GreaterOrEqual" to listOf(false, true, true),
            "Less" to listOf(true, false, false),
            "LessOrEqual" to listOf(true, true, false),
            "Equal" to listOf(false, true, false),
        )
        for ((opType, result) in expected) {
            val graph = import(
                GraphProto(
                    node = listOf(node(opType, listOf("a", "b"), "y")),
                    input = listOf(valueInfo("a", 3), valueInfo("b", 3)),
                )
            )
            val y = run(graph, "y", mapOf("a" to floats(1f, 2f, 3f), "b" to floats(2f, 2f, 2f)))
            assertEquals(result, y.booleans(), opType)
        }
    }

    @Test
    fun the_logic_operators_take_a_bool_input_and_a_bool_initializer() {
        val expected = mapOf(
            "And" to listOf(true, false, false, false),
            "Or" to listOf(true, true, true, false),
            "Xor" to listOf(false, true, true, false),
        )
        // One initializer stores its values as bytes and the other as int32, the two forms of ONNX.
        val initializers = listOf(
            TensorProto(
                name = "b",
                dims = listOf(4L),
                dataType = TensorProto.DataType.BOOL.value,
                rawData = ByteArr(byteArrayOf(1, 0, 1, 0)),
            ),
            TensorProto(name = "b32", dims = listOf(4L), dataType = TensorProto.DataType.BOOL.value, int32Data = listOf(1, 0, 1, 0)),
        )
        for ((opType, result) in expected) {
            for (constant in listOf("b", "b32")) {
                val graph = import(
                    GraphProto(
                        node = listOf(node(opType, listOf("a", constant), "y")),
                        initializer = initializers,
                        input = listOf(valueInfo("a", 4, TensorProto.DataType.BOOL)),
                    )
                )
                val y = run(graph, "y", mapOf("a" to bools(true, true, false, false)))
                assertEquals(result, y.booleans(), "$opType with $constant")
            }
        }

        val not = import(
            GraphProto(
                node = listOf(node("Not", listOf("a"), "y")),
                input = listOf(valueInfo("a", 4, TensorProto.DataType.BOOL)),
            )
        )
        assertEquals(listOf(false, false, true, true), run(not, "y", mapOf("a" to bools(true, true, false, false))).booleans())
    }

    @Test
    fun cast_to_bool_and_back() {
        val graph = import(
            GraphProto(
                node = listOf(
                    node("Cast", listOf("x"), "mask", castTo(TensorProto.DataType.BOOL)),
                    node("Cast", listOf("mask"), "y", castTo(TensorProto.DataType.FLOAT)),
                ),
                input = listOf(valueInfo("x", 5)),
            )
        )
        assertEquals("Bool", graph.nodes.single { it.id == "mask" }.outputs.single().dtype)
        val x = mapOf("x" to floats(0f, 0.5f, -2f, Float.NaN, -0f))
        // Any value other than zero is true: a fraction, a negative number and NaN.
        assertContentEquals(floatArrayOf(0f, 1f, 1f, 1f, 0f), run(graph, "y", x).data.copyToFloatArray())
    }

    @Test
    fun a_mask_folded_at_import_reaches_where_as_a_bool_constant() {
        // Constant -> Cast to bool folds away at import. `Where` still runs, and reads the mask.
        val graph = import(
            GraphProto(
                node = listOf(
                    NodeProto(
                        name = "pattern",
                        opType = "Constant",
                        output = listOf("pattern"),
                        attribute = listOf(
                            AttributeProto(
                                name = "value",
                                t = TensorProto(
                                    dims = listOf(4L),
                                    dataType = TensorProto.DataType.FLOAT.value,
                                    floatData = listOf(1f, 0f, 0.5f, 0f),
                                ),
                                type = AttributeProto.AttributeType.TENSOR,
                            )
                        ),
                    ),
                    node("Cast", listOf("pattern"), "mask", castTo(TensorProto.DataType.BOOL)),
                    node("Where", listOf("mask", "left", "right"), "y"),
                ),
                input = listOf(valueInfo("left", 4), valueInfo("right", 4)),
            )
        )
        assertTrue(graph.nodes.none { it.id == "mask" || it.id == "pattern" }, "the mask is computed at import")
        val constants = OnnxWeightLoader.loadConstants(graph, ctx)
        assertEquals(listOf(true, false, true, false), constants.getValue("mask").booleans())

        val feeds = mapOf("left" to floats(1f, 2f, 3f, 4f), "right" to floats(-1f, -2f, -3f, -4f))
        assertContentEquals(floatArrayOf(1f, -2f, 3f, -4f), run(graph, "y", feeds).data.copyToFloatArray())
    }

    @Test
    fun where_with_a_float_condition_fails_with_the_node_and_the_type() {
        val graph = import(
            GraphProto(
                node = listOf(node("Where", listOf("c", "a", "b"), "y")),
                input = listOf(valueInfo("c", 2), valueInfo("a", 2), valueInfo("b", 2)),
            )
        )
        val feeds = mapOf("c" to floats(1f, 0f), "a" to floats(1f, 2f), "b" to floats(3f, 4f))
        val failure = runCatching { run(graph, "y", feeds) }.exceptionOrNull()
        assertTrue(failure?.message.orEmpty().contains("must be a Bool tensor, got FP32"), "$failure")
    }
}
