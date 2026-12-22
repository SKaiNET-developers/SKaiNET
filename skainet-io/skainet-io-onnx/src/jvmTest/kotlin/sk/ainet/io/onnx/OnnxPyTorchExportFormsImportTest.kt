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
import kotlin.test.assertTrue

/**
 * The forms `torch.onnx.export` writes for a convolutional network, which no single-operator
 * case shows (#1772): a bound of `Clip` as a `Constant` node, a `Shape` of a value inside a
 * graph that declares no shapes, and a `Resize` to a given size. The expected values follow
 * the ONNX definitions and are computed by hand.
 */
class OnnxPyTorchExportFormsImportTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun floatInput(name: String, vararg dims: Long) = ValueInfoProto(
        name = name,
        type = TypeProto(
            value = TypeProto.Value.TensorType(
                TypeProto.Tensor(
                    elemType = TensorProto.DataType.FLOAT.value,
                    shape = TensorShapeProto(
                        dim = dims.map { TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(it)) }
                    ),
                )
            )
        ),
    )

    private fun longInit(name: String, vararg values: Long) =
        TensorProto(name = name, dims = listOf(values.size.toLong()), dataType = TensorProto.DataType.INT64.value, int64Data = values.toList())

    private fun node(name: String, opType: String, inputs: List<String>, outputs: List<String>, vararg attributes: AttributeProto) =
        NodeProto(name = name, opType = opType, input = inputs, output = outputs, attribute = attributes.toList())

    private fun float(name: String, value: Float) = AttributeProto(name = name, f = value, type = AttributeProto.AttributeType.FLOAT)
    private fun string(name: String, value: String) =
        AttributeProto(name = name, s = pbandk.ByteArr(value.encodeToByteArray()), type = AttributeProto.AttributeType.STRING)

    private fun floats(vararg dims: Int, values: FloatArray): Tensor<*, *> =
        ctx.fromFloatArray<FP32, Float>(Shape(*dims), FP32::class, values)

    private fun view(nodes: List<NodeProto>, inputs: List<ValueInfoProto>, initializers: List<TensorProto> = emptyList()) =
        ModelProto(graph = GraphProto(node = nodes, input = inputs, initializer = initializers)).toGraphView()

    private fun run(view: OnnxGraphView, last: String, vararg feeds: Pair<String, Tensor<*, *>>): Tensor<*, *> {
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        return ComputeGraphExecutor(graph, ops).executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + feeds).getValue(last)
    }

    @Test
    fun clip_reads_bounds_that_are_constant_nodes() {
        // ReLU6 as PyTorch exports it: the bounds are outputs of Constant nodes.
        val view = view(
            listOf(
                node("low", "Constant", emptyList(), listOf("min"), float("value_float", 0f)),
                node("high", "Constant", emptyList(), listOf("max"), float("value_float", 6f)),
                node("relu6", "Clip", listOf("x", "min", "max"), listOf("y")),
            ),
            listOf(floatInput("x", 4)),
        )
        val result = run(view, "relu6", "x" to floats(4, values = floatArrayOf(-3f, 2.5f, 6f, 9f)))
        assertContentEquals(floatArrayOf(0f, 2.5f, 6f, 6f), result.data.copyToFloatArray())
    }

    @Test
    fun clip_with_a_bound_computed_at_run_time_is_still_refused() {
        val view = view(
            listOf(
                node("bound", "Relu", listOf("b"), listOf("max")),
                node("clip", "Clip", listOf("x", "", "max"), listOf("y")),
            ),
            listOf(floatInput("x", 4), floatInput("b")),
        )
        val problems = OnnxToComputeGraphImporter().problems(view)
        assertTrue(problems.any { "dynamic min/max" in it.reason }, "$problems")
    }

    @Test
    fun shape_of_a_value_inside_the_graph_folds_from_the_shape_the_importer_worked_out() {
        // No shape is declared for `pooled`: the importer knows it from the pooling. The
        // Reshape that reads the Shape gets a constant target.
        val view = view(
            listOf(
                node(
                    "pool", "MaxPool", listOf("x"), listOf("pooled"),
                    AttributeProto(name = "kernel_shape", ints = listOf(2, 2), type = AttributeProto.AttributeType.INTS),
                    AttributeProto(name = "strides", ints = listOf(2, 2), type = AttributeProto.AttributeType.INTS),
                ),
                node("size", "Shape", listOf("pooled"), listOf("dims")),
                node("like", "Reshape", listOf("flat", "dims"), listOf("y")),
            ),
            listOf(floatInput("x", 1, 1, 4, 6), floatInput("flat", 6)),
        )
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        assertTrue(graph.nodes.none { it.id == "size" }, "the Shape is folded away")
        assertEquals(listOf(1, 1, 2, 3), graph.nodes.single { it.id == "like" }.outputs.single().shape)
        val result = run(view, "like", "x" to floats(1, 1, 4, 6, values = FloatArray(24)), "flat" to floats(6, values = FloatArray(6) { it.toFloat() }))
        assertEquals(listOf(1, 1, 2, 3), result.shape.dimensions.toList())
    }

    private fun resize(coordinates: String, nearest: String) = view(
        listOf(
            node(
                "resize", "Resize", listOf("x", "", "", "sizes"), listOf("y"),
                string("mode", "nearest"), string("coordinate_transformation_mode", coordinates), string("nearest_mode", nearest),
            ),
            // A node after it reads the shape the importer gives the result.
            node("after", "Relu", listOf("y"), listOf("z")),
        ),
        listOf(floatInput("x", 1, 1, 2, 2)),
        listOf(longInit("sizes", 1, 1, 3, 5)),
    )

    private val picture = floatArrayOf(1f, 2f, 3f, 4f) // rows [1, 2] and [3, 4]

    @Test
    fun resize_to_a_given_size_reads_the_floor_of_the_scaled_position() {
        // interpolate(size=...) of PyTorch: asymmetric with floor. Rows floor(i * 2 / 3) =
        // 0, 0, 1; columns floor(j * 2 / 5) = 0, 0, 0, 1, 1.
        val view = resize("asymmetric", "floor")
        val graph = OnnxToComputeGraphImporter().import(view)
        assertEquals(listOf(1, 1, 3, 5), graph.nodes.single { it.id == "resize" }.outputs.single().shape)
        val result = run(view, "after", "x" to floats(1, 1, 2, 2, values = picture))
        assertEquals(listOf(1, 1, 3, 5), result.shape.dimensions.toList())
        assertContentEquals(
            floatArrayOf(
                1f, 1f, 1f, 2f, 2f,
                1f, 1f, 1f, 2f, 2f,
                3f, 3f, 3f, 4f, 4f,
            ),
            result.data.copyToFloatArray(),
        )
    }

    @Test
    fun resize_to_a_given_size_with_half_pixel_rounds_a_tie_down() {
        // (i + 0.5) * 2 / 3 - 0.5 = -0.17, 0.5, 1.17: rows 0, 0 (the tie goes down), 1.
        // (j + 0.5) * 2 / 5 - 0.5 = -0.3, 0.1, 0.5, 0.9, 1.3: columns 0, 0, 0, 1, 1.
        val result = run(resize("half_pixel", "round_prefer_floor"), "after", "x" to floats(1, 1, 2, 2, values = picture))
        assertContentEquals(
            floatArrayOf(
                1f, 1f, 1f, 2f, 2f,
                1f, 1f, 1f, 2f, 2f,
                3f, 3f, 3f, 4f, 4f,
            ),
            result.data.copyToFloatArray(),
        )
    }

    @Test
    fun resize_in_another_mode_or_of_other_axes_is_refused() {
        val linear = view(
            listOf(node("resize", "Resize", listOf("x", "", "", "sizes"), listOf("y"), string("mode", "linear"))),
            listOf(floatInput("x", 1, 1, 2, 2)),
            listOf(longInit("sizes", 1, 1, 3, 5)),
        )
        val channels = view(
            listOf(
                node(
                    "resize", "Resize", listOf("x", "", "", "sizes"), listOf("y"),
                    string("mode", "nearest"), string("coordinate_transformation_mode", "asymmetric"), string("nearest_mode", "floor"),
                ),
            ),
            listOf(floatInput("x", 1, 1, 2, 2)),
            listOf(longInit("sizes", 1, 2, 2, 2)),
        )
        for (view in listOf(linear, channels)) {
            val problems = OnnxToComputeGraphImporter().problems(view)
            assertTrue(problems.any { "constant `sizes`" in it.reason }, "$problems")
        }
    }
}
