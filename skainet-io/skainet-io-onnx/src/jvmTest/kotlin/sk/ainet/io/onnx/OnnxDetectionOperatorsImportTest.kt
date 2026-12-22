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
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * `NonMaxSuppression`, `ScatterND` and `RoiAlign` in a model of more than one node, where ground truth
 * suite TS-023 has one node per case: the rows a suppression gives, whose number is not known
 * at import, are read by the nodes behind it, and what the importer does not take is refused.
 * The expected values follow the ONNX definitions and are computed by hand.
 */
class OnnxDetectionOperatorsImportTest {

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

    private fun longInit(name: String, dims: List<Long>, vararg values: Long) =
        TensorProto(name = name, dims = dims, dataType = TensorProto.DataType.INT64.value, int64Data = values.toList())

    private fun floatInit(name: String, dims: List<Long>, vararg values: Float) =
        TensorProto(name = name, dims = dims, dataType = TensorProto.DataType.FLOAT.value, floatData = values.toList())

    private fun node(name: String, opType: String, inputs: List<String>, outputs: List<String>, vararg attributes: AttributeProto) =
        NodeProto(name = name, opType = opType, input = inputs, output = outputs, attribute = attributes.toList())

    private fun attr(name: String, value: Long) =
        AttributeProto(name = name, i = value, type = AttributeProto.AttributeType.INT)

    private fun attr(name: String, value: String) =
        AttributeProto(name = name, s = pbandk.ByteArr(value.encodeToByteArray()), type = AttributeProto.AttributeType.STRING)

    private fun floats(vararg dims: Int, values: FloatArray): Tensor<*, *> =
        ctx.fromFloatArray<FP32, Float>(Shape(*dims), FP32::class, values)

    private fun view(nodes: List<NodeProto>, inputs: List<ValueInfoProto>, initializers: List<TensorProto> = emptyList()) =
        ModelProto(graph = GraphProto(node = nodes, input = inputs, initializer = initializers)).toGraphView()

    /** Six boxes [y1, x1, y2, x2]: three almost the same, two almost the same, one alone. */
    private val boxes = floats(
        1, 6, 4,
        values = floatArrayOf(
            0f, 0f, 1f, 1f, 0f, 0.1f, 1f, 1.1f, 0f, -0.1f, 1f, 0.9f,
            0f, 10f, 1f, 11f, 0f, 10.1f, 1f, 11.1f, 0f, 100f, 1f, 101f,
        ),
    )
    private val scores = floats(1, 1, 6, values = floatArrayOf(0.9f, 0.75f, 0.6f, 0.95f, 0.5f, 0.3f))
    private val limits = listOf(
        longInit("max", listOf(1), 3), floatInit("iou", listOf(1), 0.5f), floatInit("score", listOf(1), 0.4f),
    )

    @Test
    fun the_rows_of_a_suppression_pick_the_boxes_that_are_kept() {
        // The tail of a detector: suppress, take the box column of the rows, read those boxes.
        val view = view(
            listOf(
                node("nms", "NonMaxSuppression", listOf("boxes", "scores", "max", "iou", "score"), listOf("rows")),
                node("column", "Gather", listOf("rows", "two"), listOf("kept"), attr("axis", 1)),
                node("flat", "Squeeze", listOf("boxes", "zero"), listOf("list")),
                node("pick", "Gather", listOf("list", "kept"), listOf("y"), attr("axis", 0)),
            ),
            listOf(floatInput("boxes", 1, 6, 4), floatInput("scores", 1, 1, 6)),
            limits + listOf(longInit("two", emptyList(), 2), longInit("zero", listOf(1), 0)),
        )
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        val nms = graph.nodes.single { it.id == "nms" }
        assertEquals("INT64", nms.outputs.single().dtype)
        // How many rows there are is not known before the graph runs.
        assertEquals(null, nms.outputs.single().shape)

        val results = ComputeGraphExecutor(graph, ops)
            .executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + mapOf("boxes" to boxes, "scores" to scores))
        // Box 3 is the best, box 0 the best of its group; the lone box 5 scores below 0.4.
        val picked = results.getValue("pick")
        assertEquals(Shape(2, 4), picked.shape)
        assertContentEquals(floatArrayOf(0f, 10f, 1f, 11f, 0f, 0f, 1f, 1f), picked.data.copyToFloatArray())
    }

    @Test
    fun a_suppression_without_limits_keeps_nothing() {
        // max_output_boxes_per_class is 0 when it is left out.
        val view = view(
            listOf(node("y", "NonMaxSuppression", listOf("boxes", "scores"), listOf("y"))),
            listOf(floatInput("boxes", 1, 6, 4), floatInput("scores", 1, 1, 6)),
        )
        val graph = OnnxToComputeGraphImporter().import(view)
        val result = ComputeGraphExecutor(graph, ops).executeMixed(mapOf("boxes" to boxes, "scores" to scores)).getValue("y")
        assertEquals(Shape(0, 3), result.shape)
    }

    @Test
    fun a_suppression_with_only_a_box_limit_drops_every_overlap() {
        // No iou_threshold is 0, no score_threshold lets every score through; an empty name
        // stands for an input that is left out.
        val view = view(
            listOf(node("y", "NonMaxSuppression", listOf("boxes", "scores", "max", "", ""), listOf("y"))),
            listOf(floatInput("boxes", 1, 6, 4), floatInput("scores", 1, 1, 6)),
            listOf(longInit("max", listOf(1), 6)),
        )
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        val result = ComputeGraphExecutor(graph, ops)
            .executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + mapOf("boxes" to boxes, "scores" to scores)).getValue("y")
        @Suppress("UNCHECKED_CAST")
        assertContentEquals(longArrayOf(0, 0, 3, 0, 0, 0, 0, 0, 5), (result as Tensor<sk.ainet.lang.types.Int64, Long>).toLongArray())
    }

    @Test
    fun a_suppression_with_a_limit_given_at_run_time_is_refused_at_import() {
        val view = view(
            listOf(node("y", "NonMaxSuppression", listOf("boxes", "scores", "max", "iou"), listOf("y"))),
            listOf(floatInput("boxes", 1, 6, 4), floatInput("scores", 1, 1, 6), floatInput("iou", 1)),
            listOf(longInit("max", listOf(1), 3)),
        )
        val problems = OnnxToComputeGraphImporter().problems(view)
        assertTrue(problems.any { "constant max_output_boxes_per_class" in it.reason }, "problems: $problems")
        assertFailsWith<OnnxImportException> { OnnxToComputeGraphImporter().import(view) }
    }

    @Test
    fun a_scatter_adds_into_the_result_of_another_node() {
        val view = view(
            listOf(
                node("double", "Add", listOf("x", "x"), listOf("twice")),
                node("write", "ScatterND", listOf("twice", "rows", "updates"), listOf("written"), attr("reduction", "add")),
                node("y", "Relu", listOf("written"), listOf("y")),
            ),
            listOf(floatInput("x", 2, 3), floatInput("updates", 3)),
            // The last row counts from the end, and the first element is named twice.
            listOf(longInit("rows", listOf(3, 2), 0, 0, 0, 0, -1, -1)),
        )
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        assertEquals(listOf(2, 3), graph.nodes.single { it.id == "write" }.outputs.single().shape)

        val results = ComputeGraphExecutor(graph, ops).executeMixed(
            OnnxWeightLoader.loadConstants(graph, ctx) + mapOf(
                "x" to floats(2, 3, values = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)),
                "updates" to floats(3, values = floatArrayOf(10f, 5f, -20f)),
            )
        )
        assertContentEquals(floatArrayOf(17f, 4f, 6f, 8f, 10f, 0f), results.getValue("y").data.copyToFloatArray())
    }

    @Test
    fun a_scatter_with_an_unknown_reduction_is_refused_at_import() {
        val view = view(
            listOf(node("y", "ScatterND", listOf("x", "rows", "updates"), listOf("y"), attr("reduction", "median"))),
            listOf(floatInput("x", 2, 3), floatInput("updates", 1)),
            listOf(longInit("rows", listOf(1, 2), 0, 0)),
        )
        val problems = OnnxToComputeGraphImporter().problems(view)
        assertTrue(problems.any { "reductions none, add, mul, max and min" in it.reason }, "problems: $problems")
        assertFailsWith<OnnxImportException> { OnnxToComputeGraphImporter().import(view) }
    }

    private fun floatAttr(name: String, value: Float) =
        AttributeProto(name = name, f = value, type = AttributeProto.AttributeType.FLOAT)

    /** A 4 by 4 map whose value is 10 * row + column, and one region over pixels 0..2. */
    private val ramp = floats(1, 1, 4, 4, values = FloatArray(16) { (it / 4) * 10f + it % 4 })
    private val region = floats(1, 4, values = floatArrayOf(0f, 0f, 2f, 2f))
    private val roiInputs = listOf(floatInput("map", 1, 1, 4, 4), floatInput("rois", 1, 4))
    private val firstPicture = listOf(longInit("batch", listOf(1), 0))

    private fun roiAlign(opset: Long, vararg attributes: AttributeProto): FloatArray {
        val model = ModelProto(
            graph = GraphProto(
                node = listOf(node("y", "RoiAlign", listOf("map", "rois", "batch"), listOf("y"), *attributes)),
                input = roiInputs,
                initializer = firstPicture,
            ),
            opsetImport = listOf(onnx.OperatorSetIdProto(domain = "", version = opset)),
        )
        val view = model.toGraphView()
        assertEquals(emptyList(), OnnxToComputeGraphImporter().problems(view))
        val graph = OnnxToComputeGraphImporter().import(view)
        assertEquals(listOf(1, 1, 2, 2), graph.nodes.single { it.id == "y" }.outputs.single().shape)
        return ComputeGraphExecutor(graph, ops)
            .executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + mapOf("map" to ramp, "rois" to region))
            .getValue("y").data.copyToFloatArray()
    }

    @Test
    fun a_roi_align_shifts_by_half_a_pixel_from_opset_16_and_not_before() {
        val grid = arrayOf(attr("output_height", 2), attr("output_width", 2), attr("sampling_ratio", 1))
        // From opset 16 the points lie half a pixel further up and left: on the pixels themselves.
        assertContentEquals(floatArrayOf(0f, 1f, 10f, 11f), roiAlign(20, *grid))
        assertContentEquals(floatArrayOf(0f, 1f, 10f, 11f), roiAlign(16, *grid))
        // Before, and with the attribute that asks for the older form, they lie between them.
        assertContentEquals(floatArrayOf(5.5f, 6.5f, 15.5f, 16.5f), roiAlign(13, *grid))
        assertContentEquals(
            floatArrayOf(5.5f, 6.5f, 15.5f, 16.5f),
            roiAlign(20, *grid, attr("coordinate_transformation_mode", "output_half_pixel")),
        )
        // A region of a picture twice the size: the scale takes it to pixels 0..1 of the map, the shift
        // to -0.5..0.5, and the points lie at -0.25, which is held at the border, and at 0.25.
        assertContentEquals(floatArrayOf(0f, 0.25f, 2.5f, 2.75f), roiAlign(20, *grid, floatAttr("spatial_scale", 0.5f)))
    }

    @Test
    fun a_roi_align_with_an_unknown_mode_or_transformation_is_refused_at_import() {
        for ((attribute, reason) in listOf(
            attr("mode", "median") to "modes avg and max",
            attr("coordinate_transformation_mode", "align_corners") to "half_pixel and output_half_pixel",
        )) {
            val view = view(listOf(node("y", "RoiAlign", listOf("map", "rois", "batch"), listOf("y"), attribute)), roiInputs, firstPicture)
            val problems = OnnxToComputeGraphImporter().problems(view)
            assertTrue(problems.any { reason in it.reason }, "problems: $problems")
            assertFailsWith<OnnxImportException> { OnnxToComputeGraphImporter().import(view) }
        }
    }
}
