package sk.ainet.io.onnx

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
import sk.ainet.lang.graph.ComputeGraph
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
 * `Floor` and `Ceil` as nodes that run, `Range` computed at import, and `Slice` with a step:
 * forwards on a run-time input, in either direction on a constant.
 */
class OnnxRoundingRangeSliceImportTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun floats(shape: Shape, vararg values: Float): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, values)

    private fun valueInfo(name: String, vararg dims: Long) = ValueInfoProto(
        name = name,
        type = TypeProto(
            value = TypeProto.Value.TensorType(
                TypeProto.Tensor(
                    elemType = TensorProto.DataType.FLOAT.value,
                    shape = TensorShapeProto(
                        dim = dims.map { TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(it)) }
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

    private fun floatScalar(name: String, value: Float) = TensorProto(
        name = name,
        dataType = TensorProto.DataType.FLOAT.value,
        floatData = listOf(value),
    )

    private fun longInit(name: String, vararg values: Long) = TensorProto(
        name = name,
        dims = listOf(values.size.toLong()),
        dataType = TensorProto.DataType.INT64.value,
        int64Data = values.toList(),
    )

    private fun node(opType: String, inputs: List<String>, output: String) =
        NodeProto(name = output, opType = opType, input = inputs, output = listOf(output))

    private fun problems(graph: GraphProto): List<String> =
        OnnxToComputeGraphImporter().problems(ModelProto(graph = graph).toGraphView()).map { it.toString() }

    private fun import(graph: GraphProto): ComputeGraph {
        assertEquals(emptyList(), problems(graph))
        return OnnxToComputeGraphImporter().import(ModelProto(graph = graph).toGraphView())
    }

    private fun run(graph: ComputeGraph, output: String, feeds: Map<String, Tensor<*, *>>): Tensor<*, *> {
        val inputs = OnnxWeightLoader.loadConstants(graph, ctx) + feeds
        return ComputeGraphExecutor(graph, ops).executeMixed(inputs).getValue(output)
    }

    @Test
    fun floor_and_ceil_run_on_a_graph_input() {
        val x = floats(Shape(5), -1.5f, -0.25f, 0f, 0.25f, 2f)
        for ((opType, expected) in mapOf(
            "Floor" to floatArrayOf(-2f, -1f, 0f, 0f, 2f),
            "Ceil" to floatArrayOf(-1f, -0f, 0f, 1f, 2f),
        )) {
            val graph = import(
                GraphProto(
                    node = listOf(node(opType, listOf("x"), "y")),
                    input = listOf(valueInfo("x", 5)),
                    output = listOf(valueInfo("y", 5)),
                )
            )
            assertEquals(opType.lowercase(), graph.nodes.single { it.id == "y" }.operation.name)
            assertContentEquals(expected, run(graph, "y", mapOf("x" to x)).data.copyToFloatArray(), opType)
        }
    }

    @Test
    fun round_runs_on_a_graph_input_and_takes_a_half_to_the_even_neighbour() {
        val x = floats(Shape(8), 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, 0.49f, 2.51f, -3f)
        val graph = import(
            GraphProto(
                node = listOf(node("Round", listOf("x"), "y")),
                input = listOf(valueInfo("x", 8)),
                output = listOf(valueInfo("y", 8)),
            )
        )
        assertEquals("round", graph.nodes.single { it.id == "y" }.operation.name)
        assertContentEquals(
            floatArrayOf(0f, 2f, 2f, -0f, -2f, 0f, 3f, -3f),
            run(graph, "y", mapOf("x" to x)).data.copyToFloatArray(),
        )
    }

    @Test
    fun a_range_of_constants_is_computed_at_import() {
        // 0, 0.5, 1, 1.5 added to the input: the Range node is gone, its values are a constant.
        val graph = import(
            GraphProto(
                node = listOf(
                    node("Range", listOf("start", "limit", "delta"), "steps"),
                    node("Add", listOf("x", "steps"), "y"),
                ),
                initializer = listOf(floatScalar("start", 0f), floatScalar("limit", 1.75f), floatScalar("delta", 0.5f)),
                input = listOf(valueInfo("x", 4)),
                output = listOf(valueInfo("y", 4)),
            )
        )
        assertTrue(graph.nodes.none { it.operation.name.equals("Range", ignoreCase = true) })
        val y = run(graph, "y", mapOf("x" to floats(Shape(4), 10f, 10f, 10f, 10f)))
        assertContentEquals(floatArrayOf(10f, 10.5f, 11f, 11.5f), y.data.copyToFloatArray())
    }

    @Test
    fun a_range_counts_down_and_is_empty_when_the_limit_is_behind_the_start() {
        fun range(start: Long, limit: Long, delta: Long): OnnxConstTensor? {
            val view = ModelProto(
                graph = GraphProto(
                    node = listOf(node("Range", listOf("start", "limit", "delta"), "r")),
                    initializer = listOf(
                        TensorProto(name = "start", dataType = TensorProto.DataType.INT64.value, int64Data = listOf(start)),
                        TensorProto(name = "limit", dataType = TensorProto.DataType.INT64.value, int64Data = listOf(limit)),
                        TensorProto(name = "delta", dataType = TensorProto.DataType.INT64.value, int64Data = listOf(delta)),
                    ),
                )
            ).toGraphView()
            val folder = OnnxConstantFolder(view.initializers, emptyMap())
            return if (folder.tryFold(view.nodes.single())) folder.constant("r") else null
        }
        assertEquals(listOf(0L, 1L, 2L, 3L), range(0, 4, 1)?.longList())
        assertEquals(listOf(1L, 4L, 7L), range(1, 8, 3)?.longList())
        assertEquals(listOf(5L, 3L, 1L), range(5, 0, -2)?.longList())
        assertEquals(emptyList(), range(3, 3, 1)?.longList())
        assertEquals(emptyList(), range(3, 0, 1)?.longList())
        assertEquals(null, range(0, 4, 0))
    }

    @Test
    fun a_range_of_a_run_time_value_is_reported() {
        val found = problems(
            GraphProto(
                node = listOf(node("Range", listOf("start", "x", "delta"), "y")),
                initializer = listOf(floatScalar("start", 0f), floatScalar("delta", 1f)),
                input = listOf(valueInfo("x")),
                output = listOf(valueInfo("y", 4)),
            )
        )
        assertEquals(1, found.size, found.toString())
        assertTrue(found.single().contains("Range"), found.single())
    }

    @Test
    fun a_slice_with_a_step_takes_every_step_th_element() {
        // 2 x 6 input, columns 1, 3, 5: "to the end" is written as a huge number.
        val graph = import(
            GraphProto(
                node = listOf(node("Slice", listOf("x", "starts", "ends", "axes", "steps"), "y")),
                initializer = listOf(
                    longInit("starts", 1), longInit("ends", Long.MAX_VALUE), longInit("axes", 1), longInit("steps", 2),
                ),
                input = listOf(valueInfo("x", 2, 6)),
                output = listOf(valueInfo("y", 2, 3)),
            )
        )
        assertEquals(listOf(2, 3), graph.nodes.single { it.id == "y" }.outputs.single().shape)
        val x = floats(Shape(2, 6), *FloatArray(12) { it.toFloat() })
        val y = run(graph, "y", mapOf("x" to x))
        assertEquals(Shape(2, 3), y.shape)
        assertContentEquals(floatArrayOf(1f, 3f, 5f, 7f, 9f, 11f), y.data.copyToFloatArray())
    }

    @Test
    fun a_slice_steps_on_several_axes_and_rounds_the_count_up() {
        // 5 x 7 input: rows 0, 2, 4 and columns 1, 4 (from 1 up to but not including 6, by 3).
        val graph = import(
            GraphProto(
                node = listOf(node("Slice", listOf("x", "starts", "ends", "axes", "steps"), "y")),
                initializer = listOf(
                    longInit("starts", 0, 1), longInit("ends", 5, -1), longInit("axes", 0, -1), longInit("steps", 2, 3),
                ),
                input = listOf(valueInfo("x", 5, 7)),
                output = listOf(valueInfo("y", 3, 2)),
            )
        )
        assertEquals(listOf(3, 2), graph.nodes.single { it.id == "y" }.outputs.single().shape)
        val x = floats(Shape(5, 7), *FloatArray(35) { it.toFloat() })
        val y = run(graph, "y", mapOf("x" to x))
        assertEquals(Shape(3, 2), y.shape)
        assertContentEquals(floatArrayOf(1f, 4f, 15f, 18f, 29f, 32f), y.data.copyToFloatArray())
    }

    @Test
    fun a_slice_backwards_runs_on_a_constant_and_is_reported_on_a_run_time_input() {
        val bounds = listOf(longInit("starts", -1), longInit("ends", Long.MIN_VALUE), longInit("axes", 0), longInit("steps", -1))

        // The weights reversed at import, then added to the input.
        val graph = import(
            GraphProto(
                node = listOf(
                    node("Slice", listOf("w", "starts", "ends", "axes", "steps"), "reversed"),
                    node("Add", listOf("x", "reversed"), "y"),
                ),
                initializer = bounds + floatInit("w", 1f, 2f, 3f),
                input = listOf(valueInfo("x", 3)),
                output = listOf(valueInfo("y", 3)),
            )
        )
        val y = run(graph, "y", mapOf("x" to floats(Shape(3), 10f, 20f, 30f)))
        assertContentEquals(floatArrayOf(13f, 22f, 31f), y.data.copyToFloatArray())

        val found = problems(
            GraphProto(
                node = listOf(node("Slice", listOf("x", "starts", "ends", "axes", "steps"), "y")),
                initializer = bounds,
                input = listOf(valueInfo("x", 3)),
                output = listOf(valueInfo("y", 3)),
            )
        )
        assertEquals(1, found.size, found.toString())
        assertTrue(found.single().contains("steps of 1 or more"), found.single())
    }
}
