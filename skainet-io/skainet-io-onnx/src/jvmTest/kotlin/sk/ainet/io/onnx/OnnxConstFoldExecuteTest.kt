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
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Import-time constant folding and the shape/dtype converters it unlocks (#1279): Constant
 * chains disappear at import, their values feed Pad/Split/Slice/Gather/Pow parameters, and a
 * folded value consumed as runtime data surfaces as a synthetic initializer.
 */
class OnnxConstFoldExecuteTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun tensor(shape: Shape, data: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, data)

    private fun assertValues(expected: FloatArray, actual: Tensor<FP32, Float>, eps: Float = 1e-5f) {
        val dims = actual.shape.dimensions
        val idx = IntArray(dims.size)
        for (flat in expected.indices) {
            var rem = flat
            for (d in dims.indices.reversed()) {
                idx[d] = rem % dims[d]
                rem /= dims[d]
            }
            val a = actual.data.get(*idx) as Float
            assertTrue(abs(expected[flat] - a) <= eps, "Mismatch at $flat: expected ${expected[flat]}, got $a")
        }
    }

    private fun valueInfo(name: String, vararg dims: Long): ValueInfoProto = ValueInfoProto(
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

    private fun int64Tensor(name: String, values: LongArray, vararg dims: Long): TensorProto = TensorProto(
        name = name,
        dims = if (dims.isEmpty() && values.size > 1) listOf(values.size.toLong()) else dims.toList(),
        dataType = TensorProto.DataType.INT64.value,
        int64Data = values.toList(),
    )

    private fun floatTensor(name: String, values: FloatArray, vararg dims: Long): TensorProto = TensorProto(
        name = name,
        dims = dims.toList(),
        dataType = TensorProto.DataType.FLOAT.value,
        floatData = values.toList(),
    )

    private fun constantNode(name: String, output: String, value: TensorProto): NodeProto = NodeProto(
        name = name,
        opType = "Constant",
        output = listOf(output),
        attribute = listOf(AttributeProto(name = "value", t = value, type = AttributeProto.AttributeType.TENSOR)),
    )

    private fun importGraph(
        nodes: List<NodeProto>,
        inputs: List<ValueInfoProto>,
        initializers: List<TensorProto> = emptyList(),
        outputs: List<ValueInfoProto> = emptyList(),
        lenient: Boolean = false,
    ) = OnnxToComputeGraphImporter().import(
        ModelProto(
            graph = GraphProto(node = nodes, input = inputs, initializer = initializers, output = outputs)
        ).toGraphView(),
        OnnxImportOptions(lenient = lenient),
    )

    // ── The Silero STFT padding block in miniature: a constant chain computes the pads,
    //    folds away at import, and a reflect-mode Pad runs on the folded values. ───────────

    @Test
    fun constantChain_foldsAway_andFeedsReflectPad() {
        val nodes = listOf(
            // [[b0, e0], [b1, e1]] = [[0, 0], [2, 3]]: per-axis (begin, end) rows, which the
            // transpose+flatten below turns into ONNX pad order [b0, b1, e0, e1] — the same
            // trick Silero's STFT padding block uses.
            constantNode("c0", "padsRaw", int64Tensor("", longArrayOf(0, 0, 2, 3), 2, 2)),
            NodeProto(
                name = "t0", opType = "Transpose", input = listOf("padsRaw"), output = listOf("padsT"),
                attribute = listOf(AttributeProto(name = "perm", ints = listOf(1L, 0L))),
            ),
            constantNode("c1", "flat", int64Tensor("", longArrayOf(-1), 1)),
            NodeProto(name = "r0", opType = "Reshape", input = listOf("padsT", "flat"), output = listOf("padsFlat")),
            NodeProto(
                name = "cast0", opType = "Cast", input = listOf("padsFlat"), output = listOf("pads"),
                attribute = listOf(AttributeProto(name = "to", i = 7L, type = AttributeProto.AttributeType.INT)),
            ),
            NodeProto(
                name = "pad0", opType = "Pad", input = listOf("x", "pads"), output = listOf("y"),
                attribute = listOf(AttributeProto(name = "mode", s = ByteArr("reflect".encodeToByteArray()))),
            ),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 1, 6)))

        // The whole constant chain folded away: only the input and the pad node remain.
        assertTrue(graph.nodes.none { it.id in setOf("c0", "t0", "c1", "r0", "cast0") },
            "constant chain should fold at import, got ${graph.nodes.map { it.id }}")

        // Folded pads = [0, 2, 0, 3]: reflect pad left 2 / right 3 on the last axis.
        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 6), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)))
        ).getValue("pad0")

        assertEquals(listOf(1, 11), result.shape.dimensions.toList())
        assertValues(floatArrayOf(3f, 2f, 1f, 2f, 3f, 4f, 5f, 6f, 5f, 4f, 3f), result)
    }

    @Test
    fun shapeFold_surfacesAsSyntheticInitializer() {
        // Shape(x) folds from the static value-info; Cast makes it float; Add consumes it as
        // runtime data, so the folded value must surface as a synthetic initializer.
        val nodes = listOf(
            NodeProto(name = "s0", opType = "Shape", input = listOf("x"), output = listOf("xshape")),
            NodeProto(
                name = "castF", opType = "Cast", input = listOf("xshape"), output = listOf("xshapeF"),
                attribute = listOf(AttributeProto(name = "to", i = 1L, type = AttributeProto.AttributeType.INT)),
            ),
            NodeProto(name = "add0", opType = "Add", input = listOf("x", "xshapeF"), output = listOf("y")),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 2)))

        val synthetic = graph.nodes.firstOrNull { it.id == "init_xshapeF" }
        assertTrue(synthetic != null, "folded constant should become a synthetic initializer")
        val proto = synthetic.metadata["initializer"] as TensorProto
        assertEquals(TensorProto.DataType.FLOAT.value, proto.dataType)

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x" to tensor(Shape(2), floatArrayOf(10f, 20f)),
                "xshapeF" to tensor(Shape(1), proto.floatData.toFloatArray()),
            )
        ).getValue("add0")

        assertValues(floatArrayOf(12f, 22f), result)
    }

    @Test
    fun gather_constScalarIndex_dropsTheAxis() {
        // The Silero state split: Gather(state, 0) on axis 0 of [2, 1, 2] → [1, 2].
        val nodes = listOf(
            constantNode("c0", "idx", int64Tensor("", longArrayOf(1))),
            NodeProto(
                name = "g0", opType = "Gather", input = listOf("x", "idx"), output = listOf("y"),
                attribute = listOf(AttributeProto(name = "axis", i = 0L, type = AttributeProto.AttributeType.INT)),
            ),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 2, 1, 2)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(2, 1, 2), floatArrayOf(1f, 2f, 3f, 4f)))
        ).getValue("g0")

        assertEquals(listOf(1, 2), result.shape.dimensions.toList())
        assertValues(floatArrayOf(3f, 4f), result)
    }

    @Test
    fun gather_constScalarIndex_onLastAxis() {
        // The Silero "last frame" pick: Gather(x, idx) on axis 2.
        val nodes = listOf(
            constantNode("c0", "idx", int64Tensor("", longArrayOf(-1))),
            NodeProto(
                name = "g1", opType = "Gather", input = listOf("x", "idx"), output = listOf("y"),
                attribute = listOf(AttributeProto(name = "axis", i = 2L, type = AttributeProto.AttributeType.INT)),
            ),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 1, 2, 3)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 2, 3), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)))
        ).getValue("g1")

        assertEquals(listOf(1, 2), result.shape.dimensions.toList())
        assertValues(floatArrayOf(3f, 6f), result)
    }

    @Test
    fun unsqueeze_axesAsConstantInput_executes() {
        val nodes = listOf(
            constantNode("c0", "axes", int64Tensor("", longArrayOf(0), 1)),
            NodeProto(name = "u0", opType = "Unsqueeze", input = listOf("x", "axes"), output = listOf("y")),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 3)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(3), floatArrayOf(1f, 2f, 3f)))
        ).getValue("u0")

        assertEquals(listOf(1, 3), result.shape.dimensions.toList())
    }

    @Test
    fun squeeze_axesAsConstantInput_executes() {
        val nodes = listOf(
            constantNode("c0", "axes", int64Tensor("", longArrayOf(1), 1)),
            NodeProto(name = "sq0", opType = "Squeeze", input = listOf("x", "axes"), output = listOf("y")),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 2, 1, 3)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(2, 1, 3), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)))
        ).getValue("sq0")

        assertEquals(listOf(2, 3), result.shape.dimensions.toList())
    }

    @Test
    fun pow_constScalarExponent_lowersToPowScalar() {
        val nodes = listOf(
            constantNode("c0", "e", floatTensor("", floatArrayOf(2f))),
            NodeProto(name = "p0", opType = "Pow", input = listOf("x", "e"), output = listOf("y")),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 1, 3)))

        val powNode = graph.nodes.first { it.id == "p0" }
        assertEquals("powScalar", powNode.operation.name)
        assertEquals(1, graph.edges.count { it.destination.id == "p0" }, "exponent must not be wired")

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 3), floatArrayOf(2f, 3f, 4f)))
        ).getValue("p0")

        assertValues(floatArrayOf(4f, 9f, 16f), result)
    }

    @Test
    fun split_sizesAsConstantInput_executes() {
        val nodes = listOf(
            constantNode("c0", "sizes", int64Tensor("", longArrayOf(1, 3), 2)),
            NodeProto(
                name = "sp0", opType = "Split", input = listOf("x", "sizes"), output = listOf("a", "b"),
                attribute = listOf(AttributeProto(name = "axis", i = 1L, type = AttributeProto.AttributeType.INT)),
            ),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 1, 4)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), floatArrayOf(1f, 2f, 3f, 4f)))
        ).getValue("sp0")

        assertEquals(listOf(1, 1), result.shape.dimensions.toList())
        assertValues(floatArrayOf(1f), result)
    }

    @Test
    fun slice_inputForm_executes() {
        val nodes = listOf(
            constantNode("c0", "starts", int64Tensor("", longArrayOf(1), 1)),
            constantNode("c1", "ends", int64Tensor("", longArrayOf(3), 1)),
            constantNode("c2", "axes", int64Tensor("", longArrayOf(1), 1)),
            NodeProto(
                name = "sl0", opType = "Slice",
                input = listOf("x", "starts", "ends", "axes"), output = listOf("y"),
            ),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 1, 4)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), floatArrayOf(1f, 2f, 3f, 4f)))
        ).getValue("sl0")

        assertEquals(listOf(1, 2), result.shape.dimensions.toList())
        assertValues(floatArrayOf(2f, 3f), result)
    }

    @Test
    fun reshape_constShapeInput_withMinusOne_executes() {
        val nodes = listOf(
            constantNode("c0", "shape", int64Tensor("", longArrayOf(-1), 1)),
            NodeProto(name = "r0", opType = "Reshape", input = listOf("x", "shape"), output = listOf("y")),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 2, 3)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(2, 3), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)))
        ).getValue("r0")

        assertEquals(listOf(6), result.shape.dimensions.toList())
    }

    @Test
    fun cast_runtimeFloatToFloat_executes() {
        val nodes = listOf(
            NodeProto(
                name = "cast1", opType = "Cast", input = listOf("x"), output = listOf("y"),
                attribute = listOf(AttributeProto(name = "to", i = 1L, type = AttributeProto.AttributeType.INT)),
            ),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("x", 1, 2)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 2), floatArrayOf(1.5f, -2f)))
        ).getValue("cast1")

        assertValues(floatArrayOf(1.5f, -2f), result)
    }

    @Test
    fun equal_onRuntimeInput_isANodeThatRuns() {
        val nodes = listOf(
            constantNode("c0", "ref", int64Tensor("", longArrayOf(16000))),
            NodeProto(name = "eq0", opType = "Equal", input = listOf("sr", "ref"), output = listOf("is16k")),
        )
        val graph = importGraph(nodes, inputs = listOf(valueInfo("sr")), lenient = true)

        val equal = graph.nodes.first { it.id == "eq0" }
        assertEquals("equal", equal.operation.name)
        assertEquals("Bool", equal.outputs.single().dtype)
    }
}
