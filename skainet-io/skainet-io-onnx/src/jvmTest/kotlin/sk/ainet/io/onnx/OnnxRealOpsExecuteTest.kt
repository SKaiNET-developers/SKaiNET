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
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Import-and-execute coverage for the ONNX node types mapped to real SKaiNET operations
 * (#1400: LeakyRelu #1401, Silu #1402, Clip #1403, BatchNormalization #1404, Pad #1405).
 * Each test builds a one-node ONNX model, imports it and runs it through
 * [ComputeGraphExecutor] on the CPU backend, asserting the produced values.
 */
class OnnxRealOpsExecuteTest {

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

    private fun floatInitializer(name: String, values: FloatArray, vararg dims: Long): TensorProto = TensorProto(
        name = name,
        dims = dims.toList(),
        dataType = TensorProto.DataType.FLOAT.value,
        floatData = values.toList(),
    )

    private fun int64Initializer(name: String, values: LongArray): TensorProto = TensorProto(
        name = name,
        dims = listOf(values.size.toLong()),
        dataType = TensorProto.DataType.INT64.value,
        int64Data = values.toList(),
    )

    private fun importSingleNode(
        node: NodeProto,
        inputs: List<ValueInfoProto>,
        initializers: List<TensorProto> = emptyList(),
        outputs: List<ValueInfoProto> = emptyList(),
        lenient: Boolean = false,
    ) = OnnxToComputeGraphImporter().import(
        ModelProto(
            graph = GraphProto(
                node = listOf(node),
                input = inputs,
                initializer = initializers,
                output = outputs,
            )
        ).toGraphView(),
        OnnxImportOptions(lenient = lenient),
    )

    /** Imports a node the importer has no operation for, to look at its placeholder. */
    private fun inspectSingleNode(
        node: NodeProto,
        inputs: List<ValueInfoProto>,
        initializers: List<TensorProto> = emptyList(),
    ) = importSingleNode(node, inputs, initializers, lenient = true)

    // ── #1401 LeakyRelu ───────────────────────────────────────────────────────

    @Test
    fun leakyRelu_importsAndExecutes_withAlpha() {
        val node = NodeProto(
            name = "lrelu0",
            opType = "LeakyRelu",
            input = listOf("x"),
            output = listOf("y"),
            attribute = listOf(AttributeProto(name = "alpha", f = 0.1f)),
        )
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 4)))

        val executor = ComputeGraphExecutor(graph, ops)
        val result = executor.execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), floatArrayOf(-2f, -0.5f, 0f, 3f)))
        ).getValue("lrelu0")

        assertValues(floatArrayOf(-0.2f, -0.05f, 0f, 3f), result)
    }

    @Test
    fun leakyRelu_defaultAlpha_is0p01() {
        val node = NodeProto(name = "lrelu1", opType = "LeakyRelu", input = listOf("x"), output = listOf("y"))
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 2)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 2), floatArrayOf(-1f, 1f)))
        ).getValue("lrelu1")

        assertValues(floatArrayOf(-0.01f, 1f), result)
    }

    // ── #1402 Silu ────────────────────────────────────────────────────────────

    @Test
    fun silu_importsAndExecutes() {
        val node = NodeProto(name = "silu0", opType = "Silu", input = listOf("x"), output = listOf("y"))
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 4)))

        val input = floatArrayOf(-1f, 0f, 1f, 2f)
        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), input))
        ).getValue("silu0")

        val expected = FloatArray(4) { i -> input[i] * (1f / (1f + exp(-input[i]))) }
        assertValues(expected, result, eps = 1e-4f)
    }

    // ── #1403 Clip ────────────────────────────────────────────────────────────

    @Test
    fun clip_attributeForm_importsAndExecutes() {
        val node = NodeProto(
            name = "clip0",
            opType = "Clip",
            input = listOf("x"),
            output = listOf("y"),
            attribute = listOf(
                AttributeProto(name = "min", f = -1f),
                AttributeProto(name = "max", f = 2f),
            ),
        )
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 4)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), floatArrayOf(-3f, 0f, 5f, 1.5f)))
        ).getValue("clip0")

        assertValues(floatArrayOf(-1f, 0f, 2f, 1.5f), result)
    }

    @Test
    fun clip_initializerInputForm_foldsBoundsAtImport() {
        // Opset >= 11: min/max arrive as initializer inputs; they fold into clamp parameters
        // and only the data input stays wired.
        val node = NodeProto(
            name = "clip1",
            opType = "Clip",
            input = listOf("x", "min_t", "max_t"),
            output = listOf("y"),
        )
        val graph = importSingleNode(
            node,
            inputs = listOf(valueInfo("x", 1, 4)),
            initializers = listOf(
                floatInitializer("min_t", floatArrayOf(-1f)),
                floatInitializer("max_t", floatArrayOf(2f)),
            ),
        )

        val clipNode = graph.nodes.first { it.id == "clip1" }
        assertEquals("clamp", clipNode.operation.name)
        assertEquals(1, graph.edges.count { it.destination.id == "clip1" }, "min/max must not be wired as edges")

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), floatArrayOf(-3f, 0f, 5f, 1.5f)))
        ).getValue("clip1")

        assertValues(floatArrayOf(-1f, 0f, 2f, 1.5f), result)
    }

    @Test
    fun clip_dynamicBound_staysPlaceholder_andFailsLoudly() {
        // min fed by a graph input (not an initializer) cannot fold — execution must throw.
        val node = NodeProto(
            name = "clip2",
            opType = "Clip",
            input = listOf("x", "dynamic_min"),
            output = listOf("y"),
        )
        val graph = inspectSingleNode(
            node,
            inputs = listOf(valueInfo("x", 1, 2), valueInfo("dynamic_min")),
        )

        assertEquals("Clip", graph.nodes.first { it.id == "clip2" }.operation.name)
        assertFailsWith<IllegalStateException> {
            ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
                mapOf(
                    "x" to tensor(Shape(1, 2), floatArrayOf(1f, 2f)),
                    "dynamic_min" to tensor(Shape(1), floatArrayOf(0f)),
                )
            )
        }
    }

    // ── #1404 BatchNormalization ──────────────────────────────────────────────

    @Test
    fun batchNormalization_importsAndExecutes_matchesReference() {
        val node = NodeProto(
            name = "bn0",
            opType = "BatchNormalization",
            input = listOf("x", "scale", "bias", "mean", "var"),
            output = listOf("y"),
            attribute = listOf(AttributeProto(name = "epsilon", f = 1e-3f)),
        )
        val x = floatArrayOf(
            1f, 2f, 3f, 4f, // channel 0
            5f, 6f, 7f, 8f, // channel 1
        )
        val scale = floatArrayOf(2f, 0.5f)
        val bias = floatArrayOf(1f, -1f)
        val mean = floatArrayOf(2.5f, 6.5f)
        val variance = floatArrayOf(1.25f, 1.25f)

        val graph = importSingleNode(
            node,
            inputs = listOf(valueInfo("x", 1, 2, 2, 2)),
            initializers = listOf(
                floatInitializer("scale", scale, 2),
                floatInitializer("bias", bias, 2),
                floatInitializer("mean", mean, 2),
                floatInitializer("var", variance, 2),
            ),
        )

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x" to tensor(Shape(1, 2, 2, 2), x),
                "scale" to tensor(Shape(2), scale),
                "bias" to tensor(Shape(2), bias),
                "mean" to tensor(Shape(2), mean),
                "var" to tensor(Shape(2), variance),
            )
        ).getValue("bn0")

        val expected = FloatArray(8) { i ->
            val c = i / 4
            (scale[c] * (x[i] - mean[c]) / sqrt(variance[c] + 1e-3f) + bias[c])
        }
        assertValues(expected, result, eps = 1e-4f)
    }

    // ── #1405 Pad ─────────────────────────────────────────────────────────────

    @Test
    fun pad_attributeForm_importsAndExecutes() {
        val node = NodeProto(
            name = "pad0",
            opType = "Pad",
            input = listOf("x"),
            output = listOf("y"),
            attribute = listOf(AttributeProto(name = "pads", ints = listOf(0L, 0L, 1L, 1L, 0L, 0L, 1L, 1L))),
        )
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 1, 2, 2)))

        val padNode = graph.nodes.first { it.id == "pad0" }
        assertEquals("pad2d", padNode.operation.name)
        assertEquals(listOf(1, 1, 4, 4), padNode.outputs.single().shape, "pad2d output shape must grow by the pads")

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 1, 2, 2), floatArrayOf(1f, 2f, 3f, 4f)))
        ).getValue("pad0")

        assertEquals(listOf(1, 1, 4, 4), result.shape.dimensions.toList())
        assertValues(
            floatArrayOf(
                0f, 0f, 0f, 0f,
                0f, 1f, 2f, 0f,
                0f, 3f, 4f, 0f,
                0f, 0f, 0f, 0f,
            ),
            result
        )
    }

    @Test
    fun pad_initializerInputForm_opset11_importsAndExecutes() {
        val node = NodeProto(
            name = "pad1",
            opType = "Pad",
            input = listOf("x", "pads"),
            output = listOf("y"),
        )
        val graph = importSingleNode(
            node,
            inputs = listOf(valueInfo("x", 1, 1, 2, 2)),
            initializers = listOf(int64Initializer("pads", longArrayOf(0, 0, 0, 1, 0, 0, 0, 1))),
        )

        val padNode = graph.nodes.first { it.id == "pad1" }
        assertEquals("pad2d", padNode.operation.name)
        assertEquals(1, graph.edges.count { it.destination.id == "pad1" }, "pads must not be wired as an edge")

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 1, 2, 2), floatArrayOf(1f, 2f, 3f, 4f)))
        ).getValue("pad1")

        assertEquals(listOf(1, 1, 2, 4), result.shape.dimensions.toList())
        assertValues(floatArrayOf(0f, 1f, 2f, 0f, 0f, 3f, 4f, 0f), result)
    }

    @Test
    fun pad_nonConstantMode_staysPlaceholder() {
        val node = NodeProto(
            name = "pad2",
            opType = "Pad",
            input = listOf("x"),
            output = listOf("y"),
            attribute = listOf(
                AttributeProto(name = "mode", s = ByteArr("reflect".encodeToByteArray())),
                AttributeProto(name = "pads", ints = listOf(0L, 0L, 1L, 1L, 0L, 0L, 1L, 1L)),
            ),
        )
        val graph = inspectSingleNode(node, inputs = listOf(valueInfo("x", 1, 1, 2, 2)))

        assertEquals("Pad", graph.nodes.first { it.id == "pad2" }.operation.name)
    }

    // ── #1279 existing-op parity: Conv (1D/2D), Gemm, Concat, Split, Slice, Tanh, Pow,
    //    ReduceMean — ops the importer accepted but the executor could not run (or ran wrong).

    @Test
    fun conv1d_importsAndExecutes() {
        val node = NodeProto(
            name = "conv1d0",
            opType = "Conv",
            input = listOf("x", "w"),
            output = listOf("y"),
            attribute = listOf(
                AttributeProto(name = "kernel_shape", ints = listOf(2L)),
                AttributeProto(name = "strides", ints = listOf(1L)),
                AttributeProto(name = "pads", ints = listOf(0L, 0L)),
            ),
        )
        val graph = importSingleNode(
            node,
            inputs = listOf(valueInfo("x", 1, 1, 4)),
            initializers = listOf(floatInitializer("w", floatArrayOf(1f, 1f), 1, 1, 2)),
        )

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x" to tensor(Shape(1, 1, 4), floatArrayOf(1f, 2f, 3f, 4f)),
                "w" to tensor(Shape(1, 1, 2), floatArrayOf(1f, 1f)),
            )
        ).getValue("conv1d0")

        assertEquals(listOf(1, 1, 3), result.shape.dimensions.toList())
        assertValues(floatArrayOf(3f, 5f, 7f), result)
    }

    @Test
    fun conv2d_importsAndExecutes() {
        val node = NodeProto(
            name = "conv2d0",
            opType = "Conv",
            input = listOf("x", "w"),
            output = listOf("y"),
            attribute = listOf(AttributeProto(name = "kernel_shape", ints = listOf(2L, 2L))),
        )
        val graph = importSingleNode(
            node,
            inputs = listOf(valueInfo("x", 1, 1, 2, 2)),
            initializers = listOf(floatInitializer("w", floatArrayOf(1f, 1f, 1f, 1f), 1, 1, 2, 2)),
        )

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x" to tensor(Shape(1, 1, 2, 2), floatArrayOf(1f, 2f, 3f, 4f)),
                "w" to tensor(Shape(1, 1, 2, 2), floatArrayOf(1f, 1f, 1f, 1f)),
            )
        ).getValue("conv2d0")

        assertValues(floatArrayOf(10f), result)
    }

    @Test
    fun conv_asymmetricPads_staysPlaceholder() {
        val node = NodeProto(
            name = "convAsym",
            opType = "Conv",
            input = listOf("x", "w"),
            output = listOf("y"),
            attribute = listOf(AttributeProto(name = "pads", ints = listOf(1L, 0L))),
        )
        val graph = inspectSingleNode(node, inputs = listOf(valueInfo("x", 1, 1, 4)))

        assertEquals("Conv", graph.nodes.first { it.id == "convAsym" }.operation.name)
    }

    @Test
    fun gemm_transB_withBias_matchesOnnxSemantics() {
        // Y = A · Bᵀ + C — the Silero LSTM-cell projection shape.
        val node = NodeProto(
            name = "gemm0",
            opType = "Gemm",
            input = listOf("a", "b", "c"),
            output = listOf("y"),
            attribute = listOf(
                AttributeProto(name = "transB", i = 1L, type = AttributeProto.AttributeType.INT),
                AttributeProto(name = "alpha", f = 1f, type = AttributeProto.AttributeType.FLOAT),
                AttributeProto(name = "beta", f = 1f, type = AttributeProto.AttributeType.FLOAT),
            ),
        )
        val graph = importSingleNode(
            node,
            inputs = listOf(valueInfo("a", 1, 3)),
            initializers = listOf(
                floatInitializer("b", floatArrayOf(1f, 0f, 0f, 0f, 1f, 1f), 2, 3),
                floatInitializer("c", floatArrayOf(10f, 20f), 2),
            ),
        )

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "a" to tensor(Shape(1, 3), floatArrayOf(1f, 2f, 3f)),
                "b" to tensor(Shape(2, 3), floatArrayOf(1f, 0f, 0f, 0f, 1f, 1f)),
                "c" to tensor(Shape(2), floatArrayOf(10f, 20f)),
            )
        ).getValue("gemm0")

        // A·Bᵀ = [1, 5]; + C = [11, 25]
        assertValues(floatArrayOf(11f, 25f), result)
    }

    @Test
    fun concat_respectsTheAxisAttribute() {
        val node = NodeProto(
            name = "concat0",
            opType = "Concat",
            input = listOf("x1", "x2"),
            output = listOf("y"),
            attribute = listOf(AttributeProto(name = "axis", i = 1L, type = AttributeProto.AttributeType.INT)),
        )
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x1", 2, 1), valueInfo("x2", 2, 1)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x1" to tensor(Shape(2, 1), floatArrayOf(1f, 3f)),
                "x2" to tensor(Shape(2, 1), floatArrayOf(2f, 4f)),
            )
        ).getValue("concat0")

        // Along axis 1 the rows interleave; along axis 0 (the old bug) this would be [1,3,2,4].
        assertEquals(listOf(2, 2), result.shape.dimensions.toList())
        assertValues(floatArrayOf(1f, 2f, 3f, 4f), result)
    }

    @Test
    fun split_unequalSizes_executes() {
        val node = NodeProto(
            name = "split0",
            opType = "Split",
            input = listOf("x"),
            output = listOf("y0", "y1"),
            attribute = listOf(
                AttributeProto(name = "axis", i = 1L, type = AttributeProto.AttributeType.INT),
                AttributeProto(name = "split", ints = listOf(3L, 1L)),
            ),
        )
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 4)))

        // execute() surfaces the first output per node; the narrow lowering is what's under test.
        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), floatArrayOf(1f, 2f, 3f, 4f)))
        ).getValue("split0")

        assertEquals(listOf(1, 3), result.shape.dimensions.toList())
        assertValues(floatArrayOf(1f, 2f, 3f), result)
    }

    @Test
    fun slice_attributeForm_executes() {
        val node = NodeProto(
            name = "slice0",
            opType = "Slice",
            input = listOf("x"),
            output = listOf("y"),
            attribute = listOf(
                AttributeProto(name = "starts", ints = listOf(1L)),
                AttributeProto(name = "ends", ints = listOf(3L)),
                AttributeProto(name = "axes", ints = listOf(1L)),
            ),
        )
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 4)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 4), floatArrayOf(1f, 2f, 3f, 4f)))
        ).getValue("slice0")

        assertEquals(listOf(1, 2), result.shape.dimensions.toList())
        assertValues(floatArrayOf(2f, 3f), result)
    }

    @Test
    fun tanh_importsAndExecutes() {
        val node = NodeProto(name = "tanh0", opType = "Tanh", input = listOf("x"), output = listOf("y"))
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 1, 3)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(1, 3), floatArrayOf(-1f, 0f, 1f)))
        ).getValue("tanh0")

        assertValues(floatArrayOf(kotlin.math.tanh(-1f), 0f, kotlin.math.tanh(1f)), result)
    }

    @Test
    fun pow_importsAndExecutes() {
        val node = NodeProto(name = "pow0", opType = "Pow", input = listOf("x", "e"), output = listOf("y"))
        val graph = importSingleNode(
            node,
            inputs = listOf(valueInfo("x", 1, 3)),
            initializers = listOf(floatInitializer("e", floatArrayOf(2f, 2f, 2f), 1, 3)),
        )

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf(
                "x" to tensor(Shape(1, 3), floatArrayOf(2f, 3f, 4f)),
                "e" to tensor(Shape(1, 3), floatArrayOf(2f, 2f, 2f)),
            )
        ).getValue("pow0")

        assertValues(floatArrayOf(4f, 9f, 16f), result)
    }

    @Test
    fun reduceMean_singleAxis_noKeepdims_executes() {
        val node = NodeProto(
            name = "rmean0",
            opType = "ReduceMean",
            input = listOf("x"),
            output = listOf("y"),
            attribute = listOf(
                AttributeProto(name = "axes", ints = listOf(1L)),
                AttributeProto(name = "keepdims", i = 0L, type = AttributeProto.AttributeType.INT),
            ),
        )
        val graph = importSingleNode(node, inputs = listOf(valueInfo("x", 2, 3)))

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            mapOf("x" to tensor(Shape(2, 3), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)))
        ).getValue("rmean0")

        assertValues(floatArrayOf(2f, 5f), result)
    }

    @Test
    fun reduceMean_axesOfARuntimeTensor_staysPlaceholder() {
        val node = NodeProto(
            name = "rmean1",
            opType = "ReduceMean",
            input = listOf("x", "axes"),
            output = listOf("y"),
        )
        val graph = inspectSingleNode(node, inputs = listOf(valueInfo("x", 2, 3), valueInfo("axes", 1)))

        assertEquals("ReduceMean", graph.nodes.first { it.id == "rmean1" }.operation.name)
    }
}
