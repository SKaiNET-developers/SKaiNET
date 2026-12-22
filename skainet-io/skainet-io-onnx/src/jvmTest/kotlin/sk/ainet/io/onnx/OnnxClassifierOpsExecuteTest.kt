package sk.ainet.io.onnx

import onnx.AttributeProto
import onnx.GraphProto
import onnx.ModelProto
import onnx.NodeProto
import onnx.OperatorSetIdProto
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
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Import-and-execute coverage for the operators of image classifiers (#1698, step 1): pooling,
 * Flatten, Identity, Dropout, ReduceMean / ReduceSum, the hard activations, PRelu, Elu, Softmax
 * with an axis, the element-wise Min / Max / Sum / Neg / Abs / Exp / Log, and nearest Resize.
 *
 * Each test builds a one-node model of opset 20, imports it and runs it on the CPU backend.
 * Expected values are written out or computed by a plain loop in this file.
 */
class OnnxClassifierOpsExecuteTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun tensor(vararg dims: Int, data: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*dims), FP32::class, data)

    private fun ramp(count: Int, from: Float = 1f): FloatArray = FloatArray(count) { from + it }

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

    private fun ints(name: String, vararg values: Long) = AttributeProto(name = name, ints = values.toList())
    private fun int(name: String, value: Long) = AttributeProto(name = name, i = value, type = AttributeProto.AttributeType.INT)
    private fun float(name: String, value: Float) =
        AttributeProto(name = name, f = value, type = AttributeProto.AttributeType.FLOAT)
    private fun string(name: String, value: String) =
        AttributeProto(name = name, s = pbandk.ByteArr(value.encodeToByteArray()))

    private fun int64s(name: String, vararg values: Long) = TensorProto(
        name = name,
        dims = listOf(values.size.toLong()),
        dataType = TensorProto.DataType.INT64.value,
        int64Data = values.toList(),
    )

    private fun floats(name: String, vararg values: Float) = TensorProto(
        name = name,
        dims = listOf(values.size.toLong()),
        dataType = TensorProto.DataType.FLOAT.value,
        floatData = values.toList(),
    )

    private fun node(
        opType: String,
        inputs: List<String> = listOf("x"),
        outputs: List<String> = listOf("y"),
        vararg attributes: AttributeProto,
    ) = NodeProto(name = "node", opType = opType, input = inputs, output = outputs, attribute = attributes.toList())

    private fun view(node: NodeProto, inputs: List<ValueInfoProto>, initializers: List<TensorProto> = emptyList()) =
        ModelProto(
            opsetImport = listOf(OperatorSetIdProto(version = OnnxOpset.TESTED.toLong())),
            graph = GraphProto(node = listOf(node), input = inputs, initializer = initializers),
        ).toGraphView()

    /** Imports [node] and runs it; [feeds] are the graph inputs by name. */
    private fun run(
        node: NodeProto,
        feeds: Map<String, Tensor<FP32, Float>>,
        initializers: List<TensorProto> = emptyList(),
    ): Tensor<FP32, Float> {
        val inputs = feeds.map { (name, t) -> valueInfo(name, *t.shape.dimensions.map { it.toLong() }.toLongArray()) }
        val graph = OnnxToComputeGraphImporter().import(view(node, inputs, initializers))
        val result = ComputeGraphExecutor(graph, ops).execute(feeds).getValue("node")
        val declared = graph.nodes.first { it.id == "node" }.outputs.single().shape
        assertEquals(result.shape.dimensions.toList(), declared, "the shape the importer declares")
        return result
    }

    private fun reasonOf(node: NodeProto, vararg dims: Long, initializers: List<TensorProto> = emptyList()): String =
        assertFailsWith<OnnxImportException> {
            OnnxToComputeGraphImporter().import(view(node, listOf(valueInfo("x", *dims)), initializers))
        }.problems.single().reason

    private fun assertTensor(dims: List<Int>, expected: FloatArray, actual: Tensor<FP32, Float>, eps: Float = 1e-5f) {
        assertEquals(dims, actual.shape.dimensions.toList())
        val values = actual.data.copyToFloatArray()
        assertEquals(expected.size, values.size)
        for (i in expected.indices) {
            assertTrue(abs(expected[i] - values[i]) <= eps, "at $i: expected ${expected[i]}, got ${values[i]}")
        }
    }

    /** Pooling of one NCHW image by a plain loop; padding cells do not take part in a maximum. */
    private fun pool(
        x: FloatArray, h: Int, w: Int, kernel: Int, stride: Int, pad: Int, max: Boolean, countPad: Boolean = false,
    ): FloatArray {
        val outH = (h + 2 * pad - kernel) / stride + 1
        val outW = (w + 2 * pad - kernel) / stride + 1
        return FloatArray(outH * outW) { o ->
            val top = o / outW * stride - pad
            val left = o % outW * stride - pad
            val cells = (0 until kernel).flatMap { i -> (0 until kernel).map { j -> (top + i) to (left + j) } }
            val inside = cells.filter { (r, c) -> r in 0 until h && c in 0 until w }.map { (r, c) -> x[r * w + c] }
            if (max) inside.max() else inside.sum() / (if (countPad) cells.size else inside.size)
        }
    }

    // ── Pooling ────────────────────────────────────────────────────────────────

    @Test
    fun maxPool_withStridesAndPads() {
        val x = floatArrayOf(3f, -1f, 4f, 1f, -5f, 9f, 2f, -6f, 5f, 3f, -5f, 8f, 9f, -7f, 9f, 3f)

        val plain = run(node("MaxPool", attributes = arrayOf(ints("kernel_shape", 2, 2), ints("strides", 2, 2))),
            mapOf("x" to tensor(1, 1, 4, 4, data = x)))
        assertTensor(listOf(1, 1, 2, 2), pool(x, 4, 4, kernel = 2, stride = 2, pad = 0, max = true), plain)

        val padded = run(
            node("MaxPool", attributes = arrayOf(ints("kernel_shape", 3, 3), ints("strides", 2, 2), ints("pads", 1, 1, 1, 1))),
            mapOf("x" to tensor(1, 1, 4, 4, data = x)),
        )
        assertTensor(listOf(1, 1, 2, 2), pool(x, 4, 4, kernel = 3, stride = 2, pad = 1, max = true), padded)

        // No strides: ONNX moves the window by 1, not by the kernel.
        val dense = run(node("MaxPool", attributes = arrayOf(ints("kernel_shape", 2, 2))), mapOf("x" to tensor(1, 1, 4, 4, data = x)))
        assertTensor(listOf(1, 1, 3, 3), pool(x, 4, 4, kernel = 2, stride = 1, pad = 0, max = true), dense)
    }

    @Test
    fun averagePool_leavesThePaddingOutUnlessAsked() {
        val x = ramp(16)
        val attributes = arrayOf(ints("kernel_shape", 3, 3), ints("strides", 2, 2), ints("pads", 1, 1, 1, 1))

        val excluded = run(node("AveragePool", attributes = attributes), mapOf("x" to tensor(1, 1, 4, 4, data = x)))
        assertTensor(listOf(1, 1, 2, 2), pool(x, 4, 4, kernel = 3, stride = 2, pad = 1, max = false), excluded)

        val included = run(
            node("AveragePool", attributes = attributes + int("count_include_pad", 1)),
            mapOf("x" to tensor(1, 1, 4, 4, data = x)),
        )
        assertTensor(
            listOf(1, 1, 2, 2), pool(x, 4, 4, kernel = 3, stride = 2, pad = 1, max = false, countPad = true), included,
        )
    }

    @Test
    fun pooling_formsThatDoNotRun_areRefusedAtImport() {
        val kernel = ints("kernel_shape", 2, 2)
        assertTrue("ceil_mode" in reasonOf(node("MaxPool", attributes = arrayOf(kernel, int("ceil_mode", 1))), 1, 1, 4, 4))
        assertTrue("auto_pad" in reasonOf(node("AveragePool", attributes = arrayOf(kernel, string("auto_pad", "SAME_UPPER"))), 1, 1, 4, 4))
        assertTrue("symmetric" in reasonOf(node("MaxPool", attributes = arrayOf(kernel, ints("pads", 0, 0, 1, 1))), 1, 1, 4, 4))
        assertTrue("dilations" in reasonOf(node("MaxPool", attributes = arrayOf(kernel, ints("dilations", 2, 2))), 1, 1, 4, 4))
        assertTrue("2D" in reasonOf(node("MaxPool", attributes = arrayOf(ints("kernel_shape", 2))), 1, 1, 4))
        assertTrue("Indices" in reasonOf(node("MaxPool", outputs = listOf("y", "indices"), attributes = arrayOf(kernel)), 1, 1, 4, 4))
    }

    @Test
    fun globalPools_keepTheSpatialAxesAsOne() {
        val x = floatArrayOf(1f, 2f, 3f, 4f, -1f, -2f, -3f, -8f)
        val feeds = mapOf("x" to tensor(1, 2, 2, 2, data = x))
        assertTensor(listOf(1, 2, 1, 1), floatArrayOf(2.5f, -3.5f), run(node("GlobalAveragePool"), feeds))
        assertTensor(listOf(1, 2, 1, 1), floatArrayOf(4f, -1f), run(node("GlobalMaxPool"), feeds))
    }

    // ── Shape ──────────────────────────────────────────────────────────────────

    @Test
    fun flatten_splitsTheShapeAtTheAxis() {
        val feeds = mapOf("x" to tensor(2, 3, 2, data = ramp(12)))
        assertTensor(listOf(2, 6), ramp(12), run(node("Flatten"), feeds))
        assertTensor(listOf(1, 12), ramp(12), run(node("Flatten", attributes = arrayOf(int("axis", 0))), feeds))
        assertTensor(listOf(6, 2), ramp(12), run(node("Flatten", attributes = arrayOf(int("axis", -1))), feeds))
        assertTensor(listOf(12, 1), ramp(12), run(node("Flatten", attributes = arrayOf(int("axis", 3))), feeds))
    }

    @Test
    fun identity_and_dropout_passTheDataThrough() {
        val feeds = mapOf("x" to tensor(2, 2, data = ramp(4)))
        assertTensor(listOf(2, 2), ramp(4), run(node("Identity"), feeds))
        assertTensor(listOf(2, 2), ramp(4), run(node("Dropout"), feeds))
        // Opset 12 and later: the ratio is an input. It is not read at inference.
        assertTensor(
            listOf(2, 2), ramp(4),
            run(node("Dropout", inputs = listOf("x", "ratio")), feeds, listOf(floats("ratio", 0.5f))),
        )
        assertTrue("mask" in reasonOf(node("Dropout", outputs = listOf("y", "mask")), 2, 2))
    }

    @Test
    fun resize_and_upsample_repeatEachCell() {
        val feeds = mapOf("x" to tensor(1, 1, 2, 2, data = floatArrayOf(1f, 2f, 3f, 4f)))
        val expected = floatArrayOf(1f, 1f, 1f, 2f, 2f, 2f, 1f, 1f, 1f, 2f, 2f, 2f, 3f, 3f, 3f, 4f, 4f, 4f, 3f, 3f, 3f, 4f, 4f, 4f)
        val scales = listOf(floats("scales", 1f, 1f, 2f, 3f))

        assertTensor(listOf(1, 1, 4, 6), expected, run(node("Resize", inputs = listOf("x", "", "scales")), feeds, scales))
        assertTensor(
            listOf(1, 1, 4, 6), expected,
            run(
                node(
                    "Resize", inputs = listOf("x", "", "scales"),
                    attributes = arrayOf(string("coordinate_transformation_mode", "asymmetric"), string("nearest_mode", "floor")),
                ),
                feeds, scales,
            ),
        )
        assertTensor(listOf(1, 1, 4, 6), expected, run(node("Upsample", inputs = listOf("x", "scales")), feeds, scales))
    }

    @Test
    fun resize_formsThatDoNotRun_areRefusedAtImport() {
        val inputs = listOf("x", "", "scales")
        val whole = listOf(floats("scales", 1f, 1f, 2f, 2f))
        val reason = reasonOf(node("Resize", inputs = inputs, attributes = arrayOf(string("mode", "linear"))), 1, 1, 2, 2, initializers = whole)
        assertTrue("mode=nearest" in reason, reason)
        reasonOf(node("Resize", inputs = inputs), 1, 1, 2, 2, initializers = listOf(floats("scales", 1f, 1f, 1.5f, 1.5f)))
        reasonOf(node("Resize", inputs = inputs), 1, 1, 2, 2, initializers = listOf(floats("scales", 1f, 2f, 2f, 2f)))
        reasonOf(
            node("Resize", inputs = inputs, attributes = arrayOf(string("coordinate_transformation_mode", "align_corners"))),
            1, 1, 2, 2, initializers = whole,
        )
        // asymmetric with the default rounding picks other cells than a repeat for a scale of 3.
        reasonOf(
            node("Resize", inputs = inputs, attributes = arrayOf(string("coordinate_transformation_mode", "asymmetric"))),
            1, 1, 2, 2, initializers = whole,
        )
        // Sizes in place of scales run (#1772), but not sizes that change the batch or the channels.
        reasonOf(node("Resize", inputs = listOf("x", "", "", "sizes")), 1, 1, 2, 2, initializers = listOf(int64s("sizes", 1, 2, 4, 4)))
    }

    // ── Reductions ─────────────────────────────────────────────────────────────

    @Test
    fun reduceMean_inTheFormOfOpset17_axesAsAttribute() {
        val feeds = mapOf("x" to tensor(2, 2, 3, data = ramp(12)))
        // keepdims is 1 unless stated.
        assertTensor(listOf(2, 1, 1), floatArrayOf(3.5f, 9.5f), run(node("ReduceMean", attributes = arrayOf(ints("axes", 1, 2))), feeds))
        assertTensor(
            listOf(2, 3), floatArrayOf(2.5f, 3.5f, 4.5f, 8.5f, 9.5f, 10.5f),
            run(node("ReduceMean", attributes = arrayOf(ints("axes", -2), int("keepdims", 0))), feeds),
        )
    }

    @Test
    fun reduceMean_inTheFormOfOpset18_axesAsInput() {
        val feeds = mapOf("x" to tensor(2, 2, 3, data = ramp(12)))
        assertTensor(
            listOf(2, 2, 1), floatArrayOf(2f, 5f, 8f, 11f),
            run(node("ReduceMean", inputs = listOf("x", "axes")), feeds, listOf(int64s("axes", -1))),
        )
        assertTensor(
            listOf(3), floatArrayOf(5.5f, 6.5f, 7.5f),
            run(node("ReduceMean", inputs = listOf("x", "axes"), attributes = arrayOf(int("keepdims", 0))), feeds, listOf(int64s("axes", 0, 1))),
        )
    }

    @Test
    fun reduce_withoutAxes_reducesEveryAxis() {
        val feeds = mapOf("x" to tensor(2, 2, 3, data = ramp(12)))
        assertTensor(listOf(1, 1, 1), floatArrayOf(6.5f), run(node("ReduceMean"), feeds))
        assertTensor(listOf(1, 1, 1), floatArrayOf(78f), run(node("ReduceSum"), feeds))
        assertTensor(emptyList(), floatArrayOf(78f), run(node("ReduceSum", attributes = arrayOf(int("keepdims", 0))), feeds))
        // With noop_with_empty_axes the node does nothing.
        assertTensor(listOf(2, 2, 3), ramp(12), run(node("ReduceSum", attributes = arrayOf(int("noop_with_empty_axes", 1))), feeds))
    }

    @Test
    fun reduceSum_axesAsInput() {
        val feeds = mapOf("x" to tensor(2, 2, 3, data = ramp(12)))
        assertTensor(
            listOf(1, 2, 3), floatArrayOf(8f, 10f, 12f, 14f, 16f, 18f),
            run(node("ReduceSum", inputs = listOf("x", "axes")), feeds, listOf(int64s("axes", 0))),
        )
    }

    // ── Activations ────────────────────────────────────────────────────────────

    @Test
    fun hardSigmoid_and_hardSwish() {
        val x = floatArrayOf(-4f, -3f, -1f, 0f, 1f, 3f, 4f)
        val feeds = mapOf("x" to tensor(7, data = x))
        fun hardSigmoid(v: Float, alpha: Float, beta: Float) = (alpha * v + beta).coerceIn(0f, 1f)

        assertTensor(listOf(7), FloatArray(7) { hardSigmoid(x[it], 0.2f, 0.5f) }, run(node("HardSigmoid"), feeds))
        assertTensor(
            listOf(7), FloatArray(7) { hardSigmoid(x[it], 0.5f, 0.25f) },
            run(node("HardSigmoid", attributes = arrayOf(float("alpha", 0.5f), float("beta", 0.25f))), feeds),
        )
        assertTensor(listOf(7), FloatArray(7) { x[it] * hardSigmoid(x[it], 1f / 6f, 0.5f) }, run(node("HardSwish"), feeds))
    }

    @Test
    fun elu_and_pRelu() {
        val x = floatArrayOf(-2f, -0.5f, 0f, 1.5f)
        assertTensor(
            listOf(4), FloatArray(4) { if (x[it] > 0) x[it] else 2f * (exp(x[it]) - 1f) },
            run(node("Elu", attributes = arrayOf(float("alpha", 2f))), mapOf("x" to tensor(4, data = x))),
        )
        assertTensor(
            listOf(4), FloatArray(4) { if (x[it] > 0) x[it] else exp(x[it]) - 1f },
            run(node("Elu"), mapOf("x" to tensor(4, data = x))),
        )

        // One slope per channel, shaped [C, 1, 1] as exporters write it.
        val image = floatArrayOf(-1f, 2f, -3f, 4f, -1f, 2f, -3f, 4f)
        val result = run(
            node("PRelu", inputs = listOf("x", "slope")),
            mapOf("x" to tensor(1, 2, 2, 2, data = image), "slope" to tensor(2, 1, 1, data = floatArrayOf(0.1f, 0.5f))),
        )
        assertTensor(listOf(1, 2, 2, 2), floatArrayOf(-0.1f, 2f, -0.3f, 4f, -0.5f, 2f, -1.5f, 4f), result)
    }

    @Test
    fun softmax_alongTheStatedAxis() {
        val feeds = mapOf("x" to tensor(2, 2, data = floatArrayOf(0f, 0f, ln(3f), 0f)))
        assertTensor(listOf(2, 2), floatArrayOf(0.5f, 0.5f, 0.75f, 0.25f), run(node("Softmax"), feeds))
        assertTensor(
            listOf(2, 2), floatArrayOf(0.25f, 0.5f, 0.75f, 0.5f),
            run(node("Softmax", attributes = arrayOf(int("axis", 0))), feeds),
        )
    }

    // ── Element-wise ───────────────────────────────────────────────────────────

    @Test
    fun max_min_and_sum_overSeveralInputs() {
        val feeds = mapOf(
            "a" to tensor(2, 2, data = floatArrayOf(1f, -2f, 3f, 0f)),
            "b" to tensor(2, 2, data = floatArrayOf(0f, 5f, 3f, -1f)),
            "c" to tensor(2, 2, data = floatArrayOf(2f, 2f, -9f, -4f)),
        )
        val inputs = listOf("a", "b", "c")
        assertTensor(listOf(2, 2), floatArrayOf(2f, 5f, 3f, 0f), run(node("Max", inputs = inputs), feeds))
        assertTensor(listOf(2, 2), floatArrayOf(0f, -2f, -9f, -4f), run(node("Min", inputs = inputs), feeds))
        assertTensor(listOf(2, 2), floatArrayOf(3f, 5f, -3f, -5f), run(node("Sum", inputs = inputs), feeds))
        // One input is passed through.
        assertTensor(listOf(2, 2), floatArrayOf(1f, -2f, 3f, 0f), run(node("Max", inputs = listOf("a")), feeds.filterKeys { it == "a" }))
    }

    @Test
    fun neg_abs_exp_and_log() {
        val x = floatArrayOf(-2f, 0f, 0.5f, 3f)
        val feeds = mapOf("x" to tensor(4, data = x))
        val negated = run(node("Neg"), feeds)
        assertTensor(listOf(4), floatArrayOf(2f, 0f, -0.5f, -3f), negated)
        assertEquals(0f.toRawBits(), negated.data.copyToFloatArray()[1].toRawBits(), "the negation of 0 is +0")
        assertTensor(listOf(4), floatArrayOf(2f, 0f, 0.5f, 3f), run(node("Abs"), feeds))
        assertTensor(listOf(4), FloatArray(4) { exp(x[it]) }, run(node("Exp"), feeds), eps = 1e-4f)
        val positive = floatArrayOf(0.5f, 1f, 2f, 10f)
        assertTensor(listOf(4), FloatArray(4) { ln(positive[it]) }, run(node("Log"), mapOf("x" to tensor(4, data = positive))))
    }
}
