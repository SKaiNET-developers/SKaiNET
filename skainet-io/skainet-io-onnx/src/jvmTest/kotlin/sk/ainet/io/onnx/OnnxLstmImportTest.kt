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
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.tanh
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * ONNX `LSTM` (#1279): forward direction, layout 0, iofc gate order, checked against an
 * independent scalar reimplementation of the opset recurrence.
 */
class OnnxLstmImportTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private val seq = 3
    private val batch = 2
    private val inputSize = 4
    private val hidden = 3

    // Deterministic, smooth weights keep the recurrence numerically tame.
    private val wData = FloatArray(4 * hidden * inputSize) { i -> sin(0.31f * i) * 0.4f }
    private val rData = FloatArray(4 * hidden * hidden) { i -> sin(0.17f * i + 1f) * 0.3f }
    private val bData = FloatArray(8 * hidden) { i -> sin(0.23f * i + 2f) * 0.2f }
    private val xData = FloatArray(seq * batch * inputSize) { i -> sin(0.41f * i) }

    private fun tensor(shape: Shape, data: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, data)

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

    /** Scalar ONNX LSTM: gate order i, o, f, c; B = Wb ++ Rb; zero initial state. */
    private fun reference(): Triple<FloatArray, FloatArray, FloatArray> {
        fun sigmoid(v: Float) = 1f / (1f + exp(-v))
        val y = FloatArray(seq * batch * hidden)
        val h = FloatArray(batch * hidden)
        val c = FloatArray(batch * hidden)
        for (t in 0 until seq) {
            for (b in 0 until batch) {
                val gates = FloatArray(4 * hidden)
                for (g in 0 until 4 * hidden) {
                    var acc = bData[g] + bData[4 * hidden + g]
                    for (k in 0 until inputSize) acc += xData[(t * batch + b) * inputSize + k] * wData[g * inputSize + k]
                    for (k in 0 until hidden) acc += h[b * hidden + k] * rData[g * hidden + k]
                    gates[g] = acc
                }
                for (j in 0 until hidden) {
                    val i = sigmoid(gates[j])
                    val o = sigmoid(gates[hidden + j])
                    val f = sigmoid(gates[2 * hidden + j])
                    val g = tanh(gates[3 * hidden + j])
                    val cNew = f * c[b * hidden + j] + i * g
                    c[b * hidden + j] = cNew
                    h[b * hidden + j] = o * tanh(cNew)
                }
                for (j in 0 until hidden) y[(t * batch + b) * hidden + j] = h[b * hidden + j]
            }
        }
        return Triple(y, h.copyOf(), c.copyOf())
    }

    private fun lstmModel(extraNodes: List<NodeProto> = emptyList()): ModelProto = ModelProto(
        graph = GraphProto(
            node = listOf(
                NodeProto(
                    name = "lstm0",
                    opType = "LSTM",
                    input = listOf("x", "w", "r", "b"),
                    output = listOf("y", "yh", "yc"),
                    attribute = listOf(
                        AttributeProto(name = "hidden_size", i = hidden.toLong(), type = AttributeProto.AttributeType.INT),
                    ),
                ),
            ) + extraNodes,
            input = listOf(valueInfo("x", seq.toLong(), batch.toLong(), inputSize.toLong())),
            initializer = listOf(
                floatInitializer("w", wData, 1, (4 * hidden).toLong(), inputSize.toLong()),
                floatInitializer("r", rData, 1, (4 * hidden).toLong(), hidden.toLong()),
                floatInitializer("b", bData, 1, (8 * hidden).toLong()),
            ),
            output = listOf(valueInfo("y", seq.toLong(), 1, batch.toLong(), hidden.toLong())),
        )
    )

    private fun weights() = mapOf(
        "w" to tensor(Shape(1, 4 * hidden, inputSize), wData),
        "r" to tensor(Shape(1, 4 * hidden, hidden), rData),
        "b" to tensor(Shape(1, 8 * hidden), bData),
    )

    @Test
    fun lstm_matchesTheScalarOpsetRecurrence() {
        val graph = OnnxToComputeGraphImporter().import(lstmModel().toGraphView())
        val (expectedY, _, _) = reference()

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            weights() + mapOf("x" to tensor(Shape(seq, batch, inputSize), xData))
        ).getValue("lstm0")

        assertEquals(listOf(seq, 1, batch, hidden), result.shape.dimensions.toList())
        for (t in 0 until seq) for (b in 0 until batch) for (j in 0 until hidden) {
            val got = result.data.get(t, 0, b, j) as Float
            val want = expectedY[(t * batch + b) * hidden + j]
            assertTrue(abs(got - want) <= 1e-5f, "Y[$t,0,$b,$j]: got $got, want $want")
        }
    }

    @Test
    fun lstm_secondOutput_isTheFinalHiddenState() {
        // Y_h is output index 1: consuming it downstream exercises the multi-output wiring.
        val squeeze = NodeProto(
            name = "sq0",
            opType = "Squeeze",
            input = listOf("yh"),
            output = listOf("yhFlat"),
            attribute = listOf(AttributeProto(name = "axes", ints = listOf(0L))),
        )
        val graph = OnnxToComputeGraphImporter().import(lstmModel(listOf(squeeze)).toGraphView())
        val (_, expectedH, _) = reference()

        val result = ComputeGraphExecutor(graph, ops).execute<FP32, Float>(
            weights() + mapOf("x" to tensor(Shape(seq, batch, inputSize), xData))
        ).getValue("sq0")

        assertEquals(listOf(batch, hidden), result.shape.dimensions.toList())
        for (b in 0 until batch) for (j in 0 until hidden) {
            val got = result.data.get(b, j) as Float
            assertTrue(abs(got - expectedH[b * hidden + j]) <= 1e-5f, "Y_h[$b,$j]")
        }
    }

    @Test
    fun lstm_bidirectional_staysPlaceholder() {
        val node = NodeProto(
            name = "lstm1",
            opType = "LSTM",
            input = listOf("x", "w", "r"),
            output = listOf("y"),
            attribute = listOf(
                AttributeProto(name = "hidden_size", i = hidden.toLong(), type = AttributeProto.AttributeType.INT),
                AttributeProto(name = "direction", s = pbandk.ByteArr("bidirectional".encodeToByteArray())),
            ),
        )
        val graph = OnnxToComputeGraphImporter().import(
            ModelProto(
                graph = GraphProto(
                    node = listOf(node),
                    input = listOf(valueInfo("x", seq.toLong(), batch.toLong(), inputSize.toLong())),
                )
            ).toGraphView(),
            OnnxImportOptions(lenient = true),
        )

        assertEquals("LSTM", graph.nodes.first { it.id == "lstm1" }.operation.name)
    }
}
