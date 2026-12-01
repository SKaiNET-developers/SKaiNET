package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.BitNetB158TensorData
import sk.ainet.lang.tensor.data.BitNetPlanesTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.trace.PackedConstantHandling
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * #1505: a `Linear` whose weight asks for int8 activations records the quantization as a
 * `fakeQuantize` node, so the export carries it. A weight without the request traces as before.
 */
class LinearActivationQuantTapeToHloTest {

    private val out = 3
    private val inF = 32

    private fun ternaryValues(): FloatArray = FloatArray(out * inF) { ((it * 7 + 1) % 3 - 1) * 0.25f }

    private fun operations(weight: (Shape) -> TensorData<FP32, Float>?): Pair<List<String>, String> {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val shape = Shape(out, inF)
        val packed = weight(shape)
        val w = if (packed != null) ctx.fromData(packed, FP32::class)
        else ctx.fromFloatArray<FP32, Float>(shape = shape, dtype = FP32::class, data = ternaryValues())
        val layer = Linear<FP32, Float>(inFeatures = inF, outFeatures = out, name = "lin", initWeights = w, initBias = null)
        val x = ctx.fromFloatArray<FP32, Float>(shape = Shape(2, inF), dtype = FP32::class, data = FloatArray(2 * inF))
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, _) = ctx.record { layer.forward(x, ctx) }
        val graph = tape!!.toComputeGraph(
            synthesizeExternalInputs = true,
            inputTensorIds = setOf(xRefId),
            packedConstants = PackedConstantHandling.DEQUANTIZE,
        )
        val mlir = StableHloConverterFactory.createExtended().convert(graph, "linear").content
        return graph.nodes.map { it.operationName } to mlir
    }

    @Suppress("UNCHECKED_CAST")
    private fun bitNet(shape: Shape) = BitNetB158TensorData.fromFloats(shape, ternaryValues()) as TensorData<FP32, Float>

    @Suppress("UNCHECKED_CAST")
    private fun planes(shape: Shape) = BitNetPlanesTensorData.fromFloats(shape, ternaryValues()) as TensorData<FP32, Float>

    @Test
    fun a_ternary_weight_records_one_fakeQuantize_before_the_matmul() {
        val (ops, mlir) = operations(::bitNet)

        assertEquals(1, ops.count { it == "fakeQuantize" }, ops.toString())
        assertTrue(ops.indexOf("fakeQuantize") < ops.indexOf("matmul"), ops.toString())
        assertFalse(mlir.contains("No converter found"), mlir)
        assertFalse(mlir.contains("Unsupported"), mlir)
        assertTrue(mlir.contains("stablehlo.floor"), mlir)
        assertTrue(mlir.indexOf("stablehlo.floor") < mlir.indexOf("stablehlo.dot_general"), mlir)
    }

    @Test
    fun a_dense_weight_records_no_fakeQuantize() {
        val (ops, mlir) = operations { null }

        assertEquals(0, ops.count { it == "fakeQuantize" }, ops.toString())
        assertFalse(mlir.contains("stablehlo.floor"), mlir)
    }

    @Test
    fun a_weight_without_the_int8_request_records_no_fakeQuantize() {
        val (ops, _) = operations(::planes)

        assertEquals(0, ops.count { it == "fakeQuantize" }, ops.toString())
    }
}
