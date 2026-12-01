package sk.ainet.compile.hlo

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.BitNetB158TensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.trace.PackedConstantHandling
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * Eager-versus-compiled parity for a ternary `Linear` (#1505, SKEEP-003 decision 5).
 *
 * The forward pass is traced on the CPU backend and exported with the weight dequantized. The
 * module and the eager result are written to `HLO_IREE_DUMP_DIR`, in the `cases.tsv` format of
 * [FakeQuantizeIreeDumpTest], so IREE can run the module and compare. Nothing is written when
 * the variable is unset; the check that the export carries the quantization always runs.
 *
 * That the eager result is the same with and without the int8 ternary kernel is the business of
 * `LinearTernaryActivationQuantTest` in `skainet-backend-cpu`, which can see the kernel registry.
 */
class TernaryLinearParityIreeDumpTest {

    private val out = 5
    private val inF = 32
    private val rows = 2

    private fun weight(): TensorData<FP32, Float> {
        val rng = Random(3)
        val values = FloatArray(out * inF) { (rng.nextInt(3) - 1) * 0.25f }
        @Suppress("UNCHECKED_CAST")
        return BitNetB158TensorData.fromFloats(Shape(out, inF), values) as TensorData<FP32, Float>
    }

    private fun input(): FloatArray {
        val rng = Random(7)
        return FloatArray(rows * inF) { if (it % inF == 0) 1f else (rng.nextFloat() - 0.5f) * 0.9f }
    }

    private class Traced(val mlir: String, val result: FloatArray)

    private fun trace(name: String): Traced {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val layer = Linear<FP32, Float>(
            inFeatures = inF, outFeatures = out, name = "lin",
            initWeights = ctx.fromData(weight(), FP32::class), initBias = null,
        )
        val x = ctx.fromFloatArray<FP32, Float>(shape = Shape(rows, inF), dtype = FP32::class, data = input())
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, result) = ctx.record { layer.forward(x, ctx) }
        val graph = tape!!.toComputeGraph(
            synthesizeExternalInputs = true,
            inputTensorIds = setOf(xRefId),
            packedConstants = PackedConstantHandling.DEQUANTIZE,
        )
        val mlir = StableHloConverterFactory.createExtended().convert(graph, name).content
        val y = result!!
        return Traced(mlir, FloatArray(rows * out) { y.data.get(it / out, it % out) })
    }

    @Test
    fun the_export_quantizes_the_activation_and_the_module_is_dumped() {
        val name = "ternary_linear"
        val plain = trace(name)

        assertTrue(plain.mlir.contains("stablehlo.floor"), plain.mlir)
        assertTrue(plain.mlir.indexOf("stablehlo.floor") < plain.mlir.indexOf("stablehlo.dot_general"), plain.mlir)

        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        File(dir, "$name.mlir").writeText(plain.mlir)
        File(dir, "cases.tsv").writeText(
            listOf(
                "$name.mlir", name, "${rows}x${inF}xf32=${input().joinToString(",")}",
                plain.result.joinToString(","), "1e-5",
            ).joinToString("\t") + "\n"
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (1 module)")
    }
}
