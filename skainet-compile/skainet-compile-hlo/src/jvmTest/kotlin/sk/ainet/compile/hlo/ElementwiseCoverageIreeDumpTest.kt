package sk.ainet.compile.hlo

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.reflect.KClass
import kotlin.test.Test

/**
 * Writes one StableHLO module per elementwise op of #1390–#1394 to `HLO_IREE_DUMP_DIR`, plus
 * `cases.tsv` with the input and the CPU backend's result, so the modules can be compiled and
 * run with IREE and compared numerically. Does nothing when the variable is unset.
 *
 * Every op is dumped for FP32 and again for FP16 and BF16, where the module computes in the narrow
 * type from end to end.
 *
 * `cases.tsv` columns: module file, function name, `--input` value, expected output values,
 * tolerance (absolute up to magnitude 1, relative above). The narrow floats get a tolerance of
 * a few of their own rounding steps: the CPU backend computes in FP32 and rounds once, IREE
 * rounds after every operation.
 */
class ElementwiseCoverageIreeDumpTest {

    // Negative, zero, positive and fractional values, so both sides of every branch are hit.
    private val signed = floatArrayOf(-2.0f, -0.5f, 0.0f, 0.25f, 0.5f, 1.0f, 3.0f, -7.5f)
    private val positive = floatArrayOf(0.125f, 0.5f, 1.0f, 2.0f, 3.0f, 10.0f, 100.0f, 1000.0f)

    @Test
    fun dump_elementwise_coverage_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        val cases = variants(FP32::class, "", "f32", 1e-5f) +
            variants(FP16::class, "_fp16", "f16", 2e-3f) +
            variants(BF16::class, "_bf16", "bf16", 1e-2f)
        File(dir, "cases.tsv").writeText(
            cases.joinToString("\n", postfix = "\n") { c ->
                File(dir, "${c.name}.mlir").writeText(c.mlir)
                listOf(
                    "${c.name}.mlir", c.name, "2x4x${c.element}=${c.input.joinToString(",")}",
                    c.expected.joinToString(","), c.tolerance.toString(),
                ).joinToString("\t")
            }
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (${cases.size} modules)")
    }

    private fun <T : DType> variants(dtype: KClass<T>, suffix: String, element: String, tolerance: Float): List<Case> {
        fun one(name: String, values: FloatArray, body: (TensorOps, Tensor<T, Float>) -> Tensor<T, Float>) =
            case(dtype, name + suffix, element, tolerance, values, body)
        return listOf(
            one("elu", signed) { ops, x -> ops.elu(x, alpha = 0.5f) },
            one("leakyRelu", signed) { ops, x -> ops.leakyRelu(x, negativeSlope = 0.25f) },
            one("log1p", positive) { ops, x -> ops.log1p(x) },
            one("stopGradient", signed) { ops, x -> ops.stopGradient(x) },
            one("logSoftmax", signed) { ops, x -> ops.logSoftmax(x, dim = 1) },
            one("logSoftmax_dim0", signed) { ops, x -> ops.logSoftmax(x, dim = 0) },
            one("log2", positive) { ops, x -> ops.log2(x) },
            one("log10", positive) { ops, x -> ops.log10(x) },
            one("lt", signed) { ops, x -> ops.lt(x, 0.5f) },
            one("ge", signed) { ops, x -> ops.ge(x, 0.5f) },
            one("powScalar_int", signed) { ops, x -> ops.powScalar(x, 3) },
            one("powScalar_frac", positive) { ops, x -> ops.powScalar(x, 0.5) },
        )
    }

    private class Case(
        val name: String, val mlir: String, val element: String, val tolerance: Float,
        val input: FloatArray, val expected: FloatArray,
    )

    private fun <T : DType> case(
        dtype: KClass<T>,
        name: String,
        element: String,
        tolerance: Float,
        values: FloatArray,
        body: (TensorOps, Tensor<T, Float>) -> Tensor<T, Float>
    ): Case {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val x = ctx.fromFloatArray<T, Float>(shape = Shape(2, 4), dtype = dtype, data = values)
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, result) = ctx.record { body(ctx.ops, x) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(xRefId))
        val mlir = StableHloConverterFactory.createExtended().convert(graph, name).content
        val out = result!!
        val expected = FloatArray(8) { out.data[it / 4, it % 4] }
        return Case(name, mlir, element, tolerance, values, expected)
    }
}
