package sk.ainet.compile.hlo

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.test.Test

/**
 * Writes one StableHLO module per elementwise op of #1390–#1394 to `HLO_IREE_DUMP_DIR`, plus
 * `cases.tsv` with the input and the CPU backend's result, so the modules can be compiled and
 * run with IREE and compared numerically. Does nothing when the variable is unset.
 *
 * `cases.tsv` columns: module file, function name, `--input` value, expected output values.
 */
class ElementwiseCoverageIreeDumpTest {

    // Negative, zero, positive and fractional values, so both sides of every branch are hit.
    private val signed = floatArrayOf(-2.0f, -0.5f, 0.0f, 0.25f, 0.5f, 1.0f, 3.0f, -7.5f)
    private val positive = floatArrayOf(0.125f, 0.5f, 1.0f, 2.0f, 3.0f, 10.0f, 100.0f, 1000.0f)

    @Test
    fun dump_elementwise_coverage_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        val cases = listOf(
            case("elu", signed) { ops, x -> ops.elu(x, alpha = 0.5f) },
            case("leakyRelu", signed) { ops, x -> ops.leakyRelu(x, negativeSlope = 0.25f) },
            case("logSoftmax", signed) { ops, x -> ops.logSoftmax(x, dim = 1) },
            case("logSoftmax_dim0", signed) { ops, x -> ops.logSoftmax(x, dim = 0) },
            case("log2", positive) { ops, x -> ops.log2(x) },
            case("log10", positive) { ops, x -> ops.log10(x) },
            case("lt", signed) { ops, x -> ops.lt(x, 0.5f) },
            case("ge", signed) { ops, x -> ops.ge(x, 0.5f) },
            case("powScalar_int", signed) { ops, x -> ops.powScalar(x, 3) },
            case("powScalar_frac", positive) { ops, x -> ops.powScalar(x, 0.5) },
        )
        File(dir, "cases.tsv").writeText(
            cases.joinToString("\n", postfix = "\n") { c ->
                File(dir, "${c.name}.mlir").writeText(c.mlir)
                listOf("${c.name}.mlir", c.name, "2x4xf32=${c.input.joinToString(",")}", c.expected.joinToString(","))
                    .joinToString("\t")
            }
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (${cases.size} modules)")
    }

    private class Case(val name: String, val mlir: String, val input: FloatArray, val expected: FloatArray)

    private fun case(
        name: String,
        values: FloatArray,
        body: (TensorOps, Tensor<FP32, Float>) -> Tensor<FP32, Float>
    ): Case {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val x = ctx.fromFloatArray<FP32, Float>(shape = Shape(2, 4), dtype = FP32::class, data = values)
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, result) = ctx.record { body(ctx.ops, x) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(xRefId))
        val mlir = StableHloConverterFactory.createExtended().convert(graph, name).content
        val out = result!!
        val expected = FloatArray(8) { out.data[it / 4, it % 4] }
        return Case(name, mlir, values, expected)
    }
}
