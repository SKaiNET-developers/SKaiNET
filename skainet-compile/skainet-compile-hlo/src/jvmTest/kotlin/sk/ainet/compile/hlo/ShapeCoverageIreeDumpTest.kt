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
 * Writes one StableHLO module per shape op of #1395–#1397 to `HLO_IREE_DUMP_DIR`, plus
 * `cases.tsv` with the input and the CPU backend's result, so the modules can be compiled and
 * run with IREE and compared numerically. Does nothing when the variable is unset.
 *
 * `cases.tsv` columns: module file, function name, `--input` value, expected output values.
 */
class ShapeCoverageIreeDumpTest {

    @Test
    fun dump_shape_coverage_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        val cases = listOf(
            case("tril", Shape(2, 3, 4)) { ops, x -> ops.tril(x, k = 0) },
            case("tril_k1", Shape(3, 3)) { ops, x -> ops.tril(x, k = 1) },
            case("tril_kneg", Shape(4, 3)) { ops, x -> ops.tril(x, k = -1) },
            case("pad2d", Shape(1, 2, 2, 3)) { ops, x -> ops.pad2d(x, padLeft = 1, padRight = 2, padTop = 3, padBottom = 0) },
            case("unfold", Shape(2, 7)) { ops, x -> ops.unfold(x, dim = 1, size = 3, step = 2) },
            case("unfold_dim0", Shape(5, 2)) { ops, x -> ops.unfold(x, dim = 0, size = 2, step = 1) },
            case("unfold_mid", Shape(2, 6, 2)) { ops, x -> ops.unfold(x, dim = 1, size = 4, step = 2) },
            case("unfold_size1", Shape(2, 4)) { ops, x -> ops.unfold(x, dim = -1, size = 1, step = 3) },
        )
        File(dir, "cases.tsv").writeText(
            cases.joinToString("\n", postfix = "\n") { c ->
                File(dir, "${c.name}.mlir").writeText(c.mlir)
                listOf("${c.name}.mlir", c.name, c.input, c.expected.joinToString(",")).joinToString("\t")
            }
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (${cases.size} modules)")
    }

    private class Case(val name: String, val mlir: String, val input: String, val expected: FloatArray)

    private fun case(
        name: String,
        shape: Shape,
        body: (TensorOps, Tensor<FP32, Float>) -> Tensor<FP32, Float>
    ): Case {
        // Distinct non-zero values, so a misplaced element or a wrong zero shows up.
        val values = FloatArray(shape.volume) { (it + 1) * (if (it % 2 == 0) 1f else -0.5f) }
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val x = ctx.fromFloatArray<FP32, Float>(shape = shape, dtype = FP32::class, data = values)
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, result) = ctx.record { body(ctx.ops, x) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(xRefId))
        val mlir = StableHloConverterFactory.createExtended().convert(graph, name).content
        val out = result!!
        val dims = out.shape.dimensions
        val expected = FloatArray(out.shape.volume) { flat ->
            val idx = IntArray(dims.size)
            var rest = flat
            for (d in dims.indices.reversed()) { idx[d] = rest % dims[d]; rest /= dims[d] }
            out.data.get(*idx)
        }
        val input = "${shape.dimensions.joinToString("x")}xf32=${values.joinToString(",")}"
        return Case(name, mlir, input, expected)
    }
}
