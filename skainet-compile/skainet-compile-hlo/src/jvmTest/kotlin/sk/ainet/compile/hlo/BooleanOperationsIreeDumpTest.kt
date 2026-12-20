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
 * Writes one StableHLO module per comparison, logic operation and `where` (#1705) to
 * `HLO_IREE_DUMP_DIR`, plus `cases.tsv` with the inputs and the CPU backend's result, so the
 * modules can be compiled and run with IREE and compared. Does nothing when the variable is
 * unset.
 *
 * `cases.tsv` columns: module file, function name, the `--input` values separated by `;`,
 * expected output values, tolerance. A `Bool` result is expected as 1 and 0.
 *
 * Compile for IREE's `llvm-cpu` backend. Its VMVX interpreter answers `GE` with a NaN operand
 * with true, which is not what the module says (seen with IREE 3.x, December 2026).
 */
class BooleanOperationsIreeDumpTest {

    // Equal, smaller and larger pairs, both signs of zero, an infinity and NaN on either side.
    private val left = floatArrayOf(-2.0f, 0.5f, 0.0f, 3.0f, Float.NaN, 1.0f, Float.NEGATIVE_INFINITY, -7.5f)
    private val right = floatArrayOf(-2.0f, 0.25f, -0.0f, 4.0f, 1.0f, Float.NaN, -1.0f, -7.5f)

    @Test
    fun dump_boolean_operation_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        val scalar = floatArrayOf(0.5f)
        val cases = listOf(
            case("greater", right) { ops, a, b -> ops.greater(a, b) },
            case("greaterEqual", right) { ops, a, b -> ops.greaterEqual(a, b) },
            case("less", right) { ops, a, b -> ops.less(a, b) },
            case("lessEqual", right) { ops, a, b -> ops.lessEqual(a, b) },
            case("equal", right) { ops, a, b -> ops.equal(a, b) },
            case("notEqual", right) { ops, a, b -> ops.notEqual(a, b) },
            case("greater_scalar", scalar) { ops, a, b -> ops.greater(a, b) },
            case("logic", right) { ops, a, b ->
                val p = ops.greater(a, b)
                val q = ops.equal(a, b)
                ops.logicalXor(ops.logicalOr(ops.logicalAnd(p, q), ops.logicalNot(p)), ops.lessEqual(a, b))
            },
            case("where", right) { ops, a, b -> ops.where(ops.greater(a, b), a, b) },
            // The branch that is not chosen holds minus infinity; the result holds no NaN from it.
            case("where_minus_infinity", floatArrayOf(Float.NEGATIVE_INFINITY)) { ops, a, b ->
                ops.where(ops.greater(a, ops.mulScalar(a, 0.5f)), a, b)
            },
        )
        File(dir, "cases.tsv").writeText(
            cases.joinToString("\n", postfix = "\n") { c ->
                File(dir, "${c.name}.mlir").writeText(c.mlir)
                listOf("${c.name}.mlir", c.name, c.inputs.joinToString(";"), c.expected.joinToString(","), "0.0").joinToString("\t")
            }
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (${cases.size} modules)")
    }

    private class Case(val name: String, val mlir: String, val inputs: List<String>, val expected: FloatArray)

    private fun case(
        name: String,
        second: FloatArray,
        body: (TensorOps, Tensor<FP32, Float>, Tensor<FP32, Float>) -> Tensor<*, *>,
    ): Case {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val secondShape = if (second.size == 1) Shape() else Shape(2, 4)
        val a = ctx.fromFloatArray<FP32, Float>(shape = Shape(2, 4), dtype = FP32::class, data = left)
        val b = ctx.fromFloatArray<FP32, Float>(shape = secondShape, dtype = FP32::class, data = second)
        val ids = listOf(a, b).map { ctx.session.refOf(it as Tensor<*, *>).id }.toSet()
        val (tape, result) = ctx.record { body(ctx.ops, a, b) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = ids)
        val mlir = StableHloConverterFactory.createExtended().convert(graph, name).content
        val inputs = listOf(
            "2x4xf32=${left.joinToString(",")}",
            if (second.size == 1) "f32=${second[0]}" else "2x4xf32=${second.joinToString(",")}",
        )
        return Case(name, mlir, inputs, result!!.data.copyToFloatArray())
    }
}
