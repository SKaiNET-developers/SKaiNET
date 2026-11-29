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
import sk.ainet.lang.types.Int32
import java.io.File
import kotlin.test.Test

/**
 * Writes one StableHLO module per shape op of #1395–#1397 to `HLO_IREE_DUMP_DIR`, plus
 * `cases.tsv` with the input and the CPU backend's result, so the modules can be compiled and
 * run with IREE and compared numerically. Does nothing when the variable is unset.
 *
 * Every case is dumped for FP32, FP16, BF16 and Int32. The ops only move values and fill zeros,
 * and the test values are exact in all four types, so the results must match exactly.
 *
 * `cases.tsv` columns: module file, function name, `--input` value, expected output values,
 * tolerance.
 */
class ShapeCoverageIreeDumpTest {

    @Test
    fun dump_shape_coverage_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        // Distinct non-zero values, so a misplaced element or a wrong zero shows up.
        val floats = { n: Int -> FloatArray(n) { (it + 1) * (if (it % 2 == 0) 1f else -0.5f) } }
        val ints = { n: Int -> IntArray(n) { (it + 1) * (if (it % 2 == 0) 1 else -2) } }
        val cases =
            variants<FP32, Float>("", "f32") { ctx, shape ->
                val v = floats(shape.volume)
                ctx.fromFloatArray<FP32, Float>(shape, FP32::class, v) to v.joinToString(",")
            } + variants<FP16, Float>("_fp16", "f16") { ctx, shape ->
                val v = floats(shape.volume)
                ctx.fromFloatArray<FP16, Float>(shape, FP16::class, v) to v.joinToString(",")
            } + variants<BF16, Float>("_bf16", "bf16") { ctx, shape ->
                val v = floats(shape.volume)
                ctx.fromFloatArray<BF16, Float>(shape, BF16::class, v) to v.joinToString(",")
            } + variants<Int32, Int>("_int32", "i32") { ctx, shape ->
                val v = ints(shape.volume)
                ctx.fromIntArray<Int32, Int>(shape, Int32::class, v) to v.joinToString(",")
            }
        File(dir, "cases.tsv").writeText(
            cases.joinToString("\n", postfix = "\n") { c ->
                File(dir, "${c.name}.mlir").writeText(c.mlir)
                listOf("${c.name}.mlir", c.name, c.input, c.expected.joinToString(","), "1e-6").joinToString("\t")
            }
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (${cases.size} modules)")
    }

    private fun <T : DType, V> variants(
        suffix: String,
        element: String,
        make: (DefaultGraphExecutionContext, Shape) -> Pair<Tensor<T, V>, String>
    ): List<Case> {
        fun one(name: String, shape: Shape, body: (TensorOps, Tensor<T, V>) -> Tensor<T, V>) =
            case(name + suffix, element, shape, make, body)
        return listOf(
            one("tril", Shape(2, 3, 4)) { ops, x -> ops.tril(x, k = 0) },
            one("tril_k1", Shape(3, 3)) { ops, x -> ops.tril(x, k = 1) },
            one("tril_kneg", Shape(4, 3)) { ops, x -> ops.tril(x, k = -1) },
            one("pad2d", Shape(1, 2, 2, 3)) { ops, x -> ops.pad2d(x, padLeft = 1, padRight = 2, padTop = 3, padBottom = 0) },
            one("unfold", Shape(2, 7)) { ops, x -> ops.unfold(x, dim = 1, size = 3, step = 2) },
            one("unfold_dim0", Shape(5, 2)) { ops, x -> ops.unfold(x, dim = 0, size = 2, step = 1) },
            one("unfold_mid", Shape(2, 6, 2)) { ops, x -> ops.unfold(x, dim = 1, size = 4, step = 2) },
            one("unfold_size1", Shape(2, 4)) { ops, x -> ops.unfold(x, dim = -1, size = 1, step = 3) },
        )
    }

    private class Case(val name: String, val mlir: String, val input: String, val expected: FloatArray)

    private fun <T : DType, V> case(
        name: String,
        element: String,
        shape: Shape,
        make: (DefaultGraphExecutionContext, Shape) -> Pair<Tensor<T, V>, String>,
        body: (TensorOps, Tensor<T, V>) -> Tensor<T, V>
    ): Case {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val (x, inputValues) = make(ctx, shape)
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
            (out.data.get(*idx) as Number).toFloat()
        }
        val input = "${shape.dimensions.joinToString("x")}x$element=$inputValues"
        return Case(name, mlir, input, expected)
    }
}
