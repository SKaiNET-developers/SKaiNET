package sk.ainet.compile.hlo

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.FakeQuantMode
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.reflect.KClass
import kotlin.test.Test

/**
 * Writes one StableHLO module per `fakeQuantize` case (#1505) to `HLO_IREE_DUMP_DIR`, plus
 * `cases.tsv` with the input and the CPU backend's result, so the modules can be compiled and
 * run with IREE and compared numerically. Does nothing when the variable is unset.
 *
 * `cases.tsv` columns: module file, function name, `--input` value, expected output values,
 * tolerance (absolute up to magnitude 1, relative above). FP32 has to agree to rounding error.
 * FP16 and BF16 get one grid step: the CPU backend computes the grid in FP32 and rounds the
 * result once, IREE rounds after every operation, so a value next to a tie may land one code away.
 */
class FakeQuantizeIreeDumpTest {

    // Every case keeps |x| <= 2.5, so one grid step is at most 2.5 / 127 < 0.02.
    private val rows = floatArrayOf(0.3f, -1.1f, 0.7f, 2.5f, -0.02f, 0.011f, 0.004f, -0.0175f)
    private val withZeroRow = floatArrayOf(0f, 0f, 0f, 0f, 1f, -2f, 0.5f, 0.25f)
    private val cube = floatArrayOf(
        0.3f, -1.1f, 0.7f, 2.5f, 1f, 1f, 1f, 1f,
        -0.5f, 0.25f, -0.125f, 0.0625f, 0f, 0f, 0f, 0f,
    )
    // absmax 127 makes the scale exactly 1: the inputs are their own grid positions, ties included.
    private val ties = floatArrayOf(127f, 0.5f, 1.5f, -0.5f, -1.5f, 2.5f, -2.5f, 126.5f)

    @Test
    fun dump_fakeQuantize_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        val cases = variants(FP32::class, "", "f32", 1e-6f) +
            variants(FP16::class, "_fp16", "f16", 2e-2f) +
            variants(BF16::class, "_bf16", "bf16", 2e-2f)
        File(dir, "cases.tsv").writeText(
            cases.joinToString("\n", postfix = "\n") { c ->
                File(dir, "${c.name}.mlir").writeText(c.mlir)
                listOf("${c.name}.mlir", c.name, c.input, c.expected.joinToString(","), c.tolerance.toString()).joinToString("\t")
            }
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (${cases.size} modules)")
    }

    private fun <T : DType> variants(dtype: KClass<T>, suffix: String, element: String, tolerance: Float): List<Case> = listOf(
        case(dtype, "fakeQuantize$suffix", element, tolerance, Shape(2, 4), rows),
        case(dtype, "fakeQuantize_zero_row$suffix", element, tolerance, Shape(2, 4), withZeroRow),
        case(dtype, "fakeQuantize_vector$suffix", element, tolerance, Shape(8), rows),
        case(dtype, "fakeQuantize_rank3$suffix", element, tolerance, Shape(2, 2, 4), cube),
        case(dtype, "fakeQuantize_ties$suffix", element, tolerance, Shape(1, 8), ties),
    )

    private class Case(val name: String, val mlir: String, val input: String, val expected: FloatArray, val tolerance: Float)

    private fun <T : DType> case(
        dtype: KClass<T>, name: String, element: String, tolerance: Float, shape: Shape, values: FloatArray,
    ): Case {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val x = ctx.fromFloatArray<T, Float>(shape = shape, dtype = dtype, data = values)
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, result) = ctx.record { ctx.ops.fakeQuantize(x, FakeQuantMode.I8_ABSMAX) }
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
        return Case(name, mlir, "${dims.joinToString("x")}x$element=${values.joinToString(",")}", expected, tolerance)
    }
}
