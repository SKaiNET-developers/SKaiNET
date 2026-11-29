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

private typealias F = Tensor<FP32, Float>

/**
 * Writes one StableHLO module per convolution case of #1398 / #1399 to `HLO_IREE_DUMP_DIR`, plus
 * `cases.tsv` with the input and the CPU backend's result, so the modules can be compiled and
 * run with IREE and compared numerically. Weight and bias are constants in the module; only the
 * input is a function argument. Does nothing when the variable is unset.
 *
 * `cases.tsv` columns: module file, function name, `--input` value, expected output values.
 */
class ConvCoverageIreeDumpTest {

    @Test
    fun dump_conv_coverage_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        val cases = listOf(
            case("conv3d", Shape(1, 2, 3, 4, 4), Shape(3, 2, 2, 2, 2), bias = true) { ops, x, w, b ->
                ops.conv3d(x, w, b)
            },
            case("conv3d_window", Shape(1, 2, 4, 5, 6), Shape(2, 2, 2, 3, 2), bias = true) { ops, x, w, b ->
                ops.conv3d(x, w, b, stride = Triple(1, 2, 3), padding = Triple(1, 0, 2), dilation = Triple(2, 1, 1))
            },
            case("conv3d_groups", Shape(2, 4, 3, 3, 3), Shape(4, 2, 2, 2, 2), bias = false) { ops, x, w, _ ->
                ops.conv3d(x, w, null, groups = 2)
            },
            case("convTranspose1d", Shape(1, 2, 5), Shape(2, 3, 3), bias = true) { ops, x, w, b ->
                ops.convTranspose1d(x, w, b)
            },
            case("convTranspose1d_stride", Shape(2, 2, 5), Shape(2, 3, 3), bias = true) { ops, x, w, b ->
                ops.convTranspose1d(x, w, b, stride = 2, padding = 1, outputPadding = 1)
            },
            case("convTranspose1d_dilation", Shape(1, 3, 4), Shape(3, 2, 4), bias = false) { ops, x, w, _ ->
                ops.convTranspose1d(x, w, null, stride = 3, padding = 2, outputPadding = 2, dilation = 2)
            },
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

    // Distinct, sign-alternating values, so a swapped axis, a missed flip or a wrong pad shows up.
    private fun values(n: Int, seed: Int): FloatArray =
        FloatArray(n) { ((it * 7 + seed * 3) % 11 - 5) * 0.25f + (it % 3) * 0.125f }

    private fun case(
        name: String,
        inputShape: Shape,
        weightShape: Shape,
        bias: Boolean,
        body: (TensorOps, F, F, F?) -> F
    ): Case {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val inputValues = values(inputShape.volume, 1)
        val x = ctx.fromFloatArray<FP32, Float>(inputShape, FP32::class, inputValues)
        val w = ctx.fromFloatArray<FP32, Float>(weightShape, FP32::class, values(weightShape.volume, 2))
        // conv3d bias is [C_out] = weight dim 0; convTranspose1d bias is [C_out] = weight dim 1.
        val biasSize = if (weightShape.rank == 5) weightShape[0] else weightShape[1]
        val b = if (bias) ctx.fromFloatArray<FP32, Float>(Shape(biasSize), FP32::class, values(biasSize, 3)) else null
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, result) = ctx.record { body(ctx.ops, x, w, b) }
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
        val input = "${inputShape.dimensions.joinToString("x")}xf32=${inputValues.joinToString(",")}"
        return Case(name, mlir, input, expected)
    }
}
