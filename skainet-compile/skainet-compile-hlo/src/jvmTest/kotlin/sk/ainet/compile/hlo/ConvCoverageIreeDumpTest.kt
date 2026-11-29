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
import kotlin.reflect.KClass
import java.io.File
import kotlin.test.Test

/**
 * Writes one StableHLO module per convolution case of #1398 / #1399 to `HLO_IREE_DUMP_DIR`, plus
 * `cases.tsv` with the input and the CPU backend's result, so the modules can be compiled and
 * run with IREE and compared numerically. Weight and bias are constants in the module; only the
 * input is a function argument. Does nothing when the variable is unset.
 *
 * Every case is dumped for FP32 and again for FP16 and BF16, where the module convolves in the
 * narrow type from end to end.
 *
 * `cases.tsv` columns: module file, function name, `--input` value, expected output values,
 * tolerance (absolute up to magnitude 1, relative above). The narrow floats get a tolerance of a
 * few of their own rounding steps: the CPU backend accumulates in FP32 and rounds once, IREE
 * rounds after every operation.
 */
class ConvCoverageIreeDumpTest {

    @Test
    fun dump_conv_coverage_modules() {
        val dir = System.getenv("HLO_IREE_DUMP_DIR")?.let(::File) ?: return
        dir.mkdirs()
        val cases = variants(FP32::class, "", "f32", 1e-5f) +
            variants(FP16::class, "_fp16", "f16", 2e-3f) +
            variants(BF16::class, "_bf16", "bf16", 3e-2f)
        File(dir, "cases.tsv").writeText(
            cases.joinToString("\n", postfix = "\n") { c ->
                File(dir, "${c.name}.mlir").writeText(c.mlir)
                listOf("${c.name}.mlir", c.name, c.input, c.expected.joinToString(","), c.tolerance.toString())
                    .joinToString("\t")
            }
        )
        println("WROTE_IREE_DUMP ${dir.absolutePath} (${cases.size} modules)")
    }

    private fun <T : DType> variants(dtype: KClass<T>, suffix: String, element: String, tolerance: Float): List<Case> {
        fun one(
            name: String, inputShape: Shape, weightShape: Shape, bias: Boolean,
            body: (TensorOps, Tensor<T, Float>, Tensor<T, Float>, Tensor<T, Float>?) -> Tensor<T, Float>
        ) = case(dtype, name + suffix, element, tolerance, inputShape, weightShape, bias, body)
        return listOf(
            one("conv3d", Shape(1, 2, 3, 4, 4), Shape(3, 2, 2, 2, 2), bias = true) { ops, x, w, b ->
                ops.conv3d(x, w, b)
            },
            one("conv3d_window", Shape(1, 2, 4, 5, 6), Shape(2, 2, 2, 3, 2), bias = true) { ops, x, w, b ->
                ops.conv3d(x, w, b, stride = Triple(1, 2, 3), padding = Triple(1, 0, 2), dilation = Triple(2, 1, 1))
            },
            one("conv3d_groups", Shape(2, 4, 3, 3, 3), Shape(4, 2, 2, 2, 2), bias = false) { ops, x, w, _ ->
                ops.conv3d(x, w, null, groups = 2)
            },
            one("convTranspose1d", Shape(1, 2, 5), Shape(2, 3, 3), bias = true) { ops, x, w, b ->
                ops.convTranspose1d(x, w, b)
            },
            one("convTranspose1d_stride", Shape(2, 2, 5), Shape(2, 3, 3), bias = true) { ops, x, w, b ->
                ops.convTranspose1d(x, w, b, stride = 2, padding = 1, outputPadding = 1)
            },
            one("convTranspose1d_dilation", Shape(1, 3, 4), Shape(3, 2, 4), bias = false) { ops, x, w, _ ->
                ops.convTranspose1d(x, w, null, stride = 3, padding = 2, outputPadding = 2, dilation = 2)
            },
        )
    }

    private class Case(
        val name: String, val mlir: String, val input: String, val expected: FloatArray, val tolerance: Float,
    )

    // Distinct, sign-alternating values, so a swapped axis, a missed flip or a wrong pad shows up.
    private fun values(n: Int, seed: Int): FloatArray =
        FloatArray(n) { ((it * 7 + seed * 3) % 11 - 5) * 0.25f + (it % 3) * 0.125f }

    private fun <T : DType> case(
        dtype: KClass<T>,
        name: String,
        element: String,
        tolerance: Float,
        inputShape: Shape,
        weightShape: Shape,
        bias: Boolean,
        body: (TensorOps, Tensor<T, Float>, Tensor<T, Float>, Tensor<T, Float>?) -> Tensor<T, Float>
    ): Case {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = DirectCpuExecutionContext().ops)
        val inputValues = values(inputShape.volume, 1)
        val x = ctx.fromFloatArray<T, Float>(inputShape, dtype, inputValues)
        val w = ctx.fromFloatArray<T, Float>(weightShape, dtype, values(weightShape.volume, 2))
        // conv3d bias is [C_out] = weight dim 0; convTranspose1d bias is [C_out] = weight dim 1.
        val biasSize = if (weightShape.rank == 5) weightShape[0] else weightShape[1]
        val b = if (bias) ctx.fromFloatArray<T, Float>(Shape(biasSize), dtype, values(biasSize, 3)) else null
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
        val input = "${inputShape.dimensions.joinToString("x")}x$element=${inputValues.joinToString(",")}"
        return Case(name, mlir, input, expected, tolerance)
    }
}
