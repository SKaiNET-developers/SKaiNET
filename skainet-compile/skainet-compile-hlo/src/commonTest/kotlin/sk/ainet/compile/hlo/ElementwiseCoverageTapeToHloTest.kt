package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertFalse

/**
 * Tape-records each elementwise op of #1390–#1394 and exports it, so the name and the
 * parameter types the tracer really writes are the ones the converters accept. A converter that
 * registers a lowercase-only name would pass a hand-built graph test and still fail here.
 */
class ElementwiseCoverageTapeToHloTest {

    @Test
    fun traced_elu_exports() {
        val content = export("elu") { ops, x -> ops.elu(x, alpha = 0.5f) }
        assertContains(content, "stablehlo.exponential_minus_one")
        assertContains(content, "stablehlo.constant dense<0.5> : tensor<2x4xf32>")
        assertContains(content, "stablehlo.select")
    }

    @Test
    fun traced_leakyRelu_exports() {
        val content = export("leakyRelu") { ops, x -> ops.leakyRelu(x, negativeSlope = 0.25f) }
        assertContains(content, "stablehlo.constant dense<0.25> : tensor<2x4xf32>")
        assertContains(content, "stablehlo.compare GT")
        assertContains(content, "stablehlo.select")
    }

    @Test
    fun traced_logSoftmax_exports() {
        val content = export("logSoftmax") { ops, x -> ops.logSoftmax(x, dim = 1) }
        assertContains(content, "applies stablehlo.maximum across dimensions = [1]")
        assertContains(content, "stablehlo.log ")
        // log(n) + log1p(others / n), see ActivationOperationsConverter (#1646).
        assertContains(content, "stablehlo.log_plus_one")
    }

    @Test
    fun traced_log2_and_log10_export() {
        val log2 = export("log2") { ops, x -> ops.log2(x) }
        assertContains(log2, "stablehlo.log ")
        assertContains(log2, "dense<0.6931471805599453>")

        val log10 = export("log10") { ops, x -> ops.log10(x) }
        assertContains(log10, "stablehlo.log ")
        assertContains(log10, "dense<2.302585092994046>")
    }

    @Test
    fun traced_lt_and_ge_export() {
        val lt = export("lt") { ops, x -> ops.lt(x, 0.5f) }
        assertContains(lt, "stablehlo.compare LT")
        assertContains(lt, "tensor<2x4xi1>, tensor<2x4xf32>")

        val ge = export("ge") { ops, x -> ops.ge(x, 0.5f) }
        assertContains(ge, "stablehlo.compare GE")
        assertContains(ge, "tensor<2x4xi1>, tensor<2x4xf32>")
    }

    @Test
    fun traced_powScalar_exports_for_integer_and_fractional_exponents() {
        val squared = export("powScalar_int") { ops, x -> ops.powScalar(x, 2) }
        assertContains(squared, "stablehlo.constant dense<2.0> : tensor<2x4xf32>")
        assertContains(squared, "stablehlo.power")

        val root = export("powScalar_frac") { ops, x -> ops.powScalar(x, 0.5) }
        assertContains(root, "stablehlo.constant dense<0.5> : tensor<2x4xf32>")
        assertContains(root, "stablehlo.power")
    }

    private fun export(
        name: String,
        body: (TensorOps, Tensor<FP32, Float>) -> Tensor<FP32, Float>
    ): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val x = ctx.fromFloatArray<FP32, Float>(shape = Shape(2, 4), dtype = FP32::class, data = FloatArray(2 * 4))
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id

        val (tape, _) = ctx.record { body(ctx.ops, x) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(xRefId))
        val content = StableHloConverterFactory.createExtended().convert(graph, name).content

        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Unsupported"), content)
        assertFalse(content.contains("tensor<?"), content)
        return content
    }
}
