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
 * Tape-records tril, pad2d and unfold (#1395–#1397) and exports them, so the name, the parameter
 * keys and the output shape the tracer really writes are the ones the converter accepts.
 */
class ShapeCoverageTapeToHloTest {

    @Test
    fun traced_tril_exports() {
        val content = export("tril", Shape(2, 3, 3)) { ops, x -> ops.tril(x, k = 1) }
        assertContains(content, "stablehlo.constant dense<1> : tensor<2x3x3xi32>")
        assertContains(content, "stablehlo.compare LE")
        assertContains(content, "tensor<2x3x3xi1>, tensor<2x3x3xf32>")
    }

    @Test
    fun traced_pad2d_exports() {
        val content = export("pad2d", Shape(1, 2, 3, 4)) { ops, x ->
            ops.pad2d(x, padLeft = 1, padRight = 2, padTop = 3, padBottom = 4)
        }
        assertContains(content, "low = [0, 0, 3, 1], high = [0, 0, 4, 2], interior = [0, 0, 0, 0]")
        assertContains(content, "(tensor<1x2x3x4xf32>, tensor<f32>) -> tensor<1x2x10x7xf32>")
        // The function result type must be the padded shape the tracer inferred.
        assertContains(content, "return %v1 : tensor<1x2x10x7xf32>")
    }

    @Test
    fun traced_unfold_exports() {
        val content = export("unfold", Shape(2, 7)) { ops, x -> ops.unfold(x, dim = 1, size = 3, step = 2) }
        assertContains(content, "stablehlo.slice %arg0 [0:2:1, 2:7:2] : (tensor<2x7xf32>) -> tensor<2x3xf32>")
        assertContains(content, "dim = 2")
        assertContains(content, "-> tensor<2x3x3xf32>")
    }

    private fun export(
        name: String,
        shape: Shape,
        body: (TensorOps, Tensor<FP32, Float>) -> Tensor<FP32, Float>
    ): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val x = ctx.fromFloatArray<FP32, Float>(shape = shape, dtype = FP32::class, data = FloatArray(shape.volume))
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
