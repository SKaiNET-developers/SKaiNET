package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.RoiAlignMode
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertFalse

/**
 * Tape-records `roiAlign` and exports it (#1751). The modules written here were compiled with
 * `iree-compile` 3.11 for `llvm-cpu` and run with `iree-run-module`; each gave the values of
 * a NumPy port of the CPU kernel for the same inputs, with regions that reach outside the map.
 */
class RoiAlignTapeToHloTest {

    @Test
    fun roiAlign_is_two_products_with_the_weights_of_each_axis() {
        val content = export("roi_align") { 2 to true }
        // The points of a cell in cells, two a cell: 0.25, 0.75, 1.25, ...
        assertContains(content, "stablehlo.constant dense<[[0.25, 0.75, 1.25, 1.75]]> : tensor<1x4xf32>")
        assertContains(content, "stablehlo.constant dense<[[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]]> : tensor<2x4xf32>")
        // The picture of a region is a factor of the row weights.
        assertContains(content, "stablehlo.iota dim = 1 : tensor<4x2xi64>")
        assertContains(
            content,
            "contracting_dims = [2, 3] x [0, 2] : (tensor<2x4x2x6xf32>, tensor<2x3x6x5xf32>) -> tensor<2x4x3x5xf32>",
        )
        assertContains(
            content,
            "batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<2x4x3x5xf32>, tensor<3x4x5xf32>) -> tensor<4x2x3x3xf32>",
        )
        assertContains(content, "dims = [0, 2, 1, 3] : (tensor<4x2x3x3xf32>) -> tensor<4x3x2x3xf32>")
        assertFalse(content.contains("stablehlo.gather"), content)
    }

    @Test
    fun roiAlign_of_the_older_form_keeps_a_region_one_pixel_wide_and_has_no_half_pixel() {
        val content = export("roi_align_older", scale = 0.5f) { 1 to false }
        assertContains(content, "stablehlo.maximum")
        assertContains(content, "stablehlo.constant dense<0.5> : tensor<4x1xf32>") // the scale
        assertFalse(content.contains("stablehlo.subtract %v1,"), content)
    }

    @Test
    fun roiAlign_in_the_mode_max_or_with_points_by_region_is_refused() {
        for ((mode, samples, word) in listOf(Triple(RoiAlignMode.MAX, 2, "mode max"), Triple(RoiAlignMode.AVERAGE, 0, "samplingRatio"))) {
            val failure = kotlin.runCatching { convert("refused", 1f, samples, true, mode) }
            val text = failure.exceptionOrNull()?.message ?: failure.getOrThrow()
            assertContains(text, word)
        }
    }

    private fun export(name: String, scale: Float = 1f, form: () -> Pair<Int, Boolean>): String {
        val (samples, aligned) = form()
        val content = convert(name, scale, samples, aligned, RoiAlignMode.AVERAGE)
        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Unsupported"), content)
        return content
    }

    private fun convert(name: String, scale: Float, samples: Int, aligned: Boolean, mode: RoiAlignMode): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val map = ctx.fromFloatArray<FP32, Float>(Shape(2, 3, 6, 5), FP32::class, FloatArray(180))
        val rois = ctx.fromFloatArray<FP32, Float>(Shape(4, 4), FP32::class, FloatArray(16))
        @Suppress("UNCHECKED_CAST")
        val pictures = ctx.fromLongArray(Shape(4), LongArray(4)) as Tensor<DType, *>
        val ids = setOf(ctx.session.refOf(map).id, ctx.session.refOf(rois).id, ctx.session.refOf(pictures).id)
        val (tape, _) = ctx.record { ctx.ops.roiAlign(map, rois, pictures, 2, 3, samples, scale, aligned, mode) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = ids)
        return StableHloConverterFactory.createExtended().convert(graph, name).content
    }
}
