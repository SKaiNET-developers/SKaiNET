package sk.ainet.lang.nn

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.crop2d
import sk.ainet.lang.tensor.pad2d
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/**
 * Zero padding and cropping against PyTorch: every case of ground truth suite TS-017
 * ([PadCropGroundTruth]), through the tensor function, the module and the network DSL. The
 * values are copied, not computed, so they are compared exactly. The gradients of the suite
 * are checked by the ground-truth harness, on the JVM.
 */
class PadCropTest {

    private val ctx = CpuExecutionContext()

    private fun tensor(t: PadCropGroundTruth.Tensor): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*t.shape), FP32::class, t.data.copyOf())

    private fun assertMatches(case: PadCropGroundTruth.Case, actual: Tensor<FP32, Float>, via: String) {
        assertEquals(Shape(*case.result.shape), actual.shape, "${case.name} via $via: shape")
        assertEquals(case.result.data.toList(), actual.data.copyToFloatArray().toList(), "${case.name} via $via")
    }

    /** `[left, right, top, bottom]` */
    private fun sides(case: PadCropGroundTruth.Case): IntArray =
        case.ints[if (case.operation == "zero_pad2d") "pad" else "crop"]!!

    @Test
    fun every_case_matches_through_the_tensor_function() {
        context(ctx) {
            for (case in PadCropGroundTruth.cases) {
                val (l, r, t, b) = sides(case).toList()
                val x = tensor(case.inputs[0])
                assertMatches(case, if (case.operation == "zero_pad2d") x.pad2d(l, r, t, b) else x.crop2d(l, r, t, b), "function")
            }
        }
    }

    @Test
    fun every_case_matches_through_the_module() {
        for (case in PadCropGroundTruth.cases) {
            val (l, r, t, b) = sides(case).toList()
            val module: Module<FP32, Float> =
                if (case.operation == "zero_pad2d") ZeroPadding2d(l, r, t, b) else Cropping2d(l, r, t, b)
            assertMatches(case, module.forward(tensor(case.inputs[0]), ctx), "module")
        }
    }

    @Test
    fun every_case_matches_through_the_network_dsl() {
        for (case in PadCropGroundTruth.cases) {
            val (l, r, t, b) = sides(case).toList()
            val model = definition<FP32, Float> {
                network(ctx) {
                    input(case.inputs[0].shape.drop(1).toIntArray())
                    if (case.operation == "zero_pad2d") zeroPadding2d(l, r, t, b) else cropping2d(l, r, t, b)
                }
            }
            assertMatches(case, model.forward(tensor(case.inputs[0]), ctx), "DSL")
        }
    }

    @Test
    fun the_suite_covers_padding_and_cropping() {
        assertEquals(setOf("zero_pad2d", "crop2d"), PadCropGroundTruth.cases.map { it.operation }.toSet())
    }

    @Test
    fun cropping_undoes_padding() {
        context(ctx) {
            val case = PadCropGroundTruth.cases.first { it.operation == "zero_pad2d" }
            val x = tensor(case.inputs[0])
            val back = x.pad2d(1, 2, 3, 4).crop2d(1, 2, 3, 4)
            assertEquals(x.shape, back.shape)
            assertEquals(x.data.copyToFloatArray().toList(), back.data.copyToFloatArray().toList())
        }
    }

    @Test
    fun the_dsl_tracks_the_shape_for_the_layer_that_follows() {
        val model = definition<FP32, Float> {
            network(ctx) {
                input(intArrayOf(2, 4, 6))
                zeroPadding2d(1)          // (2, 6, 8)
                cropping2d(0, 3, 1, 0)    // (2, 5, 5)
                flatten()
                dense(3)                  // 50 inputs, inferred
            }
        }
        val x = ctx.fromFloatArray<FP32, Float>(Shape(1, 2, 4, 6), FP32::class, FloatArray(48) { it.toFloat() })
        assertEquals(Shape(1, 3), model.forward(x, ctx).shape)
    }

    @Test
    fun wrong_amounts_are_rejected() {
        context(ctx) {
            val x = ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 2, 3), FP32::class, FloatArray(6))
            assertFailsWith<IllegalArgumentException> { x.crop2d(1, 2, 0, 0) }      // nothing left of the width
            assertFailsWith<IllegalArgumentException> { x.crop2d(-1, 0, 0, 0) }
            assertFailsWith<IllegalArgumentException> { ZeroPadding2d<FP32, Float>(-1) }
            assertFailsWith<IllegalArgumentException> { Cropping2d<FP32, Float>(0, 0, 0, -1) }
            val rank3 = ctx.fromFloatArray<FP32, Float>(Shape(1, 2, 3), FP32::class, FloatArray(6))
            assertFailsWith<IllegalArgumentException> { rank3.crop2d(0, 0, 0, 0) }
        }
    }
}
