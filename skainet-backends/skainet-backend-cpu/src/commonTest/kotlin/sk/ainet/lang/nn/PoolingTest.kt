package sk.ainet.lang.nn

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.nn.dsl.NeuralNetworkDsl
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.avgPool1d
import sk.ainet.lang.tensor.globalAvgPool2d
import sk.ainet.lang.tensor.globalMaxPool2d
import sk.ainet.lang.tensor.maxPool1d
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * Global pooling and 1D pooling against PyTorch: every case of ground truth suite TS-015
 * ([PoolingGroundTruth]), through the tensor function, the module and the network DSL. The
 * gradients of the suite are checked by the ground-truth harness, on the JVM.
 */
class PoolingTest {

    private val ctx = CpuExecutionContext()

    // The tolerance the suite states for a forward value.
    private val atol = 1e-5f

    private fun tensor(t: PoolingGroundTruth.Tensor): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*t.shape), FP32::class, t.data.copyOf())

    private fun assertMatches(case: PoolingGroundTruth.Case, actual: Tensor<FP32, Float>, via: String) {
        assertEquals(Shape(*case.result.shape), actual.shape, "${case.name} via $via: shape")
        val values = actual.data.copyToFloatArray()
        for (i in values.indices) {
            val expected = case.result.data[i]
            assertTrue(abs(expected - values[i]) <= atol, "${case.name} via $via [$i]: expected $expected, got ${values[i]}")
        }
    }

    private val PoolingGroundTruth.Case.keepDims: Boolean get() = int("keep_dims") == 1
    private val PoolingGroundTruth.Case.kernel: Int get() = int("kernel_size")!!
    private val PoolingGroundTruth.Case.stride: Int get() = int("stride") ?: kernel
    private val PoolingGroundTruth.Case.padding: Int get() = int("padding") ?: 0
    private val PoolingGroundTruth.Case.countIncludePad: Boolean get() = int("count_include_pad") != 0

    private fun function(case: PoolingGroundTruth.Case, x: Tensor<FP32, Float>): Tensor<FP32, Float> = context(ctx) {
            when (case.operation) {
                "global_avg_pool2d" -> x.globalAvgPool2d(case.keepDims)
                "global_max_pool2d" -> x.globalMaxPool2d(case.keepDims)
                "max_pool1d" -> x.maxPool1d(case.kernel, case.stride, case.padding)
                "avg_pool1d" -> x.avgPool1d(case.kernel, case.stride, case.padding, case.countIncludePad)
                else -> error("TS-015 has a case for '${case.operation}', which this test does not know")
            }
    }

    private fun module(case: PoolingGroundTruth.Case): Module<FP32, Float> = when (case.operation) {
        "global_avg_pool2d" -> GlobalAvgPool2d(case.keepDims)
        "global_max_pool2d" -> GlobalMaxPool2d(case.keepDims)
        "max_pool1d" -> MaxPool1d(case.kernel, case.stride, case.padding)
        "avg_pool1d" -> AvgPool1d(case.kernel, case.stride, case.padding, case.countIncludePad)
        else -> error("TS-015 has a case for '${case.operation}', which this test does not know")
    }

    private fun entry(case: PoolingGroundTruth.Case): NeuralNetworkDsl<FP32, Float>.() -> Unit = when (case.operation) {
        "global_avg_pool2d" -> ({ globalAvgPool2d(case.keepDims) })
        "global_max_pool2d" -> ({ globalMaxPool2d(case.keepDims) })
        "max_pool1d" -> ({ maxPool1d(case.kernel, case.stride, case.padding) })
        "avg_pool1d" -> ({ avgPool1d(case.kernel, case.stride, case.padding, case.countIncludePad) })
        else -> error("TS-015 has a case for '${case.operation}', which this test does not know")
    }

    @Test
    fun every_case_matches_through_the_tensor_function() {
        for (case in PoolingGroundTruth.cases) {
            assertMatches(case, function(case, tensor(case.inputs[0])), "function")
        }
    }

    @Test
    fun every_case_matches_through_the_module() {
        for (case in PoolingGroundTruth.cases) {
            assertMatches(case, module(case).forward(tensor(case.inputs[0]), ctx), "module")
        }
    }

    @Test
    fun every_case_matches_through_the_network_dsl() {
        for (case in PoolingGroundTruth.cases) {
            val perSample = case.inputs[0].shape.drop(1).toIntArray()
            val model = definition<FP32, Float> {
                network(ctx) {
                    input(perSample)
                    entry(case)()
                }
            }
            assertMatches(case, model.forward(tensor(case.inputs[0]), ctx), "DSL")
        }
    }

    @Test
    fun the_suite_covers_every_pooling() {
        assertEquals(
            setOf("global_avg_pool2d", "global_max_pool2d", "max_pool1d", "avg_pool1d"),
            PoolingGroundTruth.cases.map { it.operation }.toSet()
        )
        assertTrue(PoolingGroundTruth.cases.any { it.keepDims })
        assertTrue(PoolingGroundTruth.cases.any { !it.countIncludePad })
    }

    @Test
    fun a_dense_layer_after_global_pooling_takes_one_input_per_channel() {
        val case = PoolingGroundTruth.case("global_avg")
        val (_, channels, _, _) = case.inputs[0].shape.toList()
        val model = definition<FP32, Float> {
            network(ctx) {
                input(case.inputs[0].shape.drop(1).toIntArray())
                globalAvgPool2d()
                dense(4)
            }
        }
        val out = model.forward(tensor(case.inputs[0]), ctx)
        assertEquals(Shape(case.inputs[0].shape[0], 4), out.shape)
        val weight = model.trainableParameters().first { it.value.shape.rank == 2 }.value
        assertTrue(channels in weight.shape.dimensions.toList(), "dense weight ${weight.shape} for $channels channels")
    }

    @Test
    fun global_pooling_does_not_depend_on_the_size_of_the_map() {
        context(ctx) {
            val small = ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 1, 2), FP32::class, floatArrayOf(2f, 4f))
            val large = ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 2, 2), FP32::class, floatArrayOf(2f, 4f, 4f, 2f))
            assertEquals(Shape(1, 1), small.globalAvgPool2d().shape)
            assertEquals(small.globalAvgPool2d().data.copyToFloatArray().toList(), large.globalAvgPool2d().data.copyToFloatArray().toList())
            assertEquals(small.globalMaxPool2d().data.copyToFloatArray().toList(), large.globalMaxPool2d().data.copyToFloatArray().toList())
        }
    }

    @Test
    fun an_input_of_the_wrong_rank_is_rejected() {
        context(ctx) {
            val rank3 = ctx.fromFloatArray<FP32, Float>(Shape(1, 2, 3), FP32::class, FloatArray(6))
            val rank4 = ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 2, 3), FP32::class, FloatArray(6))
            assertFailsWith<IllegalArgumentException> { rank3.globalAvgPool2d() }
            assertFailsWith<IllegalArgumentException> { rank3.globalMaxPool2d() }
            assertFailsWith<IllegalArgumentException> { rank4.maxPool1d(2) }
            assertFailsWith<IllegalArgumentException> { rank4.avgPool1d(2) }
        }
    }

    @Test
    fun a_window_that_is_not_positive_is_rejected() {
        assertFailsWith<IllegalArgumentException> { MaxPool1d<FP32, Float>(kernelSize = 0) }
        assertFailsWith<IllegalArgumentException> { AvgPool1d<FP32, Float>(kernelSize = 2, stride = 0) }
        assertFailsWith<IllegalArgumentException> { AvgPool1d<FP32, Float>(kernelSize = 2, padding = -1) }
    }
}
