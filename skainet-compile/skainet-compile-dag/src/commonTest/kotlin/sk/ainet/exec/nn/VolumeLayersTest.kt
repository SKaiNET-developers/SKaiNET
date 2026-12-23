package sk.ainet.exec.nn

import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.nn.AvgPool3d
import sk.ainet.lang.nn.GlobalAvgPool3d
import sk.ainet.lang.nn.GlobalMaxPool3d
import sk.ainet.lang.nn.MaxPool3d
import sk.ainet.lang.nn.TransposedConv3d
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.layers.RepeatVector
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.avgPool3d
import sk.ainet.lang.tensor.convTranspose3d
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.globalAvgPool3d
import sk.ainet.lang.tensor.globalMaxPool3d
import sk.ainet.lang.tensor.maxPool3d
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import sk.ainet.lang.graph.forTraining
import sk.ainet.context.CpuExecutionContext

/**
 * 3D pooling, the 3D transposed convolution and RepeatVector on the CPU backend. Each is composed
 * from other operations, so the values are compared with a direct computation written here as plain
 * loops, and the gradients with finite differences.
 */
class VolumeLayersTest {

    private val ctx = run {
        val dataFactory = DenseTensorDataFactory()
        CpuExecutionContext(tensorDataFactory = dataFactory).forTraining()
    }

    // For sums of a few dozen FP32 products of values below 1.
    private val tolerance = 1e-4f

    private fun tensor(shape: Shape, values: FloatArray): Tensor<FP32, Float> = ctx.fromFloatArray(shape, FP32::class, values)

    private fun random(shape: Shape, seed: Int): FloatArray = Random(seed).let { r -> FloatArray(shape.volume) { r.nextFloat() * 2f - 1f } }

    private fun assertClose(expected: FloatArray, actual: FloatArray, what: String, atol: Float = tolerance) {
        assertEquals(expected.size, actual.size, "$what: size")
        for (i in expected.indices) {
            assertTrue(abs(expected[i] - actual[i]) <= atol, "$what [$i]: expected ${expected[i]}, got ${actual[i]}")
        }
    }

    // ---- direct computations -------------------------------------------------------------------

    private class Pooled(val shape: Shape, val values: FloatArray)

    /** 3D pooling of `[N, C, D, H, W]` as six nested loops. */
    private fun pool3d(
        x: FloatArray, shape: Shape, kernel: Triple<Int, Int, Int>, stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>, max: Boolean, countIncludePad: Boolean = true,
    ): Pooled {
        val (n, c, d) = shape.dimensions
        val h = shape.dimensions[3]
        val w = shape.dimensions[4]
        val od = (d + 2 * padding.first - kernel.first) / stride.first + 1
        val oh = (h + 2 * padding.second - kernel.second) / stride.second + 1
        val ow = (w + 2 * padding.third - kernel.third) / stride.third + 1
        val out = FloatArray(n * c * od * oh * ow)
        var o = 0
        for (b in 0 until n) for (ch in 0 until c) for (zd in 0 until od) for (zh in 0 until oh) for (zw in 0 until ow) {
            var best = Float.NEGATIVE_INFINITY
            var sum = 0f
            var inside = 0
            for (kd in 0 until kernel.first) for (kh in 0 until kernel.second) for (kw in 0 until kernel.third) {
                val id = zd * stride.first - padding.first + kd
                val ih = zh * stride.second - padding.second + kh
                val iw = zw * stride.third - padding.third + kw
                if (id !in 0 until d || ih !in 0 until h || iw !in 0 until w) continue
                val v = x[(((b * c + ch) * d + id) * h + ih) * w + iw]
                best = maxOf(best, v)
                sum += v
                inside++
            }
            val divisor = if (countIncludePad) kernel.first * kernel.second * kernel.third else inside
            out[o++] = if (max) best else sum / divisor
        }
        return Pooled(Shape(n, c, od, oh, ow), out)
    }

    /** 3D transposed convolution as a scatter: every input value adds a scaled kernel to the output. */
    private fun convTranspose3d(
        x: FloatArray, shape: Shape, weight: FloatArray, weightShape: Shape, bias: FloatArray?,
        stride: Triple<Int, Int, Int>, padding: Triple<Int, Int, Int>, outputPadding: Triple<Int, Int, Int>,
        dilation: Triple<Int, Int, Int>, groups: Int,
    ): Pooled {
        val (n, cin, d) = shape.dimensions
        val h = shape.dimensions[3]
        val w = shape.dimensions[4]
        val outPerGroup = weightShape.dimensions[1]
        val (kD, kH, kW) = weightShape.dimensions.drop(2)
        val cout = outPerGroup * groups
        val inPerGroup = cin / groups
        val od = (d - 1) * stride.first - 2 * padding.first + dilation.first * (kD - 1) + outputPadding.first + 1
        val oh = (h - 1) * stride.second - 2 * padding.second + dilation.second * (kH - 1) + outputPadding.second + 1
        val ow = (w - 1) * stride.third - 2 * padding.third + dilation.third * (kW - 1) + outputPadding.third + 1
        val out = FloatArray(n * cout * od * oh * ow)
        for (b in 0 until n) for (ic in 0 until cin) {
            val group = ic / inPerGroup
            for (oc in 0 until outPerGroup) for (id in 0 until d) for (ih in 0 until h) for (iw in 0 until w) {
                val v = x[(((b * cin + ic) * d + id) * h + ih) * w + iw]
                for (kd in 0 until kD) for (kh in 0 until kH) for (kw in 0 until kW) {
                    val zd = id * stride.first - padding.first + kd * dilation.first
                    val zh = ih * stride.second - padding.second + kh * dilation.second
                    val zw = iw * stride.third - padding.third + kw * dilation.third
                    if (zd !in 0 until od || zh !in 0 until oh || zw !in 0 until ow) continue
                    val k = weight[(((ic * outPerGroup + oc) * kD + kd) * kH + kh) * kW + kw]
                    val channel = group * outPerGroup + oc
                    out[(((b * cout + channel) * od + zd) * oh + zh) * ow + zw] += v * k
                }
            }
        }
        if (bias != null) {
            val plane = od * oh * ow
            for (b in 0 until n) for (oc in 0 until cout) for (i in 0 until plane) out[(b * cout + oc) * plane + i] += bias[oc]
        }
        return Pooled(Shape(n, cout, od, oh, ow), out)
    }

    // ---- pooling -------------------------------------------------------------------------------

    private val volume = Shape(2, 3, 5, 6, 7)

    private class PoolCase(val kernel: Triple<Int, Int, Int>, val stride: Triple<Int, Int, Int>, val padding: Triple<Int, Int, Int>)

    private val poolCases = listOf(
        PoolCase(Triple(2, 2, 2), Triple(2, 2, 2), Triple(0, 0, 0)),
        PoolCase(Triple(2, 3, 2), Triple(1, 2, 3), Triple(0, 0, 0)),
        PoolCase(Triple(3, 3, 3), Triple(2, 2, 2), Triple(1, 1, 1)),
        PoolCase(Triple(1, 2, 4), Triple(1, 1, 2), Triple(0, 1, 2)),
    )

    @Test
    fun max_pooling_gives_the_maximum_of_every_window() {
        context(ctx) {
            val values = random(volume, seed = 1)
            for (case in poolCases) {
                val expected = pool3d(values, volume, case.kernel, case.stride, case.padding, max = true)
                val actual = tensor(volume, values).maxPool3d(case.kernel, case.stride, case.padding)
                assertEquals(expected.shape, actual.shape)
                assertClose(expected.values, actual.data.copyToFloatArray(), "maxPool3d ${case.kernel}")
            }
        }
    }

    @Test
    fun average_pooling_gives_the_mean_of_every_window_with_and_without_the_padding_counted() {
        context(ctx) {
            val values = random(volume, seed = 2)
            for (case in poolCases) for (countIncludePad in listOf(true, false)) {
                val expected = pool3d(values, volume, case.kernel, case.stride, case.padding, max = false, countIncludePad)
                val actual = tensor(volume, values).avgPool3d(case.kernel, case.stride, case.padding, countIncludePad)
                assertEquals(expected.shape, actual.shape)
                assertClose(expected.values, actual.data.copyToFloatArray(), "avgPool3d ${case.kernel} countIncludePad=$countIncludePad")
            }
        }
    }

    @Test
    fun global_pooling_reduces_a_volume_to_one_value_per_channel() {
        context(ctx) {
            val values = random(volume, seed = 3)
            val whole = Triple(5, 6, 7)
            val none = Triple(0, 0, 0)
            val mean = pool3d(values, volume, whole, whole, none, max = false).values
            val maximum = pool3d(values, volume, whole, whole, none, max = true).values
            val x = tensor(volume, values)
            assertEquals(Shape(2, 3), x.globalAvgPool3d().shape)
            assertEquals(Shape(2, 3, 1, 1, 1), x.globalMaxPool3d(keepDims = true).shape)
            assertClose(mean, x.globalAvgPool3d().data.copyToFloatArray(), "globalAvgPool3d")
            assertClose(maximum, x.globalMaxPool3d().data.copyToFloatArray(), "globalMaxPool3d")
        }
    }

    @Test
    fun the_modules_and_the_network_entries_give_the_values_of_the_functions() {
        context(ctx) {
            val values = random(volume, seed = 4)
            val x = tensor(volume, values)
            val kernel = Triple(2, 2, 2)
            assertContentEquals(
                x.maxPool3d(kernel).data.copyToFloatArray(),
                MaxPool3d<FP32, Float>(kernel).forward(x, ctx).data.copyToFloatArray(),
            )
            assertContentEquals(
                x.avgPool3d(kernel).data.copyToFloatArray(),
                AvgPool3d<FP32, Float>(kernel).forward(x, ctx).data.copyToFloatArray(),
            )
            assertContentEquals(
                x.globalAvgPool3d().data.copyToFloatArray(),
                GlobalAvgPool3d<FP32, Float>().forward(x, ctx).data.copyToFloatArray(),
            )
            assertContentEquals(
                x.globalMaxPool3d().data.copyToFloatArray(),
                GlobalMaxPool3d<FP32, Float>().forward(x, ctx).data.copyToFloatArray(),
            )
            // In a model: the pooled volume is flattened and a dense layer infers its input size.
            val model = sequential<FP32, Float>(ctx) {
                input(intArrayOf(3, 5, 6, 7))
                maxPool3d(kernel)
                avgPool3d(Triple(1, 1, 1))
                flatten()
                dense(4)
            }
            assertEquals(Shape(2, 4), model.forward(x, ctx).shape)
            val pooled = sequential<FP32, Float>(ctx) {
                input(intArrayOf(3, 5, 6, 7))
                globalAvgPool3d()
                dense(4)
            }
            assertEquals(Shape(2, 4), pooled.forward(x, ctx).shape)
        }
    }

    @Test
    fun pooling_refuses_an_input_that_is_not_a_batch_of_volumes() {
        context(ctx) {
            val image = tensor(Shape(1, 2, 4, 4), FloatArray(32))
            assertFailsWith<IllegalArgumentException> { image.maxPool3d(Triple(2, 2, 2)) }
            assertFailsWith<IllegalArgumentException> { image.globalAvgPool3d() }
            assertFailsWith<IllegalArgumentException> { MaxPool3d<FP32, Float>(Triple(0, 2, 2)) }
        }
    }

    // ---- transposed convolution ----------------------------------------------------------------

    private class TransposedCase(
        val input: Shape, val weight: Shape,
        val stride: Triple<Int, Int, Int> = Triple(1, 1, 1), val padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
        val outputPadding: Triple<Int, Int, Int> = Triple(0, 0, 0), val dilation: Triple<Int, Int, Int> = Triple(1, 1, 1),
        val groups: Int = 1, val bias: Boolean = true,
    ) {
        val outChannels: Int get() = weight.dimensions[1] * groups
        override fun toString(): String = "input=$input weight=$weight stride=$stride padding=$padding outputPadding=$outputPadding dilation=$dilation groups=$groups"
    }

    private val transposedCases = listOf(
        TransposedCase(Shape(1, 2, 2, 3, 2), Shape(2, 3, 2, 2, 2)),
        TransposedCase(Shape(2, 2, 2, 3, 2), Shape(2, 3, 3, 2, 3), stride = Triple(2, 2, 2), bias = false),
        TransposedCase(Shape(1, 2, 3, 2, 3), Shape(2, 2, 3, 3, 3), stride = Triple(2, 1, 3), padding = Triple(1, 1, 1), outputPadding = Triple(1, 0, 2)),
        TransposedCase(Shape(1, 1, 3, 3, 3), Shape(1, 2, 2, 2, 2), dilation = Triple(2, 1, 2), padding = Triple(0, 1, 1)),
        TransposedCase(Shape(1, 4, 2, 2, 3), Shape(4, 3, 2, 2, 2), stride = Triple(2, 2, 1), groups = 2),
        // More padding than the kernel reaches: the equivalent convolution crops its input.
        TransposedCase(Shape(1, 1, 4, 4, 4), Shape(1, 1, 1, 2, 1), stride = Triple(2, 2, 2), padding = Triple(1, 0, 1)),
    )

    @Test
    fun the_transposed_convolution_adds_a_scaled_kernel_for_every_input_value() {
        context(ctx) {
            for ((i, case) in transposedCases.withIndex()) {
                val x = random(case.input, seed = 10 + i)
                val w = random(case.weight, seed = 20 + i)
                val b = if (case.bias) random(Shape(case.outChannels), seed = 30 + i) else null
                val expected = convTranspose3d(x, case.input, w, case.weight, b, case.stride, case.padding, case.outputPadding, case.dilation, case.groups)
                val actual = tensor(case.input, x).convTranspose3d(
                    weight = tensor(case.weight, w),
                    bias = b?.let { tensor(Shape(case.outChannels), it) },
                    stride = case.stride, padding = case.padding, outputPadding = case.outputPadding,
                    dilation = case.dilation, groups = case.groups,
                )
                assertEquals(expected.shape, actual.shape, "$case")
                assertClose(expected.values, actual.data.copyToFloatArray(), "$case")
            }
        }
    }

    @Test
    fun the_module_gives_the_values_of_the_function_and_knows_its_output_size() {
        context(ctx) {
            val case = transposedCases[2]
            val x = tensor(case.input, random(case.input, seed = 40))
            val w = tensor(case.weight, random(case.weight, seed = 41))
            val b = tensor(Shape(case.outChannels), random(Shape(case.outChannels), seed = 42))
            val layer = TransposedConv3d(
                inChannels = 2, outChannels = 2, kernelSize = Triple(3, 3, 3), stride = case.stride, padding = case.padding,
                outputPadding = case.outputPadding, initWeights = w, initBias = b,
            )
            val out = layer.forward(x, ctx)
            assertContentEquals(
                x.convTranspose3d(w, b, case.stride, case.padding, case.outputPadding).data.copyToFloatArray(),
                out.data.copyToFloatArray(),
            )
            val (d, h, width) = layer.outputSize(Triple(3, 2, 3))
            assertEquals(Shape(1, 2, d, h, width), out.shape)
            assertEquals(2, layer.params.size)
        }
    }

    @Test
    fun the_transposed_convolution_refuses_what_it_cannot_compute() {
        context(ctx) {
            val x = tensor(Shape(1, 2, 2, 2, 2), FloatArray(16))
            val w = tensor(Shape(2, 1, 2, 2, 2), FloatArray(16))
            assertFailsWith<IllegalArgumentException> { x.convTranspose3d(w, outputPadding = Triple(1, 0, 0)) }
            assertFailsWith<IllegalArgumentException> { x.convTranspose3d(tensor(Shape(3, 1, 2, 2, 2), FloatArray(24))) }
            assertFailsWith<IllegalArgumentException> { tensor(Shape(1, 2, 2, 2), FloatArray(8)).convTranspose3d(w) }
        }
    }

    // ---- gradients -----------------------------------------------------------------------------

    /**
     * Compares the gradient of `sum(f(x) * mask)` for [x] with finite differences of step [step].
     * [mask] makes every output count differently, so a gradient sent to the wrong place shows.
     */
    private fun assertGradient(
        what: String, shape: Shape, values: FloatArray, step: Float, atol: Float,
        f: (Tensor<FP32, Float>) -> Tensor<FP32, Float>,
    ) {
        var mask: Tensor<FP32, Float>? = null
        fun loss(x: Tensor<FP32, Float>): Tensor<FP32, Float> {
            val out = f(x)
            val weights = mask ?: tensor(out.shape, random(out.shape, seed = 99)).also { mask = it }
            return ctx.ops.sum(ctx.ops.multiply(out, weights))
        }
        val x = tensor(shape, values.copyOf()).withRequiresGrad()
        ctx.startRecording()
        val recorded = loss(x)
        ctx.stopRecording()
        ctx.backward(listOf(recorded), listOf(x))
        ctx.endStep()
        val gradient = x.grad!!.data.copyToFloatArray()
        val base = recorded.data.copyToFloatArray()[0]
        val expected = FloatArray(values.size) { i ->
            val moved = values.copyOf().also { it[i] += step }
            (loss(tensor(shape, moved)).data.copyToFloatArray()[0] - base) / step
        }
        assertClose(expected, gradient, "gradient of $what", atol)
    }

    @Test
    fun gradients_pass_through_average_pooling() {
        context(ctx) {
            // Linear in its input, so a finite difference is exact up to rounding.
            val shape = Shape(1, 2, 4, 4, 5)
            assertGradient("avgPool3d", shape, random(shape, seed = 50), step = 1f, atol = 1e-3f) {
                it.avgPool3d(Triple(2, 3, 2), Triple(2, 1, 2), Triple(1, 1, 0), countIncludePad = false)
            }
            assertGradient("globalAvgPool3d", shape, random(shape, seed = 51), step = 1f, atol = 1e-3f) { it.globalAvgPool3d() }
        }
    }

    @Test
    fun gradients_pass_through_max_pooling_to_the_maximum_of_every_window() {
        context(ctx) {
            // Distinct values, further apart than the step: the maximum of a window does not change place.
            val shape = Shape(1, 2, 4, 4, 4)
            val order = (0 until shape.volume).shuffled(Random(52))
            val values = FloatArray(shape.volume) { order[it].toFloat() }
            assertGradient("maxPool3d", shape, values, step = 0.25f, atol = 1e-2f) { it.maxPool3d(Triple(2, 2, 2), Triple(2, 1, 2), Triple(0, 1, 0)) }
            assertGradient("globalMaxPool3d", shape, values, step = 0.25f, atol = 1e-2f) { it.globalMaxPool3d() }
        }
    }

    @Test
    fun gradients_pass_through_the_transposed_convolution_to_the_input_and_the_weight() {
        context(ctx) {
            // Linear in the input and in the weight, so a finite difference is exact up to rounding.
            val case = transposedCases[2]
            val x = random(case.input, seed = 60)
            val w = random(case.weight, seed = 61)
            assertGradient("convTranspose3d for the input", case.input, x, step = 1f, atol = 1e-3f) {
                it.convTranspose3d(tensor(case.weight, w), null, case.stride, case.padding, case.outputPadding)
            }
            assertGradient("convTranspose3d for the weight", case.weight, w, step = 1f, atol = 1e-3f) {
                tensor(case.input, x).convTranspose3d(it, null, case.stride, case.padding, case.outputPadding)
            }
            val grouped = transposedCases[4]
            val gw = random(grouped.weight, seed = 62)
            val gx = random(grouped.input, seed = 63)
            assertGradient("grouped convTranspose3d for the weight", grouped.weight, gw, step = 1f, atol = 1e-3f) {
                tensor(grouped.input, gx).convTranspose3d(it, null, grouped.stride, groups = grouped.groups)
            }
        }
    }

    // ---- RepeatVector --------------------------------------------------------------------------

    @Test
    fun repeat_vector_makes_a_sequence_of_copies() {
        val x = tensor(Shape(2, 3), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))
        val out = RepeatVector<FP32, Float>(2).forward(x, ctx)
        assertEquals(Shape(2, 2, 3), out.shape)
        assertContentEquals(floatArrayOf(1f, 2f, 3f, 1f, 2f, 3f, 4f, 5f, 6f, 4f, 5f, 6f), out.data.copyToFloatArray())
        assertEquals(Shape(2, 1, 3), RepeatVector<FP32, Float>(1).forward(x, ctx).shape)
        assertFailsWith<IllegalArgumentException> { RepeatVector<FP32, Float>(0) }
        assertFailsWith<IllegalArgumentException> { RepeatVector<FP32, Float>(2).forward(tensor(Shape(6), FloatArray(6)), ctx) }
    }

    @Test
    fun repeat_vector_sums_the_gradients_of_its_copies() {
        val shape = Shape(2, 3)
        assertGradient("RepeatVector", shape, random(shape, seed = 70), step = 1f, atol = 1e-3f) {
            RepeatVector<FP32, Float>(4).forward(it, ctx)
        }
    }

    @Test
    fun repeat_vector_in_a_model_keeps_the_feature_size() {
        val model = sequential<FP32, Float>(ctx) {
            input(3)
            dense(5)
            repeatVector(4)
        }
        val out = model.forward(tensor(Shape(2, 3), FloatArray(6) { it.toFloat() }), ctx)
        assertEquals(Shape(2, 4, 5), out.shape)
    }
}
