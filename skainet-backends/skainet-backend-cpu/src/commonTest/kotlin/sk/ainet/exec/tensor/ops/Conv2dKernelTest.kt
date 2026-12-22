package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * The array kernel of `conv2d` (#1776) against the definition, summed in the order the kernel
 * states (input channel, kernel row, kernel column, the bias last): the results are equal to
 * the last bit.
 */
class Conv2dKernelTest {
    private val dataFactory = DenseTensorDataFactory()
    private val ops = DefaultCpuOps(dataFactory)

    private fun floats(shape: Shape, values: FloatArray): VoidOpsTensor<FP32, Float> =
        VoidOpsTensor(dataFactory.fromFloatArray<FP32, Float>(shape, FP32::class, values), FP32::class)

    /** Values without a pattern a wrong index could repeat, some of them negative. */
    private fun values(count: Int, seed: Int): FloatArray =
        FloatArray(count) { (((it + 1) * (seed * 2 + 7919)) % 257 - 128) / 64f }

    private class Form(
        val pictures: Int, val inChannels: Int, val inH: Int, val inW: Int, val outChannels: Int, val kernelH: Int, val kernelW: Int,
        val stride: Pair<Int, Int> = 1 to 1, val padding: Pair<Int, Int> = 0 to 0, val dilation: Pair<Int, Int> = 1 to 1,
        val groups: Int = 1, val biasRank: Int = 1,
    )

    private fun expected(f: Form, input: FloatArray, weight: FloatArray, bias: FloatArray?): Pair<Shape, FloatArray> {
        val outH = (f.inH + 2 * f.padding.first - f.dilation.first * (f.kernelH - 1) - 1) / f.stride.first + 1
        val outW = (f.inW + 2 * f.padding.second - f.dilation.second * (f.kernelW - 1) - 1) / f.stride.second + 1
        val perGroup = f.inChannels / f.groups
        val out = FloatArray(f.pictures * f.outChannels * outH * outW)
        var at = 0
        for (b in 0 until f.pictures) for (oc in 0 until f.outChannels) for (oh in 0 until outH) for (ow in 0 until outW) {
            var sum = 0f
            val first = (oc * f.groups / f.outChannels) * perGroup
            for (kc in 0 until perGroup) for (kh in 0 until f.kernelH) for (kw in 0 until f.kernelW) {
                val ih = oh * f.stride.first - f.padding.first + kh * f.dilation.first
                val iw = ow * f.stride.second - f.padding.second + kw * f.dilation.second
                if (ih in 0 until f.inH && iw in 0 until f.inW) {
                    sum += input[((b * f.inChannels + first + kc) * f.inH + ih) * f.inW + iw] *
                        weight[((oc * perGroup + kc) * f.kernelH + kh) * f.kernelW + kw]
                }
            }
            out[at++] = if (bias != null) sum + bias[oc] else sum
        }
        return Shape(f.pictures, f.outChannels, outH, outW) to out
    }

    private fun check(name: String, f: Form, withBias: Boolean = true) {
        val perGroup = f.inChannels / f.groups
        val input = values(f.pictures * f.inChannels * f.inH * f.inW, 1)
        val weight = values(f.outChannels * perGroup * f.kernelH * f.kernelW, 2)
        val bias = if (withBias) values(f.outChannels, 3) else null
        val biasShape = if (f.biasRank == 4) Shape(1, f.outChannels, 1, 1) else Shape(f.outChannels)
        val result = ops.conv2d(
            floats(Shape(f.pictures, f.inChannels, f.inH, f.inW), input),
            floats(Shape(f.outChannels, perGroup, f.kernelH, f.kernelW), weight),
            bias?.let { floats(biasShape, it) },
            f.stride, f.padding, f.dilation, f.groups,
        )
        val (shape, values) = expected(f, input, weight, bias)
        assertEquals(shape, result.shape, name)
        assertContentEquals(values, result.data.copyToFloatArray(), name)
    }

    @Test
    fun plain_and_padded_convolutions() {
        check("3x3", Form(2, 3, 6, 7, 4, 3, 3))
        check("3x3 padded", Form(2, 3, 6, 7, 4, 3, 3, padding = 1 to 1))
        check("3x3 without a bias", Form(1, 3, 6, 7, 4, 3, 3, padding = 1 to 1), withBias = false)
        check("1x1", Form(2, 5, 4, 4, 6, 1, 1))
        check("a kernel that is not square, padded on one axis", Form(1, 2, 5, 8, 3, 1, 5, padding = 0 to 2))
        check("a bias of four axes", Form(1, 2, 5, 5, 3, 3, 3, padding = 1 to 1, biasRank = 4))
    }

    @Test
    fun strides_and_dilations() {
        check("stride 2", Form(2, 3, 9, 8, 4, 3, 3, stride = 2 to 2, padding = 1 to 1))
        check("another stride on each axis", Form(1, 2, 9, 10, 3, 3, 3, stride = 3 to 2, padding = 1 to 0))
        check("dilation 2", Form(1, 2, 9, 9, 3, 3, 3, padding = 2 to 2, dilation = 2 to 2))
        check("stride and dilation", Form(1, 2, 11, 12, 2, 3, 2, stride = 2 to 3, padding = 2 to 1, dilation = 2 to 3))
    }

    @Test
    fun groups() {
        check("two groups", Form(2, 4, 6, 6, 6, 3, 3, padding = 1 to 1, groups = 2))
        check("depthwise", Form(1, 5, 7, 7, 5, 3, 3, stride = 2 to 2, padding = 1 to 1, groups = 5))
        check("depthwise with two outputs a channel", Form(1, 3, 5, 5, 6, 3, 3, padding = 1 to 1, groups = 3))
    }

    @Test
    fun padding_wider_than_the_kernel_reaches() {
        // Whole kernel rows and columns lie outside the map for the outer output positions.
        check("padding 3 for a 3x3 kernel", Form(1, 2, 3, 4, 2, 3, 3, padding = 3 to 3))
        check("a kernel larger than the map", Form(1, 1, 2, 2, 2, 5, 5, padding = 2 to 2))
        check("one output element", Form(1, 2, 3, 3, 2, 3, 3))
    }

    @Test
    fun a_parallel_schedule_gives_the_same_result() {
        // Enough work to be split over the output channels.
        val f = Form(1, 16, 32, 32, 24, 3, 3, padding = 1 to 1)
        val input = values(16 * 32 * 32, 1)
        val weight = values(24 * 16 * 9, 2)
        val bias = values(24, 3)
        val split = object : sk.ainet.context.schedule.Schedule {
            override val parallelism: Int get() = 4
            override val name: String get() = "four ranges, one after another"
            override fun forRange(n: Int, grain: Int, body: (start: Int, end: Int) -> Unit) {
                val step = (n + 3) / 4
                var start = 0
                while (start < n) {
                    body(start, minOf(n, start + step))
                    start += step
                }
            }
        }
        val result = DefaultCpuOps(dataFactory, split).conv2d(
            floats(Shape(1, 16, 32, 32), input), floats(Shape(24, 16, 3, 3), weight), floats(Shape(24), bias), 1 to 1, 1 to 1, 1 to 1, 1,
        )
        assertContentEquals(expected(f, input, weight, bias).second, result.data.copyToFloatArray())
    }

    @Test
    fun integers_keep_the_element_by_element_path() {
        val input = VoidOpsTensor(dataFactory.fromIntArray<Int32, Int>(Shape(1, 1, 3, 3), Int32::class, IntArray(9) { it + 1 }), Int32::class)
        val weight = VoidOpsTensor(dataFactory.fromIntArray<Int32, Int>(Shape(1, 1, 2, 2), Int32::class, intArrayOf(1, 0, 0, 1)), Int32::class)
        val result = ops.conv2d(input, weight, null, 1 to 1, 0 to 0, 1 to 1, 1)
        // x[i, j] + x[i + 1, j + 1]
        assertEquals(listOf(6, 8, 12, 14), (0 until 4).map { result.data.get(0, 0, it / 2, it % 2) })
    }
}
