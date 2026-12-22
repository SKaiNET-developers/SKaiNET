package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32

/**
 * The array kernels of `conv1d`, `conv3d`, `convTranspose1d` and `convTranspose2d` (#1776) against
 * the definition, with the terms of an element taken in the order the kernels state: the results
 * are equal to the last bit. `conv2d` has [Conv2dKernelTest].
 */
class ConvKernelsTest {
    private val dataFactory = DenseTensorDataFactory()
    private val ops = DefaultCpuOps(dataFactory)

    /** Four ranges, one after another: what a parallel schedule hands out, without threads. */
    private val split = object : sk.ainet.context.schedule.Schedule {
        override val parallelism: Int get() = 4
        override val name: String get() = "four ranges"
        override fun forRange(n: Int, grain: Int, body: (start: Int, end: Int) -> Unit) {
            val step = (n + 3) / 4
            var start = 0
            while (start < n) {
                body(start, minOf(n, start + step))
                start += step
            }
        }
    }
    private val splitOps = DefaultCpuOps(dataFactory, split)

    private fun floats(shape: Shape, values: FloatArray): VoidOpsTensor<FP32, Float> =
        VoidOpsTensor(dataFactory.fromFloatArray<FP32, Float>(shape, FP32::class, values), FP32::class)

    /** Values without a pattern a wrong index could repeat, some negative, some zero. */
    private fun values(count: Int, seed: Int): FloatArray =
        FloatArray(count) { (((it + 1) * (seed * 2 + 7919)) % 257 - 128) / 64f }

    private fun outSize(size: Int, kernel: Int, stride: Int, pad: Int, dilation: Int) = (size + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1

    // ---- conv1d

    private fun conv1d(name: String, n: Int, cIn: Int, length: Int, cOut: Int, k: Int, stride: Int = 1, pad: Int = 0, dilation: Int = 1, groups: Int = 1, biasRank: Int = 1, on: DefaultCpuOps = ops) {
        val per = cIn / groups
        val x = values(n * cIn * length, 1); val w = values(cOut * per * k, 2); val b = values(cOut, 3)
        val outL = outSize(length, k, stride, pad, dilation)
        val expected = FloatArray(n * cOut * outL)
        var at = 0
        for (s in 0 until n) for (oc in 0 until cOut) for (ol in 0 until outL) {
            var sum = 0f
            val first = (oc * groups / cOut) * per
            for (kc in 0 until per) for (kl in 0 until k) {
                val il = ol * stride - pad + kl * dilation
                if (il in 0 until length) sum += x[(s * cIn + first + kc) * length + il] * w[(oc * per + kc) * k + kl]
            }
            expected[at++] = sum + b[oc]
        }
        val bias = floats(if (biasRank == 3) Shape(1, cOut, 1) else Shape(cOut), b)
        val result = on.conv1d(floats(Shape(n, cIn, length), x), floats(Shape(cOut, per, k), w), bias, stride, pad, dilation, groups)
        assertEquals(Shape(n, cOut, outL), result.shape, name)
        assertContentEquals(expected, result.data.copyToFloatArray(), name)
    }

    @Test
    fun conv1d_forms() {
        conv1d("plain", 2, 3, 11, 4, 3)
        conv1d("padded", 2, 3, 11, 4, 3, pad = 1)
        conv1d("stride and dilation", 1, 2, 17, 3, 3, stride = 2, pad = 2, dilation = 2)
        conv1d("groups", 1, 4, 9, 6, 3, pad = 1, groups = 2)
        conv1d("depthwise", 1, 5, 9, 5, 5, pad = 2, groups = 5)
        conv1d("padding wider than the kernel reaches", 1, 2, 3, 2, 3, pad = 4)
        conv1d("a bias of three axes", 1, 2, 9, 3, 3, pad = 1, biasRank = 3)
        conv1d("split over channels", 1, 32, 256, 24, 5, pad = 2, on = splitOps)
    }

    // ---- conv3d

    private fun conv3d(name: String, n: Int, cIn: Int, d: Int, h: Int, wd: Int, cOut: Int, k: Triple<Int, Int, Int>, stride: Triple<Int, Int, Int> = Triple(1, 1, 1), pad: Triple<Int, Int, Int> = Triple(0, 0, 0), dilation: Triple<Int, Int, Int> = Triple(1, 1, 1), groups: Int = 1, biasRank: Int = 1, on: DefaultCpuOps = ops) {
        val per = cIn / groups
        val (kD, kH, kW) = k
        val x = values(n * cIn * d * h * wd, 1); val w = values(cOut * per * kD * kH * kW, 2); val b = values(cOut, 3)
        val oD = outSize(d, kD, stride.first, pad.first, dilation.first)
        val oH = outSize(h, kH, stride.second, pad.second, dilation.second)
        val oW = outSize(wd, kW, stride.third, pad.third, dilation.third)
        val expected = FloatArray(n * cOut * oD * oH * oW)
        var at = 0
        for (s in 0 until n) for (oc in 0 until cOut) for (od in 0 until oD) for (oh in 0 until oH) for (ow in 0 until oW) {
            var sum = 0f
            val first = (oc * groups / cOut) * per
            for (kc in 0 until per) for (kd in 0 until kD) for (kh in 0 until kH) for (kw in 0 until kW) {
                val id = od * stride.first - pad.first + kd * dilation.first
                val ih = oh * stride.second - pad.second + kh * dilation.second
                val iw = ow * stride.third - pad.third + kw * dilation.third
                if (id in 0 until d && ih in 0 until h && iw in 0 until wd) {
                    sum += x[(((s * cIn + first + kc) * d + id) * h + ih) * wd + iw] * w[(((oc * per + kc) * kD + kd) * kH + kh) * kW + kw]
                }
            }
            expected[at++] = sum + b[oc]
        }
        val bias = floats(if (biasRank == 5) Shape(1, cOut, 1, 1, 1) else Shape(cOut), b)
        val result = on.conv3d(floats(Shape(n, cIn, d, h, wd), x), floats(Shape(cOut, per, kD, kH, kW), w), bias, stride, pad, dilation, groups)
        assertEquals(Shape(n, cOut, oD, oH, oW), result.shape, name)
        assertContentEquals(expected, result.data.copyToFloatArray(), name)
    }

    @Test
    fun conv3d_forms() {
        conv3d("plain", 2, 2, 4, 5, 6, 3, Triple(3, 3, 3))
        conv3d("padded", 1, 2, 4, 5, 6, 3, Triple(3, 3, 3), pad = Triple(1, 1, 1))
        conv3d("another stride on each axis", 1, 2, 7, 8, 9, 2, Triple(3, 2, 3), stride = Triple(2, 1, 3), pad = Triple(1, 0, 2))
        conv3d("dilation", 1, 2, 7, 7, 7, 2, Triple(2, 3, 2), pad = Triple(1, 2, 1), dilation = Triple(2, 2, 3))
        conv3d("groups", 1, 4, 4, 4, 4, 4, Triple(3, 3, 3), pad = Triple(1, 1, 1), groups = 2)
        conv3d("padding wider than the kernel reaches", 1, 1, 2, 2, 2, 2, Triple(3, 3, 3), pad = Triple(3, 3, 3))
        conv3d("a bias of five axes", 1, 2, 3, 4, 4, 2, Triple(1, 3, 3), biasRank = 5)
        conv3d("split over channels", 1, 8, 8, 12, 12, 12, Triple(3, 3, 3), pad = Triple(1, 1, 1), on = splitOps)
    }

    // ---- transposed

    private fun transposed2d(name: String, n: Int, cIn: Int, h: Int, wd: Int, outPer: Int, kH: Int, kW: Int, stride: Pair<Int, Int> = 1 to 1, pad: Pair<Int, Int> = 0 to 0, outPad: Pair<Int, Int> = 0 to 0, dilation: Pair<Int, Int> = 1 to 1, groups: Int = 1, biasRank: Int = 1, on: DefaultCpuOps = ops) {
        val cOut = outPer * groups
        val inPer = cIn / groups
        val x = values(n * cIn * h * wd, 1); val w = values(cIn * outPer * kH * kW, 2); val b = values(cOut, 3)
        val oH = (h - 1) * stride.first - 2 * pad.first + dilation.first * (kH - 1) + outPad.first + 1
        val oW = (wd - 1) * stride.second - 2 * pad.second + dilation.second * (kW - 1) + outPad.second + 1
        val expected = FloatArray(n * cOut * oH * oW)
        for (s in 0 until n) for (g in 0 until groups) for (ic in 0 until inPer) for (oc in 0 until outPer) {
            val inCh = g * inPer + ic; val outCh = g * outPer + oc
            for (ih in 0 until h) for (iw in 0 until wd) {
                val v = x[((s * cIn + inCh) * h + ih) * wd + iw]
                if (v == 0f) continue
                for (kh in 0 until kH) for (kw in 0 until kW) {
                    val oh = ih * stride.first - pad.first + kh * dilation.first
                    val ow = iw * stride.second - pad.second + kw * dilation.second
                    if (oh in 0 until oH && ow in 0 until oW) expected[((s * cOut + outCh) * oH + oh) * oW + ow] += v * w[((inCh * outPer + oc) * kH + kh) * kW + kw]
                }
            }
        }
        for (s in 0 until n) for (oc in 0 until cOut) for (i in 0 until oH * oW) expected[(s * cOut + oc) * oH * oW + i] += b[oc]
        val bias = floats(if (biasRank == 4) Shape(1, cOut, 1, 1) else Shape(cOut), b)
        val result = on.convTranspose2d(floats(Shape(n, cIn, h, wd), x), floats(Shape(cIn, outPer, kH, kW), w), bias, stride, pad, outPad, dilation, groups)
        assertEquals(Shape(n, cOut, oH, oW), result.shape, name)
        assertContentEquals(expected, result.data.copyToFloatArray(), name)
    }

    @Test
    fun convTranspose2d_forms() {
        transposed2d("plain", 2, 3, 4, 5, 2, 3, 3)
        transposed2d("stride 2", 1, 3, 4, 5, 2, 3, 3, stride = 2 to 2)
        transposed2d("stride, padding and output padding", 2, 2, 5, 4, 3, 3, 3, stride = 2 to 2, pad = 1 to 1, outPad = 1 to 1)
        transposed2d("dilation", 1, 2, 4, 4, 2, 3, 2, stride = 1 to 2, pad = 2 to 0, dilation = 2 to 3)
        transposed2d("groups", 1, 4, 4, 4, 3, 3, 3, stride = 2 to 2, pad = 1 to 1, groups = 2)
        transposed2d("padding that cuts whole kernel rows", 1, 1, 3, 3, 2, 3, 3, pad = 2 to 2)
        transposed2d("a bias of four axes", 1, 2, 3, 3, 2, 2, 2, stride = 2 to 2, biasRank = 4)
        transposed2d("split over channels", 1, 16, 16, 16, 24, 4, 4, stride = 2 to 2, pad = 1 to 1, on = splitOps)
    }

    private fun transposed1d(name: String, n: Int, cIn: Int, length: Int, outPer: Int, k: Int, stride: Int = 1, pad: Int = 0, outPad: Int = 0, dilation: Int = 1, groups: Int = 1, biasRank: Int = 1, on: DefaultCpuOps = ops) {
        val cOut = outPer * groups
        val inPer = cIn / groups
        val x = values(n * cIn * length, 1); val w = values(cIn * outPer * k, 2); val b = values(cOut, 3)
        val oL = (length - 1) * stride - 2 * pad + dilation * (k - 1) + outPad + 1
        val expected = FloatArray(n * cOut * oL)
        for (s in 0 until n) for (g in 0 until groups) for (ic in 0 until inPer) for (oc in 0 until outPer) {
            val inCh = g * inPer + ic; val outCh = g * outPer + oc
            for (il in 0 until length) {
                val v = x[(s * cIn + inCh) * length + il]
                if (v == 0f) continue
                for (kl in 0 until k) {
                    val ol = il * stride - pad + kl * dilation
                    if (ol in 0 until oL) expected[(s * cOut + outCh) * oL + ol] += v * w[(inCh * outPer + oc) * k + kl]
                }
            }
        }
        for (s in 0 until n) for (oc in 0 until cOut) for (i in 0 until oL) expected[(s * cOut + oc) * oL + i] += b[oc]
        val bias = floats(if (biasRank == 3) Shape(1, cOut, 1) else Shape(cOut), b)
        val result = on.convTranspose1d(floats(Shape(n, cIn, length), x), floats(Shape(cIn, outPer, k), w), bias, stride, pad, outPad, dilation, groups)
        assertEquals(Shape(n, cOut, oL), result.shape, name)
        assertContentEquals(expected, result.data.copyToFloatArray(), name)
    }

    @Test
    fun convTranspose1d_forms() {
        transposed1d("plain", 2, 3, 7, 2, 3)
        transposed1d("stride, padding and output padding", 2, 2, 7, 3, 4, stride = 2, pad = 1, outPad = 1)
        transposed1d("dilation", 1, 2, 6, 2, 3, stride = 2, pad = 2, dilation = 3)
        transposed1d("groups", 1, 4, 6, 3, 3, stride = 2, groups = 2)
        transposed1d("a bias of three axes", 1, 2, 5, 2, 2, stride = 2, biasRank = 3)
        transposed1d("split over channels", 1, 32, 128, 16, 4, stride = 2, pad = 1, on = splitOps)
    }
}
