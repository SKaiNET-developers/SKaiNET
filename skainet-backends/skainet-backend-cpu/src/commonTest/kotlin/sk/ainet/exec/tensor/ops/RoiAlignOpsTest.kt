package sk.ainet.exec.tensor.ops

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.RoiAlignMode
import sk.ainet.lang.tensor.roiAlign
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * `roiAlign`: values worked out by hand, results against a plain loop that interpolates one
 * point at a time, and what it refuses.
 */
class RoiAlignOpsTest {
    private val ctx = CpuExecutionContext()

    private fun floats(shape: Shape, vararg values: Float): Tensor<FP32, Float> = ctx.fromFloatArray(shape, FP32::class, values)
    private fun longs(vararg values: Long): Tensor<Int64, Long> = ctx.fromLongArray(Shape(values.size), values)

    /** A 4 by 4 map whose value is 10 * row + column, so an interpolated value can be read off. */
    private val ramp = floats(Shape(1, 1, 4, 4), *FloatArray(16) { (it / 4) * 10f + it % 4 })

    private fun assertClose(expected: FloatArray, actual: FloatArray, tolerance: Float = 1e-5f) {
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) {
            assertTrue(abs(expected[i] - actual[i]) <= tolerance, "element $i: expected ${expected[i]}, got ${actual[i]}")
        }
    }

    @Test
    fun a_region_is_read_at_the_centres_of_its_cells() {
        context(ctx) {
            // The region covers pixels 0..2 in both directions. Without the half pixel shift its
            // corners are the coordinates themselves: 2 by 2 cells of one pixel, one point each at
            // the centre of the cell: (0.5, 0.5), (0.5, 1.5), (1.5, 0.5), (1.5, 1.5).
            val rois = floats(Shape(1, 4), 0f, 0f, 2f, 2f)
            val plain = ramp.roiAlign(rois, longs(0), outputHeight = 2, outputWidth = 2, samplingRatio = 1, aligned = false)
            assertEquals(Shape(1, 1, 2, 2), plain.shape)
            assertClose(floatArrayOf(5.5f, 6.5f, 15.5f, 16.5f), plain.data.copyToFloatArray())
            // With the shift every point lies half a pixel further up and left: (0, 0), (0, 1), (1, 0), (1, 1).
            val aligned = ramp.roiAlign(rois, longs(0), outputHeight = 2, outputWidth = 2, samplingRatio = 1)
            assertClose(floatArrayOf(0f, 1f, 10f, 11f), aligned.data.copyToFloatArray())
            // The scale takes a region of a picture twice the size to the same place.
            val scaled = ramp.roiAlign(
                floats(Shape(1, 4), 0f, 0f, 4f, 4f), longs(0), outputHeight = 2, outputWidth = 2, samplingRatio = 1,
                spatialScale = 0.5f, aligned = false,
            )
            assertClose(plain.data.copyToFloatArray(), scaled.data.copyToFloatArray())
        }
    }

    @Test
    fun the_mean_of_more_points_and_the_largest_weighted_neighbour() {
        context(ctx) {
            // One cell over pixels 0..2 with 2 by 2 points at 0.5 and 1.5: the mean of 5.5, 6.5, 15.5, 16.5.
            val rois = floats(Shape(1, 4), 0f, 0f, 2f, 2f)
            val mean = ramp.roiAlign(rois, longs(0), samplingRatio = 2, aligned = false)
            assertClose(floatArrayOf(11f), mean.data.copyToFloatArray())
            // Mode max: each point lies between four pixels with a weight of 1/4 each; the largest
            // weighted neighbour of any point is 22 / 4, not the largest interpolated value 16.5.
            val max = ramp.roiAlign(rois, longs(0), samplingRatio = 2, aligned = false, mode = RoiAlignMode.MAX)
            assertClose(floatArrayOf(5.5f), max.data.copyToFloatArray())
            // The number of points follows the size of a cell when it is not given: a cell of 2 pixels
            // takes 2 points on an axis, the same as above.
            assertClose(floatArrayOf(11f), ramp.roiAlign(rois, longs(0), aligned = false).data.copyToFloatArray())
        }
    }

    @Test
    fun each_region_reads_its_own_picture_and_every_channel() {
        context(ctx) {
            val map = floats(Shape(2, 2, 2, 2), *FloatArray(16) { it.toFloat() })
            val rois = floats(Shape(3, 4), 0f, 0f, 1f, 1f, 0f, 0f, 1f, 1f, 0f, 0f, 1f, 1f)
            val batch = ctx.fromIntArray<Int32, Int>(Shape(3), Int32::class, intArrayOf(1, 0, 1))
            val result = map.roiAlign(rois, batch, samplingRatio = 1, aligned = false)
            assertEquals(Shape(3, 2, 1, 1), result.shape)
            // The centre of the four pixels of each channel: their mean.
            assertClose(floatArrayOf(9.5f, 13.5f, 1.5f, 5.5f, 9.5f, 13.5f), result.data.copyToFloatArray())
        }
    }

    @Test
    fun points_outside_the_map_count_as_zero_and_the_border_is_held() {
        context(ctx) {
            val ones = floats(Shape(1, 1, 3, 3), *FloatArray(9) { 1f })
            // Far outside: every point is more than a pixel away.
            val far = ones.roiAlign(floats(Shape(1, 4), -9f, -9f, -5f, -5f), longs(0), samplingRatio = 2, aligned = false)
            assertContentEquals(floatArrayOf(0f), far.data.copyToFloatArray())
            // Within a pixel of the border the border value is held, so a map of ones gives 1.
            val near = ones.roiAlign(floats(Shape(1, 4), -0.5f, -0.5f, 3.5f, 3.5f), longs(0), 2, 2, samplingRatio = 2)
            assertClose(floatArrayOf(1f, 1f, 1f, 1f), near.data.copyToFloatArray())
            // A region without a size has no points when their number follows the size: zeros.
            val empty = ones.roiAlign(floats(Shape(1, 4), 1f, 1f, 1f, 1f), longs(0), 2, 2)
            assertContentEquals(floatArrayOf(0f, 0f, 0f, 0f), empty.data.copyToFloatArray())
        }
    }

    @Test
    fun agrees_with_a_loop_that_interpolates_one_point_at_a_time() {
        context(ctx) {
            val random = Random(5)
            val pictures = 2
            val channels = 3
            val height = 9
            val width = 11
            val values = FloatArray(pictures * channels * height * width) { random.nextFloat() * 2 - 1 }
            val map = floats(Shape(pictures, channels, height, width), *values)
            val count = 12
            val rois = FloatArray(count * 4) { i ->
                when (i % 4) {
                    0 -> random.nextFloat() * 6 - 1
                    1 -> random.nextFloat() * 5 - 1
                    2 -> random.nextFloat() * 6 + 5
                    else -> random.nextFloat() * 5 + 4
                }
            }
            val batch = LongArray(count) { random.nextInt(pictures).toLong() }

            fun at(n: Int, c: Int, y: Float, x: Float): Float {
                if (y < -1f || y > height || x < -1f || x > width) return 0f
                val yy = maxOf(y, 0f).let { if (it.toInt() >= height - 1) (height - 1).toFloat() else it }
                val xx = maxOf(x, 0f).let { if (it.toInt() >= width - 1) (width - 1).toFloat() else it }
                val y0 = yy.toInt()
                val x0 = xx.toInt()
                val y1 = minOf(y0 + 1, height - 1)
                val x1 = minOf(x0 + 1, width - 1)
                val ly = yy - y0
                val lx = xx - x0
                fun v(row: Int, col: Int) = values[((n * channels + c) * height + row) * width + col]
                return (1 - ly) * (1 - lx) * v(y0, x0) + (1 - ly) * lx * v(y0, x1) + ly * (1 - lx) * v(y1, x0) + ly * lx * v(y1, x1)
            }

            for ((aligned, ratio) in listOf(true to 2, true to 0, false to 3, false to 0)) {
                val outH = 3
                val outW = 4
                val expected = FloatArray(count * channels * outH * outW)
                for (r in 0 until count) {
                    val shift = if (aligned) 0.5f else 0f
                    val x1 = rois[r * 4] - shift
                    val y1 = rois[r * 4 + 1] - shift
                    var w = rois[r * 4 + 2] - shift - x1
                    var h = rois[r * 4 + 3] - shift - y1
                    if (!aligned) { w = maxOf(w, 1f); h = maxOf(h, 1f) }
                    val gh = if (ratio > 0) ratio else ceil(h / outH).toInt()
                    val gw = if (ratio > 0) ratio else ceil(w / outW).toInt()
                    for (c in 0 until channels) for (ph in 0 until outH) for (pw in 0 until outW) {
                        var sum = 0f
                        for (iy in 0 until gh) for (ix in 0 until gw) {
                            sum += at(batch[r].toInt(), c, y1 + ph * h / outH + (iy + 0.5f) * h / outH / gh, x1 + pw * w / outW + (ix + 0.5f) * w / outW / gw)
                        }
                        expected[((r * channels + c) * outH + ph) * outW + pw] = sum / (gh * gw)
                    }
                }
                val result = map.roiAlign(floats(Shape(count, 4), *rois), longs(*batch), outH, outW, ratio, aligned = aligned)
                assertClose(expected, result.data.copyToFloatArray(), tolerance = 1e-4f)
            }
        }
    }

    @Test
    fun refuses_what_does_not_fit() {
        context(ctx) {
            val rois = floats(Shape(1, 4), 0f, 0f, 2f, 2f)
            assertFailsWith<IndexOutOfBoundsException> { ramp.roiAlign(rois, longs(1)) }
            assertFailsWith<IndexOutOfBoundsException> { ramp.roiAlign(rois, longs(-1)) }
            val map = assertFailsWith<IllegalArgumentException> { floats(Shape(4, 4), *FloatArray(16)).roiAlign(rois, longs(0)) }
            assertTrue("[pictures, channels, height, width]" in map.message!!, map.message)
            assertFailsWith<IllegalArgumentException> { ramp.roiAlign(floats(Shape(1, 3), 0f, 0f, 2f), longs(0)) }
            assertFailsWith<IllegalArgumentException> { ramp.roiAlign(rois, longs(0, 0)) }
            assertFailsWith<IllegalArgumentException> { ramp.roiAlign(rois, longs(0), outputHeight = 0) }
            val floatBatch = assertFailsWith<IllegalArgumentException> { ramp.roiAlign(rois, floats(Shape(1), 0f)) }
            assertTrue("Int64 or Int32" in floatBatch.message!!, floatBatch.message)
        }
    }
}
