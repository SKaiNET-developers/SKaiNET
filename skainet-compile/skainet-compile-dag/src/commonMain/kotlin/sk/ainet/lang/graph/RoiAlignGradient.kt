package sk.ainet.lang.graph

import kotlin.math.ceil

/**
 * The gradient of `roiAlign` for its feature map, over float arrays.
 *
 * The sample points are those of the forward kernel (`RoiAlignKernel` of the CPU backend, which
 * this module cannot call): the same region geometry, the same four neighbours and weights. The
 * gradient test compares the two through finite differences, so a change on one side only fails
 * there.
 *
 * Mode average: an output cell is the mean of its points, each a weighted sum of four neighbours,
 * so each neighbour takes `weight / points` of the cell's gradient. Mode max: the cell is the
 * largest weighted neighbour of any point, so that one neighbour takes `weight` of it.
 */
internal object RoiAlignGradient {

    /**
     * [upstream] holds `[regions, channels, outH, outW]`; the result `[pictureCount, channels,
     * height, width]`. [map] is read in mode max only, to find the neighbour that won.
     */
    fun run(
        upstream: FloatArray, map: FloatArray?, pictureCount: Int, channels: Int, height: Int, width: Int,
        rois: FloatArray, pictures: LongArray, outH: Int, outW: Int, samplingRatio: Int, scale: Float,
        aligned: Boolean,
    ): FloatArray {
        val cells = outH * outW
        val plane = height * width
        val grad = FloatArray(pictureCount * channels * plane)
        val offset = if (aligned) 0.5f else 0f
        var positions = IntArray(0)
        var weights = FloatArray(0)
        for (r in pictures.indices) {
            val startW = rois[r * 4] * scale - offset
            val startH = rois[r * 4 + 1] * scale - offset
            var roiW = rois[r * 4 + 2] * scale - offset - startW
            var roiH = rois[r * 4 + 3] * scale - offset - startH
            if (!aligned) {
                roiW = maxOf(roiW, 1f)
                roiH = maxOf(roiH, 1f)
            }
            val gridH = if (samplingRatio > 0) samplingRatio else maxOf(ceil(roiH / outH).toInt(), 0)
            val gridW = if (samplingRatio > 0) samplingRatio else maxOf(ceil(roiW / outW).toInt(), 0)
            val points = gridH * gridW
            if (points == 0) continue // the region read nothing
            if (positions.size < cells * points * 4) {
                positions = IntArray(cells * points * 4)
                weights = FloatArray(cells * points * 4)
            }
            fill(positions, weights, height, width, outH, outW, startH, startW, roiH / outH, roiW / outW, gridH, gridW)
            val base = pictures[r].toInt() * channels * plane
            val from = r * channels * cells
            for (c in 0 until channels) {
                if (map == null) spread(upstream, from + c * cells, positions, weights, cells, points, grad, base + c * plane)
                else toLargest(upstream, from + c * cells, map, positions, weights, cells, points, grad, base + c * plane)
            }
        }
        return grad
    }

    private fun spread(
        upstream: FloatArray, from: Int, positions: IntArray, weights: FloatArray, cells: Int, points: Int,
        grad: FloatArray, base: Int,
    ) {
        var p = 0
        for (cell in 0 until cells) {
            val share = upstream[from + cell] / points
            for (i in 0 until points * 4) {
                grad[base + positions[p]] += weights[p] * share
                p++
            }
        }
    }

    private fun toLargest(
        upstream: FloatArray, from: Int, map: FloatArray, positions: IntArray, weights: FloatArray, cells: Int,
        points: Int, grad: FloatArray, base: Int,
    ) {
        var p = 0
        for (cell in 0 until cells) {
            var best = p
            var bestValue = weights[p] * map[base + positions[p]]
            for (i in 1 until points * 4) {
                val value = weights[p + i] * map[base + positions[p + i]]
                if (value > bestValue) {
                    bestValue = value
                    best = p + i
                }
            }
            grad[base + positions[best]] += weights[best] * upstream[from + cell]
            p += points * 4
        }
    }

    /** The four neighbours and weights of every sample point of one region, cell by cell. */
    private fun fill(
        positions: IntArray, weights: FloatArray, height: Int, width: Int, outH: Int, outW: Int,
        startH: Float, startW: Float, binH: Float, binW: Float, gridH: Int, gridW: Int,
    ) {
        var p = 0
        for (ph in 0 until outH) {
            for (pw in 0 until outW) {
                for (iy in 0 until gridH) {
                    val yy = startH + ph * binH + (iy + 0.5f) * binH / gridH
                    for (ix in 0 until gridW) {
                        val xx = startW + pw * binW + (ix + 0.5f) * binW / gridW
                        if (yy < -1f || yy > height || xx < -1f || xx > width) {
                            // More than a pixel outside the map: the point read 0.
                            for (i in 0 until 4) {
                                positions[p + i] = 0
                                weights[p + i] = 0f
                            }
                            p += 4
                            continue
                        }
                        var y = maxOf(yy, 0f)
                        var x = maxOf(xx, 0f)
                        var yLow = y.toInt()
                        var xLow = x.toInt()
                        val yHigh: Int
                        val xHigh: Int
                        if (yLow >= height - 1) {
                            yLow = height - 1
                            yHigh = yLow
                            y = yLow.toFloat()
                        } else {
                            yHigh = yLow + 1
                        }
                        if (xLow >= width - 1) {
                            xLow = width - 1
                            xHigh = xLow
                            x = xLow.toFloat()
                        } else {
                            xHigh = xLow + 1
                        }
                        val ly = y - yLow
                        val lx = x - xLow
                        val hy = 1f - ly
                        val hx = 1f - lx
                        positions[p] = yLow * width + xLow
                        positions[p + 1] = yLow * width + xHigh
                        positions[p + 2] = yHigh * width + xLow
                        positions[p + 3] = yHigh * width + xHigh
                        weights[p] = hy * hx
                        weights[p + 1] = hy * lx
                        weights[p + 2] = ly * hx
                        weights[p + 3] = ly * lx
                        p += 4
                    }
                }
            }
        }
    }
}
