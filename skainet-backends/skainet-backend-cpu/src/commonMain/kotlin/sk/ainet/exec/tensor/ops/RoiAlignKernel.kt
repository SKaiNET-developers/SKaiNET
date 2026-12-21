package sk.ainet.exec.tensor.ops

import kotlin.math.ceil

/**
 * `roiAlign` over a float array. The sample points of a region are the same for every channel,
 * so their four neighbours and weights are worked out once a region and each channel is then
 * one pass over those tables.
 */
internal object RoiAlignKernel {

    /**
     * [map] holds `[pictures, channels, height, width]` from [mapOff] on; [rois] four floats a
     * region from [roiOff] on. The result is `[regions, channels, outH, outW]`.
     */
    fun run(
        map: FloatArray, mapOff: Int, channels: Int, height: Int, width: Int,
        rois: FloatArray, roiOff: Int, pictures: IntArray,
        outH: Int, outW: Int, samplingRatio: Int, scale: Float, aligned: Boolean, max: Boolean,
    ): FloatArray {
        val regions = pictures.size
        val cells = outH * outW
        val out = FloatArray(regions * channels * cells)
        val plane = height * width
        val offset = if (aligned) 0.5f else 0f
        // Tables that grow to the largest region: four positions and four weights a point.
        var positions = IntArray(0)
        var weights = FloatArray(0)
        for (r in 0 until regions) {
            val startW = rois[roiOff + r * 4] * scale - offset
            val startH = rois[roiOff + r * 4 + 1] * scale - offset
            val endW = rois[roiOff + r * 4 + 2] * scale - offset
            val endH = rois[roiOff + r * 4 + 3] * scale - offset
            var roiW = endW - startW
            var roiH = endH - startH
            if (!aligned) {
                // The older form: a region is at least one pixel wide and high.
                roiW = maxOf(roiW, 1f)
                roiH = maxOf(roiH, 1f)
            }
            val binH = roiH / outH
            val binW = roiW / outW
            val gridH = if (samplingRatio > 0) samplingRatio else maxOf(ceil(roiH / outH).toInt(), 0)
            val gridW = if (samplingRatio > 0) samplingRatio else maxOf(ceil(roiW / outW).toInt(), 0)
            val points = gridH * gridW
            val to = r * channels * cells
            if (points == 0) continue // no point to read: the region gives zeros
            if (positions.size < cells * points * 4) {
                positions = IntArray(cells * points * 4)
                weights = FloatArray(cells * points * 4)
            }
            fill(positions, weights, height, width, outH, outW, startH, startW, binH, binW, gridH, gridW)
            val base = mapOff + pictures[r] * channels * plane
            for (c in 0 until channels) {
                if (max) largest(map, base + c * plane, positions, weights, cells, points, out, to + c * cells)
                else mean(map, base + c * plane, positions, weights, cells, points, out, to + c * cells)
            }
        }
        return out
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
                            // More than a pixel outside the map: the point counts as 0.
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

    private fun mean(
        map: FloatArray, base: Int, positions: IntArray, weights: FloatArray, cells: Int, points: Int,
        out: FloatArray, to: Int,
    ) {
        var p = 0
        for (cell in 0 until cells) {
            var sum = 0f
            for (i in 0 until points) {
                sum += weights[p] * map[base + positions[p]] + weights[p + 1] * map[base + positions[p + 1]] +
                    weights[p + 2] * map[base + positions[p + 2]] + weights[p + 3] * map[base + positions[p + 3]]
                p += 4
            }
            out[to + cell] = sum / points
        }
    }

    /** The largest weighted neighbour of any point of a cell, as ONNX Runtime computes mode max. */
    private fun largest(
        map: FloatArray, base: Int, positions: IntArray, weights: FloatArray, cells: Int, points: Int,
        out: FloatArray, to: Int,
    ) {
        var p = 0
        for (cell in 0 until cells) {
            var best = 0f
            for (i in 0 until points) {
                val value = maxOf(
                    maxOf(weights[p] * map[base + positions[p]], weights[p + 1] * map[base + positions[p + 1]]),
                    maxOf(weights[p + 2] * map[base + positions[p + 2]], weights[p + 3] * map[base + positions[p + 3]]),
                )
                best = if (i == 0) value else maxOf(best, value)
                p += 4
            }
            out[to + cell] = best
        }
    }
}
