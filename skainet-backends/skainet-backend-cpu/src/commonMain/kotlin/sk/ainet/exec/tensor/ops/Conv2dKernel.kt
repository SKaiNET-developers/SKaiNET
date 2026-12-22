package sk.ainet.exec.tensor.ops

/**
 * `conv2d` over float arrays, for every platform without a kernel of its own (#1776).
 *
 * The loops run in the order output channel, input channel, kernel row, kernel column, output
 * row, and innermost along a row: one weight times a stretch of an input row, added to a
 * stretch of an output row. The padding decides where that stretch begins and ends, once for
 * each kernel position, so the innermost loop has no test and no index arithmetic but its two
 * running positions. Nothing is allocated, and an element is never boxed.
 *
 * An output element sums its terms in the order input channel, kernel row, kernel column and
 * takes the bias last: the order of the element-by-element kernel this replaces, so the results
 * are the same to the last bit.
 */
internal object Conv2dKernel {

    /**
     * Computes the output channels `[fromChannel, toChannel)` of every picture into [out], which
     * holds `[pictures, outChannels, outH, outW]` and is zero where this call writes. Ranges of
     * channels that do not overlap can run at the same time.
     */
    fun run(
        input: FloatArray, inputOff: Int, pictures: Int, inChannels: Int, inH: Int, inW: Int,
        weight: FloatArray, weightOff: Int, outChannels: Int, kernelH: Int, kernelW: Int,
        bias: FloatArray?, biasOff: Int,
        strideH: Int, strideW: Int, padH: Int, padW: Int, dilationH: Int, dilationW: Int, groups: Int,
        outH: Int, outW: Int, out: FloatArray, fromChannel: Int, toChannel: Int,
    ) {
        val perGroup = inChannels / groups
        val inPlane = inH * inW
        val outPlane = outH * outW
        for (picture in 0 until pictures) {
            val inPicture = inputOff + picture * inChannels * inPlane
            val outPicture = picture * outChannels * outPlane
            for (oc in fromChannel until toChannel) {
                val outBase = outPicture + oc * outPlane
                val firstIn = (oc * groups / outChannels) * perGroup
                val weightBase = weightOff + oc * perGroup * kernelH * kernelW
                for (kc in 0 until perGroup) {
                    val inBase = inPicture + (firstIn + kc) * inPlane
                    for (kh in 0 until kernelH) {
                        // The output rows whose input row for this kernel row is inside the map.
                        val shiftH = kh * dilationH - padH
                        val rowFrom = firstInside(shiftH, strideH)
                        val rowTo = minOf(outH, lastInside(shiftH, strideH, inH) + 1)
                        if (rowFrom >= rowTo) continue
                        for (kw in 0 until kernelW) {
                            val w = weight[weightBase + (kc * kernelH + kh) * kernelW + kw]
                            val shiftW = kw * dilationW - padW
                            val columnFrom = firstInside(shiftW, strideW)
                            val columnTo = minOf(outW, lastInside(shiftW, strideW, inW) + 1)
                            if (columnFrom >= columnTo) continue
                            for (oh in rowFrom until rowTo) {
                                var from = inBase + (oh * strideH + shiftH) * inW + columnFrom * strideW + shiftW
                                var to = outBase + oh * outW + columnFrom
                                val end = outBase + oh * outW + columnTo
                                if (strideW == 1) {
                                    while (to < end) {
                                        out[to] += w * input[from]
                                        to++
                                        from++
                                    }
                                } else {
                                    while (to < end) {
                                        out[to] += w * input[from]
                                        to++
                                        from += strideW
                                    }
                                }
                            }
                        }
                    }
                }
                if (bias != null) {
                    val b = bias[biasOff + oc]
                    for (i in outBase until outBase + outPlane) out[i] += b
                }
            }
        }
    }

    /** The first output position `o >= 0` with `o * stride + shift >= 0`. */
    private fun firstInside(shift: Int, stride: Int): Int = if (shift >= 0) 0 else (-shift + stride - 1) / stride

    /** The last output position `o` with `o * stride + shift < length`; below 0 when there is none. */
    private fun lastInside(shift: Int, stride: Int, length: Int): Int {
        val room = length - 1 - shift
        return if (room < 0) -1 else room / stride
    }
}
