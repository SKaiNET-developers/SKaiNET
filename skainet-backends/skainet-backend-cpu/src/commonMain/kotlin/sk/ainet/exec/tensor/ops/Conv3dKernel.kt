package sk.ainet.exec.tensor.ops

/**
 * `conv3d` over float arrays (#1776): [Conv2dKernel] with one more axis. The innermost loop is
 * one weight times a stretch of an input row, added to a stretch of an output row; the padding
 * of the three axes is settled by the loop bounds.
 *
 * An output element sums its terms in the order input channel, kernel depth, kernel row, kernel
 * column and takes the bias last, as the element-by-element kernel does, so the results are the
 * same to the last bit.
 */
internal object Conv3dKernel {

    /**
     * Computes the output channels `[fromChannel, toChannel)` of every sample into [out], which
     * holds `[samples, outChannels, outD, outH, outW]` and is zero where this call writes. Ranges
     * of channels that do not overlap can run at the same time.
     */
    fun run(
        input: FloatArray, inputOff: Int, samples: Int, inChannels: Int, inD: Int, inH: Int, inW: Int,
        weight: FloatArray, weightOff: Int, outChannels: Int, kernelD: Int, kernelH: Int, kernelW: Int,
        bias: FloatArray?, biasOff: Int,
        strideD: Int, strideH: Int, strideW: Int, padD: Int, padH: Int, padW: Int,
        dilationD: Int, dilationH: Int, dilationW: Int, groups: Int,
        outD: Int, outH: Int, outW: Int, out: FloatArray, fromChannel: Int, toChannel: Int,
    ) {
        val perGroup = inChannels / groups
        val inPlane = inH * inW
        val inVolume = inD * inPlane
        val outPlane = outH * outW
        val outVolume = outD * outPlane
        val kernelVolume = kernelD * kernelH * kernelW
        for (sample in 0 until samples) {
            val inSample = inputOff + sample * inChannels * inVolume
            val outSample = sample * outChannels * outVolume
            for (oc in fromChannel until toChannel) {
                val outBase = outSample + oc * outVolume
                val firstIn = (oc * groups / outChannels) * perGroup
                val weightBase = weightOff + oc * perGroup * kernelVolume
                for (kc in 0 until perGroup) {
                    val inBase = inSample + (firstIn + kc) * inVolume
                    for (kd in 0 until kernelD) {
                        val shiftD = kd * dilationD - padD
                        val depthFrom = firstInside(shiftD, strideD)
                        val depthTo = minOf(outD, lastInside(shiftD, strideD, inD) + 1)
                        if (depthFrom >= depthTo) continue
                        for (kh in 0 until kernelH) {
                            val shiftH = kh * dilationH - padH
                            val rowFrom = firstInside(shiftH, strideH)
                            val rowTo = minOf(outH, lastInside(shiftH, strideH, inH) + 1)
                            if (rowFrom >= rowTo) continue
                            for (kw in 0 until kernelW) {
                                val w = weight[weightBase + ((kc * kernelD + kd) * kernelH + kh) * kernelW + kw]
                                val shiftW = kw * dilationW - padW
                                val columnFrom = firstInside(shiftW, strideW)
                                val columnTo = minOf(outW, lastInside(shiftW, strideW, inW) + 1)
                                if (columnFrom >= columnTo) continue
                                for (od in depthFrom until depthTo) {
                                    val inSlice = inBase + (od * strideD + shiftD) * inPlane
                                    val outSlice = outBase + od * outPlane
                                    for (oh in rowFrom until rowTo) {
                                        var from = inSlice + (oh * strideH + shiftH) * inW + columnFrom * strideW + shiftW
                                        var to = outSlice + oh * outW + columnFrom
                                        val end = outSlice + oh * outW + columnTo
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
                }
                if (bias != null) {
                    val b = bias[biasOff + oc]
                    for (i in outBase until outBase + outVolume) out[i] += b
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
