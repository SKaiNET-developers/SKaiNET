package sk.ainet.exec.tensor.ops

/**
 * `convTranspose2d` over float arrays (#1776), and `convTranspose1d` as a map of one row.
 *
 * Every input element is spread over the output through the kernel:
 * `out[oc, ih * stride - pad + kh * dilation, ...] += in[ic, ih, iw] * w[ic, oc, kh, kw]`. The
 * kernel rows and columns that land inside the output are found once for each input row and
 * column, so the innermost loop, along a kernel row, has no test. Nothing is allocated, and an
 * element is never boxed.
 *
 * An output element takes its terms in the order input channel, input row, input column, kernel
 * row, kernel column, and the bias last; an input element that is zero is passed over. Both are
 * as in the element-by-element kernel, so the results are the same to the last bit.
 */
internal object ConvTranspose2dKernel {

    /**
     * Computes the output channels `[fromChannel, toChannel)` of every picture into [out], which
     * holds `[pictures, outChannels, outH, outW]` and is zero where this call writes. The weights
     * are `[inChannels, outChannels / groups, kernelH, kernelW]`. Ranges of channels that do not
     * overlap can run at the same time.
     */
    fun run(
        input: FloatArray, inputOff: Int, pictures: Int, inChannels: Int, inH: Int, inW: Int,
        weight: FloatArray, weightOff: Int, outPerGroup: Int, kernelH: Int, kernelW: Int,
        bias: FloatArray?, biasOff: Int,
        strideH: Int, strideW: Int, padH: Int, padW: Int, dilationH: Int, dilationW: Int, groups: Int,
        outH: Int, outW: Int, out: FloatArray, fromChannel: Int, toChannel: Int,
    ) {
        val outChannels = outPerGroup * groups
        val inPerGroup = inChannels / groups
        val inPlane = inH * inW
        val outPlane = outH * outW
        val kernelPlane = kernelH * kernelW
        for (picture in 0 until pictures) {
            val inPicture = inputOff + picture * inChannels * inPlane
            val outPicture = picture * outChannels * outPlane
            for (outChannel in fromChannel until toChannel) {
                val outBase = outPicture + outChannel * outPlane
                val group = outChannel / outPerGroup
                val oc = outChannel - group * outPerGroup
                for (ic in 0 until inPerGroup) {
                    val inChannel = group * inPerGroup + ic
                    val inBase = inPicture + inChannel * inPlane
                    val weightBase = weightOff + (inChannel * outPerGroup + oc) * kernelPlane
                    for (ih in 0 until inH) {
                        val rowBase = ih * strideH - padH
                        val khFrom = firstInside(rowBase, dilationH)
                        val khTo = minOf(kernelH, lastInside(rowBase, dilationH, outH) + 1)
                        for (iw in 0 until inW) {
                            val value = input[inBase + ih * inW + iw]
                            if (value == 0f) continue
                            val columnBase = iw * strideW - padW
                            val kwFrom = firstInside(columnBase, dilationW)
                            val kwTo = minOf(kernelW, lastInside(columnBase, dilationW, outW) + 1)
                            if (kwFrom >= kwTo) continue
                            for (kh in khFrom until khTo) {
                                var to = outBase + (rowBase + kh * dilationH) * outW + columnBase + kwFrom * dilationW
                                var from = weightBase + kh * kernelW + kwFrom
                                val end = weightBase + kh * kernelW + kwTo
                                while (from < end) {
                                    out[to] += value * weight[from]
                                    from++
                                    to += dilationW
                                }
                            }
                        }
                    }
                }
                if (bias != null) {
                    val b = bias[biasOff + outChannel]
                    for (i in outBase until outBase + outPlane) out[i] += b
                }
            }
        }
    }

    /** The first kernel position `k >= 0` with `base + k * dilation >= 0`. */
    private fun firstInside(base: Int, dilation: Int): Int = if (base >= 0) 0 else (-base + dilation - 1) / dilation

    /** The last kernel position `k` with `base + k * dilation < length`; below 0 when there is none. */
    private fun lastInside(base: Int, dilation: Int, length: Int): Int {
        val room = length - 1 - base
        return if (room < 0) -1 else room / dilation
    }
}
