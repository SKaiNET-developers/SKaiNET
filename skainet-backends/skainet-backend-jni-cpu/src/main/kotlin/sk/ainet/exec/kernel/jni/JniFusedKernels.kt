package sk.ainet.exec.kernel.jni

import sk.ainet.backend.api.kernel.Fp32AttentionKernel
import sk.ainet.backend.api.kernel.Fp32ConvKernel
import sk.ainet.backend.api.kernel.Fp32GeluKernel
import sk.ainet.backend.api.kernel.Fp32NormKernel
import sk.ainet.backend.api.kernel.Fp32SoftmaxKernel

/*
 * The fused dense FP32 kernels of `f32_fused.c` and `f32_conv.c`, and GELU of `f32_ops.c`, on
 * Android (#1276): the C
 * routines the JVM binds through FFM and Kotlin/Native through cinterop, here through JNI. The
 * arrays are pinned and read in place, so a call copies nothing.
 *
 * The C kernels trust their arguments. Every range is checked here first, with the checks of
 * the Kotlin/Native bindings, so a wrong shape is an exception and not a write past an array.
 */

private fun requireRange(array: FloatArray, offset: Int, count: Long, what: String) {
    require(offset >= 0 && offset + count <= array.size) { "$what needs $count floats from $offset, array has ${array.size}" }
}

/** An array could not be pinned: the VM is out of memory for the copy it fell back to. */
private fun pinned(done: Boolean, what: String) {
    check(done) { "$what: an array could not be pinned" }
}

internal object JniFp32SoftmaxKernel : Fp32SoftmaxKernel {
    override fun softmaxRows(input: FloatArray, inputOffset: Int, out: FloatArray, outOffset: Int, rows: Int, cols: Int, log: Boolean) {
        require(rows >= 0 && cols >= 0) { "JniFp32SoftmaxKernel: rows and cols must be non-negative; got rows=$rows cols=$cols" }
        if (rows == 0 || cols == 0) return
        val n = rows.toLong() * cols
        requireRange(input, inputOffset, n, "JniFp32SoftmaxKernel: input")
        requireRange(out, outOffset, n, "JniFp32SoftmaxKernel: output")
        pinned(JniKernels.f32SoftmaxRows(input, inputOffset, out, outOffset, rows, cols, log), "JniFp32SoftmaxKernel")
    }
}

internal object JniFp32NormKernel : Fp32NormKernel {
    override fun layerNorm(
        input: FloatArray, inputOffset: Int,
        gamma: FloatArray?, beta: FloatArray?,
        out: FloatArray, outOffset: Int,
        rows: Int, cols: Int, eps: Float,
    ) {
        if (!checked(input, inputOffset, gamma, beta, out, outOffset, rows, cols)) return
        pinned(JniKernels.f32LayerNorm(input, inputOffset, gamma, beta, out, outOffset, rows, cols, eps), "JniFp32NormKernel")
    }

    override fun rmsNorm(
        input: FloatArray, inputOffset: Int,
        gamma: FloatArray?,
        out: FloatArray, outOffset: Int,
        rows: Int, cols: Int, eps: Float,
    ) {
        if (!checked(input, inputOffset, gamma, null, out, outOffset, rows, cols)) return
        pinned(JniKernels.f32RmsNorm(input, inputOffset, gamma, out, outOffset, rows, cols, eps), "JniFp32NormKernel")
    }

    /** Checks the arrays against [rows] x [cols]; `false` when there is nothing to compute. */
    private fun checked(
        input: FloatArray, inputOffset: Int, gamma: FloatArray?, beta: FloatArray?,
        out: FloatArray, outOffset: Int, rows: Int, cols: Int,
    ): Boolean {
        require(rows >= 0 && cols >= 0) { "JniFp32NormKernel: rows and cols must be non-negative; got rows=$rows cols=$cols" }
        if (rows == 0 || cols == 0) return false
        val n = rows.toLong() * cols
        requireRange(input, inputOffset, n, "JniFp32NormKernel: input")
        requireRange(out, outOffset, n, "JniFp32NormKernel: output")
        if (gamma != null) requireRange(gamma, 0, cols.toLong(), "JniFp32NormKernel: gamma")
        if (beta != null) requireRange(beta, 0, cols.toLong(), "JniFp32NormKernel: beta")
        return true
    }
}

internal object JniFp32AttentionKernel : Fp32AttentionKernel {
    override fun sdpa(
        query: FloatArray, key: FloatArray, value: FloatArray, out: FloatArray,
        batch: Int, heads: Int, kvHeads: Int,
        seqQ: Int, seqKV: Int, headDim: Int,
        scale: Float, causal: Boolean, window: Int, rightContext: Int,
        keyLengths: IntArray?,
        mask: FloatArray?, maskDims: IntArray?,
    ) {
        require(batch >= 0 && heads >= 0 && kvHeads >= 0 && seqQ >= 0 && seqKV >= 0 && headDim >= 0) {
            "JniFp32AttentionKernel: dimensions must be non-negative"
        }
        require(kvHeads > 0 && heads % kvHeads == 0) { "JniFp32AttentionKernel: heads ($heads) must be a multiple of kvHeads ($kvHeads)" }
        require(keyLengths == null || keyLengths.size == batch) { "JniFp32AttentionKernel: keyLengths has ${keyLengths?.size} rows, batch is $batch" }
        require((mask == null) == (maskDims == null) && (maskDims == null || maskDims.size == 4)) {
            "JniFp32AttentionKernel: mask and maskDims (4 dims) go together"
        }
        val outCount = batch.toLong() * heads * seqQ * headDim
        requireRange(out, 0, outCount, "JniFp32AttentionKernel: output")
        if (outCount == 0L) return
        val kvCount = batch.toLong() * kvHeads * seqKV * headDim
        requireRange(query, 0, outCount, "JniFp32AttentionKernel: query")
        requireRange(key, 0, kvCount, "JniFp32AttentionKernel: key")
        requireRange(value, 0, kvCount, "JniFp32AttentionKernel: value")
        val md = maskDims ?: intArrayOf(1, 1, 1, 1)
        require(md.all { it >= 0 }) { "JniFp32AttentionKernel: a mask dimension is negative" }
        if (mask != null) requireRange(mask, 0, md[0].toLong() * md[1] * md[2] * md[3], "JniFp32AttentionKernel: mask")
        pinned(
            JniKernels.f32Sdpa(
                query, key, value, out,
                batch, heads, kvHeads, seqQ, seqKV, headDim,
                scale, causal, window, rightContext,
                keyLengths, mask, md[0], md[1], md[2], md[3],
            ),
            "JniFp32AttentionKernel",
        )
    }
}

/** The scratch for the patches is allocated per call, as in the Kotlin/Native binding. */
internal object JniFp32ConvKernel : Fp32ConvKernel {
    override fun conv(
        input: FloatArray, inputOffset: Int,
        weight: FloatArray, weightOffset: Int,
        bias: FloatArray?,
        out: FloatArray, outOffset: Int,
        geometry: IntArray,
    ) {
        require(geometry.size == Fp32ConvKernel.GEOMETRY_INTS) {
            "JniFp32ConvKernel: the geometry has ${geometry.size} values, ${Fp32ConvKernel.GEOMETRY_INTS} are needed"
        }
        require(geometry.all { it >= 0 }) { "JniFp32ConvKernel: a value of the geometry is negative" }
        val n = geometry[0]; val cIn = geometry[1]; val cOut = geometry[2]; val groups = geometry[3]
        require(groups >= 1 && cIn % groups == 0 && cOut % groups == 0) {
            "JniFp32ConvKernel: groups ($groups) must divide cIn ($cIn) and cOut ($cOut)"
        }
        val inSize = geometry[4].toLong() * geometry[5] * geometry[6]
        val kernelSize = geometry[7].toLong() * geometry[8] * geometry[9]
        val patches = geometry[19].toLong() * geometry[20] * geometry[21]
        val colSize = (cIn / groups) * kernelSize
        val outCount = n.toLong() * cOut * patches
        if (outCount == 0L) return
        require(patches * colSize in 1..Int.MAX_VALUE) { "JniFp32ConvKernel: the patch scratch of ${patches * colSize} floats cannot be allocated" }
        requireRange(input, inputOffset, n.toLong() * cIn * inSize, "JniFp32ConvKernel: input")
        requireRange(weight, weightOffset, cOut.toLong() * colSize, "JniFp32ConvKernel: weight")
        requireRange(out, outOffset, outCount, "JniFp32ConvKernel: output")
        if (bias != null) requireRange(bias, 0, cOut.toLong(), "JniFp32ConvKernel: bias")
        val scratch = FloatArray((patches * colSize).toInt())
        pinned(JniKernels.f32Conv(input, inputOffset, weight, weightOffset, bias, out, outOffset, scratch, geometry), "JniFp32ConvKernel")
    }
}

internal object JniFp32GeluKernel : Fp32GeluKernel {
    override fun gelu(input: FloatArray, inputOffset: Int, out: FloatArray, outOffset: Int, count: Int, exact: Boolean) {
        require(count >= 0) { "JniFp32GeluKernel: count must be non-negative; got $count" }
        if (count == 0) return
        requireRange(input, inputOffset, count.toLong(), "JniFp32GeluKernel: input")
        requireRange(out, outOffset, count.toLong(), "JniFp32GeluKernel: output")
        pinned(JniKernels.f32Gelu(input, inputOffset, out, outOffset, count, exact), "JniFp32GeluKernel")
    }
}
