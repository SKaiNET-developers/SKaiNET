package sk.ainet.exec.kernel

import kotlinx.cinterop.CPointer
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import sk.ainet.backend.api.kernel.Fp32AttentionKernel
import sk.ainet.backend.api.kernel.Fp32ConvKernel
import sk.ainet.backend.api.kernel.Fp32MatmulWtKernel
import sk.ainet.backend.api.kernel.Fp32NormKernel
import sk.ainet.backend.api.kernel.Fp32SoftmaxKernel
import sk.ainet.kernels.cinterop.skainet_f32_conv
import sk.ainet.kernels.cinterop.skainet_f32_layer_norm
import sk.ainet.kernels.cinterop.skainet_f32_rms_norm
import sk.ainet.kernels.cinterop.skainet_f32_sdpa
import sk.ainet.kernels.cinterop.skainet_f32_softmax_rows
import sk.ainet.kernels.cinterop.skainet_fp32_matmul_wt

/*
 * Kotlin/Native bindings of the fused dense FP32 row kernels (`f32_fused.c`) and of the direct
 * `x · Wᵀ` kernel (`fp32_matmul_wt.c`): the same C routines the JVM reaches through FFM
 * (`NativeFusedKernels.kt`, `NativeFp32MatmulWtKernel`). Here the arrays are pinned and the kernel
 * reads and writes them in place, so a call copies nothing.
 */

/** [block] with the address of element [offset] of the pinned [array], or with `null` for no array. */
@OptIn(ExperimentalForeignApi::class)
private inline fun <R> withFloats(array: FloatArray?, offset: Int, block: (CPointer<FloatVar>?) -> R): R =
    if (array == null) block(null) else array.usePinned { block(it.addressOf(offset)) }

@OptIn(ExperimentalForeignApi::class)
private inline fun <R> withInts(array: IntArray?, block: (CPointer<IntVar>?) -> R): R =
    if (array == null) block(null) else array.usePinned { block(it.addressOf(0)) }

private fun requireRange(array: FloatArray, offset: Int, count: Long, what: String) {
    require(offset >= 0 && offset + count <= array.size) { "$what needs $count floats from $offset, array has ${array.size}" }
}

/** `skainet_f32_softmax_rows` through cinterop. */
@OptIn(ExperimentalForeignApi::class)
public object NativeKnFp32SoftmaxKernel : Fp32SoftmaxKernel {
    override fun softmaxRows(input: FloatArray, inputOffset: Int, out: FloatArray, outOffset: Int, rows: Int, cols: Int, log: Boolean) {
        require(rows >= 0 && cols >= 0) { "NativeKnFp32SoftmaxKernel: rows and cols must be non-negative; got rows=$rows cols=$cols" }
        if (rows == 0 || cols == 0) return
        val n = rows.toLong() * cols
        requireRange(input, inputOffset, n, "NativeKnFp32SoftmaxKernel: input")
        requireRange(out, outOffset, n, "NativeKnFp32SoftmaxKernel: output")
        withFloats(input, inputOffset) { i ->
            withFloats(out, outOffset) { o -> skainet_f32_softmax_rows(i, o, rows, cols, if (log) 1 else 0) }
        }
    }
}

/** `skainet_f32_layer_norm` and `skainet_f32_rms_norm` through cinterop. */
@OptIn(ExperimentalForeignApi::class)
public object NativeKnFp32NormKernel : Fp32NormKernel {
    override fun layerNorm(
        input: FloatArray, inputOffset: Int,
        gamma: FloatArray?, beta: FloatArray?,
        out: FloatArray, outOffset: Int,
        rows: Int, cols: Int, eps: Float,
    ) {
        if (!checked(input, inputOffset, gamma, beta, out, outOffset, rows, cols)) return
        withFloats(input, inputOffset) { i ->
            withFloats(gamma, 0) { g ->
                withFloats(beta, 0) { b ->
                    withFloats(out, outOffset) { o -> skainet_f32_layer_norm(i, g, b, o, rows, cols, eps) }
                }
            }
        }
    }

    override fun rmsNorm(
        input: FloatArray, inputOffset: Int,
        gamma: FloatArray?,
        out: FloatArray, outOffset: Int,
        rows: Int, cols: Int, eps: Float,
    ) {
        if (!checked(input, inputOffset, gamma, null, out, outOffset, rows, cols)) return
        withFloats(input, inputOffset) { i ->
            withFloats(gamma, 0) { g ->
                withFloats(out, outOffset) { o -> skainet_f32_rms_norm(i, g, o, rows, cols, eps) }
            }
        }
    }

    /** Checks the arrays against [rows] × [cols]; `false` when there is nothing to compute. */
    private fun checked(
        input: FloatArray, inputOffset: Int, gamma: FloatArray?, beta: FloatArray?,
        out: FloatArray, outOffset: Int, rows: Int, cols: Int,
    ): Boolean {
        require(rows >= 0 && cols >= 0) { "NativeKnFp32NormKernel: rows and cols must be non-negative; got rows=$rows cols=$cols" }
        if (rows == 0 || cols == 0) return false
        val n = rows.toLong() * cols
        requireRange(input, inputOffset, n, "NativeKnFp32NormKernel: input")
        requireRange(out, outOffset, n, "NativeKnFp32NormKernel: output")
        if (gamma != null) requireRange(gamma, 0, cols.toLong(), "NativeKnFp32NormKernel: gamma")
        if (beta != null) requireRange(beta, 0, cols.toLong(), "NativeKnFp32NormKernel: beta")
        return true
    }
}

/** `skainet_f32_sdpa` through cinterop. */
@OptIn(ExperimentalForeignApi::class)
public object NativeKnFp32AttentionKernel : Fp32AttentionKernel {
    override fun sdpa(
        query: FloatArray, key: FloatArray, value: FloatArray, out: FloatArray,
        batch: Int, heads: Int, kvHeads: Int,
        seqQ: Int, seqKV: Int, headDim: Int,
        scale: Float, causal: Boolean, window: Int, rightContext: Int,
        keyLengths: IntArray?,
        mask: FloatArray?, maskDims: IntArray?,
    ) {
        require(batch >= 0 && heads >= 0 && kvHeads >= 0 && seqQ >= 0 && seqKV >= 0 && headDim >= 0) {
            "NativeKnFp32AttentionKernel: dimensions must be non-negative"
        }
        require(kvHeads > 0 && heads % kvHeads == 0) { "NativeKnFp32AttentionKernel: heads ($heads) must be a multiple of kvHeads ($kvHeads)" }
        require(keyLengths == null || keyLengths.size == batch) { "NativeKnFp32AttentionKernel: keyLengths has ${keyLengths?.size} rows, batch is $batch" }
        require((mask == null) == (maskDims == null) && (maskDims == null || maskDims.size == 4)) {
            "NativeKnFp32AttentionKernel: mask and maskDims (4 dims) go together"
        }
        val outCount = batch.toLong() * heads * seqQ * headDim
        requireRange(out, 0, outCount, "NativeKnFp32AttentionKernel: output")
        if (outCount == 0L) return
        val kvCount = batch.toLong() * kvHeads * seqKV * headDim
        requireRange(query, 0, outCount, "NativeKnFp32AttentionKernel: query")
        requireRange(key, 0, kvCount, "NativeKnFp32AttentionKernel: key")
        requireRange(value, 0, kvCount, "NativeKnFp32AttentionKernel: value")
        val md = maskDims ?: intArrayOf(1, 1, 1, 1)
        if (mask != null) requireRange(mask, 0, md[0].toLong() * md[1] * md[2] * md[3], "NativeKnFp32AttentionKernel: mask")
        // An array without elements has no element 0 to take the address of; the kernel reads none.
        val keys = key.takeIf { kvCount > 0 }
        val values = value.takeIf { kvCount > 0 }
        val lengths = keyLengths?.takeIf { it.isNotEmpty() }
        val denseMask = mask?.takeIf { it.isNotEmpty() }
        withFloats(query, 0) { q ->
            withFloats(keys, 0) { k ->
                withFloats(values, 0) { v ->
                    withFloats(out, 0) { o ->
                        withInts(lengths) { l ->
                            withFloats(denseMask, 0) { m ->
                                skainet_f32_sdpa(
                                    q, k, v, o,
                                    batch, heads, kvHeads, seqQ, seqKV, headDim,
                                    scale, if (causal) 1 else 0, window, rightContext,
                                    l, m, md[0], md[1], md[2], md[3],
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

/** `skainet_fp32_matmul_wt` through cinterop: `out(m, n) = x(m, k) · w(n, k)ᵀ`, the weight read as it is stored. */
@OptIn(ExperimentalForeignApi::class)
public object NativeKnFp32MatmulWtKernel : Fp32MatmulWtKernel {
    override fun matmulWt(
        x: FloatArray, xOffset: Int,
        w: FloatArray, wOffset: Int,
        out: FloatArray, outOffset: Int,
        m: Int, n: Int, k: Int,
    ) {
        require(m >= 0 && n >= 0 && k >= 0) { "NativeKnFp32MatmulWtKernel: m, n and k must be non-negative; got m=$m n=$n k=$k" }
        if (m == 0 || n == 0) return
        requireRange(out, outOffset, m.toLong() * n, "NativeKnFp32MatmulWtKernel: output")
        if (k == 0) {
            out.fill(0f, outOffset, outOffset + m * n)
            return
        }
        requireRange(x, xOffset, m.toLong() * k, "NativeKnFp32MatmulWtKernel: x")
        requireRange(w, wOffset, n.toLong() * k, "NativeKnFp32MatmulWtKernel: w")
        x.usePinned { px ->
            w.usePinned { pw ->
                out.usePinned { po ->
                    skainet_fp32_matmul_wt(px.addressOf(0), xOffset, pw.addressOf(0), wOffset, po.addressOf(0), outOffset, m, n, k)
                }
            }
        }
    }
}

/**
 * `skainet_f32_conv` through cinterop: im2col and a matrix product per batch and group, both
 * threaded over patches in the row pool. The scratch for the patches is allocated per call.
 */
@OptIn(ExperimentalForeignApi::class)
public object NativeKnFp32ConvKernel : Fp32ConvKernel {
    override fun conv(
        input: FloatArray, inputOffset: Int,
        weight: FloatArray, weightOffset: Int,
        bias: FloatArray?,
        out: FloatArray, outOffset: Int,
        geometry: IntArray,
    ) {
        require(geometry.size == Fp32ConvKernel.GEOMETRY_INTS) {
            "NativeKnFp32ConvKernel: the geometry has ${geometry.size} values, ${Fp32ConvKernel.GEOMETRY_INTS} are needed"
        }
        require(geometry.all { it >= 0 }) { "NativeKnFp32ConvKernel: a value of the geometry is negative" }
        val n = geometry[0]; val cIn = geometry[1]; val cOut = geometry[2]; val groups = geometry[3]
        require(groups >= 1 && cIn % groups == 0 && cOut % groups == 0) {
            "NativeKnFp32ConvKernel: groups ($groups) must divide cIn ($cIn) and cOut ($cOut)"
        }
        val inSize = geometry[4].toLong() * geometry[5] * geometry[6]
        val kernelSize = geometry[7].toLong() * geometry[8] * geometry[9]
        val patches = geometry[19].toLong() * geometry[20] * geometry[21]
        val colSize = (cIn / groups) * kernelSize
        val outCount = n.toLong() * cOut * patches
        if (outCount == 0L) return
        require(patches * colSize in 1..Int.MAX_VALUE) { "NativeKnFp32ConvKernel: the patch scratch of ${patches * colSize} floats cannot be allocated" }
        requireRange(input, inputOffset, n.toLong() * cIn * inSize, "NativeKnFp32ConvKernel: input")
        requireRange(weight, weightOffset, cOut.toLong() * colSize, "NativeKnFp32ConvKernel: weight")
        requireRange(out, outOffset, outCount, "NativeKnFp32ConvKernel: output")
        if (bias != null) requireRange(bias, 0, cOut.toLong(), "NativeKnFp32ConvKernel: bias")
        val col = FloatArray((patches * colSize).toInt())
        withFloats(input, inputOffset) { i ->
            withFloats(weight, weightOffset) { w ->
                withFloats(bias, 0) { b ->
                    withFloats(out, outOffset) { o ->
                        withFloats(col, 0) { c ->
                            withInts(geometry) { g -> skainet_f32_conv(i, w, b, o, c, g) }
                        }
                    }
                }
            }
        }
    }
}
