package sk.ainet.index.turbovec

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * A per-coordinate affine correction applied before quantization ("TQ+"): a rotated coordinate
 * `x` at position `d` is quantized as `(x + shift[d]) * scale[d]`.
 *
 * It is fitted once from a sample ([Encoder.fitCalibration]) and then fixed; encoding never
 * fits. An index without one encodes with shift 0 and scale 1.
 */
internal class Calibration(val shift: FloatArray, val scale: FloatArray) {
    init {
        require(shift.size == scale.size) { "shift and scale must have the same length" }
    }
}

/**
 * The encoder of the turbovec index format for one `(dim, bitWidth)`: float rows in, packed
 * codes and one scale per row out.
 *
 * A port of the scalar path of `turbovec/src/encode.rs` (turbovec 1.1.2). For the same input
 * the packed codes, the scales and a fitted calibration are bit-identical to the reference.
 *
 * Per row:
 *
 * 1. norm, by eight accumulation chains combined in a fixed tree ([norm]);
 * 2. rotation of `row / norm` ([BlockHadamardRotation.applyScaledInto]);
 * 3. per coordinate: calibrate, count the codebook boundaries below the value (the code), and
 *    add `coordinate * reconstruction` to one of four 64-bit chains;
 * 4. scale = `norm / inner`, where `inner` is the combined chains, or 0 when the
 *    reconstruction does not point along the vector;
 * 5. codes are stored as bit planes: plane `p` of a row is `dim / 8` bytes, and bit `7 - k`
 *    of byte `c` is bit `p` of the code of coordinate `8c + k`.
 *
 * The order of every float operation here is part of the format. See [f32] for the rule that
 * keeps Kotlin/JS in line.
 *
 * Not checked here: that the input is finite and of sane magnitude. The reference rejects
 * such input at the index API, and the index class will do the same.
 *
 * An instance holds scratch buffers and is not safe for concurrent use.
 */
internal class Encoder(val dim: Int, val bitWidth: Int) {

    val rotation: BlockHadamardRotation = BlockHadamardRotation(dim)
    val codebook: Codebook = LloydMaxCodebook.solve(bitWidth, dim)

    /** Bytes of one bit plane of one row. */
    val bytesPerPlane: Int = dim / 8

    /** Bytes of the packed codes of one row. */
    val bytesPerRow: Int = bitWidth * bytesPerPlane

    private val rotated = FloatArray(dim)
    private val scratch = FloatArray(dim)
    private val chains32 = FloatArray(NORM_CHAINS)
    private val chains64 = DoubleArray(4)
    private val codes = IntArray(8)

    /**
     * Euclidean norm of the [dim] elements of [vectors] from [offset].
     *
     * Element `j` joins chain `j % 8` as a separate multiply and add; the chains are combined
     * as `((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))`.
     */
    fun norm(vectors: FloatArray, offset: Int): Float {
        val c = chains32
        c.fill(0.0f)
        for (j in 0 until dim) {
            val x = vectors[offset + j]
            // The product is rounded on its own before the add: no fused multiply-add.
            c[j and 7] += f32(x * x)
        }
        val left = f32(f32(c[0] + c[1]) + f32(c[2] + c[3]))
        val right = f32(f32(c[4] + c[5]) + f32(c[6] + c[7]))
        return f32(sqrt(f32(left + right)))
    }

    /** Rotates row [row] of [vectors], scaled to unit length, into [dst]; returns its norm. */
    private fun rotateRow(vectors: FloatArray, row: Int, dst: FloatArray): Float {
        val offset = row * dim
        val n = norm(vectors, offset)
        // A norm at or below the minimum has no direction; the row encodes with scale 0.
        val inv = if (n > MIN_INPUT_NORM) f32(1.0f / n) else 0.0f
        rotation.applyScaledInto(vectors, inv, dst, scratch, offset)
        return n
    }

    /**
     * Fits a calibration from the [n] rows of [vectors] (row-major, `n * dim` values).
     *
     * For each rotated coordinate, two order statistics of the sample are mapped onto the
     * outermost centroids of the codebook. The probability levels are the mass of the
     * distribution inside the outermost centroids, so they depend on the bit width. A
     * coordinate whose two statistics are closer than `1e-6` keeps shift 0 and scale 1.
     *
     * Needs at least two rows. About a thousand random rows are enough; a sorted or clustered
     * sample gives a bad fit.
     */
    fun fitCalibration(vectors: FloatArray, n: Int): Calibration {
        require(n >= MIN_CALIBRATION_ROWS) { "a calibration needs at least $MIN_CALIBRATION_ROWS rows, got $n" }
        require(vectors.size >= n * dim) { "expected ${n * dim} values for $n rows, got ${vectors.size}" }

        // Column-major copy of the rotated sample: column d is the n values of coordinate d.
        val columns = FloatArray(n * dim)
        for (i in 0 until n) {
            rotateRow(vectors, i, rotated)
            for (d in 0 until dim) columns[d * n + i] = rotated[d]
        }

        val centroids = codebook.centroids
        var outer = 0.0f
        for (c in centroids) outer = maxOf(outer, abs(c))
        val beta = SymmetricBeta((dim.toDouble() - 1.0) / 2.0)
        val pHi = beta.cdf((outer.toDouble() + 1.0) / 2.0)
        val pLo = 1.0 - pHi
        val canonicalLo = -outer
        val canonicalSpan = f32(outer - canonicalLo)

        val loIndex = (n.toDouble() * pLo).toInt()
        val hiIndex = maxOf(minOf((n.toDouble() * pHi).toInt(), n - 1), loIndex + 1)

        val shift = FloatArray(dim)
        val scale = FloatArray(dim) { 1.0f }
        val minSpan = f32(1e-6f)
        for (d in 0 until dim) {
            // The reference selects the two ranks without a full sort; the values are the same.
            columns.sort(d * n, (d + 1) * n)
            val lo = columns[d * n + loIndex]
            val hi = columns[d * n + hiIndex]
            val span = f32(hi - lo)
            if (span > minSpan) {
                val sc = f32(canonicalSpan / span)
                scale[d] = sc
                shift[d] = f32(f32(canonicalLo / sc) - lo)
            }
        }
        return Calibration(shift, scale)
    }

    /**
     * Encodes the [n] rows of [vectors] (row-major).
     *
     * Writes `n * bytesPerRow` bytes to [packedOut] from [packedOffset] and [n] scales to
     * [scalesOut] from [scalesOffset]. Rows are independent: encoding them in one call or in
     * several gives the same bytes.
     */
    fun encode(
        vectors: FloatArray,
        n: Int,
        calibration: Calibration?,
        packedOut: ByteArray,
        packedOffset: Int,
        scalesOut: FloatArray,
        scalesOffset: Int,
    ) {
        require(n >= 0 && vectors.size >= n * dim) { "expected ${n * dim} values for $n rows, got ${vectors.size}" }
        require(packedOut.size - packedOffset >= n * bytesPerRow) { "packed output is too small" }
        require(scalesOut.size - scalesOffset >= n) { "scales output is too small" }
        require(calibration == null || calibration.shift.size == dim) { "calibration length must equal dim" }

        val shift = calibration?.shift ?: FloatArray(dim)
        val scale = calibration?.scale ?: FloatArray(dim) { 1.0f }
        val invScale = FloatArray(dim) { 1.0f / scale[it] }

        for (i in 0 until n) {
            val norm = rotateRow(vectors, i, rotated)
            scalesOut[scalesOffset + i] =
                quantizeRow(norm, shift, scale, invScale, packedOut, packedOffset + i * bytesPerRow)
        }
    }

    private fun quantizeRow(
        norm: Float,
        shift: FloatArray,
        scale: FloatArray,
        invScale: FloatArray,
        packed: ByteArray,
        packedOffset: Int,
    ): Float {
        val boundaries = codebook.boundaries
        val centroids = codebook.centroids
        val chains = chains64
        chains.fill(0.0)

        for (c in 0 until bytesPerPlane) {
            val base = c * 8
            for (k in 0 until 8) {
                val j = base + k
                val x = rotated[j]
                val calibrated = f32(f32(x + shift[j]) * scale[j])
                val code = codeOf(calibrated, boundaries)
                codes[k] = code
                // The centroid moved back to the uncalibrated space, in 64 bits.
                val reconstruction = centroids[code].toDouble() * invScale[j].toDouble() - shift[j].toDouble()
                chains[j and 3] += x.toDouble() * reconstruction
            }
            for (p in 0 until bitWidth) {
                var byte = 0
                for (k in 0 until 8) byte = byte or (((codes[k] ushr p) and 1) shl (7 - k))
                packed[packedOffset + p * bytesPerPlane + c] = byte.toByte()
            }
        }

        val inner = (chains[0] + chains[1]) + (chains[2] + chains[3])
        // Written positively so that a NaN lands in the zero branch.
        return if (inner > DEGENERATE_INNER_EPS) f32(norm / f32(inner.toFloat())) else 0.0f
    }

    internal companion object {
        /**
         * The code of [value]: the number of [boundaries] below it, as `value > boundary`
         * counts them. A NaN has code 0.
         *
         * The boundaries ascend and there are `2^bits - 1` of them, so a binary search counts
         * them in `bits` steps. A step takes the sign bit of `boundary - value`, which is set
         * exactly when `value > boundary`, instead of branching on the comparison: the CPU
         * cannot predict that branch, and it was half of the time of an encode.
         */
        fun codeOf(value: Float, boundaries: FloatArray): Int {
            var code = 0
            var step = (boundaries.size + 1) ushr 1
            while (step > 0) {
                code += step and ((boundaries[code + step - 1] - value).toRawBits() shr 31)
                step = step ushr 1
            }
            // The sign of a NaN means nothing.
            return if (value.isNaN()) 0 else code
        }

        /** Number of accumulation chains of the norm. Part of the format. */
        private const val NORM_CHAINS = 8

        /** A row with a norm at or below this encodes with scale 0 (turbovec `MIN_INPUT_NORM`). */
        val MIN_INPUT_NORM: Float = f32(1e-10f)

        /**
         * A reconstruction whose inner product with the unit vector is at or below this stores
         * scale 0, so the vector scores about 0 and ranks last.
         */
        private const val DEGENERATE_INNER_EPS = 0.1

        /** Fewest rows a calibration can be fitted from. */
        const val MIN_CALIBRATION_ROWS: Int = 2
    }
}
