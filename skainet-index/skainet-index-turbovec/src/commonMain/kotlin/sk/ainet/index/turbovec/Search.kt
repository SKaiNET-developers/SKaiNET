package sk.ainet.index.turbovec

import kotlin.math.truncate

/**
 * The search-side layout of the codes: one byte per *byte group*, two 4-bit table indices each.
 *
 * A byte group covers `8 / bits` coordinates (integer division: 4 at 2 bits, 2 at 3 and at 4
 * bits). Its high nibble indexes the table of the first half of those coordinates and its low
 * nibble the table of the second half. Within a nibble, the code of the earlier coordinate is
 * in the higher bits.
 *
 * This is a cache derived from the bit planes the encoder writes; the bit planes stay the
 * stored form.
 */
internal class ByteCodeLayout(val dim: Int, val bitWidth: Int) {
    private val codesPerByte = 8 / bitWidth
    private val codesPerNibble = codesPerByte / 2

    /** Bytes of one row in this layout. */
    val byteGroups: Int = dim / codesPerByte

    private val bytesPerPlane = dim / 8

    /** Byte groups that the eight coordinates of one bit-plane byte fill. */
    private val groupsPerPlaneByte = 8 / codesPerByte

    /**
     * `spread[p * 256 + b]`: where the eight bits of byte `b` of bit plane `p` go in the
     * [groupsPerPlaneByte] byte groups of those eight coordinates, the first group in the low
     * byte. One lookup per plane byte replaces eight single-bit moves.
     */
    private val spread = IntArray(bitWidth * 256).also { table ->
        for (p in 0 until bitWidth) {
            for (b in 0 until 256) {
                var value = 0
                for (k in 0 until 8) {
                    if ((b ushr (7 - k)) and 1 == 0) continue
                    val c = k % codesPerByte
                    val nibble = if (c < codesPerNibble) 1 else 0
                    val inNibble = c % codesPerNibble
                    val shift = nibble * 4 + (codesPerNibble - 1 - inNibble) * bitWidth + p
                    value = value or (1 shl (shift + 8 * (k / codesPerByte)))
                }
                table[p * 256 + b] = value
            }
        }
    }

    /**
     * Converts one row of bit planes ([packed] from [packedOffset]) to byte groups, written to
     * [out] from [outOffset].
     */
    fun fromBitPlanes(packed: ByteArray, packedOffset: Int, out: ByteArray, outOffset: Int) {
        var o = outOffset
        for (c in 0 until bytesPerPlane) {
            var bits = 0
            for (p in 0 until bitWidth) {
                bits = bits or spread[p * 256 + (packed[packedOffset + p * bytesPerPlane + c].toInt() and 0xFF)]
            }
            for (m in 0 until groupsPerPlaneByte) {
                out[o++] = (bits ushr (8 * m)).toByte()
            }
        }
    }

    /**
     * The inverse of [fromBitPlanes]: one row of byte groups ([bytes] from [offset]) to bit
     * planes, written to [packedOut] from [packedOffset]. At 3 bits the unused top bit of each
     * nibble is ignored.
     */
    fun toBitPlanes(bytes: ByteArray, offset: Int, packedOut: ByteArray, packedOffset: Int) {
        packedOut.fill(0, packedOffset, packedOffset + bitWidth * bytesPerPlane)
        val mask = (1 shl bitWidth) - 1
        for (g in 0 until byteGroups) {
            val byte = bytes[offset + g].toInt() and 0xFF
            for (c in 0 until codesPerByte) {
                val j = g * codesPerByte + c
                val nibble = if (c < codesPerNibble) 1 else 0
                val inNibble = c % codesPerNibble
                val code = (byte ushr (nibble * 4 + (codesPerNibble - 1 - inNibble) * bitWidth)) and mask
                for (p in 0 until bitWidth) {
                    if ((code ushr p) and 1 == 1) {
                        val at = packedOffset + p * bytesPerPlane + (j ushr 3)
                        packedOut[at] = (packedOut[at].toInt() or (1 shl (7 - (j and 7)))).toByte()
                    }
                }
            }
        }
    }
}

/**
 * The lookup tables of one query: for every byte group two tables of 16 entries, quantized to
 * `0..127`, plus the [scale] and [bias] that turn a sum of entries back into a score.
 *
 * A port of `build_query_lut` in `turbovec/src/search.rs`. An entry is the inner product of the
 * query coordinates of a nibble with the centroids that the nibble's codes select; the sum of
 * a row's entries, times [scale], plus [bias], approximates `<query, reconstruction>`.
 * The table bytes, [scale] and [bias] are built with the reference's operations in its order.
 */
internal class QueryTables(val tables: ByteArray, val scale: Float, val bias: Float) {

    internal companion object {
        private const val MAX_ENTRY = 127.0f

        /** Smallest positive normal 32-bit float (`f32::MIN_POSITIVE`). */
        private val MIN_POSITIVE: Float = Float.fromBits(0x00800000)

        /**
         * Builds the tables for [query], the [dim] rotated (and, with a calibration, rescaled)
         * coordinates of one query.
         */
        fun build(query: FloatArray, centroids: FloatArray, bitWidth: Int, dim: Int): QueryTables {
            val codesPerByte = 8 / bitWidth
            val codesPerNibble = codesPerByte / 2
            val byteGroups = dim / codesPerByte
            val levels = 1 shl bitWidth
            val codeMask = levels - 1

            val values = FloatArray(byteGroups * 32)
            val mins = FloatArray(byteGroups * 2)
            val products = FloatArray(codesPerNibble * levels)
            var maxSpan = 0.0f
            var bias = 0.0f

            for (g in 0 until byteGroups) {
                var pairMin = 0.0f
                for (half in 0 until 2) {
                    val firstDim = g * codesPerByte + half * codesPerNibble
                    for (c in 0 until codesPerNibble) {
                        val q = query[firstDim + c]
                        for (code in 0 until levels) products[c * levels + code] = q * centroids[code]
                    }
                    var min = Float.MAX_VALUE
                    var max = -Float.MAX_VALUE
                    val base = g * 32 + half * 16
                    for (nibble in 0 until 16) {
                        var s = 0.0f
                        for (c in 0 until codesPerNibble) {
                            val code = (nibble ushr ((codesPerNibble - 1 - c) * bitWidth)) and codeMask
                            s = f32(s + products[c * levels + code])
                        }
                        values[base + nibble] = s
                        if (s < min) min = s
                        if (s > max) max = s
                    }
                    mins[g * 2 + half] = min
                    val span = f32(max - min)
                    if (span > maxSpan) maxSpan = span
                    pairMin = if (half == 0) min else f32(pairMin + min)
                }
                bias = f32(bias + pairMin)
            }

            // The tables do not depend on the magnitude of the query; the scale carries it.
            var scale = if (maxSpan > 0.0f) f32(maxSpan / MAX_ENTRY) else 1.0f
            val invScale: Float
            if (scale >= MIN_POSITIVE) {
                invScale = f32(1.0f / scale)
            } else {
                scale = 1.0f
                invScale = 1.0f
            }

            val tables = ByteArray(byteGroups * 32)
            for (t in 0 until byteGroups * 2) {
                val min = mins[t]
                for (e in 0 until 16) {
                    val x = f32(f32(values[t * 16 + e] - min) * invScale)
                    tables[t * 16 + e] = roundHalfAway(x).coerceIn(0.0f, MAX_ENTRY).toInt().toByte()
                }
            }
            return QueryTables(tables, scale, bias)
        }

        /** Rounds to the nearest integer, halves away from zero. */
        private fun roundHalfAway(x: Float): Float {
            val t = truncate(x)
            val fraction = x - t
            return when {
                fraction >= 0.5f -> t + 1.0f
                fraction <= -0.5f -> t - 1.0f
                else -> t
            }
        }
    }
}

/**
 * Keeps the best [k] `(score, index)` pairs offered to it. Better means a higher score, and
 * for equal scores a lower index.
 */
internal class TopK(private val k: Int) {
    private val scores = FloatArray(k)
    private val indices = IntArray(k)
    private var size = 0

    /** Position 0 holds the worst kept pair (binary heap). */
    private fun worse(a: Int, b: Int): Boolean =
        scores[a] < scores[b] || (scores[a] == scores[b] && indices[a] > indices[b])

    fun offer(score: Float, index: Int) {
        if (size < k) {
            var i = size++
            scores[i] = score
            indices[i] = index
            while (i > 0) {
                val parent = (i - 1) ushr 1
                if (!worse(i, parent)) break
                swap(i, parent)
                i = parent
            }
        } else if (score > scores[0] || (score == scores[0] && index < indices[0])) {
            scores[0] = score
            indices[0] = index
            var i = 0
            while (true) {
                val left = 2 * i + 1
                if (left >= size) break
                val right = left + 1
                val child = if (right < size && worse(right, left)) right else left
                if (!worse(child, i)) break
                swap(i, child)
                i = child
            }
        }
    }

    private fun swap(a: Int, b: Int) {
        val s = scores[a]; scores[a] = scores[b]; scores[b] = s
        val i = indices[a]; indices[a] = indices[b]; indices[b] = i
    }

    /**
     * Writes the kept pairs, best first, to [scoresOut] and [indicesOut] from [offset]; returns
     * how many. The collector is empty afterwards.
     */
    fun drainSorted(scoresOut: FloatArray, indicesOut: IntArray, offset: Int): Int {
        val n = size
        // Repeatedly remove the worst pair and place it at the end.
        for (slot in n - 1 downTo 0) {
            scoresOut[offset + slot] = scores[0]
            indicesOut[offset + slot] = indices[0]
            size--
            if (size > 0) {
                scores[0] = scores[size]
                indices[0] = indices[size]
                var i = 0
                while (true) {
                    val left = 2 * i + 1
                    if (left >= size) break
                    val right = left + 1
                    val child = if (right < size && worse(right, left)) right else left
                    if (!worse(child, i)) break
                    swap(i, child)
                    i = child
                }
            }
        }
        return n
    }
}

/**
 * The codes of the stored rows in the form a [ScanKernel] reads: one row is
 * [ByteCodeLayout.byteGroups] bytes.
 *
 * Two arrangements of the same bytes:
 *
 * - row-major: byte group `g` of row `v` at `v * byteGroups + g`;
 * - blocked: rows in blocks of 32, byte group `g` of row `v` at
 *   `(v / 32) * byteGroups * 32 + g * 32 + v % 32`, so that the 32 bytes one group has in a
 *   block are adjacent. This is also the order of a unit in the file format.
 *
 * It is a cache derived from the bit planes, which stay the stored form.
 */
internal class CodeCache(val byteGroups: Int, val blocked: Boolean) {
    var bytes: ByteArray = ByteArray(0)
        private set

    private fun at(row: Int, group: Int): Int =
        if (blocked) (row ushr 5) * byteGroups * BLOCK + group * BLOCK + (row and 31) else row * byteGroups + group

    /** Makes room for [rows] rows, keeping what is stored. */
    fun ensure(rows: Int) {
        val wholeRows = if (blocked) (rows.toLong() + BLOCK - 1) / BLOCK * BLOCK else rows.toLong()
        val needed = wholeRows * byteGroups
        require(needed <= Int.MAX_VALUE) { "the codes of $rows rows do not fit in one array" }
        if (bytes.size >= needed) return
        val grown = minOf(maxOf(needed, bytes.size.toLong() * 2), Int.MAX_VALUE.toLong())
        // A blocked array holds whole blocks.
        val step = byteGroups.toLong() * BLOCK
        val size = if (blocked) maxOf(needed, grown / step * step) else grown
        bytes = bytes.copyOf(size.toInt())
    }

    /** Stores the [byteGroups] bytes of [src] from [srcOffset] as row [row]. */
    fun put(row: Int, src: ByteArray, srcOffset: Int) {
        if (!blocked) {
            src.copyInto(bytes, row * byteGroups, srcOffset, srcOffset + byteGroups)
            return
        }
        var p = at(row, 0)
        for (g in 0 until byteGroups) {
            bytes[p] = src[srcOffset + g]
            p += BLOCK
        }
    }

    /** Copies row [from] over row [to]. */
    fun move(from: Int, to: Int) {
        if (!blocked) {
            bytes.copyInto(bytes, to * byteGroups, from * byteGroups, (from + 1) * byteGroups)
            return
        }
        var a = at(from, 0)
        var b = at(to, 0)
        for (g in 0 until byteGroups) {
            bytes[b] = bytes[a]
            a += BLOCK
            b += BLOCK
        }
    }

    internal companion object {
        const val BLOCK: Int = 32
    }
}

/**
 * Scores the stored rows against one query and offers them to a [TopK].
 *
 * Every kernel computes the same integer sum per row and passes it to [Scan.score], so the
 * scores do not depend on the kernel. A kernel chooses the arrangement of the codes it reads
 * ([blocked]); the index keeps its [CodeCache] in that arrangement.
 */
internal interface ScanKernel {
    /** Whether [scan] reads a blocked [CodeCache], or a row-major one. */
    val blocked: Boolean

    /**
     * Offers every one of the first [count] rows of [codes] to [top]. With an [allowed] bitset,
     * only rows whose bit is set (bit `i % 64` of word `i / 64`).
     */
    fun scan(
        tables: QueryTables,
        bias: Float,
        codes: ByteArray,
        byteGroups: Int,
        rowScales: FloatArray,
        count: Int,
        allowed: LongArray?,
        top: TopK,
    )
}

/** The kernel in plain Kotlin, on row-major codes. Used wherever no faster one exists. */
internal object ScalarScanKernel : ScanKernel {
    override val blocked: Boolean get() = false

    override fun scan(
        tables: QueryTables,
        bias: Float,
        codes: ByteArray,
        byteGroups: Int,
        rowScales: FloatArray,
        count: Int,
        allowed: LongArray?,
        top: TopK,
    ) {
        Scan.scan(tables, bias, codes, byteGroups, rowScales, count, allowed, top)
    }
}

/**
 * The fastest [ScanKernel] of this platform: on a JVM with the Vector API and 256-bit
 * vectors a SIMD kernel, otherwise [ScalarScanKernel].
 */
internal expect fun platformScanKernel(): ScanKernel

/**
 * Scores every stored row against one query's tables.
 *
 * `score = (sum * scale + bias) * rowScale`, where `sum` is the integer sum of the row's table
 * entries. The integer sum is exact; the three float operations are each rounded to 32 bits,
 * so the score is the same on every Kotlin target and with every kernel. The reference
 * computes the same integer and then, depending on the CPU, a fused or an unfused version of
 * the float part, so its scores agree with these to a few units in the last place, not bit
 * for bit.
 */
internal object Scan {

    /** The score of a row from the integer [sum] of its table entries. */
    fun score(sum: Int, scale: Float, bias: Float, rowScale: Float): Float =
        // The sum is at most 2 * 127 * 8192 for the largest dim: exact as a 32-bit float.
        f32(f32(f32(sum.toFloat() * scale) + bias) * rowScale)

    /**
     * For every byte group the 256 sums `table[high nibble] + table[low nibble]`, so that a
     * code byte costs one lookup. A sum is at most 254 and is stored as an unsigned byte.
     */
    fun pairTable(tables: ByteArray, byteGroups: Int): ByteArray {
        val pair = ByteArray(byteGroups * 256)
        for (g in 0 until byteGroups) {
            val t = g * 32
            var p = g * 256
            for (hi in 0 until 16) {
                val h = tables[t + hi].toInt()
                for (lo in 0 until 16) pair[p++] = (h + tables[t + 16 + lo]).toByte()
            }
        }
        return pair
    }

    /**
     * Offers every row of [byteCodes] (`count` rows of `byteGroups` bytes, row-major) to
     * [top]. With an [allowed] bitset, only rows whose bit is set (bit `i % 64` of word
     * `i / 64`).
     */
    fun scan(
        tables: QueryTables,
        bias: Float,
        byteCodes: ByteArray,
        byteGroups: Int,
        rowScales: FloatArray,
        count: Int,
        allowed: LongArray?,
        top: TopK,
    ) {
        val pair = pairTable(tables.tables, byteGroups)
        val scale = tables.scale
        for (v in 0 until count) {
            if (allowed != null && (allowed[v ushr 6] ushr (v and 63)) and 1L == 0L) continue
            var p = v * byteGroups
            var t = 0
            var sum = 0
            for (g in 0 until byteGroups) {
                sum += pair[t + (byteCodes[p++].toInt() and 0xFF)].toInt() and 0xFF
                t += 256
            }
            top.offer(score(sum, scale, bias, rowScales[v]), v)
        }
    }
}
