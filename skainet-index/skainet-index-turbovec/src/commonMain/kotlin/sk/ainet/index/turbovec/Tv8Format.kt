package sk.ainet.index.turbovec

/**
 * Thrown when bytes given to [TurboQuantIndex.fromBytes] or [IdMapIndex.fromBytes] are not a
 * valid index image: wrong format, truncated, corrupt, or holding the other kind of index.
 */
public class IndexFormatException(message: String) : IllegalArgumentException(message)

/** The first bytes of an image: what the rest is measured in. */
internal class Tv8Geometry(val kind: Int, val dim: Int, val bitWidth: Int, val layout: Int, val calibrated: Boolean) {
    /** Bytes of one row in the byte-group layout ([ByteCodeLayout.byteGroups]). */
    val rowBytes: Int = dim / (8 / bitWidth)
    private val idBytes: Int = if (kind == Tv8.KIND_ID_MAP) 8 else 0
    private val levels: Int = 1 shl bitWidth

    val superblockLength: Int = Tv8.FIXED + (levels - 1) * 4 + levels * 4 + 4 + (if (calibrated) dim * 8 else 0) + 4

    /** One row outside a block unit: codes, scale, id. */
    val tailRow: Int = rowBytes + 4 + idBytes

    /** One pending write in a header: lane, then a row. */
    val opSize: Int = 1 + tailRow

    /** The fixed size of one header slot. A header uses a prefix of it. */
    val headerLength: Long =
        16L + 31L * tailRow + 4 + Tv8.MAX_OPS.toLong() * (5 + opSize) + 4 + Tv8.MAX_OPS * 4L + 12 + 4

    /** One block unit: 32 rows of codes, 32 scales, 32 ids. */
    val unitLength: Long = Tv8.BLOCK.toLong() * rowBytes + Tv8.BLOCK * 4 + Tv8.BLOCK * idBytes

    fun headerAt(slot: Int): Long = superblockLength + slot * headerLength
    fun unitAt(block: Long): Long = headerAt(2) + block * unitLength
}

/** What an image holds, in the form the index keeps it. */
internal class Tv8Image(
    val count: Int,
    /** Bit planes, `count` rows, as the encoder writes them. */
    val packed: ByteArray,
    val scales: FloatArray,
    /** One id per row for an id-map image, else null. */
    val ids: LongArray?,
    val calibration: Calibration?,
)

/**
 * The turbovec file format, container version 8 (`TV8`), as far as a snapshot needs it.
 *
 * A port of the snapshot path of `turbovec/src/io_v7.rs` (turbovec 1.1.2). Everything is
 * little-endian.
 *
 * ```
 * superblock   "TV8\0", revision 1, bit width, kind, unit layout, dim u32, nonce u64,
 *              header capacity u32 (1024), boundaries f32[2^bits - 1], centroids f32[2^bits],
 *              calibration length u32 (0 or dim), shift f32[], scale f32[], checksum u32
 * header 0     two slots of a fixed size; a commit of generation g lives in slot g % 2:
 * header 1     generation u64, row count n u64, the n % 32 tail rows (codes, scale, id),
 *              pending writes, a list of the units the commit wrote with their checksum,
 *              checksum u32. Unused bytes are zero.
 * units        one per complete block of 32 rows: codes, 32 scales, 32 ids (id-map only)
 * ```
 *
 * Codes of a unit in layout 0 are the byte groups of [ByteCodeLayout], byte group `g` of lane
 * `l` at `g * 32 + l`. In layout 1 ("planes") a unit is the highest bit plane of the 32 rows,
 * byte `g` of lane `l` at `g * 32 + l`, followed by the lower bit planes of each row.
 *
 * [write] produces what the reference calls a snapshot: generation 0 in slot 0, slot 1 empty,
 * nonce 0, layout 0. For the same index content the bytes are identical to the reference's
 * `to_bytes()` wherever the reference also chooses layout 0.
 *
 * [read] accepts every valid version-8 image, including files the reference's incremental
 * `sync` wrote: it picks the newest header whose units check out and applies its pending
 * writes. It does not write such files.
 */
internal object Tv8 {
    const val KIND_INDEX: Int = 0
    const val KIND_ID_MAP: Int = 1
    const val LAYOUT_BYTE_GROUPS: Int = 0
    const val LAYOUT_PLANES: Int = 1

    const val BLOCK: Int = 32
    const val MAX_OPS: Int = 1024
    const val FIXED: Int = 24
    private const val REVISION: Int = 1

    private val MAGIC = byteArrayOf('T'.code.toByte(), 'V'.code.toByte(), '8'.code.toByte(), 0)

    /** Largest stored row scale the reference accepts (`MAX_VECTOR_SCALE`). */
    private val MAX_ROW_SCALE: Float = f32(1e22f)
    private val MAX_INPUT_MAGNITUDE: Float = f32(1e16f)
    private val FLOAT_MAX: Float = Float.fromBits(0x7F7FFFFF)

    /** Whether [calibration] changes nothing. Such a calibration is stored as none. */
    fun isIdentity(calibration: Calibration): Boolean =
        calibration.shift.all { it == 0.0f } && calibration.scale.all { it == 1.0f }

    // ---- write ---------------------------------------------------------------------------

    /**
     * The image of an index: [count] rows of bit planes in [packed], their [scales], and for an
     * id-map image their [ids].
     *
     * @throws IllegalStateException if the image would not fit in one array
     */
    fun write(
        kind: Int,
        dim: Int,
        bitWidth: Int,
        count: Int,
        packed: ByteArray,
        scales: FloatArray,
        ids: LongArray?,
        calibration: Calibration?,
        codebook: Codebook,
        layout: Int = LAYOUT_BYTE_GROUPS,
    ): ByteArray {
        require((kind == KIND_ID_MAP) == (ids != null)) { "ids belong to an id-map image, and only to one" }
        val stored = calibration?.takeUnless { isIdentity(it) }
        val geo = Tv8Geometry(kind, dim, bitWidth, layout, stored != null)
        require(layout == LAYOUT_BYTE_GROUPS || planesPossible(geo)) { "no planes layout for dim $dim at $bitWidth bits" }
        val blocks = count / BLOCK
        val length = geo.unitAt(blocks.toLong())
        check(length <= Int.MAX_VALUE) { "an image of $length bytes does not fit in one array" }
        val out = ByteArray(length.toInt())

        // Superblock.
        var p = 0
        MAGIC.copyInto(out, 0)
        out[4] = REVISION.toByte()
        out[5] = bitWidth.toByte()
        out[6] = kind.toByte()
        out[7] = layout.toByte()
        putIntLe(out, 8, dim)
        putLongLe(out, 12, 0L) // nonce 0: a snapshot, not a file some index syncs to
        putIntLe(out, 20, MAX_OPS)
        p = FIXED
        for (v in codebook.boundaries) { putIntLe(out, p, v.toRawBits()); p += 4 }
        for (v in codebook.centroids) { putIntLe(out, p, v.toRawBits()); p += 4 }
        putIntLe(out, p, if (stored != null) dim else 0)
        p += 4
        if (stored != null) {
            for (v in stored.shift) { putIntLe(out, p, v.toRawBits()); p += 4 }
            for (v in stored.scale) { putIntLe(out, p, v.toRawBits()); p += 4 }
        }
        putIntLe(out, p, Crc32c.checksum(out, 0, p))

        // Header of generation 0 in slot 0. Slot 1 stays zero, which is not a valid header.
        val codes = ByteCodeLayout(dim, bitWidth)
        val bytesPerRow = bitWidth * (dim / 8)
        val header = geo.headerAt(0).toInt()
        p = header
        putLongLe(out, p, 0L)
        putLongLe(out, p + 8, count.toLong())
        p += 16
        for (r in blocks * BLOCK until count) {
            codes.fromBitPlanes(packed, r * bytesPerRow, out, p)
            p += geo.rowBytes
            putIntLe(out, p, scales[r].toRawBits())
            p += 4
            if (ids != null) { putLongLe(out, p, ids[r]); p += 8 }
        }
        putIntLe(out, p, 0)      // no pending writes
        putIntLe(out, p + 4, 0)  // no rewritten units
        putIntLe(out, p + 8, 0)  // appended units: the empty range 0 until 0
        putIntLe(out, p + 12, 0)
        val delta = Crc32cStream(8)
        delta.pushLongLe(0L)
        putIntLe(out, p + 16, delta.finish())
        p += 20
        putIntLe(out, p, Crc32c.checksum(out, header, p))

        // Units.
        val row = ByteArray(geo.rowBytes)
        val plane = dim / 8
        for (b in 0 until blocks) {
            p = geo.unitAt(b.toLong()).toInt()
            for (lane in 0 until BLOCK) {
                val r = b * BLOCK + lane
                if (layout == LAYOUT_BYTE_GROUPS) {
                    codes.fromBitPlanes(packed, r * bytesPerRow, row, 0)
                    for (g in 0 until geo.rowBytes) out[p + g * BLOCK + lane] = row[g]
                } else {
                    val top = r * bytesPerRow + (bitWidth - 1) * plane
                    for (g in 0 until plane) out[p + g * BLOCK + lane] = packed[top + g]
                    packed.copyInto(out, p + plane * BLOCK + lane * (bitWidth - 1) * plane, r * bytesPerRow, top)
                }
            }
            p += BLOCK * geo.rowBytes
            for (lane in 0 until BLOCK) putIntLe(out, p + lane * 4, scales[b * BLOCK + lane].toRawBits())
            p += BLOCK * 4
            if (ids != null) for (lane in 0 until BLOCK) putLongLe(out, p + lane * 8, ids[b * BLOCK + lane])
        }
        return out
    }

    private fun planesPossible(geo: Tv8Geometry): Boolean =
        geo.bitWidth != 3 && geo.rowBytes % (if (geo.bitWidth == 2) 8 else 16) == 0

    // ---- read ----------------------------------------------------------------------------

    private fun bad(message: String): Nothing = throw IndexFormatException(message)

    /**
     * Reads the fixed start of [bytes] and checks that it describes an image this build can
     * load. The calibration flag of the result is not known yet and is false.
     */
    fun readGeometry(bytes: ByteArray, expectedKind: Int): Tv8Geometry {
        if (bytes.size < FIXED || !(0 until 3).all { bytes[it] == MAGIC[it] } || bytes[3] != 0.toByte()) {
            if (bytes.size >= 4 && bytes[0] == MAGIC[0] && bytes[1] == MAGIC[1] && bytes[2] == '7'.code.toByte()) {
                bad("this is a version-7 turbovec file; only version 8 is supported")
            }
            bad("not a turbovec version-8 index image")
        }
        val revision = bytes[4].toInt() and 0xFF
        if (revision != REVISION) bad("unsupported version-8 revision $revision")
        val bitWidth = bytes[5].toInt() and 0xFF
        if (bitWidth !in 2..4) bad("bit width $bitWidth out of range")
        val kind = bytes[6].toInt() and 0xFF
        if (kind != expectedKind) {
            bad(
                when (kind) {
                    KIND_ID_MAP -> "this image holds an IdMapIndex; load it with IdMapIndex.fromBytes"
                    KIND_INDEX -> "this image holds a TurboQuantIndex; load it with TurboQuantIndex.fromBytes"
                    else -> "unknown index kind $kind"
                },
            )
        }
        val layout = bytes[7].toInt() and 0xFF
        if (layout != LAYOUT_BYTE_GROUPS && layout != LAYOUT_PLANES) bad("unknown unit layout $layout")
        if (layout == LAYOUT_PLANES && bitWidth == 3) bad("a 3-bit index has no planes layout")
        val dim = getIntLe(bytes, 8).toLong() and 0xFFFFFFFFL
        if (dim == 0L) bad("the image holds an index without a dimension; that is not supported")
        if (dim % 8 != 0L || dim > BlockHadamardRotation.MAX_DIM) bad("dim $dim invalid")
        // An image reserves MAX_OPS pending writes, each at least one row wide.
        val minimum = MAX_OPS.toLong() * (dim * bitWidth / 8)
        if (bytes.size < minimum) {
            bad("truncated image: a $dim-dim $bitWidth-bit image has at least $minimum bytes of header, got ${bytes.size}")
        }
        val capacity = getIntLe(bytes, 20)
        if (capacity != MAX_OPS) bad("unsupported header capacity $capacity (supported: $MAX_OPS)")
        return Tv8Geometry(kind, dim.toInt(), bitWidth, layout, calibrated = false)
    }

    /** A header that parsed and whose checksum holds. */
    private class Header(
        val generation: Long,
        val count: Int,
        val tailAt: Int,
        /** Pending writes: target row, and the offset of its payload (codes, scale, id). */
        val opRows: IntArray,
        val opPayloadAt: IntArray,
        val rewritten: LongArray,
        val appendedFrom: Long,
        val appendedTo: Long,
        val deltaChecksum: Int,
    )

    /**
     * Reads the image in [bytes] whose start [start] describes. [codebook] is the codebook of
     * that dimension and bit width; the image must embed the same values.
     *
     * If the newest header is incomplete (its writer stopped half way), the older one is used
     * and what the newer one added is not loaded, as in the reference.
     */
    fun read(bytes: ByteArray, start: Tv8Geometry, codebook: Codebook): Tv8Image {
        val dim = start.dim
        val bitWidth = start.bitWidth
        fun need(at: Int, length: Int) {
            if (at < 0 || at.toLong() + length > bytes.size) bad("unexpected end of image")
        }

        // The embedded codebook must be the one this build computes: scores depend on it.
        var p = FIXED
        need(p, (codebook.boundaries.size + codebook.centroids.size) * 4 + 4)
        for (want in codebook.boundaries) {
            if (Float.fromBits(getIntLe(bytes, p)) != want) bad("the embedded codebook differs from the computed one")
            p += 4
        }
        for (want in codebook.centroids) {
            if (Float.fromBits(getIntLe(bytes, p)) != want) bad("the embedded codebook differs from the computed one")
            p += 4
        }
        val calibrationLength = getIntLe(bytes, p).toLong() and 0xFFFFFFFFL
        p += 4
        if (calibrationLength != 0L && calibrationLength != dim.toLong()) {
            bad("calibration length $calibrationLength != dim $dim")
        }
        val geo = Tv8Geometry(start.kind, dim, bitWidth, start.layout, calibrationLength != 0L)
        need(p, calibrationLength.toInt() * 8 + 4)
        var calibration: Calibration? = null
        if (calibrationLength != 0L) {
            val shift = FloatArray(dim) { Float.fromBits(getIntLe(bytes, p + it * 4)) }
            val scale = FloatArray(dim) { Float.fromBits(getIntLe(bytes, p + dim * 4 + it * 4)) }
            p += dim * 8
            checkCalibration(shift, scale)
            calibration = Calibration(shift, scale).takeUnless { isIdentity(it) }
        }
        if (Crc32c.checksum(bytes, 0, p) != getIntLe(bytes, p)) bad("corrupt superblock (checksum mismatch)")
        if (geo.layout == LAYOUT_PLANES && !planesPossible(geo)) bad("dim $dim has no planes layout at $bitWidth bits")

        // The newest header whose units are all present with the bytes it recorded.
        val candidates = listOfNotNull(parseHeader(bytes, geo, 0), parseHeader(bytes, geo, 1))
            .sortedByDescending { it.generation.toULong() }
        val header = candidates.firstOrNull { deltaHolds(bytes, geo, it) } ?: bad("no valid commit header")

        val count = header.count
        val blocks = count / BLOCK
        val bytesPerRow = bitWidth * (dim / 8)
        if (count.toLong() * bytesPerRow > Int.MAX_VALUE) bad("$count rows do not fit in one array")
        val packed = ByteArray(count * bytesPerRow)
        val scales = FloatArray(count)
        val ids = if (geo.kind == KIND_ID_MAP) LongArray(count) else null
        val codes = ByteCodeLayout(dim, bitWidth)
        val row = ByteArray(geo.rowBytes)
        val plane = dim / 8

        fun scaleAt(at: Int, where: String): Float {
            val v = Float.fromBits(getIntLe(bytes, at))
            // Written so that NaN fails the test.
            if (!(v >= 0.0f && v <= MAX_ROW_SCALE)) bad("invalid row scale in $where")
            return v
        }

        for (b in 0 until blocks) {
            val at = geo.unitAt(b.toLong()).toInt() // inside the image: the header parse checked it
            for (lane in 0 until BLOCK) {
                val r = b * BLOCK + lane
                if (geo.layout == LAYOUT_BYTE_GROUPS) {
                    for (g in 0 until geo.rowBytes) row[g] = bytes[at + g * BLOCK + lane]
                    codes.toBitPlanes(row, 0, packed, r * bytesPerRow)
                } else {
                    val top = r * bytesPerRow + (bitWidth - 1) * plane
                    for (g in 0 until plane) packed[top + g] = bytes[at + g * BLOCK + lane]
                    val low = at + plane * BLOCK + lane * (bitWidth - 1) * plane
                    bytes.copyInto(packed, r * bytesPerRow, low, low + (bitWidth - 1) * plane)
                }
                scales[r] = scaleAt(at + BLOCK * geo.rowBytes + lane * 4, "block $b")
                if (ids != null) ids[r] = getLongLe(bytes, at + BLOCK * geo.rowBytes + BLOCK * 4 + lane * 8)
            }
        }

        // A row outside a unit is always byte groups, whatever the unit layout.
        fun rowAt(at: Int, r: Int, where: String) {
            need(at, geo.tailRow)
            codes.toBitPlanes(bytes, at, packed, r * bytesPerRow)
            scales[r] = scaleAt(at + geo.rowBytes, where)
            if (ids != null) ids[r] = getLongLe(bytes, at + geo.rowBytes + 4)
        }
        // Pending writes replace rows of the units.
        for (i in header.opRows.indices) rowAt(header.opPayloadAt[i], header.opRows[i], "a pending write")
        // The last, incomplete block lives in the header.
        for (k in 0 until count % BLOCK) rowAt(header.tailAt + k * geo.tailRow, blocks * BLOCK + k, "the header tail")

        return Tv8Image(count, packed, scales, ids, calibration)
    }

    /** The reference's bounds on a stored calibration: outside them a search overflows. */
    private fun checkCalibration(shift: FloatArray, scale: FloatArray) {
        val span = f32(shift.size.toFloat() * MAX_INPUT_MAGNITUDE)
        val maxShift = f32(f32(FLOAT_MAX / span) / 10.0f)
        val minScale = f32(f32(span / FLOAT_MAX) * 10.0f)
        for (i in shift.indices) {
            val v = shift[i]
            if (!(v >= -maxShift && v <= maxShift)) bad("invalid calibration shift at coordinate $i: $v")
        }
        for (i in scale.indices) {
            val v = scale[i]
            if (!(v >= minScale && v <= FLOAT_MAX)) bad("invalid calibration scale at coordinate $i: $v")
        }
    }

    /** Parses header [slot]; null if it is not a valid header. */
    private fun parseHeader(bytes: ByteArray, geo: Tv8Geometry, slot: Int): Header? {
        val at = geo.headerAt(slot)
        if (at + geo.headerLength > bytes.size) return null
        val base = at.toInt()
        val limit = (at + geo.headerLength).toInt()
        val generation = getLongLe(bytes, base)
        if ((generation and 1L).toInt() != slot) return null
        val n = getLongLe(bytes, base + 8)
        if (n < 0 || n > Int.MAX_VALUE) return null
        val count = n.toInt()
        val blocks = count / BLOCK
        if (geo.unitAt(blocks.toLong()) > bytes.size) return null

        var p = base + 16 + (count % BLOCK) * geo.tailRow
        fun u32(): Long? {
            if (p + 4 > limit) return null
            val v = getIntLe(bytes, p).toLong() and 0xFFFFFFFFL
            p += 4
            return v
        }
        val groups = u32() ?: return null
        if (groups > MAX_OPS) return null
        val opRows = ArrayList<Int>()
        val opPayloadAt = ArrayList<Int>()
        repeat(groups.toInt()) {
            val block = u32() ?: return null
            // Pending writes only ever target complete blocks.
            if (block >= blocks) return null
            if (p + 1 > limit) return null
            val ops = bytes[p].toInt() and 0xFF
            p += 1
            repeat(ops) {
                if (p + geo.opSize > limit) return null
                val lane = bytes[p].toInt() and 0xFF
                if (lane >= BLOCK) return null
                opRows.add(block.toInt() * BLOCK + lane)
                opPayloadAt.add(p + 1)
                p += geo.opSize
            }
        }
        val rewrittenCount = u32() ?: return null
        if (rewrittenCount > MAX_OPS) return null
        val rewritten = LongArray(rewrittenCount.toInt())
        for (i in rewritten.indices) rewritten[i] = u32() ?: return null
        val appendedFrom = u32() ?: return null
        val appendedTo = u32() ?: return null
        val deltaChecksum = (u32() ?: return null).toInt()
        val end = p
        val stored = (u32() ?: return null).toInt()
        if (Crc32c.checksum(bytes, base, end) != stored) return null
        return Header(
            generation, count, base + 16, opRows.toIntArray(), opPayloadAt.toIntArray(),
            rewritten, appendedFrom, appendedTo, deltaChecksum,
        )
    }

    /**
     * Whether the units that [header]'s commit wrote are in the image with the bytes it
     * recorded. The checksum covers the generation, then each unit's block number and bytes.
     */
    private fun deltaHolds(bytes: ByteArray, geo: Tv8Geometry, header: Header): Boolean {
        val appended = maxOf(0L, header.appendedTo - header.appendedFrom)
        val units = header.rewritten.size + appended
        val digest = Crc32cStream(8 + units * (4 + geo.unitLength))
        digest.pushLongLe(header.generation)
        fun unit(block: Long): Boolean {
            val at = geo.unitAt(block)
            if (at + geo.unitLength > bytes.size) return false
            digest.pushIntLe(block.toInt())
            digest.push(bytes, at.toInt(), (at + geo.unitLength).toInt())
            return true
        }
        for (block in header.rewritten) if (!unit(block)) return false
        var block = header.appendedFrom
        while (block < header.appendedTo) {
            if (!unit(block)) return false
            block++
        }
        return digest.finish() == header.deltaChecksum
    }
}
