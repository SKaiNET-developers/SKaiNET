package sk.ainet.data.common

/**
 * Reader for the gzip format, RFC 1952, on top of [Inflater] (#1769).
 *
 * Every member's CRC-32 and length are checked, so a stream that decodes to the wrong bytes is
 * refused and not returned. Several members in a row are decoded one after the other, as `gzip`
 * does; zero bytes after the last member are accepted, anything else there is refused.
 */
internal object Gzip {

    /** Default limit of the decoded size: 1 GiB, several times the largest built-in dataset. */
    const val DEFAULT_MAX_OUTPUT_BYTES: Long = 1L shl 30

    fun isGzip(bytes: ByteArray): Boolean = bytes.hasGzipHeader()

    /** Decodes [bytes] when they start with the gzip magic and returns them unchanged otherwise. */
    fun decodeIfGzip(bytes: ByteArray, maxOutputBytes: Long = DEFAULT_MAX_OUTPUT_BYTES): ByteArray =
        if (isGzip(bytes)) decode(bytes, maxOutputBytes) else bytes

    fun decode(bytes: ByteArray, maxOutputBytes: Long = DEFAULT_MAX_OUTPUT_BYTES): ByteArray {
        require(maxOutputBytes >= 0) { "maxOutputBytes must be non-negative, got $maxOutputBytes" }
        var pos = 0
        var out = EMPTY
        var size = 0
        var first = true
        do {
            val bodyStart = header(bytes, pos)
            // ISIZE, the last four bytes of the input, is a hint for the allocation of the first member only:
            // it belongs to the last member, and used for each one it would let a file of many small members
            // allocate a large array per member.
            val hint = if (first && bytes.size - bodyStart >= 8) u32(bytes, bytes.size - 4).coerceAtMost(Int.MAX_VALUE.toLong()).toInt() else 0
            val member = Inflater.inflate(bytes, bodyStart, maxOutputBytes - size, sizeHint = hint)
            pos = member.nextOffset
            if (bytes.size - pos < 8) corrupt("gzip: the input ends before the CRC-32 and length")
            val crc = u32(bytes, pos)
            val length = u32(bytes, pos + 4)
            pos += 8
            if (length != (member.size.toLong() and 0xFFFFFFFFL)) corrupt("gzip: the decoded length is ${member.size}, the stream says $length")
            if (crc != Crc32.of(member.bytes, 0, member.size)) corrupt("gzip: CRC-32 of the decoded bytes does not match")
            if (first) {
                out = member.bytes
                size = member.size
            } else if (member.size > 0) {
                // Later members are appended to one array that doubles, so that many small members cost
                // time in proportion to the output and not to its square.
                val needed = size.toLong() + member.size
                if (needed > Inflater.MAX_ARRAY) corrupt("gzip: the output is longer than an array can hold")
                if (needed > out.size) {
                    out = out.copyOf(maxOf(needed, minOf(maxOf(out.size.toLong() * 2, 1024L), maxOutputBytes, Inflater.MAX_ARRAY.toLong())).toInt())
                }
                member.bytes.copyInto(out, size, 0, member.size)
                size = needed.toInt()
            }
            first = false
        } while (pos < bytes.size && !onlyZeros(bytes, pos))
        return if (size == out.size) out else out.copyOf(size)
    }

    private val EMPTY = ByteArray(0)

    /** Checks the header of the member at [start] and returns the offset of its DEFLATE stream. */
    private fun header(b: ByteArray, start: Int): Int {
        if (b.size - start < 10) corrupt("gzip: the input ends inside the header")
        if (b[start] != 0x1f.toByte() || b[start + 1] != 0x8b.toByte()) {
            corrupt(if (start == 0) "gzip: no gzip magic at the start" else "gzip: data after the last member that is no gzip member")
        }
        if (b[start + 2].toInt() != 8) corrupt("gzip: compression method ${b[start + 2].toInt() and 0xFF} is not deflate")
        val flags = b[start + 3].toInt() and 0xFF
        if (flags and 0xE0 != 0) corrupt("gzip: reserved flag bits are set")
        var pos = start + 10
        if (flags and FEXTRA != 0) {
            if (b.size - pos < 2) corrupt("gzip: the input ends inside the header")
            val xlen = (b[pos].toInt() and 0xFF) or ((b[pos + 1].toInt() and 0xFF) shl 8)
            pos += 2
            if (b.size - pos < xlen) corrupt("gzip: the input ends inside the extra field")
            pos += xlen
        }
        if (flags and FNAME != 0) pos = afterZero(b, pos)
        if (flags and FCOMMENT != 0) pos = afterZero(b, pos)
        if (flags and FHCRC != 0) {
            if (b.size - pos < 2) corrupt("gzip: the input ends inside the header")
            val stored = (b[pos].toInt() and 0xFF) or ((b[pos + 1].toInt() and 0xFF) shl 8)
            if (stored.toLong() != (Crc32.of(b, start, pos - start) and 0xFFFF)) corrupt("gzip: header CRC does not match")
            pos += 2
        }
        return pos
    }

    private fun afterZero(b: ByteArray, from: Int): Int {
        var pos = from
        while (pos < b.size && b[pos] != 0.toByte()) pos++
        if (pos >= b.size) corrupt("gzip: the input ends inside a header string")
        return pos + 1
    }

    private fun onlyZeros(b: ByteArray, from: Int): Boolean {
        for (i in from until b.size) if (b[i] != 0.toByte()) return false
        return true
    }

    private fun u32(b: ByteArray, at: Int): Long =
        (b[at].toLong() and 0xFF) or ((b[at + 1].toLong() and 0xFF) shl 8) or
            ((b[at + 2].toLong() and 0xFF) shl 16) or ((b[at + 3].toLong() and 0xFF) shl 24)

    private const val FHCRC = 0x02
    private const val FEXTRA = 0x04
    private const val FNAME = 0x08
    private const val FCOMMENT = 0x10
}

/** CRC-32 as gzip, zip and PNG use it (polynomial 0xEDB88320, reflected). */
internal object Crc32 {
    private val TABLE = IntArray(256) { n ->
        var c = n
        repeat(8) { c = if (c and 1 != 0) (c ushr 1) xor 0xEDB88320.toInt() else c ushr 1 }
        c
    }

    fun of(bytes: ByteArray, offset: Int = 0, length: Int = bytes.size - offset): Long {
        var c = -1
        for (i in offset until offset + length) c = TABLE[(c xor bytes[i].toInt()) and 0xFF] xor (c ushr 8)
        return c.inv().toLong() and 0xFFFFFFFFL
    }
}
