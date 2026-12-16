package sk.ainet.index.turbovec

/**
 * CRC-32C (Castagnoli, reflected polynomial `0x82F63B78`) as the turbovec file format uses it.
 *
 * A port of the checksum functions of `turbovec/src/io_v7.rs`. The format's checksum of a
 * buffer is not always the plain CRC: see [checksum].
 */
internal object Crc32c {
    /** Buffers of at least this many bytes are checksummed in three parts. */
    const val SPLIT_THRESHOLD: Int = 4096

    private val table = IntArray(256) { i ->
        var c = i
        repeat(8) { c = (c ushr 1) xor (0x82F63B78.toInt() and -(c and 1)) }
        c
    }

    /** Folds `data[from until to]` into the raw register [state] (no final complement). */
    fun update(state: Int, data: ByteArray, from: Int, to: Int): Int {
        var c = state
        for (i in from until to) c = (c ushr 8) xor table[(c xor data[i].toInt()) and 0xFF]
        return c
    }

    /** The plain CRC-32C of `data[from until to]`. */
    fun plain(data: ByteArray, from: Int = 0, to: Int = data.size): Int = update(-1, data, from, to).inv()

    /**
     * The format's checksum of `data[from until to]`.
     *
     * Below [SPLIT_THRESHOLD] bytes it is the plain CRC-32C. From there on the buffer is cut
     * into thirds (`len / 3`, `len / 3`, the rest), and the result is the CRC-32C of the three
     * CRCs written little-endian. The reference does this to run three hardware CRC chains in
     * parallel; the cut is part of the format.
     */
    fun checksum(data: ByteArray, from: Int = 0, to: Int = data.size): Int {
        val len = to - from
        if (len < SPLIT_THRESHOLD) return plain(data, from, to)
        val third = len / 3
        return combine(
            plain(data, from, from + third),
            plain(data, from + third, from + 2 * third),
            plain(data, from + 2 * third, to),
        )
    }

    fun combine(a: Int, b: Int, c: Int): Int {
        val digest = ByteArray(12)
        putIntLe(digest, 0, a)
        putIntLe(digest, 4, b)
        putIntLe(digest, 8, c)
        return plain(digest)
    }
}

/**
 * [Crc32c.checksum] of a buffer of [total] bytes that arrives in pieces.
 *
 * The total must be known up front, because it decides where the three parts are cut.
 */
internal class Crc32cStream(total: Long) {
    private val split = total >= Crc32c.SPLIT_THRESHOLD
    private val cut1 = total / 3
    private val cut2 = cut1 * 2
    private var at = 0L
    private val parts = intArrayOf(-1, -1, -1)

    fun push(data: ByteArray, from: Int = 0, to: Int = data.size) {
        if (!split) {
            parts[0] = Crc32c.update(parts[0], data, from, to)
            at += to - from
            return
        }
        var p = from
        while (p < to) {
            val part = if (at < cut1) 0 else if (at < cut2) 1 else 2
            val end = if (part == 0) cut1 else if (part == 1) cut2 else Long.MAX_VALUE
            val take = minOf((to - p).toLong(), end - at).toInt()
            parts[part] = Crc32c.update(parts[part], data, p, p + take)
            at += take
            p += take
        }
    }

    fun pushIntLe(value: Int) {
        val b = ByteArray(4)
        putIntLe(b, 0, value)
        push(b)
    }

    fun pushLongLe(value: Long) {
        val b = ByteArray(8)
        putLongLe(b, 0, value)
        push(b)
    }

    fun finish(): Int =
        if (!split) parts[0].inv() else Crc32c.combine(parts[0].inv(), parts[1].inv(), parts[2].inv())
}

internal fun putIntLe(out: ByteArray, at: Int, value: Int) {
    out[at] = value.toByte()
    out[at + 1] = (value ushr 8).toByte()
    out[at + 2] = (value ushr 16).toByte()
    out[at + 3] = (value ushr 24).toByte()
}

internal fun putLongLe(out: ByteArray, at: Int, value: Long) {
    putIntLe(out, at, value.toInt())
    putIntLe(out, at + 4, (value ushr 32).toInt())
}

internal fun getIntLe(data: ByteArray, at: Int): Int =
    (data[at].toInt() and 0xFF) or ((data[at + 1].toInt() and 0xFF) shl 8) or
        ((data[at + 2].toInt() and 0xFF) shl 16) or ((data[at + 3].toInt() and 0xFF) shl 24)

internal fun getLongLe(data: ByteArray, at: Int): Long =
    (getIntLe(data, at).toLong() and 0xFFFFFFFFL) or (getIntLe(data, at + 4).toLong() shl 32)
