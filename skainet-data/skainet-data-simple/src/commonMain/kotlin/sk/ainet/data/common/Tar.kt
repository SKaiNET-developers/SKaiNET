package sk.ainet.data.common

/**
 * Reader for tar archives (ustar, with the GNU long-name and the pax `path` records), for an
 * archive that is in memory as a whole (#1769). Nothing is copied until [TarEntry.bytes] is called.
 *
 * As the archive is not trusted: a header whose checksum is wrong, a size that is not octal or
 * reaches past the end of the archive, and a name that is absolute or has a `..` segment are
 * refused with [DatasetArchiveFormatException]. Only regular files are returned.
 */
internal object Tar {

    class TarEntry(val name: String, private val archive: ByteArray, val offset: Int, val size: Int) {
        fun bytes(): ByteArray = archive.copyOfRange(offset, offset + size)
    }

    fun entries(archive: ByteArray): List<TarEntry> {
        val result = ArrayList<TarEntry>()
        var pos = 0
        var longName: String? = null
        while (archive.size - pos >= BLOCK) {
            if (isZeroBlock(archive, pos)) break
            checksum(archive, pos)
            val size = octal(archive, pos + 124, 12)
            val type = archive[pos + 156].toInt().toChar()
            val data = pos + BLOCK
            if (size > archive.size - data) corrupt("tar: an entry of $size bytes reaches past the end of the archive")
            val length = size.toInt()
            when (type) {
                'L' -> longName = text(archive, data, length)
                'x' -> paxPath(archive, data, length)?.let { longName = it }
                'g' -> Unit
                '0', '\u0000', '7' -> {
                    val name = longName ?: headerName(archive, pos)
                    longName = null
                    result.add(TarEntry(safeName(name), archive, data, length))
                }
                else -> longName = null // directories, links, devices: nothing to read
            }
            // The content is padded to whole blocks. The sum is taken as Long: for an archive within one
            // block of the largest array it would not fit an Int. A last entry without its padding ends the list.
            pos = minOf(data.toLong() + (size + BLOCK - 1) / BLOCK * BLOCK, archive.size.toLong()).toInt()
        }
        return result
    }

    /** A relative name with `/` separators and no empty, `.` or `..` segment. */
    fun safeName(name: String): String {
        val trimmed = name.trimEnd('/')
        if (trimmed.isEmpty()) corrupt("tar: an entry without a name")
        if (trimmed.startsWith('/') || trimmed.contains('\\') || (trimmed.length >= 2 && trimmed[1] == ':')) {
            corrupt("tar: entry name '$name' is not a relative path")
        }
        val segments = trimmed.split('/').filter { it.isNotEmpty() && it != "." }
        if (segments.isEmpty() || segments.any { it == ".." }) corrupt("tar: entry name '$name' leaves the archive root")
        return segments.joinToString("/")
    }

    private fun headerName(b: ByteArray, pos: Int): String {
        val name = text(b, pos, 100)
        val ustar = text(b, pos + 257, 5) == "ustar"
        val prefix = if (ustar) text(b, pos + 345, 155) else ""
        return if (prefix.isEmpty()) name else "$prefix/$name"
    }

    private fun checksum(b: ByteArray, pos: Int) {
        val stored = octal(b, pos + 148, 8)
        var sum = 0L
        for (i in 0 until BLOCK) sum += if (i in 148 until 156) 32 else (b[pos + i].toInt() and 0xFF)
        if (sum != stored) corrupt("tar: header checksum does not match at offset $pos")
    }

    private fun octal(b: ByteArray, at: Int, length: Int): Long {
        if (b[at].toInt() and 0x80 != 0) corrupt("tar: binary size fields are not supported")
        var value = 0L
        var seen = false
        for (i in at until at + length) {
            val c = b[i].toInt()
            if (c == 0 || c == ' '.code) { if (seen) break else continue }
            if (c < '0'.code || c > '7'.code) corrupt("tar: a number field is not octal at offset $i")
            value = value * 8 + (c - '0'.code)
            seen = true
        }
        return value
    }

    /** The value of `path` in a pax extended header: records of the form "<length> key=value\n". */
    private fun paxPath(b: ByteArray, at: Int, length: Int): String? {
        var pos = at
        val end = at + length
        var path: String? = null
        while (pos < end) {
            var digits = pos
            var recordLength = 0L
            while (digits < end && b[digits] in '0'.code.toByte()..'9'.code.toByte() && recordLength < Int.MAX_VALUE) {
                recordLength = recordLength * 10 + (b[digits] - '0'.code.toByte())
                digits++
            }
            if (digits == pos || digits >= end || b[digits] != ' '.code.toByte() || recordLength <= (digits - pos + 1) || recordLength > end - pos) {
                corrupt("tar: malformed pax header")
            }
            val record = b.decodeToString(digits + 1, pos + recordLength.toInt()).trimEnd('\n')
            if (record.startsWith("path=")) path = record.substring(5)
            pos += recordLength.toInt()
        }
        return path
    }

    private fun text(b: ByteArray, at: Int, length: Int): String {
        var end = at
        while (end < at + length && b[end] != 0.toByte()) end++
        return b.decodeToString(at, end)
    }

    private fun isZeroBlock(b: ByteArray, pos: Int): Boolean {
        for (i in pos until pos + BLOCK) if (b[i] != 0.toByte()) return false
        return true
    }

    private const val BLOCK = 512
}
