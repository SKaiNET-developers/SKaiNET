package sk.ainet.data.common

/** Writers for small gzip files and tar archives, for tests that need a shape no fixture has. */
internal object ArchiveBuilders {

    private fun le(value: Long, count: Int) = ByteArray(count) { (value ushr (8 * it)).toByte() }

    /** A gzip member that holds [content] in stored blocks. */
    fun gzipStored(content: ByteArray): ByteArray {
        var body = ByteArray(0)
        var at = 0
        do {
            val length = minOf(content.size - at, 65535)
            val last = at + length == content.size
            body += byteArrayOf(if (last) 1 else 0) + le(length.toLong(), 2) + le(length.toLong().inv() and 0xFFFF, 2) +
                content.copyOfRange(at, at + length)
            at += length
        } while (!last)
        val header = byteArrayOf(0x1F, 0x8B.toByte(), 8, 0, 0, 0, 0, 0, 0, 255.toByte())
        return header + body + le(Crc32.of(content), 4) + le(content.size.toLong(), 4)
    }

    /** A ustar archive of regular files, with the two empty blocks at the end. */
    fun tar(vararg files: Pair<String, ByteArray>): ByteArray {
        var archive = ByteArray(0)
        for ((name, content) in files) {
            val header = ByteArray(512)
            fun put(at: Int, text: String) = text.encodeToByteArray().copyInto(header, at)
            put(0, name)
            put(100, "0000644\u0000")
            put(108, "0000000\u0000")
            put(116, "0000000\u0000")
            put(124, content.size.toString(8).padStart(11, '0') + "\u0000")
            put(136, "00000000000\u0000")
            put(148, "        ")
            header[156] = '0'.code.toByte()
            put(257, "ustar\u000000")
            put(148, header.sumOf { it.toInt() and 0xFF }.toString(8).padStart(6, '0') + "\u0000 ")
            archive += header + content + ByteArray((512 - content.size % 512) % 512)
        }
        return archive + ByteArray(1024)
    }
}
