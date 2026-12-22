package sk.ainet.data.common

import sk.ainet.data.common.ArchiveFixtures.bytes
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The readers against [ArchiveReferenceStreams]: streams other programs wrote decode to the bytes those
 * programs were given, and every corrupt stream is refused for the reason it was made for.
 */
class ArchiveReferenceStreamsTest {

    private val limit = 1L shl 20

    // The inputs, by the rules of scripts/generate_archive_reference_streams.py.
    private val text: ByteArray =
        (0 until 100).joinToString("") { "row ${it.toString().padStart(6, '0')} of the reference text\n" }.encodeToByteArray()

    private val noise: ByteArray = run {
        var x = 12345L
        ByteArray(300) {
            x = (x * 1103515245L + 12345L) and 0x7FFFFFFFL
            (x shr 16).toByte()
        }
    }

    private fun input(name: String): ByteArray? = when (name) {
        "empty" -> ByteArray(0)
        "text" -> text
        "noise" -> noise
        "mixed" -> ByteArray(noise.size * 120) { noise[it % noise.size] }
        "" -> null
        else -> error("unknown input '$name'")
    }

    private fun check(stream: ArchiveReferenceStreams.Valid, decoded: ByteArray) {
        val what = "${stream.name} (${stream.producer})"
        assertEquals(stream.length, decoded.size, what)
        assertEquals(stream.crc32, Crc32.of(decoded), what)
        input(stream.input)?.let { assertContentEquals(it, decoded, what) }
    }

    private fun refuses(stream: ArchiveReferenceStreams.Corrupt, read: (ByteArray) -> Unit) {
        val error = assertFailsWith<DatasetArchiveFormatException>(stream.name) { read(bytes(stream.stream)) }
        assertTrue(
            error.message!!.contains(stream.failure),
            "${stream.name}: refused with '${error.message}', expected '${stream.failure}'",
        )
    }

    @Test
    fun the_inputs_are_the_ones_the_generator_used() {
        // CRC-32 of the same bytes in Python, written here by hand so that a changed rule is noticed.
        assertEquals(0xc9667f72L, Crc32.of(text))
        assertEquals(0x632f0e5fL, Crc32.of(noise))
    }

    @Test
    fun deflate_streams_decode_to_what_was_compressed() {
        assertTrue(ArchiveReferenceStreams.DEFLATE.size >= 40)
        for (stream in ArchiveReferenceStreams.DEFLATE) {
            val encoded = bytes(stream.stream)
            val result = Inflater.inflate(encoded, maxOutputBytes = limit)
            check(stream, result.toByteArray())
            assertEquals(encoded.size, result.nextOffset, "${stream.name}: the whole stream is read")
        }
    }

    @Test
    fun every_level_of_zlib_is_covered() {
        val names = ArchiveReferenceStreams.DEFLATE.map { it.name }
        for (level in 0..9) assertTrue(names.any { it.startsWith("level $level,") }, "level $level")
    }

    @Test
    fun gzip_files_decode_to_what_was_compressed() {
        for (stream in ArchiveReferenceStreams.GZIP) check(stream, Gzip.decode(bytes(stream.stream), limit))
    }

    @Test
    fun tar_archives_list_their_regular_files() {
        for (archive in ArchiveReferenceStreams.TAR) {
            val what = "${archive.name} (${archive.producer})"
            val entries = Tar.entries(Gzip.decode(bytes(archive.stream), limit))
            assertEquals(archive.files.map { it.first }.sorted(), entries.map { it.name }.sorted(), what)
            for ((name, length, crc32) in archive.files) {
                val content = entries.single { it.name == name }.bytes()
                assertEquals(length, content.size, "$what: $name")
                assertEquals(crc32, Crc32.of(content), "$what: $name")
            }
        }
    }

    @Test
    fun corrupt_deflate_streams_are_refused_for_their_reason() {
        for (stream in ArchiveReferenceStreams.CORRUPT_DEFLATE) refuses(stream) { Inflater.inflate(it, maxOutputBytes = limit) }
    }

    @Test
    fun corrupt_gzip_files_are_refused_for_their_reason() {
        for (stream in ArchiveReferenceStreams.CORRUPT_GZIP) refuses(stream) { Gzip.decode(it, limit) }
    }

    @Test
    fun corrupt_tar_archives_are_refused_for_their_reason() {
        for (stream in ArchiveReferenceStreams.CORRUPT_TAR) refuses(stream) { Tar.entries(Gzip.decode(it, limit)) }
    }
}
