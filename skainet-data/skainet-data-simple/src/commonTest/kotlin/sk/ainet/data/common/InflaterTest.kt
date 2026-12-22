package sk.ainet.data.common

import sk.ainet.data.common.ArchiveFixtures.bytes
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class InflaterTest {

    private fun inflate(stream: ByteArray, max: Long = 1L shl 20) = Inflater.inflate(stream, maxOutputBytes = max)

    @Test
    fun streams_made_by_zlib_decode_to_the_bytes_zlib_was_given() {
        for (case in ArchiveFixtures.DEFLATE) {
            val stream = bytes(case.stream)
            val result = inflate(stream)
            assertEquals(case.length, result.size, case.name)
            assertEquals(case.crc32, Crc32.of(result.bytes, 0, result.size), case.name)
            assertEquals(stream.size, result.nextOffset, "${case.name}: the whole stream is consumed")
        }
    }

    @Test
    fun crc32_of_the_check_string() {
        assertEquals(0xCBF43926L, Crc32.of("123456789".encodeToByteArray()))
        assertEquals(0L, Crc32.of(ByteArray(0)))
    }

    @Test
    fun the_stream_may_start_at_an_offset_and_be_followed_by_other_bytes() {
        val case = ArchiveFixtures.DEFLATE.first { it.name == "dynamic" }
        val stream = bytes(case.stream)
        val framed = byteArrayOf(9, 9, 9) + stream + byteArrayOf(7, 7)
        val result = Inflater.inflate(framed, offset = 3, maxOutputBytes = 1L shl 20)
        assertEquals(case.crc32, Crc32.of(result.bytes, 0, result.size))
        assertEquals(3 + stream.size, result.nextOffset)
    }

    @Test
    fun every_truncation_of_a_valid_stream_is_refused() {
        for (case in ArchiveFixtures.DEFLATE.filter { it.name in setOf("stored", "fixed", "dynamic", "empty") }) {
            val stream = bytes(case.stream)
            val step = maxOf(1, stream.size / 200)
            for (cut in 0 until stream.size step step) {
                assertFailsWith<DatasetArchiveFormatException>("${case.name} cut at $cut") { inflate(stream.copyOf(cut)) }
            }
        }
    }

    @Test
    fun output_beyond_the_limit_is_refused_and_output_at_the_limit_is_not() {
        val case = ArchiveFixtures.DEFLATE.first { it.name == "rle" }
        val stream = bytes(case.stream)
        assertTrue(stream.size < 200, "70 000 bytes from ${stream.size}: the bomb in small")
        assertEquals(case.length, inflate(stream, max = case.length.toLong()).size)
        val error = assertFailsWith<DatasetArchiveFormatException> { inflate(stream, max = case.length - 1L) }
        assertTrue("limit" in error.message.orEmpty())
        assertFailsWith<DatasetArchiveFormatException> { inflate(stream, max = 0) }
    }

    /** The malformed streams of zlib's own coverage test (`test/infcover.c`), each for one refusal. */
    @Test
    fun malformed_streams_are_refused() {
        val malformed = mapOf(
            "stored block length and complement" to "00 00 00 00 00",
            "reserved block type" to "06",
            "too many length or distance codes" to "fc 00 00",
            "code-length code not complete" to "04 00 fe ff",
            "repeat with no length before it" to "04 00 24 49 00",
            "more code lengths than announced" to "04 00 24 e9 ff ff",
            "no end-of-block code" to "04 00 24 e9 ff 6d",
            "literal/length set" to "04 80 49 92 24 49 92 24 71 ff ff 93 11 00",
            "distance set" to "04 80 49 92 24 49 92 24 0f b4 ff ff c3 84",
            "bits that are no literal/length code" to "04 c0 81 08 00 00 00 00 20 7f eb 0b 00 00",
            "undefined distance symbol" to "02 7e ff ff",
            "distance before the start of the output" to "0c c0 81 00 00 00 00 00 90 ff 6b 04 00",
            "length code as the first symbol" to "03 02 00",
            "stored block longer than the input" to "01 05 00 fa ff 68 65",
        )
        for ((what, hex) in malformed) {
            assertFailsWith<DatasetArchiveFormatException>(what) { inflate(bytes(hex.replace(" ", ""))) }
        }
    }

    @Test
    fun an_overlapping_copy_repeats_the_bytes_it_has_just_written() {
        val result = inflate(bytes(ArchiveFixtures.DEFLATE.first { it.name == "rle" }.stream))
        assertContentEquals(ByteArray(70_000) { 'a'.code.toByte() }, result.toByteArray())
    }

    @Test
    fun the_output_array_is_never_larger_than_the_limit() {
        val empty = bytes("0300")
        assertEquals(0, inflate(empty, max = 0).bytes.size)
        assertEquals(10, inflate(empty, max = 10).bytes.size)
        val text = bytes(ArchiveFixtures.DEFLATE.first { it.name == "fixed" }.stream)
        val length = inflate(text).size
        for (limit in listOf(length.toLong(), length + 1L, 5000L)) {
            val result = Inflater.inflate(text, maxOutputBytes = limit, sizeHint = Int.MAX_VALUE)
            assertTrue(result.bytes.size <= limit, "an array of ${result.bytes.size} bytes for a limit of $limit")
            assertEquals(length, result.size)
        }
    }
}
