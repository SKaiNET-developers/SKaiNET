package sk.ainet.data.common

import sk.ainet.data.common.ArchiveFixtures.bytes
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame

class GzipTest {

    private val text = bytes(ArchiveFixtures.GZIP_TEXT)

    private fun assertIsText(decoded: ByteArray) {
        assertEquals(ArchiveFixtures.GZIP_TEXT_LENGTH, decoded.size)
        assertEquals(ArchiveFixtures.GZIP_TEXT_CRC32, Crc32.of(decoded))
    }

    @Test
    fun a_member_made_by_gzip_is_decoded() = assertIsText(Gzip.decode(text))

    @Test
    fun a_file_name_in_the_header_is_skipped() = assertIsText(Gzip.decode(bytes(ArchiveFixtures.GZIP_WITH_NAME)))

    @Test
    fun extra_field_name_comment_and_header_crc_are_read() {
        assertEquals("header fields", Gzip.decode(bytes(ArchiveFixtures.GZIP_ALL_HEADER_FIELDS)).decodeToString())
    }

    @Test
    fun a_wrong_header_crc_is_refused() {
        val stream = bytes(ArchiveFixtures.GZIP_ALL_HEADER_FIELDS)
        stream[4] = 1 // the modification time, which is under the header CRC
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode(stream) }
    }

    @Test
    fun members_in_a_row_are_joined() {
        assertEquals("first member, second member", Gzip.decode(bytes(ArchiveFixtures.GZIP_TWO_MEMBERS)).decodeToString())
    }

    @Test
    fun the_limit_holds_for_all_members_together() {
        val stream = bytes(ArchiveFixtures.GZIP_TWO_MEMBERS)
        assertEquals(27, Gzip.decode(stream, maxOutputBytes = 27).size)
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode(stream, maxOutputBytes = 26) }
    }

    @Test
    fun zero_padding_after_the_last_member_is_accepted_and_other_bytes_are_not() {
        assertIsText(Gzip.decode(text + ByteArray(700)))
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode(text + byteArrayOf(1, 2, 3)) }
    }

    @Test
    fun a_wrong_crc_and_a_wrong_length_are_refused() {
        for (at in listOf(text.size - 8, text.size - 5, text.size - 4, text.size - 1)) {
            val changed = text.copyOf()
            changed[at] = (changed[at].toInt() xor 0x10).toByte()
            assertFailsWith<DatasetArchiveFormatException>("trailer byte $at") { Gzip.decode(changed) }
        }
    }

    @Test
    fun every_truncation_is_refused() {
        for (cut in 0 until text.size step maxOf(1, text.size / 150)) {
            assertFailsWith<DatasetArchiveFormatException>("cut at $cut") { Gzip.decode(text.copyOf(cut)) }
        }
    }

    @Test
    fun a_header_that_is_not_deflate_or_has_reserved_flags_is_refused() {
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode(text.copyOf().also { it[2] = 7 }) }
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode(text.copyOf().also { it[3] = 0x20 }) }
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode("not gzip at all".encodeToByteArray()) }
    }

    @Test
    fun a_length_field_that_promises_gigabytes_does_not_decide_the_allocation() {
        // The last four bytes say 0x7fffffff. The stream is refused for the wrong length, after
        // decoding; it must not be refused, or the process killed, for the allocation.
        val changed = text.copyOf()
        changed[text.size - 1] = 0x7f
        changed[text.size - 2] = -1
        changed[text.size - 3] = -1
        changed[text.size - 4] = -1
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode(changed) }
    }

    @Test
    fun bytes_without_the_magic_pass_through_unchanged() {
        val plain = byteArrayOf(0, 0, 8, 3, 0, 0, 0, 1)
        assertSame(plain, Gzip.decodeIfGzip(plain))
        assertIsText(Gzip.decodeIfGzip(text))
    }

    /** A member that holds [content] in one stored block. */
    private fun storedMember(content: ByteArray): ByteArray {
        fun le(value: Long, count: Int) = ByteArray(count) { (value ushr (8 * it)).toByte() }
        val header = byteArrayOf(0x1F, 0x8B.toByte(), 8, 0, 0, 0, 0, 0, 0, 255.toByte())
        val block = byteArrayOf(1) + le(content.size.toLong(), 2) + le(content.size.toLong().inv() and 0xFFFF, 2) + content
        return header + block + le(Crc32.of(content), 4) + le(content.size.toLong(), 4)
    }

    @Test
    fun very_many_small_members_are_joined() {
        // 100 000 members of one byte each. Joined by copying the whole result per member this was five
        // gigabytes of copies; the result is checked here, the time is what the change is for.
        val count = 100_000
        val members = (0 until 251).map { storedMember(byteArrayOf(it.toByte())) }
        val memberSize = members[0].size
        val stream = ByteArray(count * memberSize)
        for (i in 0 until count) members[i % 251].copyInto(stream, i * memberSize)
        val decoded = Gzip.decode(stream)
        assertEquals(count, decoded.size)
        for (i in 0 until count step 997) assertEquals((i % 251).toByte(), decoded[i], "byte $i")
        assertEquals(count, Gzip.decode(stream, maxOutputBytes = count.toLong()).size)
        assertFailsWith<DatasetArchiveFormatException> { Gzip.decode(stream, maxOutputBytes = count - 1L) }
    }

    @Test
    fun empty_members_between_others_and_a_member_after_an_empty_first_one_are_joined() {
        val a = storedMember("first".encodeToByteArray())
        val none = storedMember(ByteArray(0))
        val b = storedMember(ByteArray(3000) { 'x'.code.toByte() })
        assertEquals("first" + "x".repeat(3000), Gzip.decode(a + none + b + none).decodeToString())
        assertEquals("x".repeat(3000) + "first", Gzip.decode(none + b + a).decodeToString())
        assertEquals(0, Gzip.decode(none + none).size)
    }
}
