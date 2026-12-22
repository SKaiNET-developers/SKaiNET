package sk.ainet.data.common

import sk.ainet.data.common.ArchiveFixtures.bytes
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class TarTest {

    private fun archive(gzipHex: String): ByteArray = Gzip.decode(bytes(gzipHex))

    private val batch = ByteArray(600) { (it % 200).toByte() }

    @Test
    fun regular_files_are_listed_and_directories_are_not() {
        val entries = Tar.entries(archive(ArchiveFixtures.TAR_USTAR))
        assertEquals(
            listOf(
                "cifar-10-batches-bin/data_batch_1.bin", "cifar-10-batches-bin/readme.html", "cifar-10-batches-bin/empty",
                "p".repeat(60) + "/" + "q".repeat(60) + "/f.bin",
            ),
            entries.map { it.name }
        )
        assertContentEquals(batch, entries[0].bytes())
        assertEquals("<html/>", entries[1].bytes().decodeToString())
        assertEquals(0, entries[2].size)
        assertEquals("prefix", entries[3].bytes().decodeToString(), "name from the ustar prefix field")
    }

    @Test
    fun gnu_long_names_and_pax_paths_are_used() {
        for (fixture in listOf(ArchiveFixtures.TAR_GNU_LONG_NAME, ArchiveFixtures.TAR_PAX)) {
            val entries = Tar.entries(archive(fixture))
            assertEquals(ArchiveFixtures.LONG_NAME, entries.last().name)
            assertEquals("long name", entries.last().bytes().decodeToString())
            assertContentEquals(batch, entries.first { it.name.endsWith("data_batch_1.bin") }.bytes())
        }
    }

    @Test
    fun a_name_that_leaves_the_archive_root_is_refused() {
        assertFailsWith<DatasetArchiveFormatException> { Tar.entries(archive(ArchiveFixtures.TAR_PARENT_PATH)) }
        assertFailsWith<DatasetArchiveFormatException> { Tar.entries(archive(ArchiveFixtures.TAR_ABSOLUTE_PATH)) }
        for (name in listOf("..", "a/../../b", "/a", "a\\..\\b", "C:/a", "", "/")) {
            assertFailsWith<DatasetArchiveFormatException>(name) { Tar.safeName(name) }
        }
        assertEquals("a/b", Tar.safeName("./a//b/"))
        assertEquals("a..b/c", Tar.safeName("a..b/c"))
    }

    @Test
    fun a_changed_header_is_refused_by_its_checksum() {
        val tar = archive(ArchiveFixtures.TAR_USTAR)
        val first = Tar.entries(tar).first()
        val header = first.offset - 512
        // The size field of the first file: without the checksum this would read past the entry.
        assertFailsWith<DatasetArchiveFormatException> { Tar.entries(tar.copyOf().also { it[header + 130] = '7'.code.toByte() }) }
        assertFailsWith<DatasetArchiveFormatException> { Tar.entries(tar.copyOf().also { it[header] = 'X'.code.toByte() }) }
    }

    @Test
    fun an_entry_longer_than_the_archive_is_refused() {
        val tar = archive(ArchiveFixtures.TAR_USTAR)
        val first = Tar.entries(tar).first()
        assertFailsWith<DatasetArchiveFormatException> { Tar.entries(tar.copyOf(first.offset + 100)) }
    }

    @Test
    fun an_archive_without_the_end_blocks_and_an_empty_one_are_read() {
        val tar = archive(ArchiveFixtures.TAR_USTAR)
        val first = Tar.entries(tar).first()
        assertEquals(1, Tar.entries(tar.copyOf(first.offset + 1024)).size)
        assertEquals(0, Tar.entries(ByteArray(0)).size)
        assertEquals(0, Tar.entries(ByteArray(1024)).size)
    }
}
