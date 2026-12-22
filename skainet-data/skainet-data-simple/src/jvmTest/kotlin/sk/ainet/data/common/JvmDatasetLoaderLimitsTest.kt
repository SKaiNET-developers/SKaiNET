package sk.ainet.data.common

import kotlinx.coroutines.runBlocking
import sk.ainet.data.cifar10.CIFAR10LoaderConfig
import sk.ainet.data.cifar10.CIFAR10LoaderJvm
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.GZIPOutputStream
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** What the JVM loaders take from an archive they did not make, and how much. */
class JvmDatasetLoaderLimitsTest {

    private val root: File = createTempDirectory("skainet-jvm-loaders").toFile()
    private val cache = File(root, "work/cache")

    @AfterTest
    fun cleanUp() {
        root.deleteRecursively()
    }

    /** Three images, as the common fixture has them: label, then 3072 bytes. */
    private val batch = ByteArray(3 * 3073) { (it % 7).toByte() }

    private fun archive(vararg files: Pair<String, ByteArray>): String {
        val file = File(root, "work/archive-${files.size}-${files.first().first.hashCode()}.tar.gz")
        file.parentFile.mkdirs()
        file.writeBytes(ArchiveBuilders.gzipStored(ArchiveBuilders.tar(*files)))
        return file.toURI().toString()
    }

    private fun loader(archiveUri: String) =
        CIFAR10LoaderJvm(CIFAR10LoaderConfig(cacheDir = cache.path, archiveUri = archiveUri))

    @Test
    fun an_entry_that_points_out_of_the_archive_is_refused_and_nothing_is_written_there() = runBlocking {
        for (name in listOf("../escaped.bin", "cifar-10-batches-bin/../../escaped.bin", "../../escaped.bin")) {
            val uri = archive("cifar-10-batches-bin/test_batch.bin" to batch, name to byteArrayOf(1, 2, 3))
            assertFailsWith<DatasetArchiveFormatException>(name) { loader(uri).loadTestData() }
            val written = root.walkTopDown().filter { it.name == "escaped.bin" }.toList()
            assertTrue(written.isEmpty(), "$name was written to $written")
            assertFalse(File(root.parentFile, "escaped.bin").exists(), name)
        }
    }

    @Test
    fun only_the_batch_files_are_written() = runBlocking {
        val uri = archive(
            "cifar-10-batches-bin/test_batch.bin" to batch,
            "cifar-10-batches-bin/other.bin" to byteArrayOf(1),
            "cifar-10-batches-bin/readme.html" to byteArrayOf(2),
            "elsewhere/notes.txt" to byteArrayOf(3),
        )
        val data = loader(uri).loadTestData()
        assertEquals(3, data.images.size)
        assertEquals(listOf("test_batch.bin"), File(cache, "cifar-10-batches-bin").list()!!.toList())
        assertFalse(File(cache, "elsewhere").exists())
    }

    @Test
    fun a_batch_file_that_is_in_the_archive_twice_is_refused() = runBlocking {
        val uri = archive("a/test_batch.bin" to batch, "b/test_batch.bin" to ByteArray(batch.size))
        val error = assertFailsWith<DatasetArchiveFormatException> { loader(uri).loadTestData() }
        assertTrue(error.message!!.contains("test_batch.bin more than once"), error.message)
        assertFalse(File(cache, "cifar-10-batches-bin/test_batch.bin").exists())
    }

    private fun gzip(content: ByteArray): ByteArray =
        ByteArrayOutputStream().also { out -> GZIPOutputStream(out).use { it.write(content) } }.toByteArray()

    @Test
    fun the_decoded_size_is_limited() {
        val content = ByteArray(100_000) { (it % 13).toByte() }
        val packed = gzip(content)
        assertContentEquals(content, packed.gunzip(maxBytes = 100_000))
        assertContentEquals(content, packed.gunzipIfNeeded(maxBytes = 100_000))
        assertFailsWith<DatasetArchiveFormatException> { packed.gunzip(maxBytes = 99_999) }
        // A megabyte of zeros in a kilobyte: the limit decides, not the size of the input.
        val bomb = gzip(ByteArray(1 shl 20))
        assertTrue(bomb.size < 2000)
        assertFailsWith<DatasetArchiveFormatException> { bomb.gunzipIfNeeded(maxBytes = 4096) }
    }

    @Test
    fun a_damaged_gzip_stream_is_refused_as_a_format_error() {
        val packed = gzip(ByteArray(5000) { (it % 13).toByte() })
        assertFailsWith<DatasetArchiveFormatException> { packed.copyOf(packed.size / 2).gunzip() }
        val changed = packed.copyOf().also { it[it.size - 6] = (it[it.size - 6].toInt() xor 1).toByte() }
        assertFailsWith<DatasetArchiveFormatException> { changed.gunzip() }
        // Without the magic the bytes are not taken for gzip at all.
        assertContentEquals(byteArrayOf(1, 2, 3), byteArrayOf(1, 2, 3).gunzipIfNeeded())
    }
}
