@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class, kotlinx.cinterop.UnsafeNumber::class)

package sk.ainet.io.irpa

import kotlinx.cinterop.addressOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.usePinned
import kotlinx.io.Buffer
import kotlinx.io.readByteArray
import platform.posix.fclose
import platform.posix.fopen
import platform.posix.fwrite
import platform.posix.getpid
import platform.posix.remove
import sk.ainet.compile.hlo.ConstantSource
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class FileBackedTransferNativeTest {

    @Test
    fun fileRangeIsReadFromMappedFileOnNative() {
        val path = "/tmp/skainet-filebacked-transfer-${getpid()}.bin"
        val content = ByteArray(10_000) { (it * 7).toByte() }
        writeBytes(path, content)
        try {
            // Offset 5000 is not page-aligned, so the mapping must start at an
            // earlier page boundary and skip the in-page delta.
            val source = ConstantSource.FileRange(path, fileOffset = 5000, sizeInBytes = 3000)
            val sink = Buffer()
            source.writeTo(sink)
            assertContentEquals(content.copyOfRange(5000, 8000), sink.readByteArray())
        } finally {
            remove(path)
        }
    }

    @Test
    fun rangeLongerThanOneChunkAndOnePageIsCopiedInOrder() {
        // 300 000 bytes from an odd offset: several 64 KiB chunks and, on every
        // supported platform, several pages, with a last chunk that is not full.
        val content = ByteArray(400_000) { (it * 31 + (it shr 8)).toByte() }
        withFile("multi", content) { path ->
            val sink = Buffer()
            ConstantSource.FileRange(path, fileOffset = 70_001, sizeInBytes = 300_000).writeTo(sink)
            assertContentEquals(content.copyOfRange(70_001, 370_001), sink.readByteArray())
        }
    }

    @Test
    fun rangeUpToTheLastByteIsRead() {
        val content = ByteArray(10_000) { (it * 7).toByte() }
        withFile("tail", content) { path ->
            val sink = Buffer()
            ConstantSource.FileRange(path, fileOffset = 9_000, sizeInBytes = 1_000).writeTo(sink)
            assertContentEquals(content.copyOfRange(9_000, 10_000), sink.readByteArray())
        }
    }

    @Test
    fun emptyRangeWritesNothing() {
        withFile("empty", ByteArray(16)) { path ->
            val sink = Buffer()
            ConstantSource.FileRange(path, fileOffset = 8, sizeInBytes = 0).writeTo(sink)
            assertEquals(0L, sink.size)
        }
    }

    @Test
    fun rangePastTheEndOfTheFileIsRejectedAndWritesNothing() {
        withFile("eof", ByteArray(10_000) { 1 }) { path ->
            // Ends inside the last page of the file: without the size check the
            // mapping succeeds and the missing bytes read as zeros.
            val inLastPage = Buffer()
            val first = assertFailsWith<IllegalArgumentException> {
                ConstantSource.FileRange(path, fileOffset = 9_000, sizeInBytes = 1_001).writeTo(inLastPage)
            }
            assertTrue("outside" in first.message.orEmpty(), first.message)
            assertEquals(0L, inLastPage.size)

            // Ends many pages after the file: without the size check this is a SIGBUS.
            val farBeyond = Buffer()
            assertFailsWith<IllegalArgumentException> {
                ConstantSource.FileRange(path, fileOffset = 5_000, sizeInBytes = 4_000_000).writeTo(farBeyond)
            }
            assertEquals(0L, farBeyond.size)

            assertFailsWith<IllegalArgumentException> {
                ConstantSource.FileRange(path, fileOffset = 10_001, sizeInBytes = 1).writeTo(Buffer())
            }
            assertFailsWith<IllegalArgumentException> {
                ConstantSource.FileRange(path, fileOffset = 1, sizeInBytes = Long.MAX_VALUE).writeTo(Buffer())
            }
        }
    }

    @Test
    fun missingFileIsReportedWithItsPath() {
        val path = "/tmp/skainet-filebacked-transfer-${getpid()}-missing.bin"
        val failure = assertFailsWith<IllegalArgumentException> {
            ConstantSource.FileRange(path, fileOffset = 0, sizeInBytes = 1).writeTo(Buffer())
        }
        assertTrue(path in failure.message.orEmpty(), failure.message)
    }

    private fun withFile(name: String, content: ByteArray, block: (String) -> Unit) {
        val path = "/tmp/skainet-filebacked-transfer-${getpid()}-$name.bin"
        writeBytes(path, content)
        try {
            block(path)
        } finally {
            remove(path)
        }
    }

    private fun writeBytes(path: String, content: ByteArray) {
        val file = fopen(path, "wb") ?: error("cannot create $path")
        try {
            content.usePinned { pinned ->
                fwrite(pinned.addressOf(0), 1.convert(), content.size.convert(), file)
            }
        } finally {
            fclose(file)
        }
    }
}
