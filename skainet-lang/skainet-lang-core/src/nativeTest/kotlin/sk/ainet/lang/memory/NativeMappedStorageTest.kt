@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class, kotlinx.cinterop.UnsafeNumber::class)

package sk.ainet.lang.memory

import kotlinx.cinterop.addressOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.usePinned
import platform.posix.fclose
import platform.posix.fopen
import platform.posix.fwrite
import platform.posix.getpid
import platform.posix.remove
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class NativeMappedStorageTest {

    @Test
    fun offsetAlignedTo4KiBOnlyIsMapped() {
        // 4096 is a page boundary where pages are 4 KiB and the middle of a page where they are
        // 16 KiB (Apple Silicon). With a fixed 4 KiB page the mapping was refused there.
        val content = ByteArray(100_000) { (it * 13 + (it shr 9)).toByte() }
        withFile("aligned4k", content) { path ->
            for (offset in listOf(4096L, 5000L, 16384L, 20_001L)) {
                val storage = NativeMappedStorage.map(path, offset, 60_000)
                try {
                    assertEquals(60_000L, storage.sizeBytes)
                    val read = ByteArray(60_000)
                    storage.copyInto(read, 0, 0, read.size)
                    assertContentEquals(content.copyOfRange(offset.toInt(), offset.toInt() + 60_000), read, "offset $offset")
                } finally {
                    storage.close()
                }
            }
        }
    }

    @Test
    fun rangeUpToTheLastByteIsMapped() {
        val content = ByteArray(10_000) { (it * 7).toByte() }
        withFile("tail", content) { path ->
            val storage = NativeMappedStorage.map(path, 9_000, 1_000)
            try {
                val read = ByteArray(1_000)
                storage.copyInto(read, 0, 0, read.size)
                assertContentEquals(content.copyOfRange(9_000, 10_000), read)
            } finally {
                storage.close()
            }
        }
    }

    @Test
    fun emptyRangeAtTheEndOfTheFileIsMapped() {
        withFile("empty", ByteArray(16)) { path ->
            val storage = NativeMappedStorage.map(path, 16, 0)
            assertEquals(0L, storage.sizeBytes)
            storage.close()
        }
    }

    @Test
    fun rangePastTheEndOfTheFileIsRejected() {
        withFile("eof", ByteArray(10_000) { 1 }) { path ->
            // Ends inside the last page of the file: without the size check the mapping
            // succeeds and the missing bytes read as zeros.
            val failure = assertFailsWith<IllegalArgumentException> { NativeMappedStorage.map(path, 9_000, 1_001) }
            assertTrue("outside" in failure.message.orEmpty(), failure.message)
            // Ends many pages after the file: without the size check reading it is a SIGBUS.
            assertFailsWith<IllegalArgumentException> { NativeMappedStorage.map(path, 5_000, 4_000_000) }
            assertFailsWith<IllegalArgumentException> { NativeMappedStorage.map(path, 10_001, 0) }
            assertFailsWith<IllegalArgumentException> { NativeMappedStorage.map(path, 1, Long.MAX_VALUE) }
        }
    }

    @Test
    fun missingFileIsReportedWithItsPath() {
        val path = "/tmp/skainet-native-mapped-${getpid()}-missing.bin"
        val failure = assertFailsWith<IllegalArgumentException> { NativeMappedStorage.map(path, 0, 1) }
        assertTrue(path in failure.message.orEmpty(), failure.message)
    }

    private fun withFile(name: String, content: ByteArray, block: (String) -> Unit) {
        val path = "/tmp/skainet-native-mapped-${getpid()}-$name.bin"
        val file = fopen(path, "wb") ?: error("cannot create $path")
        try {
            content.usePinned { pinned -> fwrite(pinned.addressOf(0), 1.convert(), content.size.convert(), file) }
        } finally {
            fclose(file)
        }
        try {
            block(path)
        } finally {
            remove(path)
        }
    }
}
