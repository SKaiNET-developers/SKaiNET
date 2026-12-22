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
