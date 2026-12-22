package sk.ainet.io.irpa

import kotlinx.io.Buffer
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.files.SystemTemporaryDirectory
import kotlinx.io.readByteArray
import kotlinx.io.write
import sk.ainet.compile.hlo.ConstantSource
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFails

/**
 * The file-range transfer on every target that has files: JVM, Android host tests,
 * Kotlin/Native and WASI. In a browser, and under WASI when the temporary directory
 * is not preopened, there is no file to read and the cases return early.
 */
class FileRangeTransferTest {

    /** False in a browser, and under WASI when the temporary directory is not preopened. */
    private fun canUseFiles(): Boolean = try {
        val probe = Path(SystemTemporaryDirectory, "skainet-probe-${Random.nextInt().toUInt()}")
        SystemFileSystem.sink(probe).close()
        SystemFileSystem.delete(probe)
        true
    } catch (_: Throwable) {
        false
    }

    private fun withFile(content: ByteArray, block: (String) -> Unit) {
        val file = Path(SystemTemporaryDirectory, "skainet-filerange-${Random.nextInt().toUInt()}.bin")
        SystemFileSystem.sink(file).buffered().use { it.write(content) }
        try {
            block(file.toString())
        } finally {
            SystemFileSystem.delete(file, mustExist = false)
        }
    }

    @Test
    fun a_range_longer_than_one_chunk_is_copied_in_order() {
        if (!canUseFiles()) return
        // 300 000 bytes from an odd offset: several 64 KiB chunks with a last one that is not full.
        val content = ByteArray(400_000) { (it * 31 + (it shr 8)).toByte() }
        withFile(content) { path ->
            val sink = Buffer()
            ConstantSource.FileRange(path, fileOffset = 70_001, sizeInBytes = 300_000).writeTo(sink)
            assertContentEquals(content.copyOfRange(70_001, 370_001), sink.readByteArray())
        }
    }

    @Test
    fun a_range_up_to_the_last_byte_is_read() {
        if (!canUseFiles()) return
        val content = ByteArray(10_000) { (it * 7).toByte() }
        withFile(content) { path ->
            val sink = Buffer()
            ConstantSource.FileRange(path, fileOffset = 9_000, sizeInBytes = 1_000).writeTo(sink)
            assertContentEquals(content.copyOfRange(9_000, 10_000), sink.readByteArray())
        }
    }

    @Test
    fun an_empty_range_writes_nothing() {
        if (!canUseFiles()) return
        withFile(ByteArray(16)) { path ->
            val sink = Buffer()
            ConstantSource.FileRange(path, fileOffset = 8, sizeInBytes = 0).writeTo(sink)
            assertEquals(0L, sink.size)
        }
    }

    @Test
    fun a_range_past_the_end_of_the_file_is_rejected_and_writes_nothing() {
        if (!canUseFiles()) return
        withFile(ByteArray(10_000) { 1 }) { path ->
            val sink = Buffer()
            assertFails { ConstantSource.FileRange(path, fileOffset = 9_000, sizeInBytes = 1_001).writeTo(sink) }
            assertFails { ConstantSource.FileRange(path, fileOffset = 10_001, sizeInBytes = 1).writeTo(sink) }
            assertEquals(0L, sink.size)
        }
    }

    @Test
    fun a_missing_file_is_an_error() {
        if (!canUseFiles()) return
        val path = Path(SystemTemporaryDirectory, "skainet-filerange-missing-${Random.nextInt().toUInt()}.bin")
        assertFails { ConstantSource.FileRange(path.toString(), fileOffset = 0, sizeInBytes = 1).writeTo(Buffer()) }
    }
}
