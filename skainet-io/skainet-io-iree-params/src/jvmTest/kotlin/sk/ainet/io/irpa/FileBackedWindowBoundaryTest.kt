package sk.ainet.io.irpa

import java.io.RandomAccessFile
import kotlin.test.assertEquals
import kotlinx.io.Buffer
import kotlinx.io.Sink
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import sk.ainet.compile.hlo.ConstantSource

/**
 * A FileRange larger than 2 GiB is read as several mmap windows. This
 * test uses a sparse file so the CI disk does not need 2 GiB of space:
 * the only non-zero bytes are a marker that straddles the boundary at
 * `Int.MAX_VALUE`, where the first window ends and the second begins.
 */
class FileBackedWindowBoundaryTest {

    @JvmField
    @Rule
    val tmp: TemporaryFolder = TemporaryFolder()

    @Test
    fun aRangeAboveTwoGiBStraddlingTheWindowBoundaryIsCopiedExactly() {
        val boundary = Int.MAX_VALUE.toLong()
        val marker = byteArrayOf(0xA1.toByte(), 0xB2.toByte(), 0xC3.toByte(), 0xD4.toByte())
        val markerStart = boundary - 2
        val size = boundary + 4

        val file = tmp.newFile("sparse-2gib.bin")
        RandomAccessFile(file, "rw").use { raf ->
            raf.setLength(size)
            raf.seek(markerStart)
            raf.write(marker)
        }

        val sink = BoundaryCheckingSink(markerStart, marker)
        writeFileRangeBytes(
            sink,
            ConstantSource.FileRange(file.absolutePath, fileOffset = 0L, sizeInBytes = size)
        )
        assertEquals(size, sink.position, "every declared byte is written")
    }

    /**
     * Checks the streamed bytes without buffering them: all bytes are zero
     * except the marker. Delegates the rest of [Sink] to an unused [Buffer].
     */
    private class BoundaryCheckingSink(
        private val markerStart: Long,
        private val marker: ByteArray,
    ) : Sink by Buffer() {
        var position: Long = 0L
            private set

        override fun write(source: ByteArray, startIndex: Int, endIndex: Int) {
            for (i in startIndex until endIndex) {
                val p = position + (i - startIndex)
                val offsetInMarker = p - markerStart
                val expected: Byte =
                    if (offsetInMarker in 0 until marker.size) marker[offsetInMarker.toInt()] else 0
                check(source[i] == expected) {
                    "byte at $p: expected $expected, got ${source[i]}"
                }
            }
            position += endIndex - startIndex
        }
    }
}
