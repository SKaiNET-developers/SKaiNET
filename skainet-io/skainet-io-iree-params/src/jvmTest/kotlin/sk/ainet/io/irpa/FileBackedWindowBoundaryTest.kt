package sk.ainet.io.irpa

import java.io.RandomAccessFile
import kotlin.test.assertEquals
import kotlinx.io.Buffer
import kotlinx.io.RawSink
import kotlinx.io.buffered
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
        val buffered = sink.buffered()
        writeFileRangeBytes(
            buffered,
            ConstantSource.FileRange(file.absolutePath, fileOffset = 0L, sizeInBytes = size)
        )
        buffered.flush()
        assertEquals(size, sink.position, "every declared byte is written")
    }

    /**
     * Checks the streamed bytes without buffering them: all bytes are zero
     * except the marker. A [RawSink], because `kotlinx.io.Sink` is sealed.
     */
    private class BoundaryCheckingSink(
        private val markerStart: Long,
        private val marker: ByteArray,
    ) : RawSink {
        var position: Long = 0L
            private set

        private val scratch = ByteArray(64 * 1024)

        override fun write(source: Buffer, byteCount: Long) {
            var left = byteCount
            while (left > 0) {
                val n = source.readAtMostTo(scratch, 0, minOf(left, scratch.size.toLong()).toInt())
                check(n > 0) { "source exhausted with $left bytes left" }
                for (i in 0 until n) {
                    val p = position + i
                    val offsetInMarker = p - markerStart
                    val expected: Byte =
                        if (offsetInMarker in 0 until marker.size) marker[offsetInMarker.toInt()] else 0
                    check(scratch[i] == expected) {
                        "byte at $p: expected $expected, got ${scratch[i]}"
                    }
                }
                position += n
                left -= n
            }
        }

        override fun flush() {}
        override fun close() {}
    }
}
