package sk.ainet.io.irpa

import kotlinx.io.Sink
import kotlinx.io.write
import sk.ainet.compile.hlo.ConstantSource
import java.io.RandomAccessFile
import java.nio.channels.FileChannel

/**
 * Android actual for [writeFileBackedBytes]. Android's Dalvik/ART
 * runtime supports the same `RandomAccessFile` + `FileChannel.map`
 * surface as the desktop JVM, so the mmap implementation is byte-for-
 * byte identical to the jvmMain version. Kept as a separate file
 * (rather than sharing via a `jvmAndroidMain` intermediate source
 * set) because this module does not yet configure a hierarchical
 * source-set template.
 */
internal actual fun writeFileRangeBytes(sink: Sink, handle: ConstantSource.FileRange) {
    require(handle.sizeInBytes >= 0) {
        "FileBacked size must be non-negative, got ${handle.sizeInBytes}"
    }
    if (handle.sizeInBytes == 0L) return

    RandomAccessFile(handle.path, "r").use { raf ->
        raf.channel.use { channel ->
            val chunk = ByteArray(64 * 1024)
            var position = handle.fileOffset
            var remaining = handle.sizeInBytes
            while (remaining > 0) {
                // Each FileChannel.map call is capped at Int.MAX_VALUE bytes,
                // so a range above 2 GiB is read as a sequence of windows.
                val windowBytes = minOf(remaining, Int.MAX_VALUE.toLong())
                val mapped = channel.map(FileChannel.MapMode.READ_ONLY, position, windowBytes)
                var inWindow = windowBytes.toInt()
                while (inWindow > 0) {
                    val step = if (inWindow >= chunk.size) chunk.size else inWindow
                    mapped.get(chunk, 0, step)
                    sink.write(chunk, startIndex = 0, endIndex = step)
                    inWindow -= step
                }
                position += windowBytes
                remaining -= windowBytes
            }
        }
    }
}
