package sk.ainet.io.irpa

import kotlinx.io.Sink
import kotlinx.io.write
import sk.ainet.compile.hlo.ConstantSource
import java.io.RandomAccessFile
import java.nio.channels.FileChannel

/**
 * JVM actual for [writeFileBackedBytes]: opens the source file
 * read-only, memory-maps the declared byte range, and copies it in
 * chunks into [sink].
 *
 * Uses direct mmap rather than a buffered stream for the usual
 * reason — avoids an extra heap copy and keeps the kernel in charge
 * of page-in / eviction. The chunk size (64 KiB) is a throughput
 * compromise: small enough that `sink.write` does not see a
 * multi-megabyte transient byte array, large enough that system-call
 * overhead does not dominate.
 *
 * FileChannel.map cannot return a region larger than `Int.MAX_VALUE`
 * (≈ 2 GiB) in a single call, so the range is mapped as a sequence of
 * windows of at most [MAX_WINDOW_BYTES] each, read in order. Window
 * boundaries are not aligned to anything in the file: the bytes are
 * copied exactly as laid out, so a read that straddles a boundary is
 * simply the tail of one window followed by the head of the next.
 */
internal actual fun writeFileRangeBytes(sink: Sink, handle: ConstantSource.FileRange) {
    require(handle.sizeInBytes >= 0) {
        "FileBacked size must be non-negative, got ${handle.sizeInBytes}"
    }
    if (handle.sizeInBytes == 0L) return

    RandomAccessFile(handle.path, "r").use { raf ->
        raf.channel.use { channel ->
            val chunk = ByteArray(CHUNK_SIZE)
            var position = handle.fileOffset
            var remaining = handle.sizeInBytes
            while (remaining > 0) {
                val windowBytes = minOf(remaining, MAX_WINDOW_BYTES)
                val mapped = channel.map(FileChannel.MapMode.READ_ONLY, position, windowBytes)
                var inWindow = windowBytes.toInt()
                while (inWindow > 0) {
                    val step = if (inWindow >= CHUNK_SIZE) CHUNK_SIZE else inWindow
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

private const val CHUNK_SIZE: Int = 64 * 1024

/** Largest region a single `FileChannel.map` call may return. */
private const val MAX_WINDOW_BYTES: Long = Int.MAX_VALUE.toLong()
