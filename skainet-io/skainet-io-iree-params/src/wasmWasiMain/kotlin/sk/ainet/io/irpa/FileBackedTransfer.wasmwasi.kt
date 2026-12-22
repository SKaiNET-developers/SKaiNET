package sk.ainet.io.irpa

import kotlinx.io.Sink
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.readTo
import kotlinx.io.write
import sk.ainet.compile.hlo.ConstantSource

/**
 * wasmWasi actual for [writeFileRangeBytes]. WASI has no `mmap`, but it has
 * file reads, and the contract asks for the right bytes, not for a mapping:
 * the range is read in chunks through kotlinx-io and written to [sink].
 *
 * The file has to be inside a directory the host preopened for the module;
 * otherwise WASI cannot see it and the transfer fails as for a missing file.
 * The range is checked against the file size first, as on the JVM and on
 * Kotlin/Native, so that a wrong offset gives an error and not a short read.
 */
internal actual fun writeFileRangeBytes(sink: Sink, handle: ConstantSource.FileRange) {
    require(handle.sizeInBytes >= 0) {
        "FileBacked size must be non-negative, got ${handle.sizeInBytes}"
    }
    require(handle.fileOffset >= 0) {
        "FileBacked offset must be non-negative, got ${handle.fileOffset}"
    }
    if (handle.sizeInBytes == 0L) return

    val path = Path(handle.path)
    val fileSize = SystemFileSystem.metadataOrNull(path)?.size
    require(fileSize != null) {
        "cannot open ${handle.path}: no such file, or it is outside the directories preopened for WASI"
    }
    // Written as a subtraction so that offset + size cannot overflow.
    require(handle.fileOffset <= fileSize && handle.sizeInBytes <= fileSize - handle.fileOffset) {
        "range [${handle.fileOffset}, +${handle.sizeInBytes}) is outside ${handle.path} ($fileSize bytes)"
    }

    SystemFileSystem.source(path).buffered().use { source ->
        source.skip(handle.fileOffset)
        val chunk = ByteArray(CHUNK_SIZE)
        var remaining = handle.sizeInBytes
        while (remaining > 0) {
            val step = minOf(CHUNK_SIZE.toLong(), remaining).toInt()
            source.readTo(chunk, startIndex = 0, endIndex = step)
            sink.write(chunk, startIndex = 0, endIndex = step)
            remaining -= step
        }
    }
}

private const val CHUNK_SIZE: Int = 64 * 1024
