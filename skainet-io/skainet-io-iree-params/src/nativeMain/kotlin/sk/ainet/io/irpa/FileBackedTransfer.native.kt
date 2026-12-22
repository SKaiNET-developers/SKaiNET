@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class, kotlinx.cinterop.UnsafeNumber::class)

package sk.ainet.io.irpa

import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.plus
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.io.Sink
import kotlinx.io.write
import platform.posix.MAP_FAILED
import platform.posix.MAP_PRIVATE
import platform.posix.O_RDONLY
import platform.posix.PROT_READ
import platform.posix._SC_PAGESIZE
import platform.posix.close
import platform.posix.errno
import platform.posix.fstat
import platform.posix.memcpy
import platform.posix.mmap
import platform.posix.munmap
import platform.posix.open
import platform.posix.stat
import platform.posix.strerror
import platform.posix.sysconf
import sk.ainet.compile.hlo.ConstantSource

/**
 * Native actual for [writeFileRangeBytes]: maps the declared byte range of the
 * source file read-only with `mmap(2)` (POSIX, via the `platform.posix` bindings
 * shipped with Kotlin/Native) and copies it in chunks into [sink].
 *
 * `mmap` requires a page-aligned file offset, so the mapping starts at the page
 * containing [ConstantSource.FileRange.fileOffset] and the bytes are read from
 * the in-page delta. The page size is queried at runtime because it differs by
 * platform (e.g. 16 KiB on Apple Silicon).
 *
 * The range is checked against the file size before it is mapped. A mapping may
 * extend past the end of the file: the rest of the last page then reads as
 * zeros and any later page raises `SIGBUS`, which ends the process and cannot
 * be caught. A range outside the file is therefore rejected here, as
 * `FileChannel.map` does on the JVM.
 */
internal actual fun writeFileRangeBytes(sink: Sink, handle: ConstantSource.FileRange) {
    require(handle.sizeInBytes >= 0) {
        "FileBacked size must be non-negative, got ${handle.sizeInBytes}"
    }
    require(handle.fileOffset >= 0) {
        "FileBacked offset must be non-negative, got ${handle.fileOffset}"
    }
    if (handle.sizeInBytes == 0L) return

    val fd = open(handle.path, O_RDONLY)
    require(fd >= 0) { "cannot open ${handle.path}: ${lastError()}" }
    try {
        val fileSize = memScoped {
            val info = alloc<stat>()
            require(fstat(fd, info.ptr) == 0) { "cannot stat ${handle.path}: ${lastError()}" }
            info.st_size.toLong()
        }
        // Written as a subtraction so that offset + size cannot overflow.
        require(handle.fileOffset <= fileSize && handle.sizeInBytes <= fileSize - handle.fileOffset) {
            "range [${handle.fileOffset}, +${handle.sizeInBytes}) is outside ${handle.path} ($fileSize bytes)"
        }
        val pageSize = sysconf(_SC_PAGESIZE).toLong()
        val pageStart = handle.fileOffset - (handle.fileOffset % pageSize)
        val delta = handle.fileOffset - pageStart
        val mapLen = handle.sizeInBytes + delta
        val base = mmap(null, mapLen.convert(), PROT_READ, MAP_PRIVATE, fd, pageStart.convert())
        require(base != null && base != MAP_FAILED) {
            "mmap(${handle.path}, ${handle.fileOffset}, ${handle.sizeInBytes}) failed: ${lastError()}"
        }
        try {
            val region = base.reinterpret<ByteVar>()
            val chunk = ByteArray(CHUNK_SIZE)
            var copied = 0L
            while (copied < handle.sizeInBytes) {
                val step = minOf(CHUNK_SIZE.toLong(), handle.sizeInBytes - copied).toInt()
                val src = region + (delta + copied)
                chunk.usePinned { pinned ->
                    memcpy(pinned.addressOf(0), src, step.convert())
                }
                sink.write(chunk, startIndex = 0, endIndex = step)
                copied += step
            }
        } finally {
            munmap(base, mapLen.convert())
        }
    } finally {
        close(fd)
    }
}

private fun lastError(): String = strerror(errno)?.toKString() ?: "errno $errno"

private const val CHUNK_SIZE: Int = 64 * 1024
