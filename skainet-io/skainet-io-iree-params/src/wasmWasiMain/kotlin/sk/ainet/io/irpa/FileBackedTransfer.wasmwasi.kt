package sk.ainet.io.irpa

import kotlinx.io.Sink
import sk.ainet.compile.hlo.ConstantSource

/**
 * wasmWasi actual: not implemented yet. WASI has filesystem primitives
 * but no mmap syscall today (the preview2 proposal adds one but isn't
 * widespread yet); a positioned read of the range in chunks would do.
 * Tracked in issue #1759.
 */
internal actual fun writeFileRangeBytes(sink: Sink, handle: ConstantSource.FileRange) {
    throw NotImplementedError(
        "FileRange transfer is not yet implemented on wasmWasi (issue #1759). " +
            "Read the range into a byte array (ConstantSource.Bytes) before writing, " +
            "or produce the .irpa archive on JVM, Android or Kotlin/Native."
    )
}
