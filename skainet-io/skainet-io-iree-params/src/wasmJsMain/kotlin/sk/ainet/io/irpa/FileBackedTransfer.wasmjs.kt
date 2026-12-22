package sk.ainet.io.irpa

import kotlinx.io.Sink
import sk.ainet.compile.hlo.ConstantSource

/**
 * wasmJs actual. The wasm browser sandbox has no direct filesystem
 * access, so mmap is not applicable here. Emitted `.irpa` files are
 * typically produced server-side or at build time (JVM, Android, Kotlin/Native); wasmJs consumers
 * should load pre-written archives rather than generate them. See
 * issue #523.
 */
internal actual fun writeFileRangeBytes(sink: Sink, handle: ConstantSource.FileRange) {
    throw NotImplementedError(
        "FileRange transfer is not supported on wasmJs — no filesystem " +
            "access in the browser sandbox. Produce .irpa archives on JVM, Android, " +
            "Kotlin/Native or WASI and load them at runtime."
    )
}
