package sk.ainet.io.safetensors

import kotlin.time.TimeSource
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem

/**
 * WASM JS implementation: Read a text file.
 * Note: WASM/Browser cannot read local files directly.
 */
public actual fun readTextFile(path: String): String? {
    // WASM/Browser cannot read local files
    return null
}

// Use a monotonic time source for relative timing
private val startMark = TimeSource.Monotonic.markNow()

/**
 * WASM JS implementation: Get current time in milliseconds.
 * Returns monotonic time since app start (sufficient for duration calculations).
 */
internal actual fun currentTimeMillis(): Long {
    return startMark.elapsedNow().inWholeMilliseconds
}

/**
 * WASM JS implementation: Put the file [source] in the place of [target] in one step.
 */
internal actual fun replaceFile(source: String, target: String) {
    SystemFileSystem.atomicMove(Path(source), Path(target))
}
