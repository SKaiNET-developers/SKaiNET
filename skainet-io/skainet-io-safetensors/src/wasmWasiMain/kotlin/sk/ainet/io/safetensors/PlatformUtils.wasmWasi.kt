package sk.ainet.io.safetensors

import kotlin.time.TimeSource
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem

/**
 * WASM WASI implementation: Read a text file.
 * Note: WASM/WASI cannot read local files directly via this API.
 */
public actual fun readTextFile(path: String): String? = null

// Use a monotonic time source for relative timing
private val startMark = TimeSource.Monotonic.markNow()

/**
 * WASM WASI implementation: Get current time in milliseconds.
 * Returns monotonic time since app start (sufficient for duration calculations).
 */
internal actual fun currentTimeMillis(): Long =
    startMark.elapsedNow().inWholeMilliseconds

/**
 * WASM WASI implementation: Put the file [source] in the place of [target] in one step.
 */
internal actual fun replaceFile(source: String, target: String) {
    SystemFileSystem.atomicMove(Path(source), Path(target))
}
