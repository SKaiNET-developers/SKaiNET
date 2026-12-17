package sk.ainet.io.safetensors

import kotlin.js.Date
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem

/**
 * JS implementation: Read a text file.
 * Note: Browser JS cannot read local files directly.
 * For sharded models, the index should be fetched via HTTP.
 */
public actual fun readTextFile(path: String): String? {
    // JS/Browser cannot read local files
    return null
}

/**
 * JS implementation: Get current time in milliseconds.
 */
internal actual fun currentTimeMillis(): Long = Date.now().toLong()

/**
 * JS implementation: Put the file [source] in the place of [target] in one step.
 */
internal actual fun replaceFile(source: String, target: String) {
    SystemFileSystem.atomicMove(Path(source), Path(target))
}
