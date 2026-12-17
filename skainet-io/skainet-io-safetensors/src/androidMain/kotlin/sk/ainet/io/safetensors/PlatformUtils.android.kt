package sk.ainet.io.safetensors

import kotlinx.io.IOException
import java.io.File

/**
 * Android implementation: Read a text file.
 */
public actual fun readTextFile(path: String): String? {
    return try {
        File(path).readText()
    } catch (e: Exception) {
        null
    }
}

/**
 * Android implementation: Get current time in milliseconds.
 */
internal actual fun currentTimeMillis(): Long = System.currentTimeMillis()

/**
 * Android implementation: Put the file [source] in the place of [target] in one step.
 *
 * kotlinx-io needs `java.nio.file` for this, which Android has from API 26. `File.renameTo` is the rename of the
 * system, which replaces a file in one step too.
 */
internal actual fun replaceFile(source: String, target: String) {
    if (!File(source).renameTo(File(target))) throw IOException("Could not rename $source to $target")
}
