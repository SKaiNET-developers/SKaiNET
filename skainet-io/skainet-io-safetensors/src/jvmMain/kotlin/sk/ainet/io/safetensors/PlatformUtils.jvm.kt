package sk.ainet.io.safetensors

import java.io.File
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem

/**
 * JVM implementation: Read a text file.
 */
public actual fun readTextFile(path: String): String? {
    return try {
        File(path).readText()
    } catch (e: Exception) {
        null
    }
}

/**
 * JVM implementation: Get current time in milliseconds.
 */
internal actual fun currentTimeMillis(): Long = System.currentTimeMillis()

/**
 * JVM implementation: Put the file [source] in the place of [target] in one step.
 */
internal actual fun replaceFile(source: String, target: String) {
    SystemFileSystem.atomicMove(Path(source), Path(target))
}
