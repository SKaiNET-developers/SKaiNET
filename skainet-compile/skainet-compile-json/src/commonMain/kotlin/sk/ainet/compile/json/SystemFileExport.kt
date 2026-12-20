package sk.ainet.compile.json

import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.writeString
import sk.ainet.compile.json.model.SkJsonExport

/**
 * Writes [export] as JSON to the file [path] through kotlinx-io, creating the directories above it.
 *
 * This is `writeExportToFile` for the targets without `java.io`: Kotlin/Native, and JS and Wasm
 * where the runtime has files (Node.js, or WASI with a preopened directory).
 *
 * @throws UnsupportedOperationException where there are no files, as in a browser.
 */
internal fun writeExportToSystemFile(export: SkJsonExport, path: String, pretty: Boolean) {
    if (!hasSystemFiles()) {
        throw UnsupportedOperationException(
            "writeExportToFile needs a file system, and there is none here (a browser, or WASI without a " +
                "preopened directory). Use toJsonString() and hand the text to the host."
        )
    }
    val json = export.toJsonString(pretty)
    val file = Path(path)
    file.parent?.let { SystemFileSystem.createDirectories(it) }
    SystemFileSystem.sink(file).buffered().use { it.writeString(json) }
}

/** Whether this runtime has files at all. In a browser every call on `SystemFileSystem` throws. */
internal fun hasSystemFiles(): Boolean = try {
    SystemFileSystem.exists(Path("."))
    true
} catch (_: Throwable) {
    false
}
