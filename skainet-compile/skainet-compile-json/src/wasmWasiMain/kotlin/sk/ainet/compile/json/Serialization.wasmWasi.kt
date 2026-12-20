package sk.ainet.compile.json

import sk.ainet.compile.json.model.SkJsonExport

/** Writes the file into a directory the WASI host has preopened. Without one this throws UnsupportedOperationException. */
public actual suspend fun writeExportToFile(export: SkJsonExport, path: String, pretty: Boolean) {
    writeExportToSystemFile(export, path, pretty)
}
