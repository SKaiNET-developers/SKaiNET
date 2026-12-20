package sk.ainet.compile.json

import sk.ainet.compile.json.model.SkJsonExport

/** Writes the file under Node.js. In a browser there are no files, and this throws UnsupportedOperationException. */
public actual suspend fun writeExportToFile(export: SkJsonExport, path: String, pretty: Boolean) {
    writeExportToSystemFile(export, path, pretty)
}
