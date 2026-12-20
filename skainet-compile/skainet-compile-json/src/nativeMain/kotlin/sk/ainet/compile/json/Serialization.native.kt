package sk.ainet.compile.json

import sk.ainet.compile.json.model.SkJsonExport

/** One actual for every Kotlin/Native target (Apple, Linux, Android native). */
public actual suspend fun writeExportToFile(export: SkJsonExport, path: String, pretty: Boolean) {
    writeExportToSystemFile(export, path, pretty)
}
