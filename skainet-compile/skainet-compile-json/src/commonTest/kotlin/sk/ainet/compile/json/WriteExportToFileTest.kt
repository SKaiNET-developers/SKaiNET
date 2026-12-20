package sk.ainet.compile.json

import kotlinx.coroutines.test.runTest
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import kotlinx.io.files.SystemTemporaryDirectory
import kotlinx.io.readString
import sk.ainet.compile.json.testgraphs.TinyGraphs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class WriteExportToFileTest {

    private val export = exportGraphToJson(TinyGraphs.tinyAddReluGraph(), label = "tiny_add_relu")

    /** False in a browser, and under WASI when the temporary directory is not preopened. */
    private fun canUseFiles(): Boolean = try {
        val probe = Path(SystemTemporaryDirectory, "skainet-probe-${Random.nextInt().toUInt()}")
        SystemFileSystem.sink(probe).close()
        SystemFileSystem.delete(probe)
        true
    } catch (_: Throwable) {
        false
    }

    @Test
    fun writes_the_json_into_a_new_directory() = runTest {
        if (!canUseFiles()) return@runTest
        val directory = Path(SystemTemporaryDirectory, "skainet-export-${Random.nextInt().toUInt()}")
        val file = Path(directory, "nested", "tiny.json")
        try {
            writeExportToFile(export, file.toString(), pretty = true)
            assertEquals(export.toJsonString(pretty = true), read(file))

            // A second write replaces the file, it does not append to it.
            writeExportToFile(export, file.toString(), pretty = false)
            assertEquals(export.toJsonString(pretty = false), read(file))
        } finally {
            SystemFileSystem.delete(file, mustExist = false)
            SystemFileSystem.delete(Path(directory, "nested"), mustExist = false)
            SystemFileSystem.delete(directory, mustExist = false)
        }
    }

    @Test
    fun without_files_it_names_the_alternative() = runTest {
        if (hasSystemFiles()) return@runTest
        val error = assertFailsWith<UnsupportedOperationException> {
            writeExportToFile(export, "tiny.json", pretty = true)
        }
        assertEquals(true, error.message?.contains("toJsonString()"))
    }

    private fun read(file: Path): String = SystemFileSystem.source(file).buffered().use { it.readString() }
}
