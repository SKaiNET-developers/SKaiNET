package sk.ainet.docs.samples

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

class VectorIndexFilesTest {
    @Test
    fun an_index_survives_a_file() {
        val vectors = VectorIndexSample.embeddings(200, seed = 42)
        val index = VectorIndexSample.buildWithIds(vectors)
        val file = File.createTempFile("vector-index", ".tv")
        try {
            VectorIndexFiles.write(index, file)
            val loaded = assertNotNull(VectorIndexFiles.read(file))
            assertEquals(200, loaded.size)

            file.writeBytes(file.readBytes().also { it[100] = (it[100] + 1).toByte() })
            assertNull(VectorIndexFiles.read(file), "a changed byte is detected")
        } finally {
            file.delete()
        }
    }
}
