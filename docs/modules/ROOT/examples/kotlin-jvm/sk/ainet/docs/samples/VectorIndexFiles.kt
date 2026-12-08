package sk.ainet.docs.samples

import sk.ainet.index.turbovec.IdMapIndex
import sk.ainet.index.turbovec.IndexFormatException
import java.io.File

/**
 * A quantized vector index in a file. The regions are included into `how-to/vector-index.adoc`
 * and `how-to/vector-index-with-rust.adoc`; `VectorIndexFilesTest` runs them.
 */
object VectorIndexFiles {

    // tag::write[]
    fun write(index: IdMapIndex, file: File) {
        file.writeBytes(index.toBytes())
    }
    // end::write[]

    // tag::read[]
    /** Returns null when the file is not a valid index image. */
    fun read(file: File): IdMapIndex? =
        try {
            IdMapIndex.fromBytes(file.readBytes())
        } catch (e: IndexFormatException) {
            println("${file.name}: ${e.message}")
            null
        }
    // end::read[]
}
