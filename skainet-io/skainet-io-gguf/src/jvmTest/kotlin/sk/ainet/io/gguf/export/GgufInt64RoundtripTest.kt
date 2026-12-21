package sk.ainet.io.gguf.export

import kotlinx.coroutines.runBlocking
import kotlinx.io.asSource
import kotlinx.io.buffered
import org.junit.Test
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.gguf.GGMLQuantizationType
import sk.ainet.io.gguf.GgufParametersLoader
import sk.ainet.io.gguf.StreamingGgufParametersLoader
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.Int64
import java.nio.file.Files
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

/**
 * An Int64 tensor written to GGUF as I64 and read back as Int64 (#1719): every bit of each
 * integer is kept, by the writer and by both loaders.
 */
class GgufInt64RoundtripTest {

    private val ctx = DirectCpuExecutionContext()

    /** Integers no float holds, and the two ends of the range. */
    private val values = longArrayOf(9_007_199_254_740_993L, -9_007_199_254_740_993L, Long.MIN_VALUE, Long.MAX_VALUE, 0L, 16_777_217L)

    private fun fileBytes(): ByteArray {
        val request = GgufWriteRequest(
            metadata = mapOf(
                "model.name" to "int64",
                "skainet.graph.nodes" to "[]",
                "skainet.graph.edges" to "[]",
                "skainet.graph.format_version" to 1,
                "skainet.tensor.map" to "{\"steps\":\"steps\"}",
                "skainet.tensor.count" to 1,
            ),
            tensors = listOf(GgufTensorEntry("steps", ctx.fromLongArray(Shape(2, 3), values), GGMLQuantizationType.I64, listOf(2, 3))),
            tensorMap = mapOf("steps" to "steps"),
        )
        return GGUFWriter.writeToByteArray(request).second
    }

    private fun check(tensor: Tensor<Int64, Long>, shape: List<Int>) {
        assertEquals<Any>(Int64::class, tensor.dtype)
        assertEquals(shape, tensor.shape.dimensions.toList())
        assertContentEquals(values, tensor.toLongArray())
    }

    @Test
    fun the_streaming_loader_reads_every_bit() {
        val file = Files.createTempFile("int64", ".gguf").toFile().also { it.deleteOnExit() }
        file.writeBytes(fileBytes())
        val loaded = LinkedHashMap<String, Tensor<Int64, Long>>()
        runBlocking {
            StreamingGgufParametersLoader(sourceProvider = { JvmRandomAccessSource.open(file) })
                .load<Int64, Long>(ctx, Int64::class) { name, tensor -> loaded[name] = tensor }
        }
        // Without a requested orientation the loader gives the dimensions in the order of the
        // file, the fastest first, as for every other type; the elements are in the same order.
        check(loaded.getValue("steps"), listOf(3, 2))
    }

    @Test
    @Suppress("DEPRECATION")
    fun the_legacy_loader_reads_every_bit() {
        val bytes = fileBytes()
        val loaded = LinkedHashMap<String, Tensor<Int64, Long>>()
        runBlocking {
            GgufParametersLoader(sourceProvider = { bytes.inputStream().asSource().buffered() })
                .load<Int64, Long>(ctx, Int64::class) { name, tensor -> loaded[name] = tensor }
        }
        check(loaded.getValue("steps"), listOf(3, 2))
    }
}
