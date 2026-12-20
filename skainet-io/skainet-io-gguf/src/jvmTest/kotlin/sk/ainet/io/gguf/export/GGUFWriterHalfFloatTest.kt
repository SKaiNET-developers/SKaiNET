package sk.ainet.io.gguf.export

import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.gguf.GGMLQuantizationType
import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * An F16 tensor holds the half floats ggml writes for the same values: rounded to nearest, a tie
 * to the even neighbour. The comparison with llama.cpp itself is `checkQuantizeCliReadback` of
 * `skainet-test-groundtruth`; these are the values the writer once got wrong.
 */
class GGUFWriterHalfFloatTest {

    private fun halves(vararg values: Float): List<Int> {
        val tensor = VoidOpsTensor(DenseTensorDataFactory().fromFloatArray(Shape(values.size), values, FP32), FP32::class)
        val request = GgufWriteRequest(
            metadata = emptyMap(),
            tensors = listOf(GgufTensorEntry("t", tensor, GGMLQuantizationType.F16, listOf(values.size))),
            tensorMap = emptyMap(),
        )
        val file = Files.createTempFile("skainet-f16", ".gguf").toFile().also { it.deleteOnExit() }
        file.writeBytes(GGUFWriter.writeToByteArray(request).second)
        val bytes = JvmRandomAccessSource.open(file).use { src ->
            StreamingGGUFReader.open(src).use { r -> r.loadTensorData(r.tensors.single()) }
        }
        return List(values.size) { (bytes[2 * it].toInt() and 0xFF) or ((bytes[2 * it + 1].toInt() and 0xFF) shl 8) }
    }

    @Test
    fun aMantissaThatRoundsUpCarriesIntoTheExponent() {
        // The float below 2 is nearer to 2 than to the half float below 2. It was written as 1.
        assertEquals(listOf(0x4000), halves(Float.fromBits(0x3FFFFFFF)))
    }

    @Test
    fun aTieGoesToTheEvenNeighbour() {
        // Halfway between the half floats 0x3C00 and 0x3C01, and between 0x3C01 and 0x3C02.
        assertEquals(listOf(0x3C00, 0x3C02), halves(1f + 1f / 2048f, 1f + 3f / 2048f))
    }

    @Test
    fun ordinaryValuesAreExact() {
        assertEquals(listOf(0x0000, 0x3C00, 0xC000, 0x3800, 0x7C00), halves(0f, 1f, -2f, 0.5f, 1.0e6f))
    }
}
