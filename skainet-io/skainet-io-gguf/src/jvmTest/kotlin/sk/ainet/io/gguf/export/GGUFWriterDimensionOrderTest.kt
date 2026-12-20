package sk.ainet.io.gguf.export

import kotlinx.coroutines.runBlocking
import sk.ainet.context.DefaultDataExecutionContext
import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.gguf.GGMLQuantizationType
import sk.ainet.io.gguf.I2sGgufLayout
import sk.ainet.io.gguf.StreamingGGUFReader
import sk.ainet.io.gguf.StreamingGgufParametersLoader
import sk.ainet.lang.memory.plan.WeightForm
import sk.ainet.lang.memory.plan.WeightShapeOrientation
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

/**
 * GGUF lists a tensor's dimensions fastest-changing first, the reverse of the tensor's own shape
 * (#1672). The payload is row-major in both views. The official readers are held to the same
 * files by the `checkGgufWriterReadback` task of `skainet-test-groundtruth`.
 */
class GGUFWriterDimensionOrderTest {

    private val shapes = linkedMapOf(
        "bias" to listOf(5),
        "weight" to listOf(2, 3),
        "kernel" to listOf(2, 3, 4, 5),
    )

    private fun ramp(n: Int) = FloatArray(n) { it.toFloat() }

    private fun written(): File {
        val factory = DenseTensorDataFactory()
        val entries = shapes.map { (name, dims) ->
            val shape = Shape(*dims.toIntArray())
            val tensor = VoidOpsTensor(factory.fromFloatArray(shape, ramp(shape.volume), FP32), FP32::class)
            GgufTensorEntry(name, tensor, GGMLQuantizationType.F32, dims)
        }
        val request = GgufWriteRequest(metadata = mapOf("general.name" to "dims"), tensors = entries, tensorMap = emptyMap())
        return temp(GGUFWriter.writeToByteArray(request).second)
    }

    private fun temp(bytes: ByteArray): File =
        Files.createTempFile("skainet-dims", ".gguf").toFile().also { it.deleteOnExit(); it.writeBytes(bytes) }

    private fun fileDims(f: File): Map<String, List<Int>> =
        JvmRandomAccessSource.open(f).use { src ->
            StreamingGGUFReader.open(src).use { r -> r.tensors.associate { t -> t.name to t.shape.map { it.toInt() } } }
        }

    private fun load(f: File, orientation: WeightShapeOrientation): Map<String, Tensor<FP32, Float>> {
        val loaded = LinkedHashMap<String, Tensor<FP32, Float>>()
        runBlocking {
            StreamingGgufParametersLoader(
                sourceProvider = { JvmRandomAccessSource.open(f) },
                weightForm = WeightForm(shape = orientation),
            ).load<FP32, Float>(DefaultDataExecutionContext(), FP32::class) { name, tensor -> loaded[name] = tensor }
        }
        return loaded
    }

    @Test
    fun theFileListsDimensionsFastestChangingFirst() {
        val dims = fileDims(written())
        assertEquals(listOf(5), dims["bias"])
        assertEquals(listOf(3, 2), dims["weight"])
        assertEquals(listOf(5, 4, 3, 2), dims["kernel"])
    }

    @Test
    fun thePayloadStaysRowMajor() {
        val f = written()
        JvmRandomAccessSource.open(f).use { src ->
            StreamingGGUFReader.open(src).use { r ->
                for (t in r.tensors) {
                    val floats = ByteBuffer.wrap(r.loadTensorData(t)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    assertContentEquals(ramp(floats.remaining()), FloatArray(floats.remaining()) { floats.get(it) }, t.name)
                }
            }
        }
    }

    @Test
    fun outInLoadsTheTensorsOwnShapeForEveryRank() {
        val loaded = load(written(), WeightShapeOrientation.OUT_IN)
        for ((name, dims) in shapes) {
            val tensor = loaded.getValue(name)
            assertEquals(dims, tensor.shape.dimensions.toList(), name)
            assertContentEquals(ramp(tensor.shape.volume), tensor.data.copyToFloatArray(), name)
        }
    }

    @Test
    fun asStoredLoadsTheFilesDimensionList() {
        val loaded = load(written(), WeightShapeOrientation.AS_STORED)
        for ((name, dims) in shapes) assertEquals(dims.reversed(), loaded.getValue(name).shape.dimensions.toList(), name)
    }

    @Test
    fun aConvertedFileKeepsTheDimensionsOfItsSource() {
        val source = written()
        val request = JvmRandomAccessSource.open(source).use { I2sAotConverter.convert(it, I2sGgufLayout.GROUP_128) }
        val converted = temp(GGUFWriter.writeToByteArray(request).second)
        assertEquals(fileDims(source), fileDims(converted))
    }

    @Test
    fun theDataSectionEndsOnAnAlignmentBoundary() {
        // "kernel" is last and has 480 bytes, which is no multiple of 64.
        val factory = DenseTensorDataFactory()
        val shape = Shape(2, 3, 4, 5)
        val tensor = VoidOpsTensor(factory.fromFloatArray(shape, ramp(shape.volume), FP32), FP32::class)
        val request = GgufWriteRequest(
            metadata = emptyMap(),
            tensors = listOf(GgufTensorEntry("kernel", tensor, GGMLQuantizationType.F32, shape.dimensions.toList())),
            tensorMap = emptyMap(),
        )
        val f = temp(GGUFWriter.writeToByteArray(request, GGUFWriteOptions(alignment = 64)).second)
        val dataOffset = JvmRandomAccessSource.open(f).use { src -> StreamingGGUFReader.open(src).use { it.dataOffset } }
        assertEquals(dataOffset.toLong() + 512, f.length())
    }

    @Test
    fun theFileNamesTheWriterRevision() {
        val revision = JvmRandomAccessSource.open(written()).use { src ->
            StreamingGGUFReader.open(src).use { it.fields[GGUFWriter.WRITER_REVISION_KEY] }
        }
        assertEquals(GGUFWriter.WRITER_REVISION, revision)
    }
}
