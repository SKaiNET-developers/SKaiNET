package sk.ainet.test.groundtruth

import sk.ainet.io.gguf.GGMLQuantizationType
import sk.ainet.io.gguf.export.GGUFWriter
import sk.ainet.io.gguf.export.GgufTensorEntry
import sk.ainet.io.gguf.export.GgufWriteRequest
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import java.io.File

/**
 * Writes GGUF files with [GGUFWriter] for the readers of llama.cpp to read back, and a manifest
 * of what they must find (`expected.json`).
 *
 * This is the opposite direction of the other reference checks: there a reference writes and
 * SKaiNET reads; here SKaiNET writes and the reference reads. The readers are the `readback`
 * command of skainet-ground-truth's `llamacpp` module: `gguf-py`, and llama.cpp's own C reader.
 *
 * Every tensor holds 0, 1, 2, ... in row-major order, so the manifest names a shape and nothing
 * else. Shapes are the tensor's own, slowest-changing dimension first, as NumPy prints them.
 *
 * Usage: `GgufWriterSamples <output directory>`
 */
public object GgufWriterSamples {

    private val shapes: Map<String, List<Int>> = linkedMapOf(
        "rank1" to listOf(5),
        "rank2" to listOf(2, 3),
        "rank3" to listOf(2, 3, 4),
        "rank4" to listOf(2, 3, 4, 5),
    )

    @JvmStatic
    public fun main(args: Array<String>) {
        require(args.size == 1) { "usage: GgufWriterSamples <output directory>" }
        val out = File(args[0]).apply { mkdirs() }

        write(out.resolve("writer-default.gguf"), alignment = 32)
        write(out.resolve("writer-alignment-64.gguf"), alignment = 64)
        out.resolve("expected.json").writeText(
            manifest(listOf("writer-default.gguf" to 32, "writer-alignment-64.gguf" to 64))
        )
        println("GGUF writer samples written to $out")
    }

    private fun write(file: File, alignment: Int) {
        val factory = DenseTensorDataFactory()
        val entries = shapes.map { (name, dims) ->
            val shape = Shape(*dims.toIntArray())
            val values = FloatArray(shape.volume) { it.toFloat() }
            GgufTensorEntry(name, VoidOpsTensor(factory.fromFloatArray(shape, values, FP32), FP32::class), GGMLQuantizationType.F32, dims)
        }
        val request = GgufWriteRequest(
            metadata = mapOf("general.architecture" to "skainet-writer-sample", "general.name" to file.nameWithoutExtension),
            tensors = entries,
            tensorMap = emptyMap(),
        )
        val options = sk.ainet.io.gguf.export.GGUFWriteOptions(alignment = alignment)
        file.writeBytes(GGUFWriter.writeToByteArray(request, options).second)
    }

    private fun manifest(files: List<Pair<String, Int>>): String = buildString {
        append("{\"files\":[")
        files.forEachIndexed { f, (name, alignment) ->
            if (f > 0) append(',')
            append("\n  {\"file\":\"").append(name).append("\",\"alignment\":").append(alignment).append(",\"tensors\":[")
            shapes.entries.forEachIndexed { t, (tensor, dims) ->
                if (t > 0) append(',')
                append("\n    {\"name\":\"").append(tensor).append("\",\"type\":\"F32\",\"shape\":")
                append(dims.joinToString(",", "[", "]")).append(",\"values\":\"ramp\"}")
            }
            append("]}")
        }
        append("\n]}\n")
    }
}
