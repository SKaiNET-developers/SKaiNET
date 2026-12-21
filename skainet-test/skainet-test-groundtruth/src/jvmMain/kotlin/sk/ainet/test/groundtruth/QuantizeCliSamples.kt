package sk.ainet.test.groundtruth

import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import sk.ainet.io.gguf.GGMLQuantizationType
import sk.ainet.io.gguf.export.GGUFWriter
import sk.ainet.io.gguf.export.GgufTensorEntry
import sk.ainet.io.gguf.export.GgufWriteRequest
import sk.ainet.io.safetensors.SafeTensorsWriter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import java.io.File

/**
 * Writes the input of the `skainet-quantize` readback, and the manifest of what the tool's output
 * must hold.
 *
 * The check has three steps, and this is the first:
 *  1. Here: a small checkpoint as `source.safetensors`, the same tensors as `source.gguf` (F32),
 *     and `expected.json`.
 *  2. `skainet-quantize` turns `source.safetensors` into the GGUF files the manifest names. It
 *     runs as its own process; this module does not depend on the tool.
 *  3. The `readback` command of skainet-ground-truth's `llamacpp` module opens every output with
 *     `gguf-py` and with llama.cpp's own reader. It quantizes the tensors of `source.gguf` itself,
 *     with llama.cpp, and the output must hold exactly those bytes.
 *
 * So the manifest says of every tensor only which type it must have. The values come from
 * llama.cpp, not from SKaiNET.
 *
 * Usage: `QuantizeCliSamples <output directory>`
 */
public object QuantizeCliSamples {

    private const val SOURCE_GGUF = "source.gguf"

    /** The prefix the runs keep dense (`--keep`). */
    public const val KEPT_PREFIX: String = "tok_embeddings"

    private class Source(val name: String, val shape: IntArray, val values: FloatArray)

    /** One run of the tool: its output file, and the type each kind of tensor must come out as. */
    private class Run(val file: String, val quantized: String, val dense: String)

    private val RUNS = listOf(
        Run("quantized-q8_0.gguf", quantized = "Q8_0", dense = "F16"),
        Run("quantized-q4_0.gguf", quantized = "Q4_0", dense = "F16"),
        Run("quantized-q8_0-keep-f32.gguf", quantized = "Q8_0", dense = "F32"),
    )

    @JvmStatic
    public fun main(args: Array<String>) {
        require(args.size == 1) { "usage: QuantizeCliSamples <output directory>" }
        val out = File(args[0]).apply { mkdirs() }
        val sources = sources()

        SystemFileSystem.sink(Path(out.resolve("source.safetensors").path)).buffered().use { sink ->
            SafeTensorsWriter.write(sink) { sources.forEach { tensorF32(it.name, it.shape, it.values) } }
        }

        val factory = DenseTensorDataFactory()
        val entries = sources.map { source ->
            val shape = Shape(*source.shape)
            GgufTensorEntry(source.name, VoidOpsTensor(factory.fromFloatArray(shape, source.values, FP32), FP32::class), GGMLQuantizationType.F32, source.shape.toList())
        }
        val request = GgufWriteRequest(metadata = mapOf("general.name" to "source"), tensors = entries, tensorMap = emptyMap())
        out.resolve(SOURCE_GGUF).writeBytes(GGUFWriter.writeToByteArray(request).second)

        out.resolve("expected.json").writeText(manifest(sources))
        println("skainet-quantize samples written to $out")
    }

    /**
     * A weight matrix of ordinary values, one with the values that are hard to quantize the same
     * way as llama.cpp (halfway between two codes; very small), an embedding table that stays
     * dense, and a bias. All deterministic.
     */
    private fun sources(): List<Source> {
        var state = 0x2545F491
        fun uniform(): Float {
            state = state * 1103515245 + 12345
            return ((state ushr 8) and 0xFFFF) / 65536f
        }
        fun bell(): Float = (uniform() + uniform() + uniform() + uniform() - 2f) * 0.1f

        val edges = FloatArray(4 * 96) { i ->
            val row = i / 96
            val col = i % 96
            when (row) {
                // Every block of 32 has 127 and -127, so its Q8_0 scale is 1 and the rest lies halfway.
                0 -> when (col % 32) {
                    0 -> 127f
                    1 -> -127f
                    else -> (if (col % 2 == 0) 1f else -1f) * ((col * 7) % 126 + 0.5f)
                }
                1 -> bell() * 1.0e-5f           // a block scale among the subnormal half floats
                2 -> -uniform()                 // the largest magnitude is negative
                else -> 0f
            }
        }
        return listOf(
            Source("blk.0.weight", intArrayOf(6, 64), FloatArray(6 * 64) { bell() }),
            Source("blk.1.weight", intArrayOf(4, 96), edges),
            Source("$KEPT_PREFIX.weight", intArrayOf(10, 32), FloatArray(10 * 32) { bell() }),
            Source("blk.0.bias", intArrayOf(6), FloatArray(6) { bell() }),
        )
    }

    /** A matrix is quantized unless its name is kept; everything else stays dense. */
    private fun manifest(sources: List<Source>): String = buildString {
        append("{\"files\":[")
        RUNS.forEachIndexed { r, run ->
            if (r > 0) append(',')
            append("\n  {\"file\":\"").append(run.file).append("\",\"alignment\":32,\"tensors\":[")
            sources.forEachIndexed { s, source ->
                val quantized = source.shape.size == 2 && !source.name.startsWith(KEPT_PREFIX)
                if (s > 0) append(',')
                append("\n    {\"name\":\"").append(source.name)
                append("\",\"type\":\"").append(if (quantized) run.quantized else run.dense)
                append("\",\"shape\":").append(source.shape.joinToString(",", "[", "]"))
                append(",\"values\":{\"quantized_from\":{\"file\":\"").append(SOURCE_GGUF)
                append("\",\"tensor\":\"").append(source.name).append("\"}}}")
            }
            append("]}")
        }
        append("\n]}\n")
    }
}
