package sk.ainet.test.groundtruth

import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem
import sk.ainet.io.safetensors.SafeTensorsWriter
import java.io.File

/**
 * Writes SafeTensors files with [SafeTensorsWriter] for the `safetensors` library to read back,
 * and a manifest of what it must find (`expected.json`).
 *
 * SKaiNET writes, the reference reads: the `stref.readback` command of skainet-ground-truth's
 * `pytorch` module opens every file with the `safetensors` library and with PyTorch. Most tensors
 * hold 0, 1, 2, ... so the manifest names a dtype and a shape and nothing else. The tensor the
 * writer converts from FP32 to F16 is held to what NumPy and PyTorch convert the same FP32
 * values to; those are handed over in [SOURCE].
 *
 * Usage: `SafeTensorsWriterSamples <output directory>`
 */
public object SafeTensorsWriterSamples {

    private const val SOURCE = "source.safetensors"
    private const val SOURCE_TENSOR = "values"

    /** FP32 bit patterns a conversion to a 16-bit float has to round, and the edges of F16. */
    private val edges = intArrayOf(
        0x3FFFFFFF,             // just below 2: rounds up into the next power of two
        0x3F801000, 0x3F803000, // ties between two half floats: to the even one, down and up
        0x3DCCCCCD,             // 0.1
        0xBEAAAAAB.toInt(),     // -1/3
        0x40490FDB,             // pi
        0x477FE000, 0x477FF000, // the largest half float, and halfway to the step after it
        0x33000000, 0x33000001, // half the smallest half subnormal, and just above
        0x38800000, 0x387FC000, // the smallest normal half float, and a subnormal
        0x00000001,             // the smallest FP32 subnormal
        0x7F7FFFFF,             // the largest FP32
        0x00000000, 0x80000000.toInt(), 0x7F800000, 0xFF800000.toInt(), // zeros and infinities
    )

    /** The edges, then values of ordinary size from a fixed sequence. */
    private fun sourceValues(): FloatArray {
        var state = 1722L
        val ordinary = FloatArray(256) {
            state = (state * 6364136223846793005L + 1442695040888963407L)
            ((state ushr 40).toInt() / (1 shl 24).toFloat() - 0.5f) * 8f
        }
        return FloatArray(edges.size) { Float.fromBits(edges[it]) } + ordinary
    }

    private val metadata: Map<String, String> = linkedMapOf(
        "format" to "pt",
        "escaped" to "quote \" backslash \\ newline \n tab \t control \u0001",
        "unicode" to "žluťoučký kůň 日本語 \uD83D\uDD11",
        "json" to "{\"nested\": [1, 2, {\"a\": \"}\"}]}",
        "empty" to "",
    )

    /** One tensor of a file: what the manifest says about it, and how the writer is given it. */
    private class Sample(
        val name: String,
        val dtype: String,
        val shape: List<Long>,
        val values: String,
        val add: SafeTensorsWriter.(name: String, shape: List<Long>, count: Int) -> Unit,
    )

    private const val RAMP = "\"ramp\""
    private const val CONVERTED = "{\"converted_from\":{\"file\":\"$SOURCE\",\"tensor\":\"$SOURCE_TENSOR\"}}"

    private fun dtypes(source: FloatArray): List<Sample> {
        val n = listOf(source.size.toLong())
        return listOf(
            Sample("f32", "F32", listOf(2, 3), RAMP) { name, shape, count -> tensorF32(name, shape, FloatArray(count) { it.toFloat() }) },
            Sample("f64", "F64", listOf(3), RAMP) { name, shape, count -> tensorF64(name, shape, DoubleArray(count) { it.toDouble() }) },
            Sample("f16", "F16", listOf(2, 3), RAMP) { name, shape, count -> tensorF16(name, shape, FloatArray(count) { it.toFloat() }) },
            Sample("bf16", "BF16", listOf(2, 3), RAMP) { name, shape, count -> tensorBF16(name, shape, FloatArray(count) { it.toFloat() }) },
            Sample("i8", "I8", listOf(4), RAMP) { name, shape, count -> tensorI8(name, shape, ByteArray(count) { it.toByte() }) },
            Sample("u8", "U8", listOf(4), RAMP) { name, shape, count -> tensorU8(name, shape, ByteArray(count) { it.toByte() }) },
            Sample("i16", "I16", listOf(2, 2), RAMP) { name, shape, count -> tensorI16(name, shape, ShortArray(count) { it.toShort() }) },
            Sample("u16", "U16", listOf(3), RAMP) { name, shape, count -> tensorU16(name, shape, ShortArray(count) { it.toShort() }) },
            Sample("i32", "I32", listOf(2, 3, 4), RAMP) { name, shape, count -> tensorI32(name, shape, IntArray(count) { it }) },
            Sample("u32", "U32", listOf(3), RAMP) { name, shape, count -> tensorU32(name, shape, IntArray(count) { it }) },
            Sample("i64", "I64", listOf(5), RAMP) { name, shape, count -> tensorI64(name, shape, LongArray(count) { it.toLong() }) },
            Sample("u64", "U64", listOf(2), RAMP) { name, shape, count -> tensorU64(name, shape, LongArray(count) { it.toLong() }) },
            Sample("bool", "BOOL", listOf(5), RAMP) { name, shape, count -> tensorBool(name, shape, BooleanArray(count) { it % 2 == 1 }) },
            // The conversion from FP32. Not BF16: SafeTensorsWriter truncates there by decision
            // (Bf16Codec), where PyTorch rounds to nearest, so the two differ for about every
            // second value. The BF16 ramp above is exact either way.
            Sample("converted.f16", "F16", n, CONVERTED) { name, shape, _ -> tensorF16(name, shape, source) },
            // Shapes a writer meets rarely: a scalar, a tensor without elements, four dimensions.
            Sample("shape.scalar", "F32", emptyList(), RAMP) { name, shape, count -> tensorF32(name, shape, FloatArray(count) { it.toFloat() }) },
            Sample("shape.empty", "I32", listOf(0, 4), RAMP) { name, shape, count -> tensorI32(name, shape, IntArray(count) { it }) },
            Sample("shape.rank4", "F32", listOf(1, 2, 3, 4), RAMP) { name, shape, count -> tensorF32(name, shape, FloatArray(count) { it.toFloat() }) },
            // Names the header has to escape.
            Sample("name with space", "U8", listOf(1), RAMP) { name, shape, count -> tensorU8(name, shape, ByteArray(count)) },
            Sample("quote \" and backslash \\", "U8", listOf(1), RAMP) { name, shape, count -> tensorU8(name, shape, ByteArray(count)) },
            Sample("tab\tand control \u0001", "U8", listOf(1), RAMP) { name, shape, count -> tensorU8(name, shape, ByteArray(count)) },
            Sample("ключ/鍵/\uD83D\uDD11", "U8", listOf(1), RAMP) { name, shape, count -> tensorU8(name, shape, ByteArray(count)) },
        )
    }

    private val plain: List<Sample> = listOf(
        Sample("weight", "F32", listOf(2, 2), RAMP) { name, shape, count -> tensorF32(name, shape, FloatArray(count) { it.toFloat() }) },
    )

    @JvmStatic
    public fun main(args: Array<String>) {
        require(args.size == 1) { "usage: SafeTensorsWriterSamples <output directory>" }
        val out = File(args[0]).apply { mkdirs() }
        val source = sourceValues()

        write(out.resolve(SOURCE), emptyMap()) { tensorF32(SOURCE_TENSOR, listOf(source.size.toLong()), source) }
        val files = listOf(
            Triple("writer-dtypes.safetensors", metadata, dtypes(source)),
            Triple("writer-no-metadata.safetensors", emptyMap(), plain),
        )
        for ((file, meta, samples) in files) {
            write(out.resolve(file), meta) {
                for (s in samples) s.add(this, s.name, s.shape, s.shape.fold(1L) { a, b -> a * b }.toInt())
            }
        }
        out.resolve("expected.json").writeText(manifest(files))
        println("wrote ${files.size} SafeTensors files, $SOURCE and expected.json to $out")
    }

    private fun write(file: File, metadata: Map<String, String>, tensors: SafeTensorsWriter.() -> Unit) {
        SystemFileSystem.sink(Path(file.absolutePath)).buffered().use { sink ->
            SafeTensorsWriter.write(sink) {
                metadata.forEach { (key, value) -> metadata(key, value) }
                tensors()
            }
        }
    }

    private fun manifest(files: List<Triple<String, Map<String, String>, List<Sample>>>): String = buildString {
        append("{\"files\":[")
        files.forEachIndexed { f, (file, meta, samples) ->
            if (f > 0) append(',')
            append("\n  {\"file\":").append(json(file)).append(",\"metadata\":{")
            append(meta.entries.joinToString(",") { json(it.key) + ":" + json(it.value) })
            append("},\"tensors\":[")
            samples.forEachIndexed { s, sample ->
                if (s > 0) append(',')
                append("\n    {\"name\":").append(json(sample.name))
                append(",\"dtype\":\"").append(sample.dtype)
                append("\",\"shape\":").append(sample.shape.joinToString(",", "[", "]"))
                append(",\"values\":").append(sample.values).append('}')
            }
            append("]}")
        }
        append("\n]}\n")
    }

    /** A JSON string. Written here, not by the writer under test, so that the two cannot agree by sharing a mistake. */
    private fun json(text: String): String = buildString {
        append('"')
        for (c in text) {
            when {
                c == '"' -> append("\\\"")
                c == '\\' -> append("\\\\")
                c < ' ' -> append("\\u").append(c.code.toString(16).padStart(4, '0'))
                else -> append(c)
            }
        }
        append('"')
    }
}
