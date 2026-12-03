package sk.ainet.test.groundtruth

import java.io.File
import kotlin.system.exitProcess

/**
 * Writes the llama.cpp dequantization reference of `skainet-io-gguf` from the fixtures of
 * suite TS-101 in `skainet-ground-truth/llamacpp`:
 *
 *  - the constant tables the decoders index, as `GgufIqTables.kt` in commonMain,
 *  - raw IQ and MXFP4 blocks with the floats llama.cpp decodes from them, as
 *    `GgufIqDequantReference.kt` in commonTest, and
 *  - the same for the other quantized types, as `GgufQuantDequantReference.kt` there.
 *
 * The suite builds a C program against llama.cpp's own `ggml-quants.c`; nothing is
 * transcribed by hand, there or here. The fixtures hold bytes and float bit patterns, and
 * both are written as they are, so the Kotlin files are the same on every machine and
 * [check] compares them exactly.
 */
public object DequantReferenceExporter {

    private const val SUITE = "TS-101"
    private const val EXPORT_TASK = ":skainet-test:skainet-test-groundtruth:exportDequantReference"
    private const val PACKAGE_PATH = "kotlin/sk/ainet/io/gguf/dequant"
    private const val HEX_WIDTH = 96

    /** The types of `GgufIqDequantReference.kt`; every other type goes to `GgufQuantDequantReference.kt`. */
    private val IQ_FILE_TYPES = setOf(
        "MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS",
    )

    /** C table name -> (Kotlin name, what an entry is). */
    private val TABLES: Map<String, Pair<String, String>> = mapOf(
        "kmask_iq2xs" to ("KMASK_IQ2XS" to "bit `j` of a sign byte: `1 shl j`"),
        "ksigns_iq2xs" to ("KSIGNS_IQ2XS" to "7-bit sign index -> 8 sign bits (the 8th bit makes the number of minus signs even)"),
        "iq2xxs_grid" to ("IQ2XXS_GRID" to "8 magnitudes per entry (values 8, 25, 43)"),
        "iq2xs_grid" to ("IQ2XS_GRID" to "8 magnitudes per entry (values 8, 25, 43)"),
        "iq2s_grid" to ("IQ2S_GRID" to "8 magnitudes per entry (values 8, 25, 43)"),
        "iq3xxs_grid" to ("IQ3XXS_GRID" to "4 magnitudes per entry"),
        "iq3s_grid" to ("IQ3S_GRID" to "4 magnitudes per entry"),
        "iq1s_grid" to ("IQ1S_GRID" to "8 signed values per entry (-1, 0, 1)"),
        "kvalues_mxfp4" to ("KVALUES_MXFP4" to "4-bit code -> twice the E2M1 value"),
        "kvalues_iq4nl" to ("KVALUES_IQ4NL" to "4-bit code -> non-linear level"),
    )

    private class Table(val name: String, val entries: Int, val entryBytes: Int, val signed: Boolean, val hex: String)

    private class BlockCase(val name: String, val description: String, val blocks: Int, val bytesHex: String, val f32leHex: String)

    private class QuantType(val name: String, val blockBytes: Int, val blockElements: Int, val cases: List<BlockCase>)

    private class Reference(val commit: String, val iq1Delta: Float, val tables: List<Table>, val types: List<QuantType>)

    /** The three files, as path below `skainet-io-gguf/src` -> content. */
    public fun render(cases: List<GroundTruthTestCase>): Map<String, String> {
        val reference = read(cases)
        return mapOf(
            "commonMain/$PACKAGE_PATH/GgufIqTables.kt" to tables(reference),
            "commonTest/$PACKAGE_PATH/GgufIqDequantReference.kt" to iqReference(reference),
            "commonTest/$PACKAGE_PATH/GgufQuantDequantReference.kt" to quantReference(reference),
        )
    }

    /**
     * `export <resultsDir> <skainet-io-gguf/src>` writes the files; `check` with the same
     * arguments fails when a file is not what the fixtures give.
     */
    @JvmStatic
    public fun main(args: Array<String>) {
        require(args.size == 3) { "usage: export|check <resultsDir> <skainet-io-gguf/src>" }
        val resultsDir = File(args[1])
        val sourceDir = File(args[2])
        require(File(resultsDir, SUITE).isDirectory) {
            "No $SUITE fixtures in $resultsDir: generate them first (generateDequantFixtures)"
        }
        val files = render(GroundTruthLoader.loadTestSuite(resultsDir, SUITE))
        when (args[0]) {
            "export" -> files.forEach { (path, content) ->
                File(sourceDir, path).writeText(content)
                println("Exported $SUITE to ${File(sourceDir, path)}")
            }
            "check" -> {
                val stale = files.filter { (path, content) ->
                    File(sourceDir, path).takeIf { it.isFile }?.readText() != content
                }.keys
                if (stale.isNotEmpty()) {
                    stale.forEach { System.err.println("${File(sourceDir, it)} is not the export of $SUITE") }
                    System.err.println("Run ./gradlew --no-configuration-cache $EXPORT_TASK and commit the result.")
                    exitProcess(1)
                }
                println("${files.size} dequantization reference file(s) match $SUITE")
            }
            else -> throw IllegalArgumentException("unknown mode '${args[0]}': use export or check")
        }
    }

    // ---- reading the fixtures -------------------------------------------------------------

    private fun read(cases: List<GroundTruthTestCase>): Reference {
        val commits = cases.map { it.string("llama_cpp_commit") }.toSet()
        require(commits.size == 1) { "$SUITE: the fixtures come from more than one llama.cpp commit: $commits" }

        val tables = cases.filter { it.operationName.startsWith("table.") }
            .sortedBy { it.int("order") }
            .map { case ->
                val (entries, entryBytes) = case.expectedOutput.shape.dimensions.let { it[0] to it[1] }
                Table(
                    name = case.operationName.removePrefix("table."),
                    entries = entries,
                    entryBytes = entryBytes,
                    signed = case.int("signed") == 1,
                    hex = hexOfBytes(case.expectedOutput),
                )
            }
        val unknown = tables.map { it.name } - TABLES.keys
        require(unknown.isEmpty()) { "$SUITE: table(s) $unknown have no Kotlin name here" }

        val delta = cases.single { it.operationName == "constant.iq1_delta" }.expectedOutput.data.single()

        val types = cases.filter { it.operationName.startsWith("dequantize.") }
            .sortedBy { it.int("order") }
            .groupBy { it.operationName.removePrefix("dequantize.") }   // keeps the order of first use
            .map { (type, ofType) ->
                val blockBytes = ofType.map { it.int("block_bytes") }.distinct().single()
                val blockElements = ofType.map { it.int("block_elements") }.distinct().single()
                QuantType(type, blockBytes, blockElements, ofType.map { case ->
                    val blocks = case.inputs.getValue("input_0")
                    require(blocks.shape.dimensions.contentEquals(intArrayOf(blocks.shape.dimensions[0], blockBytes))) {
                        "${case.sourcePath}: input_0 must be [blocks, $blockBytes], found ${blocks.shape}"
                    }
                    BlockCase(
                        name = case.string("case"),
                        description = case.description,
                        blocks = blocks.shape.dimensions[0],
                        bytesHex = hexOfBytes(blocks),
                        f32leHex = hexOfFloats(case.expectedOutput),
                    )
                })
            }
        return Reference(commits.single(), delta, tables, types)
    }

    private fun GroundTruthTestCase.int(name: String): Int =
        (rawOpParams[name] as? Number)?.toInt() ?: error("$sourcePath: op.$name is missing")

    private fun GroundTruthTestCase.string(name: String): String =
        rawOpParams[name] as? String ?: error("$sourcePath: op.$name is missing")

    /** An I8 tensor holds bytes; the loader hands them over as floats. */
    private fun hexOfBytes(tensor: GroundTruthTensor): String = buildString(tensor.size * 2) {
        for (value in tensor.data) append(hexByte(value.toInt() and 0xFF))
    }

    /** The bit pattern of every float, little-endian: a NaN keeps its payload. */
    private fun hexOfFloats(tensor: GroundTruthTensor): String = buildString(tensor.size * 8) {
        for (value in tensor.data) {
            val bits = value.toRawBits()
            for (shift in intArrayOf(0, 8, 16, 24)) append(hexByte((bits ushr shift) and 0xFF))
        }
    }

    private fun hexByte(value: Int): String = value.toString(16).padStart(2, '0')

    private fun bytesOf(hex: String): ByteArray = ByteArray(hex.length / 2) { hex.substring(2 * it, 2 * it + 2).toInt(16).toByte() }

    private fun fnv1a32(data: ByteArray): Long {
        var h = 0x811C9DC5L
        for (b in data) h = ((h xor (b.toLong() and 0xFF)) * 0x01000193L) and 0xFFFFFFFFL
        return h
    }

    // ---- writing Kotlin -------------------------------------------------------------------

    /** A Kotlin string expression for [hex], split into lines of [HEX_WIDTH] characters. */
    private fun kotlinHex(hex: String, indent: String): String =
        (hex.chunked(HEX_WIDTH).ifEmpty { listOf("") }).joinToString(" +\n$indent") { "\"$it\"" }

    private fun generatedBy(what: String): List<String> = listOf(
        " * GENERATED from suite $SUITE of `skainet-ground-truth/llamacpp` by",
        " * `./gradlew $EXPORT_TASK`:",
        " * $what",
    )

    private fun tables(reference: Reference): String {
        val lines = mutableListOf(
            "package sk.ainet.io.gguf.dequant",
            "",
            "/**",
            " * The constant tables llama.cpp's IQ1/IQ2/IQ3/IQ4 and MXFP4 decoders index (#1409).",
            " *",
        )
        lines += generatedBy("the tables of `ggml/src/ggml-common.h` of llama.cpp (MIT license,")
        lines += listOf(
            " * Copyright (c) 2023-2026 The ggml authors), commit `${reference.commit}`.",
            " * Do not edit by hand.",
            " *",
            " * Every table is the bytes a little-endian C program reads through",
            " * `(const uint8_t *)(table + i)`: entry `i`, element `j` is `TABLE[i * entryBytes + j]`.",
            " * llama.cpp declares the grids as `uint64_t` / `uint32_t` only to pack 8 / 4 small values",
            " * into one literal. Unsigned tables need `.toInt() and 0xFF`; `IQ1S_GRID` and the two",
            " * `KVALUES_*` tables are signed and are read as they are.",
            " *",
            " * The tables decode lazily, so a model that uses none of these formats pays nothing.",
            " */",
            "internal object GgufIqTables {",
            "",
            "    /** `IQ1S_DELTA` / `IQ1M_DELTA`: the shift added to every IQ1 grid value before scaling. */",
            "    const val IQ1_DELTA: Float = ${reference.iq1Delta}f",
            "",
        )
        for (t in reference.tables) {
            val (kotlinName, what) = TABLES.getValue(t.name)
            val signed = if (t.signed) "signed" else "unsigned"
            lines += listOf(
                "    /** `${t.name}`: ${t.entries} entries of ${t.entryBytes} $signed byte(s); $what. */",
                "    val $kotlinName: ByteArray by lazy {",
                "        decode(",
                "            " + kotlinHex(t.hex, "            "),
                "        )",
                "    }",
                "",
            )
        }
        lines += listOf(
            "    private fun decode(hex: String): ByteArray =",
            "        ByteArray(hex.length / 2) { i -> ((digit(hex[2 * i]) shl 4) or digit(hex[2 * i + 1])).toByte() }",
            "",
            "    private fun digit(c: Char): Int = if (c <= '9') c - '0' else c - 'a' + 10",
            "}",
            "",
        )
        return lines.joinToString("\n")
    }

    private fun iqReference(reference: Reference): String {
        val types = reference.types.filter { it.name in IQ_FILE_TYPES }
        val lines = mutableListOf(
            "package sk.ainet.io.gguf.dequant",
            "",
            "import sk.ainet.io.gguf.GGMLQuantizationType",
            "",
            "/**",
            " * Raw GGUF blocks and the floats llama.cpp decodes from them (#1409).",
            " *",
        )
        lines += generatedBy("a C harness linked against `ggml/src/ggml-quants.c` of llama.cpp,")
        lines += listOf(
            " * commit `${reference.commit}`.",
            " * Do not edit by hand.",
            " *",
            " * [Case.bytes] are whole blocks as they lie in a GGUF file; [Case.expected] is the result of",
            " * `dequantize_row_*`, compiled without fast-math and without FMA contraction. A decoder is",
            " * correct when it reproduces every float bit for bit (compare `toRawBits()`), which also fixes",
            " * the order of the floating-point operations.",
            " *",
            " * Cases per type: `random` (arbitrary bytes, finite block scale), `extremes` (a block of 0x00",
            " * and a block of 0xff), `quantized` (what llama.cpp's quantizer writes for a fixed signal) and,",
            " * for MXFP4, `exponent_limits`.",
            " */",
            "internal object GgufIqDequantReference {",
            "",
            "    const val LLAMA_CPP_COMMIT: String = \"${reference.commit}\"",
            "",
            "    /** FNV-1a (32 bit) of each table in [GgufIqTables], computed from the harness output. */",
            "    val TABLE_CHECKSUMS: Map<String, Pair<Int, Long>> = mapOf(",
        )
        for (t in reference.tables) {
            val raw = bytesOf(t.hex)
            val checksum = fnv1a32(raw).toString(16).uppercase().padStart(8, '0')
            lines += "        \"${TABLES.getValue(t.name).first}\" to (${raw.size} to 0x${checksum}L),"
        }
        lines += listOf(
            "    )",
            "",
            "    class Case(val name: String, val description: String, val blocks: Int, private val bytesHex: String, private val f32leHex: String) {",
            "        /** The raw blocks. */",
            "        val bytes: ByteArray get() = unhex(bytesHex)",
            "",
            "        /** The bit patterns of the expected floats. */",
            "        val expectedBits: IntArray",
            "            get() {",
            "                val b = unhex(f32leHex)",
            "                return IntArray(b.size / 4) { i ->",
            "                    (b[4 * i].toInt() and 0xFF) or ((b[4 * i + 1].toInt() and 0xFF) shl 8) or",
            "                        ((b[4 * i + 2].toInt() and 0xFF) shl 16) or ((b[4 * i + 3].toInt() and 0xFF) shl 24)",
            "                }",
            "            }",
            "",
            "        val expected: FloatArray get() = expectedBits.let { bits -> FloatArray(bits.size) { Float.fromBits(bits[it]) } }",
            "    }",
            "",
            "    class TypeReference(val type: GGMLQuantizationType, val blockBytes: Int, val blockElements: Int, val cases: List<Case>)",
            "",
            "    val ALL: List<TypeReference> by lazy { listOf(" + types.joinToString(", ") { it.name.lowercase() } + ") }",
            "",
            "    private fun unhex(hex: String): ByteArray =",
            "        ByteArray(hex.length / 2) { i -> ((digit(hex[2 * i]) shl 4) or digit(hex[2 * i + 1])).toByte() }",
            "",
            "    private fun digit(c: Char): Int = if (c <= '9') c - '0' else c - 'a' + 10",
            "",
        )
        lines += typeBlocks(types, "TypeReference", "Case")
        lines += listOf("}", "")
        return lines.joinToString("\n")
    }

    private fun quantReference(reference: Reference): String {
        val types = reference.types.filter { it.name !in IQ_FILE_TYPES }
        val ref = "GgufIqDequantReference.TypeReference"
        val lines = mutableListOf(
            "package sk.ainet.io.gguf.dequant",
            "",
            "import sk.ainet.io.gguf.GGMLQuantizationType",
            "",
            "/**",
            " * Raw GGUF blocks and the floats llama.cpp decodes from them, for the legacy, K-quant,",
            " * ternary and ggml-1.0 types (NVFP4, Q1_0, Q2_0, F8_E4M3). The IQ/MXFP4 types are in",
            " * [GgufIqDequantReference], whose [GgufIqDequantReference.Case] this file reuses.",
            " *",
        )
        lines += generatedBy("a C harness linked against `ggml/src/ggml-quants.c` of llama.cpp,")
        lines += listOf(
            " * commit `${reference.commit}`.",
            " * Do not edit by hand.",
            " *",
            " * Q8_1 is deliberately absent: upstream has no `dequantize_row_q8_1` (a dot-product",
            " * intermediate, never written into GGUF files), so there is nothing to hold a decoder to.",
            " *",
            " * Cases per type: `random` (arbitrary bytes, finite scale fields), `extremes` (a block of",
            " * 0x00 and a block of 0xff), `quantized` (what llama.cpp's quantizer writes for a fixed",
            " * signal) and, for F8_E4M3, `all_bytes` (every byte value once, incl. both NaN encodings).",
            " */",
            "internal object GgufQuantDequantReference {",
            "",
            "    const val LLAMA_CPP_COMMIT: String = \"${reference.commit}\"",
            "",
            "    val ALL: List<$ref> by lazy { listOf(" + types.joinToString(", ") { it.name.lowercase() } + ") }",
            "",
        )
        lines += typeBlocks(types, ref, "GgufIqDequantReference.Case")
        lines += listOf("}", "")
        return lines.joinToString("\n")
    }

    private fun typeBlocks(types: List<QuantType>, typeRef: String, case: String): List<String> {
        val lines = mutableListOf<String>()
        for (t in types) {
            lines += "    private val ${t.name.lowercase()}: $typeRef"
            lines += "        get() = $typeRef(GGMLQuantizationType.${t.name}, blockBytes = ${t.blockBytes}, blockElements = ${t.blockElements}, cases = listOf("
            for (c in t.cases) {
                lines += listOf(
                    "            $case(",
                    "                \"${c.name}\", \"${c.description}\", blocks = ${c.blocks},",
                    "                bytesHex =",
                    "                    " + kotlinHex(c.bytesHex, "                    ") + ",",
                    "                f32leHex =",
                    "                    " + kotlinHex(c.f32leHex, "                    ") + ",",
                    "            ),",
                )
            }
            lines += listOf("        ))", "")
        }
        return lines
    }
}
