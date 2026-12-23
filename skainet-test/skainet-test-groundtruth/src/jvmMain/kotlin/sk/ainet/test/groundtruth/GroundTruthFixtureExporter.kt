package sk.ainet.test.groundtruth

import java.io.File
import kotlin.math.abs
import kotlin.system.exitProcess

/**
 * One exported fixture: the cases of [suite] as the Kotlin object [objectName] in [file].
 */
public data class FixtureExport(
    /** The suite, e.g. `"TS-010"`. */
    val suite: String,
    /** The Kotlin file that is written, in a test source set. */
    val file: File,
    val packageName: String,
    val objectName: String,
)

/**
 * Writes the cases of a ground truth suite as Kotlin source.
 *
 * The harness of this module reads the GGUF fixtures on the JVM only. A test in `commonTest`
 * runs on every target but cannot read a file there, so it gets the same cases as a Kotlin
 * object. The suite in `skainet-ground-truth` stays the one source: the Kotlin file is exported
 * from the generated fixtures, and [check] fails when the two differ.
 *
 * The exported object has no dependency: it declares its own `Tensor` and `Case` classes, so
 * a module can hold it without depending on this one.
 */
public object GroundTruthFixtureExporter {

    /**
     * Two exports of the same suite may differ by rounding of the reference on another CPU: the
     * reference library picks its kernels by CPU, and a transposed convolution differed by 1.6e-6
     * between an arm64 machine and the amd64 CI runner. The absolute bound is the tolerance the
     * harness holds a convolution to ([ToleranceConfig.STANDARD]).
     *
     * The rounding adds up through a network: after the fifty convolutions of a detector body
     * (TS-026) the two machines differed by 1.8e-5 on a value of 0.67 and by 2.2e-5 on 1.13,
     * 2e-5 of the value, in 6 of 24016 values. The relative bound leaves that five times over.
     * A fixture of another suite or of other weights differs in every value and by far more.
     */
    private const val ATOL = ToleranceConfig.STANDARD
    private const val RTOL = 1e-4f

    private const val EXPORT_TASK = ":skainet-test:skainet-test-groundtruth:exportGroundTruthFixtures"
    private const val FLOATS_PER_LINE = 8

    /** The Kotlin source for [cases], which are the cases of [suite]. */
    public fun render(
        cases: List<GroundTruthTestCase>,
        suite: String,
        packageName: String,
        objectName: String,
    ): String {
        require(cases.isNotEmpty()) { "$suite holds no fixtures" }
        val ordered = cases.sortedBy { it.sourcePath ?: it.description }
        val names = ordered.map { caseName(it) }
        val duplicates = names.groupingBy { it }.eachCount().filterValues { it > 1 }.keys
        require(duplicates.isEmpty()) { "$suite: case name(s) $duplicates are used more than once" }

        // A suite without integer tensors is exported as it always was.
        val integers = ordered.any { case ->
            (case.inputs.values + case.expectedOutput).any { it.longs != null }
        }

        val out = StringBuilder()
        out.appendLine("// Exported from the fixtures of skainet-ground-truth $suite. Do not edit by hand:")
        out.appendLine("// change the suite there, generate the fixtures and run")
        out.appendLine("// ./gradlew --no-configuration-cache $EXPORT_TASK")
        out.appendLine("package $packageName")
        out.appendLine()
        out.appendLine("/**")
        out.appendLine(" * The cases of ground truth suite $suite as Kotlin, for a test that cannot read the")
        out.appendLine(" * GGUF fixtures: they are generated in Docker and read on the JVM only.")
        out.appendLine(" * Tensor data is row-major. `ints`, `numbers` and `strings` hold the case's `op.*` values;")
        out.appendLine(" * a value that is not there has the default of the reference.")
        out.appendLine(" */")
        out.appendLine("internal object $objectName {")
        if (integers) {
            out.appendLine("    /**")
            out.appendLine("     * `longs` holds the exact values of a tensor of integers and `bits` their width, 64 or 32;")
            out.appendLine("     * `data` holds the same values as floats, rounded beyond 2^24. For any other tensor")
            out.appendLine("     * `longs` is `null` and `bits` is 0.")
            out.appendLine("     */")
            out.appendLine("    class Tensor(val shape: IntArray, val data: FloatArray, val longs: LongArray? = null, val bits: Int = 0)")
            out.appendLine()
            out.appendLine("    private fun integers(bits: Int, shape: IntArray, longs: LongArray): Tensor =")
            out.appendLine("        Tensor(shape, FloatArray(longs.size) { longs[it].toFloat() }, longs, bits)")
        } else {
            out.appendLine("    class Tensor(val shape: IntArray, val data: FloatArray)")
        }
        out.appendLine()
        out.appendLine("    class Case(")
        out.appendLine("        val name: String,")
        out.appendLine("        val description: String,")
        out.appendLine("        val operation: String,")
        out.appendLine("        val inputs: List<Tensor>,")
        out.appendLine("        val result: Tensor,")
        out.appendLine("        val ints: Map<String, IntArray>,")
        out.appendLine("        val numbers: Map<String, Double>,")
        out.appendLine("        val strings: Map<String, String>,")
        out.appendLine("    ) {")
        out.appendLine("        /** A whole number, or `null` when the case does not set it. */")
        out.appendLine("        fun int(name: String): Int? = ints[name]?.single()")
        out.appendLine()
        out.appendLine("        /** A `[height, width]` value, or `null` when the case does not set it. */")
        out.appendLine("        fun pair(name: String): Pair<Int, Int>? = ints[name]?.let { it[0] to it[1] }")
        out.appendLine("    }")
        out.appendLine()
        out.appendLine("    val cases: List<Case> = listOf(${ordered.indices.joinToString(", ") { "case$it()" }})")
        out.appendLine()
        out.appendLine("    fun case(name: String): Case = cases.single { it.name == name }")
        ordered.forEachIndexed { index, case ->
            out.appendLine()
            out.append(renderCase(index, names[index], case))
        }
        out.appendLine("}")
        return out.toString()
    }

    /** Writes every export from the fixtures in [resultsDir]. */
    public fun export(resultsDir: File, exports: List<FixtureExport>) {
        for (export in exports) {
            export.file.parentFile.mkdirs()
            export.file.writeText(render(resultsDir, export))
            println("Exported ${export.suite} to ${export.file}")
        }
    }

    /**
     * Compares every exported file with the fixtures in [resultsDir] and returns one message
     * per file that differs. Numbers are compared with a tolerance, the rest exactly.
     */
    public fun check(resultsDir: File, exports: List<FixtureExport>): List<String> =
        exports.mapNotNull { export ->
            val difference = when {
                !export.file.isFile -> "the file does not exist"
                else -> difference(expected = render(resultsDir, export), actual = export.file.readText())
            }
            difference?.let { "${export.file} is not the export of ${export.suite}: $it" }
        }

    /**
     * What makes [actual] differ from [expected], or `null` when they hold the same fixtures.
     * A float may differ within a tolerance; everything else must be the same text.
     */
    public fun difference(expected: String, actual: String): String? {
        val expectedText = FLOAT_LITERAL.replace(expected, "#").lines()
        val actualText = FLOAT_LITERAL.replace(actual, "#").lines()
        for (line in 0 until maxOf(expectedText.size, actualText.size)) {
            val want = expectedText.getOrNull(line)
            val have = actualText.getOrNull(line)
            if (want != have) {
                return "line ${line + 1} differs apart from its numbers\n  suite: ${want?.trim()}\n  file:  ${have?.trim()}"
            }
        }
        val expectedFloats = floats(expected)
        val actualFloats = floats(actual)
        for (i in expectedFloats.indices) {
            val want = expectedFloats[i]
            val have = actualFloats[i]
            val same = want == have || (want.isNaN() && have.isNaN()) ||
                abs(want - have) <= ATOL + RTOL * abs(want)
            if (!same) return "value ${i + 1} is $have in the file and $want in the suite"
        }
        return null
    }

    /**
     * `export <resultsDir> <suite>|<file>|<package>|<object> ...` writes the files;
     * `check ...` with the same arguments fails when a file is not the export of its suite.
     */
    @JvmStatic
    public fun main(args: Array<String>) {
        require(args.size >= 3) { "usage: export|check <resultsDir> <suite>|<file>|<package>|<object> ..." }
        val resultsDir = File(args[1])
        val exports = args.drop(2).map { spec ->
            val parts = spec.split('|')
            require(parts.size == 4) { "expected <suite>|<file>|<package>|<object>, found '$spec'" }
            FixtureExport(parts[0], File(parts[1]), parts[2], parts[3])
        }
        require(resultsDir.isDirectory) {
            "No ground truth fixtures in $resultsDir: generate them first (generateGroundTruth)"
        }
        when (args[0]) {
            "export" -> export(resultsDir, exports)
            "check" -> {
                val differences = check(resultsDir, exports)
                if (differences.isNotEmpty()) {
                    System.err.println(differences.joinToString("\n"))
                    System.err.println("Run ./gradlew --no-configuration-cache $EXPORT_TASK and commit the result.")
                    exitProcess(1)
                }
                println("${exports.size} exported fixture file(s) match their suites")
            }
            else -> throw IllegalArgumentException("unknown mode '${args[0]}': use export or check")
        }
    }

    private fun render(resultsDir: File, export: FixtureExport): String = render(
        GroundTruthLoader.loadTestSuite(resultsDir, export.suite),
        export.suite,
        export.packageName,
        export.objectName,
    )

    /** The `@Executable` function's name: `TS_010_UC_001.defaults.gguf` gives `defaults`. */
    private fun caseName(case: GroundTruthTestCase): String {
        val file = case.sourcePath?.replace('\\', '/')?.substringAfterLast('/')?.removeSuffix(".gguf")
        return file?.substringAfter('.', missingDelimiterValue = file) ?: case.description
    }

    private fun renderCase(index: Int, name: String, case: GroundTruthTestCase): String {
        val inputs = case.inputs.entries
            .map { (inputName, tensor) ->
                val position = inputName.removePrefix("input_").toIntOrNull()
                require(inputName.startsWith("input_") && position != null) {
                    "$name: input '$inputName' is not named input_<n>"
                }
                position to tensor
            }
            .sortedBy { it.first }
        inputs.forEachIndexed { position, (found, _) ->
            require(found == position) { "$name: input_$position is missing" }
        }

        val ints = sortedMapOf<String, String>()
        val numbers = sortedMapOf<String, String>()
        val strings = sortedMapOf<String, String>()
        for ((param, value) in case.rawOpParams) {
            when (value) {
                // A float32 in the file was written from a decimal literal; its shortest
                // decimal form is that literal again.
                is Float -> numbers[param] = value.toString()
                is Double -> numbers[param] = value.toString()
                is Number -> ints[param] = "intArrayOf(${value.toInt()})"
                is String -> strings[param] = string(value)
                is List<*> -> ints[param] = "intArrayOf(${value.joinToString(", ") { whole(name, param, it) }})"
                else -> throw IllegalArgumentException("$name: op.$param has a value that cannot be exported: $value")
            }
        }

        val out = StringBuilder()
        out.appendLine("    private fun case$index() = Case(")
        out.appendLine("        name = ${string(name)},")
        out.appendLine("        description = ${string(case.description)},")
        out.appendLine("        operation = ${string(case.operationName)},")
        out.appendLine("        inputs = listOf(")
        for ((_, tensor) in inputs) out.append(renderTensor(tensor, "            ")).appendLine(",")
        out.appendLine("        ),")
        out.append("        result = ").append(renderTensor(case.expectedOutput, "        ").trimStart()).appendLine(",")
        out.appendLine("        ints = ${map(ints)},")
        out.appendLine("        numbers = ${map(numbers)},")
        out.appendLine("        strings = ${map(strings)},")
        out.appendLine("    )")
        return out.toString()
    }

    private fun renderTensor(tensor: GroundTruthTensor, indent: String): String {
        val out = StringBuilder()
        val longs = tensor.longs
        if (longs != null) {
            out.appendLine("${indent}integers(")
            out.appendLine("$indent    bits = ${tensor.integerBits},")
            out.appendLine("$indent    shape = intArrayOf(${tensor.shape.dimensions.joinToString(", ")}),")
            out.appendLine("$indent    longs = longArrayOf(")
            longs.toList().chunked(FLOATS_PER_LINE).forEach { line ->
                out.appendLine("$indent        ${line.joinToString(", ") { long(it) }},")
            }
            out.appendLine("$indent    ),")
            out.append("$indent)")
            return out.toString()
        }
        out.appendLine("${indent}Tensor(")
        out.appendLine("$indent    shape = intArrayOf(${tensor.shape.dimensions.joinToString(", ")}),")
        out.appendLine("$indent    data = floatArrayOf(")
        tensor.data.toList().chunked(FLOATS_PER_LINE).forEach { line ->
            out.appendLine("$indent        ${line.joinToString(", ") { float(it) }},")
        }
        out.appendLine("$indent    ),")
        out.append("$indent)")
        return out.toString()
    }

    private fun map(entries: Map<String, String>): String =
        if (entries.isEmpty()) "emptyMap()"
        else "mapOf(${entries.entries.joinToString(", ") { "${string(it.key)} to ${it.value}" }})"

    private fun whole(case: String, param: String, value: Any?): String {
        val number = value as? Number ?: throw IllegalArgumentException("$case: op.$param holds '$value'")
        require(number.toDouble() == number.toInt().toDouble()) {
            "$case: op.$param holds $number; a list is exported as whole numbers"
        }
        return number.toInt().toString()
    }

    /** `Long.MIN_VALUE` has no literal: `-9223372036854775808L` is the negation of a number that does not fit. */
    private fun long(value: Long): String = if (value == Long.MIN_VALUE) "Long.MIN_VALUE" else "${value}L"

    private fun float(value: Float): String = when {
        value.isNaN() -> "Float.NaN"
        value == Float.POSITIVE_INFINITY -> "Float.POSITIVE_INFINITY"
        value == Float.NEGATIVE_INFINITY -> "Float.NEGATIVE_INFINITY"
        else -> "${value}f"
    }

    /**
     * A string literal. A long value (a whole model as hexadecimal digits) is written in pieces
     * that are joined when the fixture is loaded: a class file holds no string constant beyond
     * 65535 bytes, and the compiler would fold pieces joined with `+` into one.
     */
    private fun string(value: String): String =
        if (value.length <= LONGEST_LITERAL) literal(value)
        else value.chunked(LONGEST_LITERAL).joinToString(
            separator = ",\n", prefix = "listOf(\n", postfix = ",\n        ).joinToString(\"\")",
        ) { "            " + literal(it) }

    private fun literal(value: String): String =
        "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"").replace("$", "\\$").replace("\n", "\\n") + "\""

    /** Longer than any string of the suites of single operators, and far below the limit of a class file. */
    private const val LONGEST_LITERAL = 8000

    /** A float as [float] writes it: `-0.5f`, `1.0E-5f`, `Float.NaN`. */
    private val FLOAT_LITERAL =
        Regex("""-?\d+\.\d+(?:E-?\d+)?f\b|Float\.(?:NaN|POSITIVE_INFINITY|NEGATIVE_INFINITY)""")

    private fun floats(text: String): List<Float> = FLOAT_LITERAL.findAll(text).map {
        when (val literal = it.value) {
            "Float.NaN" -> Float.NaN
            "Float.POSITIVE_INFINITY" -> Float.POSITIVE_INFINITY
            "Float.NEGATIVE_INFINITY" -> Float.NEGATIVE_INFINITY
            else -> literal.removeSuffix("f").toFloat()
        }
    }.toList()
}
