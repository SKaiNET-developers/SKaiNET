package sk.ainet.test.groundtruth

import org.junit.Test
import sk.ainet.lang.tensor.Shape
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The export of a suite as Kotlin, on cases built by hand: no Docker, no generated fixtures. */
class GroundTruthFixtureExporterTest {

    private fun case(
        file: String,
        result: Float = 0.1f,
        params: Map<String, Any> = mapOf("stride" to listOf(2, 1), "groups" to 2, "eps" to 1e-5f, "mode" to "zeros"),
    ) = GroundTruthTestCase(
        description = "A \"quoted\" case for \$5",
        operationName = "conv_transpose2d",
        inputs = mapOf(
            // Out of order on purpose: the map's order must not matter.
            "input_1" to GroundTruthTensor("input_1", Shape(1), floatArrayOf(-2.5f)),
            "input_0" to GroundTruthTensor("input_0", Shape(1, 2), floatArrayOf(1f, 1e-5f)),
        ),
        expectedOutput = GroundTruthTensor("result", Shape(1), floatArrayOf(result)),
        sourcePath = "/results/TS-010/$file",
        rawOpParams = params,
    )

    private fun render(vararg cases: GroundTruthTestCase) =
        GroundTruthFixtureExporter.render(cases.toList(), "TS-010", "sk.ainet.sample", "SampleGroundTruth")

    @Test
    fun `a case is written with its name, its inputs in order and its parameters by kind`() {
        val source = render(case("TS_010_UC_001.strided.gguf"))

        assertTrue("package sk.ainet.sample" in source)
        assertTrue("internal object SampleGroundTruth {" in source)
        assertTrue("name = \"strided\"," in source, source)
        assertTrue("description = \"A \\\"quoted\\\" case for \\\$5\"," in source, source)
        assertTrue(source.indexOf("1.0f, 1.0E-5f,") < source.indexOf("-2.5f,"), "input_0 comes before input_1")
        assertTrue("ints = mapOf(\"groups\" to intArrayOf(2), \"stride\" to intArrayOf(2, 1))," in source, source)
        // The float32 1e-5f is written as the decimal the suite gave, not as 9.999999747378752E-6.
        assertTrue("numbers = mapOf(\"eps\" to 1.0E-5)," in source, source)
        assertTrue("strings = mapOf(\"mode\" to \"zeros\")," in source, source)
    }

    @Test
    fun `the cases are ordered by file, whatever order they are loaded in`() {
        val a = case("TS_010_UC_001.a.gguf")
        val b = case("TS_010_UC_002.b.gguf")
        assertEquals(render(a, b), render(b, a))
    }

    @Test
    fun `two cases with one name fail`() {
        val e = assertFailsWith<IllegalArgumentException> {
            render(case("TS_010_UC_001.same.gguf"), case("TS_010_UC_002.same.gguf"))
        }
        assertTrue("same" in e.message!!, e.message)
    }

    @Test
    fun `a gap in the inputs fails`() {
        val broken = case("TS_010_UC_001.gap.gguf").let { it.copy(inputs = it.inputs - "input_0") }
        val e = assertFailsWith<IllegalArgumentException> { render(broken) }
        assertTrue("input_0 is missing" in e.message!!, e.message)
    }

    @Test
    fun `an export differs from itself in nothing`() {
        val source = render(case("TS_010_UC_001.a.gguf"))
        assertNull(GroundTruthFixtureExporter.difference(source, source))
    }

    @Test
    fun `a value within rounding of the reference is the same fixture`() {
        val suite = render(case("TS_010_UC_001.a.gguf", result = 0.1f))
        val file = render(case("TS_010_UC_001.a.gguf", result = 0.10000001f))
        assertTrue(suite != file)
        assertNull(GroundTruthFixtureExporter.difference(suite, file))
    }

    @Test
    fun `the reference's difference between two CPUs is the same fixture`() {
        // Measured on TS-010: arm64 against the amd64 CI runner.
        val suite = render(case("TS_010_UC_001.a.gguf", result = -0.026876595f))
        val file = render(case("TS_010_UC_001.a.gguf", result = -0.026875038f))
        assertNull(GroundTruthFixtureExporter.difference(suite, file))
    }

    @Test
    fun `the difference that adds up through a whole network is the same fixture`() {
        // Measured on TS-026, the body of a detector: arm64 against the amd64 CI runner.
        val suite = render(case("TS_010_UC_001.a.gguf", result = -1.1325289f))
        val file = render(case("TS_010_UC_001.a.gguf", result = -1.132507f))
        assertNull(GroundTruthFixtureExporter.difference(suite, file))
        // Ten times that difference is another result.
        val other = render(case("TS_010_UC_001.a.gguf", result = -1.13231f))
        assertNotNull(GroundTruthFixtureExporter.difference(suite, other))
    }

    @Test
    fun `a value beyond the tolerance of the operation is reported`() {
        val suite = render(case("TS_010_UC_001.a.gguf", result = 0.1f))
        val file = render(case("TS_010_UC_001.a.gguf", result = 0.10005f))
        assertNotNull(GroundTruthFixtureExporter.difference(suite, file))
    }

    @Test
    fun `another value is reported`() {
        val suite = render(case("TS_010_UC_001.a.gguf", result = 0.1f))
        val file = render(case("TS_010_UC_001.a.gguf", result = 0.2f))
        val difference = assertNotNull(GroundTruthFixtureExporter.difference(suite, file))
        assertTrue("0.2" in difference && "0.1" in difference, difference)
    }

    @Test
    fun `another parameter is reported with its line`() {
        val suite = render(case("TS_010_UC_001.a.gguf"))
        val file = render(case("TS_010_UC_001.a.gguf", params = mapOf("stride" to listOf(1, 1))))
        val difference = assertNotNull(GroundTruthFixtureExporter.difference(suite, file))
        assertTrue("stride" in difference, difference)
    }

    @Test
    fun `a missing case is reported`() {
        val suite = render(case("TS_010_UC_001.a.gguf"), case("TS_010_UC_001.b.gguf"))
        val file = render(case("TS_010_UC_001.a.gguf"))
        assertNotNull(GroundTruthFixtureExporter.difference(suite, file))
    }

    private fun integerCase(result: Long = Long.MIN_VALUE) = GroundTruthTestCase(
        description = "Integers",
        operationName = "add",
        inputs = mapOf(
            "input_0" to GroundTruthTensor("input_0", Shape(2), floatArrayOf(1.6777216E7f, -1f), longArrayOf(16_777_217L, -1L), 64),
            "input_1" to GroundTruthTensor("input_1", Shape(1), floatArrayOf(7f), longArrayOf(7L), 32),
            "input_2" to GroundTruthTensor("input_2", Shape(1), floatArrayOf(0.5f)),
        ),
        expectedOutput = GroundTruthTensor("result", Shape(1), floatArrayOf(result.toFloat()), longArrayOf(result), 64),
        sourcePath = "/results/TS-025/TS_025_UC_001.integers.gguf",
    )

    @Test
    fun `a tensor of integers is written with its exact values and its width`() {
        val source = render(integerCase())

        assertTrue("val longs: LongArray? = null, val bits: Int = 0)" in source, source)
        assertTrue("16777217L, -1L," in source, source)
        assertTrue("bits = 32," in source && "bits = 64," in source, source)
        // The smallest Long has no literal of its own.
        assertTrue("Long.MIN_VALUE," in source, source)
        // A float tensor of the same case is written as floats.
        assertTrue("0.5f," in source, source)
        // The floats of an integer tensor are not written a second time.
        assertTrue("1.6777216E7f" !in source, source)
    }

    @Test
    fun `an integer that differs by one is another fixture`() {
        val suite = render(integerCase(result = 9_007_199_254_740_993L))
        val file = render(integerCase(result = 9_007_199_254_740_992L))
        assertNull(GroundTruthFixtureExporter.difference(suite, suite))
        assertNotNull(GroundTruthFixtureExporter.difference(suite, file))
    }

    @Test
    fun `a suite without integers is written as before`() {
        val source = render(case("TS_010_UC_001.a.gguf"))
        assertTrue("    class Tensor(val shape: IntArray, val data: FloatArray)\n" in source, source)
        assertTrue("longs" !in source, source)
    }
}
