package sk.ainet.compile.hlo

import sk.ainet.compile.hlo.converters.ActivationOperationsConverter
import sk.ainet.compile.hlo.converters.MathOperationsConverter
import sk.ainet.compile.hlo.converters.ScalarOperationsConverter
import sk.ainet.compile.hlo.converters.UnaryMathConverter
import sk.ainet.lang.graph.ComputeGraph
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.GraphEdge
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.Operation
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.tensor.ops.ValidationResult
import sk.ainet.lang.types.DType
import kotlin.test.Test
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Lowerings for the elementwise ops of the StableHLO coverage tracking issue (#1389):
 * elu, leakyRelu (#1390), log2, log10 (#1391), lt, ge (#1392), powScalar (#1393) and
 * logSoftmax (#1394). Each graph here is hand-built with the name and parameters the tracer
 * records; `ElementwiseCoverageTapeToHloTest` covers the traced path.
 */
class ElementwiseCoverageConverterTest {

    @Test
    fun traced_names_are_registered_with_their_exact_casing() {
        val registry = StableHloOperationRegistry()
        registry.register(ActivationOperationsConverter())
        registry.register(MathOperationsConverter())
        registry.register(ScalarOperationsConverter())
        registry.register(UnaryMathConverter())
        // The registry lookup is case-sensitive, so these must be the TensorOps method names.
        for (name in listOf("elu", "leakyRelu", "logSoftmax", "log2", "log10", "lt", "ge", "powScalar")) {
            assertTrue(registry.isSupported(name), "$name must be registered")
        }
    }

    @Test
    fun elu_selects_between_x_and_scaled_expm1() {
        val content = convert("elu", mapOf("alpha" to 0.5f))
        assertTrue(content.contains("stablehlo.constant dense<0.5> : tensor<2x3xf32>"), content)
        assertTrue(
            Regex("""stablehlo\.compare GT, %arg0, %v\d+ : \(tensor<2x3xf32>, tensor<2x3xf32>\) -> tensor<2x3xi1>""")
                .containsMatchIn(content),
            content
        )
        assertTrue(content.contains("stablehlo.exponential_minus_one %arg0 : tensor<2x3xf32>"), content)
        assertTrue(
            Regex("""stablehlo\.select %v\d+, %arg0, %v\d+ : tensor<2x3xi1>, tensor<2x3xf32>""").containsMatchIn(content),
            content
        )
        assertClean(content)
    }

    @Test
    fun elu_without_alpha_uses_the_default_of_one() {
        val content = convert("elu", emptyMap())
        assertTrue(content.contains("stablehlo.constant dense<1.0> : tensor<2x3xf32>"), content)
        assertClean(content)
    }

    @Test
    fun leakyRelu_selects_between_x_and_scaled_x() {
        val content = convert("leakyRelu", mapOf("negativeSlope" to 0.25f))
        assertTrue(content.contains("stablehlo.constant dense<0.25> : tensor<2x3xf32>"), content)
        assertTrue(Regex("""stablehlo\.compare GT, %arg0, %v\d+""").containsMatchIn(content), content)
        assertTrue(Regex("""stablehlo\.multiply %v\d+, %arg0 : tensor<2x3xf32>""").containsMatchIn(content), content)
        assertTrue(
            Regex("""stablehlo\.select %v\d+, %arg0, %v\d+ : tensor<2x3xi1>, tensor<2x3xf32>""").containsMatchIn(content),
            content
        )
        assertFalse(content.contains("exponential"), content)
        assertClean(content)
    }

    @Test
    fun leakyRelu_on_an_integer_tensor_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> {
            convert("leakyRelu", mapOf("negativeSlope" to 0.25f), dtype = "Int32")
        }
        val message = e.message ?: ""
        assertTrue("floating-point tensors only" in message, message)
        assertFalse("No converter found" in message, message)
    }

    @Test
    fun stopGradient_is_an_identity_and_log1p_is_log_plus_one() {
        // The forward of stopGradient is the identity; a conversion to the same type is a valid
        // identity for static and dynamic shapes.
        val stop = convert("stopGradient", emptyMap())
        assertTrue(stop.contains("stablehlo.convert %arg0 : (tensor<2x3xf32>) -> tensor<2x3xf32>"), stop)
        assertClean(stop)

        val log1p = convert("log1p", emptyMap())
        assertTrue(log1p.contains("stablehlo.log_plus_one %arg0 : tensor<2x3xf32>"), log1p)
        assertClean(log1p)
    }

    @Test
    fun logSoftmax_node_uses_the_log_path_of_softmax() {
        // A traced logSoftmax node has `dim` only: no `log = true`.
        val content = convert("logSoftmax", mapOf("dim" to -1))
        assertTrue(content.contains("applies stablehlo.maximum across dimensions = [1]"), content)
        // The log-sum-exp is log(n) + log1p(others / n): the entries at the maximum are counted, the
        // others summed, so the result is not exactly 0 at a dominating logit (#1646).
        assertTrue(content.contains("stablehlo.log "), content)
        assertTrue(content.contains("stablehlo.log_plus_one"), content)
        assertTrue(content.contains("stablehlo.compare EQ"), content)
        assertClean(content)
    }

    @Test
    fun logSoftmax_counts_the_maxima_with_a_select_not_a_convert_of_i1() {
        // iree-compile 3.11 lowers a convert of i1 to bf16 on x86_64 to a call of __truncsfbf2,
        // which its linker cannot resolve; a select of two constants compiles on every target.
        for (dtype in listOf("FP32", "FP16", "BF16")) {
            val content = convert("logSoftmax", mapOf("dim" to 1), dtype = dtype)
            assertTrue(Regex("""stablehlo\.select %v\d+, %v\d+, %v\d+ : tensor<2x3xi1>""").containsMatchIn(content), "$dtype:\n$content")
            assertFalse(Regex("""stablehlo\.convert %v\d+ : \(tensor<2x3xi1>\)""").containsMatchIn(content), "$dtype:\n$content")
            assertClean(content)
        }
    }

    @Test
    fun log2_and_log10_divide_the_natural_log_by_ln_of_the_base() {
        val log2 = convert("log2", emptyMap())
        assertTrue(log2.contains("stablehlo.log %arg0 : tensor<2x3xf32>"), log2)
        assertTrue(log2.contains("stablehlo.constant dense<0.6931471805599453> : tensor<2x3xf32>"), log2)
        assertTrue(Regex("""stablehlo\.divide %v\d+, %v\d+ : tensor<2x3xf32>""").containsMatchIn(log2), log2)
        assertClean(log2)

        val log10 = convert("log10", emptyMap())
        assertTrue(log10.contains("stablehlo.log %arg0 : tensor<2x3xf32>"), log10)
        assertTrue(log10.contains("stablehlo.constant dense<2.302585092994046> : tensor<2x3xf32>"), log10)
        assertTrue(Regex("""stablehlo\.divide %v\d+, %v\d+ : tensor<2x3xf32>""").containsMatchIn(log10), log10)
        assertClean(log10)
    }

    @Test
    fun lt_and_ge_return_a_float_mask_not_i1() {
        val lt = convert("lt", mapOf("value" to 0.5f))
        assertTrue(lt.contains("stablehlo.constant dense<0.5> : tensor<2x3xf32>"), lt)
        assertTrue(
            Regex("""stablehlo\.compare LT, %arg0, %v\d+ : \(tensor<2x3xf32>, tensor<2x3xf32>\) -> tensor<2x3xi1>""")
                .containsMatchIn(lt),
            lt
        )
        assertTrue(
            Regex("""stablehlo\.select %v\d+, %v\d+, %v\d+ : tensor<2x3xi1>, tensor<2x3xf32>""").containsMatchIn(lt),
            lt
        )
        assertTrue(lt.contains("-> (tensor<2x3xf32>)") || lt.contains("-> tensor<2x3xf32>"), lt)
        assertClean(lt)

        val ge = convert("ge", mapOf("value" to 0.5f))
        assertTrue(Regex("""stablehlo\.compare GE, %arg0, %v\d+""").containsMatchIn(ge), ge)
        assertClean(ge)
    }

    @Test
    fun lt_on_an_integer_tensor_uses_integer_constants() {
        val content = convert("lt", mapOf("value" to 2.7f), dtype = "Int32")
        assertTrue(content.contains("stablehlo.constant dense<2> : tensor<2x3xi32>"), content)
        assertTrue(content.contains("stablehlo.constant dense<1> : tensor<2x3xi32>"), content)
        assertTrue(content.contains("stablehlo.constant dense<0> : tensor<2x3xi32>"), content)
        assertClean(content)
    }

    @Test
    fun lt_without_value_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> { convert("lt", emptyMap()) }
        val message = e.message ?: ""
        assertTrue("lt requires a numeric value parameter" in message, message)
        assertFalse("No converter found" in message, message)
    }

    @Test
    fun powScalar_reads_the_exponent_the_tracer_stores_as_a_string() {
        // `n: Number` is recorded as its toString().
        val content = convert("powScalar", mapOf("n" to "3"))
        assertTrue(content.contains("stablehlo.constant dense<3.0> : tensor<2x3xf32>"), content)
        assertTrue(Regex("""stablehlo\.power %arg0, %v\d+ : tensor<2x3xf32>""").containsMatchIn(content), content)
        assertClean(content)
    }

    @Test
    fun powScalar_without_exponent_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> { convert("powScalar", emptyMap()) }
        val message = e.message ?: ""
        assertTrue("powScalar scalar parameter missing" in message, message)
        assertFalse("No converter found" in message, message)
    }

    // ── dtypes other than FP32 ───────────────────────────────────────────────────────────────

    private val allOps: List<Pair<String, Map<String, Any>>> = listOf(
        "elu" to mapOf("alpha" to 0.5f),
        "leakyRelu" to mapOf("negativeSlope" to 0.25f),
        "logSoftmax" to mapOf("dim" to 1),
        "log2" to emptyMap(),
        "log10" to emptyMap(),
        "lt" to mapOf("value" to 0.5f),
        "ge" to mapOf("value" to 0.5f),
        "powScalar" to mapOf("n" to "3"),
    )

    @Test
    fun every_op_lowers_in_the_float_family_with_the_tensor_element_type_throughout() {
        for ((dtype, element) in listOf("FP16" to "f16", "BF16" to "bf16", "FP64" to "f64")) {
            for ((op, params) in allOps) {
                val content = convert(op, params, dtype = dtype)
                assertClean(content)
                assertTrue(content.contains("-> (tensor<2x3x$element>)"), "$op $dtype result type:\n$content")
                // No value may fall back to f32: every tensor type is the declared element type or an i1 mask.
                val foreign = Regex("""tensor<(?:\d+x)*([a-z]+\d+)>""").findAll(content)
                    .map { it.groupValues[1] }.filter { it != element && it != "i1" }.toSet()
                assertTrue(foreign.isEmpty(), "$op $dtype emits other element types $foreign:\n$content")
            }
        }
    }

    @Test
    fun logSoftmax_uses_a_width_matched_negative_infinity_for_narrow_floats() {
        // A 32-bit -inf pattern in an f16 / bf16 constant is out of range for iree-compile.
        assertTrue(convert("logSoftmax", mapOf("dim" to 1), dtype = "FP16").contains("dense<0xFC00> : tensor<f16>"))
        assertTrue(convert("logSoftmax", mapOf("dim" to 1), dtype = "BF16").contains("dense<0xFF80> : tensor<bf16>"))
    }

    @Test
    fun lt_and_ge_lower_for_every_integer_dtype_with_integer_constants() {
        for ((dtype, element) in listOf("Int8" to "i8", "Int32" to "i32", "Int64" to "i64", "UInt8" to "ui8")) {
            for ((op, direction) in listOf("lt" to "LT", "ge" to "GE")) {
                val content = convert(op, mapOf("value" to 2.7f), dtype = dtype)
                assertTrue(content.contains("stablehlo.constant dense<2> : tensor<2x3x$element>"), "$op $dtype:\n$content")
                assertTrue(content.contains("stablehlo.compare $direction"), "$op $dtype:\n$content")
                assertFalse(Regex("""dense<-?\d+\.\d""").containsMatchIn(content), "$op $dtype has a float literal:\n$content")
                assertClean(content)
            }
        }
    }

    @Test
    fun float_only_ops_report_a_named_failure_for_integer_tensors() {
        // Their lowerings need float constants, which are invalid MLIR in an integer tensor, and
        // the CPU backend has no integer form of them either.
        for (dtype in listOf("Int8", "Int32", "Int64", "UInt8")) {
            for ((op, params) in allOps.filter { it.first !in setOf("lt", "ge") }) {
                val e = assertFailsWith<HloConversionException>("$op $dtype must fail") { convert(op, params, dtype = dtype) }
                val message = e.message ?: ""
                assertTrue("supports floating-point tensors only" in message, "$op $dtype: $message")
                assertFalse("No converter found" in message, "$op $dtype: $message")
            }
        }
    }

    @Test
    fun a_dtype_without_an_mlir_element_type_is_rejected_not_exported_as_f32() {
        // Ternary has no StableHLO element type; exporting it as f32 would misstate the data.
        for ((op, params) in allOps) {
            val e = assertFailsWith<IllegalArgumentException>("$op Ternary must fail") { convert(op, params, dtype = "Ternary") }
            assertTrue("has no MLIR element type" in (e.message ?: ""), "$op: ${e.message}")
        }
    }

    private fun assertClean(content: String) {
        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Conversion failed"), content)
        assertFalse(content.contains("Unsupported"), content)
    }

    private fun convert(opName: String, params: Map<String, Any>, dtype: String = "FP32"): String =
        StableHloConverterFactory.createExtended().convert(oneNodeGraph(opName, params, dtype), "${opName}_test").content

    private fun oneNodeGraph(opName: String, params: Map<String, Any>, dtype: String): ComputeGraph {
        val shape = listOf(2, 3)
        val graph = DefaultComputeGraph()
        val input = GraphNode(
            id = "x",
            operation = fixtureOp("input", "input", emptyMap()),
            inputs = emptyList(),
            outputs = listOf(TensorSpec("x", shape, dtype))
        )
        val node = GraphNode(
            id = "n1",
            operation = fixtureOp(opName, "trace", params),
            inputs = listOf(TensorSpec("x", shape, dtype)),
            outputs = listOf(TensorSpec("y", shape, dtype))
        )
        graph.addNode(input)
        graph.addNode(node)
        graph.addEdge(GraphEdge("e1", input, node, 0, 0, input.outputs[0]))
        return graph
    }

    private fun fixtureOp(opName: String, opType: String, params: Map<String, Any>): Operation = object : Operation {
        override val name: String = opName
        override val type: String = opType
        override val parameters: Map<String, Any> = params
        override fun <T : DType, V> execute(inputs: List<Tensor<T, V>>): List<Tensor<T, V>> =
            throw UnsupportedOperationException("test fixture only")
        override fun validateInputs(inputs: List<TensorSpec>): ValidationResult = ValidationResult.Valid
        override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> = emptyList()
        override fun clone(newParameters: Map<String, Any>): Operation = this
        override fun serialize(): Map<String, Any> = mapOf("name" to name, "type" to type)
    }
}
