package sk.ainet.compile.hlo

import sk.ainet.compile.hlo.converters.ShapeOperationsConverter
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
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Lowerings for the shape ops of the StableHLO coverage tracking issue (#1389): tril (#1395),
 * pad2d (#1396) and unfold (#1397). Graphs are hand-built with the name and parameters the
 * tracer records; `ShapeCoverageTapeToHloTest` covers the traced path.
 */
class ShapeCoverageConverterTest {

    @Test
    fun traced_names_are_registered() {
        val registry = StableHloOperationRegistry()
        registry.register(ShapeOperationsConverter())
        for (name in listOf("tril", "pad2d", "unfold")) {
            assertTrue(registry.isSupported(name), "$name must be registered")
        }
    }

    @Test
    fun tril_masks_with_column_minus_row_against_k() {
        val content = convert("tril", mapOf("k" to -1), listOf(2, 3, 3), listOf(2, 3, 3))
        assertTrue(content.contains("stablehlo.iota dim = 1 : tensor<2x3x3xi32>"), content)
        assertTrue(content.contains("stablehlo.iota dim = 2 : tensor<2x3x3xi32>"), content)
        assertTrue(content.contains("stablehlo.constant dense<-1> : tensor<2x3x3xi32>"), content)
        assertTrue(
            Regex("""stablehlo\.compare LE, %v\d+, %v\d+ : \(tensor<2x3x3xi32>, tensor<2x3x3xi32>\) -> tensor<2x3x3xi1>""")
                .containsMatchIn(content),
            content
        )
        assertTrue(
            Regex("""stablehlo\.select %v\d+, %arg0, %v\d+ : tensor<2x3x3xi1>, tensor<2x3x3xf32>""").containsMatchIn(content),
            content
        )
        assertClean(content)
    }

    @Test
    fun tril_of_a_vector_passes_the_operand_through() {
        val content = convert("tril", mapOf("k" to 0), listOf(5), listOf(5))
        assertFalse(content.contains("stablehlo.select"), content)
        assertTrue(content.contains("return %arg0"), content)
        assertClean(content)
    }

    @Test
    fun tril_with_a_dynamic_dimension_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> {
            convert("tril", mapOf("k" to 0), listOf(TypeMapper.DYNAMIC_DIM, 3), listOf(TypeMapper.DYNAMIC_DIM, 3))
        }
        assertTrue("tril requires a static shape" in (e.message ?: ""), e.message)
    }

    @Test
    fun pad2d_puts_top_and_left_in_low_and_bottom_and_right_in_high() {
        val content = convert(
            "pad2d",
            mapOf("padLeft" to 1, "padRight" to 2, "padTop" to 3, "padBottom" to 4),
            listOf(1, 2, 3, 4),
            listOf(1, 2, 10, 7),
        )
        assertTrue(content.contains("stablehlo.constant dense<0.0> : tensor<f32>"), content)
        assertTrue(
            Regex(
                """stablehlo\.pad %arg0, %v\d+, low = \[0, 0, 3, 1], high = \[0, 0, 4, 2], interior = \[0, 0, 0, 0] """ +
                    """: \(tensor<1x2x3x4xf32>, tensor<f32>\) -> tensor<1x2x10x7xf32>"""
            ).containsMatchIn(content),
            content
        )
        assertClean(content)
    }

    @Test
    fun pad2d_without_padding_parameters_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> {
            convert("pad2d", mapOf("padLeft" to 1), listOf(1, 2, 3, 4), listOf(1, 2, 3, 5))
        }
        val message = e.message ?: ""
        assertTrue("pad2d requires padLeft/padRight/padTop/padBottom" in message, message)
        assertFalse("No converter found" in message, message)
    }

    @Test
    fun pad2d_of_a_rank3_tensor_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> {
            convert(
                "pad2d", mapOf("padLeft" to 1, "padRight" to 1, "padTop" to 1, "padBottom" to 1),
                listOf(2, 3, 4), listOf(2, 5, 6),
            )
        }
        assertTrue("pad2d requires a 4D tensor" in (e.message ?: ""), e.message)
    }

    @Test
    fun unfold_is_one_strided_slice_per_window_element_concatenated_on_a_new_last_axis() {
        // n = 7, size = 3, step = 2 -> W = 3 windows; slices start at 0, 1, 2 and stop at e + 5.
        val content = convert("unfold", mapOf("dim" to 1, "size" to 3, "step" to 2), listOf(2, 7), listOf(2, 3, 3))
        assertTrue(content.contains("stablehlo.slice %arg0 [0:2:1, 0:5:2] : (tensor<2x7xf32>) -> tensor<2x3xf32>"), content)
        assertTrue(content.contains("stablehlo.slice %arg0 [0:2:1, 1:6:2] : (tensor<2x7xf32>) -> tensor<2x3xf32>"), content)
        assertTrue(content.contains("stablehlo.slice %arg0 [0:2:1, 2:7:2] : (tensor<2x7xf32>) -> tensor<2x3xf32>"), content)
        assertEquals(3, Regex("""stablehlo\.reshape %v\d+ : \(tensor<2x3xf32>\) -> tensor<2x3x1xf32>""").findAll(content).count(), content)
        assertTrue(
            Regex(
                """stablehlo\.concatenate %v\d+, %v\d+, %v\d+, dim = 2 : """ +
                    """\(tensor<2x3x1xf32>, tensor<2x3x1xf32>, tensor<2x3x1xf32>\) -> tensor<2x3x3xf32>"""
            ).containsMatchIn(content),
            content
        )
        assertClean(content)
    }

    @Test
    fun unfold_accepts_a_negative_dim_and_a_leading_axis() {
        val last = convert("unfold", mapOf("dim" to -1, "size" to 2, "step" to 1), listOf(2, 4), listOf(2, 3, 2))
        assertTrue(last.contains("stablehlo.slice %arg0 [0:2:1, 1:4:1] : (tensor<2x4xf32>) -> tensor<2x3xf32>"), last)
        assertClean(last)

        val first = convert("unfold", mapOf("dim" to 0, "size" to 2, "step" to 2), listOf(4, 3), listOf(2, 3, 2))
        assertTrue(first.contains("stablehlo.slice %arg0 [1:4:2, 0:3:1] : (tensor<4x3xf32>) -> tensor<2x3xf32>"), first)
        assertTrue(first.contains("-> tensor<2x3x2xf32>"), first)
        assertClean(first)
    }

    @Test
    fun unfold_with_a_window_larger_than_the_axis_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> {
            convert("unfold", mapOf("dim" to 1, "size" to 9, "step" to 1), listOf(2, 4), listOf(2, 1, 9))
        }
        val message = e.message ?: ""
        assertTrue("unfold parameters out of range" in message, message)
        assertFalse("No converter found" in message, message)
    }

    // ── dtypes other than FP32 ───────────────────────────────────────────────────────────────

    private class DtypeCase(val op: String, val params: Map<String, Any>, val inShape: List<Int>, val outShape: List<Int>)

    private val dtypeCases = listOf(
        DtypeCase("tril", mapOf("k" to 0), listOf(3, 3), listOf(3, 3)),
        DtypeCase(
            "pad2d", mapOf("padLeft" to 1, "padRight" to 2, "padTop" to 3, "padBottom" to 0),
            listOf(1, 2, 2, 3), listOf(1, 2, 5, 6),
        ),
        DtypeCase("unfold", mapOf("dim" to 1, "size" to 3, "step" to 2), listOf(2, 7), listOf(2, 3, 3)),
    )

    @Test
    fun every_op_keeps_the_tensor_element_type_for_float_and_integer_dtypes() {
        val dtypes = listOf(
            "FP16" to "f16", "BF16" to "bf16", "FP64" to "f64",
            "Int8" to "i8", "Int32" to "i32", "Int64" to "i64", "UInt8" to "ui8",
        )
        for ((dtype, element) in dtypes) for (c in dtypeCases) {
            val content = convert(c.op, c.params, c.inShape, c.outShape, dtype)
            val label = "${c.op} $dtype"
            assertClean(content)
            assertTrue(content.contains("-> (tensor<${c.outShape.joinToString("x")}x$element>)"), "$label result type:\n$content")
            // Besides the declared element type only tril's i32 index tensors and i1 mask may appear.
            val allowed = if (c.op == "tril") setOf(element, "i32", "i1") else setOf(element)
            val foreign = Regex("""tensor<(?:\d+x)*([a-z]+\d+)>""").findAll(content).map { it.groupValues[1] }.toSet() - allowed
            assertTrue(foreign.isEmpty(), "$label emits other element types $foreign:\n$content")
        }
    }

    @Test
    fun the_zero_fill_is_an_integer_literal_for_integer_tensors_and_a_float_literal_otherwise() {
        // `dense<0.0>` in an integer tensor (or `dense<0>` in a float one) is rejected by iree-compile.
        assertTrue(convertCase(dtypeCases[0], "Int32").contains("stablehlo.constant dense<0> : tensor<3x3xi32>"))
        assertTrue(convertCase(dtypeCases[0], "FP16").contains("stablehlo.constant dense<0.0> : tensor<3x3xf16>"))
        assertTrue(convertCase(dtypeCases[1], "Int8").contains("stablehlo.constant dense<0> : tensor<i8>"))
        assertTrue(convertCase(dtypeCases[1], "BF16").contains("stablehlo.constant dense<0.0> : tensor<bf16>"))
    }

    @Test
    fun a_dtype_without_an_mlir_element_type_is_rejected_not_exported_as_f32() {
        // Ternary has no StableHLO element type; exporting it as f32 would misstate the data.
        for (c in dtypeCases) {
            val e = assertFailsWith<IllegalArgumentException>("${c.op} Ternary must fail") { convertCase(c, "Ternary") }
            assertTrue("has no MLIR element type" in (e.message ?: ""), "${c.op}: ${e.message}")
        }
    }

    private fun convertCase(c: DtypeCase, dtype: String): String = convert(c.op, c.params, c.inShape, c.outShape, dtype)

    private fun assertClean(content: String) {
        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Conversion failed"), content)
        assertFalse(content.contains("Unsupported"), content)
    }

    private fun convert(
        opName: String, params: Map<String, Any>, inShape: List<Int>, outShape: List<Int>, dtype: String = "FP32",
    ): String = StableHloConverterFactory.createExtended()
        .convert(oneNodeGraph(opName, params, inShape, outShape, dtype), "${opName}_test").content

    private fun oneNodeGraph(
        opName: String, params: Map<String, Any>, inShape: List<Int>, outShape: List<Int>, dtype: String,
    ): ComputeGraph {
        val graph = DefaultComputeGraph()
        val input = GraphNode(
            id = "x",
            operation = fixtureOp("input", "input", emptyMap()),
            inputs = emptyList(),
            outputs = listOf(TensorSpec("x", inShape, dtype))
        )
        val node = GraphNode(
            id = "n1",
            operation = fixtureOp(opName, "trace", params),
            inputs = listOf(TensorSpec("x", inShape, dtype)),
            outputs = listOf(TensorSpec("y", outShape, dtype))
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
