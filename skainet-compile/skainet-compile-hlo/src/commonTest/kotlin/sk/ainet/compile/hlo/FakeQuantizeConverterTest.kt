package sk.ainet.compile.hlo

import sk.ainet.compile.hlo.converters.QuantizationOperationsConverter
import sk.ainet.compile.target.FusedOpAllowList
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
 * The `fakeQuantize` lowering (#1505) on hand-built graphs, with the name and the `mode`
 * parameter the tracer records. `FakeQuantizeTapeToHloTest` covers the traced path.
 */
class FakeQuantizeConverterTest {

    @Test
    fun traced_name_is_registered() {
        val registry = StableHloOperationRegistry()
        registry.register(QuantizationOperationsConverter())
        assertTrue(registry.isSupported("fakeQuantize"))
        assertTrue("fakequantize" in StableHloConverterFactory.createExtended().supportedOperationNames.map { it.lowercase() })
    }

    @Test
    fun i8_absmax_reduces_over_the_last_axis_and_rounds_like_the_cpu_backend() {
        val c = convert(listOf(2, 4))
        val t = "tensor<2x4xf32>"
        assertTrue(Regex("""stablehlo\.abs %arg0 : $t""".esc()).containsMatchIn(c), c)
        assertTrue(
            c.contains("applies stablehlo.maximum across dimensions = [1] : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>"), c
        )
        assertTrue(c.contains("dims = [0] : (tensor<2xf32>) -> tensor<2x4xf32>"), c)
        assertTrue(c.contains("stablehlo.constant dense<127.0> : $t"), c)
        // code = clamp(-127, floor(x * (1 / scale) + 0.5), 127), in that order.
        val order = listOf("stablehlo.divide", "stablehlo.divide", "stablehlo.multiply %arg0", "stablehlo.add", "stablehlo.floor", "stablehlo.clamp", "stablehlo.multiply", "stablehlo.compare EQ", "stablehlo.select")
        var from = 0
        for (op in order) {
            val at = c.indexOf(op, from)
            assertTrue(at >= 0, "expected $op after position $from in\n$c")
            from = at + op.length
        }
        assertFalse(c.contains("round_nearest_even"), "ties must round toward positive infinity")
        assertTrue(c.contains("-> tensor<2x4xi1>"), c)
        assertTrue(Regex("""stablehlo\.select %v\d+, %v\d+, %v\d+ : tensor<2x4xi1>, tensor<2x4xf32>""").containsMatchIn(c), c)
        assertClean(c)
    }

    @Test
    fun rank_three_keeps_one_scale_per_vector() {
        val c = convert(listOf(2, 3, 4))
        assertTrue(c.contains("across dimensions = [2] : (tensor<2x3x4xf32>, tensor<f32>) -> tensor<2x3xf32>"), c)
        assertTrue(c.contains("dims = [0, 1] : (tensor<2x3xf32>) -> tensor<2x3x4xf32>"), c)
        assertClean(c)
    }

    @Test
    fun a_vector_has_a_single_scale() {
        val c = convert(listOf(5))
        assertTrue(c.contains("across dimensions = [0] : (tensor<5xf32>, tensor<f32>) -> tensor<f32>"), c)
        assertTrue(c.contains("dims = [] : (tensor<f32>) -> tensor<5xf32>"), c)
        assertClean(c)
    }

    @Test
    fun narrow_floats_compute_in_their_own_type() {
        for ((dtype, element) in listOf("FP16" to "f16", "BF16" to "bf16", "FP64" to "f64")) {
            val c = convert(listOf(2, 4), dtype)
            assertTrue(c.contains("stablehlo.constant dense<127.0> : tensor<2x4x$element>"), c)
            assertFalse(c.contains("xf32"), "$dtype module must not mention f32:\n$c")
            assertClean(c)
        }
    }

    @Test
    fun integer_tensors_are_a_named_failure() {
        val e = assertFailsWith<HloConversionException> { convert(listOf(2, 4), "Int32") }
        assertTrue("fakeQuantize: floating-point tensors only" in (e.message ?: ""), e.message)
    }

    @Test
    fun dynamic_shapes_are_a_named_failure() {
        val e = assertFailsWith<HloConversionException> { convert(listOf(TypeMapper.DYNAMIC_DIM, 4)) }
        assertTrue("fakeQuantize: static shape required" in (e.message ?: ""), e.message)
    }

    @Test
    fun an_unknown_mode_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> { convert(listOf(2, 4), mode = "U8_MINMAX") }
        assertTrue("fakeQuantize: unsupported mode 'U8_MINMAX'" in (e.message ?: ""), e.message)
    }

    @Test
    fun a_target_that_keeps_it_fused_gets_the_composite_with_the_same_body() {
        fun normalize(lines: List<String>) = lines.map { it.trim().replace(Regex("%v\\d+"), "%v").replace("%arg0", "%x") }
        val inline = StableHloConverterFactory.createBasic().convert(graph(listOf(2, 4), "FP32", "I8_ABSMAX"), "a").content
        val fused = StableHloConverterFactory.createBasic(granularity = FusedOpAllowList("test-npu", setOf("fakequantize")))
            .convert(graph(listOf(2, 4), "FP32", "I8_ABSMAX"), "b").content

        assertFalse(inline.contains("stablehlo.composite"), inline)
        assertTrue(
            fused.contains(
                "stablehlo.composite \"skainet.fake_quantize\" %arg0 {composite_attributes = {mode = \"I8_ABSMAX\"}, " +
                    "decomposition = @skainet_fakequantize_mode_i8_absmax_2x4xf32, version = 1 : i32} : (tensor<2x4xf32>) -> tensor<2x4xf32>"
            ),
            fused
        )
        val body = fused.substring(fused.indexOf("func.func private")).lines().filter { it.trim().startsWith("%v") }
        assertEquals(normalize(inline.lines().filter { it.trim().startsWith("%v") }), normalize(body))
        assertTrue(MlirValidator().validate(fused).isEmpty(), MlirValidator().validate(fused).toString())
    }

    private fun String.esc(): String = replace("<", "\\<").replace(">", "\\>")

    private fun assertClean(content: String) {
        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Conversion failed"), content)
        assertFalse(content.contains("Unsupported"), content)
        assertTrue(MlirValidator().validate(content).isEmpty(), MlirValidator().validate(content).toString())
    }

    private fun convert(shape: List<Int>, dtype: String = "FP32", mode: String = "I8_ABSMAX"): String =
        StableHloConverterFactory.createExtended().convert(graph(shape, dtype, mode), "fakeQuantize_test").content

    private fun graph(shape: List<Int>, dtype: String, mode: String): ComputeGraph {
        val graph = DefaultComputeGraph()
        val input = GraphNode("x", fixtureOp("input", "input", emptyMap()), emptyList(), listOf(TensorSpec("x", shape, dtype)))
        val node = GraphNode(
            "n1", fixtureOp("fakeQuantize", "trace", mapOf("mode" to mode)),
            listOf(TensorSpec("x", shape, dtype)), listOf(TensorSpec("y", shape, dtype))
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
