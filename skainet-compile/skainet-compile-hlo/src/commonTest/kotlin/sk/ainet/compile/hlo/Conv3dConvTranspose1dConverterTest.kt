package sk.ainet.compile.hlo

import sk.ainet.compile.hlo.converters.NeuralNetOperationsConverter
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.graph.GraphEdge
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.Operation
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.tensor.ops.ValidationResult
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Lowerings for the convolutions of the StableHLO coverage tracking issue (#1389): conv3d
 * (#1398) and convTranspose1d (#1399). The hand-built graphs carry the name and parameters the
 * tracer records; the traced tests record the ops on a tape and export that.
 */
class Conv3dConvTranspose1dConverterTest {

    @Test
    fun traced_names_are_registered_with_their_exact_casing() {
        val registry = StableHloOperationRegistry()
        registry.register(NeuralNetOperationsConverter())
        assertTrue(registry.isSupported("conv3d"))
        assertTrue(registry.isSupported("convTranspose1d"))
    }

    // ── conv3d ───────────────────────────────────────────────────────────────────────────────

    @Test
    fun conv3d_lowers_to_a_convolution_with_three_spatial_dims() {
        // input [1,2,4,5,6], weight [4,1,3,3,3] with groups = 2, stride (1,2,3), padding (1,0,2), dilation (1,1,2)
        val content = convertTwoInput(
            opName = "conv3d",
            params = mapOf(
                "stride" to listOf(1, 2, 3), "padding" to listOf(1, 0, 2), "dilation" to listOf(1, 1, 2), "groups" to 2,
            ),
            inputShape = listOf(1, 2, 4, 5, 6), weightShape = listOf(4, 1, 3, 3, 3), outputShape = listOf(1, 4, 4, 2, 2),
        )
        assertContains(content, "stablehlo.convolution(%arg0, %arg1)")
        assertContains(content, "dim_numbers = [b, f, 0, 1, 2]x[o, i, 0, 1, 2]->[b, f, 0, 1, 2]")
        assertContains(content, "stride = [1, 2, 3]")
        assertContains(content, "pad = [[1, 1], [0, 0], [2, 2]]")
        assertContains(content, "rhs_dilate = [1, 1, 2]")
        assertContains(content, "feature_group_count = 2 : i64")
        assertContains(content, ": (tensor<1x2x4x5x6xf32>, tensor<4x1x3x3x3xf32>) -> tensor<1x4x4x2x2xf32>")
        assertFalse(content.contains("broadcast_in_dim"), "no bias, no broadcast:\n$content")
        assertClean(content)
    }

    @Test
    fun conv3d_accepts_a_triple_and_defaults() {
        val content = convertTwoInput(
            opName = "conv3d",
            params = mapOf("stride" to Triple(2, 2, 2)),
            inputShape = listOf(1, 1, 4, 4, 4), weightShape = listOf(2, 1, 2, 2, 2), outputShape = listOf(1, 2, 2, 2, 2),
        )
        assertContains(content, "stride = [2, 2, 2]")
        assertContains(content, "pad = [[0, 0], [0, 0], [0, 0]]")
        assertContains(content, "rhs_dilate = [1, 1, 1]")
        assertContains(content, "feature_group_count = 1 : i64")
        assertClean(content)
    }

    @Test
    fun conv3d_with_a_two_element_stride_is_a_named_failure() {
        val e = assertFailsWith<HloConversionException> {
            convertTwoInput(
                opName = "conv3d",
                params = mapOf("stride" to listOf(1, 2)),
                inputShape = listOf(1, 1, 4, 4, 4), weightShape = listOf(2, 1, 2, 2, 2), outputShape = listOf(1, 2, 3, 3, 3),
            )
        }
        val message = e.message ?: ""
        assertTrue("conv3d stride/padding/dilation must each be an Int or three Ints" in message, message)
        assertFalse("No converter found" in message, message)
    }

    @Test
    fun traced_conv3d_with_bias_exports() {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val input = ctx.fromFloatArray<FP32, Float>(Shape(1, 2, 4, 4, 4), FP32::class, FloatArray(2 * 64))
        val weight = ctx.fromFloatArray<FP32, Float>(Shape(3, 2, 2, 2, 2), FP32::class, FloatArray(3 * 2 * 8))
        val bias = ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, FloatArray(3))
        val inputRefId = ctx.session.refOf(input as Tensor<*, *>).id

        val (tape, _) = ctx.record {
            ctx.ops.conv3d(input, weight, bias, stride = Triple(1, 2, 1), padding = Triple(1, 0, 1))
        }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(inputRefId))
        val content = StableHloConverterFactory.createExtended().convert(graph, "conv3d").content

        assertContains(content, "dim_numbers = [b, f, 0, 1, 2]x[o, i, 0, 1, 2]->[b, f, 0, 1, 2]")
        assertContains(content, "stride = [1, 2, 1]")
        assertContains(content, "pad = [[1, 1], [0, 0], [1, 1]]")
        // D: (4 + 2 - 2) / 1 + 1 = 5, H: (4 - 2) / 2 + 1 = 2, W: 5
        assertContains(content, "-> tensor<1x3x5x2x5xf32>")
        assertContains(content, "dims = [1] : (tensor<3xf32>) -> tensor<1x3x5x2x5xf32>")
        assertContains(content, "stablehlo.add")
        assertFalse(content.contains("tensor<?"), content)
        assertClean(content)
    }

    // ── convTranspose1d ──────────────────────────────────────────────────────────────────────

    @Test
    fun convTranspose1d_lowers_to_an_lhs_dilated_convolution_with_a_flipped_kernel() {
        // input [1,2,5], weight [C_in=2, C_out=3, K=3], stride 2, padding 1, outputPadding 1, dilation 1
        // -> L_out = (5-1)*2 - 2 + 2 + 1 + 1 = 10; pad low = 1*(3-1) - 1 = 1, pad high = 1 + 1 = 2.
        val content = convertTwoInput(
            opName = "convTranspose1d",
            params = mapOf("stride" to 2, "padding" to 1, "outputPadding" to 1, "dilation" to 1, "groups" to 1),
            inputShape = listOf(1, 2, 5), weightShape = listOf(2, 3, 3), outputShape = listOf(1, 3, 10),
        )
        assertContains(content, "stablehlo.reverse %arg1, dims = [2] : tensor<2x3x3xf32>")
        assertContains(content, "dim_numbers = [b, f, 0]x[i, o, 0]->[b, f, 0]")
        assertContains(content, "stride = [1]")
        assertContains(content, "pad = [[1, 2]]")
        assertContains(content, "lhs_dilate = [2]")
        assertContains(content, "rhs_dilate = [1]")
        assertContains(content, ": (tensor<1x2x5xf32>, tensor<2x3x3xf32>) -> tensor<1x3x10xf32>")
        assertClean(content)
    }

    @Test
    fun convTranspose1d_dilation_scales_the_padding_rewrite() {
        // K = 3, dilation 2, padding 0 -> pad low = high = 2 * (3 - 1) = 4
        val content = convertTwoInput(
            opName = "convTranspose1d",
            params = mapOf("stride" to 1, "padding" to 0, "outputPadding" to 0, "dilation" to 2, "groups" to 1),
            inputShape = listOf(1, 2, 5), weightShape = listOf(2, 3, 3), outputShape = listOf(1, 3, 9),
        )
        assertContains(content, "pad = [[4, 4]]")
        assertContains(content, "rhs_dilate = [2]")
        assertClean(content)
    }

    @Test
    fun convTranspose1d_grouped_lowering_is_rejected() {
        val e = assertFailsWith<HloConversionException> {
            convertTwoInput(
                opName = "convTranspose1d",
                params = mapOf("stride" to 1, "padding" to 0, "outputPadding" to 0, "dilation" to 1, "groups" to 2),
                inputShape = listOf(1, 2, 5), weightShape = listOf(2, 3, 3), outputShape = listOf(1, 6, 7),
            )
        }
        val message = e.message ?: ""
        assertTrue("convTranspose1d lowering supports groups == 1 only" in message, message)
        assertFalse("No converter found" in message, message)
    }

    @Test
    fun traced_convTranspose1d_with_bias_exports() {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val input = ctx.fromFloatArray<FP32, Float>(Shape(1, 2, 5), FP32::class, FloatArray(10))
        val weight = ctx.fromFloatArray<FP32, Float>(Shape(2, 3, 3), FP32::class, FloatArray(18))
        val bias = ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, FloatArray(3))
        val inputRefId = ctx.session.refOf(input as Tensor<*, *>).id

        val (tape, _) = ctx.record {
            ctx.ops.convTranspose1d(input, weight, bias, stride = 2, padding = 1, outputPadding = 1)
        }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(inputRefId))
        val content = StableHloConverterFactory.createExtended().convert(graph, "convTranspose1d").content

        assertContains(content, "dims = [2] : tensor<2x3x3xf32>")
        assertContains(content, "dim_numbers = [b, f, 0]x[i, o, 0]->[b, f, 0]")
        assertContains(content, "pad = [[1, 2]]")
        assertContains(content, "lhs_dilate = [2]")
        assertContains(content, "-> tensor<1x3x10xf32>")
        assertContains(content, "dims = [1] : (tensor<3xf32>) -> tensor<1x3x10xf32>")
        assertFalse(content.contains("tensor<?"), content)
        assertClean(content)
    }

    // ── dtypes other than FP32 ───────────────────────────────────────────────────────────────

    private fun conv3dIn(dtype: String): String = convertTwoInput(
        opName = "conv3d", params = mapOf("stride" to listOf(1, 1, 1)),
        inputShape = listOf(1, 2, 3, 4, 4), weightShape = listOf(3, 2, 2, 2, 2), outputShape = listOf(1, 3, 2, 3, 3),
        dtype = dtype, biasShape = listOf(3),
    )

    private fun convTranspose1dIn(dtype: String): String = convertTwoInput(
        opName = "convTranspose1d", params = mapOf("stride" to 2, "padding" to 1, "outputPadding" to 1),
        inputShape = listOf(1, 2, 5), weightShape = listOf(2, 3, 3), outputShape = listOf(1, 3, 10),
        dtype = dtype, biasShape = listOf(3),
    )

    @Test
    fun both_ops_keep_the_tensor_element_type_for_float_and_integer_dtypes() {
        val dtypes = listOf(
            "FP16" to "f16", "BF16" to "bf16", "FP64" to "f64",
            "Int8" to "i8", "Int32" to "i32", "Int64" to "i64", "UInt8" to "ui8",
        )
        for ((dtype, element) in dtypes) {
            val cases = listOf(
                "conv3d" to (conv3dIn(dtype) to "tensor<1x3x2x3x3x$element>"),
                "convTranspose1d" to (convTranspose1dIn(dtype) to "tensor<1x3x10x$element>"),
            )
            for ((op, pair) in cases) {
                val (content, resultType) = pair
                assertClean(content)
                assertContains(content, "-> ($resultType)", message = "$op $dtype result type:\n$content")
                // The lowering has no constants of its own, so no other element type may appear.
                val foreign = Regex("""tensor<(?:\d+x)*([a-z]+\d+)>""").findAll(content)
                    .map { it.groupValues[1] }.filter { it != element }.toSet()
                assertTrue(foreign.isEmpty(), "$op $dtype emits other element types $foreign:\n$content")
            }
        }
    }

    @Test
    fun a_dtype_without_an_mlir_element_type_is_rejected_not_exported_as_f32() {
        // Ternary has no StableHLO element type; exporting it as f32 would misstate the data.
        val conv = assertFailsWith<IllegalArgumentException> { conv3dIn("Ternary") }
        assertTrue("has no MLIR element type" in (conv.message ?: ""), conv.message)
        val convT = assertFailsWith<IllegalArgumentException> { convTranspose1dIn("Ternary") }
        assertTrue("has no MLIR element type" in (convT.message ?: ""), convT.message)
    }

    private fun assertClean(content: String) {
        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Conversion failed"), content)
        assertFalse(content.contains("Unsupported"), content)
    }

    private fun convertTwoInput(
        opName: String,
        params: Map<String, Any>,
        inputShape: List<Int>,
        weightShape: List<Int>,
        outputShape: List<Int>,
        dtype: String = "FP32",
        biasShape: List<Int>? = null,
    ): String {
        val graph = DefaultComputeGraph()
        val inputSpec = TensorSpec("input", inputShape, dtype)
        val weightSpec = TensorSpec("weight", weightShape, dtype)
        val biasSpec = biasShape?.let { TensorSpec("bias", it, dtype) }
        val input = GraphNode("input", fixtureOp("input", "input", emptyMap()), emptyList(), listOf(inputSpec))
        val weight = GraphNode("weight", fixtureOp("input", "input", emptyMap()), emptyList(), listOf(weightSpec))
        val conv = GraphNode(
            id = "conv",
            operation = fixtureOp(opName, "trace", params),
            inputs = listOfNotNull(inputSpec, weightSpec, biasSpec),
            outputs = listOf(TensorSpec("out", outputShape, dtype))
        )
        graph.addNode(input)
        graph.addNode(weight)
        graph.addNode(conv)
        graph.addEdge(GraphEdge("e1", input, conv, 0, 0, inputSpec))
        graph.addEdge(GraphEdge("e2", weight, conv, 0, 1, weightSpec))
        if (biasSpec != null) {
            val bias = GraphNode("bias", fixtureOp("input", "input", emptyMap()), emptyList(), listOf(biasSpec))
            graph.addNode(bias)
            graph.addEdge(GraphEdge("e3", bias, conv, 0, 2, biasSpec))
        }
        return StableHloConverterFactory.createExtended().convert(graph, "${opName}_test").content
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
