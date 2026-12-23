package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.ScatterReduction
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Tape-records the index operations of detection models and exports them (#1751). The modules
 * written here were compiled with `iree-compile` 3.11 for `llvm-cpu` and run with
 * `iree-run-module`; each gave the values of NumPy for the same inputs, the reductions of
 * `scatterNd` with a repeated index row and the integer `topK` with the smallest `Int64`.
 */
class IndexOperationsTapeToHloTest {

    @Test
    fun gatherNd_is_one_gather_over_the_index_rows() {
        val content = export("gather_nd", Shape(4, 5, 6), Shape(3, 2)) { ops, data, rows -> ops.gatherNd(data, rows, 0) }
        assertContains(
            content,
            "offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, " +
                "slice_sizes = array<i64: 1, 1, 6>",
        )
        assertContains(content, ": (tensor<4x5x6xf32>, tensor<3x2xi64>) -> tensor<3x6xf32>")
    }

    @Test
    fun gatherNd_of_single_elements_has_no_offset_axes() {
        val content = export("gather_nd_elements", Shape(4, 5), Shape(2, 3, 2)) { ops, data, rows -> ops.gatherNd(data, rows, 0) }
        assertContains(content, "offset_dims = [], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>")
        assertContains(content, ": (tensor<4x5xf32>, tensor<2x3x2xi64>) -> tensor<2x3xf32>")
    }

    @Test
    fun gatherElements_joins_the_positions_with_an_iota_of_the_other_axes() {
        val content = export("gather_elements", Shape(3, 4), Shape(3, 2)) { ops, data, at -> ops.gatherElements(data, at, 1) }
        assertContains(content, "stablehlo.iota dim = 0 : tensor<3x2xi64>")
        assertFalse(content.contains("stablehlo.iota dim = 1"), content)
        assertContains(content, "dim = 2 : (tensor<3x2x1xi64>, tensor<3x2x1xi64>) -> tensor<3x2x2xi64>")
        assertContains(content, "slice_sizes = array<i64: 1, 1>")
        assertContains(content, ": (tensor<3x4xf32>, tensor<3x2x2xi64>) -> tensor<3x2xf32>")
    }

    @Test
    fun scatterNd_writes_the_update_or_combines_it() {
        val expected = mapOf(
            ScatterReduction.NONE to null,
            ScatterReduction.ADD to "stablehlo.add",
            ScatterReduction.MULTIPLY to "stablehlo.multiply",
            ScatterReduction.MAX to "stablehlo.maximum",
            ScatterReduction.MIN to "stablehlo.minimum",
        )
        for ((reduction, op) in expected) {
            val content = export("scatter_${reduction.name.lowercase()}", Shape(4, 5, 6), Shape(3, 2), Shape(3, 6)) { ops, data, rows ->
                ops.scatterNd(data, rows, updates!!, reduction)
            }
            assertContains(
                content,
                "update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>",
            )
            assertContains(content, ": (tensor<4x5x6xf32>, tensor<3x2xi64>, tensor<3x6xf32>) -> tensor<4x5x6xf32>")
            if (op == null) {
                assertFalse(Regex("stablehlo\\.(add|multiply|maximum|minimum)").containsMatchIn(content), content)
            } else {
                assertContains(content, "= $op %")
            }
        }
    }

    @Test
    fun topK_of_the_last_axis_is_one_top_k() {
        val content = export("top_k", Shape(3, 8)) { ops, data, _ ->
            val top = ops.topK(data, 2)
            // Both results are used, so both are results of the module.
            @Suppress("UNCHECKED_CAST")
            ops.add(top.values, ops.convert(top.indices, FP32) as Tensor<DType, Any?>)
        }
        assertContains(content, "chlo.top_k(%arg0, k = 2) : tensor<3x8xf32> -> (tensor<3x2xf32>, tensor<3x2xi32>)")
        assertContains(content, "(tensor<3x2xi32>) -> tensor<3x2xi64>")
        assertFalse(content.contains("stablehlo.transpose") || content.contains("stablehlo.negate"), content)
    }

    @Test
    fun topK_of_another_axis_moves_it_to_the_end_and_back() {
        val content = export("top_k_axis", Shape(3, 8, 5)) { ops, data, _ -> ops.topK(data, 2, 1).values }
        assertContains(content, "stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<3x8x5xf32>) -> tensor<3x5x8xf32>")
        assertContains(content, "k = 2) : tensor<3x5x8xf32> -> (tensor<3x5x2xf32>, tensor<3x5x2xi32>)")
        assertContains(content, "dims = [0, 2, 1] : (tensor<3x5x2xf32>) -> tensor<3x2x5xf32>")
    }

    @Test
    fun the_smallest_are_the_largest_of_the_negation() {
        val content = export("top_k_smallest", Shape(3, 8)) { ops, data, _ -> ops.topK(data, 2, -1, false).values }
        assertTrue(Regex("stablehlo\\.negate %arg0 : tensor<3x8xf32>").containsMatchIn(content), content)
        assertTrue(Regex("stablehlo\\.negate %\\w+ : tensor<3x2xf32>").containsMatchIn(content), content)
    }

    @Test
    fun the_smallest_integers_are_the_largest_of_the_complement() {
        // -x overflows for the smallest integer; ~x reverses the order of every value.
        val content = export("top_k_smallest_int", Shape(3, 8), integers = true) { ops, data, _ -> ops.topK(data, 2, -1, false).values }
        assertContains(content, "stablehlo.not %arg0 : tensor<3x8xi64>")
        assertContains(content, "k = 2) : tensor<3x8xi64> -> (tensor<3x2xi64>, tensor<3x2xi32>)")
        assertFalse(content.contains("stablehlo.negate"), content)
    }

    @Test
    fun gatherNd_with_a_batch_axis_puts_the_batch_position_in_front_of_the_rows() {
        val content = export("gather_nd_batch", Shape(2, 3, 4), Shape(2, 1)) { ops, data, rows -> ops.gatherNd(data, rows, 1) }
        assertContains(content, "stablehlo.iota dim = 0 : tensor<2xi64>")
        assertContains(content, "dim = 1 : (tensor<2x1xi64>, tensor<2x1xi64>) -> tensor<2x2xi64>")
        assertContains(
            content,
            "offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, " +
                "slice_sizes = array<i64: 1, 1, 4>",
        )
        assertContains(content, ": (tensor<2x3x4xf32>, tensor<2x2xi64>) -> tensor<2x4xf32>")
    }

    @Test
    fun gatherNd_with_two_batch_axes_and_more_index_axes() {
        val content = export("gather_nd_batch2", Shape(2, 3, 4, 5), Shape(2, 3, 6, 1)) { ops, data, rows -> ops.gatherNd(data, rows, 2) }
        assertContains(content, "stablehlo.iota dim = 0 : tensor<2x3x6xi64>")
        assertContains(content, "stablehlo.iota dim = 1 : tensor<2x3x6xi64>")
        assertContains(content, "dim = 3 : (tensor<2x3x6x1xi64>, tensor<2x3x6x1xi64>, tensor<2x3x6x1xi64>) -> tensor<2x3x6x3xi64>")
        assertContains(
            content,
            "offset_dims = [3], collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, " +
                "slice_sizes = array<i64: 1, 1, 1, 5>",
        )
        assertContains(content, ": (tensor<2x3x4x5xf32>, tensor<2x3x6x3xi64>) -> tensor<2x3x6x5xf32>")
    }

    private var updates: Tensor<DType, Any?>? = null

    private fun export(
        name: String,
        data: Shape,
        index: Shape? = null,
        update: Shape? = null,
        integers: Boolean = false,
        body: (TensorOps, Tensor<DType, Any?>, Tensor<DType, *>) -> Tensor<*, *>,
    ): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        @Suppress("UNCHECKED_CAST")
        fun floats(shape: Shape) = ctx.fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(shape.volume)) as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val a = if (integers) ctx.fromLongArray(data, LongArray(data.volume)) as Tensor<DType, Any?> else floats(data)
        @Suppress("UNCHECKED_CAST")
        val b = ctx.fromLongArray(index ?: Shape(1), LongArray((index ?: Shape(1)).volume)) as Tensor<DType, *>
        updates = update?.let { floats(it) }
        val inputs = listOfNotNull(a, b.takeIf { index != null }, updates)
        val ids = inputs.map { ctx.session.refOf(it as Tensor<*, *>).id }.toSet()

        val (tape, _) = ctx.record { body(ctx.ops, a, b) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = ids)
        val content = StableHloConverterFactory.createExtended().convert(graph, name).content

        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Unsupported"), content)
        return content
    }

    @Test
    fun a_module_that_ends_in_topK_returns_the_values_and_the_positions() {
        // Nothing reads the two results, so both are results of the module. Only the first was
        // returned before: the positions were computed and dropped.
        val graph = sk.ainet.lang.graph.DefaultComputeGraph()
        val spec = sk.ainet.lang.tensor.ops.TensorSpec("x", listOf(2, 6), "FP32")
        val input = sk.ainet.lang.graph.GraphNode("input_x", sk.ainet.lang.tensor.ops.InputOperation<FP32, Float>(), emptyList(), listOf(spec))
        val top = sk.ainet.lang.graph.GraphNode(
            "top",
            sk.ainet.lang.tensor.ops.GenericOperation("topK", mapOf("k" to 3, "dim" to -1, "largest" to true)),
            listOf(spec),
            listOf(
                sk.ainet.lang.tensor.ops.TensorSpec("values", listOf(2, 3), "FP32"),
                sk.ainet.lang.tensor.ops.TensorSpec("indices", listOf(2, 3), "Int64"),
            ),
        )
        graph.addNode(input); graph.addNode(top)
        graph.addEdge(sk.ainet.lang.graph.GraphEdge("e", input, top, 0, 0, spec))
        val content = StableHloConverterFactory.createExtended().convert(graph, "top_k_both").content
        assertContains(content, "-> (tensor<2x3xf32>, tensor<2x3xi64>)")
        assertContains(content, Regex("return %v\\d+, %v\\d+ : tensor<2x3xf32>, tensor<2x3xi64>"))
    }
}
