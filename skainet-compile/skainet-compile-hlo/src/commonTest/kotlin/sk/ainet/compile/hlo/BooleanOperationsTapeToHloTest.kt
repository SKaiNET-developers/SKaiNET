package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse

/**
 * Tape-records the comparisons, the logic operations and `where` (#1705) and exports them, so
 * the names and element types the tracer writes are the ones [BooleanOperationsConverter]
 * accepts. A `Bool` tensor is `i1` in the module.
 */
class BooleanOperationsTapeToHloTest {

    @Test
    fun each_comparison_exports_as_one_compare() {
        val directions = mapOf<String, (TensorOps, Tensor<FP32, Float>, Tensor<FP32, Float>) -> Tensor<*, *>>(
            "GT" to { ops, a, b -> ops.greater(a, b) },
            "GE" to { ops, a, b -> ops.greaterEqual(a, b) },
            "LT" to { ops, a, b -> ops.less(a, b) },
            "LE" to { ops, a, b -> ops.lessEqual(a, b) },
            "EQ" to { ops, a, b -> ops.equal(a, b) },
            "NE" to { ops, a, b -> ops.notEqual(a, b) },
        )
        for ((direction, body) in directions) {
            val content = export("compare_$direction", Shape(2, 4), Shape(2, 4)) { ops, a, b -> body(ops, a, b) }
            assertContains(
                content,
                "stablehlo.compare $direction, %arg0, %arg1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>",
            )
            assertContains(content, "-> (tensor<2x4xi1>)")
        }
    }

    @Test
    fun a_comparison_broadcasts_its_operands_first() {
        val content = export("compare_broadcast", Shape(2, 4), Shape(4)) { ops, a, b -> ops.greater(a, b) }
        assertContains(content, "stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<4xf32>) -> tensor<2x4xf32>")
        assertContains(content, "stablehlo.compare GT, %arg0,")
    }

    @Test
    fun logic_exports_on_i1() {
        val content = export("logic", Shape(2, 4), Shape(2, 4)) { ops, a, b ->
            val p = ops.greater(a, b)
            val q = ops.equal(a, b)
            ops.logicalXor(ops.logicalOr(ops.logicalAnd(p, q), ops.logicalNot(p)), q)
        }
        for (primitive in listOf("stablehlo.and", "stablehlo.or", "stablehlo.xor", "stablehlo.not")) {
            assertEquals(1, Regex("${Regex.escape(primitive)} %[^:]+: tensor<2x4xi1>").findAll(content).count(), "$primitive in\n$content")
        }
    }

    @Test
    fun where_exports_as_select() {
        val content = export("where", Shape(2, 4), Shape()) { ops, a, b -> ops.where(ops.greater(a, b), a, b) }
        // The scalar is widened for the comparison and again for the branch.
        assertEquals(2, Regex("stablehlo.broadcast_in_dim %arg1, dims = \\[] : \\(tensor<f32>\\) -> tensor<2x4xf32>").findAll(content).count(), content)
        assertContains(content, Regex("stablehlo.select %\\w+, %arg0, %\\w+ : tensor<2x4xi1>, tensor<2x4xf32>"))
        assertContains(content, "-> (tensor<2x4xf32>)")
    }

    private fun export(
        name: String,
        shapeA: Shape,
        shapeB: Shape,
        body: (TensorOps, Tensor<FP32, Float>, Tensor<FP32, Float>) -> Tensor<*, *>,
    ): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val a = ctx.fromFloatArray<FP32, Float>(shape = shapeA, dtype = FP32::class, data = FloatArray(shapeA.volume))
        val b = ctx.fromFloatArray<FP32, Float>(shape = shapeB, dtype = FP32::class, data = FloatArray(shapeB.volume))
        val ids = listOf(a, b).map { ctx.session.refOf(it as Tensor<*, *>).id }.toSet()

        val (tape, _) = ctx.record { body(ctx.ops, a, b) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = ids)
        val content = StableHloConverterFactory.createExtended().convert(graph, name).content

        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Unsupported"), content)
        assertFalse(content.contains("tensor<?"), content)
        return content
    }
}
