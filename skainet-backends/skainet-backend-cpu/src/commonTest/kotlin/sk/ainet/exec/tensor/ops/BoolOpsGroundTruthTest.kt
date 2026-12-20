package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32

/**
 * Comparisons, logic and `where` of the CPU backend against PyTorch: every case of ground
 * truth suite TS-024 ([BoolOpsGroundTruth]), on every target. The suite stores a boolean tensor
 * as 1 and 0. Its gradients are checked on the JVM by the ground truth integration test.
 */
class BoolOpsGroundTruthTest {
    private val ctx = DirectCpuExecutionContext()
    private val ops = ctx.ops

    private fun tensor(t: BoolOpsGroundTruth.Tensor): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*t.shape), FP32::class, t.data)

    private fun mask(t: BoolOpsGroundTruth.Tensor): Tensor<Bool, Boolean> =
        ctx.fromBooleanArray(Shape(*t.shape), BooleanArray(t.data.size) { t.data[it] != 0f })

    private fun run(case: BoolOpsGroundTruth.Case): Tensor<*, *> {
        val inputs = case.inputs
        return when (case.operation) {
            "greater" -> ops.greater(tensor(inputs[0]), tensor(inputs[1]))
            "greater_equal" -> ops.greaterEqual(tensor(inputs[0]), tensor(inputs[1]))
            "less" -> ops.less(tensor(inputs[0]), tensor(inputs[1]))
            "less_equal" -> ops.lessEqual(tensor(inputs[0]), tensor(inputs[1]))
            "equal" -> ops.equal(tensor(inputs[0]), tensor(inputs[1]))
            "not_equal" -> ops.notEqual(tensor(inputs[0]), tensor(inputs[1]))
            "logical_not" -> ops.logicalNot(mask(inputs[0]))
            "logical_and" -> ops.logicalAnd(mask(inputs[0]), mask(inputs[1]))
            "logical_or" -> ops.logicalOr(mask(inputs[0]), mask(inputs[1]))
            "logical_xor" -> ops.logicalXor(mask(inputs[0]), mask(inputs[1]))
            "where" -> ops.where(mask(inputs[0]), tensor(inputs[1]), tensor(inputs[2]))
            else -> error("TS-024 case '${case.name}' has an operation this test does not know: ${case.operation}")
        }
    }

    @Test
    fun every_case_matches_pytorch_exactly() {
        for (case in BoolOpsGroundTruth.cases) {
            val result = run(case)
            assertEquals(case.result.shape.toList(), result.shape.dimensions.toList(), "shape of ${case.name}")
            if (case.operation != "where") assertEquals<Any>(Bool::class, result.dtype, "type of ${case.name}")
            val actual = result.data.copyToFloatArray()
            val expected = case.result.data
            for (i in expected.indices) {
                // Nothing is rounded: a mask is 1 or 0 and where copies. NaN is not equal to itself.
                val same = expected[i] == actual[i] || (expected[i].isNaN() && actual[i].isNaN())
                assertTrue(same, "${case.name} at $i: expected ${expected[i]}, got ${actual[i]}")
            }
        }
    }

    @Test
    fun the_suite_covers_every_operation() {
        assertEquals(
            setOf(
                "greater", "greater_equal", "less", "less_equal", "equal", "not_equal",
                "logical_not", "logical_and", "logical_or", "logical_xor", "where",
            ),
            BoolOpsGroundTruth.cases.map { it.operation }.toSet(),
        )
        assertEquals(26, BoolOpsGroundTruth.cases.size)
    }
}
