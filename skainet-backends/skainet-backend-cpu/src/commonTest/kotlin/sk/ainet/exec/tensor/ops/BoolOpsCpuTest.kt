package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.and
import sk.ainet.lang.tensor.greater
import sk.ainet.lang.tensor.not
import sk.ainet.lang.tensor.or
import sk.ainet.lang.tensor.toBooleanArray
import sk.ainet.lang.tensor.where
import sk.ainet.lang.tensor.xor
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/** Comparisons, logic and `where` of the CPU backend (#1705). */
class BoolOpsCpuTest {
    private val ctx = CpuExecutionContext.create()
    private val ops = ctx.ops

    private fun floats(vararg values: Float, shape: Shape = Shape(values.size)): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, values)

    private fun ints(vararg values: Int, shape: Shape = Shape(values.size)): Tensor<Int32, Int> =
        ctx.fromIntArray(shape, Int32::class, values)

    private fun bools(vararg values: Boolean, shape: Shape = Shape(values.size)): Tensor<Bool, Boolean> =
        ctx.fromBooleanArray(shape, values)

    private fun Tensor<Bool, Boolean>.bits(): String = toBooleanArray().joinToString("") { if (it) "1" else "0" }

    @Test
    fun the_six_comparisons_return_bool_tensors() {
        val a = floats(1f, 2f, 3f)
        val b = floats(2f, 2f, 2f)

        assertEquals(Bool::class, ops.greater(a, b).dtype)
        assertEquals("001", ops.greater(a, b).bits())
        assertEquals("011", ops.greaterEqual(a, b).bits())
        assertEquals("100", ops.less(a, b).bits())
        assertEquals("110", ops.lessEqual(a, b).bits())
        assertEquals("010", ops.equal(a, b).bits())
        assertEquals("101", ops.notEqual(a, b).bits())
    }

    @Test
    fun a_comparison_with_nan_is_false_except_not_equal() {
        val a = floats(Float.NaN, 1f, Float.NaN)
        val b = floats(1f, Float.NaN, Float.NaN)

        assertEquals("000", ops.greater(a, b).bits())
        assertEquals("000", ops.greaterEqual(a, b).bits())
        assertEquals("000", ops.less(a, b).bits())
        assertEquals("000", ops.lessEqual(a, b).bits())
        assertEquals("000", ops.equal(a, b).bits())
        assertEquals("111", ops.notEqual(a, b).bits())
    }

    @Test
    fun negative_zero_equals_zero_and_infinities_order() {
        val a = floats(-0f, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY)
        val b = floats(0f, -Float.MAX_VALUE, Float.POSITIVE_INFINITY)

        assertEquals("101", ops.equal(a, b).bits())
        assertEquals("010", ops.less(a, b).bits())
    }

    @Test
    fun comparisons_broadcast() {
        val column = floats(1f, 2f, 3f, shape = Shape(3, 1))
        val row = floats(1f, 3f, shape = Shape(1, 2))

        val result = ops.greaterEqual(column, row)

        assertEquals(Shape(3, 2), result.shape)
        assertEquals("101011", result.bits())
        assertEquals("011", ops.greater(floats(1f, 2f, 3f), floats(1f, shape = Shape())).bits())
    }

    @Test
    fun integers_are_compared_as_integers() {
        assertEquals("100", ops.less(ints(-5, 7, 9), ints(0, 7, 8)).bits())
        assertEquals("010", ops.equal(ints(Int.MAX_VALUE, Int.MIN_VALUE, 0), ints(Int.MAX_VALUE - 1, Int.MIN_VALUE, 1)).bits())
    }

    @Test
    fun bool_tensors_compare_for_equality() {
        val a = bools(true, true, false, false)
        val b = bools(true, false, true, false)

        assertEquals("1001", ops.equal(a, b).bits())
        assertEquals("0110", ops.notEqual(a, b).bits())
    }

    @Test
    fun operands_of_two_element_types_are_refused() {
        @Suppress("UNCHECKED_CAST")
        val asFloat = ints(1, 2) as Tensor<FP32, Float>
        val error = assertFailsWith<IllegalArgumentException> { ops.greater(floats(1f, 2f), asFloat) }
        assertEquals("greater: the operands differ in element type, FP32 and Int32", error.message)
    }

    @Test
    fun logic_follows_the_truth_tables() {
        context(ctx) {
            val a = bools(true, true, false, false)
            val b = bools(true, false, true, false)

            assertEquals("0011", (!a).bits())
            assertEquals("1000", (a and b).bits())
            assertEquals("1110", (a or b).bits())
            assertEquals("0110", (a xor b).bits())
        }
    }

    @Test
    fun logic_broadcasts() {
        val column = bools(true, false, shape = Shape(2, 1))
        val row = bools(true, false, true, shape = Shape(1, 3))

        val result = ops.logicalAnd(column, row)

        assertEquals(Shape(2, 3), result.shape)
        assertEquals("101000", result.bits())
    }

    @Test
    fun where_takes_each_element_from_the_chosen_branch() {
        val condition = bools(true, false, true)
        val result = ops.where(condition, floats(1f, 2f, 3f), floats(10f, 20f, 30f))

        assertEquals(FP32::class, result.dtype)
        assertContentEquals(floatArrayOf(1f, 20f, 3f), result.data.copyToFloatArray())
        assertContentEquals(
            floatArrayOf(1f, 20f, 3f),
            ops.where(condition, ints(1, 2, 3), ints(10, 20, 30)).data.copyToFloatArray(),
        )
    }

    @Test
    fun where_with_minus_infinity_leaves_no_nan() {
        context(ctx) {
            val x = floats(0.5f, -1f, 2f, 0f)
            val keep = x greater floats(0f, shape = Shape())
            val minusInfinity = floats(Float.NEGATIVE_INFINITY, shape = Shape())

            val masked = keep.where(x, minusInfinity).data.copyToFloatArray()

            assertContentEquals(floatArrayOf(0.5f, Float.NEGATIVE_INFINITY, 2f, Float.NEGATIVE_INFINITY), masked)
            assertFalse(masked.any { it.isNaN() })
            // The arithmetic form of the same mask does produce NaN: 1 * -inf is fine, 0 * -inf is not.
            @Suppress("UNCHECKED_CAST")
            val numeric = ops.convert(ops.logicalNot(keep), FP32) as Tensor<FP32, Float>
            val arithmetic = ops.add(x, ops.multiply(numeric, minusInfinity)).data.copyToFloatArray()
            assertEquals(2, arithmetic.count { it.isNaN() })
        }
    }

    @Test
    fun where_broadcasts_the_condition_and_both_branches() {
        val condition = bools(true, false, shape = Shape(2, 1))
        val a = floats(1f, 2f, 3f, shape = Shape(1, 3))
        val b = floats(-1f, shape = Shape())

        val result = ops.where(condition, a, b)

        assertEquals(Shape(2, 3), result.shape)
        assertContentEquals(floatArrayOf(1f, 2f, 3f, -1f, -1f, -1f), result.data.copyToFloatArray())
    }

    @Test
    fun where_keeps_the_gradient_requirement_of_its_branches() {
        val a = floats(1f, 2f)
        val result = ops.where(bools(true, false), a, floats(3f, 4f))
        assertEquals(a.requiresGrad, result.requiresGrad)
        assertFalse(ops.greater(a, a).requiresGrad)
    }
}
