package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32

/**
 * Broadcasting with a tensor that has no elements: an extent of 0 against 1 is 0, as in NumPy
 * and PyTorch. The rule used to take the larger of the two and gave a result with elements.
 */
class EmptyBroadcastTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops = ctx.ops

    private fun floats(shape: Shape, vararg values: Float): Tensor<FP32, Float> = ctx.fromFloatArray(shape, FP32::class, values)

    private val empty = floats(Shape(0, 3))
    private val row = floats(Shape(1, 3), 1f, 2f, 3f)
    private val one = floats(Shape(1), 5f)

    @Test
    fun arithmetic_with_an_empty_tensor_gives_an_empty_tensor() {
        for ((name, result) in listOf(
            "add row" to ops.add(empty, row),
            "add row first" to ops.add(row, empty),
            "multiply one value" to ops.multiply(empty, one),
            "subtract itself" to ops.subtract(empty, empty),
            "divide row" to ops.divide(empty, row),
        )) {
            assertEquals(Shape(0, 3), result.shape, name)
            assertEquals(0, result.data.copyToFloatArray().size, name)
        }
    }

    @Test
    fun comparisons_logic_and_where_with_an_empty_tensor_give_an_empty_tensor() {
        val mask = ops.greater(empty, row)
        assertEquals(Shape(0, 3), mask.shape)
        assertEquals(Bool::class, mask.dtype)
        assertEquals(Shape(0, 3), ops.logicalAnd(mask, ops.lessEqual(row, empty)).shape)
        assertEquals(Shape(0, 3), ops.logicalNot(mask).shape)

        val picked = ops.where(mask, empty, one)
        assertEquals(Shape(0, 3), picked.shape)
        assertEquals(0, picked.data.copyToFloatArray().size)
    }

    @Test
    fun an_operation_on_one_empty_tensor_gives_an_empty_tensor() {
        // The Accelerate kernels take the address of element 0; an empty tensor has to go around them.
        assertEquals(Shape(0, 3), ops.relu(empty).shape)
        assertEquals(Shape(0, 3), ops.sigmoid(empty).shape)
        assertEquals(Shape(3, 0), ops.transpose(empty).shape)
    }

    @Test
    fun an_empty_extent_broadcasts_against_1_only() {
        assertFailsWith<IllegalArgumentException> { ops.add(empty, floats(Shape(2, 3), 1f, 2f, 3f, 4f, 5f, 6f)) }
    }
}
