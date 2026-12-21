package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.Int64

/**
 * The operations that only move elements keep every bit of an Int64 tensor. The values are
 * integers that neither a float32 nor a float64 can hold, so a path through floats shows.
 */
class Int64ShapeOpsTest {
    private val ctx = DirectCpuExecutionContext()
    private val ops = ctx.ops

    /** [count] integers past 2^53; the element at position `i` ends in `i`. */
    private fun values(count: Int): LongArray = LongArray(count) { BASE + it }

    private fun tensor(vararg dims: Int): Tensor<Int64, Long> = ctx.fromLongArray(Shape(*dims), values(Shape(*dims).volume))

    private fun check(expectedShape: List<Int>, expectedPositions: List<Int>, actual: Tensor<Int64, Long>, what: String) {
        assertEquals<Any>(Int64::class, actual.dtype, "type after $what")
        assertEquals(expectedShape, actual.shape.dimensions.toList(), "shape after $what")
        assertContentEquals(LongArray(expectedPositions.size) { BASE + expectedPositions[it] }, actual.toLongArray(), what)
    }

    @Test
    fun reshape_flatten_squeeze_and_unsqueeze_keep_the_elements_in_order() {
        val all = (0 until 24).toList()
        check(listOf(4, 6), all, ops.reshape(tensor(2, 3, 4), Shape(4, 6)), "reshape")
        check(listOf(2, 12), all, ops.flatten(tensor(2, 3, 4), 1, 2), "flatten")
        check(listOf(2, 12), all, ops.squeeze(tensor(2, 1, 12), 1), "squeeze")
        check(listOf(2, 1, 12), all, ops.unsqueeze(tensor(2, 12), 1), "unsqueeze")
    }

    @Test
    fun transpose_and_permute_move_whole_integers() {
        check(listOf(3, 2), listOf(0, 3, 1, 4, 2, 5), ops.transpose(tensor(2, 3)), "transpose")
        check(
            listOf(3, 1, 2), listOf(0, 3, 1, 4, 2, 5),
            ops.permute(tensor(1, 2, 3), intArrayOf(2, 0, 1)), "permute",
        )
        // 2 x 3 x 4 with the axes reversed: position [k, j, i] of the result is [i, j, k] of the input.
        val reversed = (0 until 4).flatMap { k -> (0 until 3).flatMap { j -> (0 until 2).map { i -> i * 12 + j * 4 + k } } }
        check(listOf(4, 3, 2), reversed, ops.permute(tensor(2, 3, 4), intArrayOf(2, 1, 0)), "permute, axes reversed")
    }

    @Test
    fun concat_and_split_move_whole_integers() {
        val a = tensor(2, 3)
        check(listOf(4, 3), (0 until 6) + (0 until 6), ops.concat(listOf(a, a), 0), "concat along 0")
        check(listOf(2, 6), listOf(0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5), ops.concat(listOf(a, a), 1), "concat along 1")
        val parts = ops.split(tensor(2, 4), 3, 1)
        check(listOf(2, 3), listOf(0, 1, 2, 4, 5, 6), parts[0], "split, first part")
        check(listOf(2, 1), listOf(3, 7), parts[1], "split, rest")
    }

    @Test
    fun narrow_and_unfold_move_whole_integers() {
        check(listOf(2, 2), listOf(1, 2, 5, 6), ops.narrow(tensor(2, 4), 1, 1, 2), "narrow")
        check(listOf(2, 2), listOf(4, 5, 6, 7), ops.narrow(tensor(4, 2), 0, 2, 2), "narrow rows")
        check(listOf(2, 3), listOf(0, 1, 2, 2, 3, 4), ops.unfold(tensor(5), 0, 3, 2), "unfold")
    }

    @Test
    fun an_operation_on_the_result_of_another_reads_the_moved_integers() {
        val moved = ops.transpose(ops.narrow(tensor(3, 4), 1, 1, 2))
        check(listOf(2, 3), listOf(1, 5, 9, 2, 6, 10), moved, "narrow then transpose")
        check(listOf(2, 3), listOf(1, 5, 9, 2, 6, 10), ops.add(moved, ctx.fromLongArray(Shape(1), longArrayOf(0L))), "then add")
    }

    private companion object {
        /** 2^53 + 1: the first integer a float64 cannot hold. */
        const val BASE = 9_007_199_254_740_993L
    }
}
