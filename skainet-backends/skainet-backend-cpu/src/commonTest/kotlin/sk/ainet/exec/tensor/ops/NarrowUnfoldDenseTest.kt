package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/**
 * `narrow` and `unfold` on dense floats copy blocks of the source array. Each result is checked
 * against the definition of the operation, read one element at a time from the input.
 */
class NarrowUnfoldDenseTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops = ctx.ops

    private val shapes = listOf(Shape(7), Shape(3, 5), Shape(2, 3, 4), Shape(2, 3, 4, 5), Shape(1, 6, 1), Shape(4, 1))

    private fun tensor(shape: Shape): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { it + 0.5f })

    /** Every index of [dims], in row-major order. */
    private fun indices(dims: IntArray): Sequence<IntArray> = sequence {
        val total = dims.fold(1) { a, b -> a * b }
        for (flat in 0 until total) {
            val index = IntArray(dims.size)
            var rest = flat
            for (d in dims.size - 1 downTo 0) {
                index[d] = rest % dims[d]
                rest /= dims[d]
            }
            yield(index)
        }
    }

    @Test
    fun narrow_takes_the_run_of_slices_on_every_axis() {
        for (shape in shapes) for (dim in 0 until shape.rank) {
            val size = shape.dimensions[dim]
            val x = tensor(shape)
            for (start in 0 until size) for (length in 0..(size - start)) {
                val result = ops.narrow(x, dim, start, length)
                val dims = shape.dimensions.copyOf().also { it[dim] = length }
                assertEquals(Shape(dims), result.shape)
                val expected = indices(dims).map { index ->
                    x.data.get(*index.copyOf().also { it[dim] += start })
                }.toList().toFloatArray()
                assertContentEquals(expected, result.data.copyToFloatArray(), "$shape dim $dim start $start length $length")
            }
        }
    }

    @Test
    fun narrow_reads_a_negative_axis_from_the_end() {
        val x = tensor(Shape(2, 3, 4))
        assertContentEquals(
            ops.narrow(x, 2, 1, 2).data.copyToFloatArray(),
            ops.narrow(x, -1, 1, 2).data.copyToFloatArray(),
        )
    }

    @Test
    fun unfold_takes_every_window_on_every_axis() {
        for (shape in shapes) for (dim in 0 until shape.rank) {
            val dimSize = shape.dimensions[dim]
            val x = tensor(shape)
            for (size in 1..dimSize) for (step in 1..(dimSize + 1)) {
                val result = ops.unfold(x, dim, size, step)
                val windows = (dimSize - size) / step + 1
                val dims = shape.dimensions.copyOf().also { it[dim] = windows } + size
                assertEquals(Shape(dims), result.shape)
                val expected = indices(dims).map { index ->
                    val source = index.copyOf(shape.rank)
                    source[dim] = index[dim] * step + index[shape.rank]
                    x.data.get(*source)
                }.toList().toFloatArray()
                assertContentEquals(expected, result.data.copyToFloatArray(), "$shape dim $dim size $size step $step")
            }
        }
    }

    @Test
    fun a_result_of_narrow_is_an_input_like_any_other() {
        // The block copy reads through the window of its input: a narrowed tensor has to be one too.
        val x = tensor(Shape(4, 6))
        val twice = ops.narrow(ops.narrow(x, 0, 1, 2), 1, 2, 3)
        assertContentEquals(floatArrayOf(8.5f, 9.5f, 10.5f, 14.5f, 15.5f, 16.5f), twice.data.copyToFloatArray())
        val everyOther = ops.unfold(ops.narrow(x, 0, 3, 1), 1, 1, 2)
        assertEquals(Shape(1, 3, 1), everyOther.shape)
        assertContentEquals(floatArrayOf(18.5f, 20.5f, 22.5f), everyOther.data.copyToFloatArray())
    }
}
