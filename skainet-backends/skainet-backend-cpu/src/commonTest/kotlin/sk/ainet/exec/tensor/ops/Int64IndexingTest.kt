package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int64

/** `indexSelect` and `gather` with Int64 indices and Int64 tables. */
class Int64IndexingTest {
    private val ctx = DirectCpuExecutionContext()
    private val ops = ctx.ops

    @Suppress("UNCHECKED_CAST")
    private fun index(vararg values: Long): Tensor<DType, *> =
        ctx.fromLongArray(Shape(values.size), values) as Tensor<DType, *>

    private fun floats(rows: Int, columns: Int): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(rows, columns), FP32::class, FloatArray(rows * columns) { it.toFloat() })

    @Test
    fun an_index_beyond_the_range_of_an_int_is_refused_and_not_wrapped() {
        // 2^32 + 1 has the low 32 bits of 1, a valid row.
        val beyond = index(4_294_967_297L)
        assertFailsWith<IndexOutOfBoundsException> { ops.indexSelect(floats(3, 2), beyond, 0) }
        assertFailsWith<IndexOutOfBoundsException> { ops.gather(floats(3, 2), beyond, 0) }
    }

    @Test
    fun a_negative_index_and_one_past_the_end_are_refused() {
        assertFailsWith<IndexOutOfBoundsException> { ops.indexSelect(floats(3, 2), index(-1L), 0) }
        assertFailsWith<IndexOutOfBoundsException> { ops.indexSelect(floats(3, 2), index(3L), 0) }
        assertFailsWith<IndexOutOfBoundsException> { ops.indexSelect(floats(3, 2), index(2L), 1) }
    }

    @Test
    fun rows_wide_enough_for_a_block_copy_come_out_whole() {
        val table = floats(4, 40)
        val picked = ops.indexSelect(table, index(3L, 0L), 0)
        assertEquals(listOf(2, 40), picked.shape.dimensions.toList())
        assertContentEquals(FloatArray(80) { if (it < 40) 120f + it else (it - 40).toFloat() }, picked.data.copyToFloatArray())
    }

    @Test
    fun an_int64_table_keeps_every_bit_when_its_rows_are_selected() {
        val big = 9_007_199_254_740_993L
        val table = ctx.fromLongArray(Shape(3, 2), longArrayOf(big, 1L, Long.MIN_VALUE, 2L, Long.MAX_VALUE, 3L))
        val rows = ops.indexSelect(table, index(2L, 0L), 0)
        assertEquals<Any>(Int64::class, rows.dtype)
        assertContentEquals(longArrayOf(Long.MAX_VALUE, 3L, big, 1L), rows.toLongArray())
        val columns = ops.indexSelect(table, index(1L, 1L, 0L), 1)
        assertContentEquals(
            longArrayOf(1L, 1L, big, 2L, 2L, Long.MIN_VALUE, 3L, 3L, Long.MAX_VALUE),
            columns.toLongArray(),
        )
    }

    @Test
    fun a_selected_slice_of_an_int64_table_reads_from_where_the_slice_starts() {
        val table = ctx.fromLongArray(Shape(4, 2), LongArray(8) { 100L + it })
        val tail = ops.narrow(table, 0, 2, 2)
        assertContentEquals(longArrayOf(106L, 107L, 104L, 105L), ops.indexSelect(tail, index(1L, 0L), 0).toLongArray())
    }
}
