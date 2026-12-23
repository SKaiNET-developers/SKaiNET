package sk.ainet.exec.tensor.ops

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.gatherElements
import sk.ainet.lang.tensor.gatherNd
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.tensor.topK
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * `gatherElements`, `gatherNd` and `topK`: values worked out by hand, every result against a
 * plain loop over coordinates, and what each of them refuses.
 */
class IndexOpsTest {
    private val ctx = CpuExecutionContext()
    private val ops = ctx.ops

    private fun floats(shape: Shape, values: FloatArray): Tensor<FP32, Float> = ctx.fromFloatArray(shape, FP32::class, values)
    private fun longs(shape: Shape, vararg values: Long): Tensor<Int64, Long> = ctx.fromLongArray(shape, values)
    private fun ints(shape: Shape, vararg values: Int): Tensor<Int32, Int> = ctx.fromIntArray(shape, Int32::class, values)

    private fun random(seed: Int, shape: Shape): Tensor<FP32, Float> {
        val random = Random(seed)
        return floats(shape, FloatArray(shape.volume) { random.nextFloat() * 20 - 10 })
    }

    private fun randomPositions(seed: Int, shape: Shape, size: Int): Tensor<Int64, Long> {
        val random = Random(seed)
        return ctx.fromLongArray(shape, LongArray(shape.volume) { random.nextInt(size).toLong() })
    }

    private fun strides(dims: IntArray): IntArray {
        val strides = IntArray(dims.size)
        var stride = 1
        for (d in dims.size - 1 downTo 0) { strides[d] = stride; stride *= dims[d] }
        return strides
    }

    private fun coordinates(flat: Int, dims: IntArray): IntArray {
        val strides = strides(dims)
        var rest = flat
        return IntArray(dims.size) { d -> (rest / strides[d]).also { rest %= strides[d] } }
    }

    private fun flat(coordinates: IntArray, dims: IntArray): Int = coordinates.indices.sumOf { coordinates[it] * strides(dims)[it] }

    // ---- gatherElements ----

    @Test
    fun gather_elements_reads_one_element_for_every_index() {
        context(ctx) {
            val x = floats(Shape(2, 3), floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))
            // Along axis 1: each row picks from itself.
            val byColumn = x.gatherElements(longs(Shape(2, 2), 2, 0, 1, 1), dim = 1)
            assertContentEquals(floatArrayOf(3f, 1f, 5f, 5f), byColumn.data.copyToFloatArray())
            assertEquals(Shape(2, 2), byColumn.shape)
            // Along axis 0: each column picks from itself, and an index can come twice.
            val byRow = x.gatherElements(longs(Shape(3, 3), 0, 1, 1, 1, 0, 0, 1, 1, 0), dim = 0)
            assertContentEquals(floatArrayOf(1f, 5f, 6f, 4f, 2f, 3f, 4f, 5f, 3f), byRow.data.copyToFloatArray())
        }
    }

    @Test
    fun gather_elements_agrees_with_a_loop_over_coordinates_on_every_axis() {
        context(ctx) {
            val dims = intArrayOf(3, 4, 5)
            val x = random(1, Shape(*dims))
            val values = x.data.copyToFloatArray()
            for (dim in 0..2) {
                // Shorter than the input on the other axes, longer on the axis itself.
                val indexDims = intArrayOf(2, 3, 4).also { it[dim] = 7 }
                val indices = randomPositions(10 + dim, Shape(*indexDims), dims[dim])
                val positions = indices.toLongArray()
                val expected = FloatArray(positions.size) { i ->
                    val at = coordinates(i, indexDims)
                    at[dim] = positions[i].toInt()
                    values[flat(at, dims)]
                }
                assertContentEquals(expected, x.gatherElements(indices, dim).data.copyToFloatArray(), "dim $dim")
                assertContentEquals(expected, x.gatherElements(indices, dim - 3).data.copyToFloatArray(), "dim ${dim - 3}")
            }
        }
    }

    @Test
    fun gather_elements_keeps_every_bit_of_an_int64_and_takes_int32_indices() {
        context(ctx) {
            val x = longs(Shape(2, 2), BIG, BIG + 1, -BIG, 7)
            val picked = x.gatherElements(ints(Shape(2, 3), 1, 0, 1, 0, 0, 1), dim = 1)
            assertEquals<Any>(Int64::class, picked.dtype)
            assertContentEquals(longArrayOf(BIG + 1, BIG, BIG + 1, -BIG, -BIG, 7), picked.toLongArray())
            val small = ints(Shape(4), 10, 20, 30, 40).gatherElements(longs(Shape(2), 3, 0), dim = 0)
            assertEquals<Any>(Int32::class, small.dtype)
            assertContentEquals(floatArrayOf(40f, 10f), small.data.copyToFloatArray())
        }
    }

    @Test
    fun gather_elements_of_bool_data_takes_the_path_without_a_kernel() {
        context(ctx) {
            val mask = ctx.fromBooleanArray(Shape(2, 2), booleanArrayOf(true, false, false, true))
            val picked = mask.gatherElements(longs(Shape(2, 2), 1, 0, 1, 1), dim = 1)
            assertContentEquals(floatArrayOf(0f, 1f, 1f, 1f), picked.data.copyToFloatArray())
        }
    }

    @Test
    fun gather_elements_refuses_what_it_cannot_read() {
        context(ctx) {
            val x = random(2, Shape(2, 3))
            assertFailsWith<IndexOutOfBoundsException> { x.gatherElements(longs(Shape(2, 1), 0, 3), dim = 1) }
            assertFailsWith<IndexOutOfBoundsException> { x.gatherElements(longs(Shape(2, 1), -1, 0), dim = 1) }
            // An index beyond an Int is refused, not wrapped into range.
            assertFailsWith<IndexOutOfBoundsException> { x.gatherElements(longs(Shape(2, 1), 4_294_967_296L, 0), dim = 1) }
            assertFailsWith<IllegalArgumentException> { x.gatherElements(longs(Shape(2), 0, 1), dim = 1) }
            assertFailsWith<IllegalArgumentException> { x.gatherElements(longs(Shape(3, 1), 0, 1, 2), dim = 1) }
            assertFailsWith<IllegalArgumentException> { x.gatherElements(longs(Shape(2, 1), 0, 1), dim = 2) }
            assertFailsWith<IllegalArgumentException> { x.gatherElements(floats(Shape(2, 1), floatArrayOf(0f, 1f)), dim = 1) }
        }
    }

    // ---- gatherNd ----

    @Test
    fun gather_nd_reads_elements_rows_and_planes() {
        context(ctx) {
            val x = floats(Shape(2, 2, 2), FloatArray(8) { it.toFloat() })
            // Full rows of three positions: one element each.
            val elements = x.gatherNd(longs(Shape(2, 3), 0, 1, 1, 1, 0, 0))
            assertEquals(Shape(2), elements.shape)
            assertContentEquals(floatArrayOf(3f, 4f), elements.data.copyToFloatArray())
            // Rows of two positions: a row of the last axis each.
            val rows = x.gatherNd(longs(Shape(2, 2), 0, 1, 1, 0))
            assertEquals(Shape(2, 2), rows.shape)
            assertContentEquals(floatArrayOf(2f, 3f, 4f, 5f), rows.data.copyToFloatArray())
            // Rows of one position: a plane each, here the second plane and then the first.
            val planes = x.gatherNd(longs(Shape(2, 1), 1, 0))
            assertEquals(Shape(2, 2, 2), planes.shape)
            assertContentEquals(floatArrayOf(4f, 5f, 6f, 7f, 0f, 1f, 2f, 3f), planes.data.copyToFloatArray())
            // One row with nothing in front of it: the result has no axis.
            val one = x.gatherNd(longs(Shape(3), 1, 1, 0))
            assertEquals(0, one.shape.rank)
            assertContentEquals(floatArrayOf(6f), one.data.copyToFloatArray())
        }
    }

    @Test
    fun gather_nd_with_batch_axes_reads_each_row_from_its_own_batch() {
        context(ctx) {
            val x = floats(Shape(2, 2, 2), FloatArray(8) { it.toFloat() })
            // One batch axis, rows of one position: batch 0 takes its row 1, batch 1 its row 0.
            val rows = x.gatherNd(longs(Shape(2, 1), 1, 0), batchDims = 1)
            assertEquals(Shape(2, 2), rows.shape)
            assertContentEquals(floatArrayOf(2f, 3f, 4f, 5f), rows.data.copyToFloatArray())
            // Rows of two positions, three for each batch: elements.
            val elements = x.gatherNd(longs(Shape(2, 3, 2), 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1), batchDims = 1)
            assertEquals(Shape(2, 3), elements.shape)
            assertContentEquals(floatArrayOf(0f, 3f, 1f, 6f, 5f, 7f), elements.data.copyToFloatArray())
        }
    }

    @Test
    fun gather_nd_agrees_with_a_loop_over_coordinates() {
        context(ctx) {
            val dims = intArrayOf(3, 4, 5, 6)
            val x = random(3, Shape(*dims))
            val values = x.data.copyToFloatArray()
            for (batchDims in 0..2) {
                for (rowLength in 1..(4 - batchDims)) {
                    val random = Random(100 * batchDims + rowLength)
                    val leading = dims.copyOf(batchDims) + intArrayOf(5)
                    val rows = leading.fold(1) { a, b -> a * b }
                    val positions = LongArray(rows * rowLength) { random.nextInt(dims[batchDims + it % rowLength]).toLong() }
                    val indices = ctx.fromLongArray(Shape(*(leading + intArrayOf(rowLength))), positions)
                    val tail = dims.copyOfRange(batchDims + rowLength, 4)
                    val inner = tail.fold(1) { a, b -> a * b }
                    val expected = FloatArray(rows * inner) { i ->
                        val row = i / inner
                        val batch = coordinates(row, leading).copyOf(batchDims)
                        val picked = IntArray(rowLength) { positions[row * rowLength + it].toInt() }
                        values[flat(batch + picked + coordinates(i % inner, tail), dims)]
                    }
                    val result = x.gatherNd(indices, batchDims)
                    assertEquals(Shape(*(leading + tail)), result.shape, "batchDims $batchDims, rows of $rowLength")
                    assertContentEquals(expected, result.data.copyToFloatArray(), "batchDims $batchDims, rows of $rowLength")
                }
            }
        }
    }

    @Test
    fun gather_nd_keeps_every_bit_of_an_int64_as_elements_and_as_blocks() {
        context(ctx) {
            val x = ctx.fromLongArray(Shape(3, 20), LongArray(60) { BIG + it })
            assertContentEquals(longArrayOf(BIG + 45, BIG), x.gatherNd(longs(Shape(2, 2), 2, 5, 0, 0)).toLongArray())
            assertContentEquals(LongArray(20) { BIG + 40 + it }, x.gatherNd(longs(Shape(1, 1), 2)).toLongArray())
        }
    }

    @Test
    fun gather_nd_refuses_what_it_cannot_read() {
        context(ctx) {
            val x = random(4, Shape(2, 3))
            assertFailsWith<IndexOutOfBoundsException> { x.gatherNd(longs(Shape(1, 2), 0, 3)) }
            assertFailsWith<IndexOutOfBoundsException> { x.gatherNd(longs(Shape(1, 2), -1, 0)) }
            assertFailsWith<IllegalArgumentException> { x.gatherNd(longs(Shape(1, 3), 0, 0, 0)) }
            assertFailsWith<IllegalArgumentException> { x.gatherNd(longs(Shape(3, 1), 0, 0, 0), batchDims = 1) }
            assertFailsWith<IllegalArgumentException> { x.gatherNd(floats(Shape(1, 1), floatArrayOf(0f))) }
        }
    }

    // ---- topK ----

    @Test
    fun top_k_gives_the_largest_first_and_where_they_were() {
        context(ctx) {
            val x = floats(Shape(2, 4), floatArrayOf(1f, 9f, 3f, 7f, -2f, -8f, 0f, -1f))
            val top = x.topK(2)
            assertEquals(Shape(2, 2), top.values.shape)
            assertContentEquals(floatArrayOf(9f, 7f, 0f, -1f), top.values.data.copyToFloatArray())
            assertContentEquals(longArrayOf(1, 3, 2, 3), top.indices.toLongArray())
            val bottom = x.topK(2, largest = false)
            assertContentEquals(floatArrayOf(1f, 3f, -8f, -2f), bottom.values.data.copyToFloatArray())
            assertContentEquals(longArrayOf(0, 2, 1, 0), bottom.indices.toLongArray())
            // Along axis 0 the lanes are the columns.
            val columns = x.topK(1, dim = 0)
            assertContentEquals(floatArrayOf(1f, 9f, 3f, 7f), columns.values.data.copyToFloatArray())
            assertContentEquals(longArrayOf(0, 0, 0, 0), columns.indices.toLongArray())
        }
    }

    @Test
    fun top_k_puts_the_lower_position_first_between_equal_values() {
        context(ctx) {
            val x = floats(Shape(6), floatArrayOf(3f, 5f, 3f, 5f, 3f, 5f))
            assertContentEquals(longArrayOf(1, 3, 5, 0, 2, 4), x.topK(6).indices.toLongArray())
            assertContentEquals(longArrayOf(0, 2, 4, 1, 3, 5), x.topK(6, largest = false).indices.toLongArray())
            assertContentEquals(longArrayOf(1, 3), x.topK(2).indices.toLongArray())
            // -0.0 and 0.0 are equal.
            val zeros = floats(Shape(4), floatArrayOf(0f, -0f, 0f, -0f))
            assertContentEquals(longArrayOf(0, 1, 2, 3), zeros.topK(4).indices.toLongArray())
            assertContentEquals(longArrayOf(0, 1, 2, 3), zeros.topK(4, largest = false).indices.toLongArray())
        }
    }

    @Test
    fun top_k_counts_nan_as_the_largest_and_orders_the_infinities() {
        context(ctx) {
            val x = floats(Shape(5), floatArrayOf(1f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN))
            assertContentEquals(longArrayOf(1, 4, 2, 0, 3), x.topK(5).indices.toLongArray())
            assertContentEquals(longArrayOf(3, 0, 2, 1, 4), x.topK(5, largest = false).indices.toLongArray())
        }
    }

    @Test
    fun top_k_agrees_with_a_stable_sort_of_every_lane() {
        context(ctx) {
            val dims = intArrayOf(3, 7, 4)
            // Few distinct values, so that equal ones meet often.
            val random = Random(5)
            val x = floats(Shape(*dims), FloatArray(84) { random.nextInt(6).toFloat() })
            val values = x.data.copyToFloatArray()
            for (dim in 0..2) for (largest in listOf(true, false)) for (k in listOf(0, 1, 2, dims[dim])) {
                val top = x.topK(k, dim, largest)
                val outDims = dims.copyOf().also { it[dim] = k }
                assertEquals(Shape(*outDims), top.values.shape)
                val positions = top.indices.toLongArray()
                val picked = top.values.data.copyToFloatArray()
                for (i in positions.indices) {
                    val at = coordinates(i, outDims)
                    val rank = at[dim]
                    val lane = (0 until dims[dim]).map { p -> at.copyOf().also { it[dim] = p } }.map { values[flat(it, dims)] }
                    val order = lane.indices.sortedWith(
                        if (largest) compareByDescending<Int> { lane[it] }.thenBy { it } else compareBy<Int> { lane[it] }.thenBy { it },
                    )
                    assertEquals(order[rank].toLong(), positions[i], "dim $dim, largest $largest, k $k, element $i")
                    assertEquals(lane[order[rank]], picked[i], "dim $dim, largest $largest, k $k, element $i")
                }
            }
        }
    }

    @Test
    fun top_k_compares_int64_and_int32_values_as_integers() {
        context(ctx) {
            // Equal as floats, different as integers.
            val x = longs(Shape(5), BIG, BIG + 1, BIG + 2, -BIG - 1, -BIG)
            val top = x.topK(3)
            assertEquals<Any>(Int64::class, top.values.dtype)
            assertContentEquals(longArrayOf(BIG + 2, BIG + 1, BIG), top.values.toLongArray())
            assertContentEquals(longArrayOf(2, 1, 0), top.indices.toLongArray())
            assertContentEquals(longArrayOf(3, 4), x.topK(2, largest = false).indices.toLongArray())
            val small = ints(Shape(4), 16_777_216, 16_777_217, 16_777_218, 5).topK(2)
            assertEquals<Any>(Int32::class, small.values.dtype)
            assertContentEquals(longArrayOf(2, 1), small.indices.toLongArray())
        }
    }

    @Test
    fun top_k_refuses_a_k_beyond_the_axis_and_an_axis_that_is_not_there() {
        context(ctx) {
            val x = random(6, Shape(2, 3))
            assertFailsWith<IllegalArgumentException> { x.topK(4) }
            assertFailsWith<IllegalArgumentException> { x.topK(-1) }
            assertFailsWith<IllegalArgumentException> { x.topK(1, dim = 2) }
            assertTrue(x.topK(0).values.shape.volume == 0)
        }
    }

    private companion object {
        /** The first whole number a float64 cannot tell from its neighbour. */
        const val BIG = 9_007_199_254_740_993L
    }
}
