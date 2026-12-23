package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * The array kernels of Int32 tensors (#1767). An operation that only moves elements has to give
 * what the same operation gives for an Int64 tensor of the same values, which has its own
 * tests; the arithmetic is checked against values worked out here, with the wrap of 32 bits.
 */
class Int32KernelsTest {
    private val ctx = DirectCpuExecutionContext()
    private val ops = ctx.ops

    /** Distinct values of both signs; the largest need all 32 bits. */
    private fun values(count: Int): IntArray = IntArray(count) { (it - count / 2) * 97_000_003 + it }

    private fun ints(vararg dims: Int, values: IntArray = values(Shape(*dims).volume)): Tensor<Int32, Int> =
        ctx.fromIntArray(Shape(*dims), Int32::class, values)

    private fun longs(vararg dims: Int): Tensor<Int64, Long> {
        val v = values(Shape(*dims).volume)
        return ctx.fromLongArray(Shape(*dims), LongArray(v.size) { v[it].toLong() })
    }

    private fun read(tensor: Tensor<*, *>): LongArray {
        val dims = tensor.shape.dimensions
        val index = IntArray(dims.size)
        return LongArray(tensor.shape.volume) {
            val value = (tensor.data.get(*index) as Number).toLong()
            var axis = dims.size - 1
            while (axis >= 0 && ++index[axis] == dims[axis]) index[axis--] = 0
            value
        }
    }

    private fun same(expected: Tensor<Int64, Long>, actual: Tensor<*, *>, what: String) {
        assertEquals<Any>(Int32::class, actual.dtype, "type after $what")
        assertEquals(expected.shape.dimensions.toList(), actual.shape.dimensions.toList(), "shape after $what")
        assertContentEquals(expected.toLongArray(), read(actual), what)
    }

    @Suppress("UNCHECKED_CAST")
    private fun index(vararg positions: Long): Tensor<DType, *> =
        ctx.fromLongArray(Shape(positions.size), positions) as Tensor<DType, *>

    @Test
    fun the_operations_that_move_elements_give_what_they_give_for_int64() {
        same(ops.reshape(longs(2, 3, 4), Shape(4, 6)), ops.reshape(ints(2, 3, 4), Shape(4, 6)), "reshape")
        same(ops.transpose(longs(3, 5)), ops.transpose(ints(3, 5)), "transpose")
        for (axes in listOf(intArrayOf(2, 0, 1), intArrayOf(2, 1, 0), intArrayOf(0, 2, 1), intArrayOf(0, 1, 2))) {
            same(ops.permute(longs(2, 3, 4), axes), ops.permute(ints(2, 3, 4), axes), "permute ${axes.toList()}")
        }
        for (dim in 0..2) {
            same(
                ops.concat(listOf(longs(2, 3, 4), longs(2, 3, 4)), dim),
                ops.concat(listOf(ints(2, 3, 4), ints(2, 3, 4)), dim), "concat along $dim",
            )
            same(ops.narrow(longs(3, 4, 5), dim, 1, 2), ops.narrow(ints(3, 4, 5), dim, 1, 2), "narrow along $dim")
            val expected = ops.split(longs(3, 4, 5), 2, dim)
            val parts = ops.split(ints(3, 4, 5), 2, dim)
            assertEquals(expected.size, parts.size, "parts of a split along $dim")
            for (i in parts.indices) same(expected[i], parts[i], "split along $dim, part $i")
        }
    }

    @Test
    fun indexSelect_copies_single_elements_and_whole_blocks() {
        // Along the last axis a block is one element; along the first of [4, 40] it is 40.
        for ((dims, dim) in listOf(listOf(5, 6) to 1, listOf(5, 6) to 0, listOf(4, 40) to 0, listOf(2, 4, 40) to 1)) {
            val shape = dims.toIntArray()
            val picked = index(3, 0, 3, 1)
            same(ops.indexSelect(longs(*shape), picked, dim), ops.indexSelect(ints(*shape), picked, dim), "indexSelect of $dims along $dim")
        }
    }

    @Test
    fun gatherNd_copies_rows() {
        @Suppress("UNCHECKED_CAST")
        val rows = ctx.fromLongArray(Shape(3, 1), longArrayOf(2, 0, 2)) as Tensor<DType, *>
        same(ops.gatherNd(longs(3, 40), rows), ops.gatherNd(ints(3, 40), rows), "gatherNd of rows of 40")
        same(ops.gatherNd(longs(3, 4), rows), ops.gatherNd(ints(3, 4), rows), "gatherNd of rows of 4")
    }

    @Test
    fun arithmetic_of_two_tensors_of_one_shape_wraps_at_32_bits() {
        val a = ints(2, 3, values = intArrayOf(7, -7, Int.MAX_VALUE, Int.MIN_VALUE, 65536, 0))
        val b = ints(2, 3, values = intArrayOf(3, 3, 1, -1, 65536, 5))
        assertContentEquals(longArrayOf(10, -4, Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong(), 131072, 5), read(ops.add(a, b)), "add")
        assertContentEquals(longArrayOf(4, -10, Int.MAX_VALUE - 1L, Int.MIN_VALUE + 1L, 0, -5), read(ops.subtract(a, b)), "subtract")
        assertContentEquals(longArrayOf(21, -21, Int.MAX_VALUE.toLong(), Int.MIN_VALUE.toLong(), 0, 0), read(ops.multiply(a, b)), "multiply")
        // Cut toward zero; the one quotient that does not fit wraps to itself.
        assertContentEquals(longArrayOf(2, -2, Int.MAX_VALUE.toLong(), Int.MIN_VALUE.toLong(), 1, 0), read(ops.divide(a, b)), "divide")
        assertEquals<Any>(Int32::class, ops.add(a, b).dtype)
    }

    @Test
    fun division_by_zero_gives_zero() {
        val a = ints(4, values = intArrayOf(7, -7, 0, Int.MIN_VALUE))
        assertContentEquals(longArrayOf(0, 0, 0, 0), read(ops.divide(a, ints(4, values = IntArray(4)))))
        assertContentEquals(longArrayOf(0, 0, 0, 0), read(ops.divide(a, ints(1, values = intArrayOf(0)))))
    }

    @Test
    fun arithmetic_broadcasts_a_single_value_a_row_and_a_column() {
        val grid = ints(2, 3, values = intArrayOf(1, 2, 3, 4, 5, 6))
        val one = ints(1, values = intArrayOf(10))
        val row = ints(3, values = intArrayOf(10, 20, 30))
        val column = ints(2, 1, values = intArrayOf(100, 200))
        assertContentEquals(longArrayOf(11, 12, 13, 14, 15, 16), read(ops.add(grid, one)), "grid + value")
        assertContentEquals(longArrayOf(9, 8, 7, 6, 5, 4), read(ops.subtract(one, grid)), "value - grid")
        assertContentEquals(longArrayOf(10, 40, 90, 40, 100, 180), read(ops.multiply(grid, row)), "grid * row")
        assertContentEquals(longArrayOf(100, 50, 33, 50, 40, 33), read(ops.divide(column, grid)), "column / grid")
        assertContentEquals(longArrayOf(110, 120, 130, 210, 220, 230), read(ops.add(column, row)), "column + row")
        assertEquals(listOf(2, 3), ops.add(column, row).shape.dimensions.toList())
    }

    @Test
    fun unfold_of_integers_gives_the_windows_the_element_path_gives() {
        // Windows of one element (a block copy and a step along the last axis), overlapping
        // windows, and windows along an inner axis.
        val cases = listOf(
            Triple(listOf(4, 40), 0, 1 to 2), Triple(listOf(3, 9), 1, 1 to 2), Triple(listOf(3, 9), 1, 4 to 2),
            Triple(listOf(2, 6, 3), 1, 3 to 1), Triple(listOf(5, 4), 0, 2 to 3),
        )
        for ((dims, dim, form) in cases) {
            val (size, step) = form
            val shape = dims.toIntArray()
            val volume = Shape(*shape).volume
            val windows = (dims[dim] - size) / step + 1
            // What the definition says: window w, element k of the axis is element w * step + k.
            val strides = IntArray(dims.size).also { st -> var acc = 1; for (i in dims.indices.reversed()) { st[i] = acc; acc *= dims[i] } }
            val outDims = dims.toMutableList().also { it[dim] = windows } + size
            val expected = LongArray(outDims.fold(1) { x, y -> x * y })
            val v = values(volume)
            val index = IntArray(outDims.size)
            for (o in expected.indices) {
                var flat = 0
                for (i in dims.indices) flat += (if (i == dim) index[i] * step + index[dims.size] else index[i]) * strides[i]
                expected[o] = v[flat].toLong()
                var axis = outDims.size - 1
                while (axis >= 0 && ++index[axis] == outDims[axis]) index[axis--] = 0
            }
            val what = "unfold of $dims along $dim, size $size, step $step"
            val fromInts = ops.unfold(ints(*shape), dim, size, step)
            assertEquals(outDims, fromInts.shape.dimensions.toList(), what)
            assertEquals<Any>(Int32::class, fromInts.dtype, what)
            assertContentEquals(expected, read(fromInts), "$what, Int32")
            val fromLongs = ops.unfold(longs(*shape), dim, size, step)
            assertEquals<Any>(Int64::class, fromLongs.dtype, what)
            assertContentEquals(expected, fromLongs.toLongArray(), "$what, Int64")
        }
    }
}
