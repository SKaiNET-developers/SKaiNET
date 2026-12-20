package sk.ainet.lang.types

import sk.ainet.lang.memory.Storage
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.DenseLongArrayTensorData
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.LongArrayTensorData
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotSame
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** The storage of an [Int64] tensor: one `Long` per element, exact beyond what a float or a double holds. */
class Int64Test {
    private val factory = DenseTensorDataFactory()

    /** Neighbours a float (2^24), a double (2^53) and an Int (2^31) can not tell apart, and both ends of the range. */
    private val exact = longArrayOf(
        0L, -1L, 16_777_217L, -16_777_217L, 2_147_483_648L, -2_147_483_649L,
        9_007_199_254_740_993L, -9_007_199_254_740_993L, Long.MAX_VALUE, Long.MIN_VALUE,
    )

    @Test
    fun an_element_takes_eight_bytes() {
        assertEquals(64, Int64.sizeInBits)
        assertEquals(8, Int64.sizeInBytes)
        assertSame(Int64, DType.int64())
        assertSame(Int64, DType.findByName("Int64"))
    }

    @Test
    fun values_are_kept_exactly() {
        val data = factory.fromLongArray<Int64, Long>(Shape(2, 5), Int64::class, exact)
        assertIs<DenseLongArrayTensorData<*>>(data)
        assertContentEquals(exact, data.copyToLongArray())
        assertEquals(16_777_217L, data[0, 2])
        assertEquals(Long.MIN_VALUE, data[1, 4])
        data[0, 0] = 9_007_199_254_740_993L
        assertEquals(9_007_199_254_740_993L, data[0, 0])
    }

    @Test
    fun from_an_array_copies_and_wrap_does_not() {
        val source = longArrayOf(1L, 2L, 3L)
        val copied = factory.fromLongArray<Int64, Long>(Shape(3), Int64::class, source) as LongArrayTensorData<*>
        val wrapped = factory.wrapLongArray<Int64, Long>(Shape(3), Int64::class, source) as LongArrayTensorData<*>
        assertNotSame(source, copied.buffer)
        assertSame(source, wrapped.buffer)
        source[0] = 99L
        assertEquals(1L, copied.buffer[0])
        assertEquals(99L, wrapped.buffer[0])
    }

    @Test
    fun the_size_of_the_array_has_to_match_the_shape() {
        assertFailsWith<IllegalArgumentException> {
            factory.fromLongArray<Int64, Long>(Shape(2, 2), Int64::class, longArrayOf(1L, 2L, 3L))
        }
    }

    @Test
    fun zeros_ones_and_full_fill_every_element() {
        val shape = Shape(2, 3)
        assertContentEquals(LongArray(6), (factory.zeros<Int64, Long>(shape, Int64::class) as LongArrayTensorData<*>).buffer)
        assertContentEquals(LongArray(6) { 1L }, (factory.ones<Int64, Long>(shape, Int64::class) as LongArrayTensorData<*>).buffer)
        val full = factory.full<Int64, Long>(shape, Int64::class, 9_007_199_254_740_993L) as LongArrayTensorData<*>
        assertContentEquals(LongArray(6) { 9_007_199_254_740_993L }, full.buffer)
    }

    @Test
    fun init_calls_the_generator_with_the_index_of_each_element() {
        val data = factory.init<Int64, Long>(Shape(2, 3), Int64::class) { (it[0] * 10 + it[1]).toLong() + 4_000_000_000L }
        assertContentEquals(
            longArrayOf(0, 1, 2, 10, 11, 12).map { it + 4_000_000_000L }.toLongArray(),
            (data as LongArrayTensorData<*>).buffer,
        )
    }

    @Test
    fun random_values_stay_inside_their_bounds_and_repeat_with_a_seed() {
        val first = factory.uniform<Int64, Long>(Shape(100), Int64::class, -5f, 5f, Random(3)) as LongArrayTensorData<*>
        val second = factory.uniform<Int64, Long>(Shape(100), Int64::class, -5f, 5f, Random(3)) as LongArrayTensorData<*>
        assertTrue(first.buffer.all { it in -5L..4L })
        assertContentEquals(first.buffer, second.buffer)
        val drawn = factory.randomInit<Int64, Long>(Shape(4), Int64::class, { it.nextLong() }, Random(5)) as LongArrayTensorData<*>
        val random = Random(5)
        assertContentEquals(LongArray(4) { random.nextLong() }, drawn.buffer)
    }

    @Test
    fun ints_are_widened() {
        val data = factory.fromIntArray<Int64, Long>(Shape(3), Int64::class, intArrayOf(Int.MIN_VALUE, -1, Int.MAX_VALUE))
        assertContentEquals(
            longArrayOf(Int.MIN_VALUE.toLong(), -1L, Int.MAX_VALUE.toLong()),
            (data as LongArrayTensorData<*>).buffer,
        )
    }

    @Test
    fun as_floats_a_large_integer_is_rounded() {
        val data = factory.fromLongArray<Int64, Long>(Shape(3), Int64::class, longArrayOf(3L, 16_777_217L, -7L))
        assertContentEquals(floatArrayOf(3f, 16_777_216f, -7f), data.copyToFloatArray())
    }

    @Test
    fun the_view_is_dense_int64_over_the_same_array() {
        val data = factory.fromLongArray<Int64, Long>(Shape(2, 2), Int64::class, longArrayOf(5L, 6L, 7L, 8L)) as LongArrayTensorData<*>
        val view = data.view
        assertSame(Int64, view.format.dtype)
        assertTrue(view.format.isDense)
        val heap = assertIs<Storage.Heap>(view.storage)
        assertSame(data.buffer, heap.longs)
        assertEquals(8, heap.elementBytes)
        assertEquals(32L, heap.sizeBytes)
        assertEquals(7f, view.get(1, 0))
        assertSame(view, data.view, "one view for the life of the data")
    }

    @Test
    fun heap_storage_of_longs_slices_by_whole_elements() {
        val storage = Storage.Heap.wrap(longArrayOf(1L, 2L, 3L, 4L))
        val slice = storage.slice(8, 16)
        assertSame(storage.longs, slice.longs)
        assertEquals(1, slice.arrayOffset)
        assertEquals(2, slice.elementCount)
        assertFailsWith<IllegalArgumentException> { storage.slice(4, 8) }
        assertEquals(24L, Storage.Heap.longs(3).sizeBytes)
    }
}
