package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.LongArrayTensorData
import sk.ainet.lang.tensor.toBooleanArray
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * An [Int64] tensor from the context, and `convert` to and from it. The rules: an integer is
 * taken exactly; a float loses its fraction toward zero, becomes the nearest end of the range
 * when it is outside it, and 0 when it is NaN; to Int32 the low 32 bits are kept; to a float the
 * nearest float is taken; to Bool everything but 0 is true.
 */
class Int64TensorTest {
    private val ctx = DirectCpuExecutionContext.create()
    private val ops = ctx.ops

    private val exact = longArrayOf(0L, -1L, 16_777_217L, 2_147_483_648L, 9_007_199_254_740_993L, Long.MIN_VALUE)

    @Test
    fun a_tensor_from_longs_holds_a_copy_of_them() {
        val source = exact.copyOf()
        val tensor = ctx.fromLongArray(Shape(2, 3), source)
        source[0] = 42L
        assertEquals(Int64::class, tensor.dtype)
        assertEquals(Shape(2, 3), tensor.shape)
        assertContentEquals(exact, tensor.toLongArray())
        assertEquals(9_007_199_254_740_993L, tensor.data[1, 1])
    }

    @Test
    fun zeros_ones_and_full_from_the_context_are_int64() {
        assertContentEquals(LongArray(4), ctx.zeros<Int64, Long>(Shape(4), Int64::class).toLongArray())
        assertContentEquals(LongArray(4) { 1L }, ctx.ones<Int64, Long>(Shape(4), Int64::class).toLongArray())
        assertContentEquals(LongArray(4) { 5_000_000_000L }, ctx.full<Int64, Long>(Shape(4), Int64::class, 5_000_000_000L).toLongArray())
    }

    @Test
    fun the_kernels_get_the_array_of_the_tensor() {
        val factory = DenseTensorDataFactory()
        val cpu = DefaultCpuOps(factory)
        val data = factory.fromLongArray<Int64, Long>(Shape(3), Int64::class, longArrayOf(1L, 2L, 3L))
        val window = assertNotNull(cpu.heapLongWindow(data))
        assertSame((data as LongArrayTensorData<*>).buffer, window.arr)
        assertEquals(0, window.off)
        assertNull(cpu.heapLongWindow(factory.fromIntArray<Int32, Int>(Shape(1), Int32::class, intArrayOf(1))))
        assertNull(cpu.heapIntWindow(data))
    }

    @Test
    fun converting_to_its_own_type_gives_the_tensor_itself() {
        val tensor = ctx.fromLongArray(Shape(2), longArrayOf(1L, 2L))
        assertSame<Any>(tensor, ops.convert(tensor, Int64))
    }

    @Test
    fun from_int32_every_value_is_widened() {
        val ints = ctx.fromIntArray<Int32, Int>(Shape(3), Int32::class, intArrayOf(Int.MIN_VALUE, -1, Int.MAX_VALUE))
        val longs = ops.convert(ints, Int64)
        assertEquals(Int64::class, longs.dtype)
        @Suppress("UNCHECKED_CAST")
        assertContentEquals(
            longArrayOf(Int.MIN_VALUE.toLong(), -1L, Int.MAX_VALUE.toLong()),
            (longs as sk.ainet.lang.tensor.Tensor<Int64, *>).toLongArray(),
        )
    }

    @Test
    fun from_a_float_the_fraction_goes_toward_zero_and_the_range_is_kept() {
        val floats = ctx.fromFloatArray<FP32, Float>(
            Shape(8), FP32::class,
            floatArrayOf(2.9f, -2.9f, -0.5f, 3e9f, 1e30f, -1e30f, Float.NaN, Float.NEGATIVE_INFINITY),
        )
        @Suppress("UNCHECKED_CAST")
        val longs = ops.convert(floats, Int64) as sk.ainet.lang.tensor.Tensor<Int64, *>
        assertContentEquals(
            longArrayOf(2L, -2L, 0L, 3_000_000_000L, Long.MAX_VALUE, Long.MIN_VALUE, 0L, Long.MIN_VALUE),
            longs.toLongArray(),
        )
    }

    @Test
    fun from_bool_true_is_one() {
        val mask = ctx.fromBooleanArray(Shape(3), booleanArrayOf(true, false, true))
        @Suppress("UNCHECKED_CAST")
        val longs = ops.convert(mask, Int64) as sk.ainet.lang.tensor.Tensor<Int64, *>
        assertContentEquals(longArrayOf(1L, 0L, 1L), longs.toLongArray())
    }

    @Test
    fun to_int32_the_low_32_bits_are_kept() {
        val longs = ctx.fromLongArray(Shape(5), longArrayOf(7L, -7L, 2_147_483_648L, 4_294_967_297L, Long.MIN_VALUE))
        // `convert` types its result with the element class of its input; read it as what it holds.
        @Suppress("UNCHECKED_CAST")
        val ints = ops.convert(longs, Int32) as sk.ainet.lang.tensor.Tensor<Int32, Int>
        assertEquals(Int32::class, ints.dtype)
        assertEquals(listOf(7, -7, Int.MIN_VALUE, 1, 0), List(5) { ints.data[it] })
    }

    @Test
    fun to_a_float_the_nearest_float_is_taken() {
        val longs = ctx.fromLongArray(Shape(4), longArrayOf(3L, -3L, 16_777_217L, Long.MAX_VALUE))
        val expected = floatArrayOf(3f, -3f, 16_777_216f, 9.223372E18f)
        for (target in listOf(FP32, FP16, BF16)) {
            val floats = ops.convert(longs, target)
            assertEquals(target::class, floats.dtype)
            if (target == FP32) assertContentEquals(expected, floats.data.copyToFloatArray())
            // The 16-bit types round further; the small values are still exact.
            assertEquals(3f, floats.data.copyToFloatArray()[0])
            assertEquals(-3f, floats.data.copyToFloatArray()[1])
        }
    }

    @Test
    fun to_bool_every_value_but_zero_is_true() {
        val longs = ctx.fromLongArray(Shape(5), longArrayOf(0L, 1L, -1L, 4_294_967_296L, Long.MIN_VALUE))
        @Suppress("UNCHECKED_CAST")
        val mask = ops.convert(longs, Bool) as sk.ainet.lang.tensor.Tensor<Bool, *>
        assertContentEquals(booleanArrayOf(false, true, true, true, true), mask.toBooleanArray())
    }

    @Test
    fun a_tensor_without_elements_converts_to_one_without_elements() {
        val empty = ctx.fromLongArray(Shape(0, 3), LongArray(0))
        assertEquals(Shape(0, 3), ops.convert(empty, FP32).shape)
        assertEquals(0, empty.toLongArray().size)
    }

    @Test
    fun to_int8_the_low_8_bits_are_kept() {
        // `convert` types its result with the element class of its input; read it as what it holds.
        fun read(tensor: sk.ainet.lang.tensor.Tensor<*, *>): List<Int> =
            List(tensor.shape.volume) { (tensor.data.get(it) as Number).toInt() }

        val longs = ctx.fromLongArray(Shape(8), longArrayOf(7L, -7L, 127L, 128L, 300L, -129L, 4_294_967_297L, Long.MIN_VALUE))
        val bytes = ops.convert(longs, sk.ainet.lang.types.Int8)
        assertEquals<Any>(sk.ainet.lang.types.Int8::class, bytes.dtype)
        assertEquals(listOf(7, -7, 127, -128, 44, 127, 1, 0), read(bytes))
        // The same cut for any source: an Int32 and a float beyond the range of 8 bits.
        val ints = ctx.fromIntArray<Int32, Int>(Shape(3), Int32::class, intArrayOf(128, -129, 513))
        assertEquals(listOf(-128, 127, 1), read(ops.convert(ints, sk.ainet.lang.types.Int8)))
        val floats = ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(2.9f, -2.9f, 200.5f))
        assertEquals(listOf(2, -2, -56), read(ops.convert(floats, sk.ainet.lang.types.Int8)))
    }

    @Test
    fun from_int8_every_value_is_taken_exactly() {
        val bytes = ctx.fromIntArray<sk.ainet.lang.types.Int8, Int>(Shape(4), sk.ainet.lang.types.Int8::class, intArrayOf(7, -7, 127, -128))
        @Suppress("UNCHECKED_CAST")
        val longs = ops.convert(bytes, Int64) as sk.ainet.lang.tensor.Tensor<Int64, *>
        assertEquals<Any>(Int64::class, longs.dtype)
        assertContentEquals(longArrayOf(7L, -7L, 127L, -128L), longs.toLongArray())
    }

    @Test
    fun a_64_bit_float_is_not_a_type_of_the_cpu_backend() {
        // FP64 is declared as a type, and the CPU backend holds no tensor of it: there is nothing
        // to convert from, and a conversion to it is refused with the list of the targets.
        val longs = ctx.fromLongArray(Shape(2), longArrayOf(1L, 2L))
        val refused = kotlin.test.assertFailsWith<IllegalArgumentException> { ops.convert(longs, sk.ainet.lang.types.FP64) }
        kotlin.test.assertTrue("Int64" in refused.message.orEmpty() && "Float64" in refused.message.orEmpty(), refused.message)
        kotlin.test.assertFailsWith<IllegalArgumentException> { ctx.zeros<sk.ainet.lang.types.FP64, Double>(Shape(2), sk.ainet.lang.types.FP64::class) }
    }
}
