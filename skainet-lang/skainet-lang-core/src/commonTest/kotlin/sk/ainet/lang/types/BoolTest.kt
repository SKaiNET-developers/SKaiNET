package sk.ainet.lang.types

import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.DenseBoolTensorData
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertSame
import kotlin.test.assertTrue

class BoolTest {
    private val factory = DenseTensorDataFactory()

    @Test
    fun an_element_takes_one_byte() {
        assertEquals(8, Bool.sizeInBits)
        assertEquals(1, Bool.sizeInBytes)
        assertFalse(Bool.isSigned)
        assertEquals(Boolean::class, Bool.kotlinClass())
        assertSame(Bool, DType.findByName("Bool"))
        assertSame(Bool, DType.bool())
        assertSame(Bool, DType.fromWitness(Bool::class))
    }

    @Test
    fun promotion_with_another_type_gives_the_other_type_in_both_directions() {
        for (other in DType.entries) {
            assertTrue(Bool.isCompatible(other), "Bool with ${other.name}")
            assertTrue(other.isCompatible(Bool), "${other.name} with Bool")
            assertSame(other, Bool.promoteTo(other), "Bool with ${other.name}")
            assertSame(other, other.promoteTo(Bool), "${other.name} with Bool")
        }
    }

    @Test
    fun zeros_are_false_and_ones_are_true() {
        val zeros = factory.zeros<Bool, Boolean>(Shape(2, 3), Bool::class)
        val ones = factory.ones<Bool, Boolean>(Shape(2, 3), Bool::class)
        assertIs<DenseBoolTensorData>(zeros)
        assertFalse(zeros[1, 2])
        assertTrue(ones[0, 0])
        assertContentEquals(FloatArray(6) { 1f }, ones.copyToFloatArray())
    }

    @Test
    fun any_number_other_than_zero_is_true() {
        assertTrue(factory.full<Bool, Boolean>(Shape(2), Bool::class, -3)[0])
        assertFalse(factory.full<Bool, Boolean>(Shape(2), Bool::class, 0.0)[1])
        val fromInts = factory.fromIntArray<Bool, Boolean>(Shape(4), Bool::class, intArrayOf(0, 1, -7, 0))
        assertContentEquals(floatArrayOf(0f, 1f, 1f, 0f), fromInts.copyToFloatArray())
        val fromFloats = factory.fromFloatArray<Bool, Boolean>(
            Shape(4), Bool::class, floatArrayOf(0f, -0f, Float.NaN, 0.5f),
        )
        assertContentEquals(floatArrayOf(0f, 0f, 1f, 1f), fromFloats.copyToFloatArray())
        val fromBytes = factory.fromByteArray<Bool, Boolean>(Shape(3), Bool::class, byteArrayOf(0, 2, -1))
        assertContentEquals(byteArrayOf(0, 1, 1), (fromBytes as DenseBoolTensorData).buffer)
    }

    @Test
    fun elements_are_read_and_written_by_index() {
        val data = factory.zeros<Bool, Boolean>(Shape(2, 2), Bool::class) as DenseBoolTensorData
        data[1, 0] = true
        assertContentEquals(booleanArrayOf(false, false, true, false), data.copyToBooleanArray())
        assertFailsWith<IndexOutOfBoundsException> { data[2, 0] }
        assertFailsWith<IllegalArgumentException> { data[0] }
    }

    @Test
    fun the_view_is_dense_with_one_byte_per_element() {
        val bytes = byteArrayOf(1, 0, 1)
        val data = factory.wrapByteArray<Bool, Boolean>(Shape(3), Bool::class, bytes)
        val view = data.view!!
        assertSame(Bool, view.format.dtype)
        assertContentEquals(floatArrayOf(1f, 0f, 1f), view.toFloatArray())
        // Borrowed, not copied.
        bytes[1] = 1
        assertTrue(data[1])
    }
}
