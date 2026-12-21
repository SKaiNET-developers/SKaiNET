package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.DenseIntArrayTensorData
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * The kernels for Int32 operands (comparisons, `where`, the index read of `gather`, `convert`)
 * get their array from `heapIntWindow`. Its condition used to be always true, so it gave no
 * array for any tensor and every Int32 operand took the path that reads one element at a time.
 */
class HeapIntWindowTest {
    private val factory = DenseTensorDataFactory()
    private val ops = DefaultCpuOps(factory)

    @Test
    fun dense_int32_data_gives_its_own_array() {
        val buffer = intArrayOf(3, -1, 4, 1, -5, 9)
        val window = assertNotNull(ops.heapIntWindow(DenseIntArrayTensorData<Int32>(Shape(2, 3), buffer)))
        assertSame(buffer, window.arr)
        assertEquals(0, window.off)
    }

    @Test
    fun data_from_the_factory_gives_an_array_with_its_values() {
        val data = factory.fromIntArray<Int32, Int>(Shape(4), Int32::class, intArrayOf(7, 8, 9, 10))
        val window = assertNotNull(ops.heapIntWindow(data))
        assertEquals(listOf(7, 8, 9, 10), List(4) { window.arr[window.off + it] })
    }

    @Test
    fun float_data_gives_none() {
        assertNull(ops.heapIntWindow(factory.fromFloatArray<FP32, Float>(Shape(2), FP32::class, floatArrayOf(1f, 2f))))
    }
}
