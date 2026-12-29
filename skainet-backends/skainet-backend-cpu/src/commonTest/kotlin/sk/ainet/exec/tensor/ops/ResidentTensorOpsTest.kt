package sk.ainet.exec.tensor.ops

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue
import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.forwardScope
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.ResidentTensorOps
import sk.ainet.lang.tensor.storage.MemoryDomain
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32

/**
 * Resident tensors on the CPU backend (SKEEP-015): a tensor that outlives the step, written a
 * slice at a time. The copies are exact, so the values are compared for equality.
 */
class ResidentTensorOpsTest {
    private val ctx = CpuExecutionContext.create()
    private val resident get() = ctx.ops as ResidentTensorOps

    private fun floats(vararg dims: Int, values: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*dims), FP32::class, values)

    private fun values(t: Tensor<FP32, Float>): FloatArray = t.data.copyToFloatArray()

    @Test
    fun a_new_resident_tensor_is_zeros_on_the_heap() {
        val t = resident.allocateResident<FP32, Float>(Shape(2, 3), FP32::class)
        assertEquals(Shape(2, 3), t.shape)
        assertContentEquals(FloatArray(6), values(t))
        assertEquals(MemoryDomain.HOST_HEAP, resident.residentDomain)
    }

    @Test
    fun a_slice_along_the_middle_axis_leaves_the_rest() {
        val target = resident.allocateResident<FP32, Float>(Shape(2, 4, 3), FP32::class)
        val update = floats(2, 2, 3, values = FloatArray(12) { it + 1f })
        val written = resident.writeSlice(target, update, dim = 1, start = 1)
        assertSame(target, written)
        assertContentEquals(
            floatArrayOf(
                0f, 0f, 0f, 1f, 2f, 3f, 4f, 5f, 6f, 0f, 0f, 0f,
                0f, 0f, 0f, 7f, 8f, 9f, 10f, 11f, 12f, 0f, 0f, 0f,
            ),
            values(written),
        )
    }

    @Test
    fun the_first_and_the_last_axis_and_a_negative_dim() {
        var t = resident.allocateResident<FP32, Float>(Shape(3, 2), FP32::class)
        t = resident.writeSlice(t, floats(1, 2, values = floatArrayOf(5f, 6f)), dim = 0, start = 2)
        assertContentEquals(floatArrayOf(0f, 0f, 0f, 0f, 5f, 6f), values(t))
        t = resident.writeSlice(t, floats(3, 1, values = floatArrayOf(1f, 2f, 3f)), dim = -1, start = 0)
        assertContentEquals(floatArrayOf(1f, 0f, 2f, 0f, 3f, 6f), values(t))
    }

    @Test
    fun steps_append_and_a_window_is_read_back() {
        var history = resident.allocateResident<FP32, Float>(Shape(1, 4, 2), FP32::class)
        for (step in 0 until 4) {
            val row = floats(1, 1, 2, values = floatArrayOf(step * 10f, step * 10f + 1f))
            history = resident.writeSlice(history, row, dim = 1, start = step)
        }
        val window = ctx.ops.narrow(history, 1, 2, 2)
        assertContentEquals(floatArrayOf(20f, 21f, 30f, 31f), values(window))
    }

    @Test
    fun it_outlives_the_reset_of_the_step_scope() {
        CpuExecutionContext.create().forwardScope(slabFloats = 256) { scoped, scope ->
            val ops = scoped.ops
            assertTrue(ops is ResidentTensorOps, "the ops of a scoped context keep resident tensors")
            var history = ops.allocateResident<FP32, Float>(Shape(3, 2), FP32::class)
            for (step in 0 until 3) {
                val a = scoped.fromFloatArray<FP32, Float>(Shape(1, 2), FP32::class, floatArrayOf(step + 1f, 0.5f))
                val row = ops.add(a, a) // an activation of this step, in the slab
                history = ops.writeSlice(history, row, dim = 0, start = step)
                ops.evaluate(listOf(history))
                scope.reset()
            }
            assertContentEquals(floatArrayOf(2f, 1f, 4f, 1f, 6f, 1f), history.data.copyToFloatArray())
            // A tensor of the step is not a target: it would be gone at the next reset.
            val ofTheStep = scoped.zeros<FP32, Float>(Shape(3, 2), FP32::class)
            val row = scoped.fromFloatArray<FP32, Float>(Shape(1, 2), FP32::class, floatArrayOf(1f, 2f))
            assertFailsWith<IllegalArgumentException> { ops.writeSlice(ofTheStep, row, dim = 0, start = 0) }
            ops.release(history)
        }
    }

    @Test
    fun what_does_not_fit_is_refused() {
        val target = resident.allocateResident<FP32, Float>(Shape(2, 3), FP32::class)
        assertFailsWith<IllegalArgumentException> {
            resident.writeSlice(target, floats(2, 2, values = FloatArray(4)), dim = 1, start = 2)
        }
        assertFailsWith<IllegalArgumentException> {
            resident.writeSlice(target, floats(1, 3, values = FloatArray(3)), dim = 1, start = 0)
        }
        assertFailsWith<IllegalArgumentException> {
            resident.writeSlice(target, floats(3, values = FloatArray(3)), dim = 0, start = 0)
        }
        assertFailsWith<IllegalArgumentException> {
            resident.writeSlice(target, floats(1, 3, values = FloatArray(3)), dim = 2, start = 0)
        }
        assertFailsWith<IllegalArgumentException> {
            resident.allocateResident<Int32, Int>(Shape(2), Int32::class)
        }
    }

    @Test
    fun the_free_memory_is_unknown_or_positive() {
        val free = resident.residentBytesAvailable()
        assertTrue(free == null || free > 0, "free resident memory: $free")
    }
}
