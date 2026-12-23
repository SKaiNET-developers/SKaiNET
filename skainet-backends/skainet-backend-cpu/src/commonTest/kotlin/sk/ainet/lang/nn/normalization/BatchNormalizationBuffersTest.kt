package sk.ainet.lang.nn.normalization

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.withPhase
import sk.ainet.context.Phase
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The running statistics can be read and put into a new layer (SKEEP-011). Exact: no arithmetic differs. */
class BatchNormalizationBuffersTest {

    private val train = CpuExecutionContext().withPhase(Phase.TRAIN)
    private val eval = CpuExecutionContext()

    private fun layer() = BatchNormalization<FP32, Float>(numFeatures = 2, name = "bn")

    private fun input(shape: Shape, offset: Float): Tensor<FP32, Float> =
        train.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { (it * it % 7) * 0.5f + offset })

    @Test
    fun a_new_layer_has_named_buffers_without_values_and_does_not_train_them() {
        val layer = layer()
        assertEquals(listOf("running_mean", "running_var"), layer.buffers.map { it.name })
        assertTrue(layer.buffers.all { it.value == null && it.shape == Shape(2) })
        assertEquals(listOf("bn.weight", "bn.bias"), layer.params.map { it.name })
    }

    @Test
    fun restored_statistics_evaluate_and_train_like_the_original() {
        for (shape in listOf(Shape(4, 2), Shape(2, 2, 3, 3))) {
            val original = layer()
            repeat(2) { original.forward(input(shape, it.toFloat()), train) }
            assertTrue(original.buffers.all { it.value?.shape == Shape(2) }, "one value per feature for $shape")

            val restored = layer()
            original.buffers.zip(restored.buffers).forEach { (from, to) -> to.value = from.value }
            val x = input(shape, 0.25f)
            assertContentEquals(
                original.forward(x, eval).data.copyToFloatArray(),
                restored.forward(x, eval).data.copyToFloatArray(),
            )

            repeat(2) { batch -> listOf(original, restored).forEach { it.forward(input(shape, 3f + batch), train) } }
            original.buffers.zip(restored.buffers).forEach { (a, b) ->
                assertContentEquals(a.value?.data?.copyToFloatArray(), b.value?.data?.copyToFloatArray(), "${a.name} for $shape")
            }
        }
    }

    @Test
    fun a_buffer_refuses_another_shape_and_can_be_emptied() {
        val layer = layer()
        val mean = layer.buffers.first()
        val error = assertFailsWith<IllegalArgumentException> { mean.value = input(Shape(3), 0f) }
        assertTrue("running_mean" in error.message.orEmpty())
        assertNull(mean.value)

        layer.forward(input(Shape(4, 2), 0f), train)
        layer.buffers.forEach { it.value = null }
        assertFailsWith<IllegalStateException> { layer.forward(input(Shape(4, 2), 0f), eval) }
    }
}
