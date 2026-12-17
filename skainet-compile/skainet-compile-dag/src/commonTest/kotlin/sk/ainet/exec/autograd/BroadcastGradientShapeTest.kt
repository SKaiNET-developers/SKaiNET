package sk.ainet.exec.autograd

import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * The gradient of a broadcast input has the shape of that input, also when its first dimension is 1. The values are
 * small integers, so the comparisons are exact.
 */
class BroadcastGradientShapeTest {

    private val ctx = run {
        val dataFactory = DenseTensorDataFactory()
        DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    private fun tensor(shape: Shape): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, FloatArray(shape.volume) { it + 1f })

    /** The gradient of `sum(large * small)` for `small`: the sum of `large` over the dimensions it was repeated in. */
    private fun assertGradient(large: Shape, small: Shape, expected: List<Float>) {
        val x = tensor(large)
        val y = tensor(small).withRequiresGrad()
        ctx.startRecording()
        val loss = ctx.ops.sum(ctx.ops.multiply(x, y))
        ctx.stopRecording()
        ctx.backward(listOf(loss), listOf(y))
        ctx.endStep()
        val gradient = y.grad!!
        assertEquals(small to expected, gradient.shape to gradient.data.copyToFloatArray().toList(), "$large * $small")
    }

    @Test
    fun a_single_value_broadcast_over_a_batch() = assertGradient(Shape(4, 1), Shape(1), listOf(10f))

    @Test
    fun a_row_broadcast_over_a_leading_dimension() =
        assertGradient(Shape(2, 1, 3), Shape(1, 3), listOf(5f, 7f, 9f))

    @Test
    fun a_row_broadcast_over_two_dimensions() =
        assertGradient(Shape(2, 2, 3), Shape(1, 3), listOf(22f, 26f, 30f))

    @Test
    fun a_vector_broadcast_over_a_batch() = assertGradient(Shape(2, 3), Shape(3), listOf(5f, 7f, 9f))
}
