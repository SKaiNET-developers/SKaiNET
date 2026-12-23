package sk.ainet.docs.samples

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class DataOperationsContextTest {
    private val ctx = CpuExecutionContext()
    private val a = ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1f, -2f, 3f))
    private val b = ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1f, 1f, -5f))

    @Test
    fun theScopeAndTheDirectCallGiveTheSameResult() {
        val expected = floatArrayOf(2f, 0f, 0f)
        assertContentEquals(expected, DataOperationsContext.inScope(ctx, a, b).data.copyToFloatArray())
        assertContentEquals(expected, DataOperationsContext.direct(ctx, a, b).data.copyToFloatArray())
    }

    @Test
    fun aFunctionOfYourOwnRunsOnTheContextInScope() {
        val distance = context(ctx) { DataOperationsContext.squaredDistance(a, b) }
        assertEquals(73f, distance.data.copyToFloatArray()[0])
    }

    @Test
    fun aLambdaOfTheModelDslRunsInTheContextOfForward() {
        val model = DataOperationsContext.model(ctx)
        val out = model.forward(ctx.fromFloatArray(Shape(1, 2), FP32::class, floatArrayOf(0.5f, -0.5f)), ctx)
        assertEquals(listOf(1, 1), out.shape.dimensions.toList())
    }

    @Test
    fun oneTensorGivesAValueOnOneContextAndAGradientOnAnother() {
        val (value, gradient) = DataOperationsContext.twoContexts()
        assertEquals(9f, value)
        assertContentEquals(floatArrayOf(2f, 4f, 4f), gradient)
    }
}
