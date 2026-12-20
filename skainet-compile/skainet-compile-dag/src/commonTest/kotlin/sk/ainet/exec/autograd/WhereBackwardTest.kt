package sk.ainet.exec.autograd

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultExecutionTape
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.toBooleanArray
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.trace.GraphSink
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32

/**
 * `where` on the gradient tape and in a recorded graph (#1705): the gradient goes to the branch
 * that was chosen, the condition gets none, and a recorded comparison, logic operation and
 * `where` replay to the eager values.
 */
class WhereBackwardTest {

    private val dataFactory = DenseTensorDataFactory()

    private fun graphCtx(): DefaultGraphExecutionContext {
        val graph = DefaultComputeGraph()
        return DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
            computeGraph = graph,
            baseSink = GraphSink(graph),
        )
    }

    private fun DefaultGraphExecutionContext.floats(shape: Shape, vararg values: Float): Tensor<FP32, Float> =
        fromFloatArray(shape, FP32::class, values)

    private fun gradient(t: Tensor<*, *>): FloatArray = assertNotNull(t.grad).data.copyToFloatArray()

    @Test
    fun the_gradient_goes_to_the_chosen_branch() {
        val c = graphCtx()
        val a = c.floats(Shape(4), 1f, 2f, 3f, 4f).withRequiresGrad()
        val b = c.floats(Shape(4), 10f, 20f, 30f, 40f).withRequiresGrad()
        val condition = c.fromBooleanArray(Shape(4), booleanArrayOf(true, false, false, true))
        val weights = c.floats(Shape(4), 1f, 2f, 3f, 4f)

        val (tape, loss) = c.record { ops.sum(ops.multiply(ops.where(condition, a, b), weights)) }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(a, b))

        assertContentEquals(floatArrayOf(1f, 0f, 0f, 4f), gradient(a))
        assertContentEquals(floatArrayOf(0f, 2f, 3f, 0f), gradient(b))
        assertNull(condition.grad)
    }

    @Test
    fun a_branch_that_broadcasts_gets_the_sum_over_its_elements() {
        val c = graphCtx()
        val x = c.floats(Shape(2, 3), 1f, -2f, 3f, -4f, 5f, -6f).withRequiresGrad()
        val fill = c.floats(Shape(), 0.5f).withRequiresGrad()
        val zero = c.floats(Shape(), 0f)

        val (tape, loss) = c.record { ops.sum(ops.where(ops.greater(x, zero), x, fill)) }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(x, fill))

        assertContentEquals(floatArrayOf(1f, 0f, 1f, 0f, 1f, 0f), gradient(x))
        assertEquals(Shape(), assertNotNull(fill.grad).shape)
        assertContentEquals(floatArrayOf(3f), gradient(fill))
    }

    @Test
    fun a_mask_with_minus_infinity_has_a_gradient_without_nan() {
        val c = graphCtx()
        val scores = c.floats(Shape(1, 4), 2f, 1f, 0f, -1f).withRequiresGrad()
        val keep = c.fromBooleanArray(Shape(1, 4), booleanArrayOf(true, true, false, false))
        val minusInfinity = c.floats(Shape(), Float.NEGATIVE_INFINITY)
        val pick = c.floats(Shape(1, 4), 1f, 0f, 0f, 0f)

        val (tape, loss) = c.record {
            val masked = ops.where(keep, scores, minusInfinity)
            ops.sum(ops.multiply(ops.softmax(masked, dim = -1), pick))
        }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(scores))

        val g = gradient(scores)
        assertFalse(g.any { it.isNaN() }, "gradient ${g.toList()}")
        // The two masked scores do not reach the loss.
        assertEquals(0f, g[2])
        assertEquals(0f, g[3])
        assertFalse(g[0] == 0f)
    }

    @Test
    fun a_target_that_is_not_finite_still_seeds_the_backward_pass_with_one() {
        // sum(where(...) * weights) is -inf + inf = NaN here. The gradient does not depend on it.
        val c = graphCtx()
        val x = c.floats(Shape(4), 1f, -1f, 2f, -2f).withRequiresGrad()
        val zero = c.floats(Shape(1), 0f)
        val minusInfinity = c.floats(Shape(1), Float.NEGATIVE_INFINITY).withRequiresGrad()
        val weights = c.floats(Shape(4), 1f, 2f, 3f, -4f)

        val (tape, loss) = c.record { ops.sum(ops.multiply(ops.where(ops.greater(x, zero), x, minusInfinity), weights)) }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(x, minusInfinity))

        assertFalse(loss.data.copyToFloatArray().single().isFinite())
        assertContentEquals(floatArrayOf(1f, 0f, 3f, 0f), gradient(x))
        assertContentEquals(floatArrayOf(-2f), gradient(minusInfinity))
    }

    @Test
    fun recorded_boolean_operations_replay_to_the_eager_values() {
        val ctx = DefaultGraphExecutionContext.tape(DefaultCpuOps(dataFactory))
        val x = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(-2f, -1f, 0f, 1f, 2f, 3f))
        val low = ctx.fromFloatArray<FP32, Float>(Shape(), FP32::class, floatArrayOf(-1f))
        val high = ctx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(0f, 2f, 2f))

        ctx.startRecording()
        val ops = ctx.ops
        val inside = ops.logicalAnd(ops.greaterEqual(x, low), ops.logicalNot(ops.greater(x, high)))
        val eager = ops.where(inside, x, ops.add(x, x))
        val tape = ctx.stopRecording() as DefaultExecutionTape

        assertContentEquals(booleanArrayOf(false, true, true, false, true, false), inside.toBooleanArray())
        assertContentEquals(floatArrayOf(-4f, -1f, 0f, 2f, 2f, 6f), eager.data.copyToFloatArray())

        val graph = tape.toComputeGraph(synthesizeExternalInputs = true, embedConstants = false)
        val mask = graph.nodes.single { it.operation.name == "logicalAnd" }
        assertEquals("Bool", mask.outputs.single().dtype)
        val select = graph.nodes.single { it.operation.name == "where" }
        assertEquals(listOf("Bool", "FP32", "FP32"), select.inputs.map { it.dtype })

        val session = ctx.session
        @Suppress("UNCHECKED_CAST")
        val inputs = mapOf(
            session.refOf(x).id to x, session.refOf(low).id to low, session.refOf(high).id to high,
        ) as Map<String, Tensor<DType, Any>>
        val outputs = ComputeGraphExecutor(graph, DefaultCpuOps(dataFactory)).execute<DType, Any>(inputs)

        // Only the last node is an output of the graph; the mask is an intermediate value.
        assertContentEquals(eager.data.copyToFloatArray(), outputs.getValue(select.id).data.copyToFloatArray())
    }
}
