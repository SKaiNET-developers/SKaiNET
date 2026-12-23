package sk.ainet.docs.samples

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.graph.forTraining
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.minus
import sk.ainet.lang.tensor.plus
import sk.ainet.lang.tensor.relu
import sk.ainet.lang.tensor.sum
import sk.ainet.lang.tensor.tanh
import sk.ainet.lang.tensor.times
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32

/**
 * A tensor is data, the context in scope decides what runs. Regions here are included by
 * `explanation/data-operations-context.adoc`.
 */
object DataOperationsContext {

    // tag::scope[]
    fun inScope(ctx: ExecutionContext, a: Tensor<FP32, Float>, b: Tensor<FP32, Float>): Tensor<FP32, Float> =
        context(ctx) { (a + b).relu() }
    // end::scope[]

    // tag::direct[]
    fun direct(ctx: ExecutionContext, a: Tensor<FP32, Float>, b: Tensor<FP32, Float>): Tensor<FP32, Float> =
        ctx.ops.relu(ctx.ops.add(a, b))
    // end::direct[]

    // tag::own-function[]
    context(ctx: ExecutionContext)
    fun squaredDistance(a: Tensor<FP32, Float>, b: Tensor<FP32, Float>): Tensor<FP32, Float> {
        val difference = a - b
        return (difference * difference).sum()
    }
    // end::own-function[]

    // tag::dsl[]
    fun model(ctx: ExecutionContext): Module<FP32, Float> =
        sequential<FP32, Float>(ctx) {
            input(2)
            dense(8) { activation = { it.tanh() } } // runs in the context of the forward call
            dense(1)
        }
    // end::dsl[]

    /** The value of `sum((w - x)²)` on a plain context, and its gradient for `w` on a recording one. */
    // tag::two-contexts[]
    fun twoContexts(): Pair<Float, FloatArray> {
        val cpu = CpuExecutionContext()
        val training = cpu.forTraining()

        // Created once, by the plain context. Used with both.
        val w = cpu.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1f, 2f, 3f)).withRequiresGrad()
        val x = cpu.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(0f, 0f, 1f))

        // On the plain context: a number.
        val value = context(cpu) { squaredDistance(w, x) }.data.copyToFloatArray()[0]

        // On the recording context: the same expression, and now it has a gradient.
        val (_, loss) = training.record { squaredDistance(w, x) }
        training.backward(targets = listOf(loss), sources = listOf(w))

        return value to w.grad!!.data.copyToFloatArray()   // 9.0 and [2.0, 4.0, 4.0]
    }
    // end::two-contexts[]
}
