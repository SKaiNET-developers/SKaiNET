package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32

/**
 * `softmax` and `logSoftmax` on one row of logits. The regions are included into the operator
 * doc partials `partials/ops/tensorops/softmax.adoc` and `logsoftmax.adoc`; `SamplesTest` runs them.
 */
object SoftmaxSample {

    private fun row(ctx: DirectCpuExecutionContext, vararg values: Float): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(1, values.size), FP32::class, values)

    /** Probabilities of three classes. */
    // tag::probabilities[]
    fun probabilities(ctx: DirectCpuExecutionContext): Tensor<FP32, Float> {
        val logits = row(ctx, 2f, 1f, 0f)

        // [0.665, 0.245, 0.090]: the row sums to 1, and each step of 1 in a logit is a factor of e.
        return logits.ops.softmax(logits, dim = 1)
    }
    // end::probabilities[]

    /** The logarithm of the probabilities when one class takes nearly all of the mass. */
    // tag::dominating[]
    fun dominating(ctx: DirectCpuExecutionContext): Tensor<FP32, Float> {
        val logits = row(ctx, 9f, -9f, -9f)

        // [-3.05e-8, -18, -18]. The first entry is small but not 0:
        // the two other classes together still have a probability of 3.05e-8.
        return logits.ops.logSoftmax(logits, dim = 1)
    }
    // end::dominating[]
}
