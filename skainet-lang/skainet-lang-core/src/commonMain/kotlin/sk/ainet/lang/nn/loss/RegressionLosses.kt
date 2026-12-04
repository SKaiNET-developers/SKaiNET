package sk.ainet.lang.nn.loss

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.operators.bind
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32

/**
 * Mean squared logarithmic error.
 *
 * `MSLE(pred, target) = (log(1 + pred) - log(1 + target))²`
 *
 * It measures the ratio between prediction and target rather than their difference, so an
 * error of 10 on a target of 1000 costs less than on a target of 20. Use it for targets that
 * are not negative and span several orders of magnitude (counts, prices, durations). It
 * penalizes a prediction that is too low more than one that is too high by the same amount.
 *
 * A prediction or target below zero counts as zero, as in Keras; such a prediction has no
 * gradient.
 *
 * The loss is composed from tensor operations, so it is recorded by the gradient tape.
 */
public class MSLELoss : Loss {

    override fun <T : DType, V> forward(
        preds: Tensor<T, V>,
        targets: Tensor<out DType, *>,
        ctx: ExecutionContext,
        reduction: Reduction
    ): Tensor<T, V> {
        val (p, t) = regressionInputs("MSLELoss", preds, targets, ctx)
        val ops = ctx.ops
        val difference = ops.subtract(
            ops.log(ops.addScalar(ops.relu(p), 1f)),
            ops.log(ops.addScalar(ops.relu(t), 1f)),
        )
        return reduce(ops.multiply(difference, difference), reduction, ctx)
    }
}

/**
 * Mean absolute percentage error, in percent.
 *
 * `MAPE(pred, target) = 100 · |target - pred| / max(|target|, epsilon)`
 *
 * It reads as "the prediction is off by so many percent", independent of the scale of the
 * target. It is not defined for a target of zero: there the divisor is [epsilon] and the value
 * is very large, so do not use it for data that holds zeros.
 *
 * The value is in percent (a prediction of 110 for a target of 100 gives 10), as in Keras.
 * scikit-learn returns the fraction (0.1).
 *
 * The loss is composed from tensor operations, so it is recorded by the gradient tape.
 *
 * @param epsilon the smallest divisor
 */
public class MAPELoss @kotlin.jvm.JvmOverloads constructor(
    private val epsilon: Float = 1e-7f
) : Loss {

    init {
        require(epsilon > 0f) { "epsilon must be positive, got $epsilon" }
    }

    override fun <T : DType, V> forward(
        preds: Tensor<T, V>,
        targets: Tensor<out DType, *>,
        ctx: ExecutionContext,
        reduction: Reduction
    ): Tensor<T, V> {
        val (p, t) = regressionInputs("MAPELoss", preds, targets, ctx)
        val ops = ctx.ops
        val divisor = ops.clamp(ops.abs(t), epsilon, Float.MAX_VALUE)
        val fraction = ops.divide(ops.abs(ops.subtract(t, p)), divisor)
        return reduce(ops.mulScalar(fraction, 100f), reduction, ctx)
    }
}

@Suppress("UNCHECKED_CAST")
private fun <T : DType, V> regressionInputs(
    loss: String,
    preds: Tensor<T, V>,
    targets: Tensor<out DType, *>,
    ctx: ExecutionContext,
): Pair<Tensor<T, V>, Tensor<T, V>> {
    require(preds.dtype == FP32::class || preds.dtype == FP16::class) {
        "$loss requires floating point predictions, got ${preds.dtype}"
    }
    require(preds.dtype == targets.dtype) {
        "$loss requires preds/targets dtype match, got ${preds.dtype} vs ${targets.dtype}"
    }
    require(preds.shape == targets.shape) {
        "$loss requires preds/targets shape match, got ${preds.shape} vs ${targets.shape}"
    }
    return preds.bind(ctx) to (targets as Tensor<T, V>).bind(ctx)
}

private fun <T : DType, V> reduce(loss: Tensor<T, V>, reduction: Reduction, ctx: ExecutionContext): Tensor<T, V> =
    when (reduction) {
        Reduction.NONE -> loss
        Reduction.SUM -> ctx.ops.sum(loss, null)
        Reduction.MEAN -> ctx.ops.mean(loss, null)
    }
