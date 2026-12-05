package sk.ainet.lang.nn.loss

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32

/**
 * Knowledge distillation: how far the class distribution of a student is from that of a teacher,
 * both given as logits.
 *
 * With `p = softmax(teacher / T)` and `q = softmax(student / T)` along [dim], the value of a row is
 *
 * `T² · KL(p ‖ q) = T² · Σ p_k (log p_k − log q_k)`
 *
 * and its gradient with respect to the student logits is `T · (q − p)`. The factor `T²` keeps the
 * size of the gradient independent of the temperature (Hinton et al. 2015). The teacher gets no
 * gradient.
 *
 * Pass the predictions of the student as `preds` and the logits of the teacher as `targets`. Both
 * are logits, not probabilities, and that is the point of this class. `CrossEntropyLoss` with
 * probabilities as targets computes the gradient as `q − p` from two probabilities; when the
 * student is close to the teacher that is the difference of two nearly equal numbers, and it is
 * not zero even when the logits are equal. Barron et al. (2026, arXiv:2610.31642) call this
 * *softmax cancellation*. From the logits the same quantities are computed from the difference
 * `δ = (student − teacher) / T`, which is small where the result is small:
 *
 * - `d_k = δ_k − Σ p_i δ_i`
 * - `KL(p ‖ q) = log1p(Σ p_i · expm1(d_i))`
 * - `log(q_k / p_k) = s_k = d_k − KL`
 * - `q_k − p_k = u_k − q_k · Σ u_i` with `u_k = p_k · expm1(s_k)`, and `u_k = q_k − p_k` where `|s_k| ≥ 1`
 *
 * The gradient is exactly zero when student and teacher are equal, and it sums to zero in every
 * row. It is set with [sk.ainet.lang.tensor.ops.TensorOps.stopGradient]; every step is a tensor
 * operation, so the loss is recorded by the gradient tape and exports with a traced graph.
 *
 * With [Reduction.MEAN] the result is the mean over the rows, with [Reduction.NONE] one value per
 * row (the class dimension is removed).
 *
 * @param temperature `T`, above zero. A value above 1 flattens both distributions.
 * @param dim the class dimension
 */
public class DistillationLoss @kotlin.jvm.JvmOverloads constructor(
    private val temperature: Float = 1f,
    private val dim: Int = -1
) : Loss {

    init {
        require(temperature > 0f) { "DistillationLoss needs a temperature above zero, got $temperature" }
    }

    override fun <T : DType, V> forward(
        preds: Tensor<T, V>,
        targets: Tensor<out DType, *>,
        ctx: ExecutionContext,
        reduction: Reduction
    ): Tensor<T, V> {
        require(preds.dtype == FP32::class || preds.dtype == FP16::class) {
            "DistillationLoss requires floating point student logits, got ${preds.dtype}"
        }
        require(targets.dtype == preds.dtype) {
            "DistillationLoss requires teacher logits of the dtype of the student logits, got ${targets.dtype} vs ${preds.dtype}"
        }
        require(preds.shape == targets.shape) {
            "DistillationLoss requires student and teacher logits of the same shape, got " +
                "${preds.shape.dimensions.contentToString()} vs ${targets.shape.dimensions.contentToString()}"
        }
        val classDim = if (dim < 0) dim + preds.rank else dim
        require(classDim in 0 until preds.rank) { "Dimension $dim out of range for rank ${preds.rank}" }

        @Suppress("UNCHECKED_CAST")
        val teacher = targets as Tensor<T, V>
        // Every operation goes through the ops of the student, which is the recording side.
        val ops = preds.ops
        fun rowSum(x: Tensor<T, V>): Tensor<T, V> = ops.unsqueeze(ops.sum(x, classDim), classDim)

        val p = ops.softmax(ops.divScalar(teacher, temperature), classDim)
        val q = ops.softmax(ops.divScalar(preds, temperature), classDim)

        val delta = ops.divScalar(ops.subtract(preds, teacher), temperature)
        val centred = ops.subtract(delta, rowSum(ops.multiply(p, delta)))
        val divergence = ops.log1p(rowSum(ops.multiply(p, ops.expm1(centred)))) // KL(p ‖ q), class dim of size 1
        val logRatio = ops.subtract(centred, divergence) // log(q / p)

        // q - p. Where q and p are close it is p * expm1(log(q / p)); where they are far apart the
        // plain difference is accurate, and expm1 of a large ratio could overflow.
        val close = ops.lt(ops.abs(logRatio), 1f)
        val nearPart = ops.multiply(close, ops.multiply(p, ops.expm1(ops.clamp(logRatio, -1f, 1f))))
        val farPart = ops.multiply(ops.rsubScalar(1f, close), ops.subtract(q, p))
        val u = ops.add(nearPart, farPart)
        val difference = ops.subtract(u, ops.multiply(q, rowSum(u))) // sums to zero in every row

        // Value T² · KL and gradient T · (q - p): the value is a constant for the backward pass, and
        // `linear - stopGradient(linear)` is exactly 0 with the gradient that was asked for.
        // relu: a divergence is not negative. For a student within about 1e-4 of the teacher the sum
        // above is rounding noise around 0 (the divergence itself is below 1e-9 there).
        val value = ops.stopGradient(
            ops.mulScalar(ops.relu(ops.sum(divergence, classDim)), temperature * temperature)
        )
        val gradient = ops.stopGradient(ops.mulScalar(difference, temperature))
        val linear = ops.sum(ops.multiply(gradient, preds), classDim)
        val perRow = ops.add(value, ops.subtract(linear, ops.stopGradient(linear)))

        return when (reduction) {
            Reduction.NONE -> perRow
            Reduction.SUM -> ops.sum(perRow, null)
            Reduction.MEAN -> ops.mean(perRow, null)
        }
    }
}
