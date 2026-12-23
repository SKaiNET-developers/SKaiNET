package sk.ainet.lang.nn.optim

import sk.ainet.lang.tensor.ops.TensorOps

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.TensorId
import kotlin.math.sqrt

/**
 * This optimizer with the gradients clipped by their global norm before every step.
 *
 * The norm is taken over all parameters registered through the returned optimizer, as one
 * vector. When it is larger than [maxNorm], every gradient is multiplied by
 * `maxNorm / (norm + 1e-6)`, so the direction of the update is kept and its length is bounded.
 * This is the rule of `torch.nn.utils.clip_grad_norm_`.
 *
 * Clipping is part of the step, not a reaction to it, so it is an optimizer and composes like
 * one: `adam(lr = 1e-3).clipGradNorm(1.0)`. Register the parameters on the returned optimizer.
 */
public fun Optimizer.clipGradNorm(maxNorm: Double): Optimizer {
    require(maxNorm > 0.0) { "maxNorm must be positive, found $maxNorm" }
    return clipping(this, "clipGradNorm", maxNorm) { ops, gradients ->
        var squares = 0.0
        for (gradient in gradients) {
            squares += scalarOf(ops.sum(ops.multiply(gradient, gradient)))
        }
        val factor = maxNorm / (sqrt(squares) + NORM_EPSILON)
        if (factor < 1.0) gradients.map { ops.mulScalar(it, factor) } else null
    }
}

/**
 * This optimizer with every element of every gradient clipped to `[-limit, limit]` before
 * every step. This is the rule of `torch.nn.utils.clip_grad_value_`. Unlike [clipGradNorm] it
 * can change the direction of the update.
 */
public fun Optimizer.clipGradValue(limit: Double): Optimizer {
    require(limit > 0.0) { "limit must be positive, found $limit" }
    val bound = limit.toFloat()
    return clipping(this, "clipGradValue", limit) { ops, gradients -> gradients.map { ops.clamp(it, -bound, bound) } }
}

private const val NORM_EPSILON = 1e-6

private fun scalarOf(tensor: AnyTensor): Double =
    (tensor.data.get(*IntArray(tensor.shape.rank)) as Number).toDouble()

/** Clipping keeps nothing between steps, so the result has state to save exactly when [inner] has. */
private fun clipping(
    inner: Optimizer,
    setting: String,
    bound: Double,
    clip: (TensorOps, List<AnyTensor>) -> List<AnyTensor>?,
): Optimizer =
    if (inner is StatefulOptimizer) {
        StatefulClippingOptimizer(inner, setting, bound, clip)
    } else {
        ClippingOptimizer(inner, clip)
    }

/** Adds its [bound] to the settings of [inner], under the name [setting]. */

private class StatefulClippingOptimizer(
    private val inner: StatefulOptimizer,
    private val setting: String,
    private val bound: Double,
    clip: (TensorOps, List<AnyTensor>) -> List<AnyTensor>?,
) : ClippingOptimizer(inner, clip), StatefulOptimizer {

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        inner.exportState(idOf).withSettings { it + (setting to bound) }

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> =
        inner.restoreState(state.withSettings { it - setting }, idOf) +
            changedSettings(state.settings.filterKeys { it == setting }, mapOf(setting to bound))

    private fun OptimizerState.withSettings(change: (Map<String, Double>) -> Map<String, Double>): OptimizerState =
        OptimizerState(type, values, slots, change(settings))
}

/**
 * Delegates to [inner] and replaces the gradients just before [step]. [clip] gets the gradients
 * of the trainable parameters that have one and returns the new gradients in the same order,
 * or `null` to leave them as they are.
 */
private open class ClippingOptimizer(
    private val inner: Optimizer,
    private val clip: (TensorOps, List<AnyTensor>) -> List<AnyTensor>?,
) : Optimizer {

    private val parameters: MutableList<ModuleParameter<*, *>> = mutableListOf()

    override fun addParameter(param: Parameter, applyWeightDecay: Boolean) {
        addParameter(param.moduleParameter, applyWeightDecay)
    }

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean) {
        parameters += param
        inner.addParameter(param, applyWeightDecay)
    }

    override fun zeroGrad() {
        inner.zeroGrad()
    }

    @Suppress("UNCHECKED_CAST")
    override fun step(ctx: ExecutionContext) {
        val values = parameters
            .filter { it.requiresGrad && it.value.grad != null }
            .map { it.value as AnyTensor }
        val clipped = clip(ctx.ops, values.map { it.grad!! })
        if (clipped != null) {
            values.forEachIndexed { index, value ->
                value.zeroGrad()
                value.accumulateGrad(clipped[index], ctx.ops)
            }
        }
        inner.step(ctx)
    }
}
