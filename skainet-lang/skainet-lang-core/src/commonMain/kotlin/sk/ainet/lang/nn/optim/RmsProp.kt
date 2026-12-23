package sk.ainet.lang.nn.optim

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.TensorId

/**
 * RMSProp optimizer: divides the gradient by a running average of its recent magnitude
 * (Hinton, "Neural Networks for Machine Learning", lecture 6e, 2012).
 *
 * ```
 * v_t = α · v_{t-1} + (1 − α) · g_t²
 * d_t = g_t / (sqrt(v_t) + ε)
 * b_t = μ · b_{t-1} + d_t          (only with momentum μ > 0)
 * θ_t = θ_{t-1} − lr · b_t         (d_t without momentum)
 * ```
 *
 * The running average starts at zero. The rule and its defaults follow `torch.optim.RMSprop`
 * (uncentered).
 *
 * @param lr learning rate; mutable so a learning-rate schedule can adjust it between steps
 * @param alpha smoothing constant α of the running average
 * @param epsilon added to the denominator for numerical stability
 * @param momentum momentum factor μ; `0.0` disables the momentum buffer
 * @param weightDecay L2 penalty: `weightDecay × θ` is added to the gradient
 */
public class RmsPropOptimizer @kotlin.jvm.JvmOverloads constructor(
    public var lr: Double = 0.01,
    private val alpha: Double = 0.99,
    private val epsilon: Double = 1e-8,
    private val momentum: Double = 0.0,
    private val weightDecay: Double = 0.0,
) : StatefulOptimizer {

    private class State(var squareAvg: AnyTensor? = null, var momentumBuf: AnyTensor? = null)

    private val params = OptimizedParameters { State() }

    override fun addParameter(param: Parameter, applyWeightDecay: Boolean): Unit =
        addParameter(param.moduleParameter, applyWeightDecay)

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean): Unit =
        params.add(param, applyWeightDecay)

    override fun zeroGrad(): Unit = params.zeroGrad()

    override fun step(ctx: ExecutionContext) {
        params.update(ctx.ops, weightDecay) { ops, value, g, state ->
            val gSquared = ops.mulScalar(ops.multiply(g, g), 1.0 - alpha)
            val v = state.squareAvg?.let { ops.add(ops.mulScalar(it, alpha), gSquared) } ?: gSquared
            state.squareAvg = v
            val direction = ops.divide(g, ops.addScalar(ops.sqrt(v), epsilon))
            val update = if (momentum != 0.0) {
                val buf = state.momentumBuf?.let { ops.add(ops.mulScalar(it, momentum), direction) } ?: direction
                state.momentumBuf = buf
                buf
            } else {
                direction
            }
            ops.subtract(value, ops.mulScalar(update, lr))
        }
    }

    /** Forgets the running averages and momentum buffers. */
    public fun reset(): Unit = params.resetState()

    private val settings: Map<String, Double>
        get() = mapOf(
            "alpha" to alpha,
            "epsilon" to epsilon,
            "momentum" to momentum,
            "weightDecay" to weightDecay,
        )

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        exportOptimizerState("rmsprop", mapOf(LEARNING_RATE to lr), settings, slots(), idOf)

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> {
        val changed = restoreOptimizerState(state, "rmsprop", setOf(LEARNING_RATE), settings, slots(), idOf)
        lr = state.values.getValue(LEARNING_RATE)
        return changed
    }

    private fun slots(): List<ParameterSlots> = params.slots { state ->
        buildList {
            add(StateSlot("squareAvg", { state.squareAvg }, { state.squareAvg = it }))
            if (momentum != 0.0) add(StateSlot("momentumBuf", { state.momentumBuf }, { state.momentumBuf = it }))
        }
    }
}

/** Factory for [RmsPropOptimizer]. */
public fun rmsprop(
    lr: Double = 0.01,
    alpha: Double = 0.99,
    epsilon: Double = 1e-8,
    momentum: Double = 0.0,
    weightDecay: Double = 0.0,
): Optimizer = RmsPropOptimizer(lr, alpha, epsilon, momentum, weightDecay)
