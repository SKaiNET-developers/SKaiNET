package sk.ainet.lang.nn.optim

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.ops.TensorOps
import kotlin.math.pow

/**
 * Adamax optimizer: the variant of Adam that scales the step by the largest recent gradient
 * magnitude instead of a running average of squares (Kingma & Ba, "Adam: A Method for Stochastic
 * Optimization", 2014, section 7).
 *
 * ```
 * m_t = β1 · m_{t-1} + (1 − β1) · g_t
 * u_t = max(β2 · u_{t-1}, |g_t| + ε)
 * θ_t = θ_{t-1} − lr / (1 − β1^t) · m_t / u_t
 * ```
 *
 * Both `m` and `u` start at zero. The rule and its defaults follow `torch.optim.Adamax`.
 *
 * @param lr learning rate; mutable so a learning-rate schedule can adjust it between steps
 * @param beta1 decay β1 of the running average of the gradient
 * @param beta2 decay β2 of the running maximum
 * @param epsilon added to `|g|` so the maximum is never zero
 * @param weightDecay L2 penalty: `weightDecay × θ` is added to the gradient
 */
public class AdamaxOptimizer @kotlin.jvm.JvmOverloads constructor(
    public var lr: Double = 0.002,
    private val beta1: Double = 0.9,
    private val beta2: Double = 0.999,
    private val epsilon: Double = 1e-8,
    private val weightDecay: Double = 0.0,
) : StatefulOptimizer {

    private class State(var m: AnyTensor? = null, var u: AnyTensor? = null)

    private val params = OptimizedParameters { State() }
    private var step: Int = 0

    override fun addParameter(param: Parameter, applyWeightDecay: Boolean): Unit =
        addParameter(param.moduleParameter, applyWeightDecay)

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean): Unit =
        params.add(param, applyWeightDecay)

    override fun zeroGrad(): Unit = params.zeroGrad()

    override fun step(ctx: ExecutionContext) {
        step++
        val stepSize = lr / (1.0 - beta1.pow(step))
        params.update(ctx.ops, weightDecay) { ops, value, g, state ->
            val gScaled = ops.mulScalar(g, 1.0 - beta1)
            val m = state.m?.let { ops.add(ops.mulScalar(it, beta1), gScaled) } ?: gScaled
            state.m = m
            val magnitude = ops.addScalar(ops.abs(g), epsilon)
            val u = state.u?.let { elementwiseMax(ops, ops.mulScalar(it, beta2), magnitude) } ?: magnitude
            state.u = u
            ops.subtract(value, ops.mulScalar(ops.divide(m, u), stepSize))
        }
    }

    /** `max(a, b) = (a + b + |a − b|) / 2`; the operator set has no element-wise maximum. */
    private fun elementwiseMax(ops: TensorOps, a: AnyTensor, b: AnyTensor): AnyTensor =
        ops.divScalar(ops.add(ops.add(a, b), ops.abs(ops.subtract(a, b))), 2.0)

    /** Forgets the running average, the running maximum and the step count. */
    public fun reset() {
        step = 0
        params.resetState()
    }

    private val settings: Map<String, Double>
        get() = mapOf(
            "beta1" to beta1,
            "beta2" to beta2,
            "epsilon" to epsilon,
            "weightDecay" to weightDecay,
        )

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        exportOptimizerState("adamax", mapOf(LEARNING_RATE to lr, STEP_COUNT to step.toDouble()), settings, slots(), idOf)

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> {
        val changed = restoreOptimizerState(state, "adamax", setOf(LEARNING_RATE, STEP_COUNT), settings, slots(), idOf)
        lr = state.values.getValue(LEARNING_RATE)
        step = state.values.getValue(STEP_COUNT).toInt()
        return changed
    }

    private fun slots(): List<ParameterSlots> = params.slots { state ->
        listOf(
            StateSlot("m", { state.m }, { state.m = it }),
            StateSlot("u", { state.u }, { state.u = it }),
        )
    }
}

/** Factory for [AdamaxOptimizer]. */
public fun adamax(
    lr: Double = 0.002,
    beta1: Double = 0.9,
    beta2: Double = 0.999,
    epsilon: Double = 1e-8,
    weightDecay: Double = 0.0,
): Optimizer = AdamaxOptimizer(lr, beta1, beta2, epsilon, weightDecay)
