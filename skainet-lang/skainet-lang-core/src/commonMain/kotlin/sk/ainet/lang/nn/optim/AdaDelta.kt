package sk.ainet.lang.nn.optim

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.TensorId
import kotlin.math.sqrt

/**
 * AdaDelta optimizer: like RMSProp, but the step is scaled by a running average of past steps, so
 * the units of the update match the units of the weights and no learning rate has to be tuned
 * (Zeiler, "ADADELTA: An Adaptive Learning Rate Method", 2012).
 *
 * ```
 * v_t = ρ · v_{t-1} + (1 − ρ) · g_t²
 * Δ_t = sqrt(u_{t-1} + ε) / sqrt(v_t + ε) · g_t
 * u_t = ρ · u_{t-1} + (1 − ρ) · Δ_t²
 * θ_t = θ_{t-1} − lr · Δ_t
 * ```
 *
 * Both running averages start at zero. The rule and its defaults follow `torch.optim.Adadelta`.
 *
 * @param lr scale of the step; `1.0` is the method as published. Mutable for schedules
 * @param rho decay ρ of both running averages
 * @param epsilon added inside both square roots; it also sets the size of the very first steps
 * @param weightDecay L2 penalty: `weightDecay × θ` is added to the gradient
 */
public class AdaDeltaOptimizer @kotlin.jvm.JvmOverloads constructor(
    public var lr: Double = 1.0,
    private val rho: Double = 0.9,
    private val epsilon: Double = 1e-6,
    private val weightDecay: Double = 0.0,
) : StatefulOptimizer {

    private class State(var squareAvg: AnyTensor? = null, var deltaAvg: AnyTensor? = null)

    private val params = OptimizedParameters { State() }

    override fun addParameter(param: Parameter, applyWeightDecay: Boolean): Unit =
        addParameter(param.moduleParameter, applyWeightDecay)

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean): Unit =
        params.add(param, applyWeightDecay)

    override fun zeroGrad(): Unit = params.zeroGrad()

    override fun step(ctx: ExecutionContext) {
        params.update(ctx.ops, weightDecay) { ops, value, g, state ->
            val gSquared = ops.mulScalar(ops.multiply(g, g), 1.0 - rho)
            val v = state.squareAvg?.let { ops.add(ops.mulScalar(it, rho), gSquared) } ?: gSquared
            state.squareAvg = v
            val scaled = ops.divide(g, ops.sqrt(ops.addScalar(v, epsilon)))
            // With no step taken yet the running average of steps is zero: sqrt(0 + ε).
            val delta = state.deltaAvg?.let { ops.multiply(scaled, ops.sqrt(ops.addScalar(it, epsilon))) }
                ?: ops.mulScalar(scaled, sqrt(epsilon))
            val deltaSquared = ops.mulScalar(ops.multiply(delta, delta), 1.0 - rho)
            state.deltaAvg = state.deltaAvg?.let { ops.add(ops.mulScalar(it, rho), deltaSquared) } ?: deltaSquared
            ops.subtract(value, ops.mulScalar(delta, lr))
        }
    }

    /** Forgets both running averages. */
    public fun reset(): Unit = params.resetState()

    private val settings: Map<String, Double>
        get() = mapOf(
            "rho" to rho,
            "epsilon" to epsilon,
            "weightDecay" to weightDecay,
        )

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        exportOptimizerState("adadelta", mapOf(LEARNING_RATE to lr), settings, slots(), idOf)

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> {
        val changed = restoreOptimizerState(state, "adadelta", setOf(LEARNING_RATE), settings, slots(), idOf)
        lr = state.values.getValue(LEARNING_RATE)
        return changed
    }

    private fun slots(): List<ParameterSlots> = params.slots { state ->
        listOf(
            StateSlot("squareAvg", { state.squareAvg }, { state.squareAvg = it }),
            StateSlot("deltaAvg", { state.deltaAvg }, { state.deltaAvg = it }),
        )
    }
}

/** Factory for [AdaDeltaOptimizer]. */
public fun adadelta(
    lr: Double = 1.0,
    rho: Double = 0.9,
    epsilon: Double = 1e-6,
    weightDecay: Double = 0.0,
): Optimizer = AdaDeltaOptimizer(lr, rho, epsilon, weightDecay)
