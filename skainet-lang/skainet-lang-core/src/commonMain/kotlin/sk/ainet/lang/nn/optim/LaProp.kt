package sk.ainet.lang.nn.optim

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.TensorId
import kotlin.math.pow

/**
 * LaProp optimizer: Adam with the two steps in the other order (Ziyin, Wang and Ueda, "LaProp:
 * Separating Momentum and Adaptivity in Adam", 2020, arXiv:2002.04839, Algorithm 1).
 *
 * ```
 * n_t = β2 · n_{t-1} + (1 − β2) · g_t²
 * m_t = β1 · m_{t-1} + (1 − β1) · g_t / (sqrt(n_t / (1 − β2^t)) + ε)
 * θ_t = θ_{t-1} − lr · m_t / (1 − β1^t)
 * ```
 *
 * Adam takes the momentum of the gradient and divides it by the root of the second moment.
 * LaProp divides the gradient first and takes the momentum of the result. Each entry of what
 * the momentum averages is then bounded by about 1, whatever the gradient was, so the step does
 * not grow when the second moment shrinks faster than the momentum; the paper shows a wider
 * range of `β1` and `β2` that trains.
 *
 * Both `n` and `m` start at zero. The defaults are those of the paper and of its authors' code.
 *
 * Where this class follows the paper and not the authors' code: the learning rate multiplies the
 * step and is not part of the momentum buffer, and the bias correction of the momentum is
 * `1 − β1^t`. For a learning rate that does not change the two are the same numbers. When [lr] is
 * changed between steps, a change takes effect at once here, and gradually in the authors' code.
 *
 * Weight decay is not part of the paper's algorithm. It is decoupled here by default, the rule of
 * AdamW: `θ ← θ − lr · weightDecay · θ` before the step.
 *
 * @param lr learning rate; mutable so a learning-rate schedule can adjust it between steps
 * @param beta1 decay β1 of the momentum (the paper's μ)
 * @param beta2 decay β2 of the running average of the squared gradient (the paper's ν)
 * @param epsilon added to the root of the second moment, after its bias correction
 * @param weightDecay weight decay coefficient
 * @param decoupledWeightDecay `true`: the decay is applied to the value; `false`: `weightDecay × θ`
 *   is added to the gradient (an L2 penalty)
 */
public class LaPropOptimizer @kotlin.jvm.JvmOverloads constructor(
    public var lr: Double = 4e-4,
    private val beta1: Double = 0.9,
    private val beta2: Double = 0.999,
    private val epsilon: Double = 1e-15,
    private val weightDecay: Double = 0.0,
    private val decoupledWeightDecay: Boolean = true,
) : StatefulOptimizer {

    init {
        require(beta1 >= 0.0 && beta1 < 1.0) { "LaProp needs 0 <= beta1 < 1, got $beta1" }
        require(beta2 >= 0.0 && beta2 < 1.0) { "LaProp needs 0 <= beta2 < 1, got $beta2" }
        require(epsilon >= 0.0) { "LaProp needs an epsilon that is not negative, got $epsilon" }
        require(weightDecay >= 0.0) { "LaProp needs a weight decay that is not negative, got $weightDecay" }
    }

    private class State(var n: AnyTensor? = null, var m: AnyTensor? = null)

    private val params = OptimizedParameters { State() }
    private var step: Int = 0

    override fun addParameter(param: Parameter, applyWeightDecay: Boolean): Unit =
        addParameter(param.moduleParameter, applyWeightDecay)

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean): Unit =
        params.add(param, applyWeightDecay)

    override fun zeroGrad(): Unit = params.zeroGrad()

    override fun step(ctx: ExecutionContext) {
        step++
        val secondMomentCorrection = 1.0 - beta2.pow(step)
        val stepSize = lr / (1.0 - beta1.pow(step))
        // A decay on the gradient is the shared rule of OptimizedParameters; the decoupled one is here.
        val onGradient = if (decoupledWeightDecay) 0.0 else weightDecay
        val keep = 1.0 - lr * weightDecay
        params.updateEach(ctx.ops, onGradient) { ops, value, g, state, takesWeightDecay ->
            val gSquared = ops.mulScalar(ops.multiply(g, g), 1.0 - beta2)
            val n = state.n?.let { ops.add(ops.mulScalar(it, beta2), gSquared) } ?: gSquared
            state.n = n
            val denominator = ops.addScalar(ops.sqrt(ops.divScalar(n, secondMomentCorrection)), epsilon)
            val normalised = ops.mulScalar(ops.divide(g, denominator), 1.0 - beta1)
            val m = state.m?.let { ops.add(ops.mulScalar(it, beta1), normalised) } ?: normalised
            state.m = m
            val decays = decoupledWeightDecay && weightDecay != 0.0 && takesWeightDecay
            val from = if (decays) ops.mulScalar(value, keep) else value
            ops.subtract(from, ops.mulScalar(m, stepSize))
        }
    }

    /** Forgets the running averages and the step count. */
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
            "decoupledWeightDecay" to flag(decoupledWeightDecay),
        )

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        exportOptimizerState("laprop", mapOf(LEARNING_RATE to lr, STEP_COUNT to step.toDouble()), settings, slots(), idOf)

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> {
        val changed = restoreOptimizerState(state, "laprop", setOf(LEARNING_RATE, STEP_COUNT), settings, slots(), idOf)
        lr = state.values.getValue(LEARNING_RATE)
        step = state.values.getValue(STEP_COUNT).toInt()
        return changed
    }

    private fun slots(): List<ParameterSlots> = params.slots { state ->
        listOf(
            StateSlot("n", { state.n }, { state.n = it }),
            StateSlot("m", { state.m }, { state.m = it }),
        )
    }
}

/** Factory for [LaPropOptimizer]. */
public fun laprop(
    lr: Double = 4e-4,
    beta1: Double = 0.9,
    beta2: Double = 0.999,
    epsilon: Double = 1e-15,
    weightDecay: Double = 0.0,
    decoupledWeightDecay: Boolean = true,
): Optimizer = LaPropOptimizer(lr, beta1, beta2, epsilon, weightDecay, decoupledWeightDecay)
