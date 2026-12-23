package sk.ainet.lang.nn.optim

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.TensorId

/**
 * AdaGrad optimizer: scales each weight's step by the inverse square root of the sum of all its
 * squared gradients so far (Duchi, Hazan & Singer, "Adaptive Subgradient Methods for Online
 * Learning and Stochastic Optimization", JMLR 2011).
 *
 * ```
 * s_t = s_{t-1} + g_t²
 * θ_t = θ_{t-1} − lr / (1 + (t − 1) · lrDecay) · g_t / (sqrt(s_t) + ε)
 * ```
 *
 * The sum only grows, so the effective step shrinks over a run. The rule and its defaults follow
 * `torch.optim.Adagrad`.
 *
 * @param lr learning rate; mutable so a learning-rate schedule can adjust it between steps
 * @param lrDecay decay of the learning rate per step
 * @param initialAccumulatorValue starting value of the sum `s`
 * @param epsilon added to the denominator for numerical stability
 * @param weightDecay L2 penalty: `weightDecay × θ` is added to the gradient
 */
public class AdaGradOptimizer @kotlin.jvm.JvmOverloads constructor(
    public var lr: Double = 0.01,
    private val lrDecay: Double = 0.0,
    private val initialAccumulatorValue: Double = 0.0,
    private val epsilon: Double = 1e-10,
    private val weightDecay: Double = 0.0,
) : StatefulOptimizer {

    init {
        require(initialAccumulatorValue >= 0.0) { "initialAccumulatorValue must be >= 0, got $initialAccumulatorValue" }
    }

    private class State(var sum: AnyTensor? = null)

    private val params = OptimizedParameters { State() }
    private var step: Int = 0

    override fun addParameter(param: Parameter, applyWeightDecay: Boolean): Unit =
        addParameter(param.moduleParameter, applyWeightDecay)

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean): Unit =
        params.add(param, applyWeightDecay)

    override fun zeroGrad(): Unit = params.zeroGrad()

    override fun step(ctx: ExecutionContext) {
        step++
        val stepSize = lr / (1.0 + (step - 1) * lrDecay)
        params.update(ctx.ops, weightDecay) { ops, value, g, state ->
            val gSquared = ops.multiply(g, g)
            val sum = state.sum?.let { ops.add(it, gSquared) }
                ?: if (initialAccumulatorValue != 0.0) ops.addScalar(gSquared, initialAccumulatorValue) else gSquared
            state.sum = sum
            val direction = ops.divide(g, ops.addScalar(ops.sqrt(sum), epsilon))
            ops.subtract(value, ops.mulScalar(direction, stepSize))
        }
    }

    /** Forgets the accumulated sums and the step count. */
    public fun reset() {
        step = 0
        params.resetState()
    }

    private val settings: Map<String, Double>
        get() = mapOf(
            "lrDecay" to lrDecay,
            "initialAccumulatorValue" to initialAccumulatorValue,
            "epsilon" to epsilon,
            "weightDecay" to weightDecay,
        )

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        exportOptimizerState("adagrad", mapOf(LEARNING_RATE to lr, STEP_COUNT to step.toDouble()), settings, slots(), idOf)

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> {
        val changed = restoreOptimizerState(state, "adagrad", setOf(LEARNING_RATE, STEP_COUNT), settings, slots(), idOf)
        lr = state.values.getValue(LEARNING_RATE)
        step = state.values.getValue(STEP_COUNT).toInt()
        return changed
    }

    private fun slots(): List<ParameterSlots> = params.slots { state ->
        listOf(
            StateSlot("sum", { state.sum }, { state.sum = it }),
        )
    }
}

/** Factory for [AdaGradOptimizer]. */
public fun adagrad(
    lr: Double = 0.01,
    lrDecay: Double = 0.0,
    initialAccumulatorValue: Double = 0.0,
    epsilon: Double = 1e-10,
    weightDecay: Double = 0.0,
): Optimizer = AdaGradOptimizer(lr, lrDecay, initialAccumulatorValue, epsilon, weightDecay)
