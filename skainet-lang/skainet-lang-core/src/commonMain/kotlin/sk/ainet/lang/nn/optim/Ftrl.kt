package sk.ainet.lang.nn.optim

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.TensorId

/**
 * FTRL-Proximal optimizer, "follow the regularized leader" (McMahan et al., "Ad Click Prediction: a
 * View from the Trenches", KDD 2013). It keeps a learning rate per weight, as AdaGrad does, and its
 * L1 term sets weights to exactly zero, which gives sparse models.
 *
 * ```
 * n_t = n_{t-1} + g_t²
 * σ_t = (n_t^(-p) − n_{t-1}^(-p)) / lr                      p = learningRatePower
 * z_t = z_{t-1} + g_t − σ_t · θ_{t-1}
 * θ_t = 0                                                   where |z_t| ≤ l1
 *     = −(z_t − sign(z_t) · l1) / ((β + n_t^(-p)) / lr + 2 · l2)   elsewhere
 * ```
 *
 * The rule, its names and its defaults follow `tf.keras.optimizers.Ftrl`, without the shrinkage
 * variant of the L2 term. With `l1 = l2 = beta = 0` and `initialAccumulatorValue = 0` it takes the
 * same steps as AdaGrad with `epsilon = 0`.
 *
 * @param lr learning rate; mutable so a learning-rate schedule can adjust it between steps
 * @param learningRatePower how the learning rate of a weight falls with its accumulated squared
 * gradients; at most 0, and -0.5 gives the `1 / sqrt(n)` of the paper
 * @param initialAccumulatorValue starting value of the sum `n`
 * @param l1 L1 penalty; weights with a small accumulated gradient become exactly zero
 * @param l2 L2 penalty
 * @param beta added to `n^(-p)` in the denominator, the β of the paper
 */
public class FtrlOptimizer @kotlin.jvm.JvmOverloads constructor(
    public var lr: Double = 0.001,
    private val learningRatePower: Double = -0.5,
    private val initialAccumulatorValue: Double = 0.1,
    private val l1: Double = 0.0,
    private val l2: Double = 0.0,
    private val beta: Double = 0.0,
) : StatefulOptimizer {

    init {
        require(learningRatePower <= 0.0) { "learningRatePower must be <= 0, got $learningRatePower" }
        require(initialAccumulatorValue >= 0.0) { "initialAccumulatorValue must be >= 0, got $initialAccumulatorValue" }
        require(l1 >= 0.0) { "l1 must be >= 0, got $l1" }
        require(l2 >= 0.0) { "l2 must be >= 0, got $l2" }
        require(beta >= 0.0) { "beta must be >= 0, got $beta" }
    }

    private class State(var n: AnyTensor? = null, var z: AnyTensor? = null)

    private val params = OptimizedParameters { State() }

    override fun addParameter(param: Parameter, applyWeightDecay: Boolean): Unit =
        addParameter(param.moduleParameter, applyWeightDecay)

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean): Unit =
        params.add(param, applyWeightDecay)

    override fun zeroGrad(): Unit = params.zeroGrad()

    override fun step(ctx: ExecutionContext) {
        params.update(ctx.ops, weightDecay = 0.0) { ops, value, g, state ->
            // n^(-p): the square root for the default power.
            fun scaled(n: AnyTensor): AnyTensor =
                if (learningRatePower == -0.5) ops.sqrt(n) else ops.powScalar(n, -learningRatePower)

            val gSquared = ops.multiply(g, g)
            // The sum before this step; a tensor of the initial value on the first one.
            val before = state.n ?: ops.addScalar(ops.mulScalar(gSquared, 0.0), initialAccumulatorValue)
            val after = ops.add(before, gSquared)
            val scaledAfter = scaled(after)
            val sigma = ops.divScalar(ops.subtract(scaledAfter, scaled(before)), lr)
            val gradientTerm = ops.subtract(g, ops.multiply(sigma, value))
            val z = state.z?.let { ops.add(it, gradientTerm) } ?: gradientTerm
            state.n = after
            state.z = z

            // −sign(z) · max(|z| − l1, 0) is −(z − sign(z) · l1) where |z| > l1, and 0 elsewhere.
            val beyond = ops.relu(ops.addScalar(ops.abs(z), -l1))
            val denominator = ops.addScalar(ops.divScalar(ops.addScalar(scaledAfter, beta), lr), 2.0 * l2)
            // The denominator is zero only where no gradient has arrived yet and nothing was added
            // to it. There z is zero and so is the weight: divide by one instead of by zero.
            val divisor = ops.add(denominator, ops.rsubScalar(1.0, ops.sign(denominator)))
            // Subtracted from zero and not multiplied by -1, so that a zero weight is +0.
            ops.rsubScalar(0.0, ops.divide(ops.multiply(ops.sign(z), beyond), divisor))
        }
    }

    /** Forgets the accumulated sums. */
    public fun reset(): Unit = params.resetState()

    private val settings: Map<String, Double>
        get() = mapOf(
            "learningRatePower" to learningRatePower,
            "initialAccumulatorValue" to initialAccumulatorValue,
            "l1" to l1,
            "l2" to l2,
            "beta" to beta,
        )

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        exportOptimizerState("ftrl", mapOf(LEARNING_RATE to lr), settings, slots(), idOf)

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> {
        val changed = restoreOptimizerState(state, "ftrl", setOf(LEARNING_RATE), settings, slots(), idOf)
        lr = state.values.getValue(LEARNING_RATE)
        return changed
    }

    private fun slots(): List<ParameterSlots> = params.slots { state ->
        listOf(
            StateSlot("n", { state.n }, { state.n = it }),
            StateSlot("z", { state.z }, { state.z = it }),
        )
    }
}

/** Factory for [FtrlOptimizer]. */
public fun ftrl(
    lr: Double = 0.001,
    learningRatePower: Double = -0.5,
    initialAccumulatorValue: Double = 0.1,
    l1: Double = 0.0,
    l2: Double = 0.0,
    beta: Double = 0.0,
): Optimizer = FtrlOptimizer(lr, learningRatePower, initialAccumulatorValue, l1, l2, beta)
