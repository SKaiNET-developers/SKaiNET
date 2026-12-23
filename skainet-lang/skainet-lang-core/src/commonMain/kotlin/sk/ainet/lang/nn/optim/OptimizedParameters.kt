package sk.ainet.lang.nn.optim

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.requireMaterialized
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType

internal typealias AnyTensor = Tensor<DType, Any?>

/**
 * The parameters an optimizer updates, each with the optimizer's own state [S] (running averages,
 * accumulators). Holds what every optimizer does the same way: registration, zeroing gradients,
 * skipping frozen parameters, L2 weight decay on the gradient, and writing the new value back.
 */
internal class OptimizedParameters<S>(private val newState: () -> S) {

    internal class Entry<S>(val param: ModuleParameter<*, *>, val applyWeightDecay: Boolean, var state: S)

    internal val entries: MutableList<Entry<S>> = mutableListOf()

    fun add(param: ModuleParameter<*, *>, applyWeightDecay: Boolean) {
        entries += Entry(param, applyWeightDecay, newState())
    }

    fun zeroGrad() {
        entries.forEach { it.param.value.zeroGrad() }
    }

    /** Forgets every parameter's state, as if no step had been taken. */
    fun resetState() {
        entries.forEach { it.state = newState() }
    }

    /** Every parameter with its state as named slots, for [StatefulOptimizer]. */
    fun slots(slotsOf: (S) -> List<StateSlot>): List<ParameterSlots> =
        entries.map { ParameterSlots(it.param, slotsOf(it.state)) }

    /**
     * Applies [rule] to every trainable parameter that has a gradient. [rule] gets the parameter's
     * value, its gradient (with `weightDecay × value` added when the parameter takes weight decay)
     * and its state, and returns the new value.
     */
    inline fun update(
        ops: TensorOps,
        weightDecay: Double,
        rule: (ops: TensorOps, value: AnyTensor, grad: AnyTensor, state: S) -> AnyTensor,
    ): Unit = updateEach(ops, weightDecay) { ops, value, grad, state, _ -> rule(ops, value, grad, state) }

    /**
     * [update] for a rule that applies a weight decay of its own, for example a decoupled one:
     * [rule] also gets whether the parameter takes weight decay.
     */
    @Suppress("UNCHECKED_CAST")
    inline fun updateEach(
        ops: TensorOps,
        weightDecay: Double,
        rule: (ops: TensorOps, value: AnyTensor, grad: AnyTensor, state: S, takesWeightDecay: Boolean) -> AnyTensor,
    ) {
        for (e in entries) {
            val p = e.param
            requireMaterialized(p)
            val value = p.value as AnyTensor
            val rawGrad = value.grad
            if (!p.requiresGrad || rawGrad == null) continue
            val grad = if (e.applyWeightDecay && weightDecay != 0.0) {
                ops.add(rawGrad, ops.mulScalar(value, weightDecay))
            } else {
                rawGrad
            }
            (p as ModuleParameter<DType, Any?>).value = rule(ops, value, grad, e.state, e.applyWeightDecay)
        }
    }
}
