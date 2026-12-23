package sk.ainet.lang.nn.optim

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.Parameter
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.types.DType

/**
 * Stochastic Gradient Descent optimizer with optional momentum and weight decay.
 */
public class SgdOptimizer @kotlin.jvm.JvmOverloads constructor(
    /**
     * Learning rate. Mutable so learning-rate schedules can adjust it between
     * steps. See [LrSchedule].
     */
    public var lr: Double,
    private val momentum: Double = 0.0,
    private val weightDecay: Double = 0.0,
) : StatefulOptimizer {

    private data class Entry(
        val param: ModuleParameter<*, *>,
        val applyWeightDecay: Boolean,
        var momentumBuf: Tensor<out DType, *>? = null
    )

    private val params: MutableList<Entry> = mutableListOf()
    
    override fun addParameter(param: Parameter, applyWeightDecay: Boolean) {
        addParameter(param.moduleParameter, applyWeightDecay)
    }

    override fun addParameter(param: ModuleParameter<*, *>, applyWeightDecay: Boolean) {
        params += Entry(param, applyWeightDecay, null)
    }

    override fun zeroGrad() {
        params.forEach { it.param.value.zeroGrad() }
    }

    @Suppress("UNCHECKED_CAST")
    override fun step(ctx: ExecutionContext) {
        for (e in params) {
            val p = e.param
            sk.ainet.lang.nn.topology.requireMaterialized(p)
            val tensor = p.value as Tensor<DType, Any?>
            val gradAny = tensor.grad as Tensor<DType, Any?>?
            if (!p.requiresGrad || gradAny == null) continue

            val ops = ctx.ops

            // Optionally add weight decay to gradient: grad += wd * p
            val g = if (e.applyWeightDecay && weightDecay != 0.0) {
                val wdTerm = ops.mulScalar(tensor, weightDecay) as Tensor<DType, Any?>
                ops.add(gradAny, wdTerm) as Tensor<DType, Any?>
            } else gradAny

            val update = if (momentum != 0.0) {
                val prev = e.momentumBuf
                val v = if (prev == null) {
                    // v = g
                    g
                } else {
                    // v = momentum * v + g
                    val mv = ops.mulScalar(prev as Tensor<DType, Any?>, momentum)
                    ops.add(mv as Tensor<DType, Any?>, g) as Tensor<DType, Any?>
                }
                e.momentumBuf = v
                v
            } else g

            // p = p - lr * update
            val scaled = ops.mulScalar(update, lr)
            val newP = ops.subtract(tensor, scaled as Tensor<DType, Any?>) as Tensor<out DType, Any?>

            // Reassign parameter value; keep requiresGrad flag via ModuleParameter.sync
            @Suppress("UNCHECKED_CAST")
            (p as ModuleParameter<DType, Any?>).value = newP as Tensor<DType, Any?>
        }
    }

    private val settings: Map<String, Double>
        get() = mapOf(
            "momentum" to momentum,
            "weightDecay" to weightDecay,
        )

    override fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState =
        exportOptimizerState("sgd", mapOf(LEARNING_RATE to lr), settings, slots(), idOf)

    override fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting> {
        val changed = restoreOptimizerState(state, "sgd", setOf(LEARNING_RATE), settings, slots(), idOf)
        lr = state.values.getValue(LEARNING_RATE)
        return changed
    }

    @Suppress("UNCHECKED_CAST")
    private fun slots(): List<ParameterSlots> = params.map { entry ->
        ParameterSlots(
            entry.param,
            buildList {
                if (momentum != 0.0) add(StateSlot("momentumBuf", { entry.momentumBuf as AnyTensor? }, { entry.momentumBuf = it }))
            },
        )
    }
}

/**
 * Small factory for SGD optimizer.
 */
public fun sgd(lr: Double, momentum: Double = 0.0, weightDecay: Double = 0.0): Optimizer =
    SgdOptimizer(lr, momentum, weightDecay)
