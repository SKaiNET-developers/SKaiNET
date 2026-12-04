package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.ModuleParameters
import sk.ainet.lang.nn.topology.declaredParameter
import sk.ainet.lang.nn.topology.materializeDeclared
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.prelu
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * PReLU: `max(x, 0) + slope * min(x, 0)`, a leaky ReLU whose slope is learned (He et al., 2015).
 *
 * @param numParameters `1` for one slope for the whole input, or the number of channels `C` of
 *   an input `[N, C, ...]` for one slope per channel
 * @param init Value every slope starts at (default: 0.25)
 * @param name Name of the module
 * @param initWeight The slopes to start from, `numParameters` elements; replaces [init]
 */
public class PReLU<T : DType, V>(
    public val numParameters: Int = 1,
    public val init: Float = 0.25f,
    override val name: String = "PReLU",
    initWeight: Tensor<T, V>? = null,
    // Logical element type prescribed by the caller; keeps a declared slope typed.
    dtype: KClass<T>? = null,
) : Module<T, V>(), ModuleParameters<T, V> {

    init {
        require(numParameters >= 1) { "numParameters must be at least 1, got $numParameters" }
        require(initWeight == null || initWeight.shape.volume == numParameters) {
            "initWeight has ${initWeight?.shape?.volume} element(s), expected $numParameters"
        }
    }

    // Declared, not created: the layer has no context here. `forward` turns it into a real tensor.
    override val params: List<ModuleParameter<T, V>> = listOf(
        ModuleParameter.WeightParameter(
            "$name.weight",
            initWeight ?: declaredParameter(Shape(numParameters), init, dtype)
        )
    )

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            materializeDeclared(params, ctx, input.dtype)
            input.prelu(params[0].value)
        }
}
