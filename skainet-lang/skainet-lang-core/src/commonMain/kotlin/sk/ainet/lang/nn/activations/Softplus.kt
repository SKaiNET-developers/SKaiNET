package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.softplus
import sk.ainet.lang.types.DType

/**
 * Softplus: `log(1 + exp(beta * x)) / beta`, a smooth ReLU.
 *
 * Where `beta * x` is above 20 the result is `x`, which is the same value in a 32-bit float.
 *
 * @param beta Sharpness of the curve; a larger value is closer to ReLU (default: 1.0)
 * @param name Name of the module
 */
public class Softplus<T : DType, V>(
    public val beta: Float = 1.0f,
    override val name: String = "Softplus"
) : Module<T, V>() {

    init {
        require(beta > 0f) { "beta must be positive, got $beta" }
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.softplus(beta)
        }
}
