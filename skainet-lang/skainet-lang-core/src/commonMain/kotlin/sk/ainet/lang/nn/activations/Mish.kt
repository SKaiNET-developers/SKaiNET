package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.mish
import sk.ainet.lang.types.DType

/**
 * Mish: `x * tanh(softplus(x))`.
 *
 * A smooth, non-monotonic activation (Misra, 2019).
 *
 * @param name Name of the module
 */
public class Mish<T : DType, V>(
    override val name: String = "Mish"
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.mish()
        }
}
