package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.hardSigmoid
import sk.ainet.lang.types.DType

/**
 * Hard sigmoid: `relu6(x + 3) / 6`.
 *
 * A piecewise linear approximation of the sigmoid without an exponential.
 *
 * @param name Name of the module
 */
public class HardSigmoid<T : DType, V>(
    override val name: String = "HardSigmoid"
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.hardSigmoid()
        }
}
