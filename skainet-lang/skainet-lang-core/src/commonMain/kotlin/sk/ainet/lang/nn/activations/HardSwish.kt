package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.hardSwish
import sk.ainet.lang.types.DType

/**
 * Hard swish: `x * relu6(x + 3) / 6`.
 *
 * A piecewise approximation of SiLU without an exponential, introduced with MobileNetV3.
 *
 * @param name Name of the module
 */
public class HardSwish<T : DType, V>(
    override val name: String = "HardSwish"
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.hardSwish()
        }
}
