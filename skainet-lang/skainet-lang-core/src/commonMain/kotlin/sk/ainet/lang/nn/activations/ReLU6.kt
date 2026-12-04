package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.relu6
import sk.ainet.lang.types.DType

/**
 * ReLU6: `min(max(x, 0), 6)`.
 *
 * A ReLU with a ceiling, used in networks for mobile devices (MobileNet) because its range is
 * bounded and survives quantization.
 *
 * @param name Name of the module
 */
public class ReLU6<T : DType, V>(
    override val name: String = "ReLU6"
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.relu6()
        }
}
