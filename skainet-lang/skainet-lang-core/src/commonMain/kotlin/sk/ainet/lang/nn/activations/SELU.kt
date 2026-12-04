package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.selu
import sk.ainet.lang.types.DType

/**
 * SELU: `scale * elu(x, alpha)` with `alpha = 1.6732632` and `scale = 1.0507009`.
 *
 * With these constants the activations of a dense network keep zero mean and unit variance
 * (Klambauer et al., 2017).
 *
 * @param name Name of the module
 */
public class SELU<T : DType, V>(
    override val name: String = "SELU"
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.selu()
        }
}
