package sk.ainet.lang.nn.activations

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType


/**
 * A function of a tensor as a layer of a model: `activation { it.relu() }` of the model DSL builds it.
 *
 * @param function what the function is called, such as `relu`, for `summary()` and `toString()`. A lambda has
 * no name, so the caller says it where it knows it.
 */
public class Activation<T : DType, V> @kotlin.jvm.JvmOverloads constructor(
    private val activationHandler: context(ExecutionContext) (Tensor<T, V>) -> Tensor<T, V>,
    override val name: String,
    public val function: String? = null,
) :
    Module<T, V>() {
    override val attributes: Map<String, Any?>
        get() = if (function == null) emptyMap() else linkedMapOf("function" to function)

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) { activationHandler(input) }
}