package sk.ainet.lang.nn

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.globalAvgPool2d
import sk.ainet.lang.tensor.globalMaxPool2d
import sk.ainet.lang.types.DType

/**
 * Global average pooling: the mean of every channel over height and width.
 *
 * It replaces `flatten` before the classifier of a convolutional network: the result has one
 * value per channel whatever the size of the map, so the network takes images of any size and
 * the classifier has no weights per position.
 *
 * @param keepDims `false` gives `[N, C]`; `true` gives `[N, C, 1, 1]`
 * @param name Name of the module
 */
public class GlobalAvgPool2d<T : DType, V>(
    public val keepDims: Boolean = false,
    override val name: String = "GlobalAvgPool2d",
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.globalAvgPool2d(keepDims)
        }
}

/**
 * Global max pooling: the maximum of every channel over height and width.
 *
 * @param keepDims `false` gives `[N, C]`; `true` gives `[N, C, 1, 1]`
 * @param name Name of the module
 */
public class GlobalMaxPool2d<T : DType, V>(
    public val keepDims: Boolean = false,
    override val name: String = "GlobalMaxPool2d",
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.globalMaxPool2d(keepDims)
        }
}
