package sk.ainet.lang.nn

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.avgPool1d
import sk.ainet.lang.tensor.maxPool1d
import sk.ainet.lang.types.DType

/**
 * Max pooling over the last dimension of `[N, C, L]`.
 *
 * @param kernelSize Size of the pooling window
 * @param stride Stride of the pooling operation (default: same as kernelSize)
 * @param padding Padding added to both ends; a padded position is never the maximum
 * @param name Name of the module
 */
public class MaxPool1d<T : DType, V>(
    public val kernelSize: Int,
    public val stride: Int = kernelSize,
    public val padding: Int = 0,
    override val name: String = "MaxPool1d",
) : Module<T, V>() {

    init {
        requirePool1d(kernelSize, stride, padding)
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.maxPool1d(kernelSize, stride, padding)
        }
}

/**
 * Average pooling over the last dimension of `[N, C, L]`.
 *
 * @param kernelSize Size of the pooling window
 * @param stride Stride of the pooling operation (default: same as kernelSize)
 * @param padding Zero padding added to both ends
 * @param countIncludePad Whether a padded position counts in the divisor (default: true)
 * @param name Name of the module
 */
public class AvgPool1d<T : DType, V>(
    public val kernelSize: Int,
    public val stride: Int = kernelSize,
    public val padding: Int = 0,
    public val countIncludePad: Boolean = true,
    override val name: String = "AvgPool1d",
) : Module<T, V>() {

    init {
        requirePool1d(kernelSize, stride, padding)
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.avgPool1d(kernelSize, stride, padding, countIncludePad)
        }
}

private fun requirePool1d(kernelSize: Int, stride: Int, padding: Int) {
    require(kernelSize > 0) { "kernelSize must be positive" }
    require(stride > 0) { "stride must be positive" }
    require(padding >= 0) { "padding must be non-negative" }
}
