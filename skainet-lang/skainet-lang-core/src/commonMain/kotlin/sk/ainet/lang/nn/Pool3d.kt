package sk.ainet.lang.nn

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.avgPool3d
import sk.ainet.lang.tensor.globalAvgPool3d
import sk.ainet.lang.tensor.globalMaxPool3d
import sk.ainet.lang.tensor.maxPool3d
import sk.ainet.lang.types.DType

/**
 * Max pooling over depth, height and width of `[N, C, D, H, W]`.
 *
 * @param kernelSize Size of the pooling window as (depth, height, width)
 * @param stride Stride of the pooling operation (default: same as kernelSize)
 * @param padding Padding added to both sides; a padded position is never the maximum
 * @param name Name of the module
 */
public class MaxPool3d<T : DType, V>(
    public val kernelSize: Triple<Int, Int, Int>,
    public val stride: Triple<Int, Int, Int> = kernelSize,
    public val padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
    override val name: String = "MaxPool3d",
) : Module<T, V>() {

    init {
        requirePool3d(kernelSize, stride, padding)
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.maxPool3d(kernelSize, stride, padding)
        }
}

/**
 * Average pooling over depth, height and width of `[N, C, D, H, W]`.
 *
 * @param kernelSize Size of the pooling window as (depth, height, width)
 * @param stride Stride of the pooling operation (default: same as kernelSize)
 * @param padding Zero padding added to both sides
 * @param countIncludePad Whether a padded position counts in the divisor (default: true)
 * @param name Name of the module
 */
public class AvgPool3d<T : DType, V>(
    public val kernelSize: Triple<Int, Int, Int>,
    public val stride: Triple<Int, Int, Int> = kernelSize,
    public val padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
    public val countIncludePad: Boolean = true,
    override val name: String = "AvgPool3d",
) : Module<T, V>() {

    init {
        requirePool3d(kernelSize, stride, padding)
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.avgPool3d(kernelSize, stride, padding, countIncludePad)
        }
}

/**
 * Global average pooling: the mean of every channel over depth, height and width.
 *
 * @param keepDims `false` gives `[N, C]`; `true` gives `[N, C, 1, 1, 1]`
 * @param name Name of the module
 */
public class GlobalAvgPool3d<T : DType, V>(
    public val keepDims: Boolean = false,
    override val name: String = "GlobalAvgPool3d",
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.globalAvgPool3d(keepDims)
        }
}

/**
 * Global max pooling: the maximum of every channel over depth, height and width.
 *
 * @param keepDims `false` gives `[N, C]`; `true` gives `[N, C, 1, 1, 1]`
 * @param name Name of the module
 */
public class GlobalMaxPool3d<T : DType, V>(
    public val keepDims: Boolean = false,
    override val name: String = "GlobalMaxPool3d",
) : Module<T, V>() {

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.globalMaxPool3d(keepDims)
        }
}

private fun requirePool3d(kernelSize: Triple<Int, Int, Int>, stride: Triple<Int, Int, Int>, padding: Triple<Int, Int, Int>) {
    require(kernelSize.toList().all { it > 0 }) { "kernelSize must be positive, was $kernelSize" }
    require(stride.toList().all { it > 0 }) { "stride must be positive, was $stride" }
    require(padding.toList().all { it >= 0 }) { "padding must be non-negative, was $padding" }
}
