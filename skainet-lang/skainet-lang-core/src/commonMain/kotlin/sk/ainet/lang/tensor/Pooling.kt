package sk.ainet.lang.tensor

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.types.DType

// Pooling composed from the 2D pooling operations. A composition needs no kernel of its own:
// every backend, the gradient tape and the graph export handle it as the operations it is made of.

/**
 * Global average pooling: the mean over height and width of `[N, C, H, W]`.
 *
 * It is average pooling with a window of the whole map.
 *
 * @param keepDims `false` gives `[N, C]`, ready for a dense layer; `true` gives `[N, C, 1, 1]`
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.globalAvgPool2d(keepDims: Boolean = false): Tensor<T, V> {
    val window = spatialWindow("globalAvgPool2d")
    return dropSpatial(ctx.ops.avgPool2d(this, kernelSize = window, stride = window), keepDims)
}

/**
 * Global max pooling: the maximum over height and width of `[N, C, H, W]`.
 *
 * It is max pooling with a window of the whole map.
 *
 * @param keepDims `false` gives `[N, C]`, ready for a dense layer; `true` gives `[N, C, 1, 1]`
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.globalMaxPool2d(keepDims: Boolean = false): Tensor<T, V> {
    val window = spatialWindow("globalMaxPool2d")
    return dropSpatial(ctx.ops.maxPool2d(this, kernelSize = window, stride = window), keepDims)
}

/**
 * Max pooling over the last dimension of `[N, C, L]`: 2D max pooling on the view `[N, C, 1, L]`.
 * A padded position is never the maximum.
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.maxPool1d(
    kernelSize: Int,
    stride: Int = kernelSize,
    padding: Int = 0,
): Tensor<T, V> = pool1d("maxPool1d") { ctx.ops.maxPool2d(it, 1 to kernelSize, 1 to stride, 0 to padding) }

/**
 * Average pooling over the last dimension of `[N, C, L]`: 2D average pooling on the view
 * `[N, C, 1, L]`.
 *
 * @param countIncludePad whether a padded position counts in the divisor of its window
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.avgPool1d(
    kernelSize: Int,
    stride: Int = kernelSize,
    padding: Int = 0,
    countIncludePad: Boolean = true,
): Tensor<T, V> = pool1d("avgPool1d") {
    ctx.ops.avgPool2d(it, 1 to kernelSize, 1 to stride, 0 to padding, countIncludePad)
}

private fun Tensor<*, *>.spatialWindow(operation: String): Pair<Int, Int> {
    require(shape.rank == 4) { "$operation needs [N, C, H, W], found $shape" }
    return shape.dimensions[2] to shape.dimensions[3]
}

context(ctx: ExecutionContext)
private fun <T : DType, V> dropSpatial(pooled: Tensor<T, V>, keepDims: Boolean): Tensor<T, V> =
    if (keepDims) pooled
    else ctx.ops.reshape(pooled, Shape(pooled.shape.dimensions[0], pooled.shape.dimensions[1]))

context(ctx: ExecutionContext)
private inline fun <T : DType, V> Tensor<T, V>.pool1d(
    operation: String,
    pool2d: (Tensor<T, V>) -> Tensor<T, V>,
): Tensor<T, V> {
    require(shape.rank == 3) { "$operation needs [N, C, L], found $shape" }
    val (n, c, l) = shape.dimensions
    val pooled = pool2d(ctx.ops.reshape(this, Shape(n, c, 1, l)))
    return ctx.ops.reshape(pooled, Shape(n, c, pooled.shape.dimensions[3]))
}

// 3D pooling. A window over depth, height and width is a window over height and width followed by
// a window over depth: the maximum of maxima is the maximum, and the mean of means over windows
// of equal size is the mean. With countIncludePad = false the divisor of a 3D window is the
// product of the counts per axis, which the two steps divide by in turn.

/**
 * Max pooling over depth, height and width of `[N, C, D, H, W]`. A padded position is never the
 * maximum.
 *
 * It is 2D max pooling over height and width, then over depth.
 *
 * @param kernelSize window as (depth, height, width)
 * @param stride step as (depth, height, width); default: the window
 * @param padding padding on both sides as (depth, height, width)
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.maxPool3d(
    kernelSize: Triple<Int, Int, Int>,
    stride: Triple<Int, Int, Int> = kernelSize,
    padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
): Tensor<T, V> = pool3d(
    "maxPool3d",
    overPlane = { ctx.ops.maxPool2d(it, kernelSize.second to kernelSize.third, stride.second to stride.third, padding.second to padding.third) },
    overDepth = { ctx.ops.maxPool2d(it, kernelSize.first to 1, stride.first to 1, padding.first to 0) },
)

/**
 * Average pooling over depth, height and width of `[N, C, D, H, W]`.
 *
 * It is 2D average pooling over height and width, then over depth.
 *
 * @param kernelSize window as (depth, height, width)
 * @param stride step as (depth, height, width); default: the window
 * @param padding zero padding on both sides as (depth, height, width)
 * @param countIncludePad whether a padded position counts in the divisor of its window
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.avgPool3d(
    kernelSize: Triple<Int, Int, Int>,
    stride: Triple<Int, Int, Int> = kernelSize,
    padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
    countIncludePad: Boolean = true,
): Tensor<T, V> = pool3d(
    "avgPool3d",
    overPlane = {
        ctx.ops.avgPool2d(it, kernelSize.second to kernelSize.third, stride.second to stride.third, padding.second to padding.third, countIncludePad)
    },
    overDepth = { ctx.ops.avgPool2d(it, kernelSize.first to 1, stride.first to 1, padding.first to 0, countIncludePad) },
)

/**
 * Global average pooling: the mean over depth, height and width of `[N, C, D, H, W]`.
 *
 * @param keepDims `false` gives `[N, C]`, ready for a dense layer; `true` gives `[N, C, 1, 1, 1]`
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.globalAvgPool3d(keepDims: Boolean = false): Tensor<T, V> =
    globalPool3d("globalAvgPool3d", keepDims) { volume, window -> ctx.ops.avgPool2d(volume, window, window) }

/**
 * Global max pooling: the maximum over depth, height and width of `[N, C, D, H, W]`.
 *
 * @param keepDims `false` gives `[N, C]`, ready for a dense layer; `true` gives `[N, C, 1, 1, 1]`
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.globalMaxPool3d(keepDims: Boolean = false): Tensor<T, V> =
    globalPool3d("globalMaxPool3d", keepDims) { volume, window -> ctx.ops.maxPool2d(volume, window, window) }

context(ctx: ExecutionContext)
private inline fun <T : DType, V> Tensor<T, V>.pool3d(
    operation: String,
    overPlane: (Tensor<T, V>) -> Tensor<T, V>,
    overDepth: (Tensor<T, V>) -> Tensor<T, V>,
): Tensor<T, V> {
    require(shape.rank == 5) { "$operation needs [N, C, D, H, W], found $shape" }
    val (n, c, d) = shape.dimensions
    val h = shape.dimensions[3]
    val w = shape.dimensions[4]
    // Height and width: every depth slice is a channel of [N, C * D, H, W].
    val planes = overPlane(ctx.ops.reshape(this, Shape(n, c * d, h, w)))
    val outH = planes.shape.dimensions[2]
    val outW = planes.shape.dimensions[3]
    // Depth: the pooled plane is one row of [N, C, D, H' * W'].
    val pooled = overDepth(ctx.ops.reshape(planes, Shape(n, c, d, outH * outW)))
    return ctx.ops.reshape(pooled, Shape(n, c, pooled.shape.dimensions[2], outH, outW))
}

context(ctx: ExecutionContext)
private inline fun <T : DType, V> Tensor<T, V>.globalPool3d(
    operation: String,
    keepDims: Boolean,
    pool2d: (Tensor<T, V>, Pair<Int, Int>) -> Tensor<T, V>,
): Tensor<T, V> {
    require(shape.rank == 5) { "$operation needs [N, C, D, H, W], found $shape" }
    val (n, c, d) = shape.dimensions
    val volume = d * shape.dimensions[3] * shape.dimensions[4]
    val pooled = pool2d(ctx.ops.reshape(this, Shape(n, c, 1, volume)), 1 to volume)
    return ctx.ops.reshape(pooled, if (keepDims) Shape(n, c, 1, 1, 1) else Shape(n, c))
}
