package sk.ainet.lang.tensor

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
public fun <T : DType, V> Tensor<T, V>.globalAvgPool2d(keepDims: Boolean = false): Tensor<T, V> {
    val window = spatialWindow("globalAvgPool2d")
    return dropSpatial(ops.avgPool2d(this, kernelSize = window, stride = window), keepDims)
}

/**
 * Global max pooling: the maximum over height and width of `[N, C, H, W]`.
 *
 * It is max pooling with a window of the whole map.
 *
 * @param keepDims `false` gives `[N, C]`, ready for a dense layer; `true` gives `[N, C, 1, 1]`
 */
public fun <T : DType, V> Tensor<T, V>.globalMaxPool2d(keepDims: Boolean = false): Tensor<T, V> {
    val window = spatialWindow("globalMaxPool2d")
    return dropSpatial(ops.maxPool2d(this, kernelSize = window, stride = window), keepDims)
}

/**
 * Max pooling over the last dimension of `[N, C, L]`: 2D max pooling on the view `[N, C, 1, L]`.
 * A padded position is never the maximum.
 */
public fun <T : DType, V> Tensor<T, V>.maxPool1d(
    kernelSize: Int,
    stride: Int = kernelSize,
    padding: Int = 0,
): Tensor<T, V> = pool1d("maxPool1d") { ops.maxPool2d(it, 1 to kernelSize, 1 to stride, 0 to padding) }

/**
 * Average pooling over the last dimension of `[N, C, L]`: 2D average pooling on the view
 * `[N, C, 1, L]`.
 *
 * @param countIncludePad whether a padded position counts in the divisor of its window
 */
public fun <T : DType, V> Tensor<T, V>.avgPool1d(
    kernelSize: Int,
    stride: Int = kernelSize,
    padding: Int = 0,
    countIncludePad: Boolean = true,
): Tensor<T, V> = pool1d("avgPool1d") {
    ops.avgPool2d(it, 1 to kernelSize, 1 to stride, 0 to padding, countIncludePad)
}

private fun Tensor<*, *>.spatialWindow(operation: String): Pair<Int, Int> {
    require(shape.rank == 4) { "$operation needs [N, C, H, W], found $shape" }
    return shape.dimensions[2] to shape.dimensions[3]
}

private fun <T : DType, V> dropSpatial(pooled: Tensor<T, V>, keepDims: Boolean): Tensor<T, V> =
    if (keepDims) pooled
    else pooled.ops.reshape(pooled, Shape(pooled.shape.dimensions[0], pooled.shape.dimensions[1]))

private inline fun <T : DType, V> Tensor<T, V>.pool1d(
    operation: String,
    pool2d: (Tensor<T, V>) -> Tensor<T, V>,
): Tensor<T, V> {
    require(shape.rank == 3) { "$operation needs [N, C, L], found $shape" }
    val (n, c, l) = shape.dimensions
    val pooled = pool2d(ops.reshape(this, Shape(n, c, 1, l)))
    return ops.reshape(pooled, Shape(n, c, pooled.shape.dimensions[3]))
}
