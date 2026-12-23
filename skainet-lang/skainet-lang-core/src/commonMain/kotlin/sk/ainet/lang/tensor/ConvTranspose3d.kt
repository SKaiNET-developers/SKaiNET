package sk.ainet.lang.tensor

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.DType

// A transposed convolution is a convolution of another input with another kernel: zeros go between
// the input values (stride - 1 of them), the kernel is flipped along every spatial axis and its two
// channel axes change places. A composition needs no kernel of its own: every backend, the gradient
// tape and the graph export handle it as the operations it is made of. It computes more than a
// dedicated kernel would, because the convolution also runs over the inserted zeros.

/**
 * 3D transposed convolution over `[N, C_in, D, H, W]`.
 *
 * [weight] is laid out `[C_in, C_out / groups, kD, kH, kW]`, as in PyTorch `ConvTranspose3d`. The
 * output size per axis is `(in - 1) * stride - 2 * padding + dilation * (k - 1) + outputPadding + 1`.
 * Every triple is (depth, height, width).
 *
 * @param bias one value per output channel, or `null`
 * @param outputPadding added to one side of the output; less than the stride of its axis
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.convTranspose3d(
    weight: Tensor<T, V>,
    bias: Tensor<T, V>? = null,
    stride: Triple<Int, Int, Int> = Triple(1, 1, 1),
    padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
    outputPadding: Triple<Int, Int, Int> = Triple(0, 0, 0),
    dilation: Triple<Int, Int, Int> = Triple(1, 1, 1),
    groups: Int = 1,
): Tensor<T, V> {
    require(shape.rank == 5) { "convTranspose3d needs [N, C_in, D, H, W], found $shape" }
    require(weight.shape.rank == 5) { "convTranspose3d needs a weight of [C_in, C_out / groups, kD, kH, kW], found ${weight.shape}" }
    val inChannels = weight.shape.dimensions[0]
    val outPerGroup = weight.shape.dimensions[1]
    require(shape.dimensions[1] == inChannels) {
        "convTranspose3d: the input has ${shape.dimensions[1]} channels, the weight expects $inChannels"
    }
    require(groups > 0 && inChannels % groups == 0) { "convTranspose3d: $inChannels input channels do not divide into $groups groups" }

    val strides = stride.toList()
    val paddings = padding.toList()
    val outputPaddings = outputPadding.toList()
    val dilations = dilation.toList()
    val kernel = weight.shape.dimensions.drop(2)
    for (axis in 0 until 3) {
        require(strides[axis] > 0 && dilations[axis] > 0) { "convTranspose3d: stride and dilation must be positive" }
        require(paddings[axis] >= 0) { "convTranspose3d: padding must be non-negative" }
        require(outputPaddings[axis] in 0 until strides[axis]) {
            "convTranspose3d: outputPadding ${outputPaddings[axis]} must be less than the stride ${strides[axis]}"
        }
    }

    // The input with zeros between its values, and the output padding as zeros at the far end.
    var stuffed: Tensor<T, V> = this
    for (axis in 0 until 3) {
        stuffed = stuffed.withZerosBetween(dim = axis + 2, stride = strides[axis], extra = outputPaddings[axis])
    }

    // The border of the equivalent convolution: zeros when it is positive, a crop when negative.
    val borders = IntArray(3) { dilations[it] * (kernel[it] - 1) - paddings[it] }
    for (axis in 0 until 3) {
        val crop = -borders[axis]
        if (crop > 0) {
            val length = stuffed.shape.dimensions[axis + 2] - 2 * crop
            require(length > 0) { "convTranspose3d: padding ${paddings[axis]} leaves no output on axis ${axis + 2}" }
            stuffed = ctx.ops.narrow(stuffed, axis + 2, crop, length)
        }
    }

    // The kernel of the equivalent convolution: [C_out, C_in / groups, kD, kH, kW], flipped.
    val inPerGroup = inChannels / groups
    val (kD, kH, kW) = kernel
    var flipped = ctx.ops.reshape(weight, Shape(groups, inPerGroup, outPerGroup, kD, kH, kW))
    flipped = ctx.ops.permute(flipped, intArrayOf(0, 2, 1, 3, 4, 5))
    flipped = ctx.ops.reshape(flipped, Shape(groups * outPerGroup, inPerGroup, kD, kH, kW))
    for (axis in 2..4) flipped = flipped.reversed(axis)

    return ctx.ops.conv3d(
        input = stuffed,
        weight = flipped,
        bias = bias,
        stride = Triple(1, 1, 1),
        padding = Triple(maxOf(borders[0], 0), maxOf(borders[1], 0), maxOf(borders[2], 0)),
        dilation = dilation,
        groups = groups,
    )
}

/** [stride] - 1 zeros after every value along [dim], cut to end with [extra] zeros after the last value. */
context(ctx: ExecutionContext)
private fun <T : DType, V> Tensor<T, V>.withZerosBetween(dim: Int, stride: Int, extra: Int): Tensor<T, V> {
    if (stride == 1) return this
    val size = shape.dimensions[dim]
    val spread = ctx.ops.unsqueeze(this, dim + 1)
    val gapShape = spread.shape.dimensions.copyOf().also { it[dim + 1] = stride - 1 }
    val gap = DataTensor(DenseTensorDataFactory().full<T, V>(Shape(*gapShape), dtype, 0.0), dtype)
    val merged = shape.dimensions.copyOf().also { it[dim] = size * stride }
    val withGaps = ctx.ops.reshape(ctx.ops.concat(listOf(spread, gap), dim + 1), Shape(*merged))
    return ctx.ops.narrow(withGaps, dim, 0, (size - 1) * stride + 1 + extra)
}

/** The tensor with the order along [dim] reversed. */
context(ctx: ExecutionContext)
private fun <T : DType, V> Tensor<T, V>.reversed(dim: Int): Tensor<T, V> {
    if (shape.dimensions[dim] == 1) return this
    return ctx.ops.concat(ctx.ops.split(this, 1, dim).asReversed(), dim)
}
