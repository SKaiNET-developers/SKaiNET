package sk.ainet.lang.tensor

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.types.DType

/**
 * Removes rows and columns from the border of `[N, C, H, W]`: the inverse of [pad2d], with the
 * same order of sides. It is two [narrow] operations, so it needs no kernel of its own.
 *
 * @param left columns removed from the left
 * @param right columns removed from the right
 * @param top rows removed from the top
 * @param bottom rows removed from the bottom
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<T, V>.crop2d(left: Int, right: Int, top: Int, bottom: Int): Tensor<T, V> {
    require(shape.rank == 4) { "crop2d needs [N, C, H, W], found $shape" }
    require(left >= 0 && right >= 0 && top >= 0 && bottom >= 0) {
        "crop2d: the amounts must not be negative, found left=$left right=$right top=$top bottom=$bottom"
    }
    val height = shape.dimensions[2] - top - bottom
    val width = shape.dimensions[3] - left - right
    require(height > 0 && width > 0) {
        "crop2d: nothing is left of $shape after left=$left right=$right top=$top bottom=$bottom"
    }
    val rows = if (top == 0 && bottom == 0) this else ctx.ops.narrow(this, 2, top, height)
    return if (left == 0 && right == 0) rows else ctx.ops.narrow(rows, 3, left, width)
}
