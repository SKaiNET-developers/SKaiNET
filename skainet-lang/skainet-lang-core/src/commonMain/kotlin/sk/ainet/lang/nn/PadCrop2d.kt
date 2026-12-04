package sk.ainet.lang.nn

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.crop2d
import sk.ainet.lang.tensor.pad2d
import sk.ainet.lang.types.DType

/**
 * Adds a border of zeros to the two spatial dimensions of `[N, C, H, W]`.
 *
 * A convolution pads both sides of a dimension by the same amount. This layer pads each side
 * on its own, for example to keep the size with an even kernel or a stride of 2.
 *
 * @param left zeros added to the left
 * @param right zeros added to the right
 * @param top zeros added to the top
 * @param bottom zeros added to the bottom
 * @param name Name of the module
 */
public class ZeroPadding2d<T : DType, V>(
    public val left: Int,
    public val right: Int,
    public val top: Int,
    public val bottom: Int,
    override val name: String = "ZeroPadding2d",
) : Module<T, V>() {

    /** The same amount on every side. */
    public constructor(padding: Int, name: String = "ZeroPadding2d") : this(padding, padding, padding, padding, name)

    init {
        require(left >= 0 && right >= 0 && top >= 0 && bottom >= 0) { "padding must be non-negative" }
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.pad2d(left, right, top, bottom)
        }
}

/**
 * Removes rows and columns from the border of `[N, C, H, W]`.
 *
 * @param left columns removed from the left
 * @param right columns removed from the right
 * @param top rows removed from the top
 * @param bottom rows removed from the bottom
 * @param name Name of the module
 */
public class Cropping2d<T : DType, V>(
    public val left: Int,
    public val right: Int,
    public val top: Int,
    public val bottom: Int,
    override val name: String = "Cropping2d",
) : Module<T, V>() {

    /** The same amount on every side. */
    public constructor(cropping: Int, name: String = "Cropping2d") : this(cropping, cropping, cropping, cropping, name)

    init {
        require(left >= 0 && right >= 0 && top >= 0 && bottom >= 0) { "cropping must be non-negative" }
    }

    override val modules: List<Module<T, V>>
        get() = emptyList()

    override fun forward(input: Tensor<T, V>, ctx: ExecutionContext): Tensor<T, V> =
        sk.ainet.lang.nn.hooks.withForwardHooks(ctx, this, input) {
            input.crop2d(left, right, top, bottom)
        }
}
