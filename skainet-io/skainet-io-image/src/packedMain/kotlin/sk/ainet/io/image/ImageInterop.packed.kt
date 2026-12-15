package sk.ainet.io.image

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import kotlin.reflect.KClass

public actual class PlatformBitmapImage internal constructor(
    public val width: Int,
    public val height: Int,
    internal val pixels: ByteArray,
    internal val gray: Boolean
) {
    public constructor(width: Int, height: Int, rgba: ByteArray) : this(width, height, rgba.copyOf(), false)

    init {
        require(width > 0 && height > 0 && pixels.size == width * height * (if (gray) 1 else 4))
    }

    /** Keep one byte per gray pixel until an RGBA consumer requests expansion. */
    public val rgba: ByteArray by lazy {
        if (!gray) pixels else ByteArray(pixels.size * 4) { if (it % 4 == 3) -1 else pixels[it / 4] }
    }
}

public actual fun platformImageToArgb(image: PlatformBitmapImage, ctx: ExecutionContext): Tensor<FP16, Float> =
    platformImageToArgb(image, ctx, FP16::class)

public actual fun <T : DType> platformImageToArgb(
    image: PlatformBitmapImage,
    ctx: ExecutionContext,
    dtype: KClass<T>,
    background: Int?
): Tensor<T, Float> = packedRgbaToTensor(
    PackedRgbaImage(image.width, image.height, image.rgba), ctx, dtype, background
)

public actual fun <T : DType> argbToPlatformImage(
    image: Tensor<T, Float>,
    ctx: ExecutionContext
): PlatformBitmapImage {
    val gray = image.imageChannels() == 1
    val bytes = if (gray) tensorToGray8(image) else tensorToPackedRgba(image).rgba
    return PlatformBitmapImage(image.shape[3], image.shape[2], bytes, gray)
}

public actual fun platformImageToRgbByteArray(image: PlatformBitmapImage): ByteArray =
    rgbByteArrayFromPackedRgba(PackedRgbaImage(image.width, image.height, image.rgba))

public actual fun platformImageSize(image: PlatformBitmapImage): Pair<Int, Int> =
    image.width to image.height
