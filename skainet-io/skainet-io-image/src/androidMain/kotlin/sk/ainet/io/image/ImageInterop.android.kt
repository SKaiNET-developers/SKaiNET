package sk.ainet.io.image

import android.graphics.Bitmap
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import kotlin.reflect.KClass

public actual typealias PlatformBitmapImage = Bitmap

private fun Bitmap.argbPixels(): IntArray {
    val src = if (config == Bitmap.Config.ARGB_8888) this else checkNotNull(copy(Bitmap.Config.ARGB_8888, false))
    return IntArray(width * height).also { src.getPixels(it, 0, width, 0, 0, width, height) }
}

public actual fun platformImageToArgb(image: PlatformBitmapImage, ctx: ExecutionContext): Tensor<FP16, Float> =
    platformImageToArgb(image, ctx, FP16::class)

public actual fun <T : DType> platformImageToArgb(
    image: PlatformBitmapImage,
    ctx: ExecutionContext,
    dtype: KClass<T>,
    background: Int?
): Tensor<T, Float> {
    val pixels = image.argbPixels()
    return rgbTensor(image.width, image.height, ctx, dtype, background) { pixels[it] }
}

public actual fun <T : DType> argbToPlatformImage(
    image: Tensor<T, Float>,
    ctx: ExecutionContext
): PlatformBitmapImage {
    // ALPHA_8 is a transparency mask. Use opaque equal RGB values for visible gray.
    val pixels = image.opaquePixels()
    return Bitmap.createBitmap(pixels, image.shape[3], image.shape[2], Bitmap.Config.ARGB_8888)
}

public actual fun platformImageToRgbByteArray(image: PlatformBitmapImage): ByteArray {
    val pixels = image.argbPixels()
    return ByteArray(pixels.size * 3) { (pixels[it / 3] ushr (16 - 8 * (it % 3))).toByte() }
}

public actual fun platformImageSize(image: PlatformBitmapImage): Pair<Int, Int> =
    image.width to image.height
