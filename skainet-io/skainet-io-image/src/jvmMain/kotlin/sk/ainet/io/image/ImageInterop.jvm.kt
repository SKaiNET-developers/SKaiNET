package sk.ainet.io.image

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import java.awt.image.BufferedImage
import kotlin.reflect.KClass

public actual typealias PlatformBitmapImage = BufferedImage

public actual fun platformImageToArgb(image: PlatformBitmapImage, ctx: ExecutionContext): Tensor<FP16, Float> =
    platformImageToArgb(image, ctx, FP16::class)

public actual fun <T : DType> platformImageToArgb(
    image: PlatformBitmapImage,
    ctx: ExecutionContext,
    dtype: KClass<T>,
    background: Int?
): Tensor<T, Float> {
    if (image.type == BufferedImage.TYPE_BYTE_GRAY) {
        // Preserve the actual gray samples on a round trip, without sRGB gamma conversion.
        val samples = image.raster.getDataElements(0, 0, image.width, image.height, null) as ByteArray
        return rgbTensor(image.width, image.height, ctx, dtype, background) {
            (255 shl 24) or ((samples[it].toInt() and 255) * 0x010101)
        }
    }
    val pixels = image.getRGB(0, 0, image.width, image.height, null, 0, image.width)
    return rgbTensor(image.width, image.height, ctx, dtype, background) { pixels[it] }
}

public actual fun <T : DType> argbToPlatformImage(
    image: Tensor<T, Float>,
    ctx: ExecutionContext
): PlatformBitmapImage {
    val channels = image.imageChannels()
    val height = image.shape[2]
    val width = image.shape[3]
    if (channels == 1) {
        // setRGB would apply a color-space conversion to these already-gray samples.
        return BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY).apply {
            raster.setDataElements(0, 0, width, height, tensorToGray8(image))
        }
    }
    return BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB).apply {
        setRGB(0, 0, width, height, image.opaquePixels(), 0, width)
    }
}

public actual fun platformImageToRgbByteArray(image: PlatformBitmapImage): ByteArray {
    val w = image.width
    val h = image.height
    val argb = IntArray(w * h)
    image.getRGB(0, 0, w, h, argb, 0, w)
    val out = ByteArray(w * h * 3)
    var o = 0
    for (p in argb) {
        out[o++] = ((p shr 16) and 0xFF).toByte()
        out[o++] = ((p shr 8) and 0xFF).toByte()
        out[o++] = (p and 0xFF).toByte()
    }
    return out
}

public actual fun platformImageSize(image: PlatformBitmapImage): Pair<Int, Int> =
    image.width to image.height
