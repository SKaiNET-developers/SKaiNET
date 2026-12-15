package sk.ainet.io.image

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import kotlin.reflect.KClass

public expect class PlatformBitmapImage

/** FP16 convenience overload. Composites transparent pixels over white. */
public expect fun platformImageToArgb(image: PlatformBitmapImage, ctx: ExecutionContext): Tensor<FP16, Float>

/**
 * Reads RGB samples in [0, 255] as a (1, 3, height, width) tensor.
 * [dtype] must be supported by ExecutionContext.fromFloatArray (FP16, BF16 or FP32).
 * [background] is 0xRRGGBB (white by default). Pass null to discard alpha.
 * Blending retains fractional samples until tensor storage.
 */
public expect fun <T : DType> platformImageToArgb(
    image: PlatformBitmapImage,
    ctx: ExecutionContext,
    dtype: KClass<T>,
    background: Int? = 0xFFFFFF
): Tensor<T, Float>

/**
 * Rounds and clamps a single NCHW image to bytes. One channel produces
 * grayscale, three produce opaque RGB. Android represents visible gray as RGB.
 * Use [tensorToGray8] for a single byte per pixel on every platform.
 */
public expect fun <T : DType> argbToPlatformImage(
    image: Tensor<T, Float>,
    ctx: ExecutionContext
): PlatformBitmapImage

/**
 * Converts a (1, 1, height, width) tensor to row-major unsigned gray samples
 * stored in bytes. Use this when the platform bitmap lacks an 8-bit gray format.
 */
public fun <T : DType> tensorToGray8(image: Tensor<T, Float>): ByteArray {
    require(image.imageChannels() == 1) { "Expected a single grayscale channel" }
    val width = image.shape[3]
    return ByteArray(width * image.shape[2]) { i ->
        image.data[0, 0, i / width, i % width].pixelByte().toByte()
    }
}

// RGB bytes in row-major order, 3 bytes per pixel
public expect fun platformImageToRgbByteArray(image: PlatformBitmapImage): ByteArray

// Returns width to Pair.first and height to Pair.second
public expect fun platformImageSize(image: PlatformBitmapImage): Pair<Int, Int>
