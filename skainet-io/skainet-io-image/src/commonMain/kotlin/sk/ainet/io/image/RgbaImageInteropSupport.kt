package sk.ainet.io.image

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import kotlin.math.roundToInt
import kotlin.reflect.KClass

internal data class PackedRgbaImage(
    val width: Int,
    val height: Int,
    val rgba: ByteArray
) {
    init {
        require(width > 0) { "Width must be positive: $width" }
        require(height > 0) { "Height must be positive: $height" }
        require(rgba.size == width * height * 4) {
            "RGBA buffer must contain width * height * 4 bytes, got ${rgba.size} for ${width}x$height"
        }
    }
}

internal inline fun <T : DType> rgbTensor(
    width: Int, height: Int, ctx: ExecutionContext, dtype: KClass<T>, background: Int?,
    premultiplied: Boolean = false,
    pixel: (Int) -> Int
): Tensor<T, Float> {
    val size = width * height
    val values = FloatArray(size * 3)
    for (i in 0 until size) {
        val argb = pixel(i)
        val alpha = argb ushr 24
        for (c in 0..2) {
            val shift = 16 - 8 * c
            val color = (argb ushr shift) and 255
            val bg = ((background ?: 0) ushr shift) and 255
            values[c * size + i] = when {
                alpha == 255 -> color.toFloat()
                background == null && premultiplied && alpha > 0 -> (color * 255f / alpha).coerceAtMost(255f)
                background == null -> color.toFloat()
                premultiplied -> color + bg * (255 - alpha) / 255f
                else -> (color * alpha + bg * (255 - alpha)) / 255f
            }
        }
    }
    return ctx.fromFloatArray(Shape(1, 3, height, width), dtype, values)
}

internal fun <T : DType> packedRgbaToTensor(
    image: PackedRgbaImage, ctx: ExecutionContext, dtype: KClass<T>, background: Int?,
    premultiplied: Boolean = false
): Tensor<T, Float> = rgbTensor(image.width, image.height, ctx, dtype, background, premultiplied) { i ->
    val offset = i * 4
    val alpha = image.rgba[offset + 3].toInt() and 255
    var argb = alpha shl 24
    for (c in 0..2) {
        val color = image.rgba[offset + c].toInt() and 255
        argb = argb or (color shl (16 - 8 * c))
    }
    argb
}

internal fun Tensor<*, Float>.imageChannels(): Int {
    val dims = shape.dimensions
    require(dims.size == 4 && dims[0] == 1 && (dims[1] == 1 || dims[1] == 3) && dims[2] > 0 && dims[3] > 0) {
        "Expected an image of shape (1, 1 or 3, height, width), got $shape"
    }
    return dims[1]
}

internal fun Float.pixelByte(): Int = coerceIn(0f, 255f).roundToInt()

internal fun Tensor<*, Float>.opaquePixels(): IntArray {
    val channels = imageChannels()
    val width = shape[3]
    return IntArray(width * shape[2]) { i ->
        val y = i / width
        val x = i % width
        val r = data[0, 0, y, x].pixelByte()
        val g = if (channels == 1) r else data[0, 1, y, x].pixelByte()
        val b = if (channels == 1) r else data[0, 2, y, x].pixelByte()
        (255 shl 24) or (r shl 16) or (g shl 8) or b
    }
}

internal fun tensorToPackedRgba(image: Tensor<*, Float>): PackedRgbaImage {
    val pixels = image.opaquePixels()
    val bytes = ByteArray(pixels.size * 4)
    for ((i, pixel) in pixels.withIndex()) {
        bytes[i * 4] = (pixel ushr 16).toByte()
        bytes[i * 4 + 1] = (pixel ushr 8).toByte()
        bytes[i * 4 + 2] = pixel.toByte()
        bytes[i * 4 + 3] = -1
    }
    return PackedRgbaImage(image.shape[3], image.shape[2], bytes)
}

internal fun rgbByteArrayFromPackedRgba(image: PackedRgbaImage): ByteArray {
    val rgb = ByteArray(image.width * image.height * 3)
    var src = 0
    var dst = 0
    while (src < image.rgba.size) {
        rgb[dst++] = image.rgba[src]
        rgb[dst++] = image.rgba[src + 1]
        rgb[dst++] = image.rgba[src + 2]
        src += 4
    }
    return rgb
}
