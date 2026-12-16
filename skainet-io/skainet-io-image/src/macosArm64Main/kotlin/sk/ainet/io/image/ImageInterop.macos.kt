@file:OptIn(ExperimentalForeignApi::class)

package sk.ainet.io.image

import kotlinx.cinterop.*
import platform.AppKit.NSImage
import platform.CoreFoundation.CFDataCreate
import platform.CoreFoundation.CFRelease
import platform.CoreFoundation.kCFAllocatorDefault
import platform.CoreGraphics.*
import platform.CoreGraphics.CGColorRenderingIntent
import platform.CoreGraphics.CGImageAlphaInfo
import platform.CoreGraphics.CGSizeMake
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import kotlin.reflect.KClass

public actual typealias PlatformBitmapImage = NSImage

public actual fun platformImageToArgb(image: PlatformBitmapImage, ctx: ExecutionContext): Tensor<FP16, Float> =
    platformImageToArgb(image, ctx, FP16::class)

public actual fun <T : DType> platformImageToArgb(
    image: PlatformBitmapImage,
    ctx: ExecutionContext,
    dtype: KClass<T>,
    background: Int?
): Tensor<T, Float> {
    val (w, h) = platformImageSize(image)
    val packed = PackedRgbaImage(w, h, drawImageIntoRgbaBuffer(image, w, h))
    return packedRgbaToTensor(packed, ctx, dtype, background, premultiplied = true)
}

public actual fun <T : DType> argbToPlatformImage(
    image: Tensor<T, Float>,
    ctx: ExecutionContext
): PlatformBitmapImage {
    val gray = image.imageChannels() == 1
    val width = image.shape[3]
    val height = image.shape[2]
    val bytes = if (gray) tensorToGray8(image) else tensorToPackedRgba(image).rgba
    val cgImage = createCgImage(bytes, width, height, gray)
    return try {
        NSImage(cGImage = cgImage, size = CGSizeMake(width.toDouble(), height.toDouble()))
    } finally {
        CGImageRelease(cgImage)
    }
}

public actual fun platformImageToRgbByteArray(image: PlatformBitmapImage): ByteArray {
    val (w, h) = platformImageSize(image)
    val rgba = drawImageIntoRgbaBuffer(image, w, h)
    val out = ByteArray(w * h * 3)
    var i = 0
    var p = 0
    while (p < rgba.size) {
        out[i++] = rgba[p]     // R
        out[i++] = rgba[p + 1] // G
        out[i++] = rgba[p + 2] // B
        p += 4 // skip A
    }
    return out
}

public actual fun platformImageSize(image: PlatformBitmapImage): Pair<Int, Int> {
    val cg = image.CGImageForProposedRect(null, null, null)
    return if (cg != null) {
        CGImageGetWidth(cg).toInt() to CGImageGetHeight(cg).toInt()
    } else {
        // Fallback to point size if no CGImage representation (values in points)
        val sz = image.size
        val w = sz.useContents { width }
        val h = sz.useContents { height }
        w.toInt() to h.toInt()
    }
}

// Helpers
private fun drawImageIntoRgbaBuffer(image: NSImage, width: Int, height: Int): ByteArray = memScoped {
    val cg = image.CGImageForProposedRect(null, null, null)
        ?: error("NSImage has no CGImage representation")

    val colorSpace = CGColorSpaceCreateDeviceRGB()
        ?: error("Failed to create RGB color space")
    defer { CGColorSpaceRelease(colorSpace) }
    val bytesPerRow = width * 4
    val bitmapInfo: UInt = CGImageAlphaInfo.kCGImageAlphaPremultipliedLast.value

    val buffer = ByteArray(width * height * 4)
    buffer.usePinned { pinned ->
        val ctx = CGBitmapContextCreate(
            pinned.addressOf(0),
            width.convert(),
            height.convert(),
            8.convert(),
            bytesPerRow.convert(),
            colorSpace,
            bitmapInfo
        ) ?: error("Failed to create bitmap context")

        try {
            CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, width.toDouble(), height.toDouble()), cg)
        } finally {
            CGContextRelease(ctx)
        }
    }
    buffer
}

private fun createCgImage(bytes: ByteArray, width: Int, height: Int, gray: Boolean): CGImageRef = memScoped {
    val colorSpace = (if (gray) CGColorSpaceCreateDeviceGray() else CGColorSpaceCreateDeviceRGB())
        ?: error("Failed to create RGB color space")
    defer { CGColorSpaceRelease(colorSpace) }
    val bytesPerRow = width * (if (gray) 1 else 4)

    val provider = bytes.usePinned { pinned ->
        val cfData = CFDataCreate(
            kCFAllocatorDefault,
            pinned.addressOf(0).reinterpret(),
            bytes.size.convert()
        ) ?: error("Failed to create CFData")
        defer { CFRelease(cfData) }
        CGDataProviderCreateWithCFData(cfData)
            ?: error("Failed to create CGDataProvider")
    }

    defer { CGDataProviderRelease(provider) }
    val bitmapInfo: UInt = if (gray) 0u else CGImageAlphaInfo.kCGImageAlphaPremultipliedLast.value

    CGImageCreate(
        width.convert(),
        height.convert(),
        8.convert(),
        (if (gray) 8 else 32).convert(),
        bytesPerRow.convert(),
        colorSpace,
        bitmapInfo,
        provider,
        null,
        true,
        CGColorRenderingIntent.kCGRenderingIntentDefault
    ) ?: error("Failed to create CGImage")
}
