package sk.ainet.io.image

import sk.ainet.context.DefaultDataExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import java.awt.image.BufferedImage
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class ImageInteropTest {
    private val ctx = DefaultDataExecutionContext()

    @Test
    fun roundsRgbValuesBeforePacking() {
        val tensor = ctx.fromFloatArray<FP16, Float>(
            Shape(1, 3, 1, 1), FP16::class, floatArrayOf(76.2f, 149.7f, 29.5f)
        )
        val pixel = argbToPlatformImage(tensor, ctx).getRGB(0, 0)
        assertEquals(150, (pixel ushr 8) and 255)
        assertEquals(30, pixel and 255)
    }

    @Test
    fun grayscaleUsesOneBytePerPixel() {
        val tensor = ctx.fromFloatArray<FP16, Float>(
            Shape(1, 1, 1, 1), FP16::class, floatArrayOf(95.75f)
        )
        val result = argbToPlatformImage(tensor, ctx)
        assertEquals(BufferedImage.TYPE_BYTE_GRAY, result.type)
        assertEquals(1, result.raster.numBands)
        assertEquals(96, result.raster.getSample(0, 0, 0))
        val rgb = platformImageToArgb(result, ctx, FP32::class)
        assertContentEquals(floatArrayOf(96f, 96f, 96f), rgb.data.copyToFloatArray())
    }

    @Test
    fun compositesTransparentRedOverWhite() {
        val image = BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB)
        image.setRGB(0, 0, 0x80ff0000.toInt())
        val tensor = platformImageToArgb(image, ctx)
        assertEquals(255f, tensor.data[0, 0, 0, 0])
        assertEquals(127f, tensor.data[0, 1, 0, 0], 0.001f)
        assertEquals(127f, tensor.data[0, 2, 0, 0], 0.001f)
    }

    @Test
    fun customBackgroundAndIgnoredAlphaPreserveChannelOrder() {
        val image = BufferedImage(2, 1, BufferedImage.TYPE_INT_ARGB)
        image.setRGB(0, 0, 0x00112233)
        image.setRGB(1, 0, 0xffabcdef.toInt())
        val tensor = platformImageToArgb(image, ctx, FP32::class, background = 0xabcdef)
        assertEquals(FP32::class, tensor.dtype)
        assertContentEquals(floatArrayOf(171f, 171f, 205f, 205f, 239f, 239f), tensor.data.copyToFloatArray())
        val raw = platformImageToArgb(image, ctx, FP32::class, background = null)
        assertEquals(0xff112233.toInt(), argbToPlatformImage(raw, ctx).getRGB(0, 0))
        assertEquals(FP16::class, platformImageToArgb(image, ctx).dtype)
    }

    @Test
    fun rejectsInvalidShapeRatherThanDroppingChannelsOrImages() {
        for (shape in listOf(Shape(1, 2, 1, 1), Shape(2, 1, 1, 1), Shape(1, 1, 2))) {
            val tensor = ctx.fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(2))
            assertFailsWith<IllegalArgumentException> { argbToPlatformImage(tensor, ctx) }
        }
    }
}
