@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package sk.ainet.io.image

import platform.CoreGraphics.CGImageGetBitsPerPixel
import sk.ainet.context.DefaultDataExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals

class MacImageTest {
    @Test
    fun grayImageHasEightBitsPerPixel() {
        val ctx = DefaultDataExecutionContext()
        val tensor = ctx.fromFloatArray<FP32, Float>(Shape(1, 1, 1, 2), FP32::class, floatArrayOf(10f, 90f))
        val image = argbToPlatformImage(tensor, ctx)
        val cg = checkNotNull(image.CGImageForProposedRect(null, null, null))
        assertEquals(8, CGImageGetBitsPerPixel(cg).toInt())
        assertEquals(2 to 1, platformImageSize(image))
    }
}
