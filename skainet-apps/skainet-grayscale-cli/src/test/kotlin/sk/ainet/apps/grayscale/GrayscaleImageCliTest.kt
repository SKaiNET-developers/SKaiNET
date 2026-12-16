package sk.ainet.apps.grayscale

import java.awt.Color
import java.awt.image.BufferedImage
import java.io.File
import java.nio.file.Files
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class GrayscaleImageCliTest {
    private fun withFiles(test: (File, File) -> Unit) {
        val dir = Files.createTempDirectory("gray-test").toFile()
        try {
            test(File(dir, "input photo.png"), File(dir, "output.png"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun tutorialPixelsAndTransparency() = withFiles { input, output ->
        val image = BufferedImage(3, 3, BufferedImage.TYPE_INT_ARGB)
        val pixels = listOf(
            Color.RED, Color.GREEN, Color.BLUE,
            Color.WHITE, Color.BLACK, Color(40, 100, 220),
            Color(255, 0, 0, 0), Color(255, 0, 0, 128), Color(255, 3, 171)
        )
        pixels.forEachIndexed { i, color -> image.setRGB(i % 3, i / 3, color.rgb) }
        assertTrue(ImageIO.write(image, "png", input))
        assertEquals(0, runCli(arrayOf(input.path, output.path)))
        val gray = ImageIO.read(output)
        assertEquals(3, gray.width)
        assertEquals(3, gray.height)
        assertEquals(1, gray.raster.numBands)
        assertEquals(8, gray.colorModel.pixelSize)
        assertContentEquals(
            intArrayOf(76, 150, 29, 255, 0, 96, 255, 165, 97),
            gray.raster.getSamples(0, 0, 3, 3, 0, null as IntArray?)
        )
    }

    @Test
    fun convertsJpegAndProtectsExistingOutput() = withFiles { input, output ->
        val jpeg = File(input.parentFile, "photo.jpg")
        assertTrue(ImageIO.write(BufferedImage(1, 2, BufferedImage.TYPE_INT_RGB), "jpeg", jpeg))
        assertEquals(0, runCli(arrayOf("--output", output.path, "--input", jpeg.path)))
        val result = ImageIO.read(output)
        assertEquals(1, result.width)
        assertEquals(2, result.height)
        output.writeText("keep me")
        assertEquals(1, runCli(arrayOf("-i", jpeg.path, "-o", output.path)))
        assertEquals("keep me", output.readText())
    }

    @Test
    fun compositesBeforeApplyingTheModel() = withFiles { input, output ->
        // With coefficients summing to 0.9999, compositing after inference would give 129.
        val image = BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB)
        image.setRGB(0, 0, Color(10, 0, 0, 128).rgb)
        assertTrue(ImageIO.write(image, "png", input))
        assertEquals(0, runCli(arrayOf(input.path, output.path)))
        assertEquals(128, ImageIO.read(output).raster.getSample(0, 0, 0))
    }

    @Test
    fun outputHonorsProcessUmask() = withFiles { input, output ->
        if (Files.getFileStore(input.parentFile.toPath()).supportsFileAttributeView("posix")) {
            val ordinary = Files.createFile(input.parentFile.toPath().resolve("ordinary"))
            assertTrue(ImageIO.write(BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB), "png", input))
            assertEquals(0, runCli(arrayOf(input.path, output.path)))
            assertEquals(Files.getPosixFilePermissions(ordinary), Files.getPosixFilePermissions(output.toPath()))
        }
    }

    @Test
    fun rejectsInvalidArgumentsAndUnreadableImages() = withFiles { input, output ->
        assertEquals(0, runCli(arrayOf("--help")))
        assertEquals(2, runCli(emptyArray()))
        assertEquals(2, runCli(arrayOf("--batch", output.path)))
        assertEquals(2, runCli(arrayOf(input.path, "out.jpg")))
        assertEquals(1, runCli(arrayOf(input.path, output.path)))
        input.writeText("invalid")
        assertEquals(1, runCli(arrayOf(input.path, output.path)))
        assertFalse(output.exists())
    }
}
