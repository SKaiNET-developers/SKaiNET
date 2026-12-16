package sk.ainet.apps.grayscale

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.io.image.argbToPlatformImage
import sk.ainet.io.image.platformImageToArgb
import sk.ainet.lang.model.compute.Rgb2GrayScale
import sk.ainet.lang.types.FP32
import java.awt.image.BufferedImage
import java.io.IOException
import java.nio.file.FileAlreadyExistsException
import java.nio.file.Files
import java.nio.file.Path
import javax.imageio.ImageIO
import java.nio.file.attribute.PosixFilePermissions
import kotlin.system.exitProcess

private const val USAGE = """Usage: skainet-grayscale-cli INPUT OUTPUT.png
       skainet-grayscale-cli --input INPUT --output OUTPUT.png"""

public fun main(args: Array<String>) {
    exitProcess(runCli(args))
}

internal fun runCli(args: Array<String>): Int {
    if (args.singleOrNull() in listOf("-h", "--help")) {
        println(USAGE)
        return 0
    }
    try {
        val (input, output) = paths(args)
        require(output.toString().endsWith(".png", ignoreCase = true)) { "Output must end in .png" }
        if (Files.exists(output)) throw FileAlreadyExistsException(output.toString())
        val source = ImageIO.read(input.toFile()) ?: throw IOException("Cannot decode $input")
        val gray = grayscale(source)
        // Encode next to the destination so a failed write leaves no partial output.
        val temp = temporaryOutput(output.parent)
        try {
            if (!ImageIO.write(gray, "png", temp.toFile())) throw IOException("No PNG writer available")
            Files.move(temp, output)
        } finally {
            Files.deleteIfExists(temp)
        }
        return 0
    } catch (e: IllegalArgumentException) {
        System.err.println(e.message)
        return 2
    } catch (e: FileAlreadyExistsException) {
        System.err.println("Output already exists: ${e.file}")
        return 1
    } catch (e: IOException) {
        System.err.println("Conversion failed: ${e.message}")
        return 1
    }
}

private fun paths(args: Array<String>): Pair<Path, Path> {
    if (args.size == 2 && args.none { it.startsWith("-") }) {
        return Path.of(args[0]) to Path.of(args[1]).toAbsolutePath()
    }
    require(args.size == 4) { USAGE }
    val options = args.toList().chunked(2).associate { (flag, value) ->
        val key = when (flag) {
            "-i", "--input" -> "input"
            "-o", "--output" -> "output"
            else -> throw IllegalArgumentException(USAGE)
        }
        key to value
    }
    require(options.size == 2) { USAGE }
    return Path.of(options.getValue("input")) to Path.of(options.getValue("output")).toAbsolutePath()
}

private fun temporaryOutput(directory: Path): Path {
    // Request ordinary file permissions at creation so the process umask applies.
    if (Files.getFileStore(directory).supportsFileAttributeView("posix")) {
        val mode = PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rw-rw-rw-"))
        return Files.createTempFile(directory, ".grayscale-", ".png", mode)
    }
    return Files.createTempFile(directory, ".grayscale-", ".png")
}

private fun grayscale(source: BufferedImage): BufferedImage {
    val context = DirectCpuExecutionContext.create()
    val model = Rgb2GrayScale().create(context)
    // A 1×1 filter has no neighboring rows. Bound tensor memory even for large photos.
    val output = BufferedImage(source.width, source.height, BufferedImage.TYPE_BYTE_GRAY)
    for (y in 0 until source.height) {
        val row = source.getSubimage(0, y, source.width, 1)
        val input = platformImageToArgb(row, context, FP32::class)
        val gray = argbToPlatformImage(model.forward(input, context), context)
        output.raster.setRect(0, y, gray.raster)
    }
    return output
}
