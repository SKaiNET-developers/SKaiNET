package sk.ainet.apps.grayscale

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import java.awt.image.BufferedImage
import java.io.IOException
import java.nio.file.FileAlreadyExistsException
import java.nio.file.Files
import java.nio.file.Path
import javax.imageio.ImageIO
import kotlin.math.roundToInt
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
        val temp = Files.createTempFile(output.parent, ".grayscale-", ".png")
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

private fun grayscale(source: BufferedImage): BufferedImage {
    val context = DirectCpuExecutionContext.create()
    val model = sequential<FP32, Float>(context) {
        conv2d(outChannels = 1, kernelSize = 1 to 1, bias = false) {
            inChannels = 3
            trainable = false
            weights { fromArray(floatArrayOf(0.2989f, 0.5870f, 0.1140f)) }
        }
    }

    // A 1×1 kernel needs no neighboring rows. Pack each row as NCHW.
    val width = source.width
    val output = BufferedImage(width, source.height, BufferedImage.TYPE_BYTE_GRAY)
    val pixels = IntArray(width)
    val channels = FloatArray(3 * width)
    val shape = Shape(1, 3, 1, width)
    for (y in 0 until source.height) {
        source.getRGB(0, y, width, 1, pixels, 0, width)
        for ((x, pixel) in pixels.withIndex()) {
            channels[x] = ((pixel ushr 16) and 255).toFloat()
            channels[width + x] = ((pixel ushr 8) and 255).toFloat()
            channels[2 * width + x] = (pixel and 255).toFloat()
        }
        val row = context.fromFloatArray<FP32, Float>(shape, FP32::class, channels)
        val gray = model.forward(row, context).data.copyToFloatArray()
        for (x in pixels.indices) {
            // Composite over white before rounding to the final byte.
            val alpha = pixels[x] ushr 24
            val sample = gray[x] * (alpha / 255f) + (255 - alpha)
            output.raster.setSample(x, y, 0, sample.roundToInt().coerceIn(0, 255))
        }
    }
    return output
}
