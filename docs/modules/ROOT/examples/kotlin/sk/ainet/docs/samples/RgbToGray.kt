package sk.ainet.docs.samples

// tag::imports[]
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.math.roundToInt
// end::imports[]

// tag::image[]
object RgbToGray {
    val context = DirectCpuExecutionContext.create()
    val image = context.fromFloatArray<FP32, Float>(
        Shape(1, 3, 2, 3), FP32::class,
        floatArrayOf(
            255f,   0f,   0f, 255f, 0f,  40f, // red
              0f, 255f,   0f, 255f, 0f, 100f, // green
              0f,   0f, 255f, 255f, 0f, 220f  // blue
        )
    )
// end::image[]

// tag::layer[]
    val coefficients = floatArrayOf(0.2989f, 0.5870f, 0.1140f)
    val model = sequential<FP32, Float>(context) {
        conv2d(outChannels = 1, kernelSize = 1 to 1, bias = false) {
            inChannels = 3
            trainable = false
            weights { fromArray(coefficients) }
        }
    }
// end::layer[]

// tag::run[]
    val gray = model.forward(image, context)

    fun rows() = gray.data.copyToFloatArray()
        .map { it.roundToInt() }
        .chunked(3)
}

fun main() {
    RgbToGray.rows().forEach { println(it) }
}
// end::run[]
