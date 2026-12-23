package sk.ainet.docs.samples

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.globalAvgPool2d
import sk.ainet.lang.tensor.maxPool1d
import sk.ainet.lang.tensor.relu
import sk.ainet.lang.types.FP32

/** Pooling layers. Used by the how-to page "Choose a pooling layer". */
object PoolingSample {

    /** A small convolutional classifier that ends in global pooling instead of flatten. */
    fun classifier(ctx: ExecutionContext): Module<FP32, Float> {
        // tag::global[]
        val model = sequential<FP32, Float>(ctx) {
            input(intArrayOf(3, 32, 32))
            conv2d(outChannels = 16, kernelSize = 3 to 3)
            activation { it.relu() }
            maxPool2d(kernelSize = 2 to 2)
            conv2d(outChannels = 32, kernelSize = 3 to 3)
            activation { it.relu() }
            globalAvgPool2d()          // [N, 32, 13, 13] -> [N, 32]
            dense(10)                  // 32 inputs, inferred
        }
        // end::global[]
        return model
    }

    /** A small classifier over volumes, such as a scan or a few frames of video. */
    fun volumeClassifier(ctx: ExecutionContext): Module<FP32, Float> {
        // tag::volume[]
        val model = sequential<FP32, Float>(ctx) {
            input(intArrayOf(1, 16, 32, 32))                  // one channel, depth 16, 32 x 32
            conv3d(outChannels = 8, kernelSize = Triple(3, 3, 3))
            activation { it.relu() }
            maxPool3d(kernelSize = Triple(2, 2, 2))           // [N, 8, 14, 30, 30] -> [N, 8, 7, 15, 15]
            globalAvgPool3d()                                 // -> [N, 8]
            dense(2)                                          // 8 inputs, inferred
        }
        // end::volume[]
        return model
    }

    /** The functions on a tensor: the shapes of a pooled feature map and a pooled signal. */
    fun functions(ctx: ExecutionContext): Pair<Shape, Shape> {
        context(ctx) {
            val featureMap: Tensor<FP32, Float> = ctx.fromFloatArray(Shape(2, 4, 3, 3), FP32::class, FloatArray(72) { it.toFloat() })
            val signal: Tensor<FP32, Float> = ctx.fromFloatArray(Shape(2, 4, 8), FP32::class, FloatArray(64) { it.toFloat() })
            // tag::functions[]
            val perChannel = featureMap.globalAvgPool2d()          // [N, C]
            val halved = signal.maxPool1d(kernelSize = 2)          // [N, C, L / 2]
            // end::functions[]
            return perChannel.shape to halved.shape
        }
    }
}
