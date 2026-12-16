package sk.ainet.lang.nn.normalization

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals

class BatchNormalizationImagesTest {

    @Test
    fun images_can_be_evaluated_after_more_than_one_training_batch() {
        val train = DirectCpuExecutionContext(phase = Phase.TRAIN)
        val layer = BatchNormalization<FP32, Float>(numFeatures = 2, affine = false, name = "bn")
        val x = train.fromFloatArray<FP32, Float>(Shape(2, 2, 2, 2), FP32::class, FloatArray(16) { it * 0.5f })
        repeat(3) { layer.forward(x, train) }
        val y = layer.forward(x, DirectCpuExecutionContext(phase = Phase.EVAL))
        assertEquals(x.shape, y.shape)
    }
}
