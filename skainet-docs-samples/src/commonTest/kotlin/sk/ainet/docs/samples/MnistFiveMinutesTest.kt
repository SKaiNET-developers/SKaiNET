package sk.ainet.docs.samples

import sk.ainet.data.mnist.MNISTDataset
import sk.ainet.data.mnist.MNISTImage
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Runs the code of the tutorial "Train MNIST in five minutes" without the download: on images in the MNIST format
 * that are made here. Each class has a bright 6 x 6 block at its own place, with noise over the whole image.
 */
class MnistFiveMinutesTest {

    private fun digits(count: Int, seed: Int): MNISTDataset {
        val random = Random(seed)
        return MNISTDataset(List(count) { i ->
            val label = i % 10
            val pixels = ByteArray(784) { random.nextInt(40).toByte() }
            val top = 2 + (label / 5) * 12
            val left = 1 + (label % 5) * 5
            for (row in top until top + 6) for (col in left until left + 6) pixels[row * 28 + col] = (200 + random.nextInt(55)).toByte()
            MNISTImage(pixels, label.toByte())
        })
    }

    @Test
    fun the_network_of_the_tutorial_learns_ten_classes() {
        val trainSet = digits(600, seed = 1)
        val testSet = digits(200, seed = 2)

        val model = MnistFiveMinutes.train(trainSet, testSet, epochCount = 3)

        val accuracy = MnistFiveMinutes.accuracyOn(model, testSet)
        assertTrue(accuracy > 0.95, "test accuracy $accuracy")
        for (i in 0 until 10) assertEquals(i, MnistFiveMinutes.predict(model, testSet, i), "image $i")
    }

    @Test
    fun a_batch_has_pixels_from_0_to_1_and_class_numbers() {
        with(MnistFiveMinutes) {
            val (x, y) = digits(10, seed = 3).toBatches(cpu, batchSize = 4).first()
            assertEquals(listOf(4, 784), x.shape.dimensions.toList())
            assertEquals(listOf(4), y.shape.dimensions.toList())
            val values = x.data.copyToFloatArray()
            assertTrue(values.all { it in 0f..1f })
            assertTrue(values.any { it > 0.75f }, "a byte above 127 must not become negative")
        }
    }
}
