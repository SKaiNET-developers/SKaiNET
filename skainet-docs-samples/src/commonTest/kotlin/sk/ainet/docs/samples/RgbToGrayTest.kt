package sk.ainet.docs.samples

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class RgbToGrayTest {
    @Test
    fun sixPixelsMatchTheTutorial() {
        val sample = RgbToGray
        assertEquals(listOf(1, 3, 2, 3), sample.image.shape.dimensions.toList())
        assertContentEquals(
            floatArrayOf(
                255f, 0f, 0f, 255f, 0f, 40f,
                0f, 255f, 0f, 255f, 0f, 100f,
                0f, 0f, 255f, 255f, 0f, 220f
            ),
            sample.image.data.copyToFloatArray()
        )
        assertContentEquals(floatArrayOf(0.2989f, 0.5870f, 0.1140f), sample.coefficients)
        assertEquals(listOf(1, 1, 2, 3), sample.gray.shape.dimensions.toList())
        val actual = sample.gray.data.copyToFloatArray()
        val expected = floatArrayOf(76.219505f, 149.685f, 29.07f, 254.97452f, 0f, 95.736f)
        expected.indices.forEach { assertEquals(expected[it], actual[it], 3e-5f, "Pixel $it") }
        assertEquals(listOf(listOf(76, 150, 29), listOf(255, 0, 96)), sample.rows())
    }
}
