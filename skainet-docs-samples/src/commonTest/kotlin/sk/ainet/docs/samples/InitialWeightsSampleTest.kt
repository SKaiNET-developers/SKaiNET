package sk.ainet.docs.samples

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class InitialWeightsSampleTest {
    private fun weights(model: sk.ainet.lang.nn.Module<sk.ainet.lang.types.FP32, Float>) = InitialWeights.firstWeights(model)

    @Test
    fun aModelWithoutWeightsDoesNotStartAtZero() {
        assertTrue(weights(InitialWeights.default()).any { it != 0f })
    }

    @Test
    fun aSeedGivesTheSameWeightsAgain() {
        assertContentEquals(weights(InitialWeights.seeded()), weights(InitialWeights.seeded()))
        assertFalse(weights(InitialWeights.default()).contentEquals(weights(InitialWeights.default())))
    }

    @Test
    fun aSeededContextGivesTheSameModelsInTheSameOrder() {
        val (first, second) = InitialWeights.seededContext().map { weights(it) }
        val (firstAgain, secondAgain) = InitialWeights.seededContext().map { weights(it) }
        assertContentEquals(first, firstAgain)
        assertContentEquals(second, secondAgain)
        assertFalse(first.contentEquals(second))
    }

    @Test
    fun namedInitializersBuild() {
        assertTrue(weights(InitialWeights.named()).any { it != 0f })
    }

    @Test
    fun aModelWithDefaultWeightsLearns() {
        val (first, last) = InitialWeights.trainWithDefaults(epochs = 300)
        assertTrue(last < first / 20, "loss went from $first to $last")
        // The training context is seeded, so a second run is the same run.
        assertTrue(InitialWeights.trainWithDefaults(epochs = 300) == (first to last))
    }
}
