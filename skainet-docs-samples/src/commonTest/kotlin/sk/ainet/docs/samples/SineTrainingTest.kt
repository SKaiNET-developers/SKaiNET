package sk.ainet.docs.samples

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The numbers and claims of the tutorial "Train your first network: the sine curve". */
class SineTrainingTest {
    @Test
    fun theNetworkLearnsTheCurveOnlyWhereItHasExamples() {
        val lesson = SineTraining()
        assertEquals(0.117f, lesson.ask(0.8f), 0.001f)

        val history = lesson.train(epochs = 1000)
        assertEquals(0.58, sqrt(history.first().loss), 0.001)
        assertTrue(sqrt(history.last().loss) < 0.01, "typical error ${sqrt(history.last().loss)}")
        assertEquals(sin(0.8f), lesson.ask(0.8f), 0.01f)

        val worst = (0..100).maxOf { val x = it / 100f * (PI.toFloat() / 2); abs(lesson.ask(x) - sin(x)) }
        assertTrue(worst < 0.05f, "largest error between the examples: $worst")
        assertTrue(lesson.ask(PI.toFloat()) > 0.5f, "the tutorial says the answer for pi is wrong")
    }
}
