package sk.ainet.exec.autograd

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.graph.forTraining
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.plus
import sk.ainet.lang.tensor.sum
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

/**
 * SKEEP-014: the context in scope decides which operations run, and nothing else does. With one
 * tensor from a recording context and one from a plain context, `a + b` and `b + a` are both
 * recorded in the scope of the recording context, and neither is in the scope of the plain one.
 */
class ContextDecidesOperationsTest {
    private val plain = CpuExecutionContext()
    private val recording = plain.forTraining()

    private fun fromRecording(): Tensor<FP32, Float> =
        recording.fromFloatArray<FP32, Float>(Shape(2), FP32::class, floatArrayOf(1f, 2f)).withRequiresGrad()

    private fun fromPlain(): Tensor<FP32, Float> =
        plain.fromFloatArray<FP32, Float>(Shape(2), FP32::class, floatArrayOf(10f, 20f)).withRequiresGrad()

    private fun assertBothGetAGradient(left: Tensor<FP32, Float>, right: Tensor<FP32, Float>) {
        assertContentEquals(floatArrayOf(11f, 22f), context(plain) { left + right }.data.copyToFloatArray())
        val (_, loss) = recording.record { (left + right).sum() }
        recording.backward(targets = listOf(loss), sources = listOf(left, right))
        for (tensor in listOf(left, right)) {
            assertContentEquals(floatArrayOf(1f, 1f), assertNotNull(tensor.grad, "no gradient").data.copyToFloatArray())
        }
    }

    @Test
    fun the_sum_is_recorded_with_the_recorded_tensor_on_the_left() =
        assertBothGetAGradient(fromRecording(), fromPlain())

    @Test
    fun the_sum_is_recorded_with_the_plain_tensor_on_the_left() =
        assertBothGetAGradient(fromPlain(), fromRecording())

    @Test
    fun the_sum_is_recorded_when_the_plain_context_created_both_tensors() =
        assertBothGetAGradient(fromRecording().let { fromPlain() }, fromRecording())

    @Test
    fun nothing_is_recorded_in_the_scope_of_the_plain_context() {
        val a = fromRecording()
        val b = fromRecording()
        val (_, loss) = recording.record { context(plain) { (a + b).sum() } }
        assertContentEquals(floatArrayOf(6f), loss.data.copyToFloatArray())
        runCatching { recording.backward(targets = listOf(loss), sources = listOf(a, b)) }
        assertNull(a.grad?.data?.copyToFloatArray()?.takeIf { it.any { g -> g != 0f } })
    }
}
