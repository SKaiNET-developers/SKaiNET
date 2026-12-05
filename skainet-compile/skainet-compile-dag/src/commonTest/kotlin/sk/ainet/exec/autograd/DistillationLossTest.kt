package sk.ainet.exec.autograd

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.loss.DistillationLoss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.trace.GraphSink
import sk.ainet.lang.types.FP32

/**
 * [DistillationLoss] and the two operations it is built on, `stopGradient` and `log1p`
 * (#1646, softmax cancellation: Barron et al. 2026, arXiv:2610.31642). The values and gradients
 * against the float64 reference are checked by ground-truth suite TS-022 on the JVM; this test
 * holds the properties on every target.
 */
class DistillationLossTest {

    private fun graphCtx(): DefaultGraphExecutionContext {
        val dataFactory = DenseTensorDataFactory()
        val graph = DefaultComputeGraph()
        return DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
            computeGraph = graph,
            baseSink = GraphSink(graph),
        )
    }

    private fun buf(t: Tensor<*, *>): FloatArray = (t.data as FloatArrayTensorData<*>).buffer

    private class Result(val value: FloatArray, val gradient: FloatArray)

    private fun distill(
        student: FloatArray,
        teacher: FloatArray,
        classes: Int,
        temperature: Float = 1f,
        reduction: Reduction = Reduction.SUM,
    ): Result {
        val c = graphCtx()
        val shape = Shape(student.size / classes, classes)
        val s = c.fromFloatArray<FP32, Float>(shape, FP32::class, student).withRequiresGrad()
        val t = c.fromFloatArray<FP32, Float>(shape, FP32::class, teacher)
        val pair = c.record { DistillationLoss(temperature).forward(s, t, this, reduction) }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(s))
        return Result(buf(pair.second).copyOf(), buf(assertNotNull(s.grad)).copyOf())
    }

    private fun softmax(z: FloatArray, temperature: Double): DoubleArray {
        val e = z.map { exp(it / temperature) }
        return DoubleArray(z.size) { e[it] / e.sum() }
    }

    @Test
    fun equal_logits_have_a_loss_of_zero_and_a_gradient_of_exactly_zero() {
        val z = floatArrayOf(2f, 1f, 0f, -3.5f, 0.25f, 7f)
        val result = distill(z.copyOf(), z.copyOf(), classes = 3)
        assertEquals(0f, result.value.single())
        assertTrue(result.gradient.all { it == 0f }, "gradient ${result.gradient.toList()}")
    }

    @Test
    fun a_student_next_to_the_teacher_gets_the_gradient_of_the_paper() {
        // The worked example of the paper. From two probabilities, q - p is rounding noise here.
        val teacher = floatArrayOf(2f, 1f, 0f)
        val student = floatArrayOf(2f - 1e-7f, 1f + 1e-7f, 0f)
        val gradient = distill(student, teacher, classes = 3).gradient

        // Exact value in doubles, from the float32 inputs: q - p.
        val p = softmax(teacher, 1.0)
        val q = softmax(student, 1.0)
        for (i in 0 until 3) {
            val expected = q[i] - p[i]
            assertTrue(abs(gradient[i] - expected) <= 1e-4 * abs(expected), "gradient[$i]: expected $expected, got ${gradient[i]}")
        }
        assertTrue(abs(gradient.sum()) <= 1e-6f * gradient.maxOf { abs(it) }, "the gradients sum to zero, got ${gradient.sum()}")
    }

    @Test
    fun a_student_far_from_the_teacher_matches_the_definition() {
        val teacher = floatArrayOf(2f, 1f, 0f, -1f, 0.5f, 3f)
        val student = floatArrayOf(0.5f, -1f, 2f, 4f, -2f, 0f)
        for (temperature in listOf(1f, 4f)) {
            val result = distill(student, teacher, classes = 3, temperature = temperature, reduction = Reduction.NONE)
            for (row in 0 until 2) {
                val p = softmax(teacher.copyOfRange(row * 3, row * 3 + 3), temperature.toDouble())
                val q = softmax(student.copyOfRange(row * 3, row * 3 + 3), temperature.toDouble())
                val kl = (0 until 3).sumOf { p[it] * (ln(p[it]) - ln(q[it])) } * temperature * temperature
                assertTrue(abs(result.value[row] - kl) <= 1e-5 * kl, "T=$temperature row $row: value ${result.value[row]} vs $kl")
                for (k in 0 until 3) {
                    val expected = temperature * (q[k] - p[k])
                    assertTrue(
                        abs(result.gradient[row * 3 + k] - expected) <= 1e-5 * abs(expected) + 1e-6,
                        "T=$temperature gradient[$row, $k]: expected $expected, got ${result.gradient[row * 3 + k]}"
                    )
                }
            }
        }
    }

    @Test
    fun the_mean_is_over_the_rows() {
        val teacher = floatArrayOf(2f, 1f, 0f, -1f, 0.5f, 3f)
        val student = floatArrayOf(0.5f, -1f, 2f, 4f, -2f, 0f)
        val rows = distill(student, teacher, classes = 3, reduction = Reduction.NONE).value
        val mean = distill(student, teacher, classes = 3, reduction = Reduction.MEAN).value.single()
        assertTrue(abs(mean - rows.average().toFloat()) <= 1e-6f * mean, "mean $mean vs rows ${rows.toList()}")
    }

    @Test
    fun invalid_arguments_are_rejected() {
        assertFailsWith<IllegalArgumentException> { DistillationLoss(temperature = 0f) }
        val c = graphCtx()
        val s = c.fromFloatArray<FP32, Float>(Shape(1, 3), FP32::class, FloatArray(3))
        val t = c.fromFloatArray<FP32, Float>(Shape(1, 4), FP32::class, FloatArray(4))
        assertFailsWith<IllegalArgumentException> { DistillationLoss().forward(s, t, c, Reduction.MEAN) }
    }

    @Test
    fun stopGradient_cuts_the_gradient_and_keeps_the_value() {
        val c = graphCtx()
        val x = c.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1f, -2f, 3f)).withRequiresGrad()
        // sum(x * stopGradient(x)): the value of sum(x²), the gradient of sum(x * constant).
        val pair = c.record {
            val product = x.ops.multiply(x, x.ops.stopGradient(x))
            product.ops.sum(product, null)
        }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(x))
        assertEquals(14f, buf(pair.second).single())
        assertEquals(listOf(1f, -2f, 3f), buf(assertNotNull(x.grad)).toList(), "x, and not 2x")
    }

    @Test
    fun log1p_has_the_gradient_one_over_one_plus_x() {
        val c = graphCtx()
        val values = floatArrayOf(0f, 1e-8f, 0.5f, 3f, -0.5f)
        val x = c.fromFloatArray<FP32, Float>(Shape(values.size), FP32::class, values).withRequiresGrad()
        val pair = c.record {
            val y = x.ops.log1p(x)
            y.ops.sum(y, null)
        }
        (pair.first as DefaultGradientTape).computeGradients(targets = listOf(pair.second), sources = listOf(x))
        val gradient = buf(assertNotNull(x.grad))
        for (i in values.indices) {
            val expected = 1.0 / (1.0 + values[i])
            assertTrue(abs(gradient[i] - expected) <= 1e-6 * expected, "d log1p(${values[i]}): expected $expected, got ${gradient[i]}")
        }
    }
}
