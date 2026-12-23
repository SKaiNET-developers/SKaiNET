package sk.ainet.exec.optim

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.withPhase
import sk.ainet.context.Phase
import sk.ainet.lang.nn.optim.AdaGradOptimizer
import sk.ainet.lang.nn.optim.FtrlOptimizer
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The FTRL-Proximal update rule. PyTorch has no FTRL, so there is no ground-truth suite for it: the
 * rule is held to AdaGrad, which it equals without its extra terms, and to the formula of the paper
 * computed here in `Double`.
 */
class FtrlOptimizerTest {
    private val ctx = CpuExecutionContext().withPhase(Phase.TRAIN)

    /** For a weight after a few FP32 steps against the same steps in `Double`. */
    private val tolerance = 1e-4f

    private fun weight(v: Float): ModuleParameter.WeightParameter<FP32, Float> {
        val t = ctx.full<FP32, Float>(Shape(1, 1), FP32::class, v).withRequiresGrad(true)
        @Suppress("UNCHECKED_CAST")
        return ModuleParameter.WeightParameter("w", t as Tensor<FP32, Float>, true)
    }

    @Suppress("UNCHECKED_CAST")
    private fun setGrad(w: ModuleParameter.WeightParameter<FP32, Float>, g: Double) {
        w.value.accumulateGrad(ctx.full<FP32, Float>(Shape(1, 1), FP32::class, g) as Tensor<FP32, Float>, ctx.ops)
    }

    /** The weight after every step from [start] with [gradients]. */
    private fun run(opt: Optimizer, start: Float, gradients: List<Double>): List<Float> {
        val w = weight(start)
        opt.addParameter(w)
        return gradients.map { g ->
            opt.zeroGrad()
            setGrad(w, g)
            opt.step(ctx)
            w.value.data[0, 0]
        }
    }

    private val gradients = listOf(2.0, -1.5, 0.5, 3.0, -0.25)

    @Test
    fun without_its_extra_terms_it_takes_the_steps_of_adagrad() {
        val ftrl = run(FtrlOptimizer(lr = 0.1, initialAccumulatorValue = 0.0), 10f, gradients)
        val adagrad = run(AdaGradOptimizer(lr = 0.1, epsilon = 0.0), 10f, gradients)
        for (i in gradients.indices) assertEquals(adagrad[i], ftrl[i], tolerance, "step ${i + 1}")
    }

    /** The rule of the paper for one weight, in `Double`. */
    private fun reference(
        start: Double, lr: Double, initial: Double, l1: Double, l2: Double, beta: Double, gradients: List<Double>,
    ): List<Double> {
        var w = start
        var n = initial
        var z = 0.0
        return gradients.map { g ->
            val after = n + g * g
            z += g - (sqrt(after) - sqrt(n)) / lr * w
            n = after
            w = if (abs(z) <= l1) 0.0 else -(z - (if (z > 0) l1 else -l1)) / ((beta + sqrt(n)) / lr + 2 * l2)
            w
        }
    }

    @Test
    fun it_follows_the_rule_of_the_paper_with_every_term() {
        val expected = reference(start = 1.0, lr = 0.05, initial = 0.1, l1 = 0.01, l2 = 0.1, beta = 0.5, gradients)
        val actual = run(FtrlOptimizer(lr = 0.05, initialAccumulatorValue = 0.1, l1 = 0.01, l2 = 0.1, beta = 0.5), 1f, gradients)
        for (i in gradients.indices) assertEquals(expected[i].toFloat(), actual[i], tolerance, "step ${i + 1}")
    }

    @Test
    fun another_power_changes_how_fast_the_learning_rate_falls() {
        // n^(-p) with p = -0.25 in place of the square root.
        var w = 1.0
        var n = 0.1
        var z = 0.0
        val expected = gradients.map { g ->
            val after = n + g * g
            z += g - (sqrt(sqrt(after)) - sqrt(sqrt(n))) / 0.05 * w
            n = after
            w = -z / (sqrt(sqrt(n)) / 0.05)
            w
        }
        val actual = run(FtrlOptimizer(lr = 0.05, learningRatePower = -0.25), 1f, gradients)
        for (i in gradients.indices) assertEquals(expected[i].toFloat(), actual[i], tolerance, "step ${i + 1}")
    }

    @Test
    fun the_l1_term_sets_a_weight_to_exactly_zero() {
        val after = run(FtrlOptimizer(lr = 0.1, l1 = 1000.0), 0.5f, listOf(0.3, -0.2, 0.1))
        assertEquals(listOf(0f, 0f, 0f), after)
    }

    @Test
    fun the_l2_term_makes_the_weight_smaller() {
        val plain = run(FtrlOptimizer(lr = 0.1), 1f, gradients).last()
        val penalized = run(FtrlOptimizer(lr = 0.1, l2 = 1.0), 1f, gradients).last()
        assertTrue(abs(penalized) < abs(plain), "expected |$penalized| < |$plain|")
    }

    @Test
    fun a_zero_gradient_on_an_empty_accumulator_gives_zero_and_not_nan() {
        val after = run(FtrlOptimizer(lr = 0.1, initialAccumulatorValue = 0.0), 3f, listOf(0.0, 0.0))
        assertEquals(listOf(0f, 0f), after)
    }

    @Test
    fun reset_forgets_the_accumulated_values() {
        val opt = FtrlOptimizer(lr = 0.1)
        val w = weight(1f)
        opt.addParameter(w)
        setGrad(w, 2.0); opt.step(ctx)
        val first = w.value.data[0, 0]
        opt.reset()
        val fresh = FtrlOptimizer(lr = 0.1)
        val other = weight(first)
        fresh.addParameter(other)
        opt.zeroGrad(); setGrad(w, 2.0); opt.step(ctx)
        setGrad(other, 2.0); fresh.step(ctx)
        assertEquals(other.value.data[0, 0], w.value.data[0, 0], tolerance)
    }

    @Test
    fun it_refuses_settings_outside_their_range() {
        assertFailsWith<IllegalArgumentException> { FtrlOptimizer(learningRatePower = 0.5) }
        assertFailsWith<IllegalArgumentException> { FtrlOptimizer(initialAccumulatorValue = -1.0) }
        assertFailsWith<IllegalArgumentException> { FtrlOptimizer(l1 = -1.0) }
        assertFailsWith<IllegalArgumentException> { FtrlOptimizer(l2 = -1.0) }
        assertFailsWith<IllegalArgumentException> { FtrlOptimizer(beta = -1.0) }
    }
}
