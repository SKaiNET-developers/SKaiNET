package sk.ainet.exec.optim

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue
import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.withPhase
import sk.ainet.context.Phase
import sk.ainet.lang.nn.optim.LaPropOptimizer
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.laprop
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32

/**
 * What LaProp does apart from its update rule, and the one property of the rule that needs no
 * reference: the first step has the size of the learning rate, whatever the gradient is. The
 * rule over several steps is held to Algorithm 1 of the paper by the ground-truth suite `TS-009`
 * (`skainet-test-groundtruth`, optimizer cases).
 */
class LaPropOptimizerTest {
    private val ctx = CpuExecutionContext().withPhase(Phase.TRAIN)

    /** For a weight that took one or two steps in FP32. */
    private val tolerance = 1e-6f

    private fun weight(v: Float, train: Boolean = true): ModuleParameter.WeightParameter<FP32, Float> {
        val t = ctx.full<FP32, Float>(Shape(1, 1), FP32::class, v).withRequiresGrad(train)
        @Suppress("UNCHECKED_CAST")
        return ModuleParameter.WeightParameter("w", t as Tensor<FP32, Float>, train)
    }

    @Suppress("UNCHECKED_CAST")
    private fun setGrad(w: ModuleParameter.WeightParameter<FP32, Float>, g: Double) {
        w.value.accumulateGrad(ctx.full<FP32, Float>(Shape(1, 1), FP32::class, g) as Tensor<FP32, Float>, ctx.ops)
    }

    /** One step from 10.0 with [gradient]; returns the weight afterwards. */
    private fun firstStep(opt: Optimizer, gradient: Double = 2.0, applyWeightDecay: Boolean = true): Float {
        val w = weight(10f)
        opt.addParameter(w, applyWeightDecay)
        setGrad(w, gradient)
        opt.step(ctx)
        return w.value.data[0, 0]
    }

    @Test
    fun the_first_step_has_the_size_of_the_learning_rate_whatever_the_gradient() {
        // After the bias corrections the first step is lr * g / (|g| + eps).
        for (gradient in listOf(2.0, 0.001, 500.0)) {
            assertEquals(10f - 0.1f, firstStep(laprop(lr = 0.1), gradient), tolerance)
            assertEquals(10f + 0.1f, firstStep(laprop(lr = 0.1), -gradient), tolerance)
        }
    }

    @Test
    fun epsilon_is_added_to_the_root_and_not_under_it() {
        // g = eps: the step is lr * eps / (eps + eps) = lr / 2. Under the root it would be lr / sqrt(2).
        assertEquals(10f - 0.05f, firstStep(laprop(lr = 0.1, epsilon = 1e-3), gradient = 1e-3), tolerance)
    }

    @Test
    fun decoupled_weight_decay_shrinks_the_value_before_the_step() {
        // 10 * (1 - 0.1 * 0.5) - 0.1
        assertEquals(9.4f, firstStep(laprop(lr = 0.1, weightDecay = 0.5)), tolerance)
    }

    @Test
    fun weight_decay_on_the_gradient_changes_the_gradient_only() {
        // The gradient becomes 2 + 0.5 * 10 = 7; the first step is still lr in size.
        assertEquals(9.9f, firstStep(laprop(lr = 0.1, weightDecay = 0.5, decoupledWeightDecay = false)), tolerance)
        // A decay that turns the sign of the gradient turns the step.
        assertEquals(10.1f, firstStep(laprop(lr = 0.1, weightDecay = 0.5, decoupledWeightDecay = false), gradient = -8.0), tolerance)
    }

    @Test
    fun a_parameter_excluded_from_weight_decay_gets_none() {
        for (decoupled in listOf(true, false)) {
            val withDecay = laprop(lr = 0.1, weightDecay = 0.5, decoupledWeightDecay = decoupled)
            assertEquals(firstStep(laprop(lr = 0.1)), firstStep(withDecay, applyWeightDecay = false), tolerance)
        }
    }

    @Test
    fun frozen_parameters_and_parameters_without_a_gradient_are_left_alone() {
        val opt = laprop(weightDecay = 0.5)
        val frozen = weight(3f, train = false)
        val noGradient = weight(4f)
        opt.addParameter(frozen)
        opt.addParameter(noGradient)
        opt.step(ctx)
        assertEquals(3f, frozen.value.data[0, 0])
        assertEquals(4f, noGradient.value.data[0, 0])
    }

    @Test
    fun zeroGrad_clears_the_gradients() {
        val opt = laprop()
        val w = weight(1f)
        opt.addParameter(w)
        setGrad(w, 2.0)
        opt.zeroGrad()
        assertNull(w.value.grad)
    }

    @Test
    fun the_second_step_is_not_the_first_and_reset_starts_again() {
        val opt = LaPropOptimizer(lr = 0.1, beta1 = 0.5, beta2 = 0.5)
        val w = weight(10f)
        opt.addParameter(w)
        setGrad(w, 2.0); opt.step(ctx); opt.zeroGrad()
        assertEquals(9.9f, w.value.data[0, 0], tolerance)

        // A gradient ten times smaller. n was 0.5 * 2² = 2 and is now 0.5 * 2 + 0.5 * 0.2² = 1.02,
        // corrected by 1 - 0.5² = 0.75; the normalised gradient is 0.2 / sqrt(1.02 / 0.75).
        // m was 0.5 * 1 = 0.5 and is now 0.5 * 0.5 + 0.5 * that, corrected by 0.75.
        setGrad(w, 0.2); opt.step(ctx); opt.zeroGrad()
        val normalised = 0.2 / kotlin.math.sqrt(1.02 / 0.75)
        val expected = 9.9 - 0.1 * (0.25 + 0.5 * normalised) / 0.75
        assertEquals(expected.toFloat(), w.value.data[0, 0], tolerance)
        assertTrue(abs((9.9f - w.value.data[0, 0]) - 0.1f) > 0.01f, "the second step is smaller than the first")

        opt.reset()
        val before = w.value.data[0, 0]
        setGrad(w, 0.2); opt.step(ctx)
        assertEquals(before - 0.1f, w.value.data[0, 0], tolerance)
    }

    @Test
    fun a_changed_learning_rate_takes_effect_at_once() {
        val opt = LaPropOptimizer(lr = 0.1)
        val w = weight(10f)
        opt.addParameter(w)
        setGrad(w, 2.0); opt.step(ctx); opt.zeroGrad()
        opt.lr = 0.0
        setGrad(w, 2.0); opt.step(ctx)
        assertEquals(9.9f, w.value.data[0, 0], tolerance)
    }

    @Test
    fun invalid_arguments_are_rejected() {
        assertFailsWith<IllegalArgumentException> { LaPropOptimizer(beta1 = 1.0) }
        assertFailsWith<IllegalArgumentException> { LaPropOptimizer(beta2 = -0.1) }
        assertFailsWith<IllegalArgumentException> { LaPropOptimizer(epsilon = -1e-8) }
        assertFailsWith<IllegalArgumentException> { LaPropOptimizer(weightDecay = -0.1) }
    }
}
