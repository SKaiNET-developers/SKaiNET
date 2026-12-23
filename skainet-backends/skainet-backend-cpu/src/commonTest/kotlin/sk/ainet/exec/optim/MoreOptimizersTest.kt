package sk.ainet.exec.optim

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.withPhase
import sk.ainet.context.Phase
import sk.ainet.lang.nn.optim.AdaDeltaOptimizer
import sk.ainet.lang.nn.optim.AdaGradOptimizer
import sk.ainet.lang.nn.optim.AdamaxOptimizer
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.RmsPropOptimizer
import sk.ainet.lang.nn.optim.adadelta
import sk.ainet.lang.nn.optim.adagrad
import sk.ainet.lang.nn.optim.adamax
import sk.ainet.lang.nn.optim.rmsprop
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32

/**
 * What RMSProp, AdaGrad, AdaDelta and Adamax do apart from their update rule: weight-decay
 * exemption, frozen parameters, `zeroGrad()`, `reset()` and a learning rate changed between
 * steps. The update rules themselves are held to `torch.optim` by the ground-truth suite
 * `TS-009` (`skainet-test-groundtruth`, optimizer cases).
 */
class MoreOptimizersTest {
    private val ctx = CpuExecutionContext().withPhase(Phase.TRAIN)

    /** For two weights that took the same steps in FP32. */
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

    /** One step from 10.0 with gradient 2.0; returns the weight afterwards. */
    private fun firstStep(opt: Optimizer, applyWeightDecay: Boolean = true): Float {
        val w = weight(10f)
        opt.addParameter(w, applyWeightDecay)
        setGrad(w, 2.0)
        opt.step(ctx)
        return w.value.data[0, 0]
    }

    @Test
    fun a_parameter_excluded_from_weight_decay_gets_none() {
        val pairs = listOf(
            rmsprop(lr = 0.1, weightDecay = 0.1) to rmsprop(lr = 0.1),
            adagrad(lr = 0.1, weightDecay = 0.1) to adagrad(lr = 0.1),
            adadelta(weightDecay = 0.1) to adadelta(),
            adamax(lr = 0.1, weightDecay = 0.1) to adamax(lr = 0.1),
        )
        for ((withDecay, without) in pairs) {
            assertEquals(firstStep(without), firstStep(withDecay, applyWeightDecay = false), tolerance)
        }
    }

    @Test
    fun frozen_parameters_and_parameters_without_a_gradient_are_left_alone() {
        for (opt in listOf(rmsprop(), adagrad(), adadelta(), adamax())) {
            val frozen = weight(3f, train = false)
            val noGradient = weight(4f)
            opt.addParameter(frozen)
            opt.addParameter(noGradient)
            opt.step(ctx)
            assertEquals(3f, frozen.value.data[0, 0])
            assertEquals(4f, noGradient.value.data[0, 0])
        }
    }

    @Test
    fun zeroGrad_clears_the_gradients() {
        for (opt in listOf(rmsprop(), adagrad(), adadelta(), adamax())) {
            val w = weight(1f)
            opt.addParameter(w)
            setGrad(w, 2.0)
            opt.zeroGrad()
            assertNull(w.value.grad)
        }
    }

    @Test
    fun reset_starts_the_state_again() {
        fun firstStep(opt: Optimizer, reset: () -> Unit): Pair<Float, Float> {
            val w = weight(10f)
            opt.addParameter(w)
            setGrad(w, 2.0); opt.step(ctx); opt.zeroGrad()
            val afterFirst = w.value.data[0, 0]
            setGrad(w, 2.0); opt.step(ctx); opt.zeroGrad()
            reset()
            // After a reset the same gradient moves the weight by the first step's amount again.
            val before = w.value.data[0, 0]
            setGrad(w, 2.0); opt.step(ctx)
            return (10f - afterFirst) to (before - w.value.data[0, 0])
        }
        val rms = RmsPropOptimizer(lr = 0.1, alpha = 0.9)
        val ada = AdaGradOptimizer(lr = 0.1)
        val delta = AdaDeltaOptimizer()
        val max = AdamaxOptimizer(lr = 0.1)
        for ((first, afterReset) in listOf(
            firstStep(rms) { rms.reset() }, firstStep(ada) { ada.reset() },
            firstStep(delta) { delta.reset() }, firstStep(max) { max.reset() },
        )) {
            assertEquals(first, afterReset, 1e-4f)
        }
    }

    @Test
    fun the_learning_rate_can_be_changed_between_steps() {
        val opt = RmsPropOptimizer(lr = 0.1, alpha = 0.9)
        val w = weight(10f)
        opt.addParameter(w)
        opt.lr = 0.0
        setGrad(w, 2.0)
        opt.step(ctx)
        assertEquals(10f, w.value.data[0, 0])
    }
}
