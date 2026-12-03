package sk.ainet.exec.optim

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import sk.ainet.context.DirectCpuExecutionContext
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
 * RMSProp, AdaGrad, AdaDelta and Adamax against the values of
 * `scripts/reference/optimizers_reference.py` (the rules of `torch.optim`, checked against
 * PyTorch): one scalar weight 10.0, gradients 2.0, -1.0, 0.5.
 */
class MoreOptimizersTest {
    private val ctx = DirectCpuExecutionContext(phase = Phase.TRAIN)
    private val gradients = listOf(2.0, -1.0, 0.5)

    /** FP32 keeps about seven digits; the weight is near 10. */
    private val tolerance = 1e-4f

    private fun weight(v: Float, train: Boolean = true): ModuleParameter.WeightParameter<FP32, Float> {
        val t = ctx.full<FP32, Float>(Shape(1, 1), FP32::class, v).withRequiresGrad(train)
        @Suppress("UNCHECKED_CAST")
        return ModuleParameter.WeightParameter("w", t as Tensor<FP32, Float>, train)
    }

    @Suppress("UNCHECKED_CAST")
    private fun setGrad(w: ModuleParameter.WeightParameter<FP32, Float>, g: Double) {
        w.value.accumulateGrad(ctx.full<FP32, Float>(Shape(1, 1), FP32::class, g) as Tensor<FP32, Float>)
    }

    /** Runs the three reference steps and checks the weight after each. */
    private fun assertTrajectory(opt: Optimizer, vararg expected: Double) {
        val w = weight(10f)
        opt.addParameter(w)
        gradients.forEachIndexed { i, g ->
            setGrad(w, g)
            opt.step()
            opt.zeroGrad()
            assertEquals(expected[i].toFloat(), w.value.data[0, 0], tolerance, "after step ${i + 1}")
        }
    }

    @Test
    fun rmsprop_follows_the_reference() =
        assertTrajectory(rmsprop(lr = 0.1, alpha = 0.9), 9.683772238983162, 9.831214192964145, 9.755750555043974)

    @Test
    fun rmsprop_with_momentum_follows_the_reference() =
        assertTrajectory(
            rmsprop(lr = 0.1, alpha = 0.9, momentum = 0.9),
            9.683772238983162, 9.546609208048991, 9.347698842288068,
        )

    @Test
    fun rmsprop_with_weight_decay_follows_the_reference() =
        assertTrajectory(
            rmsprop(lr = 0.1, alpha = 0.9, weightDecay = 0.1),
            9.683772237316495, 9.68728566221367, 9.53618368985939,
        )

    @Test
    fun adagrad_follows_the_reference() =
        assertTrajectory(adagrad(lr = 0.1), 9.900000000005, 9.944721359552997, 9.92289957053035)

    @Test
    fun adagrad_with_lr_decay_follows_the_reference() =
        assertTrajectory(adagrad(lr = 0.1, lrDecay = 0.5), 9.900000000005, 9.929814239703665, 9.918903345192343)

    @Test
    fun adagrad_with_an_initial_accumulator_follows_the_reference() =
        assertTrajectory(
            adagrad(lr = 0.1, initialAccumulatorValue = 1.0),
            9.910557280904008, 9.951382109948728, 9.931382109949528,
        )

    @Test
    fun adadelta_follows_the_reference() =
        assertTrajectory(
            adadelta(lr = 1.0, rho = 0.9, epsilon = 1e-6),
            9.996837726292672, 9.998922866863575, 9.997769785038827,
        )

    @Test
    fun adamax_follows_the_reference() =
        assertTrajectory(adamax(lr = 0.1), 9.9000000005, 9.878926295321138, 9.856371984273649)

    @Test
    fun adamax_with_weight_decay_follows_the_reference() =
        assertTrajectory(adamax(lr = 0.1, weightDecay = 0.1), 9.900000000333334, 9.852759777811396, 9.804615863282585)

    @Test
    fun a_parameter_excluded_from_weight_decay_gets_none() {
        for (opt in listOf(rmsprop(lr = 0.1, alpha = 0.9, weightDecay = 0.1), adamax(lr = 0.1, weightDecay = 0.1))) {
            val w = weight(10f)
            opt.addParameter(w, applyWeightDecay = false)
            setGrad(w, 2.0)
            opt.step()
            // Same as the first step without weight decay: 9.6837722 for RMSProp, 9.9 for Adamax.
            val expected = if (opt is RmsPropOptimizer) 9.683772238983162 else 9.9000000005
            assertEquals(expected.toFloat(), w.value.data[0, 0], 1e-6f)
        }
    }

    @Test
    fun frozen_parameters_and_parameters_without_a_gradient_are_left_alone() {
        for (opt in listOf(rmsprop(), adagrad(), adadelta(), adamax())) {
            val frozen = weight(3f, train = false)
            val noGradient = weight(4f)
            opt.addParameter(frozen)
            opt.addParameter(noGradient)
            opt.step()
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
            setGrad(w, 2.0); opt.step(); opt.zeroGrad()
            val afterFirst = w.value.data[0, 0]
            setGrad(w, 2.0); opt.step(); opt.zeroGrad()
            reset()
            // After a reset the same gradient moves the weight by the first step's amount again.
            val before = w.value.data[0, 0]
            setGrad(w, 2.0); opt.step()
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
            assertEquals(first, afterReset, tolerance)
        }
    }

    @Test
    fun the_learning_rate_can_be_changed_between_steps() {
        val opt = RmsPropOptimizer(lr = 0.1, alpha = 0.9)
        val w = weight(10f)
        opt.addParameter(w)
        opt.lr = 0.0
        setGrad(w, 2.0)
        opt.step()
        assertEquals(10f, w.value.data[0, 0])
    }
}
