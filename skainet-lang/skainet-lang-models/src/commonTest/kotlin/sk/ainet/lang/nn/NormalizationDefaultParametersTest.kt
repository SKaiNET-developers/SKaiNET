package sk.ainet.lang.nn

import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.normalization.BatchNormalization
import sk.ainet.lang.nn.normalization.GroupNormalization
import sk.ainet.lang.nn.normalization.LayerNormalization
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.isDeclaredOnly
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * #1597: a normalization layer built without initial scale and shift must train like one built with them.
 * Before the fix its defaults were read-only placeholders, and one optimizer step silently zeroed the scale.
 */
class NormalizationDefaultParametersTest {

    private fun trainCtx(): DefaultGraphExecutionContext {
        val dataFactory = DenseTensorDataFactory()
        return DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    private fun values(p: ModuleParameter<FP32, Float>): List<Float> = List(p.value.shape.volume) { p.value.data.get(it) }

    /**
     * One optimizer step over a fixed input on the layer [build] makes; returns scale and shift afterwards.
     * [build] gets the training context, so explicit initial tensors belong to the context that trains them.
     */
    private fun oneStep(shape: Shape, useAdam: Boolean = false, build: (DefaultGraphExecutionContext) -> Module<FP32, Float>): Pair<List<Float>, List<Float>> {
        val ctx = trainCtx()
        val layer = build(ctx)
        val runner = training<FP32, Float> {
            model { layer }
            loss { MSELoss() }
            optimizer { (if (useAdam) adam(lr = 0.1) else sgd(lr = 0.1)).apply { layer.trainableParameters().forEach { addParameter(it) } } }
        }
        val n = shape.volume
        val x = ctx.fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(n) { ((it * 7) % 11) / 5f - 1f })
        val y = ctx.fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(n) { ((it * 3) % 5) / 2f - 0.5f })
        runner.step(ctx, x, y)
        @Suppress("UNCHECKED_CAST")
        val params = layer.params as List<ModuleParameter<FP32, Float>>
        return values(params[0]) to values(params[1])
    }

    private fun assertTrained(name: String, defaults: Pair<List<Float>, List<Float>>, explicit: Pair<List<Float>, List<Float>>) {
        val (scale, shift) = defaults
        assertTrue(scale.any { abs(it - 1f) > 1e-6f }, "$name: the scale did not move from ones: $scale")
        assertFalse(scale.all { it == 0f }, "$name: the scale was zeroed: $scale")
        assertTrue(shift.any { abs(it) > 1e-6f }, "$name: the shift did not move from zeros: $shift")
        for (i in scale.indices) assertEquals(explicit.first[i], scale[i], 1e-6f, "$name: scale[$i] differs from a layer given ones")
        for (i in shift.indices) assertEquals(explicit.second[i], shift[i], 1e-6f, "$name: shift[$i] differs from a layer given zeros")
    }

    private fun DefaultGraphExecutionContext.ones(n: Int): Tensor<FP32, Float> = fromFloatArray(Shape(n), FP32::class, FloatArray(n) { 1f })
    private fun DefaultGraphExecutionContext.zeros(n: Int): Tensor<FP32, Float> = fromFloatArray(Shape(n), FP32::class, FloatArray(n))

    @Test
    fun layerNorm_with_default_parameters_trains_like_one_given_ones_and_zeros() {
        val shape = Shape(2, 3)
        for (useAdam in listOf(false, true)) {
            val defaults = oneStep(shape, useAdam) { LayerNormalization(normalizedShape = intArrayOf(3)) }
            val explicit = oneStep(shape, useAdam) { LayerNormalization(normalizedShape = intArrayOf(3), initGamma = it.ones(3), initBeta = it.zeros(3)) }
            assertTrained("LayerNormalization, adam=$useAdam", defaults, explicit)
        }
    }

    @Test
    fun batchNorm_with_default_parameters_trains_like_one_given_ones_and_zeros() {
        val shape = Shape(4, 3)
        val defaults = oneStep(shape) { BatchNormalization(numFeatures = 3) }
        val explicit = oneStep(shape) { BatchNormalization(numFeatures = 3, initGamma = it.ones(3), initBeta = it.zeros(3)) }
        assertTrained("BatchNormalization", defaults, explicit)
    }

    @Test
    fun groupNorm_with_default_parameters_trains_like_one_given_ones_and_zeros() {
        val shape = Shape(2, 4, 3)
        val defaults = oneStep(shape) { GroupNormalization(numGroups = 2, numChannels = 4) }
        val explicit = oneStep(shape) { GroupNormalization(numGroups = 2, numChannels = 4, initGamma = it.ones(4), initBeta = it.zeros(4)) }
        assertTrained("GroupNormalization", defaults, explicit)
    }

    /**
     * Scale and shift are often created before the training context exists (loaded weights, a model built
     * elsewhere). They must train all the same: the layer may not compute on the parameters' own ops.
     */
    @Test
    fun parameters_created_on_another_context_train_like_the_training_context_s_own() {
        val elsewhere = trainCtx()
        val cases: List<Triple<String, Shape, (Tensor<FP32, Float>, Tensor<FP32, Float>) -> Module<FP32, Float>>> = listOf(
            Triple("LayerNormalization", Shape(2, 3)) { g, b -> LayerNormalization(normalizedShape = intArrayOf(3), initGamma = g, initBeta = b) },
            Triple("BatchNormalization", Shape(4, 3)) { g, b -> BatchNormalization(numFeatures = 3, initGamma = g, initBeta = b) },
            Triple("GroupNormalization", Shape(2, 4, 3)) { g, b -> GroupNormalization(numGroups = 2, numChannels = 4, initGamma = g, initBeta = b) },
        )
        for ((name, shape, build) in cases) {
            val n = shape.dimensions[1].let { if (name == "LayerNormalization") shape.dimensions.last() else it }
            val foreign = oneStep(shape) { build(elsewhere.ones(n), elsewhere.zeros(n)) }
            val own = oneStep(shape) { build(it.ones(n), it.zeros(n)) }
            assertTrained("$name, parameters from another context", foreign, own)
        }
    }

    @Test
    fun default_parameters_are_declared_until_the_first_forward_and_real_after() {
        val layer = LayerNormalization<FP32, Float>(normalizedShape = intArrayOf(3))
        assertTrue(layer.params.all { it.isDeclaredOnly })
        assertEquals(listOf(1f, 1f, 1f), values(layer.params[0]), "a declared scale reads as ones")
        val ctx = trainCtx()
        layer.forward(ctx.fromFloatArray(Shape(1, 3), FP32::class, floatArrayOf(1f, 2f, 4f)), ctx)
        assertTrue(layer.params.none { it.isDeclaredOnly })
        assertEquals(listOf(1f, 1f, 1f), values(layer.params[0]))
        assertEquals(listOf(0f, 0f, 0f), values(layer.params[1]))
    }

    @Test
    fun a_loaded_tensor_is_not_replaced_by_the_default() {
        val layer = LayerNormalization<FP32, Float>(normalizedShape = intArrayOf(3))
        val ctx = trainCtx()
        layer.params[0].value = ctx.fromFloatArray(Shape(3), FP32::class, floatArrayOf(2f, 3f, 4f))
        layer.forward(ctx.fromFloatArray(Shape(1, 3), FP32::class, floatArrayOf(1f, 2f, 4f)), ctx)
        assertEquals(listOf(2f, 3f, 4f), values(layer.params[0]))
        assertEquals(listOf(0f, 0f, 0f), values(layer.params[1]))
    }

    @Test
    fun an_optimizer_refuses_a_parameter_that_was_never_created() {
        val layer = LayerNormalization<FP32, Float>(normalizedShape = intArrayOf(3))
        for (optimizer in listOf(sgd(lr = 0.1), adam(lr = 0.1))) {
            layer.params.forEach { optimizer.addParameter(it) }
            val error = assertFailsWith<IllegalStateException> { optimizer.step() }
            assertTrue("LayerNormalization.weight" in error.message!!, error.message)
        }
    }
}
