package sk.ainet.lang.nn.training

import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.AdamOptimizer
import sk.ainet.lang.nn.optim.ChangedSetting
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.OptimizerState
import sk.ainet.lang.nn.optim.StatefulOptimizer
import sk.ainet.lang.nn.optim.adadelta
import sk.ainet.lang.nn.optim.adagrad
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.optim.adamax
import sk.ainet.lang.nn.optim.adamw
import sk.ainet.lang.nn.optim.clipGradNorm
import sk.ainet.lang.nn.optim.clipGradValue
import sk.ainet.lang.nn.optim.ftrl
import sk.ainet.lang.nn.optim.laprop
import sk.ainet.lang.nn.optim.rmsprop
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.operators.bind
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue

/**
 * The state of an optimizer can be taken out and put into a new one (SKEEP-011). The comparisons are exact on
 * purpose: a resumed run does the same arithmetic as one that never stopped.
 */
class OptimizerStateTest {

    private val ctx: DefaultGraphExecutionContext = run {
        val dataFactory = DenseTensorDataFactory()
        DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    private fun matrix(rows: Int, columns: Int, vararg values: Float): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(rows, columns), FP32::class, values)

    /** `y = x · first · second`, two weights of different shapes. */
    private inner class TwoWeights(first: FloatArray, second: FloatArray, trainFirst: Boolean = true) : Module<FP32, Float>() {
        val first = ModuleParameter.WeightParameter<FP32, Float>("first", matrix(2, 2, *first), trainFirst)
        val second = ModuleParameter.WeightParameter<FP32, Float>("second", matrix(2, 1, *second))
        override val name: String = "two-weights"
        override val modules: List<Module<FP32, Float>> = emptyList()
        override val params: List<ModuleParameter<FP32, Float>> = listOf(this.first, this.second)

        @Suppress("UNCHECKED_CAST")
        override fun forward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> {
            val hidden = ctx.ops.matmul(input.bind(ctx), first.value.bind(ctx))
            return ctx.ops.matmul(hidden, second.value.bind(ctx)) as Tensor<FP32, Float>
        }

        fun weights(): Pair<FloatArray, FloatArray> = first.value.data.copyToFloatArray() to second.value.data.copyToFloatArray()
    }

    private fun newModel(trainFirst: Boolean = true) =
        TwoWeights(floatArrayOf(0.5f, -0.3f, 0.2f, 0.8f), floatArrayOf(0.7f, -0.4f), trainFirst)

    private val batches: List<Batch<FP32, Float>> = listOf(
        matrix(2, 2, 1f, 2f, -1f, 0.5f) to matrix(2, 1, 3f, -2f),
        matrix(2, 2, 0.3f, -1f, 2f, 1f) to matrix(2, 1, 1f, 4f),
    )

    private val idOf: (ModuleParameter<*, *>) -> TensorId = { TensorId(listOf("model"), it.name) }

    private fun train(model: TwoWeights, optimizer: Optimizer, epochs: Int) {
        training<FP32, Float> {
            model { model }
            loss { MSELoss() }
            optimizer { optimizer }
        }.epochs(ctx, batches).take(epochs).toList()
    }

    private fun register(model: TwoWeights, optimizer: Optimizer): StatefulOptimizer {
        model.params.forEach { optimizer.addParameter(it) }
        return assertIs<StatefulOptimizer>(optimizer)
    }

    private val optimizers: Map<String, () -> Optimizer> = mapOf(
        "sgd" to { sgd(0.01) },
        "sgd with momentum" to { sgd(0.01, momentum = 0.9) },
        "adam" to { adam(0.05) },
        "adam with amsgrad" to { adam(0.05, amsgrad = true) },
        "adamw" to { adamw(0.05) },
        "rmsprop" to { rmsprop(0.01) },
        "rmsprop with momentum" to { rmsprop(0.01, momentum = 0.9) },
        "adagrad" to { adagrad(0.05, lrDecay = 0.1) },
        "adadelta" to { adadelta() },
        "adamax" to { adamax(0.05) },
        "laprop" to { laprop(0.01) },
        "ftrl" to { ftrl(0.05, l1 = 0.001, l2 = 0.01) },
        "adam with a clipped norm" to { adam(0.05).clipGradNorm(0.5) },
        "sgd with momentum and clipped values" to { sgd(0.01, momentum = 0.9).clipGradValue(0.5) },
    )

    private fun assertResumes(name: String, trainFirst: Boolean, create: () -> Optimizer) {
        val uninterrupted = newModel(trainFirst)
        val optimizer = register(uninterrupted, create())
        train(uninterrupted, optimizer, 5)
        val state = optimizer.exportState(idOf)
        val (first, second) = uninterrupted.weights()
        train(uninterrupted, optimizer, 5)

        val resumed = TwoWeights(first, second, trainFirst)
        val restored = register(resumed, create())
        assertEquals(emptyList(), restored.restoreState(state, idOf), "$name: no setting differs")
        train(resumed, restored, 5)

        assertFalse(first.contentEquals(uninterrupted.weights().first) && trainFirst, "$name: the run must change the weights")
        assertContentEquals(uninterrupted.weights().first, resumed.weights().first, name)
        assertContentEquals(uninterrupted.weights().second, resumed.weights().second, name)
    }

    @Test
    fun a_restored_optimizer_continues_as_if_it_had_not_stopped() {
        optimizers.forEach { (name, create) -> assertResumes(name, trainFirst = true, create) }
    }

    @Test
    fun a_frozen_parameter_has_no_state_and_does_not_prevent_a_resume() {
        optimizers.forEach { (name, create) -> assertResumes(name, trainFirst = false, create) }

        val model = newModel(trainFirst = false)
        val optimizer = register(model, adam(0.05))
        train(model, optimizer, 1)
        assertEquals(setOf("model.second"), optimizer.exportState(idOf).slots.keys.map { it.canonical }.toSet())
    }

    @Test
    fun without_the_state_the_run_continues_differently() {
        // Guards the test above: it would prove nothing if a new optimizer gave the same weights.
        val uninterrupted = newModel()
        val optimizer = register(uninterrupted, adam(0.05))
        train(uninterrupted, optimizer, 5)
        val (first, second) = uninterrupted.weights()
        train(uninterrupted, optimizer, 5)

        val resumed = TwoWeights(first, second)
        train(resumed, register(resumed, adam(0.05)), 5)
        assertFalse(uninterrupted.weights().first.contentEquals(resumed.weights().first))
    }

    @Test
    fun an_exported_state_names_what_it_holds() {
        val model = newModel()
        val optimizer = register(model, adam(0.05))
        assertTrue(optimizer.exportState(idOf).slots.isEmpty(), "nothing is kept before the first step")

        train(model, optimizer, 3)
        val state = optimizer.exportState(idOf)
        assertEquals("adam", state.type)
        assertEquals(mapOf("lr" to 0.05, "step" to 6.0), state.values)
        assertEquals(setOf("m", "v"), state.slots.getValue(TensorId(listOf("model"), "first")).keys)
    }

    @Test
    fun the_learning_rate_is_restored() {
        val changed = AdamOptimizer(lr = 0.05)
        register(newModel(), changed)
        changed.lr = 0.001
        val target = AdamOptimizer(lr = 0.05)
        register(newModel(), target)
        target.restoreState(changed.exportState(idOf), idOf)
        assertEquals(0.001, target.lr)
    }

    @Test
    fun a_state_that_does_not_fit_is_refused_with_every_problem_and_changes_nothing() {
        val model = newModel()
        val optimizer = register(model, adam(0.05))
        train(model, optimizer, 2)
        val before = optimizer.exportState(idOf)
        val wrong = OptimizerState(
            type = "adam",
            values = mapOf("lr" to 1.0),
            slots = mapOf(
                TensorId(listOf("model"), "first") to mapOf("m" to matrix(1, 2, 0f, 0f), "u" to matrix(2, 2, 0f, 0f, 0f, 0f)),
                TensorId(listOf("model"), "third") to mapOf("m" to matrix(1, 1, 0f)),
            ),
        )

        val message = assertFailsWith<IllegalArgumentException> { optimizer.restoreState(wrong, idOf) }.message.orEmpty()
        listOf("'step' is missing", "model.first has no 'v'", "model.first has 'u'", "'m' of model.first has shape", "model.third").forEach {
            assertTrue(it in message, "expected \"$it\" in:\n$message")
        }

        val after = optimizer.exportState(idOf)
        assertEquals(before.values, after.values)
        assertEquals(before.slots, after.slots)
    }

    @Test
    fun tensors_of_another_dtype_are_refused() {
        val half = ctx.full<FP16, Float>(Shape(2, 2), FP16::class, 0f)
        val state = OptimizerState(
            type = "adam",
            values = mapOf("lr" to 0.05, "step" to 1.0),
            slots = mapOf(TensorId(listOf("model"), "first") to mapOf("m" to half, "v" to half)),
        )
        val message = assertFailsWith<IllegalArgumentException> {
            register(newModel(), adam(0.05)).restoreState(state, idOf)
        }.message.orEmpty()
        assertTrue("'m' of model.first has dtype FP16, the parameter has FP32" in message, message)
    }

    @Test
    fun changed_settings_are_reported_and_the_code_decides() {
        val saved = register(newModel(), sgd(0.01, momentum = 0.9).clipGradNorm(0.5)).exportState(idOf)
        assertEquals(mapOf("momentum" to 0.9, "weightDecay" to 0.0, "clipGradNorm" to 0.5), saved.settings)

        val target = register(newModel(), sgd(0.02, weightDecay = 0.1).clipGradNorm(1.0))
        assertEquals(
            listOf(
                ChangedSetting("momentum", 0.9, 0.0),
                ChangedSetting("weightDecay", 0.0, 0.1),
                ChangedSetting("clipGradNorm", 0.5, 1.0),
            ),
            target.restoreState(saved, idOf),
        )
        assertEquals(mapOf("momentum" to 0.0, "weightDecay" to 0.1, "clipGradNorm" to 1.0), target.exportState(idOf).settings)

        val unclipped = register(newModel(), sgd(0.01, momentum = 0.9))
        assertEquals(listOf(ChangedSetting("clipGradNorm", 0.5, null)), unclipped.restoreState(saved, idOf))
    }

    @Test
    fun state_of_another_optimizer_is_refused() {
        val state = register(newModel(), sgd(0.01)).exportState(idOf)
        val error = assertFailsWith<IllegalArgumentException> { register(newModel(), adam()).restoreState(state, idOf) }
        assertTrue("'sgd'" in error.message.orEmpty() && "'adam'" in error.message.orEmpty(), error.message)
    }

    @Test
    fun two_parameters_with_one_id_are_refused() {
        val optimizer = register(newModel(), adam())
        val same: (ModuleParameter<*, *>) -> TensorId = { TensorId(listOf("model"), "weight") }
        assertFailsWith<IllegalArgumentException> { optimizer.exportState(same) }
        assertFailsWith<IllegalArgumentException> { optimizer.restoreState(optimizer.exportState(idOf), same) }
    }

    @Test
    fun clipping_an_optimizer_without_state_does_not_claim_to_have_state() {
        val custom = object : Optimizer by sgd(0.01) {}
        assertFalse(custom.clipGradNorm(1.0) is StatefulOptimizer)
        assertTrue(sgd(0.01).clipGradNorm(1.0) is StatefulOptimizer)
    }
}
