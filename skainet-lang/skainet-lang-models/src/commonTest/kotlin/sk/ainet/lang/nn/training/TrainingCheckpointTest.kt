package sk.ainet.lang.nn.training

import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.normalization.BatchNormalization
import sk.ainet.lang.nn.optim.AdamOptimizer
import sk.ainet.lang.nn.optim.ChangedSetting
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.adadelta
import sk.ainet.lang.nn.optim.adagrad
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.optim.adamax
import sk.ainet.lang.nn.optim.adamw
import sk.ainet.lang.nn.optim.clipGradNorm
import sk.ainet.lang.nn.optim.laprop
import sk.ainet.lang.nn.optim.rmsprop
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.collectParams
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * A run continues from a checkpoint as if it had not stopped (SKEEP-011). The comparisons are exact on purpose: the
 * resumed run does the same arithmetic.
 */
class TrainingCheckpointTest {

    private val ctx: DefaultGraphExecutionContext = run {
        val dataFactory = DenseTensorDataFactory()
        DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    private fun matrix(rows: Int, columns: Int, seed: Int): Tensor<FP32, Float> {
        val random = Random(seed)
        return ctx.fromFloatArray(Shape(rows, columns), FP32::class, FloatArray(rows * columns) { random.nextFloat() * 2 - 1 })
    }

    private val batches: List<Batch<FP32, Float>> = List(3) { matrix(4, 2, 10 + it) to matrix(4, 1, 20 + it) }

    /** Two models with another [seed] have the same layers and other weights. */
    private fun mlp(seed: Int): Module<FP32, Float> {
        val random = Random(seed)
        return sequential<FP32, Float>(ctx) {
            input(2)
            dense(4, "hidden") { weights { randn(std = 0.5f, random = random) } }
            activation { it.ops.tanh(it) }
            dense(1, "out") { weights { randn(std = 0.5f, random = random) } }
        }
    }

    /** The layers one after another, as a model whose layers the test can reach. */
    private class Chain(override val modules: List<Module<FP32, Float>>, override val name: String = "chain") : Module<FP32, Float>() {
        override fun onForward(input: Tensor<FP32, Float>, ctx: sk.ainet.context.ExecutionContext): Tensor<FP32, Float> =
            modules.fold(input) { x, layer -> layer.forward(x, ctx) }
    }

    private fun withNormalization(seed: Int) =
        Chain(listOf(BatchNormalization(numFeatures = 2, name = "norm"), mlp(seed)))

    private fun runOf(model: Module<FP32, Float>, optimizer: Optimizer): TrainingRunner<FP32, Float> {
        val registered = ArrayList<ModuleParameter<*, *>>()
        for (parameter in model.collectParams()) {
            if (registered.any { it === parameter }) continue // a shared layer is trained once per step
            registered += parameter
            optimizer.addParameter(parameter)
        }
        return training {
            model { model }
            loss { MSELoss() }
            optimizer { optimizer }
        }
    }

    private fun TrainingRunner<FP32, Float>.train(epochs: Int, firstEpoch: Int = 1): List<EpochReport> =
        epochs(ctx, batches, firstEpoch = firstEpoch).take(epochs).toList()

    private fun TrainingRunner<*, *>.weights(): List<List<Float>> =
        model.collectParams().map { it.value.data.copyToFloatArray().toList() }

    private fun id(path: String) = TensorId.parse(path)

    private val optimizers: Map<String, () -> Optimizer> = mapOf(
        "sgd" to { sgd(0.01) },
        "sgd with momentum" to { sgd(0.01, momentum = 0.9) },
        "adam" to { adam(0.05) },
        "adam with amsgrad" to { adam(0.05, amsgrad = true) },
        "adamw" to { adamw(0.05) },
        "rmsprop" to { rmsprop(0.01, momentum = 0.9) },
        "adagrad" to { adagrad(0.05) },
        "adadelta" to { adadelta() },
        "adamax" to { adamax(0.05) },
        "laprop" to { laprop(0.01) },
        "adam with a clipped norm" to { adam(0.05).clipGradNorm(0.5) },
    )

    @Test
    fun a_new_run_continues_from_a_checkpoint_as_if_it_had_not_stopped() {
        val models = mapOf<String, (Int) -> Module<FP32, Float>>("mlp" to ::mlp, "with normalization" to ::withNormalization)
        for ((modelName, newModel) in models) for ((name, newOptimizer) in optimizers) {
            val uninterrupted = runOf(newModel(1), newOptimizer())
            uninterrupted.train(5)
            val checkpoint = uninterrupted.checkpoint(5)
            val rest = uninterrupted.train(5, firstEpoch = 6)

            val resumed = runOf(newModel(2), newOptimizer())
            resumed.train(1) // the new run has another state, and a restore replaces all of it
            val report = resumed.restore(checkpoint)
            assertEquals(5, report.epoch)
            assertTrue(report.optimizerRestored)
            assertEquals(emptyList(), report.changedSettings)
            assertEquals(rest, resumed.train(5, firstEpoch = report.epoch + 1), "$modelName, $name: reports")
            assertEquals(uninterrupted.weights(), resumed.weights(), "$modelName, $name: weights")
        }
    }

    @Test
    fun a_checkpoint_is_not_changed_by_training_and_can_be_restored_again() {
        val run = runOf(withNormalization(1), adam(0.05))
        run.train(2)
        val atTwo = run.weights()
        val checkpoint = run.checkpoint(2)
        val first = run.train(3, firstEpoch = 3)
        assertFalse(atTwo == run.weights())

        repeat(2) {
            run.restore(checkpoint)
            assertEquals(atTwo, run.weights())
            assertEquals(first, run.train(3, firstEpoch = 3))
        }
    }

    @Test
    fun writing_into_the_model_does_not_reach_the_checkpoint() {
        val run = runOf(mlp(1), adam(0.05))
        val checkpoint = run.checkpoint(0)
        val original = run.weights()
        fun overwrite() = run.model.collectParams().forEach { parameter ->
            @Suppress("UNCHECKED_CAST")
            (parameter as ModuleParameter<FP32, Float>).value.data.let { it.set(*IntArray(it.shape.rank), value = 99f) }
        }
        overwrite()
        run.restore(checkpoint)
        assertEquals(original, run.weights())
        overwrite()
        run.restore(checkpoint)
        assertEquals(original, run.weights())
    }

    @Test
    fun a_checkpoint_names_every_tensor_by_its_place() {
        val run = runOf(withNormalization(1), adam(0.05))
        assertTrue(run.checkpoint(0).buffers.isEmpty(), "a new layer has no statistics")
        run.train(1)
        val checkpoint = run.checkpoint(1, metadata = mapOf("data" to "v2"))
        assertEquals(setOf("model.norm.running_mean", "model.norm.running_var"), checkpoint.buffers.keys.map { it.canonical }.toSet())
        assertTrue(id("model.norm.weight") in checkpoint.parameters)
        assertTrue(id("model.MLP.hidden.weight") in checkpoint.parameters, "${checkpoint.parameters.keys}")
        assertEquals(checkpoint.parameters.keys, checkpoint.optimizer!!.slots.keys)
        assertEquals(mapOf("data" to "v2"), checkpoint.metadata)
    }

    @Test
    fun a_restored_model_with_normalization_can_be_evaluated_directly() {
        val trained = runOf(withNormalization(1), adam(0.05))
        trained.train(2)
        val restored = runOf(withNormalization(2), adam(0.05))
        assertFailsWith<IllegalStateException> { restored.evaluate(ctx, batches) }
        restored.restore(trained.checkpoint(2, CheckpointContent.WEIGHTS))
        assertEquals(trained.evaluate(ctx, batches), restored.evaluate(ctx, batches))
    }

    @Test
    fun a_model_without_a_run_takes_the_weights_of_a_full_checkpoint() {
        val trained = runOf(withNormalization(1), adam(0.05))
        trained.train(2)
        val checkpoint = trained.checkpoint(2)
        val model = withNormalization(2)
        model.restore(checkpoint)
        assertEquals(trained.weights(), runOf(model, adam(0.05)).weights())

        val own = model.checkpoint(epoch = 2)
        assertNull(own.optimizer)
        assertEquals(checkpoint.parameters.keys, own.parameters.keys)
        assertEquals(checkpoint.buffers.keys, own.buffers.keys)

        val before = model.checkpoint()
        val incomplete = TrainingCheckpoint(2, checkpoint.parameters - id("model.norm.weight"), emptyMap(), null)
        val message = assertFailsWith<IllegalArgumentException> { model.restore(incomplete) }.message.orEmpty()
        assertTrue("does not fit this model" in message && "model.norm.weight is missing" in message, message)
        assertEquals(before.buffers.keys, model.checkpoint().buffers.keys)
    }

    @Test
    fun restoring_an_untrained_model_empties_its_statistics() {
        val run = runOf(withNormalization(1), adam(0.05))
        val untrained = run.checkpoint(0)
        val first = run.train(2)
        run.restore(untrained)
        assertFailsWith<IllegalStateException> { run.evaluate(ctx, batches) }
        assertEquals(first, run.train(2))
    }

    @Test
    fun weights_only_reset_the_optimizer_and_keep_its_learning_rate() {
        val source = runOf(mlp(1), adam(0.05))
        source.train(2)
        val weights = source.checkpoint(2, CheckpointContent.WEIGHTS)
        assertNull(weights.optimizer)

        val used = AdamOptimizer(lr = 0.05)
        val continued = runOf(mlp(2), used)
        continued.train(3)
        used.lr = 0.01
        val report = continued.restore(weights)
        assertFalse(report.optimizerRestored)
        assertEquals(0.01, used.lr)

        val fresh = runOf(mlp(3), AdamOptimizer(lr = 0.01))
        fresh.restore(weights)
        assertEquals(fresh.train(3), continued.train(3), "a reset optimizer is like a new one")
    }

    @Test
    fun the_learning_rate_comes_from_the_checkpoint_and_other_settings_from_the_code() {
        val saved = AdamOptimizer(lr = 0.05)
        val source = runOf(mlp(1), saved)
        source.train(1)
        saved.lr = 0.002
        val target = AdamOptimizer(lr = 0.05, beta1 = 0.8)
        val report = runOf(mlp(2), target).restore(source.checkpoint(1))
        assertEquals(0.002, target.lr)
        assertEquals(listOf(ChangedSetting("beta1", 0.9, 0.8)), report.changedSettings)
    }

    @Test
    fun a_frozen_parameter_is_saved_too() {
        fun frozen(seed: Int): Module<FP32, Float> {
            val weight = ModuleParameter.WeightParameter("fixed", matrix(2, 2, seed), trainable = false)
            val layer = object : Module<FP32, Float>(), sk.ainet.lang.nn.topology.ModuleParameters<FP32, Float> {
                override val name = "projection"
                override val modules = emptyList<Module<FP32, Float>>()
                override val params = listOf(weight)
                override fun onForward(input: Tensor<FP32, Float>, ctx: sk.ainet.context.ExecutionContext) =
                    ctx.ops.matmul(input, weight.value)
            }
            return Chain(listOf(layer, mlp(seed)))
        }
        val source = runOf(frozen(1), adam(0.05))
        source.train(2)
        val checkpoint = source.checkpoint(2)
        assertTrue(id("model.projection.fixed") in checkpoint.parameters)
        assertFalse(id("model.projection.fixed") in checkpoint.optimizer!!.slots)
        val rest = source.train(2, firstEpoch = 3)

        val resumed = runOf(frozen(2), adam(0.05))
        resumed.restore(checkpoint)
        assertEquals(rest, resumed.train(2, firstEpoch = 3))
        assertEquals(source.weights(), resumed.weights())
    }

    @Test
    fun a_checkpoint_that_does_not_fit_is_refused_with_every_problem_and_changes_nothing() {
        val source = runOf(withNormalization(1), adam(0.05))
        source.train(1)
        val good = source.checkpoint(1)
        val half = ctx.full<FP16, Float>(Shape(1, 4), FP16::class, 0f)
        val bad = TrainingCheckpoint(
            epoch = 1,
            parameters = good.parameters - id("model.MLP.hidden.bias") +
                (id("model.norm.weight") to matrix(3, 1, 1)) + (id("model.MLP.out.weight") to half) + (id("model.extra.weight") to half),
            buffers = good.buffers + (id("model.other.running_mean") to half),
            optimizer = good.optimizer,
        )
        val target = runOf(withNormalization(2), adam(0.05))
        target.train(2)
        val before = target.checkpoint(2)
        val weights = target.weights()
        val message = assertFailsWith<IllegalArgumentException> { target.restore(bad) }.message.orEmpty()
        listOf(
            "model.MLP.hidden.bias is missing",
            "model.norm.weight has shape",
            "model.MLP.out.weight has dtype FP16, the model has FP32",
            "model.extra.weight is not a parameter of the model",
            "model.other.running_mean is not a buffer of the model",
        ).forEach { assertTrue(it in message, "'$it' in:\n$message") }
        assertEquals(weights, target.weights())

        // The state of the optimizer fits, so it must have been put back.
        val afterRefusal = target.train(2, firstEpoch = 3)
        target.restore(before)
        assertEquals(target.train(2, firstEpoch = 3), afterRefusal)
    }

    @Test
    fun problems_of_the_optimizer_are_in_the_same_message() {
        val source = runOf(mlp(1), adam(0.05))
        source.train(1)
        val good = source.checkpoint(1)
        val bad = TrainingCheckpoint(1, good.parameters - id("model.hidden.bias"), good.buffers, good.optimizer)
        val target = runOf(mlp(2), sgd(0.01))
        val weights = target.weights()
        val message = assertFailsWith<IllegalArgumentException> { target.restore(bad) }.message.orEmpty()
        assertTrue("model.hidden.bias is missing" in message, message)
        assertTrue("the state is of type 'adam'" in message, message)
        assertEquals(weights, target.weights())
    }

    /** An optimizer as a user may have written it, without state that can be read. */
    private class OwnOptimizer(private val inner: Optimizer = sgd(0.01)) : Optimizer by inner

    @Test
    fun an_optimizer_without_readable_state_saves_weights_only() {
        val run = runOf(mlp(1), OwnOptimizer())
        run.train(1)
        val message = assertFailsWith<IllegalArgumentException> { run.checkpoint(1) }.message.orEmpty()
        assertTrue("OwnOptimizer" in message && "CheckpointContent.WEIGHTS" in message, message)

        val weights = run.weights()
        val checkpoint = run.checkpoint(1, CheckpointContent.WEIGHTS)
        run.train(1)
        assertFalse(run.restore(checkpoint).optimizerRestored)
        assertEquals(weights, run.weights())

        val full = runOf(mlp(2), adam(0.05)).checkpoint(0)
        assertTrue("OwnOptimizer" in assertFailsWith<IllegalArgumentException> { run.restore(full) }.message.orEmpty())
        assertEquals(weights, run.weights())
    }

    @Test
    fun two_tensors_with_the_same_id_are_refused_and_a_shared_layer_is_not() {
        val run = runOf(Chain(listOf(mlp(1), mlp(2))), sgd(0.01))
        val message = assertFailsWith<IllegalArgumentException> { run.checkpoint(0) }.message.orEmpty()
        assertTrue("model.MLP.hidden.weight" in message, message)

        val shared = BatchNormalization<FP32, Float>(numFeatures = 2, name = "norm")
        val checkpoint = runOf(Chain(listOf(shared, shared)), sgd(0.01)).checkpoint(0)
        assertEquals(setOf("model.norm.weight", "model.norm.bias"), checkpoint.parameters.keys.map { it.canonical }.toSet())
    }

    @Test
    fun an_optimizer_with_a_parameter_outside_the_model_is_refused() {
        val optimizer = adam(0.05)
        val run = runOf(mlp(1), optimizer)
        optimizer.addParameter(ModuleParameter.WeightParameter("stray", matrix(1, 1, 1)))
        assertTrue("'stray'" in assertFailsWith<IllegalArgumentException> { run.checkpoint(0) }.message.orEmpty())
    }

    @Test
    fun the_first_epoch_is_carried_into_the_reports() {
        val run = runOf(mlp(1), sgd(0.01))
        assertEquals(listOf(4, 5), run.epochs(ctx, batches, firstEpoch = 4).take(2).map { it.epoch }.toList())
        assertEquals(listOf(7, 7, 7, 8), run.steps(ctx, batches, firstEpoch = 7).take(4).map { it.epoch }.toList())
        assertFailsWith<IllegalArgumentException> { run.steps(ctx, batches, firstEpoch = 0) }
        assertFailsWith<IllegalArgumentException> { run.epochs(ctx, batches, firstEpoch = 0) }
    }

    @Test
    fun the_best_epoch_is_kept_and_restored() {
        val run = runOf(mlp(1), adam(0.05))
        val values = listOf(Double.NaN, 3.0, 1.0, 1.0, 2.0)
        val best = BestCheckpoint(run, include = CheckpointContent.TRAINING) { values[it.epoch - 1] }
        assertFailsWith<IllegalStateException> { best.restore() }

        val weights = ArrayList<List<List<Float>>>()
        run.epochs(ctx, batches).onEach { weights += run.weights() }.onEach(best::offer).take(5).toList()
        assertEquals(1.0, best.bestValue)
        assertEquals(3, best.checkpoint?.epoch, "a tie keeps the earlier epoch")
        assertEquals(3, best.restore().epoch)
        assertEquals(weights[2], run.weights())
    }

    @Test
    fun an_epoch_that_was_cut_short_is_not_the_best() {
        val run = runOf(mlp(1), sgd(0.01))
        val best = BestCheckpoint(run, include = CheckpointContent.WEIGHTS) { it.validation!!.loss!! }
        run.steps(ctx, batches)
            .stopWhen("enough") { it.epoch == 2 && it.step == 1 }
            .epochs { run.evaluate(ctx, batches) }
            .onEach(best::offer)
            .toList()
        assertEquals(1, best.checkpoint?.epoch)
    }

    @Test
    fun sixteen_bit_and_quantized_tensors_keep_their_form() {
        val bytes = sk.ainet.lang.tensor.data.Fp16DenseTensorData.fromFloatArray(Shape(2, 2), floatArrayOf(1f, 2f, 3f, 4f))
        val blocks = sk.ainet.lang.tensor.data.Q8_0BlockTensorData(Shape(1, 32), ByteArray(34) { it.toByte() })
        @Suppress("UNCHECKED_CAST")
        fun parameter(name: String, data: sk.ainet.lang.tensor.data.TensorData<*, *>) = ModuleParameter.WeightParameter(
            name,
            sk.ainet.lang.tensor.VoidOpsTensor(data as sk.ainet.lang.tensor.data.TensorData<FP32, Float>, FP32::class),
            trainable = false,
        )
        val layer = object : Module<FP32, Float>(), sk.ainet.lang.nn.topology.ModuleParameters<FP32, Float> {
            override val name = "layer"
            override val modules = emptyList<Module<FP32, Float>>()
            override val params = listOf(parameter("half", bytes), parameter("quantized", blocks))
        }
        val saved = runOf(layer, sgd(0.01)).checkpoint(0).parameters
        val half = saved.getValue(id("model.half")).data as sk.ainet.lang.tensor.data.Fp16DenseTensorData
        assertFalse(half.packedData === bytes.packedData)
        assertContentEquals(bytes.packedData, half.packedData)
        assertTrue(saved.getValue(id("model.quantized")).data === blocks, "quantized data is shared")
    }
}
