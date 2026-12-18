package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.io.safetensors.loadCheckpoint
import sk.ainet.io.safetensors.loadWeights
import sk.ainet.io.safetensors.saveCheckpoint
import sk.ainet.io.safetensors.saveWeights
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.TrainingRunner
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.training.BestCheckpoint
import sk.ainet.lang.nn.training.CheckpointContent
import sk.ainet.lang.nn.training.EpochReport
import sk.ainet.lang.nn.training.checkpoint
import sk.ainet.lang.nn.training.epochs
import sk.ainet.lang.nn.training.evaluate
import sk.ainet.lang.nn.training.restore
import sk.ainet.lang.nn.training.steps
import sk.ainet.lang.nn.training.stopWhen
import sk.ainet.lang.nn.training.untilNoImprovement
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.tanh
import sk.ainet.lang.types.FP32
import kotlin.random.Random

/**
 * Saving a training run to a file and continuing it: a two-cluster task learned by an MLP `[2, 8, 1]`.
 * Used by the how-to page "Save and resume a training run".
 */
object CheckpointSample {

    private val trainFeatures = floatArrayOf(
        1.0f, 1.1f, 0.9f, 1.2f, 1.2f, 0.8f, 1.1f, 0.9f,
        -1.0f, -1.1f, -0.9f, -1.2f, -1.2f, -0.8f, -1.1f, -0.9f,
    )
    private val trainLabels = floatArrayOf(1f, 1f, 1f, 1f, -1f, -1f, -1f, -1f)
    private val validationFeatures = floatArrayOf(0.8f, 1.0f, 1.3f, 1.1f, -0.8f, -1.0f, -1.3f, -1.1f)
    private val validationLabels = floatArrayOf(1f, 1f, -1f, -1f)

    private val baseCtx = DirectCpuExecutionContext()

    private fun trainingContext() = DefaultGraphExecutionContext(
        baseOps = baseCtx.ops,
        phase = Phase.TRAIN,
        createTapeFactory = { _ -> DefaultGradientTape() },
    )

    private fun batch(features: FloatArray, labels: FloatArray) =
        baseCtx.fromFloatArray<FP32, Float>(Shape(labels.size, 2), FP32::class, features) to
            baseCtx.fromFloatArray<FP32, Float>(Shape(labels.size, 1), FP32::class, labels)

    private val train = listOf(batch(trainFeatures, trainLabels))
    private val validation = listOf(batch(validationFeatures, validationLabels))

    // tag::model[]
    /** The code that builds the model. A checkpoint fits only a model built by the same code. */
    private fun newModel(ctx: DefaultGraphExecutionContext): Module<FP32, Float> {
        val rng = Random(42)
        return sequential<FP32, Float>(ctx) {
            input(2)
            dense(8, id = "hidden") { weights { randn(std = 0.5f, random = rng) } }
            activation { it.tanh() }
            dense(1, id = "score") { weights { randn(std = 0.5f, random = rng) } }
            activation { it.tanh() }
        }
    }

    private fun newRun(model: Module<FP32, Float>): TrainingRunner<FP32, Float> = training<FP32, Float> {
        model { model }
        loss { MSELoss() }
        optimizer { adam(lr = 0.01).apply { model.trainableParameters().forEach { addParameter(it) } } }
    }
    // end::model[]

    /** Trains [epochs] epochs from the start. With a [file], the run is saved after every epoch. */
    fun train(epochs: Int, file: String? = null): List<EpochReport> {
        val ctx = trainingContext()
        val run = newRun(newModel(ctx))
        if (file == null) return run.epochs(ctx, train, validation).take(epochs).toList()
        // tag::save[]
        val history = run
            .epochs(ctx, train, validation)
            .onEach { if (it.complete) saveCheckpoint(file, run.checkpoint(it.epoch)) }
            .take(epochs)
            .toList()
        // end::save[]
        return history
    }

    /** Continues the run in [file] until epoch [lastEpoch], as a new process would. */
    fun resume(file: String, lastEpoch: Int): List<EpochReport> {
        // tag::resume[]
        val ctx = trainingContext()
        val run = newRun(newModel(ctx))                      // the same code as before

        val restored = run.restore(loadCheckpoint(file, ctx))
        restored.changedSettings.forEach { println("not as in the saved run: $it") }

        val history = run
            .epochs(ctx, train, validation, firstEpoch = restored.epoch + 1)
            .onEach { if (it.complete) saveCheckpoint(file, run.checkpoint(it.epoch)) }
            .take(lastEpoch - restored.epoch)
            .toList()
        // end::resume[]
        return history
    }

    /** A run that is ended inside epoch 3. Returns the epoch in [file] afterwards. */
    fun stopInsideAnEpoch(file: String): Int {
        val ctx = trainingContext()
        val run = newRun(newModel(ctx))
        val fourBatches = List(4) { train.single() }
        // tag::partial[]
        run.steps(ctx, fourBatches)
            .stopWhen("the step budget is used up") { it.epoch == 3 && it.step == 2 }
            .epochs()
            .onEach { if (it.complete) saveCheckpoint(file, run.checkpoint(it.epoch)) }
            .toList()
        // end::partial[]
        return loadCheckpoint(file, ctx).epoch
    }

    /**
     * Keeps the best epoch of a run and saves its weights to [file]. Returns the best validation loss and the
     * validation loss of a new model that loaded the file.
     */
    fun keepTheBest(file: String): Pair<Double, Double> {
        val ctx = trainingContext()
        val run = newRun(newModel(ctx))
        // tag::best[]
        val best = BestCheckpoint(run, include = CheckpointContent.WEIGHTS) { it.validation!!.loss!! }

        run.epochs(ctx, train, validation)
            .onEach(best::offer)
            .untilNoImprovement(patience = 5) { it.validation!!.loss!! }
            .take(300)
            .toList()

        saveCheckpoint(file, best.checkpoint!!)              // once, when the run has ended
        // end::best[]

        // tag::weights[]
        val model = newModel(ctx)                            // the same code, new weights
        loadWeights(file, model, ctx)
        // end::weights[]
        val loaded = newRun(model).evaluate(ctx, validation).loss!!
        return best.bestValue!! to loaded
    }

    /** Saves a finished model without its optimizer. Returns the answers of the model and of one that loaded [file]. */
    fun share(file: String): Pair<FloatArray, FloatArray> {
        val ctx = trainingContext()
        val run = newRun(newModel(ctx))
        run.epochs(ctx, train, validation).take(20).toList()
        val model = run.model
        // tag::share[]
        saveWeights(file, model, metadata = mapOf("task" to "two clusters"))
        // end::share[]
        val other = newModel(ctx)
        loadWeights(file, other, ctx)
        val question = validation.single().first
        return model.forward(question, ctx).data.copyToFloatArray() to other.forward(question, ctx).data.copyToFloatArray()
    }
}
