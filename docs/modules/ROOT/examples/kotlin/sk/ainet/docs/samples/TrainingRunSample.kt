package sk.ainet.docs.samples

import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.optim.clipGradNorm
import sk.ainet.lang.nn.training.EpochReport
import sk.ainet.lang.nn.training.StepReport
import sk.ainet.lang.nn.training.epochFlow
import sk.ainet.lang.nn.training.epochs
import sk.ainet.lang.nn.training.evaluate
import sk.ainet.lang.nn.training.steps
import sk.ainet.lang.nn.training.stopWhen
import sk.ainet.lang.nn.training.untilNoImprovement
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.tanh
import sk.ainet.lang.types.FP32
import kotlin.random.Random

/**
 * A training run as a sequence of reports: a two-cluster task learned by an MLP `[2, 8, 1]`.
 * Used by the how-to page "Train a model and decide when to stop".
 */
object TrainingRunSample {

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

    private fun newRun(ctx: DefaultGraphExecutionContext) = run {
        val rng = Random(42)
        val model = sequential<FP32, Float>(ctx) {
            input(2)
            dense(8) { weights { randn(std = 0.5f, random = rng) } }
            activation { it.tanh() }
            dense(1) { weights { randn(std = 0.5f, random = rng) } }
            activation { it.tanh() }
        }
        // tag::run[]
        training<FP32, Float> {
            model { model }
            loss { MSELoss() }
            optimizer {
                // Clipping is part of the step, so it wraps the optimizer.
                adam(lr = 0.01).clipGradNorm(1.0)
                    .apply { model.trainableParameters().forEach { addParameter(it) } }
            }
        }
        // end::run[]
    }

    /** Epoch by epoch, with validation, early stopping and an epoch limit. */
    fun fit(): List<EpochReport> {
        val ctx = trainingContext()
        val run = newRun(ctx)
        val train = listOf(batch(trainFeatures, trainLabels))
        val validation = listOf(batch(validationFeatures, validationLabels))
        // tag::epochs[]
        val history: List<EpochReport> = run
            .epochs(ctx, train, validation)                  // nothing is trained yet
            .onEach { println("epoch ${it.epoch}: loss ${it.loss}, validation ${it.validation?.loss}") }
            .stopWhen("the loss is not finite") { !it.loss.isFinite() }
            .untilNoImprovement(patience = 5) { it.validation!!.loss!! }
            .take(300)                                       // the epoch limit
            .toList()                                        // trains, and is the history

        val last = history.last()
        println("ended after ${last.epoch} epochs: ${last.stoppedBy ?: "the epoch limit"}")
        // end::epochs[]
        return history
    }

    /** Epoch by epoch as a flow, for a program that shows the run while it trains. */
    suspend fun fitBesideAUserInterface(show: (EpochReport) -> Unit): List<EpochReport> {
        val ctx = trainingContext()
        val run = newRun(ctx)
        val train = listOf(batch(trainFeatures, trainLabels))
        val validation = listOf(batch(validationFeatures, validationLabels))
        // tag::flow[]
        val history: List<EpochReport> = run
            .epochFlow(ctx, train, validation)               // gives way after every step
            .onEach { report -> show(report) }               // a point in a chart, a progress bar
            .untilNoImprovement(patience = 5) { it.validation!!.loss!! }
            .take(300)
            .toList()                                        // suspends until the run has ended
        // end::flow[]
        return history
    }

    /** Step by step, ended inside an epoch. Returns the steps and the epochs made from them. */
    fun stopInsideAnEpoch(): Pair<List<StepReport>, List<EpochReport>> {
        val ctx = trainingContext()
        val run = newRun(ctx)
        val train = List(4) { batch(trainFeatures, trainLabels) }
        val seen = mutableListOf<StepReport>()
        // tag::steps[]
        val epochs = run
            .steps(ctx, train)
            .stopWhen("the step budget is used up") { it.epoch == 3 && it.step == 2 }
            .onEach { seen += it }
            .epochs { run.evaluate(ctx, train) }             // a partial epoch is not evaluated
            .toList()
        // end::steps[]
        return seen to epochs
    }
}
