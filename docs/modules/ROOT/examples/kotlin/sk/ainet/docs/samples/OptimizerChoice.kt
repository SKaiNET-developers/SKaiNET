package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.Optimizer
import sk.ainet.lang.nn.optim.RmsPropOptimizer
import sk.ainet.lang.nn.optim.linearWarmupCosineDecay
import sk.ainet.lang.nn.optim.adadelta
import sk.ainet.lang.nn.optim.adagrad
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.optim.adamax
import sk.ainet.lang.nn.optim.ftrl
import sk.ainet.lang.nn.optim.laprop
import sk.ainet.lang.nn.optim.rmsprop
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.tanh
import sk.ainet.lang.types.FP32
import kotlin.random.Random

/**
 * The same small model trained with each optimizer of `sk.ainet.lang.nn.optim`: a two-cluster
 * task learned by an MLP `[2, 8, 1]`. Used by the how-to page "Choose an optimizer".
 */
object OptimizerChoice {

    /** Loss before the first step and after the last one. */
    data class Result(val firstLoss: Float, val lastLoss: Float)

    private val featuresFlat = floatArrayOf(
        1.0f, 1.1f, 0.9f, 1.2f, 1.2f, 0.8f, 1.1f, 0.9f,
        -1.0f, -1.1f, -0.9f, -1.2f, -1.2f, -0.8f, -1.1f, -0.9f,
    )
    private val labelsFlat = floatArrayOf(1f, 1f, 1f, 1f, -1f, -1f, -1f, -1f)

    // tag::choices[]
    val optimizers: Map<String, () -> Optimizer> = mapOf(
        "sgd" to { sgd(lr = 0.1, momentum = 0.9) },
        "adam" to { adam(lr = 0.01) },
        "rmsprop" to { rmsprop(lr = 0.01) },
        "adagrad" to { adagrad(lr = 0.1) },
        "adadelta" to { adadelta() },          // no learning rate to tune
        "adamax" to { adamax(lr = 0.01) },
        "laprop" to { laprop(lr = 0.01) },
        "ftrl" to { ftrl(lr = 0.1) },
    )
    // end::choices[]

    fun run(name: String, steps: Int = 150): Result {
        val n = labelsFlat.size
        val baseCtx = DirectCpuExecutionContext()
        val trainCtx = DefaultGraphExecutionContext(
            baseOps = baseCtx.ops,
            phase = Phase.TRAIN,
            createTapeFactory = { _ -> DefaultGradientTape() },
        )
        val rng = Random(42)
        val model = sequential<FP32, Float>(trainCtx) {
            input(2)
            dense(8) { weights { randn(std = 0.5f, random = rng) } }
            activation { it.tanh() }
            dense(1) { weights { randn(std = 0.5f, random = rng) } }
            activation { it.tanh() }
        }
        val x = baseCtx.fromFloatArray<FP32, Float>(Shape(n, 2), FP32::class, featuresFlat)
        val y = baseCtx.fromFloatArray<FP32, Float>(Shape(n, 1), FP32::class, labelsFlat)

        // tag::train[]
        val newOptimizer = optimizers.getValue(name)
        val runner = training<FP32, Float> {
            model { model }
            loss { MSELoss() }
            optimizer {
                // An optimizer updates the parameters it was given, so register the model's.
                newOptimizer().apply { model.trainableParameters().forEach { addParameter(it) } }
            }
        }

        var firstLoss = 0f
        var lastLoss = 0f
        repeat(steps) { step ->
            val loss = runner.step(trainCtx, x, y).data.get()
            if (step == 0) firstLoss = loss
            lastLoss = loss
        }
        // end::train[]
        return Result(firstLoss, lastLoss)
    }

    /** The learning rates a schedule gives an optimizer over a short run: first, peak, last. */
    fun scheduledLearningRates(): Triple<Double, Double, Double> {
        // tag::schedule[]
        val optimizer = RmsPropOptimizer(lr = 0.01)
        val schedule = linearWarmupCosineDecay(totalSteps = 1_000, warmupSteps = 100, peakLr = 0.01)
        val seen = ArrayList<Double>()
        for (step in 0 until 1_000) {
            optimizer.lr = schedule.lrAt(step)   // before each training step
            seen += optimizer.lr
        }
        // end::schedule[]
        return Triple(seen.first(), seen.max(), seen.last())
    }
}
