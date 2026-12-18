package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.heNormal
import sk.ainet.lang.nn.dsl.orthogonal
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.topology.assignTensorIds
import sk.ainet.lang.nn.training.epochs
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.relu
import sk.ainet.lang.tensor.tanh
import sk.ainet.lang.types.FP32
import kotlin.math.PI
import kotlin.math.sin

/** Default weights, seeds and named initializers. Used by the how-to page "Choose the initial weights". */
object InitialWeights {
    private val context = DirectCpuExecutionContext()

    /** The weights of the first dense layer of [model]. */
    fun firstWeights(model: Module<FP32, Float>): FloatArray =
        model.assignTensorIds("model").tensors.entries.first { it.key.canonical.endsWith(".weight") }
            .value.data.copyToFloatArray()

    fun default(): Module<FP32, Float> {
        // tag::default[]
        val model = sequential<FP32, Float>(context) {
            input(4)
            dense(16)                      // Glorot uniform weights, zero bias
            activation { it.tanh() }
            dense(3)
        }
        // end::default[]
        return model
    }

    fun seeded(): Module<FP32, Float> {
        // tag::seed[]
        val model = sequential<FP32, Float>(context, seed = 42) {
            input(4)
            dense(16)
            activation { it.tanh() }
            dense(3)
        }
        // end::seed[]
        return model
    }

    fun seededContext(): List<Module<FP32, Float>> {
        // tag::context[]
        val seeded = context.withSeed(42)
        val first = sequential<FP32, Float>(seeded) { input(4); dense(16) }
        val second = sequential<FP32, Float>(seeded) { input(4); dense(16) }   // other weights than first
        // end::context[]
        return listOf(first, second)
    }

    fun named(): Module<FP32, Float> {
        // tag::named[]
        val model = sequential<FP32, Float>(context, seed = 42) {
            input(4)
            dense(16) { weights { heNormal() } }       // before ReLU
            activation { it.relu() }
            dense(16) { weights { orthogonal() } }
            activation { it.relu() }
            dense(3) { weights { zeros() } }           // as before this default existed
        }
        // end::named[]
        return model
    }

    /** Trains a model that sets no weights on sin(x), on a seeded training context. Returns the loss of the first and of the last epoch. */
    fun trainWithDefaults(epochs: Int): Pair<Double, Double> {
        val questions = FloatArray(64) { it / 63f * (PI.toFloat() / 2) }
        fun column(values: FloatArray) = context.fromFloatArray<FP32, Float>(Shape(values.size, 1), FP32::class, values)
        val examples = column(questions) to column(FloatArray(64) { sin(questions[it]) })
        // tag::training[]
        val trainingContext = DefaultGraphExecutionContext(
            baseOps = context.ops,
            phase = Phase.TRAIN,
            createTapeFactory = { _ -> DefaultGradientTape() },
        ).withSeed(42)                                   // still a training context
        // end::training[]
        val model = sequential<FP32, Float>(trainingContext) {
            input(1)
            dense(8)
            activation { it.tanh() }
            dense(1)
        }
        val run = training<FP32, Float> {
            model { model }
            loss { MSELoss() }
            optimizer { adam(lr = 0.01).apply { model.trainableParameters().forEach { addParameter(it) } } }
        }
        val reports = run.epochs(trainingContext, listOf(examples)).take(epochs).toList()
        return reports.first().loss to reports.last().loss
    }
}
