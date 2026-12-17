package sk.ainet.docs.samples

// tag::imports[]
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.training.EpochReport
import sk.ainet.lang.nn.training.epochs
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.tanh
import sk.ainet.lang.types.FP32
import kotlin.math.PI
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
// end::imports[]

// tag::data[]
class SineTraining {
    private val context = DirectCpuExecutionContext()

    // 64 questions from 0 to π/2, and the right answer to each
    private val questions = FloatArray(64) { it / 63f * (PI.toFloat() / 2) }
    private val answers = FloatArray(64) { sin(questions[it]) }

    private fun column(values: FloatArray) =
        context.fromFloatArray<FP32, Float>(Shape(values.size, 1), FP32::class, values)

    private val examples = column(questions) to column(answers)
// end::data[]

// tag::model[]
    private val trainingContext = DefaultGraphExecutionContext(
        baseOps = context.ops,
        phase = Phase.TRAIN,
        createTapeFactory = { _ -> DefaultGradientTape() },
    )

    private val random = Random(42)
    private val model = sequential<FP32, Float>(trainingContext) {
        input(1)
        dense(8) { weights { randn(std = 0.5f, random = random) } }
        activation { it.tanh() }
        dense(1) { weights { randn(std = 0.5f, random = random) } }
    }
// end::model[]

// tag::ask[]
    fun ask(x: Float): Float =
        model.forward(column(floatArrayOf(x)), context).data.copyToFloatArray().single()
// end::ask[]

// tag::run[]
    private val run = training<FP32, Float> {
        model { model }
        loss { MSELoss() }
        optimizer {
            adam(lr = 0.01).apply { model.trainableParameters().forEach { addParameter(it) } }
        }
    }
// end::run[]

// tag::train[]
    fun train(epochs: Int): List<EpochReport> = run
        .epochs(trainingContext, listOf(examples))
        .onEach {
            if (it.epoch == 1 || it.epoch % 250 == 0) println("epoch ${it.epoch}: off by ${rounded(sqrt(it.loss))}")
        }
        .take(epochs)
        .toList()
}
// end::train[]

// tag::main[]
private fun rounded(value: Number) = round(value.toDouble() * 1000) / 1000 + 0.0 // + 0.0 turns -0.0 into 0.0

fun main() {
    val lesson = SineTraining()
    val x = 0.8f // not one of the 64 examples
    println("before: ${rounded(lesson.ask(x))}, correct: ${rounded(sin(x))}")
    lesson.train(epochs = 1000)
    println("after: ${rounded(lesson.ask(x))}, correct: ${rounded(sin(x))}")
// end::main[]

// tag::outside[]
    val outside = PI.toFloat()
    println("outside: ${rounded(lesson.ask(outside))}, correct: ${rounded(sin(outside))}")
}
// end::outside[]
