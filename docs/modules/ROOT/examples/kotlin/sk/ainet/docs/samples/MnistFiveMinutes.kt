package sk.ainet.docs.samples

// tag::imports[]
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.data.mnist.MNIST
import sk.ainet.data.mnist.MNISTDataset
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.dsl.training
import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.metrics.accuracy
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.training.Batch
import sk.ainet.lang.nn.training.epochs
import sk.ainet.lang.nn.training.evaluate
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.relu
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
// end::imports[]

/**
 * The code of the tutorial "Train MNIST in five minutes": a `784 -> 128 -> 10` network that learns to read
 * handwritten digits. The page shows these functions as the reader's `Main.kt`.
 */
object MnistFiveMinutes {

    // tag::cpu[]
    val cpu = DirectCpuExecutionContext()        // does the calculations
    // end::cpu[]

    // tag::batches[]
    /** Images as batches: pixels as numbers from 0 to 1 in `[n, 784]`, labels as class numbers in `[n]`. */
    fun MNISTDataset.toBatches(ctx: ExecutionContext, batchSize: Int): List<Batch<FP32, Float>> =
        images.chunked(batchSize).map { chunk ->
            val pixels = FloatArray(chunk.size * 784)
            chunk.forEachIndexed { i, sample ->
                for (p in 0 until 784) pixels[i * 784 + p] = (sample.image[p].toInt() and 0xFF) / 255f
            }
            val labels = IntArray(chunk.size) { chunk[it].label.toInt() }
            ctx.fromFloatArray<FP32, Float>(Shape(chunk.size, 784), FP32::class, pixels) to
                ctx.fromIntArray<Int32, Int>(Shape(chunk.size), Int32::class, labels)
        }
    // end::batches[]

    // tag::train[]
    fun train(trainSet: MNISTDataset, testSet: MNISTDataset, epochCount: Int = 2): Module<FP32, Float> {
        val ctx = DefaultGraphExecutionContext(      // records the calculation, which the gradients need
            baseOps = cpu.ops,
            phase = Phase.TRAIN,
            createTapeFactory = { _ -> DefaultGradientTape() },
        )

        val model = sequential<FP32, Float>(ctx, seed = 42) {
            input(784)                    // 28 x 28 pixels
            dense(128)
            activation { it.relu() }
            dense(10)                     // one score for each digit
        }

        val run = training<FP32, Float> {
            model { model }
            loss { CrossEntropyLoss() }
            optimizer { adam(lr = 0.001).apply { model.trainableParameters().forEach { addParameter(it) } } }
        }

        run.epochs(ctx, trainSet.toBatches(cpu, batchSize = 64), testSet.toBatches(cpu, batchSize = 1000), listOf(accuracy()))
            .onEach { println("epoch ${it.epoch}: loss ${it.loss}, test accuracy ${it.validation?.metrics?.get("accuracy")}") }
            .take(epochCount)
            .toList()                     // the sequence is lazy: this line does the training

        return model
    }
    // end::train[]

    // tag::accuracy[]
    /** The share of the images of [set] that [model] reads correctly. */
    fun accuracyOn(model: Module<FP32, Float>, set: MNISTDataset): Double {
        return evaluate(model, cpu, set.toBatches(cpu, batchSize = 1000), metrics = listOf(accuracy()))
            .metrics.getValue("accuracy")
    }
    // end::accuracy[]

    // tag::predict[]
    /** The digit that [model] reads in the image number [index] of [set]. */
    fun predict(model: Module<FP32, Float>, set: MNISTDataset, index: Int): Int {
        val (image, _) = MNISTDataset(set.images.subList(index, index + 1)).toBatches(cpu, batchSize = 1).single()
        val scores = model.forward(image, cpu)
        return (0 until 10).maxBy { scores.data[0, it] }
    }
    // end::predict[]

    // tag::main[]
    suspend fun main() {
        val trainSet = MNIST.loadTrain()      // 60 000 images; the first run downloads about 11 MB
        val testSet = MNIST.loadTest()        // 10 000 images that the network never trains on

        val model = train(trainSet, testSet)
        println("test accuracy: ${accuracyOn(model, testSet)}")

        for (i in 0 until 5) {
            println("image $i: the network reads ${predict(model, testSet, i)}, the label is ${testSet.images[i].label}")
        }
    }
    // end::main[]
}
