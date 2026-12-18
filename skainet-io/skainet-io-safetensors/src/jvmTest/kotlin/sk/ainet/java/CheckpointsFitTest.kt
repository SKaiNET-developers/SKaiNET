package sk.ainet.java

import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.adam
import sk.ainet.lang.nn.training.EpochReport
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.tanh
import sk.ainet.lang.types.FP32
import java.io.File
import java.util.function.Consumer
import java.util.function.Supplier
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** A run saved from `TrainingLoop.fit` and continued with [Checkpoints]. It is called here as Java calls it. */
class CheckpointsFitTest {

    private val ctx: DefaultGraphExecutionContext = run {
        val dataFactory = DenseTensorDataFactory()
        DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    private val data = Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>> {
        val x = ctx.fromFloatArray<FP32, Float>(Shape(4, 2), FP32::class, floatArrayOf(1f, 1f, 1f, -1f, -1f, 1f, -1f, -1f))
        val y = ctx.fromFloatArray<FP32, Float>(Shape(4, 1), FP32::class, floatArrayOf(1f, 0.5f, -0.5f, -1f))
        listOf<Pair<Tensor<*, *>, Tensor<*, *>>>(x to y).iterator()
    }

    /** A new loop with the same first weights, as a new process has it. */
    private fun newLoop(hidden: Int = 4): TrainingLoop {
        val rng = Random(7)
        val model: Module<FP32, Float> = sequential<FP32, Float>(ctx) {
            input(2)
            dense(hidden, id = "hidden") { weights { randn(std = 0.5f, random = rng) } }
            activation { it.tanh() }
            dense(1, id = "score") { weights { randn(std = 0.5f, random = rng) } }
        }
        return TrainingLoop.builder().model(model).loss(MSELoss()).optimizer(adam(lr = 0.05)).context(ctx).build()
    }

    private fun withFile(block: (String) -> Unit) {
        val directory = File.createTempFile("checkpoints", "").also { it.delete(); it.mkdir() }
        try {
            block(File(directory, "run.safetensors").path)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun `a run saved after every epoch continues in a new loop as if it had not stopped`() = withFile { file ->
        val uninterrupted = newLoop().fit(data, null, 10, 0)

        val first = newLoop()
        val saved = ArrayList<Int>()
        val firstHalf = first.fit(data, null, 5, 0, 1, Consumer<EpochReport> {
            Checkpoints.save(file, first, it.epoch)
            saved += it.epoch
        })
        assertEquals(listOf(1, 2, 3, 4, 5), saved)

        val second = newLoop()
        val restored = Checkpoints.restore(file, second)
        assertEquals(5, restored.epoch)
        assertTrue(restored.optimizerRestored)
        val secondHalf = second.fit(data, null, 10 - restored.epoch, 0, restored.epoch + 1, null)

        assertEquals(listOf(6, 7, 8, 9, 10), secondHalf.map { it.epoch })
        assertEquals(uninterrupted.map { it.loss }, (firstHalf + secondHalf).map { it.loss })
    }

    @Test
    fun `the callback sees every epoch before the next one starts and early stopping still ends the run`() {
        val loop = newLoop()
        val seen = ArrayList<Int>()
        val history = loop.fit(data, data, 500, 2, 3, Consumer<EpochReport> { seen += it.epoch })

        assertEquals(3, history.first().epoch)
        assertEquals(history.map { it.epoch }, seen)
        assertTrue(history.size < 500, "ended after ${history.size} epochs")
    }

    @Test
    fun `a file that does not fit is refused and the first epoch must be at least 1`() = withFile { file ->
        Checkpoints.save(file, newLoop(), 1)

        val error = assertFailsWith<IllegalArgumentException> { Checkpoints.restore(file, newLoop(hidden = 8)) }
        assertTrue("model.hidden.weight" in error.message!!, error.message)
        assertFailsWith<IllegalArgumentException> { newLoop().fit(data, null, 1, 0, 0, null) }
    }
}
