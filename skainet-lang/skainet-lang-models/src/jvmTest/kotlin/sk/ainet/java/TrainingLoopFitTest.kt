package sk.ainet.java

import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.loss.MSELoss
import sk.ainet.lang.nn.optim.sgd
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.operators.bind
import sk.ainet.lang.types.FP32
import java.util.function.Supplier
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** `TrainingLoop.fit`, the Java entry to the training run. It is called here as Java calls it. */
class TrainingLoopFitTest {

    private val ctx: DefaultGraphExecutionContext = run {
        val dataFactory = DenseTensorDataFactory()
        DefaultGraphExecutionContext(
            baseOps = DefaultCpuOps(dataFactory),
            phase = Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
        )
    }

    private fun scalar(value: Float): Tensor<FP32, Float> = ctx.full(Shape(1, 1), FP32::class, value)

    private fun model(): Module<FP32, Float> = object : Module<FP32, Float>() {
        val weight = ModuleParameter.WeightParameter<FP32, Float>(
            "w",
            scalar(10f).also { it.gradState.requiresGrad = true },
            true,
        )
        override val name: String = "one-weight"
        override val modules: List<Module<FP32, Float>> = emptyList()
        override val params: List<ModuleParameter<FP32, Float>> = listOf(weight)

        @Suppress("UNCHECKED_CAST")
        override fun forward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> =
            ctx.ops.matmul(input.bind(ctx), weight.value.bind(ctx)) as Tensor<FP32, Float>
    }

    private fun data(target: Float, batches: Int) =
        Supplier<Iterator<Pair<Tensor<*, *>, Tensor<*, *>>>> {
            List(batches) { scalar(1f) to scalar(target) }.iterator()
        }

    private fun loop(lr: Double) = TrainingLoop.builder()
        .model(model())
        .loss(MSELoss())
        .optimizer(sgd(lr = lr))
        .context(ctx)
        .build()

    @Test
    fun `fit returns one report per epoch up to the limit`() {
        val history = loop(lr = 0.1).fit(data(target = 5f, batches = 2), 3)

        assertEquals(listOf(1, 2, 3), history.map { it.epoch })
        assertTrue(history.all { it.steps == 2 && it.validation == null })
        assertTrue(history.zipWithNext().all { (a, b) -> b.loss < a.loss })
        assertNull(history.last().stoppedBy)
    }

    @Test
    fun `fit evaluates after every epoch and stops early on the validation loss`() {
        // The validation target differs from the training target, so the validation loss rises
        // once the weight has passed it: 10 falls towards 5, the validation wants 8.
        val history = loop(lr = 0.05).fit(data(target = 5f, batches = 1), data(target = 8f, batches = 1), 200, 2)

        assertTrue(history.size < 200, "ended after ${history.size} epochs")
        assertNotNull(history.last().stoppedBy)
        assertTrue(history.all { it.validation != null })
        val losses = history.map { it.validation!!.loss!! }
        assertEquals(history.size - 2, losses.indexOf(losses.min()) + 1)
    }
}
