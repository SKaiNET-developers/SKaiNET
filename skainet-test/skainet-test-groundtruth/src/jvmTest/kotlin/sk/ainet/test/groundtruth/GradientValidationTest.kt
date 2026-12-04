package sk.ainet.test.groundtruth

import org.junit.Test
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.trace.GraphSink
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** A context whose tape computes gradients, as the gradient check of the validator needs. */
internal fun gradientContext(): DefaultGraphExecutionContext {
    val dataFactory = DenseTensorDataFactory()
    val graph = DefaultComputeGraph()
    return DefaultGraphExecutionContext(
        baseOps = DefaultCpuOps(dataFactory),
        phase = Phase.TRAIN,
        tensorDataFactory = dataFactory,
        createTapeFactory = { _ -> DefaultGradientTape(true) },
        computeGraph = graph,
        baseSink = GraphSink(graph),
    )
}

/**
 * Cases with gradients built by hand, so the gradient check and the attention entry of the
 * harness are tested without Docker or generated fixtures. The expected values can be computed
 * by hand: for `multiply`, the gradient at one factor is the seed times the other factor.
 */
class GradientValidationTest {

    private val validator = GroundTruthValidator(gradientContext())

    private fun tensor(name: String, shape: Shape, vararg values: Float) =
        GroundTruthTensor(name, shape, values)

    /** `[1, 2, 3] * [4, 5, 6]` with the seed `[1, 0, -2]`. */
    private fun multiplyCase(
        gradients: Map<String, GroundTruthTensor>? = mapOf(
            "result" to tensor("grad_result", Shape(3), 1f, 0f, -2f),
            "input_0" to tensor("grad_input_0", Shape(3), 4f, 0f, -12f),
            "input_1" to tensor("grad_input_1", Shape(3), 1f, 0f, -6f),
        ),
    ) = GroundTruthTestCase(
        description = "hand-built",
        operationName = "multiply",
        inputs = mapOf(
            "input_0" to tensor("input_0", Shape(3), 1f, 2f, 3f),
            "input_1" to tensor("input_1", Shape(3), 4f, 5f, 6f),
        ),
        expectedOutput = tensor("result", Shape(3), 4f, 10f, 18f),
        expectedGradients = gradients,
    )

    @Test
    fun `the backward pass starts from the seed and is compared at every input`() {
        val result = validator.validate(multiplyCase(), validateGradients = true)
        assertTrue(result.success, result.toReport())
        assertEquals(setOf("input_0", "input_1"), result.gradientComparisons!!.keys)
    }

    @Test
    fun `a wrong gradient fails the case and names the input`() {
        val wrong = multiplyCase(
            mapOf(
                "result" to tensor("grad_result", Shape(3), 1f, 0f, -2f),
                "input_0" to tensor("grad_input_0", Shape(3), 4f, 0f, -12f),
                "input_1" to tensor("grad_input_1", Shape(3), 1f, 0f, -6.5f),
            )
        )
        val result = validator.validate(wrong, validateGradients = true)
        assertTrue(!result.success)
        assertTrue(result.forwardComparison.success, "the forward pass is right")
        assertTrue(result.gradientComparisons!!.getValue("input_0").success)
        assertEquals(1, result.gradientComparisons!!.getValue("input_1").mismatchCount)
        assertTrue("input_1: FAILED" in result.toReport(), result.toReport())
    }

    @Test
    fun `an input without a stored gradient is not checked`() {
        val oneGradient = multiplyCase(
            mapOf(
                "result" to tensor("grad_result", Shape(3), 1f, 0f, -2f),
                "input_1" to tensor("grad_input_1", Shape(3), 1f, 0f, -6f),
            )
        )
        val result = validator.validate(oneGradient, validateGradients = true)
        assertTrue(result.success, result.toReport())
        assertEquals(setOf("input_1"), result.gradientComparisons!!.keys)
    }

    @Test
    fun `gradients are checked only when asked for, and a case without gradients has none`() {
        assertNull(validator.validate(multiplyCase()).gradientComparisons)

        val result = validator.validate(multiplyCase(gradients = null), validateGradients = true)
        assertTrue(result.success, result.toReport())
        assertNull(result.gradientComparisons)
    }

    @Test
    fun `gradients without a seed fail the case`() {
        val noSeed = multiplyCase(mapOf("input_0" to tensor("grad_input_0", Shape(3), 4f, 0f, -12f)))
        val result = validator.validate(noSeed, validateGradients = true)
        assertTrue(!result.success)
        assertTrue("grad_result" in result.errorMessage!!, result.errorMessage)
    }

    @Test
    fun `a seed with another shape fails the case`() {
        val result = validator.validate(
            multiplyCase(mapOf("result" to tensor("grad_result", Shape(1, 3), 1f, 0f, -2f))),
            validateGradients = true,
        )
        assertTrue(!result.success)
        assertTrue("grad_result has shape" in result.errorMessage!!, result.errorMessage)
    }

    @Test
    fun `a gradient of a tensor that is not an input fails the case`() {
        val result = validator.validate(
            multiplyCase(
                mapOf(
                    "result" to tensor("grad_result", Shape(3), 1f, 0f, -2f),
                    "input_7" to tensor("grad_input_7", Shape(3), 0f, 0f, 0f),
                )
            ),
            validateGradients = true,
        )
        assertTrue(!result.success)
        assertTrue("input_7" in result.errorMessage!!, result.errorMessage)
    }

    @Test
    fun `a context without a gradient tape fails the case with its name`() {
        val eager = GroundTruthValidator(DirectCpuExecutionContext())
        val result = eager.validate(multiplyCase(), validateGradients = true)
        assertTrue(!result.success)
        assertTrue("TrainingExecutionContext" in result.errorMessage!!, result.errorMessage)
    }

    // ── attention ─────────────────────────────────────────────────────────────────────────────

    /**
     * One query, two keys, head dimension 1, scale 1: the scores are `q * k = [0, 0]`, so the
     * weights are `[0.5, 0.5]` and the result is the mean of the values, `2`.
     */
    private fun attentionCase(params: Map<String, Any> = mapOf("scale" to 1f), expected: Float = 2f) =
        GroundTruthTestCase(
            description = "hand-built",
            operationName = "scaled_dot_product_attention",
            inputs = mapOf(
                "input_0" to tensor("input_0", Shape(1, 1, 1, 1), 0f),
                "input_1" to tensor("input_1", Shape(1, 1, 2, 1), 1f, -1f),
                "input_2" to tensor("input_2", Shape(1, 1, 2, 1), 1f, 3f),
            ),
            expectedOutput = tensor("result", Shape(1, 1, 1, 1), expected),
            rawOpParams = params,
        )

    @Test
    fun `attention runs with the case's parameters`() {
        val plain = validator.validate(attentionCase())
        assertTrue(plain.success, plain.toReport())
        assertEquals(1f, plain.params.scale)

        // With one key that is not padding, the result is that key's value.
        val padded = validator.validate(attentionCase(mapOf("key_lengths" to listOf(1)), expected = 1f))
        assertTrue(padded.success, padded.toReport())
        assertEquals(listOf(1), padded.params.keyLengths)
    }

    @Test
    fun `attention parameters are read from the fixture's names`() {
        val params = attentionCase(
            mapOf("scale" to 0.5f, "causal" to 1, "key_lengths" to listOf(4, 2), "window" to 3, "right_context" to 1)
        ).resolvedParams()
        assertEquals(0.5f, params.scale)
        assertEquals(true, params.causal)
        assertEquals(listOf(4, 2), params.keyLengths)
        assertEquals(3, params.window)
        assertEquals(1, params.rightContext)

        val none = attentionCase(emptyMap()).resolvedParams()
        assertNull(none.scale)
        assertNull(none.causal)
        assertNull(none.keyLengths)
    }

    @Test
    fun `key lengths that do not match the batch fail the case`() {
        val result = validator.validate(attentionCase(mapOf("key_lengths" to listOf(1, 2))))
        assertTrue(!result.success)
        assertTrue("op.key_lengths" in result.errorMessage!!, result.errorMessage)
    }
}
