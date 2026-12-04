package sk.ainet.test.groundtruth

import org.junit.Test
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * `conv_transpose2d` and `group_norm` cases built by hand, so that these two paths of the
 * harness are tested without Docker or generated fixtures. The expected values can be
 * computed by hand.
 */
class LayerAndTransposedConvolutionCasesTest {

    private val context = DirectCpuExecutionContext()
    private val validator = GroundTruthValidator(context)

    private fun tensor(name: String, shape: Shape, vararg values: Float) =
        GroundTruthTensor(name, shape, values)

    private fun case(
        operation: String,
        inputs: List<GroundTruthTensor>,
        expected: GroundTruthTensor,
        params: Map<String, Any> = emptyMap(),
    ) = GroundTruthTestCase(
        description = "hand-built",
        operationName = operation,
        inputs = inputs.associateBy { it.name },
        expectedOutput = expected,
        rawOpParams = params,
    )

    private val twoByTwo = tensor("input_0", Shape(1, 1, 2, 2), 1f, 2f, 3f, 4f)

    @Test
    fun `conv_transpose2d with the defaults of the reference`() {
        // A kernel of ones, stride 1: every input value is added to a 2x2 window.
        val result = validator.validate(
            case(
                "conv_transpose2d",
                listOf(twoByTwo, tensor("input_1", Shape(1, 1, 2, 2), 1f, 1f, 1f, 1f)),
                tensor("result", Shape(1, 1, 3, 3), 1f, 3f, 2f, 4f, 10f, 6f, 3f, 7f, 4f),
            )
        )
        assertTrue(result.success, result.toReport())
    }

    @Test
    fun `conv_transpose2d reads stride, output padding, dilation and bias from the case`() {
        // Stride 2 with a 1x1 kernel of 1 puts the input on every second position; output
        // padding 1 adds a row and a column, and the bias is added everywhere.
        val testCase = case(
            "conv_transpose2d",
            listOf(
                twoByTwo,
                tensor("input_1", Shape(1, 1, 1, 1), 1f),
                tensor("input_2", Shape(1), 0.5f),
            ),
            tensor(
                "result", Shape(1, 1, 4, 4),
                1.5f, 0.5f, 2.5f, 0.5f,
                0.5f, 0.5f, 0.5f, 0.5f,
                3.5f, 0.5f, 4.5f, 0.5f,
                0.5f, 0.5f, 0.5f, 0.5f,
            ),
            params = mapOf("stride" to listOf(2, 2), "output_padding" to listOf(1, 1), "dilation" to 1, "groups" to 1),
        )
        assertEquals(1 to 1, testCase.resolvedParams().outputPadding)

        val result = validator.validate(testCase)
        assertTrue(result.success, result.toReport())

        // Without the output padding the shape is 3x3, so the case must fail.
        val without = validator.validate(testCase.copy(rawOpParams = mapOf("stride" to listOf(2, 2))))
        assertTrue(!without.success)
    }

    @Test
    fun `group_norm without weight and bias`() {
        // Two groups of two: each has mean +-0.5 around its centre and a variance of 0.25,
        // so every value becomes +-0.5 / sqrt(0.25 + 1e-5).
        val result = validator.validate(
            case(
                "group_norm",
                listOf(tensor("input_0", Shape(1, 4), 1f, 2f, 3f, 4f)),
                tensor("result", Shape(1, 4), -0.99998f, 0.99998f, -0.99998f, 0.99998f),
                params = mapOf("num_groups" to 2),
            )
        )
        assertTrue(result.success, result.toReport())
    }

    @Test
    fun `group_norm takes weight, bias and eps from the case`() {
        // eps 0.75 gives a denominator of sqrt(0.25 + 0.75) = 1: the normalized values are
        // +-0.5, times the weight of the channel, plus its bias.
        val testCase = case(
            "group_norm",
            listOf(
                tensor("input_0", Shape(1, 4), 1f, 2f, 3f, 4f),
                tensor("input_1", Shape(4), 2f, 2f, 4f, 4f),
                tensor("input_2", Shape(4), 1f, 1f, 0f, 0f),
            ),
            tensor("result", Shape(1, 4), 0f, 2f, -2f, 2f),
            params = mapOf("num_groups" to 2, "eps" to 0.75f),
        )
        assertEquals(0.75, testCase.resolvedParams().eps)

        val result = validator.validate(testCase)
        assertTrue(result.success, result.toReport())
    }

    @Test
    fun `eps is read as the decimal the fixture was written from`() {
        val testCase = case(
            "group_norm",
            listOf(tensor("input_0", Shape(1, 4), 1f, 2f, 3f, 4f)),
            tensor("result", Shape(1, 4), 0f, 0f, 0f, 0f),
            params = mapOf("num_groups" to 2, "eps" to 1e-5f),
        )
        assertEquals(1e-5, testCase.resolvedParams().eps)
    }

    @Test
    fun `group_norm without the number of groups fails with its name`() {
        val result = validator.validate(
            case(
                "group_norm",
                listOf(tensor("input_0", Shape(1, 4), 1f, 2f, 3f, 4f)),
                tensor("result", Shape(1, 4), 0f, 0f, 0f, 0f),
            )
        )
        assertTrue(!result.success)
        assertTrue("op.num_groups" in result.errorMessage!!, result.errorMessage)
    }

    @Test
    fun `group_norm with a weight but no bias fails`() {
        val result = validator.validate(
            case(
                "group_norm",
                listOf(
                    tensor("input_0", Shape(1, 4), 1f, 2f, 3f, 4f),
                    tensor("input_1", Shape(4), 1f, 1f, 1f, 1f),
                ),
                tensor("result", Shape(1, 4), 0f, 0f, 0f, 0f),
                params = mapOf("num_groups" to 2),
            )
        )
        assertTrue(!result.success)
        assertTrue("a weight and a bias" in result.errorMessage!!, result.errorMessage)
    }

    @Test
    fun `a validator without a context names what group_norm needs`() {
        val withoutContext = GroundTruthValidator(context.ops, context.tensorDataFactory)
        val result = withoutContext.validate(
            case(
                "group_norm",
                listOf(tensor("input_0", Shape(1, 4), 1f, 2f, 3f, 4f)),
                tensor("result", Shape(1, 4), 0f, 0f, 0f, 0f),
                params = mapOf("num_groups" to 2),
            )
        )
        assertTrue(!result.success)
        assertTrue("execution context" in result.errorMessage!!, result.errorMessage)
    }
}
