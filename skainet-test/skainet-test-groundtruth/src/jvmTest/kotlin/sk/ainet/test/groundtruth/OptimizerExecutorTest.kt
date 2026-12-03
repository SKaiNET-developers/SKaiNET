package sk.ainet.test.groundtruth

import org.junit.Test
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Optimizer cases built by hand, so the optimizer path of the harness is tested without Docker
 * or generated fixtures. The expected values here are plain SGD, which can be computed by hand:
 * `value - lr * gradient`.
 */
class OptimizerExecutorTest {

    private val context = DirectCpuExecutionContext()
    private val executor = OptimizerExecutor(context)

    private fun tensor(name: String, shape: Shape, vararg values: Float) =
        GroundTruthTensor(name, shape, values)

    /** A value of two elements, two steps. With lr 0.1: [1, 2] -> [0.8, 2.1] -> [0.7, 2.1]. */
    private fun case(
        name: String = "optimizer.sgd",
        inputs: List<GroundTruthTensor> = listOf(
            // Out of order on purpose: the map's order must not matter.
            tensor("input_2", Shape(2), 1f, 0f),
            tensor("input_0", Shape(2), 1f, 2f),
            tensor("input_1", Shape(2), 2f, -1f),
        ),
        expected: GroundTruthTensor = tensor("result", Shape(2, 2), 0.8f, 2.1f, 0.7f, 2.1f),
        params: Map<String, Any> = mapOf("lr" to 0.1f),
    ) = GroundTruthTestCase(
        description = "hand-built",
        operationName = name,
        inputs = inputs.associateBy { it.name },
        expectedOutput = expected,
        rawOpParams = params,
    )

    @Test
    fun `gradients are applied in input order and every step is recorded`() {
        val optimizerCase = case().toOptimizerCase()!!

        assertEquals("sgd", optimizerCase.optimizerName)
        assertEquals("input_0", optimizerCase.start.name)
        assertEquals(listOf("input_1", "input_2"), optimizerCase.gradients.map { it.name })

        val actual = executor.execute(optimizerCase)
        assertEquals(Shape(2, 2), actual.shape)
        TensorAssertions.assertArrayClose(
            expected = floatArrayOf(0.8f, 2.1f, 0.7f, 2.1f),
            actual = actual.data,
            expectedShape = Shape(2, 2),
            actualShape = actual.shape,
            atol = ToleranceConfig.STRICT,
        )
    }

    @Test
    fun `the case's own tensors are not changed`() {
        val optimizerCase = case().toOptimizerCase()!!
        executor.execute(optimizerCase)
        assertEquals(listOf(1f, 2f), optimizerCase.start.data.toList())
        assertEquals(listOf(2f, -1f), optimizerCase.gradients[0].data.toList())
    }

    @Test
    fun `a parameter is read as the decimal the fixture was written from`() {
        // 0.1f is 0.100000001490116…; the reference ran with 0.1. With lr 1e6 a gradient of 1e-6
        // would show the difference only far below any tolerance, so the value is checked directly.
        val params = CaseParams("test", mapOf("lr" to 0.1f, "steps" to 3))
        assertEquals(0.1, params.double("lr"))
        assertEquals(3.0, params.double("steps"))
    }

    @Test
    fun `a tensor operation is not an optimizer case`() {
        assertNull(case(name = "relu").toOptimizerCase())
    }

    @Test
    fun `a case without a gradient fails`() {
        val testCase = case(inputs = listOf(tensor("input_0", Shape(2), 1f, 2f)))
        val e = assertFailsWith<IllegalArgumentException> { testCase.toOptimizerCase() }
        assertTrue("at least one gradient" in e.message!!, e.message)
    }

    @Test
    fun `a gap in the inputs fails`() {
        val testCase = case(
            inputs = listOf(tensor("input_0", Shape(2), 1f, 2f), tensor("input_2", Shape(2), 1f, 0f))
        )
        val e = assertFailsWith<IllegalArgumentException> { testCase.toOptimizerCase() }
        assertTrue("input_1 is missing" in e.message!!, e.message)
    }

    @Test
    fun `a gradient with another shape fails`() {
        val testCase = case(
            inputs = listOf(tensor("input_0", Shape(2), 1f, 2f), tensor("input_1", Shape(1, 2), 2f, -1f)),
            expected = tensor("result", Shape(1, 2), 0.8f, 2.1f),
        )
        val e = assertFailsWith<IllegalArgumentException> { testCase.toOptimizerCase() }
        assertTrue("input_1" in e.message!!, e.message)
    }

    @Test
    fun `a result that is not one value per step fails`() {
        val testCase = case(expected = tensor("result", Shape(2), 0.7f, 2.1f))
        val e = assertFailsWith<IllegalArgumentException> { testCase.toOptimizerCase() }
        assertTrue("after every step" in e.message!!, e.message)
    }

    @Test
    fun `an unknown optimizer fails with its name`() {
        val e = assertFailsWith<IllegalArgumentException> {
            executor.execute(case(name = "optimizer.lion").toOptimizerCase()!!)
        }
        assertTrue("lion" in e.message!!, e.message)
    }

    @Test
    fun `an unknown parameter fails with its name`() {
        val testCase = case(params = mapOf("lr" to 0.1f, "nesterov" to 1))
        val e = assertFailsWith<IllegalArgumentException> { executor.execute(testCase.toOptimizerCase()!!) }
        assertTrue("op.nesterov" in e.message!!, e.message)
    }

    @Test
    fun `a missing learning rate fails`() {
        val testCase = case(params = emptyMap())
        val e = assertFailsWith<IllegalArgumentException> { executor.execute(testCase.toOptimizerCase()!!) }
        assertTrue("op.lr" in e.message!!, e.message)
    }

    @Test
    fun `validate passes on the right values and fails on a wrong one`() {
        val right = executor.validate(case().toOptimizerCase()!!)
        assertTrue(right.success, right.toReport())

        val wrong = executor.validate(
            case(expected = tensor("result", Shape(2, 2), 0.8f, 2.1f, 0.7f, 2.2f)).toOptimizerCase()!!
        )
        assertTrue(!wrong.success, wrong.toReport())
        assertEquals(1, wrong.comparison!!.mismatchCount)
    }

    @Test
    fun `validate reports an unknown optimizer as a failed case`() {
        val result = executor.validate(case(name = "optimizer.lion").toOptimizerCase()!!)
        assertTrue(!result.success)
        assertTrue("lion" in result.errorMessage!!, result.errorMessage)
    }

    @Test
    fun `the operation validator points an optimizer case to validateOptimizer`() {
        val validator = GroundTruthValidator(context.ops, context.tensorDataFactory)

        val asOperation = validator.validate(case())
        assertTrue(!asOperation.success)
        assertTrue("validateOptimizer" in asOperation.errorMessage!!, asOperation.errorMessage)

        assertTrue(validator.validateOptimizer(case(), context).success)
    }
}
