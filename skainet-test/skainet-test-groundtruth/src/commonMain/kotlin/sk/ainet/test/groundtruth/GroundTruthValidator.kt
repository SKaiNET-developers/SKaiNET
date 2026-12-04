package sk.ainet.test.groundtruth

import sk.ainet.context.ExecutionContext
import sk.ainet.context.TrainingExecutionContext
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32

/**
 * Validates SKaiNET operations against PyTorch ground truth.
 *
 * Usage:
 * ```kotlin
 * val validator = GroundTruthValidator(cpuOps)
 *
 * // Validate a test case
 * val result = validator.validate(testCase)
 * assertTrue(result.success)
 *
 * // Validate with custom tolerance
 * validator.validate(testCase, tolerance = 1e-4f)
 *
 * // Assert (throws on failure)
 * validator.assertValid(testCase)
 * ```
 */
public class GroundTruthValidator(
    private val ops: TensorOps,
    private val dataFactory: TensorDataFactory = DenseTensorDataFactory(),
    /**
     * Needed by the operations that run a layer, see [OperationExecutor], and by the gradient
     * check, which needs a [TrainingExecutionContext] whose tape computes gradients.
     */
    private val context: ExecutionContext? = null
) {
    /** A validator for everything [context] can run, operations that run a layer included. */
    public constructor(context: ExecutionContext) : this(context.ops, context.tensorDataFactory, context)

    private val executor = OperationExecutor(ops, dataFactory, context)

    /**
     * Result of a validation run.
     */
    public data class ValidationResult(
        /** Whether the validation passed */
        val success: Boolean,

        /** The test case that was validated */
        val testCase: GroundTruthTestCase,

        /** Detailed comparison result for forward pass */
        val forwardComparison: ComparisonResult,

        /** Gradient comparison results (if gradients were validated) */
        val gradientComparisons: Map<String, ComparisonResult>? = null,

        /** Operation parameters used during validation */
        val params: OperationParams,

        /** Actual output tensor (for debugging) */
        val actualOutput: Tensor<FP32, Float>? = null,

        /** Error message if validation failed due to exception */
        val errorMessage: String? = null
    ) {
        /**
         * Generate a detailed report of the validation.
         */
        public fun toReport(): String {
            val sb = StringBuilder()
            sb.appendLine("=".repeat(60))
            sb.appendLine("Validation Report: ${testCase.description}")
            sb.appendLine("=".repeat(60))
            sb.appendLine("Operation: ${testCase.operationName}")
            sb.appendLine("Test Suite: ${testCase.testSuite ?: "N/A"}")
            sb.appendLine("Use Case: ${testCase.useCase ?: "N/A"}")
            sb.appendLine("Source: ${testCase.sourcePath ?: "N/A"}")
            sb.appendLine()

            if (errorMessage != null) {
                sb.appendLine("ERROR: $errorMessage")
                sb.appendLine()
            }

            sb.appendLine("Forward Pass: ${if (forwardComparison.success) "PASSED" else "FAILED"}")
            if (!forwardComparison.success) {
                sb.appendLine(forwardComparison.toErrorMessage())
            } else {
                sb.appendLine("  Max absolute difference: ${forwardComparison.maxAbsDiff}")
                sb.appendLine("  Max relative difference: ${forwardComparison.maxRelDiff}")
            }

            gradientComparisons?.let { grads ->
                sb.appendLine()
                sb.appendLine("Gradient Validation:")
                for ((inputName, comparison) in grads) {
                    val status = if (comparison.success) "PASSED" else "FAILED"
                    sb.appendLine("  $inputName: $status")
                    if (!comparison.success) {
                        sb.appendLine("    ${comparison.toErrorMessage()}")
                    }
                }
            }

            sb.appendLine()
            sb.appendLine("Overall: ${if (success) "PASSED" else "FAILED"}")
            sb.appendLine("=".repeat(60))

            return sb.toString()
        }
    }

    /**
     * Validate a ground truth test case.
     *
     * @param testCase The test case to validate
     * @param params Operation parameters (stride, padding, etc.) — defaults to
     *   [testCase]'s own `op.*` GGUF metadata ([GroundTruthTestCase.resolvedParams]),
     *   not an empty [OperationParams]; pass an explicit value to override.
     * @param tolerance Absolute tolerance for comparison (auto-selected if null)
     * @param rtol Relative tolerance for comparison
     * @param validateGradients Whether to also check the backward pass of a case that stores
     *   gradients (`grad_*`): the operation is recorded, the backward pass starts from
     *   `grad_result`, and what arrives at each input is compared with `grad_input_<i>`. Needs a
     *   validator created with a [TrainingExecutionContext]. A case without gradients is not
     *   affected.
     * @param gradientTolerance Absolute tolerance for the gradients
     */
    public fun validate(
        testCase: GroundTruthTestCase,
        params: OperationParams = testCase.resolvedParams(),
        tolerance: Float? = null,
        rtol: Float = 1e-5f,
        validateGradients: Boolean = false,
        gradientTolerance: Float = ToleranceConfig.GRADIENT
    ): ValidationResult {
        val atol = tolerance ?: ToleranceConfig.forOperation(testCase.operationName)

        try {
            // A metric case (SKEEP-009) is not a tensor operation and has its own path.
            require(!testCase.operationName.startsWith(METRIC_CASE_PREFIX)) {
                "'${testCase.operationName}' is a metric case: use validateMetric(testCase, ctx)"
            }
            require(!testCase.operationName.startsWith(OPTIMIZER_CASE_PREFIX)) {
                "'${testCase.operationName}' is an optimizer case: use validateOptimizer(testCase, ctx)"
            }

            // Execute the operation in SKaiNET
            val actualOutput = executor.execute(testCase, params)

            // Compare forward pass output
            val forwardComparison = TensorAssertions.compare(
                expected = testCase.expectedOutput,
                actual = actualOutput,
                atol = atol,
                rtol = rtol
            )

            // Optionally validate gradients
            val gradientComparisons = if (validateGradients && testCase.expectedGradients != null) {
                validateGradientsInternal(testCase, params, gradientTolerance, rtol)
            } else {
                null
            }

            val allGradientsPassed = gradientComparisons?.values?.all { it.success } ?: true
            val success = forwardComparison.success && allGradientsPassed

            return ValidationResult(
                success = success,
                testCase = testCase,
                forwardComparison = forwardComparison,
                gradientComparisons = gradientComparisons,
                params = params,
                actualOutput = actualOutput
            )

        } catch (e: Exception) {
            // Create a failed result with error message
            return ValidationResult(
                success = false,
                testCase = testCase,
                forwardComparison = ComparisonResult(
                    success = false,
                    maxAbsDiff = Float.MAX_VALUE,
                    maxRelDiff = Float.MAX_VALUE,
                    mismatchCount = testCase.expectedOutput.size,
                    totalElements = testCase.expectedOutput.size,
                    firstMismatchIndex = null,
                    firstMismatchExpected = null,
                    firstMismatchActual = null,
                    shapesMatch = false,
                    expectedShape = testCase.expectedOutput.shape,
                    actualShape = testCase.expectedOutput.shape
                ),
                params = params,
                errorMessage = "${e::class.simpleName}: ${e.message}"
            )
        }
    }

    /**
     * Validate a metric case (`general.name = "metric.<name>"`, SKEEP-009): the value against
     * the reference and the `reset()` contract. See [MetricExecutor.validate].
     *
     * @param ctx the execution context the metric is updated in
     * @param tolerance absolute tolerance for the value
     */
    public fun validateMetric(
        testCase: GroundTruthTestCase,
        ctx: ExecutionContext,
        tolerance: Double = MetricExecutor.DEFAULT_TOLERANCE
    ): MetricValidationResult {
        val case = requireNotNull(testCase.toMetricCase()) {
            "'${testCase.operationName}' is not a metric case: use validate(testCase)"
        }
        return MetricExecutor(ctx).validate(case, tolerance)
    }

    /**
     * Validate an optimizer case (`general.name = "optimizer.<name>"`): the value after every
     * step against the reference. See [OptimizerExecutor.validate].
     *
     * @param ctx the execution context the optimizer runs in
     */
    public fun validateOptimizer(
        testCase: GroundTruthTestCase,
        ctx: ExecutionContext,
        atol: Float = ToleranceConfig.STANDARD,
        rtol: Float = OptimizerExecutor.DEFAULT_RTOL
    ): OptimizerValidationResult {
        val case = requireNotNull(testCase.toOptimizerCase()) {
            "'${testCase.operationName}' is not an optimizer case: use validate(testCase)"
        }
        return OptimizerExecutor(ctx).validate(case, atol, rtol)
    }

    /**
     * Validate multiple test cases.
     */
    public fun validateAll(
        testCases: List<GroundTruthTestCase>,
        paramsProvider: (GroundTruthTestCase) -> OperationParams = { it.resolvedParams() },
        tolerance: Float? = null,
        rtol: Float = 1e-5f,
        validateGradients: Boolean = false,
        gradientTolerance: Float = ToleranceConfig.GRADIENT
    ): List<ValidationResult> {
        return testCases.map { testCase ->
            validate(testCase, paramsProvider(testCase), tolerance, rtol, validateGradients, gradientTolerance)
        }
    }

    /**
     * Validate and assert - throws if validation fails.
     */
    public fun assertValid(
        testCase: GroundTruthTestCase,
        params: OperationParams = testCase.resolvedParams(),
        tolerance: Float? = null,
        rtol: Float = 1e-5f
    ) {
        val result = validate(testCase, params, tolerance, rtol)
        if (!result.success) {
            throw AssertionError(result.toReport())
        }
    }

    /**
     * The backward pass of [testCase] against its stored gradients, for the loss
     * `sum(result * grad_result)`. Returns one comparison per `grad_input_<i>`.
     */
    private fun validateGradientsInternal(
        testCase: GroundTruthTestCase,
        params: OperationParams,
        atol: Float,
        rtol: Float
    ): Map<String, ComparisonResult> {
        val expected = requireNotNull(testCase.expectedGradients)
        val training = context as? TrainingExecutionContext
            ?: throw IllegalArgumentException(
                "Gradients need a validator created with a TrainingExecutionContext, found " +
                    (context?.let { it::class.simpleName } ?: "no context")
            )

        val seed = requireNotNull(expected[RESULT_GRADIENT]) {
            "The case stores gradients but no grad_result to start the backward pass from"
        }
        val inputGradients = expected - RESULT_GRADIENT
        val unknown = inputGradients.keys - testCase.inputs.keys
        require(unknown.isEmpty()) { "Gradients of tensors that are not inputs: ${unknown.sorted()}" }

        // An input without a stored gradient took no part in differentiation.
        val inputs = testCase.inputs.mapValues { (name, tensor) ->
            executor.createTensor(tensor).withRequiresGrad(name in inputGradients)
        }
        val sources = inputGradients.keys.map { inputs.getValue(it) }

        training.startRecording()
        val loss = try {
            val output = executor.executeOperation(testCase.operationName, inputs, params)
            require(output.shape == seed.shape) {
                "grad_result has shape ${seed.shape}, the result has ${output.shape}"
            }
            ops.sum(ops.multiply(output, executor.createTensor(seed)))
        } finally {
            training.stopRecording()
        }

        try {
            training.backward(listOf(loss), sources)
            return inputGradients.mapValues { (name, expectedGradient) ->
                val actual = requireNotNull(inputs.getValue(name).grad) {
                    "The backward pass left no gradient at $name"
                }
                TensorAssertions.compare(expectedGradient, actual, atol, rtol)
            }
        } finally {
            training.endStep()
        }
    }

    public companion object {
        /** Key of `grad_result` in [GroundTruthTestCase.expectedGradients]. */
        private const val RESULT_GRADIENT: String = "result"

        /**
         * Create a validator summary report for multiple results.
         */
        public fun summaryReport(results: List<ValidationResult>): String {
            val passed = results.count { it.success }
            val failed = results.size - passed

            val sb = StringBuilder()
            sb.appendLine("=".repeat(60))
            sb.appendLine("Ground Truth Validation Summary")
            sb.appendLine("=".repeat(60))
            sb.appendLine("Total tests: ${results.size}")
            sb.appendLine("Passed: $passed")
            sb.appendLine("Failed: $failed")
            if (results.isNotEmpty()) {
                val passRate = passed.toFloat() / results.size * 100
                sb.appendLine("Pass rate: ${((passRate * 10).toInt() / 10.0)}%")
            }
            sb.appendLine()

            if (failed > 0) {
                sb.appendLine("Failed tests:")
                results.filter { !it.success }.forEach { result ->
                    sb.appendLine("  - ${result.testCase.description}")
                    sb.appendLine("    ${result.testCase.sourcePath ?: "unknown source"}")
                    result.errorMessage?.let { sb.appendLine("    Error: $it") }
                }
            }

            sb.appendLine("=".repeat(60))
            return sb.toString()
        }
    }
}

/**
 * DSL extension for fluent test case validation.
 */
public fun GroundTruthTestCase.validateWith(
    ops: TensorOps,
    params: OperationParams = resolvedParams(),
    tolerance: Float? = null
): GroundTruthValidator.ValidationResult {
    return GroundTruthValidator(ops).validate(this, params, tolerance)
}

/**
 * DSL extension for asserting test case validity.
 */
public fun GroundTruthTestCase.assertValidWith(
    ops: TensorOps,
    params: OperationParams = resolvedParams(),
    tolerance: Float? = null
) {
    GroundTruthValidator(ops).assertValid(this, params, tolerance)
}
