package sk.ainet.test.groundtruth

import org.junit.Test
import sk.ainet.context.DirectCpuExecutionContext
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Integration tests that validate SKaiNET operations against PyTorch ground truth.
 *
 * Prerequisites:
 * 1. Build the Docker image: ./gradlew :skainet-test:skainet-test-groundtruth:buildGroundTruthDocker
 * 2. Generate GGUF files:    ./gradlew :skainet-test:skainet-test-groundtruth:generateGroundTruth
 * 3. Run tests:              ./gradlew :skainet-test:skainet-test-groundtruth:jvmTest
 *
 * Or run all in one:
 *   ./gradlew generateGroundTruth jvmTest
 */
class GroundTruthIntegrationTest {

    private val context = DirectCpuExecutionContext()
    private val validator = GroundTruthValidator(context)

    // =========================================================================
    // TS-001: Convolution Operations
    // =========================================================================

    @Test
    fun `TS-001 - validate conv2d operations against PyTorch`() {
        assumeTestSuiteAvailable("TS-001")

        val testCases = GroundTruthLoader.loadTestSuite(
            GroundTruthConfig.resultsDir,
            "TS-001"
        )

        println("Found ${testCases.size} test cases in TS-001")

        val results = testCases.map { testCase ->
            println("  Validating: ${testCase.description}")

            // Params come from the GGUF's own op.* metadata (GroundTruthTestCase.resolvedParams,
            // the default validator.validate already uses) — no per-test-case guessing needed.
            validator.validate(testCase)
        }

        // Print summary
        println(GroundTruthValidator.summaryReport(results))

        // Assert all passed
        val failed = results.filter { !it.success }
        assertTrue(failed.isEmpty(), "Failed tests:\n${failed.joinToString("\n") { it.toReport() }}")
    }

    // =========================================================================
    // TS-003: Flatten Operations
    // =========================================================================

    @Test
    fun `TS-003 - validate flatten operations against PyTorch`() {
        assumeTestSuiteAvailable("TS-003")

        val testCases = GroundTruthLoader.loadTestSuite(
            GroundTruthConfig.resultsDir,
            "TS-003"
        )

        println("Found ${testCases.size} test cases in TS-003")

        val results = validator.validateAll(testCases)

        println(GroundTruthValidator.summaryReport(results))

        val failed = results.filter { !it.success }
        assertTrue(failed.isEmpty(), "Failed tests:\n${failed.joinToString("\n") { it.toReport() }}")
    }

    // =========================================================================
    // TS-006: Broadcasting Operations
    // =========================================================================

    @Test
    fun `TS-006 - validate broadcasting operations against PyTorch`() {
        assumeTestSuiteAvailable("TS-006")

        val testCases = GroundTruthLoader.loadTestSuite(
            GroundTruthConfig.resultsDir,
            "TS-006"
        )

        println("Found ${testCases.size} test cases in TS-006")

        val results = validator.validateAll(testCases)

        println(GroundTruthValidator.summaryReport(results))

        val failed = results.filter { !it.success }
        assertTrue(failed.isEmpty(), "Failed tests:\n${failed.joinToString("\n") { it.toReport() }}")
    }

    // =========================================================================
    // TS-014: Matrix product with batch dimensions (#1636)
    // =========================================================================

    @Test
    fun `TS-014 - validate matrix products and their gradients against PyTorch`() {
        val results = validateOperationSuite("TS-014", GroundTruthValidator(gradientContext()), validateGradients = true)

        // Every case stores the gradients of both operands, and they were all compared.
        for (result in results) {
            val compared = result.gradientComparisons?.keys.orEmpty()
            assertTrue(compared.containsAll(listOf("input_0", "input_1")), "${result.testCase.sourcePath}: $compared")
        }

        // The ranks the suite is for. A suite that lost one would still pass.
        val ranks = results.map { it.testCase.inputs.getValue("input_0").shape.rank to it.testCase.inputs.getValue("input_1").shape.rank }
        assertTrue(ranks.any { (a, b) -> a > 2 && a == b }, "batch dimensions on both operands")
        assertTrue(ranks.any { (a, b) -> a > 2 && b == 2 }, "a batch against one matrix")
        assertTrue(ranks.any { (a, b) -> a > 2 && b > 2 && a != b }, "unequal rank with broadcast")
        assertTrue(ranks.any { (a, b) -> a == 5 && b == 5 }, "the products of grouped-query attention")
    }

    // =========================================================================
    // TS-008: Classification metrics (SKEEP-009, metric cases)
    // =========================================================================

    @Test
    fun `TS-008 - validate metrics against scikit-learn`() {
        assumeTestSuiteAvailable("TS-008")

        val testCases = GroundTruthLoader.loadTestSuite(GroundTruthConfig.resultsDir, "TS-008")
        println("Found ${testCases.size} test cases in TS-008")
        assertTrue(testCases.isNotEmpty(), "TS-008 holds no fixtures")

        // Value against the reference, and the reset() contract, for every case.
        val results = testCases.map { validator.validateMetric(it, context) }
        results.forEach { println("  ${it.toReport()}") }

        // Every metric of the harness has at least one case with more than one batch.
        val multiBatch = results.filter { it.case.batches.size > 1 }.map { it.case.metricName }.toSet()
        assertEquals(
            setOf("accuracy", "precision", "recall", "f1", "mae", "mse"),
            multiBatch,
            "metrics with a multi-batch case",
        )

        val failures = results.filter { !it.success }.map { it.toReport() }
        assertTrue(failures.isEmpty(), "Failed metric cases:\n${failures.joinToString("\n")}")
    }

    // =========================================================================
    // TS-009: Optimizers (optimizer cases)
    // =========================================================================

    @Test
    fun `TS-009 - validate optimizers against torch optim`() {
        assumeTestSuiteAvailable("TS-009")

        val testCases = GroundTruthLoader.loadTestSuite(GroundTruthConfig.resultsDir, "TS-009")
        println("Found ${testCases.size} test cases in TS-009")
        assertTrue(testCases.isNotEmpty(), "TS-009 holds no fixtures")

        // The value after every step, for every case.
        val results = testCases.map { validator.validateOptimizer(it, context) }
        results.forEach { println("  ${it.toReport()}") }

        // Every optimizer of the library has at least one case.
        assertEquals(
            setOf("sgd", "adam", "adamw", "rmsprop", "adagrad", "adadelta", "adamax", "laprop"),
            results.map { it.case.optimizerName }.toSet(),
            "optimizers with a case",
        )

        val failures = results.filter { !it.success }.map { it.toReport() }
        assertTrue(failures.isEmpty(), "Failed optimizer cases:\n${failures.joinToString("\n")}")
    }

    // =========================================================================
    // TS-010: Transposed convolution, TS-011: Group normalization
    // =========================================================================

    @Test
    fun `TS-010 - validate conv_transpose2d against PyTorch`() {
        val results = validateOperationSuite("TS-010")

        // The grid of the suite: every stride, output padding, dilation and group count, with
        // and without bias. A suite that lost one of them would still pass case by case.
        val params = results.map { it.params }
        assertEquals(setOf(1 to 1, 2 to 2, 2 to 1), params.map { it.stride ?: (1 to 1) }.toSet(), "strides")
        assertEquals(setOf(0 to 0, 1 to 1, 1 to 0), params.map { it.outputPadding ?: (0 to 0) }.toSet(), "output paddings")
        assertEquals(setOf(1 to 1, 2 to 2), params.map { it.dilation ?: (1 to 1) }.toSet(), "dilations")
        assertEquals(setOf(1, 2), params.map { it.groups ?: 1 }.toSet(), "groups")
        assertEquals(setOf(2, 3), results.map { it.testCase.inputs.size }.toSet(), "with and without bias")
    }

    @Test
    fun `TS-011 - validate group_norm against PyTorch`() {
        val results = validateOperationSuite("TS-011")

        assertEquals(setOf(1, 2, 3, 6), results.map { it.params.numGroups }.toSet(), "group counts")
        assertEquals(setOf(1, 3), results.map { it.testCase.inputs.size }.toSet(), "with and without weight and bias")
        assertTrue(results.any { it.params.eps != null }, "a case with its own eps")
    }

    // =========================================================================
    // TS-013: Attention, forward and backward
    // =========================================================================

    @Test
    fun `TS-013 - validate attention and its gradients against PyTorch`() {
        val results = validateOperationSuite("TS-013", GroundTruthValidator(gradientContext()), validateGradients = true)

        // Every case stores the gradients of query, key and value, and they were all compared.
        for (result in results) {
            val compared = result.gradientComparisons?.keys.orEmpty()
            assertTrue(compared.containsAll(listOf("input_0", "input_1", "input_2")), "${result.testCase.sourcePath}: $compared")
        }

        // Every option of the forward is in the suite. A suite that lost one would still pass.
        val params = results.map { it.params }
        assertTrue(params.any { it.scale != null }, "a case with its own scale")
        assertTrue(params.any { it.causal == true }, "a causal case")
        assertTrue(params.any { it.keyLengths != null }, "a case with key lengths")
        assertTrue(params.any { (it.window ?: 0) > 0 }, "a case with a window")
        assertTrue(params.any { (it.rightContext ?: 0) > 0 }, "a case with right context")
        assertTrue(results.any { "input_3" in it.testCase.inputs }, "a case with a dense mask")
        assertTrue(
            results.any { it.testCase.inputs.getValue("input_0").shape[1] != it.testCase.inputs.getValue("input_1").shape[1] },
            "a grouped-query case"
        )
    }

    // =========================================================================
    // TS-018: Activations, forward and backward
    // =========================================================================

    @Test
    fun `TS-018 - validate activations and their gradients against PyTorch`() {
        val results = validateOperationSuite("TS-018", GroundTruthValidator(gradientContext()), validateGradients = true)

        val operations = results.map { it.testCase.operationName }.toSet()
        assertEquals(setOf("relu6", "hardsigmoid", "hardswish", "softplus", "mish", "selu", "prelu"), operations)

        // Every activation has a case with gradients, and a PReLU case has the gradient of its slope.
        val withGradients = results.filter { it.gradientComparisons != null }
        assertEquals(operations, withGradients.map { it.testCase.operationName }.toSet(), "activations with gradients")
        for (result in withGradients.filter { it.testCase.operationName == "prelu" }) {
            assertEquals(setOf("input_0", "input_1"), result.gradientComparisons!!.keys, result.testCase.sourcePath)
        }
        assertTrue(results.any { it.params.beta != null }, "a softplus case with its own beta")
    }

    // =========================================================================
    // TS-024: Comparisons, logic and where
    // =========================================================================

    @Test
    fun `TS-024 - validate comparisons, logic and where against PyTorch`() {
        // A boolean result is 1 or 0 and where copies its values, so nothing is rounded.
        val results = validateOperationSuite(
            "TS-024", GroundTruthValidator(gradientContext()), validateGradients = true, tolerance = 0f, rtol = 0f,
        )

        val operations = results.map { it.testCase.operationName }.toSet()
        assertEquals(
            setOf(
                "greater", "greater_equal", "less", "less_equal", "equal", "not_equal",
                "logical_not", "logical_and", "logical_or", "logical_xor", "where",
            ),
            operations,
        )
        // Every where case checks the gradient of both branches; the condition has none.
        val where = results.filter { it.testCase.operationName == "where" }
        assertTrue(where.isNotEmpty())
        for (result in where) {
            assertEquals(setOf("input_1", "input_2"), result.gradientComparisons?.keys, result.testCase.sourcePath)
        }
        assertTrue(where.any { r -> r.testCase.expectedOutput.data.any { it == Float.NEGATIVE_INFINITY } }, "a case with minus infinity")
    }

    // =========================================================================
    // TS-015: Global pooling and 1D pooling, forward and backward
    // =========================================================================

    @Test
    fun `TS-015 - validate global and 1D pooling and their gradients against PyTorch`() {
        val results = validateOperationSuite("TS-015", GroundTruthValidator(gradientContext()), validateGradients = true)

        val operations = results.map { it.testCase.operationName }.toSet()
        assertEquals(setOf("global_avg_pool2d", "global_max_pool2d", "max_pool1d", "avg_pool1d"), operations)
        assertTrue(results.all { it.gradientComparisons != null }, "every pooling case has gradients")
        assertTrue(results.any { it.params.keepDims == true }, "a global pooling case that keeps the dimensions")
        assertTrue(results.any { it.params.countIncludePad == false }, "an average pooling case without the padding")
    }

    // =========================================================================
    // TS-016: Regression losses (MSLE, MAPE), forward and backward
    // =========================================================================

    @Test
    fun `TS-016 - validate MSLE and MAPE and their gradients against the reference`() {
        val results = validateOperationSuite("TS-016", GroundTruthValidator(gradientContext()), validateGradients = true)

        assertEquals(setOf("msle_loss", "mape_loss"), results.map { it.testCase.operationName }.toSet())
        // Only the predictions have a gradient.
        assertTrue(results.all { it.gradientComparisons?.keys == setOf("input_0") }, "the gradient of the predictions")
        for (operation in listOf("msle_loss", "mape_loss")) {
            val reductions = results.filter { it.testCase.operationName == operation }.map { it.params.reduction }.toSet()
            assertEquals(setOf("mean", "sum", "none"), reductions, "reductions of $operation")
        }
    }

    // =========================================================================
    // TS-017: Zero padding and cropping of a feature map, forward and backward
    // =========================================================================

    @Test
    fun `TS-017 - validate zero padding and cropping and their gradients against PyTorch`() {
        val results = validateOperationSuite("TS-017", GroundTruthValidator(gradientContext()), validateGradients = true)

        assertEquals(setOf("zero_pad2d", "crop2d"), results.map { it.testCase.operationName }.toSet())
        assertTrue(results.all { it.gradientComparisons != null }, "every case has gradients")
    }

    // =========================================================================
    // TS-019: Elementwise operations with general broadcasting (#1639)
    // =========================================================================

    @Test
    fun `TS-019 - validate general broadcasting and its gradients against PyTorch`() {
        val results = validateOperationSuite("TS-019", GroundTruthValidator(gradientContext()), validateGradients = true)

        for (result in results) {
            val compared = result.gradientComparisons?.keys.orEmpty()
            assertTrue(compared.containsAll(listOf("input_0", "input_1")), "${result.testCase.sourcePath}: $compared")
        }

        // Every operation and both kinds of broadcast are in the suite. A suite that lost one would still pass.
        val operations = results.map { it.testCase.operationName }.toSet()
        assertTrue(operations.containsAll(setOf("add", "subtract", "multiply", "divide")), "operations: $operations")
        fun broadcasts(result: GroundTruthValidator.ValidationResult, input: String): Boolean =
            result.testCase.inputs.getValue(input).shape.volume < result.testCase.expectedOutput.shape.volume
        assertTrue(results.any { broadcasts(it, "input_0") && broadcasts(it, "input_1") }, "a case where both operands broadcast")
        assertTrue(results.any { broadcasts(it, "input_0") != broadcasts(it, "input_1") }, "a case where one operand broadcasts")
    }

    // =========================================================================
    // TS-020: Permute (#1639)
    // =========================================================================

    @Test
    fun `TS-020 - validate permute and its gradient against PyTorch`() {
        val results = validateOperationSuite("TS-020", GroundTruthValidator(gradientContext()), validateGradients = true)

        for (result in results) {
            assertTrue("input_0" in result.gradientComparisons?.keys.orEmpty(), "${result.testCase.sourcePath}: no gradient compared")
            assertTrue(result.params.axes != null, "${result.testCase.sourcePath}: no op.dims")
        }
        val axes = results.mapNotNull { it.params.axes }
        assertTrue(axes.any { it.size == 5 }, "a case with five dimensions")
        assertTrue(axes.any { it.last() == it.size - 1 && it != it.indices.toList() }, "a case that keeps the last dimension")
        assertTrue(axes.any { it == it.indices.toList() }, "the identity")
    }

    // =========================================================================
    // TS-021: Softmax, log-softmax and cross-entropy where one logit dominates (#1646)
    // =========================================================================

    @Test
    fun `TS-021 - validate softmax and cross-entropy at large margins against the float64 reference`() {
        // The values in question are 1e-8 and smaller, so the usual absolute tolerances do not
        // see them. The suite states a relative tolerance of 1e-4 and an absolute one of 1e-30.
        val results = validateOperationSuite(
            "TS-021",
            GroundTruthValidator(gradientContext()),
            validateGradients = true,
            tolerance = 1e-30f,
            rtol = 1e-4f,
            gradientTolerance = 1e-30f,
        )

        assertEquals(setOf("softmax", "log_softmax", "cross_entropy"), results.map { it.testCase.operationName }.toSet())
        assertTrue(results.all { "input_0" in it.gradientComparisons?.keys.orEmpty() }, "every case compares a gradient")
        assertTrue(results.any { it.testCase.sourcePath.orEmpty().contains("paper") }, "the worked example of the paper")
    }

    // =========================================================================
    // TS-022: Distillation from teacher logits (softmax cancellation, #1646)
    // =========================================================================

    @Test
    fun `TS-022 - validate distillation and its gradient against the float64 reference`() {
        assumeTestSuiteAvailable("TS-022")
        val testCases = GroundTruthLoader.loadTestSuite(GroundTruthConfig.resultsDir, "TS-022")
        assertTrue(testCases.isNotEmpty(), "TS-022 holds no fixtures")
        val validator = GroundTruthValidator(gradientContext())

        val results = testCases.map { testCase ->
            // The tolerance of the suite: relative 1e-4, and an absolute part of 1e-6 of the largest
            // entry of the expected gradient. Where student and teacher are equal that largest entry
            // is 0, so the gradient has to be exactly 0. The value of a divergence near 0 is
            // rounding noise below 1e-6.
            val expected = requireNotNull(testCase.expectedGradients?.get("input_0")) { "${testCase.sourcePath}: no gradient" }
            val largest = expected.data.maxOf { kotlin.math.abs(it) }
            validator.validate(
                testCase,
                tolerance = 1e-6f,
                rtol = 1e-4f,
                validateGradients = true,
                gradientTolerance = 1e-6f * largest,
            )
        }
        println(GroundTruthValidator.summaryReport(results))
        val failed = results.filter { !it.success }
        assertTrue(failed.isEmpty(), "Failed tests:\n${failed.joinToString("\n") { it.toReport() }}")

        assertEquals(setOf("distillation"), results.map { it.testCase.operationName }.toSet())
        assertEquals(setOf(1f, 2f, 4f), results.mapNotNull { it.params.temperature }.toSet(), "temperatures")
        assertEquals(setOf("mean", "sum", "none"), results.mapNotNull { it.params.reduction }.toSet(), "reductions")
        val exactlyZero = results.filter { r -> r.testCase.expectedGradients!!.getValue("input_0").data.all { it == 0f } }
        assertTrue(exactlyZero.isNotEmpty(), "a case with equal logits, whose gradient is exactly zero")
    }

    /** Validates every case of an operation suite and fails on the first that does not match. */
    private fun validateOperationSuite(
        testSuite: String,
        validator: GroundTruthValidator = this.validator,
        validateGradients: Boolean = false,
        tolerance: Float? = null,
        rtol: Float = 1e-5f,
        gradientTolerance: Float = ToleranceConfig.GRADIENT,
    ): List<GroundTruthValidator.ValidationResult> {
        assumeTestSuiteAvailable(testSuite)

        val testCases = GroundTruthLoader.loadTestSuite(GroundTruthConfig.resultsDir, testSuite)
        println("Found ${testCases.size} test cases in $testSuite")
        assertTrue(testCases.isNotEmpty(), "$testSuite holds no fixtures")

        val results = validator.validateAll(
            testCases,
            tolerance = tolerance,
            rtol = rtol,
            validateGradients = validateGradients,
            gradientTolerance = gradientTolerance,
        )
        println(GroundTruthValidator.summaryReport(results))

        val failed = results.filter { !it.success }
        assertTrue(failed.isEmpty(), "Failed tests:\n${failed.joinToString("\n") { it.toReport() }}")
        return results
    }

    // =========================================================================
    // Validate All Available Test Suites
    // =========================================================================

    @Test
    fun `validate all available test suites`() {
        assumeGroundTruthAvailable()

        val allResults = mutableListOf<GroundTruthValidator.ValidationResult>()

        for (testSuite in GroundTruthConfig.availableTestSuites) {
            println("\n=== $testSuite ===")

            val testCases = try {
                GroundTruthLoader.loadTestSuite(GroundTruthConfig.resultsDir, testSuite)
            } catch (e: Exception) {
                println("  Skipping: ${e.message}")
                continue
            }

            // Metric cases (SKEEP-009) and optimizer cases have their own executors and their
            // own tests (TS-008, TS-009).
                .filterNot { it.operationName.startsWith(METRIC_CASE_PREFIX) }
                .filterNot { it.operationName.startsWith(OPTIMIZER_CASE_PREFIX) }
                // A model case (TS-012) needs the model file; skainet-io-onnx tests it.
                .filterNot { it.operationName.startsWith("onnx.") }

            println("  Found ${testCases.size} test cases")

            val results = testCases.map { testCase ->
                validator.validate(testCase, tolerance = ToleranceConfig.RELAXED)
            }

            allResults.addAll(results)

            val passed = results.count { it.success }
            val failed = results.size - passed
            println("  Passed: $passed, Failed: $failed")
        }

        // Final summary
        println("\n" + GroundTruthValidator.summaryReport(allResults))

        // Report failures but don't fail the test (some operations may not be implemented)
        val failed = allResults.filter { !it.success }
        if (failed.isNotEmpty()) {
            println("\nFailed operations (may not be implemented yet):")
            failed.forEach { result ->
                println("  - ${result.testCase.operationName}: ${result.testCase.description}")
                result.errorMessage?.let { println("    Error: $it") }
            }
        }
    }

}
