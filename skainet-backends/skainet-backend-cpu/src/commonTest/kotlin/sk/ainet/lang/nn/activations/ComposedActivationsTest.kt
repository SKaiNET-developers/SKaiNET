package sk.ainet.lang.nn.activations

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.definition
import sk.ainet.lang.nn.dsl.hardSigmoid
import sk.ainet.lang.nn.dsl.hardSwish
import sk.ainet.lang.nn.dsl.mish
import sk.ainet.lang.nn.dsl.relu6
import sk.ainet.lang.nn.dsl.selu
import sk.ainet.lang.nn.dsl.softplus
import sk.ainet.lang.nn.network
import sk.ainet.lang.nn.topology.isDeclaredOnly
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.hardSigmoid
import sk.ainet.lang.tensor.hardSwish
import sk.ainet.lang.tensor.mish
import sk.ainet.lang.tensor.prelu
import sk.ainet.lang.tensor.relu6
import sk.ainet.lang.tensor.selu
import sk.ainet.lang.tensor.softplus
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * ReLU6, hard sigmoid, hard swish, softplus, Mish, SELU and PReLU against PyTorch: every case
 * of ground truth suite TS-018 ([ActivationsGroundTruth]), through the tensor function, the
 * module and the network DSL. The gradients of the suite are checked by the ground-truth
 * harness, on the JVM.
 */
class ComposedActivationsTest {

    private val ctx = CpuExecutionContext()

    // The tolerances the suite states: 1e-5 absolute, 1e-5 relative for the values far out.
    private val atol = 1e-5f
    private val rtol = 1e-5f

    private fun tensor(t: ActivationsGroundTruth.Tensor): Tensor<FP32, Float> =
        ctx.fromFloatArray(Shape(*t.shape), FP32::class, t.data.copyOf())

    private fun assertMatches(case: ActivationsGroundTruth.Case, actual: Tensor<FP32, Float>, via: String) {
        assertEquals(Shape(*case.result.shape), actual.shape, "${case.name} via $via: shape")
        val values = actual.data.copyToFloatArray()
        for (i in values.indices) {
            val expected = case.result.data[i]
            assertTrue(
                abs(expected - values[i]) <= atol + rtol * abs(expected),
                "${case.name} via $via [$i]: expected $expected, got ${values[i]}"
            )
        }
    }

    private fun beta(case: ActivationsGroundTruth.Case): Float = case.numbers["beta"]?.toFloat() ?: 1f

    private fun function(case: ActivationsGroundTruth.Case, x: Tensor<FP32, Float>): Tensor<FP32, Float> = context(ctx) {
            when (case.operation) {
                "relu6" -> x.relu6()
                "hardsigmoid" -> x.hardSigmoid()
                "hardswish" -> x.hardSwish()
                "softplus" -> x.softplus(beta(case))
                "mish" -> x.mish()
                "selu" -> x.selu()
                "prelu" -> x.prelu(tensor(case.inputs[1]))
                else -> error("TS-018 has a case for '${case.operation}', which this test does not know")
            }
    }

    private fun module(case: ActivationsGroundTruth.Case): Module<FP32, Float> = when (case.operation) {
        "relu6" -> ReLU6()
        "hardsigmoid" -> HardSigmoid()
        "hardswish" -> HardSwish()
        "softplus" -> Softplus(beta(case))
        "mish" -> Mish()
        "selu" -> SELU()
        "prelu" -> tensor(case.inputs[1]).let { PReLU(numParameters = it.shape.volume, initWeight = it) }
        else -> error("TS-018 has a case for '${case.operation}', which this test does not know")
    }

    @Test
    fun every_case_matches_through_the_tensor_function() {
        for (case in ActivationsGroundTruth.cases) {
            assertMatches(case, function(case, tensor(case.inputs[0])), "function")
        }
    }

    @Test
    fun every_case_matches_through_the_module() {
        for (case in ActivationsGroundTruth.cases) {
            assertMatches(case, module(case).forward(tensor(case.inputs[0]), ctx), "module")
        }
    }

    @Test
    fun the_suite_covers_every_activation() {
        assertEquals(
            setOf("relu6", "hardsigmoid", "hardswish", "softplus", "mish", "selu", "prelu"),
            ActivationsGroundTruth.cases.map { it.operation }.toSet()
        )
    }

    @Test
    fun the_network_dsl_has_an_entry_for_each_composed_activation() {
        val entries = mapOf<String, sk.ainet.lang.nn.dsl.NeuralNetworkDsl<FP32, Float>.() -> Unit>(
            "relu6_kinks" to { relu6() },
            "hard_sigmoid_kinks" to { hardSigmoid() },
            "hard_swish_kinks" to { hardSwish() },
            "softplus_kinks" to { softplus() },
            "softplus_beta2_kinks" to { softplus(beta = 2f) },
            "mish_kinks" to { mish() },
            "selu_kinks" to { selu() },
        )
        for ((name, entry) in entries) {
            val case = ActivationsGroundTruth.case(name)
            val model = definition<FP32, Float> {
                network(ctx) {
                    input(case.inputs[0].shape.last())
                    entry()
                }
            }
            assertMatches(case, model.forward(tensor(case.inputs[0]), ctx), "DSL")
        }
    }

    @Test
    fun softplus_stays_finite_and_keeps_a_large_input() {
        context(ctx) {
            val x = ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, floatArrayOf(-1000f, 88f, 1000f, 3e38f))
            val y = x.softplus().data.copyToFloatArray()
            // Not compared exactly: on JS a Float is computed in double precision, where
            // log(1 + exp(20)) is 20.000000002 and not 20.
            val expected = floatArrayOf(0f, 88f, 1000f, 3e38f)
            for (i in expected.indices) {
                assertTrue(abs(expected[i] - y[i]) <= rtol * abs(expected[i]), "[$i]: expected ${expected[i]}, got ${y[i]}")
            }
        }
    }

    @Test
    fun prelu_starts_at_its_init_value_and_owns_one_trainable_parameter() {
        val prelu = PReLU<FP32, Float>(numParameters = 3, init = 0.5f)
        assertEquals(1, prelu.params.size)
        assertTrue(prelu.params[0].isDeclaredOnly, "no tensor before the first forward pass")

        val x = ctx.fromFloatArray<FP32, Float>(Shape(1, 3, 2), FP32::class, floatArrayOf(-2f, 2f, -4f, 4f, -6f, 6f))
        val y = prelu.forward(x, ctx)
        assertEquals(listOf(-1f, 2f, -2f, 4f, -3f, 6f), y.data.copyToFloatArray().toList())

        assertFalse(prelu.params[0].isDeclaredOnly)
        assertEquals(Shape(3), prelu.params[0].value.shape)
        assertEquals(1, prelu.trainableParameters().size)
    }

    @Test
    fun prelu_rejects_slopes_that_do_not_match_the_channels() {
        val x = ctx.fromFloatArray<FP32, Float>(Shape(1, 3, 2), FP32::class, FloatArray(6))
        val e = assertFailsWith<IllegalArgumentException> { PReLU<FP32, Float>(numParameters = 2).forward(x, ctx) }
        assertTrue("2 slopes" in e.message!!, e.message)
    }

    @Test
    fun invalid_arguments_are_rejected() {
        assertFailsWith<IllegalArgumentException> { Softplus<FP32, Float>(beta = 0f) }
        assertFailsWith<IllegalArgumentException> { PReLU<FP32, Float>(numParameters = 0) }
        val two = ctx.fromFloatArray<FP32, Float>(Shape(2), FP32::class, floatArrayOf(0.1f, 0.2f))
        assertFailsWith<IllegalArgumentException> { PReLU(numParameters = 3, initWeight = two) }
    }
}
