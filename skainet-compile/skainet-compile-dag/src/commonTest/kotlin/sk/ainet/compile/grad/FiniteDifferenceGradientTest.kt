package sk.ainet.compile.grad

import kotlin.test.Test
import kotlin.test.assertTrue
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.tensor.mean
import sk.ainet.lang.tensor.sum
import sk.ainet.lang.tensor.relu
import sk.ainet.lang.tensor.plus
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.tensor.*
import sk.ainet.tape.ExecutionTape
import sk.ainet.lang.graph.forTraining
import sk.ainet.context.CpuExecutionContext

class FiniteDifferenceGradientTest {

    private fun fbuf(t: Tensor<FP32, Float>): FloatArray = (t.data as FloatArrayTensorData<FP32>).buffer

    private fun approxEqual(a: FloatArray, b: FloatArray, tol: Float = 1e-3f): Boolean {
        if (a.size != b.size) return false
        for (i in a.indices) {
            if (kotlin.math.abs(a[i] - b[i]) > tol) return false
        }
        return true
    }

    private fun createTrainCtx(): RecordingExecutionContext {
        val dataFactory = DenseTensorDataFactory()
        return CpuExecutionContext(tensorDataFactory = dataFactory).forTraining()
    }

    @Test
    fun add_gradient_matches_finite_difference() {
        val trainCtx = createTrainCtx()

        context(trainCtx) {
            val a = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1f, 2f, 3f)).withRequiresGrad()
            val b = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(0.5f, -1f, 2f))

            val pair1 = trainCtx.record {
                val out = a + b
                out.mean()
            }
            val tape = pair1.first as DefaultGradientTape
            val loss = pair1.second

            // Backward: compute grads d(loss)/d(a)
            tape.computeGradients(targets = listOf(loss), sources = listOf(a))

            val analytic = fbuf(a.grad!!)

            // Finite differences
            val eps = 1e-3f
            val baseA0 = fbuf(a)
            val num = FloatArray(baseA0.size)
            for (i in baseA0.indices) {
                val plus = baseA0.copyOf(); plus[i] = plus[i] + eps
                val minus = baseA0.copyOf(); minus[i] = minus[i] - eps
                val aPlus = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, plus)
                val aMinus = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, minus)
                val lPlus = fbuf((aPlus + b).mean())[0]
                val lMinus = fbuf((aMinus + b).mean())[0]
                num[i] = (lPlus - lMinus) / (2 * eps)
            }

            assertTrue(approxEqual(analytic, num, tol = 5e-2f))
        }
    }

    @Test
    fun relu_gradient_nonneg() {
        val trainCtx = createTrainCtx()

        context(trainCtx) {
            val a = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(-1f, 0f, 2f)).withRequiresGrad()
            val pair2 = trainCtx.record { a.relu().sum() }
            val tape2 = pair2.first as DefaultGradientTape
            val loss2 = pair2.second
        
            tape2.computeGradients(targets = listOf(loss2), sources = listOf(a))
            val g = fbuf(a.grad!!)
            println("[DEBUG_LOG] ReLU input: ${fbuf(a).joinToString()}")
            println("[DEBUG_LOG] ReLU output: ${fbuf(a.relu()).joinToString()}")
            println("[DEBUG_LOG] ReLU grad: ${g.joinToString()}")
            // Allow 0 or 1 at boundary depending on implementation; ensure non-negative and g[2] approx 1
            assertTrue(g[0] == 0f && g[1] >= 0f && kotlin.math.abs(g[2] - 1f) < 1e-3)
        }
    }

    @Test
    fun matmul_gradient_matches_finite_difference() {
        val trainCtx = createTrainCtx()

        context(trainCtx) {
            // y = A * B, loss = sum(y)
            // dL/dA = B^T
            val a = trainCtx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, floatArrayOf(1f, 2f, 3f, 4f)).withRequiresGrad()
            val b = trainCtx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, floatArrayOf(0.5f, 0.1f, -0.2f, 0.8f))

            val pair = trainCtx.record {
                val out = a.matmul(b)
                out.sum()
            }
            val tape = pair.first as DefaultGradientTape
            val loss = pair.second
            tape.computeGradients(targets = listOf(loss), sources = listOf(a))

            val analytic = fbuf(a.grad!!)

            // Finite differences
            val eps = 1e-3f
            val baseA = fbuf(a)
            val num = FloatArray(baseA.size)
            for (i in baseA.indices) {
                val plus = baseA.copyOf(); plus[i] += eps
                val minus = baseA.copyOf(); minus[i] -= eps
                val aPlus = trainCtx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, plus)
                val aMinus = trainCtx.fromFloatArray<FP32, Float>(Shape(2, 2), FP32::class, minus)
                val lPlus = fbuf(aPlus.matmul(b).sum())[0]
                val lMinus = fbuf(aMinus.matmul(b).sum())[0]
                num[i] = (lPlus - lMinus) / (2 * eps)
            }

            assertTrue(approxEqual(analytic, num, tol = 1e-2f))
        }
    }

    @Test
    fun mul_div_gradient_matches_finite_difference() {
        val trainCtx = createTrainCtx()

        val a = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1f, 2f, 3f)).withRequiresGrad()
        val b = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(2f, 4f, 8f)).withRequiresGrad()

        // Test Mul: out = a * b
        val pairMul = trainCtx.record { (a * b).sum() }
        val tapeMul = pairMul.first as DefaultGradientTape
        tapeMul.computeGradients(targets = listOf(pairMul.second), sources = listOf(a, b))
        
        val gradA_mul = fbuf(a.grad!!)
        val gradB_mul = fbuf(b.grad!!)
        
        assertTrue(approxEqual(gradA_mul, floatArrayOf(2f, 4f, 8f)))
        assertTrue(approxEqual(gradB_mul, floatArrayOf(1f, 2f, 3f)))
        
        a.zeroGrad()
        b.zeroGrad()

        // Test Div: out = a / b
        val pairDiv = trainCtx.record { (a / b).sum() }
        val tapeDiv = pairDiv.first as DefaultGradientTape
        tapeDiv.computeGradients(targets = listOf(pairDiv.second), sources = listOf(a, b))
        
        val gradA_div = fbuf(a.grad!!)
        val gradB_div = fbuf(b.grad!!)
        
        // d(a/b)/da = 1/b
        assertTrue(approxEqual(gradA_div, floatArrayOf(1/2f, 1/4f, 1/8f)))
        // d(a/b)/db = -a/b^2
        assertTrue(approxEqual(gradB_div, floatArrayOf(-1/4f, -2/16f, -3/64f)))
    }

    @Test
    fun sqrt_gradient_matches_finite_difference() {
        val trainCtx = createTrainCtx()

        context(trainCtx) {
            val a = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(1f, 4f, 9f)).withRequiresGrad()
            val pair = trainCtx.record { a.sqrt().sum() }
            val tape = pair.first as DefaultGradientTape
            val loss = pair.second
        
            tape.computeGradients(targets = listOf(loss), sources = listOf(a))
            val analytic = fbuf(a.grad!!)

            // Finite differences
            val eps = 1e-3f
            val baseA = fbuf(a)
            val num = FloatArray(baseA.size)
            for (i in baseA.indices) {
                val plus = baseA.copyOf(); plus[i] += eps
                val minus = baseA.copyOf(); minus[i] -= eps
                val aPlus = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, plus)
                val aMinus = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, minus)
                val lPlus = fbuf(aPlus.sqrt().sum())[0]
                val lMinus = fbuf(aMinus.sqrt().sum())[0]
                num[i] = (lPlus - lMinus) / (2 * eps)
            }

            assertTrue(approxEqual(analytic, num, tol = 1e-2f))
        }
    }

    @Test
    fun sigmoid_gradient_matches_finite_difference() {
        val trainCtx = createTrainCtx()

        context(trainCtx) {
            val a = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, floatArrayOf(-1f, 0f, 1f)).withRequiresGrad()
            val pair = trainCtx.record { a.sigmoid().sum() }
            val tape = pair.first as DefaultGradientTape
            val loss = pair.second
        
            tape.computeGradients(targets = listOf(loss), sources = listOf(a))
            val analytic = fbuf(a.grad!!)

            // Finite differences
            val eps = 1e-3f
            val baseA = fbuf(a)
            val num = FloatArray(baseA.size)
            for (i in baseA.indices) {
                val plus = baseA.copyOf(); plus[i] += eps
                val minus = baseA.copyOf(); minus[i] -= eps
                val aPlus = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, plus)
                val aMinus = trainCtx.fromFloatArray<FP32, Float>(Shape(3), FP32::class, minus)
                val lPlus = fbuf(aPlus.sigmoid().sum())[0]
                val lMinus = fbuf(aMinus.sigmoid().sum())[0]
                num[i] = (lPlus - lMinus) / (2 * eps)
            }

            assertTrue(approxEqual(analytic, num, tol = 1e-2f))
        }
    }

    /** The gradient of `prod(x, dim).sum()` for [values] of [shape]: the product of the other elements of each group. */
    private fun prodGradient(shape: Shape, values: FloatArray, dim: Int?): FloatArray {
        val trainCtx = createTrainCtx()
        val x = trainCtx.fromFloatArray<FP32, Float>(shape, FP32::class, values).withRequiresGrad()
        val (tape, loss) = trainCtx.record { x.prod(dim).sum() }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(x))
        return fbuf(x.grad!!)
    }

    private fun assertGradient(expected: FloatArray, actual: FloatArray) =
        assertTrue(approxEqual(expected, actual, 1e-4f), "expected ${expected.toList()}, got ${actual.toList()}")

    @Test
    fun prod_gradient_is_the_product_of_the_other_elements() {
        assertGradient(floatArrayOf(-12f, 8f, -6f), prodGradient(Shape(3), floatArrayOf(2f, -3f, 4f), null))
        assertGradient(floatArrayOf(-12f, 8f, -6f), prodGradient(Shape(3), floatArrayOf(2f, -3f, 4f), 0))
        // Along the last axis and along the first.
        val grid = floatArrayOf(2f, 3f, 4f, 1f, 5f, 6f)
        assertGradient(floatArrayOf(12f, 8f, 6f, 30f, 6f, 5f), prodGradient(Shape(2, 3), grid, 1))
        assertGradient(floatArrayOf(12f, 8f, 6f, 30f, 6f, 5f), prodGradient(Shape(2, 3), grid, -1))
        assertGradient(floatArrayOf(1f, 5f, 6f, 2f, 3f, 4f), prodGradient(Shape(2, 3), grid, 0))
        assertGradient(floatArrayOf(360f, 240f, 180f, 720f, 144f, 120f), prodGradient(Shape(2, 3), grid, null))
    }

    @Test
    fun prod_gradient_with_zeros_is_finite_and_exact() {
        val grid = floatArrayOf(2f, 3f, 4f, 0f, 5f, 6f, 0f, 7f, 0f)
        // One zero in a group: only the zero has a gradient, the product of the others. Two: none has.
        assertGradient(floatArrayOf(12f, 8f, 6f, 30f, 0f, 0f, 0f, 0f, 0f), prodGradient(Shape(3, 3), grid, 1))
        assertGradient(floatArrayOf(0f, 35f, 0f, 0f, 21f, 0f, 0f, 15f, 24f), prodGradient(Shape(3, 3), grid, 0))
        assertGradient(floatArrayOf(0f, 8f, 0f), prodGradient(Shape(3), floatArrayOf(2f, 0f, 4f), null))
        assertGradient(FloatArray(9), prodGradient(Shape(3, 3), grid, null))
    }

    @Test
    fun prod_gradient_matches_finite_difference() {
        val values = floatArrayOf(1.5f, -0.5f, 2f, 0.25f, 3f, -1.25f, 0.75f, 1f)
        val analytic = prodGradient(Shape(2, 2, 2), values, 1)
        val ctx = createTrainCtx()
        val eps = 1e-3f
        val numeric = FloatArray(values.size) { i ->
            fun loss(delta: Float): Float {
                context(ctx) {
                    val moved = values.copyOf().also { it[i] += delta }
                    return fbuf(ctx.fromFloatArray<FP32, Float>(Shape(2, 2, 2), FP32::class, moved).prod(1).sum())[0]
                }
            }
            (loss(eps) - loss(-eps)) / (2 * eps)
        }
        assertTrue(approxEqual(analytic, numeric, 1e-2f), "analytic ${analytic.toList()}, numeric ${numeric.toList()}")
    }

    /** The gradient of `(cumSum(x, dim) * weights).sum()`: each element gets the weights from its position to the end of its line. */
    private fun cumSumGradient(shape: Shape, weights: FloatArray, dim: Int): FloatArray {
        val trainCtx = createTrainCtx()
        val x = trainCtx.fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(weights.size) { it * 0.5f - 1f }).withRequiresGrad()
        val w = trainCtx.fromFloatArray<FP32, Float>(shape, FP32::class, weights)
        val (tape, loss) = trainCtx.record { (x.cumSum(dim) * w).sum() }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(x))
        return fbuf(x.grad!!)
    }

    @Test
    fun cumSum_gradient_is_the_sum_of_the_upstream_from_the_element_to_the_end() {
        assertGradient(floatArrayOf(10f, 9f, 7f, 4f), cumSumGradient(Shape(4), floatArrayOf(1f, 2f, 3f, 4f), 0))
        val weights = floatArrayOf(1f, 2f, 3f, 10f, 20f, 30f)
        // Along the last axis, each row for itself; along the first, each column.
        assertGradient(floatArrayOf(6f, 5f, 3f, 60f, 50f, 30f), cumSumGradient(Shape(2, 3), weights, 1))
        assertGradient(floatArrayOf(6f, 5f, 3f, 60f, 50f, 30f), cumSumGradient(Shape(2, 3), weights, -1))
        assertGradient(floatArrayOf(11f, 22f, 33f, 10f, 20f, 30f), cumSumGradient(Shape(2, 3), weights, 0))
        // An axis of length 1: the running sum is the value, the gradient is the weight.
        assertGradient(floatArrayOf(1f, 2f, 3f), cumSumGradient(Shape(3, 1), floatArrayOf(1f, 2f, 3f), 1))
    }

    /** The gradients of `(op(a, b) * weights).sum()` for a and b. */
    private fun remainderGradients(
        fmod: Boolean, aShape: Shape, a: FloatArray, bShape: Shape, b: FloatArray, weights: FloatArray,
    ): Pair<FloatArray, FloatArray> {
        val trainCtx = createTrainCtx()
        val x = trainCtx.fromFloatArray<FP32, Float>(aShape, FP32::class, a).withRequiresGrad()
        val y = trainCtx.fromFloatArray<FP32, Float>(bShape, FP32::class, b).withRequiresGrad()
        val w = trainCtx.fromFloatArray<FP32, Float>(aShape, FP32::class, weights)
        val (tape, loss) = trainCtx.record { ((if (fmod) x.fmod(y) else x.remainder(y)) * w).sum() }
        (tape as DefaultGradientTape).computeGradients(targets = listOf(loss), sources = listOf(x, y))
        return fbuf(x.grad!!) to fbuf(y.grad!!)
    }

    @Test
    fun remainder_gradient_is_one_and_minus_the_floored_quotient() {
        // 7 / 3 -> 2, -7 / 3 -> -3, 7 / -3 -> -3, -7.5 / 2 -> -4
        val (da, db) = remainderGradients(
            false, Shape(4), floatArrayOf(7f, -7f, 7f, -7.5f), Shape(4), floatArrayOf(3f, 3f, -3f, 2f), floatArrayOf(1f, 2f, 3f, 4f),
        )
        assertGradient(floatArrayOf(1f, 2f, 3f, 4f), da)
        assertGradient(floatArrayOf(-2f, 6f, 9f, 16f), db)
    }

    @Test
    fun fmod_gradient_is_one_and_minus_the_quotient_cut_toward_zero() {
        // 7 / 3 -> 2, -7 / 3 -> -2, 7 / -3 -> -2, -7.5 / 2 -> -3
        val (da, db) = remainderGradients(
            true, Shape(4), floatArrayOf(7f, -7f, 7f, -7.5f), Shape(4), floatArrayOf(3f, 3f, -3f, 2f), floatArrayOf(1f, 2f, 3f, 4f),
        )
        assertGradient(floatArrayOf(1f, 2f, 3f, 4f), da)
        assertGradient(floatArrayOf(-2f, 4f, 6f, 12f), db)
    }

    @Test
    fun remainder_gradient_of_a_broadcast_divisor_is_summed_over_its_rows() {
        // A grid of [2, 3] against a row of [3]: quotients 2, 2, 1 and -3, -2, -2 (-8 / 4 is whole).
        val (da, db) = remainderGradients(
            false, Shape(2, 3), floatArrayOf(7f, 8f, 9f, -7f, -8f, -9f), Shape(3), floatArrayOf(3f, 4f, 5f), FloatArray(6) { 1f },
        )
        assertGradient(FloatArray(6) { 1f }, da)
        assertGradient(floatArrayOf(1f, 0f, 1f), db)
    }
}
