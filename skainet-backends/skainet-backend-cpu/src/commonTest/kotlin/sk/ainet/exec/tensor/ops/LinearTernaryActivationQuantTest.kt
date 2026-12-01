package sk.ainet.exec.tensor.ops

import sk.ainet.backend.api.kernel.BitNetGemvKernel
import sk.ainet.backend.api.kernel.KernelDispatch
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.memory.I8Absmax
import sk.ainet.lang.memory.TernaryCodec
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.BitNetB158TensorData
import sk.ainet.lang.tensor.data.BitNetPlanesTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * #1505: a `Linear` over a ternary weight quantizes its input to the int8 absmax grid on every
 * backend, whether or not an int8 ternary kernel is registered. Before, only a backend with such
 * a kernel did, so the result depended on the kernel registry.
 */
class LinearTernaryActivationQuantTest {

    private val n = 5
    private val k = 32
    private val rows = 2

    @AfterTest fun tearDown() = KernelDispatch.clearForTesting()

    private fun weightValues(): FloatArray {
        val rng = Random(3)
        return FloatArray(n * k) { (rng.nextInt(3) - 1) * 0.25f }
    }

    // Far from the grid on purpose: with absmax 1 the step is 1/127, and these sit between steps.
    private fun input(): FloatArray {
        val rng = Random(7)
        return FloatArray(rows * k) { if (it % k == 0) 1f else (rng.nextFloat() - 0.5f) * 0.9f }
    }

    private fun forward(weight: TensorData<FP32, Float>): FloatArray {
        val ctx = DirectCpuExecutionContext()
        val layer = Linear<FP32, Float>(
            inFeatures = k, outFeatures = n, name = "lin",
            initWeights = ctx.fromData(weight, FP32::class), initBias = null,
        )
        val x = ctx.fromFloatArray<FP32, Float>(Shape(rows, k), FP32::class, input())
        val y = layer.forward(x, ctx)
        return FloatArray(rows * n) { y.data.get(it / n, it % n) }
    }

    private fun reference(decodedWeight: FloatArray, activation: FloatArray): FloatArray =
        FloatArray(rows * n) { flat ->
            val r = flat / n
            val o = flat % n
            var sum = 0f
            for (i in 0 until k) sum += activation[r * k + i] * decodedWeight[o * k + i]
            sum
        }

    private fun quantized(values: FloatArray): FloatArray {
        val out = FloatArray(values.size)
        for (r in 0 until rows) I8Absmax.fakeQuantize(values, r * k, out, r * k, k)
        return out
    }

    private fun assertClose(want: FloatArray, got: FloatArray, tol: Float, what: String) {
        for (i in want.indices) {
            assertTrue(abs(got[i] - want[i]) <= tol * maxOf(1f, abs(want[i])), "$what [$i]: got=${got[i]} want=${want[i]}")
        }
    }

    private fun maxDifference(a: FloatArray, b: FloatArray): Float {
        var worst = 0f
        for (i in a.indices) worst = maxOf(worst, abs(a[i] - b[i]))
        return worst
    }

    @Suppress("UNCHECKED_CAST")
    private fun bitNet() = BitNetB158TensorData.fromFloats(Shape(n, k), weightValues())

    @Test
    fun aTernaryLinearComputesOnTheQuantizedActivationWithoutAnInt8Kernel() {
        val weight = bitNet()
        val decoded = TernaryCodec.decodeBitNet(weight.packedData, n * k)
        @Suppress("UNCHECKED_CAST")
        val got = forward(weight as TensorData<FP32, Float>)

        assertClose(reference(decoded, quantized(input())), got, 1e-5f, "quantized reference")
        // The test input must actually exercise the grid, or the assertion above proves nothing.
        assertTrue(maxDifference(reference(decoded, input()), got) > 1e-3f, "input is too close to the grid")
    }

    @Test
    fun theResultDoesNotDependOnWhetherAnInt8KernelIsRegistered() {
        @Suppress("UNCHECKED_CAST")
        val without = forward(bitNet() as TensorData<FP32, Float>)
        BitNetGemvKernel.registerReference()
        @Suppress("UNCHECKED_CAST")
        val with = forward(bitNet() as TensorData<FP32, Float>)

        assertClose(without, with, 1e-5f, "with int8 kernel")
    }

    @Test
    fun aWeightWithoutTheInt8RequestKeepsTheUnquantizedActivation() {
        val weight = BitNetPlanesTensorData.fromFloats(Shape(n, k), weightValues())
        val decoded = TernaryCodec.decodeBitNetPlanes(weight.packedData, n, k)
        @Suppress("UNCHECKED_CAST")
        val got = forward(weight as TensorData<FP32, Float>)

        assertClose(reference(decoded, input()), got, 1e-4f, "unquantized reference")
    }
}
