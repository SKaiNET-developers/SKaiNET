package sk.ainet.exec.kernel

import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import sk.ainet.backend.api.kernel.KernelRegistry
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.ops.FusedNormOps
import sk.ainet.lang.types.FP32

/**
 * The common CPU ops ask a registered provider for softmax, the normalizations, attention and dense
 * matmul (#910). Each operation is computed three times: with no provider (the common loop), with
 * the cinterop provider installed, and by the kernel called directly. With the provider the result
 * is bit-identical to the direct call, which proves the routing, and close to the common loop.
 */
class NativeKnOpsUseKernelsTest {

    @BeforeTest
    fun setUp() = KernelRegistry.clearForTesting()

    @AfterTest
    fun tearDown() = KernelRegistry.clearForTesting()

    private val ctx = DirectCpuExecutionContext()

    /** The common ops class, the one Linux uses; on Apple the context's own class is Accelerate. */
    private val ops = DefaultCpuOps(DenseTensorDataFactory(), Schedule.Sequential)

    private fun fill(size: Int, seed: Int, scale: Float = 1f) = FloatArray(size) { i -> (((i * 31 + seed * 17) % 23) - 11) / 11f * scale }

    private fun tensor(shape: Shape, values: FloatArray): Tensor<FP32, Float> = ctx.fromFloatArray(shape, FP32::class, values)

    private fun floats(t: Tensor<*, *>) = t.data.copyToFloatArray()

    private fun assertClose(expected: FloatArray, actual: FloatArray, what: String, rel: Float = 1e-4f, abs: Float = 1e-5f) {
        assertEquals(expected.size, actual.size, "$what size")
        var maxAbs = 0f
        for (v in expected) maxAbs = maxOf(maxAbs, abs(v))
        val tol = maxAbs * rel + abs
        for (i in expected.indices) {
            assertTrue(abs(expected[i] - actual[i]) <= tol, "$what[$i]: ${actual[i]} vs ${expected[i]} (tol $tol)")
        }
    }

    /** [compute] without a provider and with the cinterop provider: the two results. */
    private fun both(compute: () -> FloatArray): Pair<FloatArray, FloatArray> {
        KernelRegistry.clearForTesting()
        val common = compute()
        installNativeKernels()
        return common to compute()
    }

    @Test
    fun softmax_and_log_softmax_go_through_the_kernel() {
        val values = fill(40 * 50, 1, scale = 3f)
        val x = tensor(Shape(40, 50), values)
        for (log in listOf(false, true)) {
            val (common, withKernel) = both { floats(if (log) ops.logSoftmax(x, -1) else ops.softmax(x, -1)) }
            val direct = FloatArray(values.size)
            NativeKnFp32SoftmaxKernel.softmaxRows(values, 0, direct, 0, 40, 50, log)
            assertContentEquals(direct, withKernel, "log=$log went through the kernel")
            assertClose(common, withKernel, "log=$log", abs = 1e-5f)
        }
    }

    @Test
    fun log_softmax_through_the_ops_keeps_the_largest_entry_below_zero() {
        // Softmax collapse (#1646): with and without the provider the largest entry of a row is
        // -log1p(sum of the others), never exactly 0. 40 rows of 50, the margin grows with the row.
        val values = FloatArray(40 * 50) { i -> if (i % 50 == (i / 50) % 50) 2f else 2f - (1 + i / 50) * 2f }
        val x = tensor(Shape(40, 50), values)
        val (common, withKernel) = both { floats(ops.logSoftmax(x, -1)) }
        for (row in 0 until 40) {
            val at = row * 50 + row % 50
            val expected = -kotlin.math.ln1p(49 * kotlin.math.exp(-(1 + row) * 2.0))
            for ((name, got) in listOf("common loop" to common[at], "kernel" to withKernel[at])) {
                assertTrue(got < 0f, "$name, row $row: the largest entry is ${got}")
                assertTrue(abs(expected - got) <= 1e-4 * abs(expected), "$name, row $row: expected $expected, got $got")
            }
        }
    }

    @Test
    fun softmax_over_another_dimension_and_a_small_tensor_stay_on_the_common_loop() {
        val x = tensor(Shape(40, 50), fill(40 * 50, 2))
        val (common, withKernel) = both { floats(ops.softmax(x, 0)) }
        assertContentEquals(common, withKernel, "dim 0")
        val small = tensor(Shape(4, 5), fill(20, 3))
        val (smallCommon, smallWithKernel) = both { floats(ops.softmax(small, 1)) }
        assertContentEquals(smallCommon, smallWithKernel, "20 elements")
    }

    @Test
    fun the_norm_hook_answers_only_with_a_provider() {
        val rows = 6; val cols = 320
        val values = fill(rows * cols, 4, scale = 2f)
        val x = tensor(Shape(rows, cols), values)
        val gamma = tensor(Shape(cols), fill(cols, 5).map { it + 1.5f }.toFloatArray())
        val beta = tensor(Shape(cols), fill(cols, 6))
        val hook: FusedNormOps = ops

        KernelRegistry.clearForTesting()
        assertEquals(null, hook.layerNorm(x, gamma, beta, 1e-5f, 1), "no provider: the caller composes the norm")
        assertEquals(null, hook.rmsNorm(x, gamma, 1e-5f, 1))

        installNativeKernels()
        val layer = assertNotNull(hook.layerNorm(x, gamma, beta, 1e-5f, 1))
        val rms = assertNotNull(hook.rmsNorm(x, gamma, 1e-5f, 1))
        val directLayer = FloatArray(rows * cols)
        val directRms = FloatArray(rows * cols)
        NativeKnFp32NormKernel.layerNorm(values, 0, floats(gamma), floats(beta), directLayer, 0, rows, cols, 1e-5f)
        NativeKnFp32NormKernel.rmsNorm(values, 0, floats(gamma), directRms, 0, rows, cols, 1e-5f)
        assertContentEquals(directLayer, floats(layer))
        assertContentEquals(directRms, floats(rms))
        assertEquals(Shape(rows, cols), layer.shape)
        // A parameter of another size is not this kernel's case.
        assertEquals(null, hook.layerNorm(x, tensor(Shape(2), floatArrayOf(1f, 1f)), null, 1e-5f, 1))
    }

    @Test
    fun attention_goes_through_the_kernel() {
        val shape = Shape(2, 4, 9, 16)
        val q = fill(2 * 4 * 9 * 16, 7); val k = fill(2 * 4 * 9 * 16, 8); val v = fill(2 * 4 * 9 * 16, 9)
        val (common, withKernel) = both {
            floats(ops.scaledDotProductAttention(tensor(shape, q), tensor(shape, k), tensor(shape, v), causal = true))
        }
        val direct = FloatArray(q.size)
        NativeKnFp32AttentionKernel.sdpa(q, k, v, direct, 2, 4, 4, 9, 9, 16, (1.0 / sqrt(16.0)).toFloat(), true, 0, 0, null, null, null)
        assertContentEquals(direct, withKernel, "attention went through the kernel")
        assertClose(common, withKernel, "attention")
    }

    @Test
    fun dense_matmul_goes_through_the_kernel_above_the_threshold() {
        val m = 20; val k = 33; val n = 17
        val a = fill(m * k, 10); val b = fill(k * n, 11)
        val (common, withKernel) = both { floats(ops.matmul(tensor(Shape(m, k), a), tensor(Shape(k, n), b))) }
        val direct = FloatArray(m * n)
        NativeKnFp32MatmulKernel.matmul(a, 0, k, b, 0, n, direct, 0, n, m, n, k)
        assertContentEquals(direct, withKernel, "matmul went through the kernel")
        assertClose(common, withKernel, "matmul")

        // 2 · 3 · 4 multiply-adds: the common loop, bit for bit.
        val (smallCommon, smallWithKernel) = both {
            floats(ops.matmul(tensor(Shape(2, 3), fill(6, 12)), tensor(Shape(3, 4), fill(12, 13))))
        }
        assertContentEquals(smallCommon, smallWithKernel, "small matmul")
    }

    @Test
    fun a_projection_goes_through_the_transposed_weight_kernel() {
        val m = 12; val k = 65; val n = 19
        val x = fill(m * k, 14); val w = fill(n * k, 15)
        val (common, withKernel) = both { floats(ops.matmulWeightTransposed(tensor(Shape(m, k), x), tensor(Shape(n, k), w))) }
        val direct = FloatArray(m * n)
        NativeKnFp32MatmulWtKernel.matmulWt(x, 0, w, 0, direct, 0, m, n, k)
        assertContentEquals(direct, withKernel, "x · Wᵀ went through the kernel")
        assertClose(common, withKernel, "x · Wᵀ")
    }

    @Test
    fun conv1d_goes_through_the_kernel_with_stride_padding_dilation_and_groups() {
        for ((groups, stride, padding, dilation) in listOf(listOf(1, 1, 1, 1), listOf(1, 2, 1, 1), listOf(2, 1, 2, 2), listOf(4, 3, 0, 1))) {
            val cIn = 8; val cOut = 12; val k = 3; val length = 50
            val x = tensor(Shape(2, cIn, length), fill(2 * cIn * length, 20))
            val w = tensor(Shape(cOut, cIn / groups, k), fill(cOut * (cIn / groups) * k, 21))
            for (bias in listOf(null, tensor(Shape(cOut), fill(cOut, 22)), tensor(Shape(1, cOut, 1), fill(cOut, 23)))) {
                val what = "groups=$groups stride=$stride padding=$padding dilation=$dilation bias=${bias?.shape}"
                var shape: Shape? = null
                val (common, withKernel) = both {
                    val out = ops.conv1d(x, w, bias, stride, padding, dilation, groups)
                    if (shape == null) shape = out.shape else assertEquals(shape, out.shape, what)
                    floats(out)
                }
                assertClose(common, withKernel, what)
            }
        }
    }

    @Test
    fun conv1d_is_the_kernel_called_directly() {
        // The first convolution of the Whisper encoder, shortened: 80 mel bins to 64 channels.
        val x = fill(80 * 300, 24); val w = fill(64 * 80 * 3, 25); val b = fill(64, 26)
        installNativeKernels()
        val got = floats(ops.conv1d(tensor(Shape(1, 80, 300), x), tensor(Shape(64, 80, 3), w), tensor(Shape(64), b), 1, 1, 1, 1))
        val direct = FloatArray(64 * 300)
        val geometry = intArrayOf(1, 80, 64, 1, 1, 1, 300, 1, 1, 3, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 300)
        NativeKnFp32ConvKernel.conv(x, 0, w, 0, b, direct, 0, geometry)
        assertContentEquals(direct, got, "conv1d went through the kernel")
    }

    @Test
    fun conv2d_and_conv3d_go_through_the_kernel() {
        val x2 = tensor(Shape(2, 6, 13, 11), fill(2 * 6 * 13 * 11, 27))
        val w2 = tensor(Shape(8, 3, 3, 2), fill(8 * 3 * 3 * 2, 28))
        val b2 = tensor(Shape(8), fill(8, 29))
        val (common2, kernel2) = both { floats(ops.conv2d(x2, w2, b2, 2 to 1, 1 to 2, 1 to 2, 2)) }
        assertClose(common2, kernel2, "conv2d")

        val x3 = tensor(Shape(1, 4, 5, 7, 6), fill(4 * 5 * 7 * 6, 30))
        val w3 = tensor(Shape(6, 4, 2, 3, 3), fill(6 * 4 * 2 * 3 * 3, 31))
        val (common3, kernel3) = both { floats(ops.conv3d(x3, w3, null, Triple(1, 2, 1), Triple(1, 1, 0), Triple(1, 1, 1), 1)) }
        assertClose(common3, kernel3, "conv3d")
    }

    @Test
    fun a_small_convolution_stays_on_the_common_loop() {
        val x = tensor(Shape(1, 2, 6), fill(12, 32))
        val w = tensor(Shape(2, 2, 3), fill(12, 33))
        val (common, withKernel) = both { floats(ops.conv1d(x, w, null, 1, 0, 1, 1)) }
        assertContentEquals(common, withKernel)
    }
}
