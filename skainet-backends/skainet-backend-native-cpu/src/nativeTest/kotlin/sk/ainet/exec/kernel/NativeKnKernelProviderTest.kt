package sk.ainet.exec.kernel

import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import sk.ainet.backend.api.kernel.KernelRegistry

/**
 * Verifies the K/N kernel provider integrates with [KernelRegistry] the way the
 * eager runtime's `DefaultCpuOps.chooseQuantizedMatmulHeap` resolves kernels:
 * after [installNativeKernels], the highest-priority available provider is the
 * cinterop one, and its Q5_K kernel is the registry-resolved kernel that runs.
 */
class NativeKnKernelProviderTest {

    @BeforeTest
    fun clean() = KernelRegistry.clearForTesting()

    @AfterTest
    fun reset() = KernelRegistry.clearForTesting()

    @Test
    fun fp32_sgemm_matchesTheScalarReference() {
        installNativeKernels()
        val kernel = KernelRegistry.bestAvailable()!!.matmulFp32()!!
        assertSame(NativeKnFp32MatmulKernel, kernel)

        val m = 7
        val k = 33
        val n = 13
        val rnd = Random(7)
        val a = FloatArray(m * k) { rnd.nextFloat() - 0.5f }
        val b = FloatArray(k * n) { rnd.nextFloat() - 0.5f }

        val ref = FloatArray(m * n)
        ScalarMatmulKernel.matmul(a, 0, k, b, 0, n, ref, 0, n, m, n, k)
        val got = FloatArray(m * n)
        kernel.matmul(a, 0, k, b, 0, n, got, 0, n, m, n, k)

        for (i in ref.indices) {
            assertTrue(abs(ref[i] - got[i]) <= 1e-4f, "fp32 sgemm [$i]: ref ${ref[i]}, got ${got[i]}")
        }
    }

    @Test
    fun fp32_sgemm_respectsOffsetsAndStrides() {
        installNativeKernels()
        val kernel = KernelRegistry.bestAvailable()!!.matmulFp32()!!

        // A (2, 3) embedded in a padded buffer with stride 5 and offset 2; C likewise.
        val a = FloatArray(2 + 2 * 5) { -99f }
        val aVals = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)
        for (r in 0 until 2) for (c in 0 until 3) a[2 + r * 5 + c] = aVals[r * 3 + c]
        val b = floatArrayOf(1f, 0f, 0f, 1f, 1f, 1f) // (3, 2)
        val out = FloatArray(1 + 2 * 4) { -99f }

        kernel.matmul(a, 2, 5, b, 0, 2, out, 1, 4, 2, 2, 3)

        // Row 0: [1*1+2*0+3*1, 1*0+2*1+3*1] = [4, 5]; row 1: [4+0+6, 0+5+6] = [10, 11].
        assertEquals(4f, out[1]); assertEquals(5f, out[2])
        assertEquals(10f, out[1 + 4]); assertEquals(11f, out[2 + 4])
        assertEquals(-99f, out[0], "offset prefix must stay untouched")
        assertEquals(-99f, out[3], "stride padding must stay untouched")
    }

    @Test
    fun installs_and_resolves_native_quant_kernels() {
        installNativeKernels()

        // Priority 100 cinterop beats the scalar (0) fallback.
        assertEquals("native-cinterop", KernelRegistry.bestAvailable()?.name)

        val provider = KernelRegistry.providers().firstOrNull { it.isAvailable() && it.matmulQ5K() != null }
        assertNotNull(provider, "no available provider carries a Q5_K kernel")
        assertSame(NativeKnQ5KMatmulKernel, provider.matmulQ5K())
        assertTrue(provider.supports("matmul", listOf("Float32", "Q5_K")))
    }

    @Test
    fun registry_resolved_q5k_kernel_is_correct() {
        installNativeKernels()
        val kernel = KernelRegistry.bestAvailable()!!.matmulQ5K()!!

        val inputDim = 1024
        val outputDim = 64
        val numBlocks = (inputDim / 256) * outputDim
        val packed = ByteArray(numBlocks * 176).also { Random(5).nextBytes(it) }
        for (b in 0 until numBlocks) {
            val base = b * 176
            packed[base] = 0x00; packed[base + 1] = 0x3C // d = 1.0f16
            packed[base + 2] = 0x00; packed[base + 3] = 0x3C // dMin = 1.0f16
        }
        val input = FloatArray(inputDim) { Random(it + 1).nextFloat() - 0.5f }

        val ref = FloatArray(outputDim)
        ScalarQ5_KMatmulKernel.matmul(input, 0, packed, 0, inputDim, outputDim, ref, 0)
        val got = FloatArray(outputDim)
        kernel.matmul(input, 0, packed, 0, inputDim, outputDim, got, 0)

        for (o in 0 until outputDim) {
            val diff = abs(ref[o] - got[o])
            assertTrue(diff <= 5e-2f || diff / (abs(ref[o]) + 1e-9f) < 1e-4f, "row $o: ref=${ref[o]} got=${got[o]}")
        }
    }
}
