package sk.ainet.index.turbovec

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * The SIMD scan kernel must return exactly what the scalar kernel returns.
 *
 * The test JVM is started with the Vector API module (see the build file). On a CPU without
 * 256-bit vectors the SIMD kernel does not exist and these tests check the fallback only.
 */
class VectorScanKernelTest {

    private val vector: ScanKernel? = JvmScanKernels.vectorOrNull(force = true)

    private fun lcgVectors(n: Int, dim: Int, seed: ULong): FloatArray {
        var state = seed or 1uL
        return FloatArray(n * dim) {
            state = state * 6364136223846793005uL + 1442695040888963407uL
            ((state shr 32).toLong().toDouble() / 2147483648.0 - 1.0).toFloat()
        }
    }

    @Test
    fun theVectorApiModuleIsLoadedInTheTestJvm() {
        // Without the module every other test here would pass without testing anything.
        assertNotNull(Class.forName("jdk.incubator.vector.ByteVector"))
        if (VectorScanKernel.isSupported()) {
            assertSame(VectorScanKernel, vector)
            assertSame(VectorScanKernel, platformScanKernel())
        } else {
            println("VectorScanKernelTest: no 256-bit vectors on this CPU, the SIMD kernel is not tested")
            assertSame(ScalarScanKernel, platformScanKernel())
        }
    }

    /** Runs [kernel] on random tables and codes, stored in the arrangement it reads. */
    private fun run(kernel: ScanKernel, groups: Int, count: Int, allowed: LongArray?, k: Int, seed: Int): Pair<FloatArray, IntArray> {
        val random = Random(seed)
        val tables = QueryTables(ByteArray(groups * 32) { random.nextInt(128).toByte() }, 0.0123f, -4.5f)
        val cache = CodeCache(groups, kernel.blocked)
        cache.ensure(count)
        val row = ByteArray(groups)
        for (v in 0 until count) {
            random.nextBytes(row)
            cache.put(v, row, 0)
        }
        val scales = FloatArray(count) { 0.5f + random.nextFloat() }
        val top = TopK(k)
        kernel.scan(tables, -4.5f, cache.bytes, groups, scales, count, allowed, top)
        val scores = FloatArray(k)
        val indices = IntArray(k)
        val n = top.drainSorted(scores, indices, 0)
        return scores.copyOf(n) to indices.copyOf(n)
    }

    @Test
    fun sameSumsAsTheScalarKernel() {
        val simd = vector ?: return
        // Group counts around the flush interval of 128 and far above it; row counts around a block.
        for (groups in intArrayOf(2, 4, 100, 127, 128, 129, 256, 384, 1000, 4096)) {
            for (count in intArrayOf(1, 31, 32, 33, 64, 257)) {
                val want = run(ScalarScanKernel, groups, count, null, count, groups * 1000 + count)
                val got = run(simd, groups, count, null, count, groups * 1000 + count)
                assertContentEquals(want.second, got.second, "indices groups=$groups count=$count")
                assertContentEquals(want.first, got.first, "scores groups=$groups count=$count")
            }
        }
    }

    @Test
    fun theLargestTableEntriesDoNotOverflow() {
        val simd = vector ?: return
        // Every entry 127 and every code 0xFF: the largest sum a row can have.
        for (groups in intArrayOf(128, 4096, 8192)) {
            val tables = QueryTables(ByteArray(groups * 32) { 127 }, 1.0f, 0.0f)
            val cache = CodeCache(groups, blocked = true)
            cache.ensure(40)
            val row = ByteArray(groups) { -1 }
            for (v in 0 until 40) cache.put(v, row, 0)
            val top = TopK(40)
            simd.scan(tables, 0.0f, cache.bytes, groups, FloatArray(40) { 1.0f }, 40, null, top)
            val scores = FloatArray(40)
            top.drainSorted(scores, IntArray(40), 0)
            for (s in scores) assertEquals((254 * groups).toFloat(), s, "groups=$groups")
        }
    }

    @Test
    fun sameRowsUnderAnAllowlist() {
        val simd = vector ?: return
        val count = 300
        val random = Random(7)
        val masks = listOf(
            LongArray(5) { random.nextLong() },
            LongArray(5).also { it[1] = 1L shl 40 },          // one row, in the second half of a word
            LongArray(5).also { it[4] = -1L },                // bits beyond the last row are set too
            LongArray(5),
        )
        for ((i, allowed) in masks.withIndex()) {
            val want = run(ScalarScanKernel, 96, count, allowed, 20, 99)
            val got = run(simd, 96, count, allowed, 20, 99)
            assertContentEquals(want.second, got.second, "mask $i")
            assertContentEquals(want.first, got.first, "mask $i")
        }
    }

    @Test
    fun anIndexGivesTheSameResultsWithEitherKernel() {
        val simd = vector ?: return
        for ((dim, bits, n) in listOf(Triple(64, 4, 300), Triple(200, 2, 500), Triple(1024, 3, 70), Triple(768, 4, 130))) {
            val tag = "dim=$dim bits=$bits n=$n"
            val v = lcgVectors(n, dim, 77uL + dim.toULong())
            val q = lcgVectors(4, dim, 5uL)
            val a = TurboQuantIndex(dim, bits, ScalarScanKernel)
            val b = TurboQuantIndex(dim, bits, simd)
            for (index in listOf(a, b)) {
                index.calibrate(v)
                index.add(v.copyOf((n - 40) * dim))
                index.add(v.copyOfRange((n - 40) * dim, n * dim))
                index.swapRemove(3)
                index.swapRemove(index.size - 1)
                index.swapRemove(33)
            }
            assertContentEquals(a.toBytes(), b.toBytes(), tag)
            val mask = BooleanArray(a.size) { it % 3 != 1 }
            for (k in intArrayOf(1, 10, a.size)) {
                assertContentEquals(a.search(q, k).indices, b.search(q, k).indices, "$tag k=$k")
                assertContentEquals(a.search(q, k).scores, b.search(q, k).scores, "$tag k=$k")
                assertContentEquals(a.search(q, k, mask).indices, b.search(q, k, mask).indices, "$tag k=$k masked")
                assertContentEquals(a.search(q, k, mask).scores, b.search(q, k, mask).scores, "$tag k=$k masked")
            }
            // A loaded index, in the other kernel's arrangement.
            val loaded = TurboQuantIndex.load(a.toBytes(), Tv8.KIND_INDEX, simd).first
            assertContentEquals(a.search(q, 10).indices, loaded.search(q, 10).indices, "$tag loaded")
            assertContentEquals(a.search(q, 10).scores, loaded.search(q, 10).scores, "$tag loaded")
        }
    }

    @Test
    fun thePropertySwitchesTheKernelOff() {
        val before = System.getProperty(JvmScanKernels.ENABLED_PROPERTY)
        try {
            System.setProperty(JvmScanKernels.ENABLED_PROPERTY, "false")
            assertTrue(JvmScanKernels.vectorOrNull() == null)
        } finally {
            if (before == null) System.clearProperty(JvmScanKernels.ENABLED_PROPERTY) else System.setProperty(JvmScanKernels.ENABLED_PROPERTY, before)
        }
    }
}
