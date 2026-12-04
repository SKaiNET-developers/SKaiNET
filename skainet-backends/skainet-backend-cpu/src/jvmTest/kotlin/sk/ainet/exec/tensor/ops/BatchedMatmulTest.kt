package sk.ainet.exec.tensor.ops

import sk.ainet.backend.api.kernel.KernelStrictness
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.exec.schedule.CoroutineSchedule
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

private const val WARM_UP = 30

/**
 * A dense FP32 product whose operands carry batch dimensions (#1636) is the rank-2 product of each
 * pair of trailing matrices, with the leading dimensions broadcast, and it has a kernel: it runs in
 * strict mode, on the schedule, and a scheduled run equals a sequential one bit for bit.
 */
class BatchedMatmulTest {
    private fun fill(size: Int, seed: Int) = FloatArray(size) { i -> (((i * 31 + seed * 17) % 23) - 11) / 11f }

    /** (a's shape, b's shape): attention's scores and gradients, a broadcast on each side, and small matrices. */
    private val cases: List<Pair<IntArray, IntArray>> = listOf(
        intArrayOf(2, 3, 1, 40, 16) to intArrayOf(2, 3, 1, 16, 40),      // Q · Kᵀ
        intArrayOf(2, 3, 2, 40, 40) to intArrayOf(2, 3, 1, 40, 16),      // dS · K, K shared by two query heads
        intArrayOf(2, 3, 1, 16, 40) to intArrayOf(2, 3, 2, 40, 40),      // broadcast on the left
        intArrayOf(3, 200, 150) to intArrayOf(3, 150, 180),              // above the small-shape threshold: the kernel
        intArrayOf(4, 200, 150) to intArrayOf(150, 180),                 // rank-3 · rank-2
        intArrayOf(200, 150) to intArrayOf(4, 150, 180),                 // rank-2 · rank-3
        intArrayOf(5, 1, 3, 4) to intArrayOf(7, 4, 2),                   // [5, 1] against [7]
        intArrayOf(1, 300, 300) to intArrayOf(1, 300, 300),              // one matrix: the rank-2 path
    )

    private fun product(ctx: ExecutionContext, a: IntArray, b: IntArray): Pair<Shape, FloatArray> {
        val x = ctx.fromFloatArray<FP32, Float>(Shape(*a), FP32::class, fill(a.fold(1, Int::times), 1))
        val y = ctx.fromFloatArray<FP32, Float>(Shape(*b), FP32::class, fill(b.fold(1, Int::times), 2))
        val out = ctx.ops.matmul(x, y)
        return out.shape to out.data.copyToFloatArray()
    }

    /**
     * The same product, one rank-2 `matmul` per pair of trailing matrices. The values of a matrix
     * product are held to PyTorch by suite TS-014 of skainet-ground-truth; this test is about which
     * matrix meets which.
     */
    private fun perMatrix(ctx: ExecutionContext, a: IntArray, b: IntArray): Pair<IntArray, FloatArray> {
        val av = fill(a.fold(1, Int::times), 1)
        val bv = fill(b.fold(1, Int::times), 2)
        val m = a[a.size - 2]; val k = a[a.size - 1]; val n = b[b.size - 1]
        val rank = maxOf(a.size, b.size) - 2
        val aBatch = IntArray(rank) { i -> (i - (rank - (a.size - 2))).let { if (it >= 0) a[it] else 1 } }
        val bBatch = IntArray(rank) { i -> (i - (rank - (b.size - 2))).let { if (it >= 0) b[it] else 1 } }
        val outBatch = IntArray(rank) { maxOf(aBatch[it], bBatch[it]) }
        val count = outBatch.fold(1, Int::times)
        val out = FloatArray(count * m * n)
        for (index in 0 until count) {
            var rest = index; var ai = 0; var bi = 0; var aStep = 1; var bStep = 1
            for (i in rank - 1 downTo 0) {
                val d = rest % outBatch[i]; rest /= outBatch[i]
                if (aBatch[i] != 1) ai += d * aStep
                if (bBatch[i] != 1) bi += d * bStep
                aStep *= aBatch[i]; bStep *= bBatch[i]
            }
            val x = ctx.fromFloatArray<FP32, Float>(Shape(m, k), FP32::class, av.copyOfRange(ai * m * k, (ai + 1) * m * k))
            val y = ctx.fromFloatArray<FP32, Float>(Shape(k, n), FP32::class, bv.copyOfRange(bi * k * n, (bi + 1) * k * n))
            ctx.ops.matmul(x, y).data.copyToFloatArray().copyInto(out, index * m * n)
        }
        return (outBatch + intArrayOf(m, n)) to out
    }

    @Test
    fun aBatchedProductIsTheProductOfEachPairOfMatrices() {
        val ctx = DirectCpuExecutionContext()
        for ((a, b) in cases) {
            val label = "${a.toList()} x ${b.toList()}"
            val (shape, actual) = product(ctx, a, b)
            val (expectedShape, expected) = perMatrix(ctx, a, b)
            assertEquals(expectedShape.toList(), shape.dimensions.toList(), label)
            for (i in expected.indices) {
                assertTrue(abs(actual[i] - expected[i]) <= 1e-4f * maxOf(1f, abs(expected[i])), "$label at $i: ${actual[i]} vs ${expected[i]}")
            }
        }
    }

    @Test
    fun aBatchedProductHasAKernelInStrictMode() {
        val ctx = DirectCpuExecutionContext()
        val before = KernelStrictness.overrideEnabled
        KernelStrictness.overrideEnabled = true
        try {
            for ((a, b) in cases) product(ctx, a, b)
        } finally {
            KernelStrictness.overrideEnabled = before
        }
    }

    @Test
    fun coroutineScheduleMatchesSequentialBitForBit() {
        val sequential = DirectCpuExecutionContext(schedule = Schedule.Sequential)
        val parallel = DirectCpuExecutionContext(schedule = CoroutineSchedule(parallelism = 5))
        // A cold kernel call can differ from a compiled one in the last bit (see DenseMatmulCoroutineParityTest).
        repeat(WARM_UP) { for ((a, b) in cases) { product(sequential, a, b); product(parallel, a, b) } }
        for ((a, b) in cases) {
            assertContentEquals(product(sequential, a, b).second, product(parallel, a, b).second, "${a.toList()} x ${b.toList()}")
        }
    }

    @Test
    fun manyMatricesUseTheSchedule() {
        val used = java.util.concurrent.atomic.AtomicInteger()
        val counting = object : Schedule {
            private val inner = CoroutineSchedule(parallelism = 4)
            override val parallelism: Int get() = inner.parallelism
            override val name: String get() = "counting"
            override fun forRange(n: Int, grain: Int, body: (start: Int, end: Int) -> Unit) {
                used.incrementAndGet()
                inner.forRange(n, grain, body)
            }
        }
        product(DirectCpuExecutionContext(schedule = counting), intArrayOf(2, 3, 1, 100, 64), intArrayOf(2, 3, 1, 64, 100))
        assertTrue(used.get() > 0, "a product of six matrices never reached the schedule")
    }
}
