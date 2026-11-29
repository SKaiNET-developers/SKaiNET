package sk.ainet.exec.schedule

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

private const val WARM_UP = 30

/**
 * A dense heap FP32 matmul runs on the context's schedule, and a scheduled product is the sequential
 * one bit for bit — at aligned and ragged column counts, few and many rows, and with a short last task.
 */
class DenseMatmulCoroutineParityTest {
    private fun fill(size: Int, seed: Int) = FloatArray(size) { i -> (((i * 31 + seed * 17) % 23) - 11) / 11f }

    private fun matmul(ctx: ExecutionContext, m: Int, k: Int, n: Int): FloatArray {
        val a = ctx.fromFloatArray<FP32, Float>(Shape(m, k), FP32::class, fill(m * k, 1))
        val b = ctx.fromFloatArray<FP32, Float>(Shape(k, n), FP32::class, fill(k * n, 2))
        return ctx.ops.matmul(a, b).data.copyToFloatArray()
    }

    @Test
    fun coroutineScheduleMatchesSequentialBitForBit() {
        val sequential = DirectCpuExecutionContext(schedule = Schedule.Sequential)
        val parallel = DirectCpuExecutionContext(schedule = CoroutineSchedule(parallelism = 5))
        // (m, k, n): an encoder projection, its weight gradient, a ragged n with a short last task,
        // a few-row product that stays one call, and n below one task's columns.
        val shapes = listOf(
            Triple(400, 384, 384), Triple(384, 400, 384), Triple(129, 257, 650),
            Triple(8, 2048, 1536), Triple(300, 300, 50),
        )
        // The Vector API leaves the order of a lane reduction to the implementation, and a cold call
        // of the kernel can differ from a compiled one in the last bit, on one thread as on several.
        // Warm both contexts up first, so the comparison is between compiled kernels.
        repeat(WARM_UP) { for ((m, k, n) in shapes) { matmul(sequential, m, k, n); matmul(parallel, m, k, n) } }
        for ((m, k, n) in shapes) {
            assertContentEquals(matmul(sequential, m, k, n), matmul(parallel, m, k, n), "[$m, $k] x [$k, $n]")
        }
    }

    @Test
    fun aLargeProductUsesTheSchedule() {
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
        matmul(DirectCpuExecutionContext(schedule = counting), 400, 384, 384)
        assertTrue(used.get() > 0, "a [400, 384] x [384, 384] product never reached the schedule")
    }
}
