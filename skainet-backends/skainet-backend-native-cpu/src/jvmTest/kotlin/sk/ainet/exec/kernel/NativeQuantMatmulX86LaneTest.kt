package sk.ainet.exec.kernel

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout
import java.lang.invoke.MethodHandle
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The packed matmul kernels against a plain Kotlin model of their arithmetic, for the x86-64 AVX2
 * lane above all: block scales over the whole finite range, activations and codes at their extremes
 * (where a 16-bit intermediate would saturate), and independence of the weight order and of the
 * row split. The Gradle task `jvmTestNoAvx2` runs the same tests on the portable lane, and other
 * architectures run them on theirs.
 */
class NativeQuantMatmulX86LaneTest {

    private class Format(val name: String, val symbol: String, val blockSize: Int, val bytesPerBlock: Int, val scalesAt: IntArray)

    private val q4k = Format("Q4_K", "skainet_q4k_matmul", 256, 144, intArrayOf(0, 2))
    private val q6k = Format("Q6_K", "skainet_q6k_matmul", 256, 210, intArrayOf(208))
    private val q80 = Format("Q8_0", "skainet_q8_0_matmul", 32, 34, intArrayOf(0))
    private val formats = listOf(q4k, q6k, q80)

    /** Only the AVX2 lane promises equal bits for both orders; the others may differ by rounding. */
    private val avx2Expected: Boolean =
        System.getProperty("os.arch").lowercase() in setOf("amd64", "x86_64") && System.getenv("SKAINET_DISABLE_AVX2") == null

    private fun bind(symbol: String): MethodHandle {
        val lookup = checkNotNull(NativeLibraryLoader.lookup()) { "bundled libskainet_kernels must load" }
        val i = ValueLayout.JAVA_INT
        val p = ValueLayout.ADDRESS
        return Linker.nativeLinker().downcallHandle(lookup.find(symbol).orElseThrow(), FunctionDescriptor.ofVoid(p, i, p, i, i, i, p, i))
    }

    private fun run(symbol: String, input: FloatArray, weight: ByteArray, k: Int, n: Int, weightOffset: Int = 0): FloatArray =
        Arena.ofConfined().use { arena ->
            val x = arena.allocate(k * 4L, 4).also { MemorySegment.copy(input, 0, it, ValueLayout.JAVA_FLOAT, 0L, k) }
            val w = arena.allocate(weight.size.toLong(), 1).also { MemorySegment.copy(weight, 0, it, ValueLayout.JAVA_BYTE, 0L, weight.size) }
            val y = arena.allocate(n * 4L, 4)
            bind(symbol).invoke(x, 0, w, weightOffset, k, n, y, 0)
            FloatArray(n) { y.getAtIndex(ValueLayout.JAVA_FLOAT, it.toLong()) }
        }

    private fun u(b: Byte): Int = b.toInt() and 0xFF
    private fun half(bytes: ByteArray, at: Int): Double =
        java.lang.Float.float16ToFloat((u(bytes[at]) or (u(bytes[at + 1]) shl 8)).toShort()).toDouble()

    /** Random blocks whose FP16 scales are finite: both signs, subnormals included. */
    private fun randomWeight(f: Format, k: Int, n: Int, rng: Random): ByteArray {
        val bytes = rng.nextBytes(k / f.blockSize * n * f.bytesPerBlock)
        for (base in bytes.indices step f.bytesPerBlock) for (at in f.scalesAt) {
            bytes[base + at + 1] = (u(bytes[base + at + 1]) and 0xBF).toByte() // exponent below 16
        }
        return bytes
    }

    private fun toFeedOrder(f: Format, fileOrder: ByteArray, k: Int, n: Int): ByteArray {
        val perRow = k / f.blockSize
        val out = ByteArray(fileOrder.size)
        for (o in 0 until n) for (b in 0 until perRow) {
            val from = (o * perRow + b) * f.bytesPerBlock
            fileOrder.copyInto(out, (b * n + o) * f.bytesPerBlock, from, from + f.bytesPerBlock)
        }
        return out
    }

    /** One block of int8 activations and its scale: `round(x · 127 / max|x|)`, as the K-quant kernels do. */
    private fun quantize(x: FloatArray, from: Int): Pair<IntArray, Double> {
        var max = 0f
        for (i in 0 until 256) max = maxOf(max, abs(x[from + i]))
        if (max == 0f) return IntArray(256) to 0.0
        val inv = 127f / max
        return IntArray(256) { Math.rint((x[from + it] * inv).toDouble()).toInt().coerceIn(-127, 127) } to (max / 127f).toDouble()
    }

    private fun term(f: Format, x: FloatArray, xFrom: Int, w: ByteArray, at: Int): Double = when (f) {
        q4k -> {
            val (q8, dIn) = quantize(x, xFrom)
            var dot = 0L
            var mins = 0L
            for (s in 0 until 8) {
                val sc = at + 4
                val scale = if (s < 4) u(w[sc + s]) and 0x3F else (u(w[sc + s + 4]) and 0x0F) or ((u(w[sc + s - 4]) shr 6) shl 4)
                val min = if (s < 4) u(w[sc + s + 4]) and 0x3F else (u(w[sc + s + 4]) shr 4) or ((u(w[sc + s]) shr 6) shl 4)
                for (i in 0 until 32) {
                    val packed = u(w[at + 16 + s / 2 * 32 + i])
                    val code = if (s % 2 == 0) packed and 0x0F else packed shr 4
                    dot += scale * code * q8[s * 32 + i]
                    mins += min * q8[s * 32 + i]
                }
            }
            dIn * (half(w, at) * dot - half(w, at + 2) * mins)
        }
        q6k -> {
            val (q8, dIn) = quantize(x, xFrom)
            var dot = 0L
            for (i in 0 until 256) {
                val half = i / 128
                val part = i % 128 / 32
                val low = u(w[at + half * 64 + part % 2 * 32 + i % 32])
                val high = u(w[at + 128 + half * 32 + i % 32]) shr (2 * part) and 0x03
                val code = ((if (part < 2) low and 0x0F else low shr 4) or (high shl 4)) - 32
                dot += w[at + 192 + i / 16].toInt() * code * q8[i]
            }
            dIn * half(w, at + 208) * dot
        }
        q80 -> {
            var dot = 0.0
            for (i in 0 until 32) dot += x[xFrom + i].toDouble() * w[at + 2 + i]
            half(w, at) * dot
        }
        else -> error("no model of ${f.name}")
    }

    /** Checks both orders against the model, and the bits against each other and against single rows. */
    private fun check(f: Format, x: FloatArray, w: ByteArray, k: Int, n: Int, what: String) {
        val perRow = k / f.blockSize
        val file = run("${f.symbol}_rm", x, w, k, n)
        val feed = run(f.symbol, x, toFeedOrder(f, w, k, n), k, n)
        for (o in 0 until n) {
            // The tolerance follows the terms, not the sum, which can cancel.
            var expected = 0.0
            var size = 0.0
            for (b in 0 until perRow) {
                val t = term(f, x, b * f.blockSize, w, (o * perRow + b) * f.bytesPerBlock)
                expected += t
                size += abs(t)
            }
            val label = "${f.name} $what k=$k n=$n row $o"
            val largest = maxOf(size, termScale(f, x, w, o, perRow))
            assertTrue(abs(expected - file[o]) <= largest * 1e-6, "$label, file order: ${file[o]} vs $expected")
            assertTrue(abs(expected - feed[o]) <= largest * 1e-6, "$label, feed order: ${feed[o]} vs $expected")
            if (avx2Expected) assertEquals(file[o].toRawBits(), feed[o].toRawBits(), "$label: the orders differ")
        }
        for (o in 0 until n step maxOf(1, n / 7)) {
            val alone = run("${f.symbol}_rm", x, w, k, 1, o * perRow * f.bytesPerBlock)
            assertEquals(alone[0].toRawBits(), file[o].toRawBits(), "${f.name} $what k=$k n=$n row $o: the split changed the result")
        }
    }

    /** The largest term a row can have, for rounding inside a block: Σ |d| · 63 · 15 · 256 · max|x| and the like. */
    private fun termScale(f: Format, x: FloatArray, w: ByteArray, o: Int, perRow: Int): Double {
        val maxX = x.maxOf { abs(it) }.toDouble()
        var sum = 0.0
        for (b in 0 until perRow) for (at in f.scalesAt) sum += abs(half(w, (o * perRow + b) * f.bytesPerBlock + at))
        return sum * maxX * 63 * 32
    }

    @Test
    fun randomBlocksMatchTheModel() {
        val rng = Random(21)
        for (f in formats) for ((k, n) in listOf(256 to 1, 256 to 5, 1024 to 33, 2048 to 600)) {
            check(f, FloatArray(k) { rng.nextFloat() - 0.5f }, randomWeight(f, k, n, rng), k, n, "random")
        }
    }

    @Test
    fun extremeCodesAndActivationsDoNotSaturate() {
        val rng = Random(22)
        val k = 512
        val n = 8
        val activations = mapOf<String, (Int) -> Float>(
            "all max" to { 3f },
            "all min" to { -3f },
            "alternating" to { if (it % 2 == 0) 3f else -3f },
            "one spike" to { if (it == 300) 1e6f else 1e-6f },
        )
        for (f in formats) for (fill in listOf(0x00, 0xFF, 0x7F, 0x80)) for ((name, x) in activations) {
            val w = ByteArray(k / f.blockSize * n * f.bytesPerBlock) { fill.toByte() }
            for (base in w.indices step f.bytesPerBlock) for (at in f.scalesAt) {
                w[base + at] = rng.nextInt().toByte()
                w[base + at + 1] = 0x20
            }
            check(f, FloatArray(k, x), w, k, n, "fill $fill, $name")
        }
    }

    @Test
    fun zeroActivationGivesZero() {
        for (f in formats) {
            val y = run("${f.symbol}_rm", FloatArray(1024), randomWeight(f, 1024, 9, Random(23)), 1024, 9)
            assertTrue(y.all { it == 0f }, "${f.name}: ${y.toList()}")
        }
    }
}
