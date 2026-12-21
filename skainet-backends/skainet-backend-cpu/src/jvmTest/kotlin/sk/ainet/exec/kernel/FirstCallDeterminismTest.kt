package sk.ainet.exec.kernel

import jdk.incubator.vector.FloatVector
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * A kernel gives the same bits on its first call in a JVM as after it was compiled (#1261).
 *
 * `reduceLanes(ADD)` adds the lanes one after the other in the interpreter and in pairs once C2
 * has compiled the kernel, so a first call differed in the last bit from later ones. The kernels
 * add the lanes in a fixed order now ([sumLanes]), the one C2 uses.
 */
class FirstCallDeterminismTest {

    @Test
    fun `sumLanes adds the lanes in its fixed order, before and after it is compiled`() {
        val species = FloatVector.SPECIES_PREFERRED
        val lanes = species.length()
        val rng = Random(1261)
        val values = FloatArray(lanes * 4096) { (rng.nextFloat() - 0.5f) * tenToThe(rng.nextInt(-3, 3)) }
        // 60 rounds of 4096 sums: the first run in the interpreter, the last ones compiled by C2.
        repeat(60) { round ->
            for (i in 0 until 4096) {
                val sum = FloatVector.fromArray(species, values, i * lanes).sumLanes()
                val expected = sumInLaneOrder(values.copyOfRange(i * lanes, (i + 1) * lanes))
                assertEquals(expected.toRawBits(), sum.toRawBits(), "round $round, vector $i")
            }
        }
    }

    @Test
    fun `the two orders are the trees they are documented as`() {
        // Values chosen so that each grouping rounds differently.
        val v = floatArrayOf(1e8f, 1f, -1e8f, 1f, 3f, 1e-3f, 5f, 7e7f)
        assertEquals(((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7])), sumInLaneOrder(v.copyOf(), neighboursFirst = true))
        assertEquals(((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7])), sumInLaneOrder(v.copyOf(), neighboursFirst = false))
        val w = v.copyOf(4)
        assertEquals((w[0] + w[1]) + (w[2] + w[3]), sumInLaneOrder(w.copyOf(), neighboursFirst = true))
        assertEquals((w[0] + w[2]) + (w[1] + w[3]), sumInLaneOrder(w.copyOf(), neighboursFirst = false))
    }

    @Test
    fun `the first matmul of a fresh JVM equals later ones`() {
        val java = File(System.getProperty("java.home"), "bin/java").path
        val report = StringBuilder()
        var failed = 0
        // One JVM per shape: after the first shape the kernels it shares with the next are compiled.
        for (shape in FirstCallProbe.shapes.indices) {
            val process = ProcessBuilder(
                java, "--enable-preview", "--add-modules", "jdk.incubator.vector",
                "-cp", System.getProperty("java.class.path"),
                "sk.ainet.exec.kernel.FirstCallProbe", shape.toString(),
            ).redirectErrorStream(true).start()
            val output = process.inputStream.bufferedReader().readText()
            if (process.waitFor() != 0) failed++
            report.append(output.lines().filter { it.startsWith("matmul") || it.startsWith("Exception") }.joinToString("\n")).append('\n')
        }
        println(report)
        assertEquals(0, failed, "the first call of a kernel differed from a later one:\n$report")
    }

    private fun tenToThe(exponent: Int): Float = Math.pow(10.0, exponent.toDouble()).toFloat()
}

/**
 * Runs in a JVM of its own, where nothing is compiled yet: keeps the result of the first matmul of
 * the shape with the given index, calls it until C2 has compiled the kernel, and counts the elements that changed.
 * Exit code 1 if any did.
 */
object FirstCallProbe {
    // (m, k, n): the tiled 4x3 path twice (one K-tile, several), small m, a row vector, a column result, odd sizes with tails.
    val shapes: List<Triple<Int, Int, Int>> = listOf(
        Triple(300, 64, 512), Triple(512, 512, 512), Triple(64, 256, 64), Triple(2, 64, 2), Triple(1, 128, 7), Triple(7, 100, 1), Triple(3, 33, 5),
    )

    @JvmStatic
    fun main(args: Array<String>) {
        val ctx = DirectCpuExecutionContext()
        var changed = 0
        run {
            val (m, k, n) = shapes[args[0].toInt()]
            val rng = Random(m * 31 + k * 7 + n)
            val a = FloatArray(m * k) { rng.nextFloat() - 0.5f }
            val b = FloatArray(k * n) { rng.nextFloat() - 0.5f }
            fun matmul(): FloatArray = ctx.ops.matmul(
                ctx.fromFloatArray<FP32, Float>(Shape(m, k), FP32::class, a),
                ctx.fromFloatArray<FP32, Float>(Shape(k, n), FP32::class, b),
            ).data.copyToFloatArray()

            val first = matmul()
            val calls = maxOf(200, 40_000_000 / (m * k * n))
            repeat(calls) { matmul() }
            val later = matmul()
            val diff = first.indices.count { first[it].toRawBits() != later[it].toRawBits() }
            println("matmul ${m}x$k * ${k}x$n: $diff of ${first.size} elements differ between call 1 and call ${calls + 2}, later result hash ${later.contentHashCode()}")
            changed += diff
        }
        if (changed > 0) kotlin.system.exitProcess(1)
    }
}
