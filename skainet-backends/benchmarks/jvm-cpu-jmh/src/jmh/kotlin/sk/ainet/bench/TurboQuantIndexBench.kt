package sk.ainet.bench

import org.openjdk.jmh.annotations.*
import sk.ainet.index.turbovec.TurboQuantIndex
import java.util.concurrent.TimeUnit

/**
 * Encode and search speed of `TurboQuantIndex`, for comparison with the Rust
 * library turbovec on the same machine and the same data.
 *
 * Data: the linear congruential generator of the turbovec test fixtures (uniform coordinates
 * in [-1, 1)), seed 42 for the stored vectors and 4242 for 100 queries; a calibration fitted
 * from the first 2000 vectors; k = 10. The Rust side of the comparison runs the same cells.
 *
 * `vectorEnabled=false` selects the scalar scan kernel (what non-JVM targets run, though at
 * JVM speed).
 *
 * Run: ./gradlew :skainet-backends:benchmarks:jvm-cpu-jmh:jmh -PjmhIncludes='TurboQuantIndexBench.*'
 */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 2)
@Measurement(iterations = 5, time = 2)
@Fork(1)
open class TurboQuantIndexBench {
    /** `dim x bitWidth x vectors`. */
    @Param("768x4x100000", "768x2x100000", "1536x4x20000", "128x3x100000")
    var cell: String = "768x4x100000"

    @Param("true", "false")
    var vectorEnabled: String = "true"

    private var dim = 0
    private var bitWidth = 0
    private var count = 0
    private lateinit var vectors: FloatArray
    private lateinit var queries: FloatArray
    private lateinit var oneQuery: Array<FloatArray>
    private lateinit var index: TurboQuantIndex
    private var next = 0

    private fun lcgVectors(n: Int, dim: Int, seed: ULong): FloatArray {
        var state = seed or 1uL
        return FloatArray(n * dim) {
            state = state * 6364136223846793005uL + 1442695040888963407uL
            ((state shr 32).toLong().toDouble() / 2147483648.0 - 1.0).toFloat()
        }
    }

    @Setup(Level.Trial)
    fun setup() {
        // Read once per JVM, at the first index: must be set before it.
        System.setProperty("skainet.index.vector.enabled", vectorEnabled)
        val parts = cell.split("x").map { it.toInt() }
        dim = parts[0]
        bitWidth = parts[1]
        count = parts[2]
        vectors = lcgVectors(count, dim, 42uL)
        queries = lcgVectors(QUERIES, dim, 4242uL)
        oneQuery = Array(QUERIES) { queries.copyOfRange(it * dim, (it + 1) * dim) }
        index = TurboQuantIndex(dim, bitWidth)
        index.calibrate(vectors.copyOf(CALIBRATION_ROWS * dim))
        index.add(vectors)
    }

    /** One query against the whole index. */
    @Benchmark
    fun searchOne(): Float {
        val q = oneQuery[next]
        next = (next + 1) % QUERIES
        return index.search(q, K).scores[0]
    }

    /** 100 queries in one call. */
    @Benchmark
    fun searchBatch(): Float = index.search(queries, K).scores[0]

    private companion object {
        const val QUERIES = 100
        const val K = 10
        const val CALIBRATION_ROWS = 2000
    }
}

/**
 * Encode speed. One invocation adds [ROWS] vectors to an empty, calibrated index;
 * creating that index (codebook, calibration fit) is outside the measurement.
 *
 * Same data as [TurboQuantIndexBench]. The scan kernel has no part in `add`.
 */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 2)
@Measurement(iterations = 5, time = 2)
@Fork(1)
open class TurboQuantIndexAddBench {
    /** `dim x bitWidth`. */
    @Param("768x4", "768x2", "1536x4", "128x3")
    var cell: String = "768x4"

    private var dim = 0
    private var bitWidth = 0
    private lateinit var rows: FloatArray
    private lateinit var sample: FloatArray
    private lateinit var fresh: TurboQuantIndex

    @Setup(Level.Trial)
    fun setup() {
        val parts = cell.split("x").map { it.toInt() }
        dim = parts[0]
        bitWidth = parts[1]
        var state = 42uL or 1uL
        rows = FloatArray(ROWS * dim) {
            state = state * 6364136223846793005uL + 1442695040888963407uL
            ((state shr 32).toLong().toDouble() / 2147483648.0 - 1.0).toFloat()
        }
        sample = rows.copyOf(2000 * dim)
    }

    // An invocation takes hundreds of milliseconds, so a per-invocation setup does not distort it.
    @Setup(Level.Invocation)
    fun emptyIndex() {
        fresh = TurboQuantIndex(dim, bitWidth)
        fresh.calibrate(sample)
    }

    @Benchmark
    fun add(): Int {
        fresh.add(rows)
        return fresh.size
    }

    private companion object {
        const val ROWS = 10_000
    }
}
