package sk.ainet.bench

import org.openjdk.jmh.annotations.Benchmark
import org.openjdk.jmh.annotations.BenchmarkMode
import org.openjdk.jmh.annotations.Level
import org.openjdk.jmh.annotations.Measurement
import org.openjdk.jmh.annotations.Mode
import org.openjdk.jmh.annotations.OutputTimeUnit
import org.openjdk.jmh.annotations.Param
import org.openjdk.jmh.annotations.Scope
import org.openjdk.jmh.annotations.Setup
import org.openjdk.jmh.annotations.State
import org.openjdk.jmh.annotations.Warmup
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32
import java.util.concurrent.TimeUnit

/**
 * Comparisons, logic and `where` on a million FP32 elements (#1705), with the Vector API
 * kernels and with the common scalar ones.
 *
 * `./gradlew :skainet-backends:benchmarks:jvm-cpu-jmh:jmh -PjmhIncludes='BoolOps1MBench.*'`
 */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(time = 1)
@Measurement(time = 1)
open class BoolOps1MBench {
    @Param("true", "false")
    var vectorEnabled: String = "true"

    private val dataFactory = DenseTensorDataFactory()
    private lateinit var ctx: DirectCpuExecutionContext

    private lateinit var a: Tensor<FP32, Float>
    private lateinit var b: Tensor<FP32, Float>
    private lateinit var one: Tensor<FP32, Float>
    private lateinit var row: Tensor<FP32, Float>
    private lateinit var grid: Tensor<FP32, Float>
    private lateinit var p: Tensor<Bool, Boolean>
    private lateinit var q: Tensor<Bool, Boolean>

    private fun floats(shape: Shape, value: (Int) -> Float): Tensor<FP32, Float> =
        VoidOpsTensor(dataFactory.fromFloatArray<FP32, Float>(shape, FP32::class, FloatArray(shape.volume, value)), FP32::class)

    @Setup(Level.Trial)
    fun setup() {
        System.setProperty("skainet.cpu.vector.enabled", vectorEnabled)
        ctx = DirectCpuExecutionContext()
        val n = 1_000_000
        // No pattern a branch predictor can learn: the outcome of a comparison changes at random.
        var state = 12345
        fun next(): Float {
            state = state * 1103515245 + 12345
            return ((state ushr 8) and 0xFFFF) / 65536f - 0.5f
        }
        a = floats(Shape(n)) { next() }
        b = floats(Shape(n)) { next() }
        one = floats(Shape(1)) { 0f }
        grid = floats(Shape(1000, 1000)) { next() }
        row = floats(Shape(1000)) { next() }
        p = ctx.ops.greater(a, b)
        q = ctx.ops.less(a, one)
    }

    @Benchmark
    fun greater_same_shape(): Any = ctx.ops.greater(a, b)

    @Benchmark
    fun greater_one_value(): Any = ctx.ops.greater(a, one)

    @Benchmark
    fun greater_row_broadcast(): Any = ctx.ops.greater(grid, row)

    @Benchmark
    fun logical_and(): Any = ctx.ops.logicalAnd(p, q)

    @Benchmark
    fun logical_not(): Any = ctx.ops.logicalNot(p)

    @Benchmark
    fun where_same_shape(): Any = ctx.ops.where(p, a, b)

    @Benchmark
    fun where_one_value(): Any = ctx.ops.where(p, a, one)
}
