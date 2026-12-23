package sk.ainet.bench

import org.openjdk.jmh.annotations.*
import java.util.concurrent.TimeUnit
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.DataTensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32

@State(Scope.Benchmark)
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
open class ElementwiseAdd1MBench {
    @Param("true", "false")
    var vectorEnabled: String = "true"

    private val dataFactory = DenseTensorDataFactory()
    private lateinit var ctx: CpuExecutionContext

    private lateinit var a: DataTensor<FP32, Float>
    private lateinit var b: DataTensor<FP32, Float>

    @Setup(Level.Trial)
    fun setup() {
        // Toggle vector path via system property
        System.setProperty("skainet.cpu.vector.enabled", vectorEnabled)
        // Leave BLAS as-is for elementwise
        ctx = CpuExecutionContext()
        val n = 1_000_000
        val shape = Shape(n)
        val arrA = FloatArray(n) { it.toFloat() * 0.5f }
        val arrB = FloatArray(n) { 1f }
        val dataA = dataFactory.fromFloatArray<FP32, Float>(shape, FP32::class, arrA)
        val dataB = dataFactory.fromFloatArray<FP32, Float>(shape, FP32::class, arrB)
        a = DataTensor(dataA, FP32::class)
        b = DataTensor(dataB, FP32::class)
    }

    @Benchmark
    fun add_1M_fp32(): Any {
        // Return the result tensor so JIT cannot dead-code eliminate work
        return ctx.ops.add(a, b)
    }
}
