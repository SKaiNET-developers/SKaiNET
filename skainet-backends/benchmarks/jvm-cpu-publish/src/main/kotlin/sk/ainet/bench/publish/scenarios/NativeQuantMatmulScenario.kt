package sk.ainet.bench.publish.scenarios

import sk.ainet.backend.api.kernel.KernelDispatch
import sk.ainet.bench.publish.runner.Scenario
import sk.ainet.exec.kernel.FfmRowMajorKernelPack
import sk.ainet.lang.memory.DirectBufferStorage
import sk.ainet.lang.memory.Scope
import sk.ainet.lang.memory.Storage
import sk.ainet.lang.memory.TensorView
import sk.ainet.lang.memory.trace.RecordingTraceSink
import sk.ainet.lang.memory.trace.TraceEvent
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.BufferPackedTensorData
import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.FP32
import kotlin.random.Random

/**
 * FP32 activation × packed weight in GGUF file order through [KernelDispatch], on the native
 * (FFM) row-major kernels: what a decode step of a mapped GGUF model runs. The other quantized
 * scenarios time the Panama and scalar kernels, which a JVM with the native library does not use
 * for these weights.
 *
 * The provider names format and threads: `native-q4_k-1t`, `native-q6_k-4t` and so on. The C
 * kernels have a fixed pool of four threads that serves calls of 512 rows or more, so the
 * one-thread variant multiplies the same matrix in slices of 256 rows.
 *
 * Primary metric: GOP/s over `2·k·n` ops, as in the other matmul scenarios. Half of it is the
 * number of weights per second.
 */
internal class NativeQuantMatmulScenario(
    smoke: Boolean,
    private val providerName: String,
) : Scenario {
    override val id: String = "engine-native-quant-matmul"
    override val suite: String = "skainet-engine"
    override val primaryMetric: String = "gops"
    override val unit: String = "gops"
    override val higherIsBetter: Boolean = true
    override val kernelProvider: String = providerName

    private val format: Format
    private val threads: Int

    init {
        val match = Regex("native-(q4_k|q6_k|q8_0)-([14])t").matchEntire(providerName.lowercase())
            ?: error("unknown kernel provider: $providerName (use 'native-<q4_k|q6_k|q8_0>-<1|4>t')")
        format = Format.entries.first { it.name.equals(match.groupValues[1], ignoreCase = true) }
        threads = match.groupValues[2].toInt()
    }

    private val inputDim: Int = if (smoke) 1024 else 4096
    private val outputDim: Int = if (smoke) 1024 else 4096

    /** One call takes a few milliseconds; a sample repeats it to stay clear of timer and pool noise. */
    private val repeats: Int = if (smoke) 4 else 32

    override val parameters: Map<String, String> = mapOf(
        "input_dim" to inputDim.toString(),
        "output_dim" to outputDim.toString(),
        "format" to format.name,
        "threads" to threads.toString(),
        "kernel" to providerName,
    )

    private enum class Format(
        val encoding: TensorEncoding,
        val blockSize: Int,
        val bytesPerBlock: Int,
        /** Byte offsets of the FP16 scales in a block. */
        val scalesAt: IntArray,
    ) {
        Q4_K(TensorEncoding.Q4_K, 256, 144, intArrayOf(0, 2)),
        Q6_K(TensorEncoding.Q6_K, 256, 210, intArrayOf(208)),
        Q8_0(TensorEncoding.Q8_0, 32, 34, intArrayOf(0)),
    }

    private lateinit var activation: TensorView
    private lateinit var weights: List<TensorView>
    private lateinit var out: TensorView

    override fun setup() {
        KernelDispatch.clearForTesting()
        FfmRowMajorKernelPack.install()

        val rows = if (threads == 1) SINGLE_THREAD_ROWS else outputDim
        val rng = Random((inputDim + outputDim).toLong())
        weights = List(outputDim / rows) { slice(rows, rng) }
        activation = TensorView.dense(
            Storage.Heap.wrap(FloatArray(inputDim) { rng.nextFloat() - 0.5f }),
            Shape(1, inputDim), FP32,
        )
        out = TensorView.dense(Storage.Heap.floats(rows), Shape(1, rows), FP32)

        val sink = RecordingTraceSink()
        KernelDispatch.matmul(activation, weights[0], out, Scope.Ambient, sink = sink)
        val kernels = sink.events().filterIsInstance<TraceEvent.KernelRun>().map { it.kernel }
        check(kernels == listOf("ffm-rowmajor-${format.encoding.name}")) {
            "the native ${format.name} kernel did not serve this matmul: $kernels"
        }
    }

    private fun slice(rows: Int, rng: Random): TensorView {
        val blocks = inputDim / format.blockSize * rows
        val bytes = rng.nextBytes(blocks * format.bytesPerBlock)
        // Scales of 2^-7, so that the outputs stay finite.
        for (block in 0 until blocks) for (at in format.scalesAt) {
            bytes[block * format.bytesPerBlock + at] = 0x00
            bytes[block * format.bytesPerBlock + at + 1] = 0x20
        }
        val storage = DirectBufferStorage.allocate(bytes.size)
        storage.copyFrom(bytes, 0, 0L, bytes.size)
        return BufferPackedTensorData(Shape(rows, inputDim), storage, format.encoding).packedView
    }

    override fun runOnce(): Double {
        val start = System.nanoTime()
        repeat(repeats) {
            for (weight in weights) KernelDispatch.matmul(activation, weight, out, Scope.Ambient)
        }
        val elapsedNs = System.nanoTime() - start
        @Suppress("UNUSED_VARIABLE") val sink = out.get(0, 0)
        val ops = 2.0 * inputDim.toDouble() * outputDim.toDouble() * repeats
        return (ops / (elapsedNs / 1_000_000_000.0)) / 1e9
    }

    override fun teardown() {
        KernelDispatch.clearForTesting()
    }

    private companion object {
        /** Below the 512-row threshold of the kernels' thread pool. */
        const val SINGLE_THREAD_ROWS = 256
    }
}
