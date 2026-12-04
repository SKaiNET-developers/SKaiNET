package sk.ainet.io.onnx

import onnx.ModelProto
import onnx.TensorProto
import pbandk.decodeFromByteArray
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * The #1279 gate: the pinned upstream `silero_vad.onnx` (v6.3) imports through
 * [OnnxToComputeGraphImporter] without hand edits — `sr` pinned to 16000 folds the
 * sample-rate `If` — and its speech probabilities match ONNX Runtime within 1e-4 over 1050
 * consecutive frames (three clips) with the `[2, 1, 128]` state carried across calls.
 *
 * The model is not committed: `./gradlew :skainet-io:skainet-io-onnx:downloadSileroVadFixture`
 * fetches and verifies it; the test skips when it is absent. The ONNX Runtime values are
 * ground truth suite TS-012 of `skainet-ground-truth`, exported as [SileroVadGroundTruth];
 * the suite's README defines how the audio is generated and fed.
 */
class SileroVadImportParityTest {

    private val fixture = File(System.getProperty("skainet.test.fixturesDir") ?: "build/test-fixtures")
        .resolve("silero_vad.onnx")

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)

    private fun tensor(shape: Shape, data: FloatArray): Tensor<FP32, Float> =
        ctx.fromFloatArray(shape, FP32::class, data)

    /** The audio generator of the suite, bit for bit (see TS-012/README.md). */
    private class Lcg(seed: Long) {
        private var state = seed and 0x7FFFFFFFL
        fun nextSample(): Float {
            state = (1103515245L * state + 12345L) and 0x7FFFFFFFL
            return (state.toDouble() / 1073741824.0 - 1.0).toFloat()
        }
    }

    private fun decodeFloats(proto: TensorProto): FloatArray? {
        if (proto.dataType != TensorProto.DataType.FLOAT.value) return null
        if (proto.floatData.isNotEmpty()) return proto.floatData.toFloatArray()
        val raw = proto.rawData.array
        if (raw.size % 4 != 0) return null
        return FloatArray(raw.size / 4) { i ->
            Float.fromBits(
                (raw[i * 4].toInt() and 0xFF) or
                    ((raw[i * 4 + 1].toInt() and 0xFF) shl 8) or
                    ((raw[i * 4 + 2].toInt() and 0xFF) shl 16) or
                    ((raw[i * 4 + 3].toInt() and 0xFF) shl 24)
            )
        }
    }

    @Test
    fun sileroVad_importedGraph_matchesTheOnnxRuntimeGolden() {
        if (!fixture.exists()) {
            println(
                "SKIPPED: ${fixture.absolutePath} not present — " +
                    "run ./gradlew :skainet-io:skainet-io-onnx:downloadSileroVadFixture"
            )
            return
        }

        val clips = SileroVadGroundTruth.cases
        check(clips.all { it.operation == "onnx.silero_vad" && it.int("sample_rate") == 16000 }) {
            "the suite must hold Silero VAD clips recorded at 16 kHz"
        }
        val model = ModelProto.decodeFromByteArray(fixture.readBytes())
        val graph = OnnxToComputeGraphImporter().import(
            model.toGraphView(),
            OnnxImportOptions(pinnedInputs = mapOf("sr" to 16000L)),
        )

        // No node may remain unexecutable: the import must cover the whole 16 kHz branch.
        val placeholders = graph.nodes.filter { it.operation.parameters.containsKey("reason") }
        assertTrue(placeholders.isEmpty(), "unconverted nodes: ${placeholders.map { it.id to it.operation.name }}")

        // Materialize every float initializer from its proto — the same bytes ORT reads.
        val weights = mutableMapOf<String, Tensor<FP32, Float>>()
        for (node in graph.nodes) {
            if (node.operationName != "onnx_initializer") continue
            val proto = node.metadata["initializer"] as? TensorProto ?: continue
            val values = decodeFloats(proto) ?: continue
            val dims = proto.dims.map { it.toInt() }.toIntArray()
            val name = node.operation.parameters["name"] as String
            weights[name] = tensor(if (dims.isEmpty()) Shape(1) else Shape(*dims), values)
        }
        assertTrue(weights.isNotEmpty(), "no float initializers materialized")

        val outputNodeId = graph.nodes.first { n -> n.outputs.any { it.name == "output" } }.id
        val stateNodeId = graph.nodes.first { n -> n.outputs.any { it.name == "stateN" } }.id
        val executor = ComputeGraphExecutor(graph, DefaultCpuOps(DenseTensorDataFactory()))

        var worst = 0f
        for (clip in clips) {
            val seed = clip.int("seed")!!
            val frameLen = clip.int("frame")!!
            val contextLen = clip.int("context")!!
            check(clip.result.data.size == clip.int("frames")) { "${clip.name}: one probability per frame" }
            val rng = Lcg(seed.toLong())
            var state = tensor(Shape(2, 1, 128), FloatArray(2 * 128))
            var context = FloatArray(contextLen)
            clip.result.data.forEachIndexed { frameIdx, expected ->
                val frame = FloatArray(frameLen) { rng.nextSample() }
                val input = tensor(Shape(1, contextLen + frameLen), context + frame)
                val results = executor.execute<FP32, Float>(
                    weights + mapOf("input" to input, "state" to state)
                )
                val prob = results.getValue(outputNodeId).data.get(0, 0) as Float
                val diff = abs(prob - expected)
                if (diff > worst) worst = diff
                assertTrue(
                    diff <= 1e-4f,
                    "clip $seed frame $frameIdx: got $prob, ORT $expected (|diff| = $diff)"
                )
                state = results.getValue(stateNodeId)
                context = frame.copyOfRange(frameLen - contextLen, frameLen)
            }
        }
        println("Silero VAD parity: ${clips.sumOf { it.result.data.size }} frames, worst |diff| = $worst")
    }
}
