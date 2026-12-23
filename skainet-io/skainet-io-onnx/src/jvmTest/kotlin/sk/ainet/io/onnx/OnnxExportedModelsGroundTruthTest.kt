package sk.ainet.io.onnx

import onnx.ModelProto
import pbandk.decodeFromByteArray
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.FP32
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Whole networks against the importer (#1772): every case of ground truth suite TS-026 holds a
 * model as `torch.onnx.export` wrote it, one input and the result of ONNX Runtime. The model is
 * imported from its bytes, as a file would be, and run in the graph executor on the CPU backend.
 *
 * The networks are the fixed-shape part of two detectors, narrow enough to be stored: backbone,
 * feature pyramid and heads. What a single-operator case of TS-023 cannot show is here: the
 * bounds of `Clip` as `Constant` nodes, a `Resize` to a size that is computed from a `Shape`,
 * shapes the model does not declare for the values inside it, and a hundred nodes in a row.
 */
class OnnxExportedModelsGroundTruthTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    private fun String.hexToBytes(): ByteArray =
        ByteArray(length / 2) { substring(2 * it, 2 * it + 2).toInt(16).toByte() }

    private fun viewOf(case: OnnxExportedModelsGroundTruth.Case): OnnxGraphView =
        ModelProto.decodeFromByteArray(case.strings.getValue("model").hexToBytes()).toGraphView()

    /** `null` when SKaiNET agrees with ONNX Runtime on [case], else what differs. */
    private fun differenceOf(case: OnnxExportedModelsGroundTruth.Case): String? = try {
        val view = viewOf(case)
        check(view.opsetImports[OnnxOpset.DOMAIN] == case.int("opset")?.toLong()) { "the opset of the model" }
        val importer = OnnxToComputeGraphImporter()
        val problems = importer.problems(view)
        check(problems.isEmpty()) { "the importer refuses the model: ${problems.take(3)}" }
        // The executor returns the first output of the last nodes; a node that reads `result`
        // makes that the output of the model whatever its last node is.
        val probe = OnnxNodeView("probe", "Identity", listOf("result"), listOf("probe_result"), emptyMap())
        val graph = importer.import(view.copy(nodes = view.nodes + probe, outputs = emptyList()))
        val input = case.inputs.single()
        val feed = "input_0" to ctx.fromFloatArray<FP32, Float>(Shape(*input.shape), FP32::class, input.data)
        val result = ComputeGraphExecutor(graph, ops)
            .executeMixed(OnnxWeightLoader.loadConstants(graph, ctx) + feed).getValue("probe")

        val shape = result.shape.dimensions.toList()
        val values = result.data.copyToFloatArray()
        val expected = case.result.data
        fun distance(i: Int): Float = abs(expected[i] - values.getOrElse(i) { Float.NaN })
        val worst = expected.indices.maxByOrNull { distance(it).let { d -> if (d.isNaN()) Float.POSITIVE_INFINITY else d } }
        when {
            shape != case.result.shape.toList() -> "shape $shape, ONNX Runtime ${case.result.shape.toList()}"
            worst != null && !(distance(worst) <= ATOL + RTOL * abs(expected[worst])) ->
                "value $worst is ${values[worst]}, ONNX Runtime ${expected[worst]}"
            else -> null
        }
    } catch (e: Throwable) {
        "${e::class.simpleName}: ${e.message?.lineSequence()?.take(3)?.joinToString(" ")}"
    }

    @Test
    fun every_exported_network_gives_the_result_of_onnx_runtime() {
        val differences = OnnxExportedModelsGroundTruth.cases.mapNotNull { case ->
            differenceOf(case)?.let { "${case.name} (opset ${case.int("opset")}): $it" }
        }
        assertTrue(
            differences.isEmpty(),
            "${differences.size} of ${OnnxExportedModelsGroundTruth.cases.size} networks differ:\n" + differences.joinToString("\n"),
        )
    }

    @Test
    fun the_results_are_of_a_size_that_makes_the_comparison_mean_something() {
        for (case in OnnxExportedModelsGroundTruth.cases) {
            val largest = case.result.data.maxOf { abs(it) }
            assertTrue(largest > 0.1f, "${case.name}: the largest result is $largest")
            assertTrue(case.result.data.toSet().size > case.result.data.size / 2, "${case.name}: most results are equal")
        }
    }

    @Test
    fun the_networks_hold_the_forms_an_exporter_writes() {
        val opsets = OnnxExportedModelsGroundTruth.cases.mapNotNull { it.int("opset") }.toSet()
        assertTrue(OnnxOpset.OLDEST in opsets, "no network at the oldest accepted opset: $opsets")
        assertTrue(opsets.all { it in OnnxOpset.OLDEST..OnnxOpset.NEWEST }, "opsets of the suite: $opsets")
        for (case in OnnxExportedModelsGroundTruth.cases) {
            val view = viewOf(case)
            val operators = view.nodes.groupingBy { it.opType }.eachCount()
            assertEquals(case.strings.getValue("operators"), operators.toSortedMap().entries.joinToString(" ") { "${it.key}:${it.value}" }, case.name)
            assertTrue(view.nodes.size > 100, "${case.name}: ${view.nodes.size} nodes")
            // A resize to the size of another map, with that size computed from its shape.
            assertTrue("Resize" in operators && "Shape" in operators, "${case.name}: $operators")
            // The exporter declares no shape for the values inside the graph.
            assertTrue(view.valueInfos.keys.none { it != "input_0" && it != "result" }, "${case.name}: declared shapes inside the graph")
        }
        // ReLU6 is a Clip whose bounds are Constant nodes.
        val mobile = viewOf(OnnxExportedModelsGroundTruth.cases.first { it.name.startsWith("mobile") })
        val constants = mobile.nodes.filter { it.opType == "Constant" }.flatMap { it.outputs }.toSet()
        assertTrue(mobile.nodes.any { it.opType == "Clip" && it.inputs.drop(1).all { bound -> bound in constants } }, "no Clip with Constant bounds")
    }

    private companion object {
        // As for the single operators of TS-023. The networks agree to about one part in a million.
        const val ATOL = 1e-5f
        const val RTOL = 1e-5f
    }
}
