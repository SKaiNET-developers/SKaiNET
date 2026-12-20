package sk.ainet.io.onnx

import onnx.ModelProto
import pbandk.decodeFromByteArray
import java.io.File
import kotlin.test.Test

/**
 * Dumps the supported ONNX operators to `build/generated/coverage/onnx-coverage.json`, for the
 * ONNX column and table of the operator coverage matrix (`generateDocs`).
 *
 * Each entry holds the name and limits from [OnnxOperators.supported], the names of the
 * operations the operator ran as when the models of ground truth suite TS-023 were imported, and
 * the number of those models. An operator without a model has neither.
 */
class OnnxCoverageDumpTest {

    private fun String.hexToBytes(): ByteArray =
        ByteArray(length / 2) { substring(2 * it, 2 * it + 2).toInt(16).toByte() }

    private fun String.json(): String = "\"" + replace("\\", "\\\\").replace("\"", "\\\"") + "\""

    @Test
    fun dump_onnx_coverage() {
        val runsAs = sortedMapOf<String, MutableSet<String>>()
        val cases = mutableMapOf<String, Int>()
        for (case in OnnxOperatorsGroundTruth.cases) {
            val operator = case.operation.removePrefix("onnx.")
            cases[operator] = (cases[operator] ?: 0) + 1
            val view = ModelProto.decodeFromByteArray(case.strings.getValue("model").hexToBytes()).toGraphView()
            // A model outside the limits of its operator is refused; it adds a case, not an operation.
            val graph = runCatching { OnnxToComputeGraphImporter().import(view) }.getOrNull() ?: continue
            graph.nodes.firstOrNull { it.id == "node" }?.let { runsAs.getOrPut(operator) { sortedSetOf() } += it.operation.name }
        }
        val json = OnnxOperators.supported.joinToString(",\n", prefix = "[\n", postfix = "\n]\n") { operator ->
            val names = runsAs[operator.name].orEmpty().joinToString(", ") { it.json() }
            "  {\"name\": ${operator.name.json()}, \"limits\": ${operator.limits.json()}, " +
                "\"runsAs\": [$names], \"cases\": ${cases[operator.name] ?: 0}}"
        }
        val outDir = File("build/generated/coverage").apply { mkdirs() }
        File(outDir, "onnx-coverage.json").writeText(json)
    }
}
