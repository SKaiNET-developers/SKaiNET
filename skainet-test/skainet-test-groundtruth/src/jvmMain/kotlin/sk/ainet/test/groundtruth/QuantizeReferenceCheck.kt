package sk.ainet.test.groundtruth

import sk.ainet.lang.memory.TernaryCodec
import sk.ainet.lang.tensor.data.Q4_0Quantizer
import sk.ainet.lang.tensor.data.Q8_0Quantizer
import java.io.File
import kotlin.system.exitProcess

/**
 * Holds SKaiNET's quantizers to llama.cpp: for every case of suite TS-102 in
 * `skainet-ground-truth/llamacpp`, the floats of the case are quantized here and the bytes are
 * compared with the blocks llama.cpp's own `quantize_*` wrote for them. No tolerance applies.
 *
 * The suite covers every type llama.cpp can write. SKaiNET has a quantizer for a few of them
 * ([QUANTIZERS]); the others are listed as not implemented and do not fail the check.
 *
 * Usage: `QuantizeReferenceCheck <resultsDir>`
 */
public object QuantizeReferenceCheck {

    private const val SUITE = "TS-102"

    /** GGML type name -> the SKaiNET quantizer that writes its blocks. */
    private val QUANTIZERS: Map<String, (FloatArray) -> ByteArray> = linkedMapOf(
        "Q4_0" to Q4_0Quantizer::quantizeToBytes,
        "Q8_0" to Q8_0Quantizer::quantizeToBytes,
        "TQ1_0" to TernaryCodec::encodeTq1_0,
        "TQ2_0" to TernaryCodec::encodeTq2_0,
    )

    /** One case that SKaiNET quantizes differently: how many bytes differ, and the first one. */
    public class Difference(public val type: String, public val case: String, public val bytes: Int, public val of: Int, public val first: Int)

    /** The result of [compare]: what was compared, what differs, and what has no quantizer. */
    public class Report(public val compared: Int, public val differences: List<Difference>, public val notImplemented: List<String>)

    /** Compare every `quantize.` case of [cases] that llama.cpp accepted and SKaiNET can quantize. */
    public fun compare(cases: List<GroundTruthTestCase>): Report {
        val ofSuite = cases.filter { it.operationName.startsWith("quantize.") }
            .sortedBy { (it.rawOpParams["order"] as Number).toInt() }
        val differences = ArrayList<Difference>()
        val notImplemented = LinkedHashSet<String>()
        var compared = 0
        for (case in ofSuite) {
            val type = case.operationName.removePrefix("quantize.")
            val quantizer = QUANTIZERS[type]
            if (quantizer == null) {
                notImplemented += type
                continue
            }
            // llama.cpp asserts on some input; such a case has no blocks.
            if ((case.rawOpParams["accepted"] as Number).toInt() == 0) continue
            val expected = ByteArray(case.expectedOutput.size) { case.expectedOutput.data[it].toInt().toByte() }
            val actual = quantizer(case.inputs.getValue("input_0").data)
            compared++
            val differing = if (actual.size != expected.size) expected.size
            else expected.indices.count { actual[it] != expected[it] }
            if (differing > 0) {
                val first = expected.indices.firstOrNull { it >= actual.size || actual[it] != expected[it] } ?: 0
                differences += Difference(type, case.rawOpParams["case"] as String, differing, expected.size, first)
            }
        }
        return Report(compared, differences, notImplemented.toList())
    }

    @JvmStatic
    public fun main(args: Array<String>) {
        require(args.size == 1) { "usage: QuantizeReferenceCheck <resultsDir>" }
        val resultsDir = File(args[0])
        require(File(resultsDir, SUITE).isDirectory) {
            "No $SUITE fixtures in $resultsDir: generate them first (generateDequantFixtures)"
        }
        val report = compare(GroundTruthLoader.loadTestSuite(resultsDir, SUITE))
        require(report.compared > 0) { "$SUITE holds no case for a type SKaiNET quantizes" }
        println("No SKaiNET quantizer for: ${report.notImplemented.joinToString()}")
        if (report.differences.isEmpty()) {
            println("${report.compared} cases of ${QUANTIZERS.keys.joinToString()} match llama.cpp byte for byte")
            return
        }
        report.differences.forEach {
            System.err.println("${it.type} / ${it.case}: ${it.bytes} of ${it.of} bytes differ from llama.cpp, first at byte ${it.first}")
        }
        System.err.println("${report.differences.size} of ${report.compared} cases differ from llama.cpp")
        exitProcess(1)
    }
}
