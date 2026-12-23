package sk.ainet.io.onnx

import onnx.ModelProto
import pbandk.decodeFromByteArray
import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.Phase
import sk.ainet.exec.tensor.ops.DefaultCpuOps
import sk.ainet.lang.graph.exec.ComputeGraphExecutor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Every operator case of ground truth suite TS-023 against the importer: the case holds a
 * model of one node as ONNX Runtime ran it, its inputs and ONNX Runtime's result. The model is
 * imported from its bytes, as a file would be, and run on the CPU backend.
 */
class OnnxOperatorsGroundTruthTest {

    private val ctx = DirectCpuExecutionContext(phase = Phase.EVAL)
    private val ops = DefaultCpuOps(DenseTensorDataFactory())

    /**
     * A case stores a boolean value as 1 or 0; a graph input the model declares as BOOL is fed
     * as Bool. An integer input is stored with its exact values and fed as the type the model
     * declares.
     */
    private fun tensor(t: OnnxOperatorsGroundTruth.Tensor, dtype: String?): Tensor<*, *> {
        val longs = t.longs
        check((longs != null) == (dtype == "INT64" || dtype == "INT32")) { "an input stored as ${t.bits} bits, declared $dtype" }
        return when (dtype) {
            "BOOL" -> ctx.fromBooleanArray(Shape(*t.shape), BooleanArray(t.data.size) { t.data[it] != 0f })
            "INT64" -> ctx.fromLongArray(Shape(*t.shape), longs!!)
            "INT32" -> ctx.fromIntArray<Int32, Int>(Shape(*t.shape), Int32::class, IntArray(longs!!.size) { longs[it].toInt() })
            else -> ctx.fromFloatArray<FP32, Float>(Shape(*t.shape), FP32::class, t.data)
        }
    }

    /** The values of an integer result, read without a float in between. */
    @Suppress("UNCHECKED_CAST")
    private fun longsOf(result: Tensor<*, *>): LongArray? = when (result.dtype) {
        Int64::class -> (result as Tensor<Int64, Long>).toLongArray()
        Int32::class -> ops.convert(result as Tensor<Int32, Int>, Int64).toLongArray()
        else -> null
    }

    /** The element type a result declared as [onnxType] has; `null` for a type the cases do not pin. */
    private fun typeOf(onnxType: String?) = when (onnxType) {
        "BOOL" -> Bool::class
        "INT64" -> Int64::class
        "INT32" -> Int32::class
        "FLOAT" -> FP32::class
        else -> null
    }

    private fun String.hexToBytes(): ByteArray =
        ByteArray(length / 2) { substring(2 * it, 2 * it + 2).toInt(16).toByte() }

    private fun modelOf(case: OnnxOperatorsGroundTruth.Case): ModelProto =
        ModelProto.decodeFromByteArray(case.strings.getValue("model").hexToBytes())

    /** `null` when SKaiNET agrees with ONNX Runtime on [case], else what differs. */
    private fun differenceOf(case: OnnxOperatorsGroundTruth.Case): String? = try {
        val model = modelOf(case)
        val view = model.toGraphView()
        check(view.opsetImports[OnnxOpset.DOMAIN] == case.int("opset")?.toLong()) { "the opset of the model" }
        // Without the declared output, the importer has to work the shape out itself, as it
        // does for every value inside a real model. A node that reads `result` stands for the
        // rest of a model: the executor returns the first output of a last node only, and the
        // result of a Split or an LSTM case can be another one.
        val probe = OnnxNodeView("probe", "Identity", listOf("result"), listOf("probe_result"), emptyMap())
        val graph = OnnxToComputeGraphImporter().import(view.copy(nodes = view.nodes + probe, outputs = emptyList()))
        val weights = OnnxWeightLoader.loadConstants(graph, ctx)
        val declared = view.inputs.associate { it.name to it.dtype }
        val feeds = case.inputs.mapIndexed { i, input -> "input_$i" to tensor(input, declared["input_$i"]) }
        val result = ComputeGraphExecutor(graph, ops).executeMixed(weights + feeds).getValue("probe")
        val resultType = view.outputs.single { it.name == "result" }.dtype

        val shape = result.shape.dimensions.toList()
        val inferred = graph.nodes.first { it.id == "node" }.outputs.first { it.name == "result" }.shape
        val values = result.data.copyToFloatArray()
        val expected = case.result.data
        // An infinity is met by the same infinity; the difference of the two is not a number.
        fun distance(i: Int): Float {
            val value = values.getOrElse(i) { Float.NaN }
            return if (value == expected[i]) 0f else abs(expected[i] - value)
        }
        val worst = expected.indices.maxByOrNull { distance(it).let { d -> if (d.isNaN()) Float.POSITIVE_INFINITY else d } }
        // An integer result is stored exactly and has to be met exactly.
        val exact = case.result.longs
        val integers = if (exact == null) null else longsOf(result)
        val wrong = exact?.indices?.firstOrNull { integers == null || integers.getOrNull(it) != exact[it] }
        when {
            typeOf(resultType) != null && typeOf(resultType) != result.dtype ->
                "the result is ${result.dtype.simpleName}, the model declares $resultType"
            shape != case.result.shape.toList() -> "shape $shape, ONNX Runtime ${case.result.shape.toList()}"
            inferred != null && inferred != shape -> "the importer declares the shape $inferred, the result has $shape"
            wrong != null -> "integer $wrong is ${integers?.getOrNull(wrong)}, ONNX Runtime ${exact[wrong]}"
            exact != null -> null
            worst != null && !(distance(worst) <= ATOL + RTOL * abs(expected[worst])) ->
                "value $worst is ${values[worst]}, ONNX Runtime ${expected[worst]}"
            else -> null
        }
    } catch (e: Throwable) {
        "${e::class.simpleName}: ${e.message?.lineSequence()?.take(3)?.joinToString(" ")}"
    }

    @Test
    fun every_case_gives_the_result_of_onnx_runtime() {
        val differences = OnnxOperatorsGroundTruth.cases.filter { it.name !in REFUSED }.mapNotNull { case ->
            differenceOf(case)?.let { "${case.name} (${case.operation}, opset ${case.int("opset")}): $it" }
        }
        assertTrue(
            differences.isEmpty(),
            "${differences.size} of ${OnnxOperatorsGroundTruth.cases.size} cases differ:\n" + differences.joinToString("\n"),
        )
    }

    @Test
    fun a_case_outside_the_stated_limits_is_refused_at_import() {
        for ((name, reason) in REFUSED) {
            val case = OnnxOperatorsGroundTruth.cases.single { it.name == name }
            val problems = OnnxToComputeGraphImporter().problems(modelOf(case).toGraphView())
            assertTrue(problems.any { reason in it.reason }, "$name: expected a problem with '$reason', got $problems")
        }
    }

    @Test
    fun the_suite_holds_the_tested_opset_and_both_ends_of_the_changes() {
        val opsets = OnnxOperatorsGroundTruth.cases.mapNotNull { it.int("opset") }.toSet()
        assertTrue(OnnxOpset.TESTED in opsets && OnnxOpset.OLDEST in opsets, "opsets of the suite: $opsets")
        assertTrue(opsets.all { it in OnnxOpset.OLDEST..OnnxOpset.NEWEST }, "opsets of the suite: $opsets")
    }

    @Test
    fun the_operators_without_a_case_are_the_ones_listed_here() {
        val covered = OnnxOperatorsGroundTruth.cases.map { it.operation.removePrefix("onnx.") }.toSet()
        val supported = OnnxOperators.supported.map { it.name }.toSet()
        assertEquals(emptySet(), covered - supported, "cases of operators the importer does not list")
        assertEquals(WITHOUT_A_CASE, supported - covered, "add a case to TS-023, or the operator to this list")
    }

    private companion object {
        const val ATOL = 1e-5f
        const val RTOL = 1e-5f

        /** Cases ONNX Runtime runs and SKaiNET refuses, with a part of the reason it gives. */
        val REFUSED = mapOf(
            "slice_backwards" to "steps of 1 or more",
            "arg_min_last_of_equal_values" to "select_last_index",
            "cum_sum_reverse" to "reverse=1",
            "cum_sum_exclusive" to "exclusive=1",
        )

        /** Supported operators TS-023 has no case for yet, with the reason. */
        val WITHOUT_A_CASE = setOf(
            // Computed at import only; there is no node to run.
            "Constant", "ConstantOfShape", "Range", "Shape", "If",
            // Not an operator of the standard: ONNX Runtime does not run it.
            "Silu",
            // Deprecated since opset 10: ONNX Runtime does not run it in a model of opset 13 or later.
            "Upsample",
        )
    }
}
