package sk.ainet.io.onnx

import onnx.GraphProto
import onnx.ModelProto
import onnx.NodeProto
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Keeps three things in step: the list [OnnxOperators.supported], the importer, and the
 * reference page `docs/modules/ROOT/pages/reference/onnx-operators.adoc`.
 */
class OnnxOperatorsTest {

    private fun problemsOf(opType: String): List<OnnxImportProblem> = OnnxToComputeGraphImporter().problems(
        ModelProto(
            graph = GraphProto(node = listOf(NodeProto(name = "node", opType = opType, input = listOf("x"), output = listOf("y"))))
        ).toGraphView()
    )

    @Test
    fun the_importer_has_a_mapping_for_every_operator_of_the_list() {
        for (operator in OnnxOperators.supported) {
            // A bare node may be outside the limits of its operator, and is then reported with
            // those limits. It is never reported as an operator the importer does not know.
            val reasons = problemsOf(operator.name).map { it.reason }
            assertTrue(reasons.none { it == "the operator is not supported" }, "${operator.name}: $reasons")
        }
    }

    @Test
    fun an_operator_outside_the_list_is_reported_as_not_supported() {
        for (opType in listOf("LRN", "NonMaxSuppression", "GRU", "NoSuchOperator")) {
            assertNull(OnnxOperators.find(opType), opType)
            assertEquals(listOf("the operator is not supported"), problemsOf(opType).map { it.reason }, opType)
        }
    }

    @Test
    fun the_list_is_sorted_has_no_duplicates_and_is_found_without_regard_to_case() {
        val names = OnnxOperators.supported.map { it.name }
        assertEquals(names.sortedBy { it.lowercase() }, names)
        assertEquals(names.size, names.map { it.uppercase() }.toSet().size)
        assertNotNull(OnnxOperators.find("averagepool"))
    }

    @Test
    fun the_reference_page_holds_the_list() {
        val page = File("../../docs/modules/ROOT/pages/reference/onnx-operators.adoc")
        assertTrue(page.exists(), "missing ${page.absolutePath}")
        val text = page.readText()
        val begin = "// tag::operators[]\n"
        val end = "// end::operators[]"
        assertTrue(begin in text && end in text, "the page needs the operators tag")
        val onPage = text.substringAfter(begin).substringBefore(end)

        val expected = buildString {
            append("[cols=\"1,4\",options=\"header\"]\n|===\n| Operator | What a node needs to run\n")
            OnnxOperators.supported.forEach { append("\n| `${it.name}`\n| ${it.limits.ifEmpty { "every form" }}\n") }
            append("|===\n")
        }
        assertEquals(
            expected, onPage,
            "reference/onnx-operators.adoc differs from OnnxOperators.supported; replace the block between the " +
                "operators tags with the expected text",
        )
        assertTrue("${OnnxOperators.supported.size} operators" in text, "the page states the number of operators")
        assertTrue("opset ${OnnxOpset.TESTED}" in text && "${OnnxOpset.OLDEST} to ${OnnxOpset.NEWEST}" in text)
    }
}
