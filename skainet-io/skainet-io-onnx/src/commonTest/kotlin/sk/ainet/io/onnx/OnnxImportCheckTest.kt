package sk.ainet.io.onnx

import onnx.GraphProto
import onnx.ModelProto
import onnx.NodeProto
import onnx.OperatorSetIdProto
import onnx.TensorProto
import onnx.TensorShapeProto
import onnx.TypeProto
import onnx.ValueInfoProto
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** What the importer refuses, and what it says: the version of the model and the nodes it can not run. */
class OnnxImportCheckTest {

    private val importer = OnnxToComputeGraphImporter()

    private fun input(name: String): ValueInfoProto = ValueInfoProto(
        name = name,
        type = TypeProto(
            value = TypeProto.Value.TensorType(
                TypeProto.Tensor(
                    elemType = TensorProto.DataType.FLOAT.value,
                    shape = TensorShapeProto(
                        dim = listOf(2L, 3L).map {
                            TensorShapeProto.Dimension(value = TensorShapeProto.Dimension.Value.DimValue(it))
                        }
                    ),
                )
            )
        ),
    )

    private fun node(name: String, opType: String, from: String, to: String) =
        NodeProto(name = name, opType = opType, input = listOf(from), output = listOf(to))

    private fun model(nodes: List<NodeProto>, vararg opsets: Pair<String, Long>) = ModelProto(
        opsetImport = opsets.map { (domain, version) -> OperatorSetIdProto(domain = domain, version = version) },
        graph = GraphProto(node = nodes, input = listOf(input("x"))),
    ).toGraphView()

    private val relu = listOf(node("relu0", "Relu", "x", "y"))

    @Test
    fun the_version_of_the_model_is_kept_in_the_view() {
        val view = model(relu, "" to 20L, "ai.onnx.ml" to 4L)
        assertEquals(mapOf("ai.onnx" to 20L, "ai.onnx.ml" to 4L), view.opsetImports)
    }

    @Test
    fun every_version_of_the_range_is_accepted() {
        for (version in OnnxOpset.OLDEST..OnnxOpset.NEWEST) {
            val graph = importer.import(model(relu, "" to version.toLong()))
            assertEquals("relu", graph.nodes.first { it.id == "relu0" }.operation.name, "opset $version")
        }
        assertTrue(OnnxOpset.TESTED in OnnxOpset.OLDEST..OnnxOpset.NEWEST)
    }

    @Test
    fun a_version_outside_the_range_is_refused_with_the_way_out() {
        for (version in listOf(OnnxOpset.OLDEST - 1, OnnxOpset.NEWEST + 1)) {
            val error = assertFailsWith<OnnxImportException> { importer.import(model(relu, "" to version.toLong())) }
            val problem = error.problems.single()
            assertNull(problem.node)
            assertTrue("opset $version" in problem.reason, problem.reason)
            assertTrue("${OnnxOpset.OLDEST} to ${OnnxOpset.NEWEST}" in problem.reason, problem.reason)
            assertTrue("opset ${OnnxOpset.TESTED}" in problem.reason, problem.reason)
        }
    }

    @Test
    fun only_the_default_domain_is_checked_and_a_view_without_a_version_is_accepted() {
        importer.import(model(relu, "" to 20L, "ai.onnx.ml" to 99L))
        importer.import(model(relu, "ai.onnx" to 20L))
        importer.import(model(relu))
    }

    @Test
    fun every_problem_is_reported_at_import_in_one_message() {
        val nodes = listOf(
            node("relu0", "Relu", "x", "a"),
            node("lrn0", "LRN", "a", "b"),
            node("mystery", "NoSuchOperator", "b", "c"),
        )
        val error = assertFailsWith<OnnxImportException> { importer.import(model(nodes, "" to 9L)) }

        assertEquals(listOf(null, "lrn0", "mystery"), error.problems.map { it.node })
        assertEquals(listOf(null, "LRN", "NoSuchOperator"), error.problems.map { it.opType })
        val message = error.message.orEmpty()
        assertTrue("3 problems" in message, message)
        assertTrue("node 'lrn0' (LRN): the operator is not supported" in message, message)
        assertTrue("node 'mystery' (NoSuchOperator)" in message, message)
        assertTrue("lenient = true" in message, message)
    }

    @Test
    fun a_variant_that_is_not_supported_is_refused_with_its_reason() {
        val conv = NodeProto(
            name = "conv0",
            opType = "Conv",
            input = listOf("x", "w"),
            output = listOf("y"),
            attribute = listOf(
                onnx.AttributeProto(name = "auto_pad", s = pbandk.ByteArr("SAME_UPPER".encodeToByteArray())),
            ),
        )
        val error = assertFailsWith<OnnxImportException> { importer.import(model(listOf(conv), "" to 20L)) }
        assertTrue("auto_pad" in error.problems.single().reason)
    }

    @Test
    fun a_lenient_import_keeps_the_graph_and_the_problems_can_be_asked_for() {
        val view = model(listOf(node("lrn0", "LRN", "x", "y")), "" to 9L)

        val graph = importer.import(view, OnnxImportOptions(lenient = true))
        assertEquals("LRN", graph.nodes.first { it.id == "lrn0" }.operation.name)

        assertEquals(listOf(null, "lrn0"), importer.problems(view).map { it.node })
        assertEquals(emptyList(), importer.problems(model(relu, "" to 20L)))
    }
}
