package sk.ainet.docs.samples

import kotlin.math.abs
import kotlin.math.exp
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Runs the samples behind `explanation/onnx-import.adoc`, so the page cannot drift from the
 * API or from what the code does.
 */
class OnnxImportSampleTest {

    @Test
    fun the_model_of_the_page_imports_and_runs() {
        val model = OnnxImportSample.classifierHead()
        // Channel means 2.5 and 1; logits 2.5, 1 and 2.5; softmax of those.
        val features = floatArrayOf(1f, 2f, 3f, 4f, 1f, 1f, 1f, 1f)
        val logits = floatArrayOf(2.5f, 1f, 2.5f)
        val total = logits.sumOf { exp(it.toDouble()) }

        val probabilities = OnnxImportSample.run(model, features)

        assertEquals(3, probabilities.size)
        logits.forEachIndexed { i, logit ->
            assertTrue(abs(exp(logit.toDouble()) / total - probabilities[i]) < 1e-5, "class $i: ${probabilities[i]}")
        }
    }

    @Test
    fun the_mask_of_the_booleans_page_runs_from_onnx() {
        val masked = OnnxImportSample.runMaskScores(floatArrayOf(0.5f, -1f, 2f, 0f))

        // The values the eager and the StableHLO example of the page give.
        assertEquals(BooleanMask.maskScoresEagerly(sk.ainet.context.DirectCpuExecutionContext.create()).toList(), masked.toList())
        assertEquals(listOf(0.5f, Float.NEGATIVE_INFINITY, 2f, Float.NEGATIVE_INFINITY), masked.toList())
    }

    @Test
    fun the_refusal_names_the_version_and_the_node() {
        val message = OnnxImportSample.whyNot(OnnxImportSample.modelThatCanNotRun())

        assertEquals(
            """
            The ONNX model can not be imported (2 problems):
            - the model uses opset 9 of ai.onnx; versions 13 to 20 are supported. Export the model again with opset 20
            - node 'norm' (LRN): the operator is not supported
            Pass OnnxImportOptions(lenient = true) to import the graph anyway, for inspection; the nodes listed fail when the graph runs.
            """.trimIndent(),
            message,
        )
        assertEquals("imported", OnnxImportSample.whyNot(OnnxImportSample.classifierHead()))
    }

    @Test
    fun the_problems_can_be_listed_and_the_graph_looked_at() {
        val model = OnnxImportSample.modelThatCanNotRun()

        assertEquals(listOf(null, "norm"), OnnxImportSample.problemsOf(model).map { it.node })
        assertEquals(emptyList(), OnnxImportSample.problemsOf(OnnxImportSample.classifierHead()))
        assertTrue("norm: LRN" in OnnxImportSample.inspect(model))
    }

    @Test
    fun the_index_of_the_integer_tensors_page_runs_from_onnx() {
        val positions = OnnxImportSample.runFlatIndex(longArrayOf(0L, 4_000L, 1_000_000_000L), longArrayOf(7L, 1L, 3L))
        assertEquals(listOf(7L, 20_000_001L, 5_000_000_000_003L), positions.toList())
        assertEquals(
            IntegerTensors.flatIndexEagerly(sk.ainet.context.DirectCpuExecutionContext.create()).toList(), positions.toList(),
        )
    }
}
