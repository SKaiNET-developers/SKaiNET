package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.FakeQuantMode
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Tape-records `fakeQuantize` (#1505) and exports it: the tracer must write it as one node,
 * under the name and with the `mode` value the converter accepts.
 */
class FakeQuantizeTapeToHloTest {

    @Test
    fun traced_fakeQuantize_is_one_node_named_after_the_method_with_the_mode_name() {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val x = ctx.fromFloatArray<FP32, Float>(shape = Shape(2, 4), dtype = FP32::class, data = FloatArray(8))
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, _) = ctx.record { ctx.ops.fakeQuantize(x, FakeQuantMode.I8_ABSMAX) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(xRefId))

        val nodes = graph.nodes.filter { it.operationName == "fakeQuantize" }
        assertEquals(1, nodes.size, graph.nodes.joinToString { it.operationName })
        assertEquals("I8_ABSMAX", nodes.single().operation.parameters["mode"])
    }

    @Test
    fun traced_fakeQuantize_exports() {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val x = ctx.fromFloatArray<FP32, Float>(shape = Shape(2, 4), dtype = FP32::class, data = FloatArray(8))
        val xRefId = ctx.session.refOf(x as Tensor<*, *>).id
        val (tape, _) = ctx.record { ctx.ops.fakeQuantize(x, FakeQuantMode.I8_ABSMAX) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(xRefId))
        val content = StableHloConverterFactory.createExtended().convert(graph, "fakeQuantize").content

        assertFalse(content.contains("No converter found"), content)
        assertFalse(content.contains("Unsupported"), content)
        assertFalse(content.contains("tensor<?"), content)
        assertTrue(content.contains("applies stablehlo.maximum across dimensions = [1]"), content)
        assertTrue(content.contains("stablehlo.floor"), content)
        assertTrue(content.contains("stablehlo.clamp"), content)
    }
}
