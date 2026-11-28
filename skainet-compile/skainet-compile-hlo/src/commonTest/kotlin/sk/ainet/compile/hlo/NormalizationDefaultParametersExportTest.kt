package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.nn.normalization.LayerNormalization
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * #1597, the compiled leg: a layer norm traced with its default scale and shift must export exactly what one
 * given ones and zeros exports. The defaults become real tensors on the first forward pass; that must not add
 * an operation to the trace or change how the parameters reach the graph.
 */
class NormalizationDefaultParametersExportTest {

    private fun export(explicit: Boolean): String {
        val ctx = DefaultGraphExecutionContext.tape(baseOps = VoidTensorOps())
        val layer = if (explicit) {
            LayerNormalization<FP32, Float>(
                normalizedShape = intArrayOf(4),
                initGamma = ctx.fromFloatArray(Shape(4), FP32::class, FloatArray(4) { 1f }),
                initBeta = ctx.fromFloatArray(Shape(4), FP32::class, FloatArray(4)),
            )
        } else {
            LayerNormalization(normalizedShape = intArrayOf(4))
        }
        val input = ctx.fromFloatArray<FP32, Float>(Shape(2, 4), FP32::class, FloatArray(8))
        val inputId = ctx.session.refOf(input as Tensor<*, *>).id
        val (tape, _) = ctx.record { layer.forward(input, ctx) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(inputId))
        return StableHloConverterFactory.createExtended().convert(graph, "layer_norm").content
    }

    /** Value names depend on how many tensors the session has seen; the structure does not. */
    private fun structure(mlir: String): List<String> =
        mlir.lines().map { it.trim().replace(Regex("%[A-Za-z0-9_]+"), "%v") }.filter { it.isNotEmpty() }

    @Test
    fun default_parameters_export_like_explicit_ones_and_zeros() {
        val defaults = export(explicit = false)
        val explicit = export(explicit = true)
        println("[DEBUG_LOG] default layer norm export:\n$defaults")
        assertEquals(structure(explicit), structure(defaults))
        assertFalse("custom_call" in defaults, "no stub in the export")
        assertTrue("stablehlo.multiply" in defaults && "stablehlo.add" in defaults, "scale and shift are applied")
    }
}
