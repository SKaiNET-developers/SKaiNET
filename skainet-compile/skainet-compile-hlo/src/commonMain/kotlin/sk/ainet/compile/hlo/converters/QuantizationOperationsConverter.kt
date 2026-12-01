package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode

/**
 * Quantization ops that are part of the graph (#1505).
 *
 * `fakeQuantize(x, mode)` rounds a float tensor onto a quantization grid and keeps its dtype.
 * A layer with a ternary weight records it in front of its matmul, so the exported module
 * computes on the same int8-grid activations as the eager backends. See [FakeQuantizeLowering]
 * for the emitted operations.
 */
public class QuantizationOperationsConverter : StableHloOperationConverter {

    // Lookup is exact on the traced name; the lower-case key is what the coverage matrix matches.
    override val supportedOperations: Set<String> = setOf("fakeQuantize", "fakequantize")

    override fun convert(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "fakeQuantize requires exactly 1 operand, got ${operands.size}",
                "Unsupported fakeQuantize arity for node ${node.id}"
            )
        }
        val outputSpec = node.outputs.firstOrNull()
            ?: return ConversionResult.Failure("fakeQuantize: missing output spec", "node ${node.id}")
        val mode = node.operation.parameters["mode"]?.toString() ?: FakeQuantizeLowering.I8_ABSMAX
        if (mode != FakeQuantizeLowering.I8_ABSMAX) {
            return ConversionResult.Failure(
                "fakeQuantize: unsupported mode '$mode'",
                "node ${node.id}: only ${FakeQuantizeLowering.I8_ABSMAX} has a StableHLO lowering"
            )
        }
        // The grid is float arithmetic: float constants in an integer tensor are invalid MLIR,
        // and the CPU backend rejects integer tensors too.
        val elementType = context.getTypeMapper().mapDType(outputSpec.dtype)
        if (!elementType.startsWith("f") && !elementType.startsWith("bf")) {
            return ConversionResult.Failure(
                "fakeQuantize: floating-point tensors only, got $elementType",
                "node ${node.id}: fakeQuantize has no integer form"
            )
        }
        val outputType = context.getTypeMapper().mapTensorType(outputSpec)
        if ('?' in outputType) {
            return ConversionResult.Failure(
                "fakeQuantize: static shape required, got $outputType",
                "node ${node.id}: the absmax broadcast needs a static shape"
            )
        }

        val emitter = ContextEmitter(context)
        val resultValue = FakeQuantizeLowering.spec.lower(
            context, emitter, operands[0], outputType, mapOf("mode" to mode)
        )
        return ConversionResult.Success(outputValueName = resultValue, emittedOperations = emitter.lines)
    }
}
