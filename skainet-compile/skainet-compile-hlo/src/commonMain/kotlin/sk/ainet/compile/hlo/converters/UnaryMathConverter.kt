package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode

/**
 * Converter for elementwise unary math operations that map 1:1 onto a StableHLO primitive.
 *
 * Without these, traced graphs that use sqrt/exp/abs/… fall through to the "no converter found"
 * path in [sk.ainet.compile.hlo.StableHloConverter]. Because that path never calls
 * `context.setValueName`, downstream consumers of the failed node lose an operand via the
 * `mapNotNull` in `processNode`, and appear to the next converter as if they had "wrong arity".
 * A single missing unary converter therefore cascades many unrelated "Unsupported X arity"
 * errors further down the graph — which is most of what the Whisper upstream-issues doc calls
 * "Issue B".
 */
public class UnaryMathConverter : StableHloOperationConverter {

    // Trace op-name → StableHLO op name
    private val opMap: Map<String, String> = mapOf(
        "sqrt" to "stablehlo.sqrt",
        "rsqrt" to "stablehlo.rsqrt",
        "exp" to "stablehlo.exponential",
        "expm1" to "stablehlo.exponential_minus_one",
        "log" to "stablehlo.log",
        "log1p" to "stablehlo.log_plus_one",
        "abs" to "stablehlo.abs",
        "sign" to "stablehlo.sign",
        "negate" to "stablehlo.negate",
        "neg" to "stablehlo.negate",
        "ceil" to "stablehlo.ceil",
        "round" to "stablehlo.round_nearest_even",
        "floor" to "stablehlo.floor",
        "round" to "stablehlo.round_nearest_even",
        "cos" to "stablehlo.cosine",
        "sin" to "stablehlo.sine",
        // StableHLO has no erf; CHLO's `chlo.erf` is what `chlo-legalize-to-stablehlo` expands
        // (IREE's StableHLO input pipeline runs it). CHLO unary ops print `: inType -> outType`.
        "erf" to "chlo.erf",
    )

    // log2 / log10 have no StableHLO primitive: log(x) divided by ln(base) (#1391).
    private val logBaseDivisors: Map<String, String> = mapOf(
        "log2" to "0.6931471805599453",
        "log10" to "2.302585092994046",
    )

    // The forward of stopGradient is the identity; that it carries no gradient is a property of the
    // backward pass, which is exported as its own operations. Trace names are matched in lower case.
    private val identityOperations: Set<String> = setOf("stopgradient")

    override val supportedOperations: Set<String> = opMap.keys + logBaseDivisors.keys + identityOperations + "stopGradient"

    override fun convert(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        val name = node.operation.name.lowercase()
        if (name in identityOperations) {
            if (operands.size != 1) {
                return ConversionResult.Failure(
                    "$name operation requires exactly 1 operand, got ${operands.size}",
                    "Unsupported $name arity for node ${node.id}"
                )
            }
            val type = node.outputs.firstOrNull()?.let { context.getTypeMapper().mapTensorType(it) } ?: "tensor<?xf32>"
            // A conversion to the same type: a valid identity for static and dynamic shapes.
            val result = context.nextTempValue()
            val operation = "$result = stablehlo.convert ${operands[0]} : ($type) -> $type"
            context.emitOperation(operation)
            return ConversionResult.Success(outputValueName = result, emittedOperations = listOf(operation))
        }
        val logDivisor = logBaseDivisors[name]
        val hloOp = opMap[name] ?: if (logDivisor != null) "stablehlo.log" else return ConversionResult.Unsupported(
            node.operation.name,
            "Operation not supported by UnaryMathConverter"
        )

        if (operands.size != 1) {
            return ConversionResult.Failure(
                "$name operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported $name arity for node ${node.id}"
            )
        }

        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"

        if (name == "erf") {
            // erf has a lowering spec: chlo.erf inline, or a `skainet.erf` composite when the
            // target's OpGranularityPolicy keeps it fused.
            val emitter = ContextEmitter(context)
            val resultValue = ErfLowering.spec.lower(context, emitter, operands[0], outputType, emptyMap())
            return ConversionResult.Success(outputValueName = resultValue, emittedOperations = emitter.lines)
        }

        if (logDivisor != null) {
            // A float divisor in an integer tensor is invalid MLIR, and the CPU backend rejects
            // integer log2 / log10 too.
            val elementType = outputSpec?.let { context.getTypeMapper().mapDType(it.dtype) } ?: "f32"
            if (!elementType.startsWith("f") && !elementType.startsWith("bf")) {
                return ConversionResult.Failure(
                    "$name supports floating-point tensors only, got $elementType on node ${node.id}",
                    "Unsupported $name element type for node ${node.id}"
                )
            }
            val lnValue = context.nextTempValue()
            val divisorValue = context.nextTempValue()
            val resultValue = context.nextTempValue()
            val operations = listOf(
                "$lnValue = stablehlo.log ${operands[0]} : $outputType",
                "$divisorValue = stablehlo.constant dense<$logDivisor> : $outputType",
                "$resultValue = stablehlo.divide $lnValue, $divisorValue : $outputType",
            )
            operations.forEach { context.emitOperation(it) }
            return ConversionResult.Success(outputValueName = resultValue, emittedOperations = operations)
        }

        val resultValue = context.nextTempValue()
        val op = if (hloOp.startsWith("chlo.")) {
            "$resultValue = $hloOp ${operands[0]} : $outputType -> $outputType"
        } else {
            "$resultValue = $hloOp ${operands[0]} : $outputType"
        }
        context.emitOperation(op)

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(op)
        )
    }
}
