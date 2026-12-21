package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode

/**
 * Converter for scalar tensor operations: tensor + scalar, tensor * scalar, etc.
 *
 * The KSP-generated tracing wrapper records these as ops named `addScalar` /
 * `subScalar` / `mulScalar` / `divScalar` / `rsubScalar` / `rdivScalar`, with one
 * tensor input and the scalar literal stored in `operation.parameters["b"]`
 * (or `"scalar"`). The StableHLO lowering materializes the scalar as a splat
 * constant of the output type, then applies the corresponding binary op.
 *
 * `rsubScalar(a, x) = a - x` (scalar on the left); `rdivScalar(a, x) = a / x`.
 *
 * `powScalar(x, n)` stores the exponent under `n`. It is a `Number` in the signature, so the
 * tracer records its `toString()`.
 */
public class ScalarOperationsConverter : StableHloOperationConverter {

    override val supportedOperations: Set<String> = setOf(
        "addScalar", "subScalar", "mulScalar", "divScalar",
        "rsubScalar", "rdivScalar", "powScalar",
        // clamp(tensor, minVal, maxVal): two scalar attributes, one tensor
        // operand — the first registry gap the strict gemma3n export
        // surfaced (#1247). Lowers to stablehlo.clamp with splat bounds.
        "clamp"
    )

    override fun convert(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "${node.operation.name} requires exactly 1 tensor operand, got ${operands.size}",
                "Unsupported ${node.operation.name} arity for node ${node.id}"
            )
        }

        if (node.operation.name == "clamp") {
            return convertClamp(node, operands, context)
        }

        val scalar = extractScalar(node.operation.parameters)
            ?: return ConversionResult.Failure(
                "${node.operation.name} scalar parameter missing on node ${node.id}",
                "Unsupported ${node.operation.name} (missing scalar) for node ${node.id}"
            )

        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"

        if (node.operation.name == "powScalar") {
            // The exponent is emitted as a float splat, which is invalid MLIR in an integer
            // tensor; the CPU backend rejects integer powScalar too.
            val elementType = outputSpec?.let { context.getTypeMapper().mapDType(it.dtype) } ?: "f32"
            if (!elementType.startsWith("f") && !elementType.startsWith("bf")) {
                return ConversionResult.Failure(
                    "powScalar supports floating-point tensors only, got $elementType on node ${node.id}",
                    "Unsupported powScalar element type for node ${node.id}"
                )
            }
        }

        val (hloOp, reversed) = when (node.operation.name) {
            "addScalar" -> "stablehlo.add" to false
            "subScalar" -> "stablehlo.subtract" to false
            "mulScalar" -> "stablehlo.multiply" to false
            "divScalar" -> "stablehlo.divide" to false
            "rsubScalar" -> "stablehlo.subtract" to true  // scalar - tensor
            "rdivScalar" -> "stablehlo.divide" to true    // scalar / tensor
            "powScalar" -> "stablehlo.power" to false     // tensor ^ scalar
            else -> return ConversionResult.Unsupported(
                node.operation.name,
                "Operation not supported by ScalarOperationsConverter"
            )
        }

        val constValue = context.nextTempValue()
        val scalarElement = outputSpec?.let { context.getTypeMapper().mapDType(it.dtype) } ?: "f32"
        // In an integer tensor the scalar is an integer: `dense<3.0>` is not a constant of i64,
        // and a Long written through a float loses its low bits.
        val literal = scalarLiteral(node.operation.parameters, scalarElement, context) ?: scalar
        val constOp = "$constValue = stablehlo.constant dense<$literal> : $outputType"
        context.emitOperation(constOp)

        val resultValue = context.nextTempValue()
        val op = if (reversed) {
            "$resultValue = $hloOp $constValue, ${operands[0]} : $outputType"
        } else {
            "$resultValue = $hloOp ${operands[0]}, $constValue : $outputType"
        }
        context.emitOperation(op)

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(constOp, op)
        )
    }

    /**
     * `clamp(x, minVal, maxVal)` → `stablehlo.clamp %min, %x, %max`, with the
     * bounds materialized as splat constants of the output type. The tracer
     * records the bounds as `minVal` / `maxVal` (see `TensorOps.clamp`).
     */
    private fun convertClamp(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        val params = node.operation.parameters
        val clampElement = node.outputs.firstOrNull()?.let { context.getTypeMapper().mapDType(it.dtype) } ?: "f32"
        // The bounds of an integer tensor are the integers the floats hold, as the CPU backend takes them.
        val minVal = (params["minVal"] as? Number)?.let { context.getTypeMapper().splatLiteral(it.toDouble(), clampElement) }
        val maxVal = (params["maxVal"] as? Number)?.let { context.getTypeMapper().splatLiteral(it.toDouble(), clampElement) }
        if (minVal == null || maxVal == null) {
            return ConversionResult.Failure(
                "clamp requires minVal/maxVal parameters on node ${node.id}, got ${params.keys}",
                "Unsupported clamp (missing bounds) for node ${node.id}"
            )
        }
        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"

        val minValue = context.nextTempValue()
        val minOp = "$minValue = stablehlo.constant dense<$minVal> : $outputType"
        context.emitOperation(minOp)
        val maxValue = context.nextTempValue()
        val maxOp = "$maxValue = stablehlo.constant dense<$maxVal> : $outputType"
        context.emitOperation(maxOp)

        val resultValue = context.nextTempValue()
        val op = "$resultValue = stablehlo.clamp $minValue, ${operands[0]}, $maxValue : $outputType"
        context.emitOperation(op)
        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(minOp, maxOp, op)
        )
    }

    /**
     * The scalar is stored under "b" by the KSP-generated tracer (see
     * `OpAttributeFactory.scalarOp`). Accept "scalar" as an alias too. `powScalar` records its
     * exponent as "n".
     */
    private fun extractScalar(params: Map<String, Any>): String? {
        val raw = params["b"] ?: params["scalar"] ?: params["n"] ?: return null
        return when (raw) {
            is Number -> formatFloat(raw.toDouble())
            is String -> raw.toDoubleOrNull()?.let { formatFloat(it) } ?: raw
            else -> raw.toString()
        }
    }

    /**
     * The scalar of the node as a literal of [element], or `null` when it was not recorded as a
     * number. For a float tensor this is the literal [extractScalar] gives.
     */
    private fun scalarLiteral(params: Map<String, Any>, element: String, context: ConversionContext): String? {
        if (context.getTypeMapper().isFloatElement(element)) return null
        val raw = params["b"] ?: params["scalar"] ?: params["n"] ?: return null
        val number: Number = raw as? Number
            ?: (raw as? String)?.let { it.toLongOrNull() ?: it.toDoubleOrNull() }
            ?: return null
        return context.getTypeMapper().splatLiteral(number, element)
    }

    private fun formatFloat(v: Double): String {
        // Emit as a plain decimal — StableHLO accepts `dense<0.5>`, `dense<1.0e-5>`, etc.
        // Kotlin's default toString uses scientific notation for very small/large numbers,
        // which is also accepted by MLIR.
        return v.toString()
    }
}
