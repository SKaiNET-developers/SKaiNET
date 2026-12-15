package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.tensor.Dim
import sk.ainet.lang.tensor.hasDynamic
import sk.ainet.lang.graph.GraphNode

/**
 * Converter for activation function operations.
 * 
 * This converter implements various activation functions using StableHLO primitives:
 * - sigmoid: using stablehlo.exponential and arithmetic operations
 * - softmax: using stablehlo.reduce and stablehlo.broadcast_in_dim
 * - tanh, gelu, swish: using appropriate StableHLO operations
 * 
 * Note: relu is already implemented in LegacyOperationsConverter
 * 
 * Supports operations as specified in Requirements 2.3:
 * - Activation functions (relu, sigmoid, softmax)
 * - Additional activations (tanh, gelu, swish)
 */
public class ActivationOperationsConverter : StableHloOperationConverter {
    
    override val supportedOperations: Set<String> = setOf(
        "sigmoid", "softmax", "tanh", "gelu", "swish",
        // SiLU (Sigmoid Linear Unit) is the name every Llama / Mistral /
        // Qwen / Gemma family model uses for the same x * sigmoid(x)
        // activation that PyTorch historically called swish. Register
        // the alias so traced LLM graphs don't fall through to the
        // "no converter found" path.
        "silu", "SiLU",
        // Traced names are the exact TensorOps method names (#1390, #1394).
        "elu", "leakyRelu", "logSoftmax"
    )

    override fun convert(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        return when (node.operation.name.lowercase()) {
            "sigmoid" -> convertSigmoid(node, operands, context)
            "softmax" -> convertSoftmax(node, operands, context)
            // A traced logSoftmax node carries only `dim`; the legacy recorder writes softmax + log = true.
            "logsoftmax" -> convertSoftmax(node, operands, context, forceLog = true)
            "elu" -> convertElu(node, operands, context)
            "leakyrelu" -> convertLeakyRelu(node, operands, context)
            "tanh" -> convertTanh(node, operands, context)
            "gelu" -> convertGelu(node, operands, context)
            "swish", "silu" -> convertSwish(node, operands, context)
            else -> ConversionResult.Unsupported(
                node.operation.name,
                "Operation not supported by ActivationOperationsConverter"
            )
        }
    }
    
    /**
     * Convert sigmoid activation using stablehlo.exponential and arithmetic operations.
     * sigmoid(x) = 1 / (1 + exp(-x))
     */
    private fun convertSigmoid(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Sigmoid operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported sigmoid arity for node ${node.id}"
            )
        }
        
        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) } 
            ?: "tensor<?xf32>"
        
        val negatedValue = context.nextTempValue()
        val expValue = context.nextTempValue()
        val oneConstValue = context.nextTempValue()
        val onePlusExpValue = context.nextTempValue()
        val resultValue = context.nextTempValue()
        
        val operations = listOf(
            "$negatedValue = stablehlo.negate ${operands[0]} : $outputType",
            "$expValue = stablehlo.exponential $negatedValue : $outputType",
            "$oneConstValue = stablehlo.constant dense<1.0> : $outputType",
            "$onePlusExpValue = stablehlo.add $oneConstValue, $expValue : $outputType",
            "$resultValue = stablehlo.divide $oneConstValue, $onePlusExpValue : $outputType"
        )
        
        operations.forEach { context.emitOperation(it) }
        
        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = operations
        )
    }
    
    /**
     * Convert softmax activation using real reductions and broadcast_in_dim.
     * softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
     * log_softmax(x) = (x - max(x)) - (log(n) + log1p(others / n))   (parameter `log = true`),
     * with n the number of entries at the maximum and `others` the sum of exp(x - max) over the rest
     *
     * The max and sum terms are lowered to stablehlo.custom_call @reduce_max
     * and @reduce_sum — matching ReductionOperationsConverter's style — then
     * broadcast back to the input shape before subtract / divide. This replaces
     * an earlier lowering that used `dense<0.0>` / `dense<1.0>` placeholder
     * constants (see #467) and produced numerically wrong MLIR.
     */
    private fun convertSoftmax(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext,
        forceLog: Boolean = false
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Softmax operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported softmax arity for node ${node.id}"
            )
        }

        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"
        val elementType = outputSpec?.let { context.getTypeMapper().mapDType(it.dtype) }
            ?: "f32"

        // logSoftmax over integers has no meaning, and the float constants below would be
        // invalid MLIR in an integer tensor. (`softmax` keeps its existing behavior here.)
        if (forceLog && !elementType.startsWith("f") && !elementType.startsWith("bf")) {
            return ConversionResult.Failure(
                "logSoftmax supports floating-point tensors only, got $elementType on node ${node.id}",
                "Unsupported logSoftmax element type for node ${node.id}"
            )
        }

        val inputShape = node.inputs.firstOrNull()?.shape ?: outputSpec?.shape ?: emptyList()
        val rank = inputShape.size

        // Normalize axis against rank. Default to the last dimension. The tape records the axis as `dim`
        // (TensorOps.softmax / logSoftmax); `axis` is accepted for hand-built graphs.
        val params = node.operation.parameters
        val rawAxis = (params["dim"] ?: params["axis"]) as? Int ?: -1
        // logSoftmax is recorded as softmax with `log = true`: x - max - log(sum(exp(x - max))).
        val log = forceLog || params["log"] == true
        val axis = when {
            rank == 0 -> 0
            rawAxis < 0 -> rank + rawAxis
            else -> rawAxis
        }.coerceIn(0, (rank - 1).coerceAtLeast(0))

        // Reduced tensor type: input shape with `axis` dimension removed.
        val reducedShape = if (rank > 0) {
            inputShape.filterIndexed { i, _ -> i != axis }
        } else {
            emptyList()
        }
        val reducedType = if (reducedShape.isEmpty()) {
            "tensor<$elementType>"
        } else {
            "tensor<${reducedShape.joinToString("x") { Dim.render(it) }}x$elementType>"
        }
        // Dynamic softmax axis / leading dims (`?`): the reduced max/sum must broadcast back to a dynamic
        // output shape, which `stablehlo.broadcast_in_dim` cannot target — use `stablehlo.dynamic_broadcast_in_dim`
        // with a runtime `output_dimensions` operand built from the input via `get_dimension_size` (IREE's
        // stablehlo pipeline rejects CHLO implicit-broadcast ops as illegal).
        val dyn = inputShape.hasDynamic()
        val shapeType = "tensor<${rank}xi32>"

        // Dimensions kept for broadcast_in_dim: every input dim except `axis`,
        // mapped to its position in the reduced tensor.
        val broadcastDims = (0 until rank).filter { it != axis }.joinToString(", ")

        val maxInit = context.nextTempValue()
        val maxValue = context.nextTempValue()
        val maxBroadcast = context.nextTempValue()
        val shiftedValue = context.nextTempValue()
        val expValue = context.nextTempValue()
        val sumInit = context.nextTempValue()
        val sumValue = context.nextTempValue()
        val sumBroadcast = context.nextTempValue()
        val resultValue = context.nextTempValue()

        // Identity for stablehlo.maximum on floats: -inf. Spell it via the bit
        // pattern (width-matched to the element type — a 32-bit pattern in a bf16
        // constant is out of range).
        val maxIdentity = context.getTypeMapper().negInfBits(elementType)

        val operations = buildList {
            // Reduce-max along the softmax axis (for numerical stability).
            add("$maxInit = stablehlo.constant dense<$maxIdentity> : tensor<$elementType>")
            add(
                "$maxValue = stablehlo.reduce(${operands[0]} init: $maxInit) " +
                    "applies stablehlo.maximum across dimensions = [$axis] : " +
                    "($outputType, tensor<$elementType>) -> $reducedType",
            )
            // Build the runtime output-shape operand once (only needed for dynamic broadcasts).
            val shapeOperand: String = if (!dyn) "" else run {
                val parts = inputShape.indices.map { d ->
                    if (Dim.isStatic(inputShape[d])) {
                        val c = context.nextTempValue()
                        add("$c = stablehlo.constant dense<${inputShape[d]}> : tensor<1xi32>")
                        c
                    } else {
                        val gd = context.nextTempValue(); val gr = context.nextTempValue()
                        add("$gd = stablehlo.get_dimension_size ${operands[0]}, dim = $d : ($outputType) -> tensor<i32>")
                        add("$gr = stablehlo.reshape $gd : (tensor<i32>) -> tensor<1xi32>")
                        gr
                    }
                }
                val sh = context.nextTempValue()
                add("$sh = stablehlo.concatenate ${parts.joinToString(", ")}, dim = 0 : (${parts.joinToString(", ") { "tensor<1xi32>" }}) -> $shapeType")
                sh
            }
            // Subtract the max: static → explicit broadcast_in_dim; dynamic → runtime dynamic_broadcast_in_dim.
            if (dyn) {
                add("$maxBroadcast = stablehlo.dynamic_broadcast_in_dim $maxValue, $shapeOperand, dims = [$broadcastDims] : ($reducedType, $shapeType) -> $outputType")
            } else {
                add("$maxBroadcast = stablehlo.broadcast_in_dim $maxValue, dims = [$broadcastDims] : ($reducedType) -> $outputType")
            }
            add("$shiftedValue = stablehlo.subtract ${operands[0]}, $maxBroadcast : $outputType")
            add("$expValue = stablehlo.exponential $shiftedValue : $outputType")
            if (log) {
                // x - max - log(sum(exp(x - max))) is exactly 0 at the largest entry once the others no
                // longer change the sum, and the gradient of cross-entropy at the target is lost (softmax
                // collapse: Barron et al. 2026, arXiv:2610.31642). The sum is therefore split into the
                // n entries at the maximum, each exactly 1, and the others:
                // log(n + others) = log(n) + log1p(others / n).
                val maskType = outputType.removeSuffix("$elementType>") + "i1>"
                val isMax = context.nextTempValue()
                val isMaxFloat = context.nextTempValue()
                val others = context.nextTempValue()
                val othersSum = context.nextTempValue()
                val count = context.nextTempValue()
                val ratio = context.nextTempValue()
                val logCount = context.nextTempValue()
                val logOnePlus = context.nextTempValue()
                val logSumExp = context.nextTempValue()
                val logSumExpBroadcast = context.nextTempValue()
                add("$sumInit = stablehlo.constant dense<0.0> : tensor<$elementType>")
                add("$isMax = stablehlo.compare EQ, ${operands[0]}, $maxBroadcast : ($outputType, $outputType) -> $maskType")
                // The mask as 1.0 / 0.0 by a select, not a convert: iree-compile 3.11 lowers a convert
                // of i1 to bf16 on x86_64 to a call of __truncsfbf2, which its linker cannot resolve.
                val one = context.nextTempValue()
                val zero = context.nextTempValue()
                if (dyn) {
                    val oneScalar = context.nextTempValue()
                    add("$oneScalar = stablehlo.constant dense<1.0> : tensor<$elementType>")
                    add("$one = stablehlo.dynamic_broadcast_in_dim $oneScalar, $shapeOperand, dims = [] : (tensor<$elementType>, $shapeType) -> $outputType")
                    add("$zero = stablehlo.dynamic_broadcast_in_dim $sumInit, $shapeOperand, dims = [] : (tensor<$elementType>, $shapeType) -> $outputType")
                } else {
                    add("$one = stablehlo.constant dense<1.0> : $outputType")
                    add("$zero = stablehlo.constant dense<0.0> : $outputType")
                }
                add("$isMaxFloat = stablehlo.select $isMax, $one, $zero : $maskType, $outputType")
                // exp(0) is exactly 1, so this is exactly 0 at a maximum and exp(x - max) elsewhere.
                add("$others = stablehlo.subtract $expValue, $isMaxFloat : $outputType")
                add(
                    "$othersSum = stablehlo.reduce($others init: $sumInit) " +
                        "applies stablehlo.add across dimensions = [$axis] : " +
                        "($outputType, tensor<$elementType>) -> $reducedType",
                )
                add(
                    "$count = stablehlo.reduce($isMaxFloat init: $sumInit) " +
                        "applies stablehlo.add across dimensions = [$axis] : " +
                        "($outputType, tensor<$elementType>) -> $reducedType",
                )
                add("$ratio = stablehlo.divide $othersSum, $count : $reducedType")
                add("$logCount = stablehlo.log $count : $reducedType")
                add("$logOnePlus = stablehlo.log_plus_one $ratio : $reducedType")
                add("$logSumExp = stablehlo.add $logCount, $logOnePlus : $reducedType")
                if (dyn) {
                    add("$logSumExpBroadcast = stablehlo.dynamic_broadcast_in_dim $logSumExp, $shapeOperand, dims = [$broadcastDims] : ($reducedType, $shapeType) -> $outputType")
                } else {
                    add("$logSumExpBroadcast = stablehlo.broadcast_in_dim $logSumExp, dims = [$broadcastDims] : ($reducedType) -> $outputType")
                }
                add("$resultValue = stablehlo.subtract $shiftedValue, $logSumExpBroadcast : $outputType")
                return@buildList
            }
            add("$sumInit = stablehlo.constant dense<0.0> : tensor<$elementType>")
            add(
                "$sumValue = stablehlo.reduce($expValue init: $sumInit) " +
                    "applies stablehlo.add across dimensions = [$axis] : " +
                    "($outputType, tensor<$elementType>) -> $reducedType",
            )
            // Normalize: static → broadcast_in_dim; dynamic → runtime dynamic_broadcast_in_dim.
            if (dyn) {
                add("$sumBroadcast = stablehlo.dynamic_broadcast_in_dim $sumValue, $shapeOperand, dims = [$broadcastDims] : ($reducedType, $shapeType) -> $outputType")
            } else {
                add("$sumBroadcast = stablehlo.broadcast_in_dim $sumValue, dims = [$broadcastDims] : ($reducedType) -> $outputType")
            }
            add("$resultValue = stablehlo.divide $expValue, $sumBroadcast : $outputType")
        }

        operations.forEach { context.emitOperation(it) }

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = operations
        )
    }
    
    /**
     * `elu(x, alpha)` = x for x > 0, else alpha * (exp(x) - 1). Both branches give 0 at x = 0, so
     * `GT` matches the CPU backend's `x >= 0` rule.
     */
    private fun convertElu(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult = convertPiecewiseLinearUnit(node, operands, context, "elu", "alpha", 1.0) { x, alpha, type, emit ->
        val expm1 = context.nextTempValue()
        emit("$expm1 = stablehlo.exponential_minus_one $x : $type")
        val scaled = context.nextTempValue()
        emit("$scaled = stablehlo.multiply $alpha, $expm1 : $type")
        scaled
    }

    /** `leakyRelu(x, negativeSlope)` = x for x > 0, else negativeSlope * x. */
    private fun convertLeakyRelu(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult = convertPiecewiseLinearUnit(
        node, operands, context, "leakyRelu", "negativeSlope", 0.01
    ) { x, slope, type, emit ->
        val scaled = context.nextTempValue()
        emit("$scaled = stablehlo.multiply $slope, $x : $type")
        scaled
    }

    /**
     * Shared shape of elu / leakyRelu: `select(x > 0, x, negativeBranch(x, splat(param)))`.
     * [negativeBranch] receives the operand, the splat constant, the tensor type and an emit
     * function, and returns the value used where x <= 0.
     */
    private fun convertPiecewiseLinearUnit(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext,
        opName: String,
        paramName: String,
        default: Double,
        negativeBranch: (x: String, param: String, type: String, emit: (String) -> Unit) -> String
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "$opName operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported $opName arity for node ${node.id}"
            )
        }
        val outputSpec = node.outputs.firstOrNull()
        val typeMapper = context.getTypeMapper()
        val outputType = outputSpec?.let { typeMapper.mapTensorType(it) } ?: "tensor<?xf32>"
        val elementType = outputSpec?.let { typeMapper.mapDType(it.dtype) } ?: "f32"
        if (!elementType.startsWith("f") && !elementType.startsWith("bf")) {
            return ConversionResult.Failure(
                "$opName supports floating-point tensors only, got $elementType on node ${node.id}",
                "Unsupported $opName element type for node ${node.id}"
            )
        }
        val raw = node.operation.parameters[paramName]
        // The tracer stores a Float raw; hand-built graphs may carry a String.
        val param = when (raw) {
            null -> default
            is Number -> raw.toDouble()
            is String -> raw.toDoubleOrNull()
            else -> null
        } ?: return ConversionResult.Failure(
            "$opName parameter $paramName is not a number on node ${node.id}: $raw",
            "Unsupported $opName ($paramName) for node ${node.id}"
        )
        val maskType = outputType.removeSuffix("$elementType>") + "i1>"

        val operations = mutableListOf<String>()
        val emit: (String) -> Unit = { operations += it; context.emitOperation(it) }

        val zero = context.nextTempValue()
        emit("$zero = stablehlo.constant dense<0.0> : $outputType")
        val paramValue = context.nextTempValue()
        emit("$paramValue = stablehlo.constant dense<$param> : $outputType")
        val positive = context.nextTempValue()
        emit("$positive = stablehlo.compare GT, ${operands[0]}, $zero : ($outputType, $outputType) -> $maskType")
        val negative = negativeBranch(operands[0], paramValue, outputType, emit)
        val resultValue = context.nextTempValue()
        emit("$resultValue = stablehlo.select $positive, ${operands[0]}, $negative : $maskType, $outputType")

        return ConversionResult.Success(outputValueName = resultValue, emittedOperations = operations)
    }

    /**
     * Convert tanh activation using stablehlo.tanh.
     */
    private fun convertTanh(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Tanh operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported tanh arity for node ${node.id}"
            )
        }
        
        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) } 
            ?: "tensor<?xf32>"
        
        val resultValue = context.nextTempValue()
        val operation = "$resultValue = stablehlo.tanh ${operands[0]} : $outputType"
        context.emitOperation(operation)
        
        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }
    
    /**
     * Convert GELU. `parameters["approximate"]` (default `true`) selects the tanh chain; `false`
     * the exact `chlo.erf` form — both emitted by [GeluLowering], the single source of the formula.
     */
    private fun convertGelu(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "GELU operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported gelu arity for node ${node.id}"
            )
        }

        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"
        val approximate = (node.operation.parameters["approximate"] as? Boolean) ?: true

        val emitter = ContextEmitter(context)
        val resultValue = GeluLowering.spec.lower(
            context, emitter, operands[0], outputType, mapOf("approximate" to approximate)
        )

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = emitter.lines
        )
    }

    /**
     * Convert Swish activation (also known as SiLU).
     * Swish(x) = x * sigmoid(x)
     */
    private fun convertSwish(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Swish operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported swish arity for node ${node.id}"
            )
        }
        
        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) } 
            ?: "tensor<?xf32>"
        
        // First compute sigmoid(x)
        val negatedValue = context.nextTempValue()
        val expValue = context.nextTempValue()
        val oneConstValue = context.nextTempValue()
        val onePlusExpValue = context.nextTempValue()
        val sigmoidValue = context.nextTempValue()
        val resultValue = context.nextTempValue()
        
        val operations = listOf(
            // Compute sigmoid(x)
            "$negatedValue = stablehlo.negate ${operands[0]} : $outputType",
            "$expValue = stablehlo.exponential $negatedValue : $outputType",
            "$oneConstValue = stablehlo.constant dense<1.0> : $outputType",
            "$onePlusExpValue = stablehlo.add $oneConstValue, $expValue : $outputType",
            "$sigmoidValue = stablehlo.divide $oneConstValue, $onePlusExpValue : $outputType",
            // Multiply x * sigmoid(x)
            "$resultValue = stablehlo.multiply ${operands[0]}, $sigmoidValue : $outputType"
        )
        
        operations.forEach { context.emitOperation(it) }
        
        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = operations
        )
    }
}