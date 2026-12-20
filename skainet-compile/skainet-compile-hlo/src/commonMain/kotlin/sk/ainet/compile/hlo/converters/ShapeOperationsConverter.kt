package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tensor.Dim
import sk.ainet.lang.tensor.hasDynamic
import sk.ainet.lang.tensor.ops.TensorSpec

/**
 * Converter for shape manipulation operations.
 * 
 * This converter implements shape operations using StableHLO primitives:
 * - reshape: using stablehlo.reshape with proper shape inference
 * - flatten: using stablehlo.reshape to flatten specified dimensions
 * - squeeze: using stablehlo.reshape to remove singleton dimensions
 * - unsqueeze: using stablehlo.broadcast_in_dim for dimension expansion
 * 
 * Supports operations as specified in Requirements 2.5:
 * - Shape operations (reshape, flatten, squeeze, unsqueeze)
 * - Dynamic reshaping with runtime shape computation
 * - Proper shape inference and validation
 */
public class ShapeOperationsConverter : StableHloOperationConverter {
    
    override val supportedOperations: Set<String> = setOf(
        "reshape", "flatten", "squeeze", "unsqueeze",
        // Structural tensor ops — generic companions to reshape /
        // flatten / squeeze. concat glues tensors along an axis,
        // slice extracts a static window of a tensor.
        "concat", "concatenate", "cat", "stack",
        "slice",
        // narrow(dim, start, length) is a single-axis slice — RoPE / attention
        // head splitting use it heavily.
        "narrow",
        // split(splitSize, dim) -> N equal chunks along dim. Multi-output: each
        // chunk is a stablehlo.slice registered on its own output port.
        "split", "chunk",
        // Static-shape lowerings of the remaining shape ops (#1395, #1396, #1397)
        "tril", "pad2d", "unfold"
    )

    override fun convert(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        return when (node.operation.name.lowercase()) {
            "reshape" -> convertReshape(node, operands, context)
            "flatten" -> convertFlatten(node, operands, context)
            "squeeze" -> convertSqueeze(node, operands, context)
            "unsqueeze" -> convertUnsqueeze(node, operands, context)
            "concat", "concatenate", "cat", "stack" -> convertConcat(node, operands, context)
            "slice" -> convertSlice(node, operands, context)
            "narrow" -> convertNarrow(node, operands, context)
            "split", "chunk" -> convertSplit(node, operands, context)
            "tril" -> convertTril(node, operands, context)
            "pad2d" -> convertPad2d(node, operands, context)
            "unfold" -> convertUnfold(node, operands, context)
            else -> ConversionResult.Unsupported(
                node.operation.name,
                "Operation not supported by ShapeOperationsConverter"
            )
        }
    }

    /**
     * Convert concat / concatenate / cat / stack to stablehlo.concatenate.
     *
     * Reads the join axis from `axis` or `dim` parameter (default 0)
     * and emits:
     *
     *     %out = stablehlo.concatenate %a, %b, ..., dim = <axis> : <type>
     */
    private fun convertConcat(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.isEmpty()) {
            return ConversionResult.Failure(
                "Concat operation requires at least 1 operand, got 0",
                "Unsupported concat arity for node ${node.id}"
            )
        }

        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"

        val rank = node.inputs.firstOrNull()?.shape?.size
            ?: outputSpec?.shape?.size ?: 0
        val rawAxis = node.operation.parameters["axis"] as? Int
            ?: node.operation.parameters["dim"] as? Int
            ?: 0
        val axis = if (rawAxis < 0 && rank > 0) rank + rawAxis else rawAxis

        val resultValue = context.nextTempValue()
        val operandList = operands.joinToString(", ")
        // concatenate's custom form needs the full functional type:
        //   (t0, t1, ...) -> outType  (a bare `: outType` is rejected).
        val operandTypes = operands.indices.joinToString(", ") { i ->
            context.getValueType(operands[i])
                ?: node.inputs.getOrNull(i)?.let { context.getTypeMapper().mapTensorType(it) }
                ?: "tensor<?xf32>"
        }
        // Compute the result type ourselves: the extent on `axis` is the SUM of the
        // operands' extents there (the other axes match operand 0). Trusting the node's
        // declared output spec mis-infers the concatenated axis for >2 operands (#667).
        val inShapes = node.inputs.mapNotNull { it.shape }
        val resultType =
            if (inShapes.size == node.inputs.size && inShapes.size == operands.size &&
                inShapes.isNotEmpty() && inShapes.all { it.size == inShapes[0].size } &&
                axis in inShapes[0].indices
            ) {
                val outShape = inShapes[0].toMutableList()
                // A dynamic extent on the concat axis of ANY operand makes the concatenated extent dynamic
                // too — summing it would emit a bogus static dim (e.g. `? + 1` → `0`, an invalid
                // `tensor<…x0x…>`). [Dim.concat] matches VoidTensorOps.calculateConcatShape.
                outShape[axis] = Dim.concat(inShapes.map { it[axis] })
                context.getTypeMapper().mapTensorType(
                    TensorSpec("${node.id}_out", outShape, outputSpec?.dtype ?: node.inputs[0].dtype),
                )
            } else {
                outputType
            }
        val operation = "$resultValue = stablehlo.concatenate $operandList, dim = $axis : ($operandTypes) -> $resultType"
        context.emitOperation(operation)

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }

    /**
     * Convert slice to stablehlo.slice.
     *
     * Reads per-dim `start_indices`, `limit_indices`, and `strides`
     * from parameters and emits a static slice:
     *
     *     %out = stablehlo.slice %x [s0:l0:d0, s1:l1:d1, ...] : <type>
     *
     * Strides default to 1 per dim when not supplied. Dynamic slice
     * (runtime bounds) is explicitly out of scope for this first pass.
     */
    private fun convertSlice(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Slice operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported slice arity for node ${node.id}"
            )
        }

        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"

        val inputShape = node.inputs.firstOrNull()?.shape ?: emptyList()
        val rank = inputShape.size

        // The slice of an imported ONNX model names the axes it cuts (`starts`, `ends`, `axes`,
        // `steps`); StableHLO wants a start, a limit and a stride for every axis.
        val onnxBounds = if (node.operation.parameters["ends"] != null) {
            onnxSliceBounds(node.operation.parameters, inputShape)
                ?: return ConversionResult.Failure(
                    "Slice with starts/ends needs a known input shape and steps of 1 or more",
                    "Unsupported slice bounds for node ${node.id}"
                )
        } else {
            null
        }

        @Suppress("UNCHECKED_CAST")
        val starts = onnxBounds?.get(0)
            ?: (node.operation.parameters["start_indices"] as? List<Int>)
            ?: (node.operation.parameters["starts"] as? List<Int>)
            ?: List(rank) { 0 }
        @Suppress("UNCHECKED_CAST")
        val limits = onnxBounds?.get(1)
            ?: (node.operation.parameters["limit_indices"] as? List<Int>)
            ?: (node.operation.parameters["limits"] as? List<Int>)
            ?: inputShape
        @Suppress("UNCHECKED_CAST")
        val strides = onnxBounds?.get(2)
            ?: (node.operation.parameters["strides"] as? List<Int>)
            ?: List(rank) { 1 }

        // Elide a full-range (identity) slice: start 0, stride 1, and limit == the full extent on EVERY
        // axis. This is a no-op copy, and crucially a `stablehlo.slice` cannot express a full-extent bound
        // on a dynamic axis (the limit would be the `-1`/`?` extent, e.g. `0:-1:1`, which is invalid).
        // Mirrors the identity-reshape elision (the decode cache is sliced full, then head-expanded).
        val isIdentitySlice = rank > 0 &&
            starts.size == rank && limits.size == rank && strides.size == rank &&
            starts.all { it == 0 } && strides.all { it == 1 } &&
            (0 until rank).all { limits[it] == inputShape[it] }
        if (isIdentitySlice) {
            return ConversionResult.Success(outputValueName = operands[0], emittedOperations = emptyList())
        }

        val resultValue = context.nextTempValue()
        val operation = sliceLine(resultValue, operands[0], starts, limits, strides,
            resolveOperandType(operands[0], node, context), outputType)
        context.emitOperation(operation)

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }
    
    /**
     * Starts, limits and strides for every axis of [inputShape] from the `starts`, `ends`,
     * `axes` and `steps` of an ONNX Slice: a negative bound counts from the end and a bound
     * outside the axis is moved to its edge. `null` when an extent is not known or a step is
     * below 1.
     */
    private fun onnxSliceBounds(parameters: Map<String, Any>, inputShape: List<Int>): List<List<Int>>? {
        fun ints(key: String): List<Int>? = (parameters[key] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
        val starts = ints("starts") ?: return null
        val ends = ints("ends") ?: return null
        val axes = ints("axes") ?: starts.indices.toList()
        val steps = ints("steps")
        if (inputShape.isEmpty() || inputShape.any { it < 0 }) return null
        val from = MutableList(inputShape.size) { 0 }
        val to = inputShape.toMutableList()
        val stride = MutableList(inputShape.size) { 1 }
        axes.forEachIndexed { i, rawAxis ->
            val axis = if (rawAxis < 0) rawAxis + inputShape.size else rawAxis
            if (axis !in inputShape.indices) return null
            val size = inputShape[axis]
            val step = steps?.getOrNull(i) ?: 1
            if (step < 1) return null
            fun bound(value: Int) = (if (value < 0) value + size else value).coerceIn(0, size)
            from[axis] = bound(starts.getOrNull(i) ?: return null)
            to[axis] = bound(ends.getOrNull(i) ?: return null).coerceAtLeast(from[axis])
            stride[axis] = step
        }
        return listOf(from, to, stride)
    }

    /**
     * Convert narrow(dim, start, length) to a single-axis stablehlo.slice.
     *
     * narrow keeps `[start, start+length)` along `dim` and the full extent of
     * every other axis. Reads `dim`/`start`/`length` from parameters (the keys
     * the graph tape records); falls back to the output shape for `length`.
     *
     *     %out = stablehlo.slice %x {start_indices=[..], limit_indices=[..], strides=[..]} : <type>
     */
    private fun convertNarrow(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Narrow operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported narrow arity for node ${node.id}"
            )
        }

        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: "tensor<?xf32>"

        val inputShape = node.inputs.firstOrNull()?.shape ?: emptyList()
        val rank = inputShape.size
        if (rank == 0) {
            return ConversionResult.Failure(
                "Narrow requires a known input rank",
                "Missing input shape for narrow node ${node.id}"
            )
        }

        val rawDim = node.operation.parameters["dim"] as? Int ?: 0
        val dim = if (rawDim < 0) rank + rawDim else rawDim
        val start = node.operation.parameters["start"] as? Int ?: 0
        val length = node.operation.parameters["length"] as? Int
            ?: outputSpec?.shape?.getOrNull(dim)
            ?: (inputShape[dim] - start)

        val starts = List(rank) { if (it == dim) start else 0 }
        val limits = List(rank) { if (it == dim) start + length else inputShape[it] }
        val strides = List(rank) { 1 }

        // Full-extent narrow on the target axis (start 0, length == the axis extent) is a no-op copy;
        // elide it. On a dynamic axis the limit would be `start + (-1)` — invalid as a static bound — so
        // eliding is both an optimization and the only valid lowering. Mirrors the identity slice/reshape.
        if (start == 0 && length == inputShape[dim]) {
            return ConversionResult.Success(outputValueName = operands[0], emittedOperations = emptyList())
        }

        val resultValue = context.nextTempValue()
        val operation = sliceLine(resultValue, operands[0], starts, limits, strides,
            resolveOperandType(operands[0], node, context), outputType)
        context.emitOperation(operation)

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }

    /**
     * Convert split(splitSize, dim) / chunk to N stablehlo.slice ops — one per
     * output chunk. Multi-output: each chunk's SSA name is registered on its own
     * output port (context.setValueName(node.id, port, name)) so downstream
     * consumers, resolved by their incoming edge's source port, pick the right
     * chunk. Returns chunk 0 as the nominal result.
     */
    private fun convertSplit(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Split operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported split arity for node ${node.id}"
            )
        }
        val inputShape = node.inputs.firstOrNull()?.shape ?: emptyList()
        val rank = inputShape.size
        if (rank == 0) {
            return ConversionResult.Failure(
                "Split requires a known input rank",
                "Missing input shape for split node ${node.id}"
            )
        }
        val rawDim = node.operation.parameters["dim"] as? Int ?: 0
        val dim = if (rawDim < 0) rank + rawDim else rawDim
        val splitSize = (node.operation.parameters["splitSize"] as? Int)
            ?: (node.operation.parameters["split_size"] as? Int)
            ?: return ConversionResult.Failure(
                "Split requires a 'splitSize' parameter",
                "Missing splitSize for split node ${node.id}"
            )
        val axisLen = inputShape[dim]
        val nChunks = node.outputs.size.takeIf { it > 0 }
            ?: ((axisLen + splitSize - 1) / splitSize)

        val emitted = mutableListOf<String>()
        var firstName: String? = null
        for (i in 0 until nChunks) {
            val start = i * splitSize
            if (start >= axisLen) break
            val end = minOf(start + splitSize, axisLen)
            val starts = List(rank) { if (it == dim) start else 0 }
            val limits = List(rank) { if (it == dim) end else inputShape[it] }
            val strides = List(rank) { 1 }
            val outType = node.outputs.getOrNull(i)
                ?.let { context.getTypeMapper().mapTensorType(it) } ?: "tensor<?xf32>"
            val v = context.nextTempValue()
            val op = sliceLine(v, operands[0], starts, limits, strides,
                resolveOperandType(operands[0], node, context), outType)
            context.emitOperation(op)
            context.setValueName(node.id, i, v)
            context.setValueType(v, outType)
            emitted += op
            if (i == 0) firstName = v
        }
        return if (firstName != null) {
            ConversionResult.Success(outputValueName = firstName, emittedOperations = emitted)
        } else {
            ConversionResult.Failure("Split produced no chunks", "Empty split for node ${node.id}")
        }
    }

    /**
     * Convert reshape operation using stablehlo.reshape.
     * Handles both static and dynamic shape specifications.
     */
    private fun convertReshape(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Reshape operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported reshape arity for node ${node.id}"
            )
        }
        
        val outputSpec = node.outputs.firstOrNull()

        // Get the new shape from the output spec or any of the parameter aliases the
        // tape records it under (`outputShape` is the key the reshape trace uses, #666).
        @Suppress("UNCHECKED_CAST")
        fun param(key: String): List<Int>? = node.operation.parameters[key] as? List<Int>
        val newShape: List<Int>? = outputSpec?.shape
            ?: param("shape") ?: param("newShape") ?: param("outputShape")

        if (newShape == null || newShape.isEmpty()) {
            return ConversionResult.Failure(
                "Reshape operation requires a target shape specification",
                "Missing shape parameter for reshape node ${node.id}"
            )
        }

        // Prefer the declared output type; otherwise build it from the resolved shape so
        // a reshape whose target lives only in a parameter still emits a typed result.
        val resultType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) }
            ?: context.getTypeMapper().mapTensorType(
                TensorSpec("${node.id}_out", newShape, node.inputs.firstOrNull()?.dtype ?: "FP32"),
            )

        val inputType = resolveOperandType(operands[0], node, context)

        // Identity reshape (input type == output type): elide it. The KV-cache decode graphs route a cache
        // tensor through `reshape(x, x.shape)` purely to make it a distinct graph-output sink; emitting
        // `stablehlo.reshape` with an unchanged result is a no-op, and is outright INVALID when the result
        // carries a dynamic dim (`?`) — `stablehlo.reshape` requires a statically-shaped result. Pass the
        // operand through: this node's SSA name resolves to it (and `func.return` may list it more than once).
        if (inputType == resultType) {
            return ConversionResult.Success(
                outputValueName = operands[0],
                emittedOperations = emptyList(),
            )
        }

        val resultValue = context.nextTempValue()
        val operation = "$resultValue = stablehlo.reshape ${operands[0]} : ($inputType) -> $resultType"
        context.emitOperation(operation)

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }

    /**
     * Convert flatten operation using stablehlo.reshape.
     * Flattens dimensions from startDim to endDim into a single dimension.
     */
    private fun convertFlatten(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Flatten operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported flatten arity for node ${node.id}"
            )
        }
        
        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) } 
            ?: "tensor<?xf32>"
        
        // Get flatten parameters
        val startDim = node.operation.parameters["startDim"] as? Int ?: 0
        val endDim = node.operation.parameters["endDim"] as? Int ?: -1
        
        context.emitComment("Flatten from dim $startDim to $endDim")

        val inputType = resolveOperandType(operands[0], node, context)
        val resultValue = context.nextTempValue()
        val operation = "$resultValue = stablehlo.reshape ${operands[0]} : ($inputType) -> $outputType"
        context.emitOperation(operation)
        
        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }
    
    /**
     * Convert squeeze operation using stablehlo.reshape.
     * Removes singleton dimensions (dimensions of size 1).
     */
    private fun convertSqueeze(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Squeeze operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported squeeze arity for node ${node.id}"
            )
        }
        
        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) } 
            ?: "tensor<?xf32>"
        
        // Get squeeze dimension parameter (null means squeeze all singleton dimensions)
        val dim = node.operation.parameters["dim"] as? Int
        
        if (dim != null) {
            context.emitComment("Squeeze dimension $dim")
        } else {
            context.emitComment("Squeeze all singleton dimensions")
        }

        val inputType = resolveOperandType(operands[0], node, context)
        val resultValue = context.nextTempValue()
        val operation = "$resultValue = stablehlo.reshape ${operands[0]} : ($inputType) -> $outputType"
        context.emitOperation(operation)
        
        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }
    
    /**
     * Convert unsqueeze operation using stablehlo.broadcast_in_dim.
     * Adds a singleton dimension at the specified position.
     */
    private fun convertUnsqueeze(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "Unsqueeze operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported unsqueeze arity for node ${node.id}"
            )
        }
        
        val outputSpec = node.outputs.firstOrNull()
        val outputType = outputSpec?.let { context.getTypeMapper().mapTensorType(it) } 
            ?: "tensor<?xf32>"
        
        // Get the dimension to unsqueeze at
        val dim = node.operation.parameters["dim"] as? Int
            ?: return ConversionResult.Failure(
                "Unsqueeze operation requires a 'dim' parameter",
                "Missing dim parameter for unsqueeze node ${node.id}"
            )
        
        context.emitComment("Unsqueeze at dimension $dim")

        // For unsqueeze, we can use either reshape or broadcast_in_dim.
        // Using reshape is simpler for this implementation.
        val inputType = resolveOperandType(operands[0], node, context)
        val resultValue = context.nextTempValue()
        val operation = "$resultValue = stablehlo.reshape ${operands[0]} : ($inputType) -> $outputType"
        context.emitOperation(operation)

        return ConversionResult.Success(
            outputValueName = resultValue,
            emittedOperations = listOf(operation)
        )
    }

    /**
     * `tril(x, k)`: keep element `(i, j)` of the last two axes where `j - i <= k`, zero the rest.
     * The mask is built from two `stablehlo.iota` index tensors, so it needs a static shape.
     * A tensor of rank below 2 passes through unchanged, as on the CPU backend.
     */
    private fun convertTril(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "tril operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported tril arity for node ${node.id}"
            )
        }
        val spec = node.outputs.firstOrNull() ?: node.inputs.firstOrNull()
            ?: return ConversionResult.Failure("tril requires a tensor spec", "Missing spec for tril node ${node.id}")
        val shape = spec.shape
            ?: return ConversionResult.Failure(
                "tril requires a known shape on node ${node.id}",
                "Unsupported tril (unknown shape) for node ${node.id}"
            )
        val rank = shape.size
        if (rank < 2) {
            return ConversionResult.Success(outputValueName = operands[0], emittedOperations = emptyList())
        }
        if (shape.hasDynamic()) {
            return ConversionResult.Failure(
                "tril requires a static shape, got $shape on node ${node.id}",
                "Unsupported tril (dynamic shape) for node ${node.id}"
            )
        }
        val k = node.operation.parameters["k"] as? Int ?: 0

        val elementType = context.getTypeMapper().mapDType(spec.dtype)
        val dims = shape.joinToString("x")
        val valueType = "tensor<${dims}x$elementType>"
        val indexType = "tensor<${dims}xi32>"
        val maskType = "tensor<${dims}xi1>"
        val zeroLiteral = if (isFloatElement(elementType)) "0.0" else "0"

        val row = context.nextTempValue()
        val col = context.nextTempValue()
        val diff = context.nextTempValue()
        val bound = context.nextTempValue()
        val mask = context.nextTempValue()
        val zero = context.nextTempValue()
        val resultValue = context.nextTempValue()
        val operations = listOf(
            "$row = stablehlo.iota dim = ${rank - 2} : $indexType",
            "$col = stablehlo.iota dim = ${rank - 1} : $indexType",
            "$diff = stablehlo.subtract $col, $row : $indexType",
            "$bound = stablehlo.constant dense<$k> : $indexType",
            "$mask = stablehlo.compare LE, $diff, $bound : ($indexType, $indexType) -> $maskType",
            "$zero = stablehlo.constant dense<$zeroLiteral> : $valueType",
            "$resultValue = stablehlo.select $mask, ${operands[0]}, $zero : $maskType, $valueType",
        )
        operations.forEach { context.emitOperation(it) }
        return ConversionResult.Success(outputValueName = resultValue, emittedOperations = operations)
    }

    /**
     * `pad2d(x, padLeft, padRight, padTop, padBottom)`: zero padding of a 4D NCHW tensor. Left and
     * right apply to W (axis 3), top and bottom to H (axis 2).
     *
     *     %out = stablehlo.pad %x, %zero, low = [0, 0, top, left], high = [0, 0, bottom, right],
     *            interior = [0, 0, 0, 0] : (inType, tensor<elem>) -> outType
     */
    private fun convertPad2d(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "pad2d operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported pad2d arity for node ${node.id}"
            )
        }
        val inputSpec = node.inputs.firstOrNull()
            ?: return ConversionResult.Failure("pad2d requires an input spec", "Missing input spec for pad2d node ${node.id}")
        val inShape = inputSpec.shape ?: emptyList()
        if (inShape.size != 4) {
            return ConversionResult.Failure(
                "pad2d requires a 4D tensor [N, C, H, W], got rank ${inShape.size} on node ${node.id}",
                "Unsupported pad2d rank for node ${node.id}"
            )
        }
        if (inShape.hasDynamic()) {
            return ConversionResult.Failure(
                "pad2d requires a static shape, got $inShape on node ${node.id}",
                "Unsupported pad2d (dynamic shape) for node ${node.id}"
            )
        }
        val params = node.operation.parameters
        val pads = listOf("padLeft", "padRight", "padTop", "padBottom").map { params[it] as? Int }
        if (pads.any { it == null }) {
            return ConversionResult.Failure(
                "pad2d requires padLeft/padRight/padTop/padBottom parameters on node ${node.id}, got ${params.keys}",
                "Unsupported pad2d (missing padding) for node ${node.id}"
            )
        }
        val (left, right, top, bottom) = pads.map { it!! }

        val elementType = context.getTypeMapper().mapDType(inputSpec.dtype)
        val inType = "tensor<${inShape.joinToString("x")}x$elementType>"
        val outShape = listOf(inShape[0], inShape[1], inShape[2] + top + bottom, inShape[3] + left + right)
        val outType = "tensor<${outShape.joinToString("x")}x$elementType>"
        val zeroLiteral = if (isFloatElement(elementType)) "0.0" else "0"

        val zero = context.nextTempValue()
        val resultValue = context.nextTempValue()
        val operations = listOf(
            "$zero = stablehlo.constant dense<$zeroLiteral> : tensor<$elementType>",
            "$resultValue = stablehlo.pad ${operands[0]}, $zero, low = [0, 0, $top, $left], " +
                "high = [0, 0, $bottom, $right], interior = [0, 0, 0, 0] : ($inType, tensor<$elementType>) -> $outType",
        )
        operations.forEach { context.emitOperation(it) }
        return ConversionResult.Success(outputValueName = resultValue, emittedOperations = operations)
    }

    /**
     * `unfold(x, dim, size, step)`: sliding windows along `dim`. The output has `W = (n - size) / step + 1`
     * on `dim` and one trailing axis of length `size`, with `out[…, w, …, e] = in[…, w * step + e, …]`.
     *
     * Lowered without a transpose: for each window element `e`, a strided slice along `dim`
     * (`e : e + (W - 1) * step + 1 : step`, extent `W`), reshaped to add a trailing axis of 1, then
     * the `size` pieces concatenated on that trailing axis.
     */
    private fun convertUnfold(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "unfold operation requires exactly 1 operand, got ${operands.size}",
                "Unsupported unfold arity for node ${node.id}"
            )
        }
        val inputSpec = node.inputs.firstOrNull()
            ?: return ConversionResult.Failure("unfold requires an input spec", "Missing input spec for unfold node ${node.id}")
        val inShape = inputSpec.shape ?: emptyList()
        val rank = inShape.size
        if (rank == 0 || inShape.hasDynamic()) {
            return ConversionResult.Failure(
                "unfold requires a static shape of rank >= 1, got $inShape on node ${node.id}",
                "Unsupported unfold (dynamic or scalar shape) for node ${node.id}"
            )
        }
        val params = node.operation.parameters
        val rawDim = params["dim"] as? Int
        val size = params["size"] as? Int
        val step = params["step"] as? Int
        if (rawDim == null || size == null || step == null) {
            return ConversionResult.Failure(
                "unfold requires dim/size/step parameters on node ${node.id}, got ${params.keys}",
                "Unsupported unfold (missing parameters) for node ${node.id}"
            )
        }
        val dim = if (rawDim < 0) rank + rawDim else rawDim
        if (dim !in 0 until rank || size < 1 || step < 1 || size > inShape[dim]) {
            return ConversionResult.Failure(
                "unfold parameters out of range on node ${node.id}: dim=$rawDim size=$size step=$step for shape $inShape",
                "Unsupported unfold (parameters out of range) for node ${node.id}"
            )
        }
        val windows = (inShape[dim] - size) / step + 1

        val elementType = context.getTypeMapper().mapDType(inputSpec.dtype)
        fun typeOf(dims: List<Int>) = "tensor<${dims.joinToString("x")}x$elementType>"
        val inType = resolveOperandType(operands[0], node, context)
        val windowShape = inShape.toMutableList().also { it[dim] = windows }
        val sliceType = typeOf(windowShape)
        val pieceType = typeOf(windowShape + 1)
        val outType = typeOf(windowShape + size)

        val operations = mutableListOf<String>()
        fun emit(op: String) { operations += op; context.emitOperation(op) }

        val pieces = (0 until size).map { e ->
            val starts = List(rank) { if (it == dim) e else 0 }
            val limits = List(rank) { if (it == dim) e + (windows - 1) * step + 1 else inShape[it] }
            val strides = List(rank) { if (it == dim) step else 1 }
            val sliced = context.nextTempValue()
            emit(sliceLine(sliced, operands[0], starts, limits, strides, inType, sliceType))
            val piece = context.nextTempValue()
            emit("$piece = stablehlo.reshape $sliced : ($sliceType) -> $pieceType")
            piece
        }
        if (pieces.size == 1) {
            return ConversionResult.Success(outputValueName = pieces[0], emittedOperations = operations)
        }
        val resultValue = context.nextTempValue()
        emit(
            "$resultValue = stablehlo.concatenate ${pieces.joinToString(", ")}, dim = $rank : " +
                "(${pieces.joinToString(", ") { pieceType }}) -> $outType"
        )
        return ConversionResult.Success(outputValueName = resultValue, emittedOperations = operations)
    }

    private fun isFloatElement(elementType: String): Boolean =
        elementType.startsWith("f") || elementType.startsWith("bf")

    /**
     * Emit a `stablehlo.slice` in the canonical bracket assembly form
     * `%out = stablehlo.slice %x [s0:l0:st0, s1:l1:st1, ...] : (inType) -> outType`.
     * (stablehlo.slice has no attribute-dict custom form — iree-compile rejects it.)
     */
    private fun sliceLine(
        result: String,
        operand: String,
        starts: List<Int>,
        limits: List<Int>,
        strides: List<Int>,
        inType: String,
        outType: String,
    ): String {
        val ranges = starts.indices.joinToString(", ") { "${starts[it]}:${limits[it]}:${strides[it]}" }
        return "$result = stablehlo.slice $operand [$ranges] : ($inType) -> $outType"
    }

    /**
     * Look up the MLIR type of an SSA operand.
     *
     * Preference order:
     * 1. Declared type recorded in [ConversionContext.getValueType] —
     *    set either by the function-arg seeder (for `%argN`) or by the
     *    main converter after a prior op succeeded. This is the
     *    operand's actual type at the point of consumption.
     * 2. `node.inputs[0]` — the edge metadata the caller wired.
     * 3. Dynamic fallback — last resort when neither is available.
     *
     * Fixes #518: previous code used `outputType` on both sides of the
     * reshape cast, which produced `(outputShape) -> outputShape` and
     * broke `iree-compile` on any reshape/unsqueeze that consumed a
     * function argument with a different declared shape.
     */
    private fun resolveOperandType(
        operandName: String,
        node: GraphNode,
        context: ConversionContext
    ): String {
        context.getValueType(operandName)?.let { return it }
        node.inputs.firstOrNull()?.let { spec ->
            return context.getTypeMapper().mapTensorType(spec)
        }
        return "tensor<?xf32>"
    }
}