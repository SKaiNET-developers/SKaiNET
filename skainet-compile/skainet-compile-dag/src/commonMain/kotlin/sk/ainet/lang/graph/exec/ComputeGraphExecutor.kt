package sk.ainet.lang.graph.exec

import sk.ainet.lang.tensor.DataTensor

import sk.ainet.lang.graph.ComputeGraph
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.types.Int64

/**
 * Executes an optimized [ComputeGraph] by walking nodes in topological order
 * and dispatching each operation through [TensorOps].
 *
 * For standard operations (matmul, add, relu, etc.), the executor delegates to the
 * corresponding [TensorOps] method. For fused operations produced by optimization passes
 * (e.g., `fused_rms_norm`, `fused_swiglu_ffn`, `fused_qkv_proj`), the executor looks up
 * a registered [FusedOpHandler] or falls back to decomposing the fused op into its
 * constituent operations.
 *
 * Usage:
 * ```kotlin
 * val executor = ComputeGraphExecutor(optimizedGraph, cpuOps)
 * val outputs = executor.execute(mapOf("input" to inputTensor))
 * ```
 *
 * @param graph The optimized compute graph to execute
 * @param ops The tensor operations backend (CPU, Metal, CUDA)
 */
public class ComputeGraphExecutor(
    private val graph: ComputeGraph,
    private val ops: TensorOps
) {
    private val topoOrder: List<GraphNode> = graph.getTopologicalOrder()

    // Producer map: nodeId → list of output tensors
    // Consumer map: for each node, which nodes provide its inputs
    private val inputEdgeMap: Map<String, List<InputBinding>> = buildInputMap()

    // Liveness: for each node id, the highest topological index that consumes
    // its output. After dispatching the node at that index, downstream code
    // never reads from nodeOutputs[id] again, so it's safe to drop the entry.
    // This bounds the working-set memory of execute() from O(all intermediates)
    // to O(max-live intermediates) — critical for transformer forward passes
    // where each layer's outputs are otherwise held until execute() returns,
    // pinning ~22 GB of FP32 MemSeg activations on a Gemma 4 E2B prompt pass.
    // Output nodes and external-input nodes are mapped to topoOrder.size so
    // they're never freed mid-execute.
    private val lastUseIndex: Map<String, Int> = computeLastUseIndex()

    /**
     * [execute] for a graph whose values have more than one element type, such as a float input
     * and a Bool mask: the inputs and the results are tensors of any type.
     *
     * @param inputs Map of input node ID (or tensor name) → tensor value
     * @return Map of output node ID → result tensor
     */
    @Suppress("UNCHECKED_CAST")
    public fun executeMixed(inputs: Map<String, Tensor<*, *>>): Map<String, Tensor<*, *>> =
        execute(inputs as Map<String, Tensor<DType, Any?>>)

    /**
     * Execute the graph with the given external inputs.
     *
     * @param inputs Map of input node ID (or tensor name) → tensor value
     * @return Map of output node ID → result tensor
     */
    @Suppress("UNCHECKED_CAST")
    public fun <T : DType, V> execute(inputs: Map<String, Tensor<T, V>>): Map<String, Tensor<T, V>> {
        val nodeOutputs = mutableMapOf<String, List<Tensor<T, V>>>()

        // Pre-populate with external inputs
        for ((key, tensor) in inputs) {
            nodeOutputs[key] = listOf(tensor)
        }
        // Each input node takes the key that names it: its id or the name of its output. Only a
        // node no key names is matched loosely, by a key that is a part of its id. Otherwise an
        // input called "a" would also replace the value of a node called "init_mask".
        for (node in topoOrder) {
            if (!isInputNode(node)) continue
            val key = inputs.keys.firstOrNull { namesInput(node, it) }
                ?: inputs.keys.lastOrNull { node.id.contains(it) }
                ?: continue
            nodeOutputs[node.id] = listOf(inputs.getValue(key))
        }

        // Execute in topological order
        for ((idx, node) in topoOrder.withIndex()) {
            if (node.id !in nodeOutputs && !isInputNode(node)) {
                // Gather input tensors from upstream nodes
                val bindings = inputEdgeMap[node.id] ?: emptyList()
                val inputTensors = bindings.map { binding ->
                    val upstreamOutputs = nodeOutputs[binding.sourceNodeId]
                        ?: error("Node '${node.id}' (${node.operationName}) requires input from '${binding.sourceNodeId}' which has no output yet")
                    upstreamOutputs.getOrElse(binding.sourceOutputIndex) {
                        error("Node '${binding.sourceNodeId}' has ${upstreamOutputs.size} outputs but index ${binding.sourceOutputIndex} was requested")
                    }
                }

                // Dispatch the operation
                val results = try {
                    dispatchOp(node, inputTensors)
                } catch (e: Exception) {
                    throw IllegalStateException(
                        "Error executing node '${node.id}' (${node.operationName}): ${e.message}\n" +
                            "  Input shapes: ${inputTensors.map { it.shape }}\n" +
                            "  Params: ${node.operation.parameters.filterKeys { it !in setOf("tensors", "weights", "bias", "initial_value") }}",
                        e
                    )
                }
                nodeOutputs[node.id] = results
            }

            // Liveness-based freeing: drop intermediates whose last consumer
            // we've now passed. Combined with Arena.ofAuto in DefaultCpuOpsJvm,
            // this lets the GC reclaim per-op output direct memory as soon as
            // it becomes unreachable, bounding the working set to the
            // simultaneously-live intermediates rather than every intermediate
            // in the pass. Skip the input map (external inputs the caller
            // wants returned) and any node mapped to topoOrder.size (output /
            // input-op markers, kept alive across the whole execute call).
            for (binding in (inputEdgeMap[node.id] ?: emptyList())) {
                val srcId = binding.sourceNodeId
                val lastUse = lastUseIndex[srcId] ?: continue
                if (lastUse <= idx && srcId !in inputs) {
                    nodeOutputs.remove(srcId)
                }
            }
        }

        // Collect output nodes (nodes with no outgoing edges)
        val outputNodes = graph.getOutputNodes()
        val result = mutableMapOf<String, Tensor<T, V>>()
        for (node in outputNodes) {
            val outputs = nodeOutputs[node.id] ?: continue
            if (outputs.isNotEmpty()) {
                result[node.id] = outputs.first()
            }
        }

        // If no explicit output nodes, return the last node's output
        if (result.isEmpty() && topoOrder.isNotEmpty()) {
            val lastNode = topoOrder.last()
            val outputs = nodeOutputs[lastNode.id]
            if (outputs != null && outputs.isNotEmpty()) {
                result[lastNode.id] = outputs.first()
            }
        }

        return result
    }

    /**
     * Dispatch a single graph node's operation.
     *
     * Standard ops are dispatched via [TensorOps]. Fused ops are dispatched via
     * registered handlers or decomposed into constituent ops.
     */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> dispatchOp(
        node: GraphNode,
        inputs: List<Tensor<T, V>>
    ): List<Tensor<T, V>> {
        val opName = node.operationName
        val params = node.operation.parameters

        // Check for registered fused op handler
        val handler = fusedOpHandlers[opName]
        if (handler != null) {
            return (handler as FusedOpHandler<T, V>).execute(ops, inputs, params)
        }

        // Standard op dispatch
        return when (opName) {
            // Unary math ops
            "relu" -> listOf(ops.relu(inputs[0]))
            "silu" -> listOf(ops.silu(inputs[0]))
            "gelu" -> listOf(ops.gelu(inputs[0], params["approximate"] as? Boolean ?: true))
            "erf" -> listOf(ops.erf(inputs[0]))
            "fakeQuantize" -> {
                val modeName = params["mode"]?.toString()
                    ?: error("fakeQuantize node '${node.id}' declares no mode")
                listOf(ops.fakeQuantize(inputs[0], sk.ainet.lang.tensor.ops.FakeQuantMode.valueOf(modeName)))
            }
            "sigmoid" -> listOf(ops.sigmoid(inputs[0]))
            "tanh" -> listOf(ops.tanh(inputs[0]))
            "exp" -> listOf(ops.exp(inputs[0]))
            "expm1" -> listOf(ops.expm1(inputs[0]))
            "log1p" -> listOf(ops.log1p(inputs[0]))
            "stopGradient" -> listOf(ops.stopGradient(inputs[0]))
            "sqrt" -> listOf(ops.sqrt(inputs[0]))
            "leakyRelu", "leaky_relu" -> {
                val negativeSlope = (params["negativeSlope"] as? Number)?.toFloat() ?: 0.01f
                listOf(ops.leakyRelu(inputs[0], negativeSlope))
            }
            "clamp" -> {
                val low = params["minVal"] as? Number
                val high = params["maxVal"] as? Number
                // An integer bound a float cannot hold (past 2^24) is compared as an integer:
                // a tensor filled with the bound, then `where`.
                fun inexact(bound: Number?) = bound is Long && bound.toFloat().toLong() != bound
                if (inputs[0].dtype == sk.ainet.lang.types.Int64::class && (inexact(low) || inexact(high))) {
                    var result = inputs[0]
                    fun filled(bound: Long) = ops.addScalar(ops.mulScalar(inputs[0], 0), bound)
                    if (low is Long) filled(low).let { result = ops.where(ops.less(result, it), it, result) }
                    if (high is Long) filled(high).let { result = ops.where(ops.greater(result, it), it, result) }
                    listOf(result)
                } else {
                    listOf(ops.clamp(inputs[0], low?.toFloat() ?: -Float.MAX_VALUE, high?.toFloat() ?: Float.MAX_VALUE))
                }
            }
            "pad2d" -> {
                val padLeft = (params["padLeft"] as? Number)?.toInt() ?: 0
                val padRight = (params["padRight"] as? Number)?.toInt() ?: 0
                val padTop = (params["padTop"] as? Number)?.toInt() ?: 0
                val padBottom = (params["padBottom"] as? Number)?.toInt() ?: 0
                listOf(ops.pad2d(inputs[0], padLeft, padRight, padTop, padBottom))
            }
            "batchNorm", "batchNormalization" -> {
                // Inference-mode batch norm over NC*: y = scale·(x − mean)/√(var + ε) + bias,
                // with the per-channel [C] operands reshaped to (1, C, 1, …) to broadcast.
                require(inputs.size >= 5) {
                    "batchNorm requires 5 inputs (x, scale, bias, mean, variance), got ${inputs.size}"
                }
                val x = inputs[0]
                val epsilon = (params["epsilon"] as? Number)?.toFloat() ?: 1e-5f
                val channels = inputs[1].shape[0]
                val broadcastShape = Shape(IntArray(x.rank) { idx -> if (idx == 1) channels else 1 })
                val scale = ops.reshape(inputs[1], broadcastShape)
                val bias = ops.reshape(inputs[2], broadcastShape)
                val mean = ops.reshape(inputs[3], broadcastShape)
                val variance = ops.reshape(inputs[4], broadcastShape)
                val normalized = ops.divide(
                    ops.subtract(x, mean),
                    ops.sqrt(ops.addScalar(variance, epsilon))
                )
                listOf(ops.add(ops.multiply(normalized, scale), bias))
            }

            // Convolution ops (weight and bias arrive as inputs 1 and 2)
            "conv1d" -> listOf(
                ops.conv1d(
                    input = inputs[0],
                    weight = inputs[1],
                    bias = inputs.getOrNull(2),
                    stride = (params["stride"] as? Number)?.toInt() ?: 1,
                    padding = (params["padding"] as? Number)?.toInt() ?: 0,
                    dilation = (params["dilation"] as? Number)?.toInt() ?: 1,
                    groups = (params["groups"] as? Number)?.toInt() ?: 1,
                )
            )
            "conv2d" -> {
                // Conv2dOperation carries ONNX-style list parameters; pads are symmetric
                // ([hb, wb, he, we] with begins == ends, enforced at import).
                fun intList(key: String): List<Int>? =
                    (params[key] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                val strides = intList("strides")
                val pads = intList("pads")
                val dilations = intList("dilations")
                listOf(
                    ops.conv2d(
                        input = inputs[0],
                        weight = inputs[1],
                        bias = inputs.getOrNull(2),
                        stride = (strides?.getOrNull(0) ?: 1) to (strides?.getOrNull(1) ?: 1),
                        padding = (pads?.getOrNull(0) ?: 0) to (pads?.getOrNull(1) ?: 0),
                        dilation = (dilations?.getOrNull(0) ?: 1) to (dilations?.getOrNull(1) ?: 1),
                        groups = (params["groups"] as? Number)?.toInt() ?: 1,
                    )
                )
            }
            "convTranspose1d" -> listOf(
                ops.convTranspose1d(
                    input = inputs[0],
                    weight = inputs[1],
                    bias = inputs.getOrNull(2),
                    stride = (params["stride"] as? Number)?.toInt() ?: 1,
                    padding = (params["padding"] as? Number)?.toInt() ?: 0,
                    outputPadding = (params["outputPadding"] as? Number)?.toInt() ?: 0,
                    dilation = (params["dilation"] as? Number)?.toInt() ?: 1,
                    groups = (params["groups"] as? Number)?.toInt() ?: 1,
                )
            )
            "convTranspose2d" -> listOf(
                ops.convTranspose2d(
                    input = inputs[0],
                    weight = inputs[1],
                    bias = inputs.getOrNull(2),
                    stride = params.intPair("stride", 1 to 1),
                    padding = params.intPair("padding", 0 to 0),
                    outputPadding = params.intPair("outputPadding", 0 to 0),
                    dilation = params.intPair("dilation", 1 to 1),
                    groups = (params["groups"] as? Number)?.toInt() ?: 1,
                )
            )

            // Binary math ops
            "add" -> listOf(ops.add(inputs[0], inputs[1]))
            "subtract" -> listOf(ops.subtract(inputs[0], inputs[1]))
            "multiply" -> listOf(ops.multiply(inputs[0], inputs[1]))
            "divide" -> listOf(ops.divide(inputs[0], inputs[1]))
            "rdiv" -> {
                // rdiv(a, b) = b / a
                if (inputs.size >= 2) listOf(ops.divide(inputs[1], inputs[0]))
                else listOf(ops.divide(inputs[0], inputs[0])) // fallback: x/x = 1
            }
            "pow" -> listOf(ops.pow(inputs[0], inputs[1]))
            "remainder" -> listOf(ops.remainder(inputs[0], inputs[1]))
            "fmod" -> listOf(ops.fmod(inputs[0], inputs[1]))
            "powScalar" -> {
                val exponent = (params["exponent"] as? Number)
                    ?: error("powScalar requires 'exponent' parameter")
                listOf(ops.powScalar(inputs[0], exponent))
            }

            // Scalar ops (unary with scalar parameter)
            "addScalar", "scalar_add" -> {
                val scalar = (params["scalar"] as? Number)?.toFloat() ?: 0f
                listOf(ops.addScalar(inputs[0], scalar))
            }

            // Linear algebra
            "matmul", "linear", "gemm" -> {
                val transposeA = params["transposeA"] as? Boolean ?: false
                val transposeB = params["transposeB"] as? Boolean ?: false
                val a = if (transposeA) ops.transpose(inputs[0]) else inputs[0]
                val b = if (transposeB) ops.transpose(inputs[1]) else inputs[1]
                listOf(ops.matmul(a, b))
            }
            "onnxGemm" -> {
                // ONNX Gemm: Y = alpha * A' * B' + beta * C, C unidirectionally broadcast.
                val a = if (params["transA"] == true) ops.transpose(inputs[0]) else inputs[0]
                val b = if (params["transB"] == true) ops.transpose(inputs[1]) else inputs[1]
                val alpha = (params["alpha"] as? Number)?.toFloat() ?: 1f
                val beta = (params["beta"] as? Number)?.toFloat() ?: 1f
                var y = ops.matmul(a, b)
                if (alpha != 1f) y = ops.mulScalar(y, alpha)
                val c = inputs.getOrNull(2)
                if (c != null && beta != 0f) {
                    var bias = if (beta != 1f) ops.mulScalar(c, beta) else c
                    // Broadcast a rank-1 C of length N over the rows of [M, N].
                    if (bias.rank == 1) bias = ops.reshape(bias, Shape(1, bias.shape[0]))
                    y = ops.add(y, bias)
                }
                listOf(y)
            }

            // Shape ops
            "transpose", "transpose2d" -> {
                // An imported transpose names its axes ("perm"), or says that all of them are
                // reversed; without either it is SKaiNET's own swap of the last two.
                val perm = (params["perm"] as? List<*>)?.map { (it as Number).toInt() }
                listOf(
                    when {
                        perm != null -> ops.permute(inputs[0], perm.toIntArray())
                        params["reverseAxes"] == true ->
                            ops.permute(inputs[0], IntArray(inputs[0].rank) { inputs[0].rank - 1 - it })
                        else -> ops.transpose(inputs[0])
                    }
                )
            }
            "permute" -> {
                // The trace records axes as a List<Int> (axes.toList()) — same
                // convention permuteBackward parses. Replaying permute as a
                // plain last-two-dims transpose is only correct for rank-2;
                // e.g. attention's heads/sequence swap [1, 0, 2] on rank-3
                // silently produced the wrong layout.
                val axes = when (val a = params["axes"]) {
                    is IntArray -> a
                    is List<*> -> IntArray(a.size) { (a[it] as Number).toInt() }
                    else -> null
                }
                if (axes != null && axes.size == inputs[0].rank) {
                    listOf(ops.permute(inputs[0], axes))
                } else {
                    // No usable axes recorded (older traces) — legacy behavior.
                    listOf(ops.transpose(inputs[0]))
                }
            }
            "reshape", "view" -> {
                // Shape can come from different parameter keys depending on trace source
                val targetShape = (params["shape"] as? List<Int>)
                    ?: (params["newShape"] as? Shape)?.dimensions?.toList()
                    ?: (params["newShape"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                    ?: (params["outputShape"] as? List<Int>)
                    ?: (params["outputShapes"] as? List<*>)?.firstOrNull()?.let { it as? List<Int> }
                    ?: error("reshape requires 'shape' or 'newShape' parameter, got keys: ${params.keys}")
                // ONNX semantics: 0 copies the input dim at that position, one -1 is inferred.
                val inDims = inputs[0].shape.dimensions
                val resolved = targetShape.mapIndexed { i, d -> if (d == 0) inDims[i] else d }
                val known = resolved.filter { it != -1 }.fold(1) { a, b -> a * b }
                val total = inDims.fold(1) { a, b -> a * b }
                val finalShape = resolved.map { if (it == -1) total / known else it }
                listOf(ops.reshape(inputs[0], Shape(finalShape.toIntArray())))
            }
            "concat", "concatenate", "cat" -> {
                // Traces record "dim"; the ONNX importer records "axis" (possibly negative).
                val raw = (params["dim"] as? Number)?.toInt()
                    ?: (params["axis"] as? Number)?.toInt()
                    ?: 0
                val dim = if (raw < 0) raw + inputs[0].rank else raw
                listOf(ops.concat(inputs, dim))
            }
            "split", "chunk" -> {
                val rawDim = (params["dim"] as? Number)?.toInt()
                    ?: (params["axis"] as? Number)?.toInt()
                    ?: 0
                val dim = if (rawDim < 0) rawDim + inputs[0].rank else rawDim
                val sizes = (params["split"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                when {
                    // ONNX per-output sizes: equal sizes map to split, unequal to narrows.
                    !sizes.isNullOrEmpty() -> {
                        if (sizes.all { it == sizes[0] } && sizes[0] * sizes.size == inputs[0].shape[dim]) {
                            ops.split(inputs[0], sizes[0], dim)
                        } else {
                            var start = 0
                            sizes.map { length ->
                                val part = ops.narrow(inputs[0], dim, start, length)
                                start += length
                                part
                            }
                        }
                    }
                    else -> {
                        // ONNX without sizes: as many parts as the node has outputs, equal in
                        // size; when the axis does not divide, the last part is the smaller one.
                        val parts = (params["numOutputs"] as? Number)?.toInt()
                        val splitSize = (params["splitSize"] as? Number)?.toInt()
                            ?: (params["split_size"] as? Number)?.toInt()
                            ?: parts?.let { (inputs[0].shape[dim] + it - 1) / it }
                            ?: error("split requires 'splitSize', 'split' or 'numOutputs' parameter")
                        ops.split(inputs[0], splitSize, dim)
                    }
                }
            }
            "slice" -> {
                // ONNX Slice with import-time starts/ends/axes/steps: a narrow per axis, then every
                // step-th element of it (steps of 1 or more).
                fun intList(key: String): List<Int>? =
                    (params[key] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                val starts = intList("starts") ?: error("slice requires 'starts' parameter")
                val ends = intList("ends") ?: error("slice requires 'ends' parameter")
                val axes = intList("axes") ?: starts.indices.toList()
                val steps = intList("steps")
                require(steps == null || steps.all { it >= 1 }) {
                    "slice supports steps of 1 or more, got $steps"
                }
                var result = inputs[0]
                axes.forEachIndexed { idx, axisRaw ->
                    val axis = if (axisRaw < 0) axisRaw + result.rank else axisRaw
                    val dimSize = result.shape[axis]
                    val start = (starts[idx].let { if (it < 0) it + dimSize else it })
                        .coerceIn(0, dimSize)
                    val end = (ends[idx].let { if (it < 0) it + dimSize else it })
                        .coerceIn(0, dimSize)
                    val length = (end - start).coerceAtLeast(0)
                    result = ops.narrow(result, axis, start, length)
                    val step = steps?.getOrNull(idx) ?: 1
                    if (step > 1 && length > 1) {
                        // Windows of one element, `step` apart, are every step-th element; the
                        // axis of size 1 that unfold appends for the window goes again.
                        val windows = ops.unfold(result, axis, 1, step)
                        result = ops.reshape(windows, Shape(windows.shape.dimensions.copyOf(result.rank)))
                    }
                }
                listOf(result)
            }
            "squeeze" -> {
                val dim = (params["dim"] as? Number)?.toInt()
                listOf(ops.squeeze(inputs[0], dim))
            }
            "unsqueeze" -> {
                val dim = (params["dim"] as? Number)?.toInt() ?: 0
                listOf(ops.unsqueeze(inputs[0], dim))
            }
            "narrow" -> {
                val dim = (params["dim"] as? Number)?.toInt() ?: 0
                val start = (params["start"] as? Number)?.toInt() ?: 0
                val length = (params["length"] as? Number)?.toInt() ?: 1
                listOf(ops.narrow(inputs[0], dim, start, length))
            }
            "onnxGatherConst" -> {
                // Gather with a constant scalar index: narrow, then drop the axis unless the
                // index tensor had rank 1 (ONNX keeps a size-1 axis then).
                val axisRaw = (params["axis"] as? Number)?.toInt() ?: 0
                val axis = if (axisRaw < 0) axisRaw + inputs[0].rank else axisRaw
                val indexRaw = (params["index"] as? Number)?.toInt() ?: 0
                val index = if (indexRaw < 0) indexRaw + inputs[0].shape[axis] else indexRaw
                val narrowed = ops.narrow(inputs[0], axis, index, 1)
                listOf(if (params["keepAxis"] == true) narrowed else ops.squeeze(narrowed, axis))
            }
            "onnxUnsqueeze" -> {
                val axes = (params["axes"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                    ?: error("onnxUnsqueeze requires 'axes'")
                var result = inputs[0]
                for (a in axes.sorted()) {
                    val pos = if (a < 0) a + result.rank + 1 else a
                    result = ops.unsqueeze(result, pos)
                }
                listOf(result)
            }
            "onnxSqueeze" -> {
                val axes = (params["axes"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                var result = inputs[0]
                if (axes == null) {
                    result = ops.squeeze(result, null)
                } else {
                    val norm = axes.map { if (it < 0) it + result.rank else it }.sortedDescending()
                    for (a in norm) result = ops.squeeze(result, a)
                }
                listOf(result)
            }
            "onnxReflectPadLast" -> {
                // Reflect padding on the last axis, edge sample excluded: left pad of p is
                // x[.., p], …, x[.., 1]; right pad of q is x[.., L-2], …, x[.., L-1-q].
                val left = (params["left"] as? Number)?.toInt() ?: 0
                val right = (params["right"] as? Number)?.toInt() ?: 0
                val x = inputs[0]
                val dim = x.rank - 1
                val len = x.shape[dim]
                require(left < len && right < len) {
                    "reflect pad ($left, $right) must be smaller than the padded axis ($len)"
                }
                val parts = buildList {
                    for (i in left downTo 1) add(ops.narrow(x, dim, i, 1))
                    add(x)
                    for (i in 1..right) add(ops.narrow(x, dim, len - 1 - i, 1))
                }
                listOf(if (parts.size == 1) x else ops.concat(parts, dim))
            }

            // Reduction ops
            "mean" -> {
                val dim = params["dim"] as? Int ?: -1
                listOf(ops.mean(inputs[0], dim))
            }
            "sum" -> {
                val dim = params["dim"] as? Int ?: -1
                listOf(ops.sum(inputs[0], dim))
            }
            // No dim is the product of every element.
            "prod" -> listOf(ops.prod(inputs[0], params["dim"] as? Int))
            "cumSum" -> listOf(ops.cumSum(inputs[0], (params["dim"] as Number).toInt()))
            // The positions are Int64 whatever was searched.
            "argMax" -> listOf(ops.argMax(inputs[0], params["dim"] as? Int ?: -1) as Tensor<T, V>)
            "argMin" -> listOf(ops.argMin(inputs[0], params["dim"] as? Int ?: -1) as Tensor<T, V>)
            "softmax" -> {
                val dim = params["dim"] as? Int ?: -1
                listOf(ops.softmax(inputs[0], dim))
            }

            // ── Operators of imported ONNX models ───────────────────────────────────────
            "abs" -> listOf(ops.abs(inputs[0]))
            "logSoftmax" -> listOf(ops.logSoftmax(inputs[0], (params["dim"] as? Number)?.toInt() ?: -1))
            "onnxReciprocal" -> listOf(ops.rdivScalar(1.0, inputs[0]))
            // ONNX LayerNormalization: one mean and variance per position of the leading axes,
            // taken over all axes from `axis` on; then an optional scale and bias, broadcast.
            "onnxLayerNorm" -> {
                val x = inputs[0]
                val dims = x.shape.dimensions
                val axis = ((params["axis"] as? Number)?.toInt() ?: -1).let { if (it < 0) it + dims.size else it }
                val epsilon = (params["epsilon"] as? Number)?.toFloat() ?: 1e-5f
                val lead = dims.take(axis)
                val rows = ops.reshape(x, Shape((lead + dims.drop(axis).fold(1) { a, b -> a * b }).toIntArray()))
                val column = Shape((lead + 1).toIntArray())
                val centered = ops.subtract(rows, ops.reshape(ops.mean(rows, lead.size), column))
                val variance = ops.reshape(ops.mean(ops.multiply(centered, centered), lead.size), column)
                var y = ops.reshape(ops.divide(centered, ops.sqrt(ops.addScalar(variance, epsilon))), x.shape)
                inputs.getOrNull(1)?.let { y = ops.multiply(y, it) }
                inputs.getOrNull(2)?.let { y = ops.add(y, it) }
                listOf(y)
            }
            // ONNX InstanceNormalization: one mean and variance per sample and channel, taken
            // over the spatial axes; scale and bias hold one value per channel.
            "onnxInstanceNorm" -> {
                val x = inputs[0]
                val dims = x.shape.dimensions
                require(dims.size >= 3) { "onnxInstanceNorm: the input needs a batch, a channel and a spatial axis, got ${dims.toList()}" }
                val epsilon = (params["epsilon"] as? Number)?.toFloat() ?: 1e-5f
                val lead = dims.take(2)
                val rows = ops.reshape(x, Shape((lead + dims.drop(2).fold(1) { a, b -> a * b }).toIntArray()))
                val column = Shape((lead + 1).toIntArray())
                val centered = ops.subtract(rows, ops.reshape(ops.mean(rows, 2), column))
                val variance = ops.reshape(ops.mean(ops.multiply(centered, centered), 2), column)
                val perChannel = Shape(*IntArray(dims.size) { if (it == 1) dims[1] else 1 })
                var y = ops.reshape(ops.divide(centered, ops.sqrt(ops.addScalar(variance, epsilon))), x.shape)
                y = ops.multiply(y, ops.reshape(inputs[1], perChannel))
                y = ops.add(y, ops.reshape(inputs[2], perChannel))
                listOf(y)
            }
            "sin" -> listOf(ops.sin(inputs[0]))
            "cos" -> listOf(ops.cos(inputs[0]))
            "sign" -> listOf(ops.sign(inputs[0]))
            "floor" -> listOf(ops.floor(inputs[0]))
            "ceil" -> listOf(ops.ceil(inputs[0]))
            "round" -> listOf(ops.round(inputs[0]))
            "onnxArgMax", "onnxArgMin" -> {
                val dims = inputs[0].shape.dimensions.toList()
                val axis = ((params["axis"] as? Number)?.toInt() ?: 0).let { if (it < 0) it + dims.size else it }
                val keepDims = params["keepDims"] as? Boolean ?: true
                val outDims = dims.mapIndexedNotNull { i, d -> if (i != axis) d else if (keepDims) 1 else null }
                // ONNX gives the indices as INT64, and so does the backend for every input type.
                val positions = if (opName == "onnxArgMin") ops.argMin(inputs[0], axis) else ops.argMax(inputs[0], axis)
                val indices = ops.reshape(positions, Shape(*outDims.toIntArray()))
                listOf(indices as Tensor<T, V>)
            }
            // Expand and Tile repeat the data by joining copies of it along an axis.
            "onnxExpand" -> {
                val target = (params["shape"] as List<*>).map { (it as Number).toInt() }
                val dims = inputs[0].shape.dimensions.toList()
                val rank = maxOf(target.size, dims.size)
                val from = List(rank - dims.size) { 1 } + dims
                val to = List(rank - target.size) { 1 } + target
                var result = ops.reshape(inputs[0], Shape(*from.toIntArray()))
                for (axis in 0 until rank) {
                    require(from[axis] == to[axis] || from[axis] == 1 || to[axis] == 1) {
                        "onnxExpand: the shape $dims does not broadcast with $target"
                    }
                    if (from[axis] == 1 && to[axis] > 1) result = ops.concat(List(to[axis]) { result }, axis)
                }
                listOf(result)
            }
            "onnxTile" -> {
                val repeats = (params["repeats"] as List<*>).map { (it as Number).toInt() }
                require(repeats.size == inputs[0].rank) { "onnxTile: ${repeats.size} repeats for a rank of ${inputs[0].rank}" }
                var result = inputs[0]
                repeats.forEachIndexed { axis, count -> if (count > 1) result = ops.concat(List(count) { result }, axis) }
                listOf(result)
            }
            "log" -> listOf(ops.log(inputs[0]))
            "elu" -> listOf(ops.elu(inputs[0], (params["alpha"] as? Number)?.toFloat() ?: 1f))
            // 0 - x, not x * -1: a zero stays +0.
            "onnxNeg" -> listOf(ops.rsubScalar(0.0, inputs[0]))
            // HardSigmoid: clamp(alpha * x + beta, 0, 1). HardSwish: x * HardSigmoid(x; 1/6, 0.5).
            "onnxHardSigmoid", "onnxHardSwish" -> {
                val alpha = if (opName == "onnxHardSwish") 1f / 6f else (params["alpha"] as? Number)?.toFloat() ?: 0.2f
                val beta = if (opName == "onnxHardSwish") 0.5f else (params["beta"] as? Number)?.toFloat() ?: 0.5f
                val gate = ops.clamp(ops.addScalar(ops.mulScalar(inputs[0], alpha), beta), 0f, 1f)
                listOf(if (opName == "onnxHardSwish") ops.multiply(inputs[0], gate) else gate)
            }
            // PRelu: x where x >= 0, slope * x elsewhere; min(x, 0) is -relu(-x).
            "onnxPRelu" -> {
                require(inputs.size == 2) { "onnxPRelu requires the input and the slope, got ${inputs.size} inputs" }
                val negativePart = ops.rsubScalar(0.0, ops.relu(ops.rsubScalar(0.0, inputs[0])))
                listOf(ops.add(ops.relu(inputs[0]), ops.multiply(negativePart, inputs[1])))
            }
            // Element-wise over any number of inputs: max(a, b) = a + relu(b - a),
            // min(a, b) = a - relu(a - b).
            "onnxMax" -> listOf(inputs.reduce { a, b -> larger(a, b) })
            "onnxMin" -> listOf(inputs.reduce { a, b -> smaller(a, b) })
            "onnxSum" -> listOf(inputs.reduce { a, b -> ops.add(a, b) })
            "maxPool2d", "avgPool2d" -> {
                fun pair(key: String, default: Pair<Int, Int>?): Pair<Int, Int> =
                    (params[key] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                        ?.takeIf { it.size == 2 }?.let { it[0] to it[1] }
                        ?: default ?: error("$opName requires '$key' with two entries")
                val kernel = pair("kernelShape", null)
                val stride = pair("strides", kernel)
                val padding = pair("pads", 0 to 0)
                listOf(
                    if (opName == "maxPool2d") {
                        ops.maxPool2d(inputs[0], kernel, stride, padding)
                    } else {
                        ops.avgPool2d(inputs[0], kernel, stride, padding, params["countIncludePad"] as? Boolean ?: true)
                    }
                )
            }
            "onnxGlobalAvgPool", "onnxGlobalMaxPool" -> {
                require(inputs[0].rank == 4) { "$opName requires a 4D input (NCHW), got rank ${inputs[0].rank}" }
                // Global pooling is pooling with a window of the whole map.
                val window = inputs[0].shape.dimensions.let { it[2] to it[3] }
                listOf(
                    if (opName == "onnxGlobalAvgPool") ops.avgPool2d(inputs[0], kernelSize = window, stride = window)
                    else ops.maxPool2d(inputs[0], kernelSize = window, stride = window)
                )
            }
            "upsample2d" -> {
                val scale = (params["scale"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                    ?.takeIf { it.size == 2 } ?: error("upsample2d requires 'scale' with two entries")
                listOf(ops.upsample2d(inputs[0], scale[0] to scale[1]))
            }
            "resizeNearest" -> {
                // A nearest-neighbour resize to a given size: the rows, then the columns, that
                // the importer worked out for each output position.
                fun positions(key: String): Tensor<DType, *> {
                    val at = (params[key] as? List<*>)?.mapNotNull { (it as? Number)?.toLong() }
                        ?: error("resizeNearest requires '$key'")
                    val data = DenseTensorDataFactory().fromLongArray<Int64, Long>(Shape(at.size), Int64::class, at.toLongArray())
                    @Suppress("UNCHECKED_CAST")
                    return DataTensor(data, Int64::class) as Tensor<DType, *>
                }
                val rows = (params["rows"] as? List<*>)?.size
                val identityRows = (params["rows"] as? List<*>)?.withIndex()?.all { (i, v) -> (v as? Number)?.toInt() == i } == true &&
                    rows == inputs[0].shape[2]
                val byRows = if (identityRows) inputs[0] else ops.indexSelect(inputs[0], positions("rows"), 2)
                listOf(ops.indexSelect(byRows, positions("columns"), 3))
            }
            "onnxFlatten" -> {
                val dims = inputs[0].shape.dimensions
                val axis = (params["axis"] as? Number)?.toInt() ?: 1
                val split = if (axis < 0) axis + dims.size else axis
                require(split in 0..dims.size) { "onnxFlatten: axis $axis is outside a rank of ${dims.size}" }
                val rows = dims.take(split).fold(1) { a, b -> a * b }
                val columns = dims.drop(split).fold(1) { a, b -> a * b }
                listOf(ops.reshape(inputs[0], Shape(rows, columns)))
            }
            // ONNX ReduceMean / ReduceSum: one reduction per axis, the highest axis first so the
            // lower ones keep their position; keepDims puts each reduced axis back as 1.
            "onnxReduce" -> {
                val dims = inputs[0].shape.dimensions
                val axes = (params["axes"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
                    ?.map { if (it < 0) it + dims.size else it }?.distinct()
                    ?: dims.indices.toList()
                require(axes.all { it in dims.indices }) { "onnxReduce: axes $axes are outside a rank of ${dims.size}" }
                val kind = params["kind"]
                var result = inputs[0]
                for (axis in axes.sortedDescending()) {
                    result = when (kind) {
                        "mean" -> ops.mean(result, axis)
                        "sum" -> ops.sum(result, axis)
                        "prod" -> ops.prod(result, axis)
                        // The core has no maximum over an axis: the slices of the axis are
                        // compared two at a time, max(a, b) = a + relu(b - a).
                        "max", "min" -> (0 until result.shape[axis]).map { ops.narrow(result, axis, it, 1) }
                            .reduce { a, b -> if (kind == "max") larger(a, b) else smaller(a, b) }
                        else -> error("onnxReduce: unknown kind '$kind'")
                    }
                }
                val keepDims = params["keepDims"] as? Boolean ?: true
                val outDims = dims.toList().mapIndexedNotNull { idx, dim ->
                    if (idx !in axes) dim else if (keepDims) 1 else null
                }
                listOf(ops.reshape(result, Shape(*outDims.toIntArray())))
            }

            // ONNX LSTM (forward, layout 0, default activations): gate order i, o, f, c in
            // W [1, 4H, in] / R [1, 4H, H], B [1, 8H] = Wb ++ Rb, X [seq, batch, in] →
            // Y [seq, 1, batch, H], Y_h and Y_c [1, batch, H]. Optional inputs arrive
            // compacted (empty ONNX names are not wired), so presence flags are parameters.
            "onnxLstm" -> {
                val h = (params["hiddenSize"] as? Number)?.toInt()
                    ?: error("onnxLstm requires 'hiddenSize'")
                val x = inputs[0]
                var next = 3
                val wT = ops.transpose(ops.squeeze(inputs[1], 0))
                val rT = ops.transpose(ops.squeeze(inputs[2], 0))
                val bias = if (params["hasBias"] == true) {
                    val flat = ops.squeeze(inputs[next++], 0)
                    val wb = ops.narrow(flat, 0, 0, 4 * h)
                    val rb = ops.narrow(flat, 0, 4 * h, 4 * h)
                    ops.reshape(ops.add(wb, rb), Shape(1, 4 * h))
                } else {
                    null
                }
                val initH = if (params["hasInitialH"] == true) ops.squeeze(inputs[next++], 0) else null
                val initC = if (params["hasInitialC"] == true) ops.squeeze(inputs[next], 0) else null

                val seq = x.shape[0]
                var hCur = initH
                var cCur = initC
                val ySlices = mutableListOf<Tensor<T, V>>()
                for (t in 0 until seq) {
                    val xt = ops.squeeze(ops.narrow(x, 0, t, 1), 0)
                    var gates = ops.matmul(xt, wT)
                    if (hCur == null || cCur == null) {
                        // ONNX default initial state: zeros [batch, H].
                        val zeros = ops.mulScalar(ops.narrow(gates, 1, 0, h), 0f)
                        hCur = hCur ?: zeros
                        cCur = cCur ?: zeros
                    }
                    gates = ops.add(gates, ops.matmul(hCur, rT))
                    if (bias != null) gates = ops.add(gates, bias)
                    val i = ops.sigmoid(ops.narrow(gates, 1, 0, h))
                    val o = ops.sigmoid(ops.narrow(gates, 1, h, h))
                    val f = ops.sigmoid(ops.narrow(gates, 1, 2 * h, h))
                    val g = ops.tanh(ops.narrow(gates, 1, 3 * h, h))
                    val c = ops.add(ops.multiply(f, cCur), ops.multiply(i, g))
                    val hNew = ops.multiply(o, ops.tanh(c))
                    hCur = hNew
                    cCur = c
                    ySlices += ops.unsqueeze(ops.unsqueeze(hNew, 0), 0)
                }
                val y = if (ySlices.size == 1) ySlices[0] else ops.concat(ySlices, 0)
                listOf(y, ops.unsqueeze(hCur!!, 0), ops.unsqueeze(cCur!!, 0))
            }

            // ONNX GRU (forward, layout 0, default activations): gate order z, r, h in
            // W [1, 3H, in] / R [1, 3H, H], B [1, 6H] = Wb ++ Rb, X [seq, batch, in] →
            // Y [seq, 1, batch, H] and Y_h [1, batch, H]. With `linearBeforeReset` the reset gate
            // multiplies the recurrent part of the candidate after its matrix product and bias
            // (the form PyTorch exports); without it, the hidden state before the product.
            "onnxGru" -> {
                val h = (params["hiddenSize"] as? Number)?.toInt()
                    ?: error("onnxGru requires 'hiddenSize'")
                val linearBeforeReset = params["linearBeforeReset"] == true
                val x = inputs[0]
                var next = 3
                val wT = ops.transpose(ops.squeeze(inputs[1], 0))
                val rT = ops.transpose(ops.squeeze(inputs[2], 0))
                var wb: Tensor<T, V>? = null
                var rb: Tensor<T, V>? = null
                if (params["hasBias"] == true) {
                    val flat = ops.squeeze(inputs[next++], 0)
                    wb = ops.reshape(ops.narrow(flat, 0, 0, 3 * h), Shape(1, 3 * h))
                    rb = ops.reshape(ops.narrow(flat, 0, 3 * h, 3 * h), Shape(1, 3 * h))
                }
                var hCur = if (params["hasInitialH"] == true) ops.squeeze(inputs[next], 0) else null

                val ySlices = mutableListOf<Tensor<T, V>>()
                for (t in 0 until x.shape[0]) {
                    val xt = ops.squeeze(ops.narrow(x, 0, t, 1), 0)
                    var fromInput = ops.matmul(xt, wT)
                    // ONNX default initial state: zeros [batch, H].
                    val hPrev = hCur ?: ops.mulScalar(ops.narrow(fromInput, 1, 0, h), 0f)
                    if (wb != null) fromInput = ops.add(fromInput, wb)
                    var fromState = ops.matmul(hPrev, rT)
                    if (rb != null) fromState = ops.add(fromState, rb)
                    val z = ops.sigmoid(ops.add(ops.narrow(fromInput, 1, 0, h), ops.narrow(fromState, 1, 0, h)))
                    val r = ops.sigmoid(ops.add(ops.narrow(fromInput, 1, h, h), ops.narrow(fromState, 1, h, h)))
                    val recurrent = if (linearBeforeReset) {
                        ops.multiply(r, ops.narrow(fromState, 1, 2 * h, h))
                    } else {
                        var product = ops.matmul(ops.multiply(r, hPrev), ops.narrow(rT, 1, 2 * h, h))
                        if (rb != null) product = ops.add(product, ops.narrow(rb, 1, 2 * h, h))
                        product
                    }
                    val candidate = ops.tanh(ops.add(ops.narrow(fromInput, 1, 2 * h, h), recurrent))
                    // (1 - z) * candidate + z * hPrev
                    val hNew = ops.add(candidate, ops.multiply(z, ops.subtract(hPrev, candidate)))
                    hCur = hNew
                    ySlices += ops.unsqueeze(ops.unsqueeze(hNew, 0), 0)
                }
                val y = if (ySlices.size == 1) ySlices[0] else ops.concat(ySlices, 0)
                listOf(y, ops.unsqueeze(hCur!!, 0))
            }

            // Attention
            "scaled_dot_product_attention", "scaledDotProductAttention", "sdpa" -> {
                val causal = params["causal"] as? Boolean ?: false
                val scale = params["scale"] as? Float
                // #1343: `keyLengths` is the last operand when `maskKind` says so, the dense mask operand 3.
                val layout = sk.ainet.lang.tensor.ops.ScaledDotProductAttentionOperation.operandLayout(inputs.size, params)
                @Suppress("UNCHECKED_CAST")
                val lengths = layout.lengthsIndex?.let { inputs[it] as Tensor<DType, *> }
                listOf(ops.scaledDotProductAttention(
                    query = inputs[0],
                    key = inputs[1],
                    value = inputs[2],
                    mask = layout.maskIndex?.let { inputs[it] },
                    scale = scale ?: 0f,
                    causal = causal,
                    keyLengths = lengths,
                    window = params["window"] as? Int ?: 0,
                    rightContext = params["rightContext"] as? Int ?: 0,
                ))
            }

            // Embedding
            "gather", "index_select" -> {
                val dim = params["dim"] as? Int ?: 0
                @Suppress("UNCHECKED_CAST")
                val indices = inputs[1] as Tensor<DType, *>
                if (dim == 0 && inputs[0].rank == 1) {
                    // A list of values: each is a row of one column, and the result has the
                    // shape of the indices.
                    val rows = ops.gather(ops.reshape(inputs[0], Shape(inputs[0].shape[0], 1)), indices, 0)
                    listOf(ops.reshape(rows, indices.shape))
                } else {
                    listOf(ops.gather(inputs[0], indices, dim))
                }
            }

            // One element, or one slice, for every index. The core operations take positions
            // from 0; `fromTheEnd` (ONNX) says that a negative one counts from the end of its axis.
            "gatherElements" -> {
                val rank = inputs[0].rank
                val dim = ((params["dim"] as? Number)?.toInt() ?: 0).let { if (it < 0) it + rank else it }
                val indices = if (params["fromTheEnd"] == true) fromTheEnd(inputs[1], inputs[0].shape[dim]) else inputs[1]
                @Suppress("UNCHECKED_CAST")
                listOf(ops.gatherElements(inputs[0], indices as Tensor<DType, *>, dim))
            }
            "gatherNd" -> {
                val batchDims = (params["batchDims"] as? Number)?.toInt() ?: 0
                val indices = if (params["fromTheEnd"] == true) rowsFromTheEnd(inputs[1], inputs[0], batchDims) else inputs[1]
                @Suppress("UNCHECKED_CAST")
                listOf(ops.gatherNd(inputs[0], indices as Tensor<DType, *>, batchDims))
            }
            "scatterNd" -> {
                val indices = if (params["fromTheEnd"] == true) rowsFromTheEnd(inputs[1], inputs[0], 0) else inputs[1]
                // A recorded or imported node names the reduction; one built with `dag { }` holds it.
                val reduction = when (val given = params["reduction"]) {
                    is sk.ainet.lang.tensor.ops.ScatterReduction -> given
                    is String -> sk.ainet.lang.tensor.ops.ScatterReduction.valueOf(given)
                    else -> sk.ainet.lang.tensor.ops.ScatterReduction.NONE
                }
                @Suppress("UNCHECKED_CAST")
                listOf(ops.scatterNd(inputs[0], indices as Tensor<DType, *>, inputs[2], reduction))
            }
            "roiAlign" -> {
                // A recorded or imported node names the mode; one built with `dag { }` holds it.
                val mode = when (val given = params["mode"]) {
                    is sk.ainet.lang.tensor.ops.RoiAlignMode -> given
                    is String -> sk.ainet.lang.tensor.ops.RoiAlignMode.valueOf(given)
                    else -> sk.ainet.lang.tensor.ops.RoiAlignMode.AVERAGE
                }
                @Suppress("UNCHECKED_CAST")
                listOf(
                    ops.roiAlign(
                        inputs[0], inputs[1], inputs[2] as Tensor<DType, *>,
                        (params["outputHeight"] as? Number)?.toInt() ?: 1,
                        (params["outputWidth"] as? Number)?.toInt() ?: 1,
                        (params["samplingRatio"] as? Number)?.toInt() ?: 0,
                        (params["spatialScale"] as? Number)?.toFloat() ?: 1f,
                        params["aligned"] as? Boolean ?: true,
                        mode,
                    )
                )
            }
            // The length of the result depends on the values of the boxes and scores.
            "nonMaxSuppression" -> {
                @Suppress("UNCHECKED_CAST")
                listOf(
                    ops.nonMaxSuppression(
                        inputs[0], inputs[1],
                        (params["maxOutputBoxesPerClass"] as? Number)?.toInt() ?: 0,
                        (params["iouThreshold"] as? Number)?.toFloat() ?: 0f,
                        (params["scoreThreshold"] as? Number)?.toFloat() ?: Float.NEGATIVE_INFINITY,
                        params["centerPointBox"] as? Boolean ?: false,
                    ) as Tensor<T, V>
                )
            }
            // Two outputs: the values, then their Int64 positions.
            "topK" -> {
                val k = (params["k"] as Number).toInt()
                val dim = (params["dim"] as? Number)?.toInt() ?: -1
                val top = ops.topK(inputs[0], k, dim, params["largest"] as? Boolean ?: true)
                @Suppress("UNCHECKED_CAST")
                listOf(top.values, top.indices as Tensor<T, V>)
            }

            // Comparisons return a Bool tensor, logic takes and returns one, `where` takes one as
            // its first input. A node's inputs share one static type here, hence the casts.
            "greater" -> listOf(ops.greater(inputs[0], inputs[1]) as Tensor<T, V>)
            "greaterEqual" -> listOf(ops.greaterEqual(inputs[0], inputs[1]) as Tensor<T, V>)
            "less" -> listOf(ops.less(inputs[0], inputs[1]) as Tensor<T, V>)
            "lessEqual" -> listOf(ops.lessEqual(inputs[0], inputs[1]) as Tensor<T, V>)
            "equal" -> listOf(ops.equal(inputs[0], inputs[1]) as Tensor<T, V>)
            "notEqual" -> listOf(ops.notEqual(inputs[0], inputs[1]) as Tensor<T, V>)
            "logicalNot" -> listOf(ops.logicalNot(boolInput(node, inputs, 0)) as Tensor<T, V>)
            "logicalAnd" -> listOf(ops.logicalAnd(boolInput(node, inputs, 0), boolInput(node, inputs, 1)) as Tensor<T, V>)
            "logicalOr" -> listOf(ops.logicalOr(boolInput(node, inputs, 0), boolInput(node, inputs, 1)) as Tensor<T, V>)
            "logicalXor" -> listOf(ops.logicalXor(boolInput(node, inputs, 0), boolInput(node, inputs, 1)) as Tensor<T, V>)
            "where" -> listOf(ops.where(boolInput(node, inputs, 0), inputs[1], inputs[2]))

            // Dtype cast. The target is the node's output dtype, which is what tracing
            // records and what the StableHLO converter reads.
            "convert", "cast", "to" -> {
                val targetName = node.outputs.firstOrNull()?.dtype
                    ?: error("cast node '${node.id}' declares no output dtype")
                val target = dtypeNamed(targetName)
                    ?: error("cast node '${node.id}' targets unknown dtype '$targetName'")
                listOf(ops.convert(inputs[0], target) as Tensor<T, V>)
            }

            // Pass-through / identity
            "identity", "input", "weight", "constant", "parameter" -> {
                if (inputs.isNotEmpty()) inputs.toList() else listOf()
            }

            // Fused ops (produced by optimization passes)
            else -> {
                // Check if this is a fused elementwise op that we can decompose
                if (opName.contains("_") && params.containsKey("fused_from")) {
                    // Fused elementwise ops (e.g., multiply_subtract, divide_multiply)
                    // Execute the constituent ops sequentially
                    val fusedOps = (params["fused_from"] as? List<*>)?.map { it.toString() }
                    if (fusedOps != null && fusedOps.size == 2 && inputs.size >= 2) {
                        val intermediate = dispatchSingleOp<T, V>(fusedOps[0], inputs, params)
                        return listOf(dispatchSingleOp<T, V>(fusedOps[1], listOf(intermediate) + inputs.drop(1), params))
                    }
                }
                try {
                    node.operation.execute(inputs)
                } catch (_: UnsupportedOperationException) {
                    error("Unsupported operation '${opName}' in graph executor. " +
                        "Register a FusedOpHandler or implement Operation.execute().")
                }
            }
        }
    }

    /** Input [index] of [node] as a Bool tensor; fails with the node and the type it got instead. */
    @Suppress("UNCHECKED_CAST")
    private fun boolInput(node: GraphNode, inputs: List<Tensor<*, *>>, index: Int): Tensor<Bool, Boolean> {
        val input = inputs[index]
        require(input.dtype == Bool::class) {
            "${node.operationName} node '${node.id}': input $index must be a Bool tensor, got ${input.dtype.simpleName}"
        }
        return input as Tensor<Bool, Boolean>
    }

    /**
     * Dispatch a single named operation (used for decomposing fused ops).
     */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> dispatchSingleOp(
        opName: String,
        inputs: List<Tensor<T, V>>,
        params: Map<String, Any>
    ): Tensor<T, V> {
        return when (opName) {
            "add" -> ops.add(inputs[0], inputs[1])
            "subtract" -> ops.subtract(inputs[0], inputs[1])
            "multiply" -> ops.multiply(inputs[0], inputs[1])
            "divide" -> ops.divide(inputs[0], inputs[1])
            "relu" -> ops.relu(inputs[0])
            "silu" -> ops.silu(inputs[0])
            "sigmoid" -> ops.sigmoid(inputs[0])
            "sqrt" -> ops.sqrt(inputs[0])
            else -> error("Cannot decompose fused op component '$opName'")
        }
    }

    /**
     * The dtype a tensor spec names. Specs carry the short spelling tracing records
     * (`FP16`, `BF16`, `FP32`) or a format's own (`f32`, `float32`), not [DType.name].
     */
    /**
     * Index positions as Int64 with every negative one counted from the end of an axis of
     * [size] elements. A position that is still outside the axis is left for the operation to
     * refuse.
     */
    @Suppress("UNCHECKED_CAST")
    /**
     * Index rows with every negative position counted from the end of its axis: column `j` of
     * the last axis of [rows] counts on axis `first + j` of [data].
     */
    private fun rowsFromTheEnd(rows: Tensor<*, *>, data: Tensor<*, *>, first: Int): Tensor<*, *> {
        val last = rows.rank - 1
        @Suppress("UNCHECKED_CAST")
        val typed = rows as Tensor<DType, Any?>
        val columns = List(rows.shape[last]) { j -> fromTheEnd(ops.narrow(typed, last, j, 1), data.shape[first + j]) }
        return if (columns.size == 1) columns[0] else ops.concat(columns, last)
    }

    private fun fromTheEnd(indices: Tensor<*, *>, size: Int): Tensor<sk.ainet.lang.types.Int64, Long> {
        val positions = (
            if (indices.dtype == sk.ainet.lang.types.Int64::class) indices
            else ops.convert(indices as Tensor<DType, Any?>, sk.ainet.lang.types.Int64)
            ) as Tensor<sk.ainet.lang.types.Int64, Long>
        val negative = ops.less(positions, ops.mulScalar(positions, 0))
        return ops.where(negative, ops.addScalar(positions, size), positions)
    }

    private fun isFloat(tensor: Tensor<*, *>): Boolean = tensor.dtype.let {
        it == sk.ainet.lang.types.FP32::class || it == sk.ainet.lang.types.FP16::class ||
            it == sk.ainet.lang.types.BF16::class || it == sk.ainet.lang.types.FP64::class
    }

    /**
     * The larger of [a] and [b], element by element. Floats: `a + relu(b - a)`. Integers are
     * chosen with a comparison, since `b - a` can pass the end of their range.
     */
    private fun <T : DType, V> larger(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> =
        if (isFloat(a)) ops.add(a, ops.relu(ops.subtract(b, a))) else ops.where(ops.greater(b, a), b, a)

    /** The smaller of [a] and [b], element by element; see [larger]. */
    private fun <T : DType, V> smaller(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> =
        if (isFloat(a)) ops.subtract(a, ops.relu(ops.subtract(a, b))) else ops.where(ops.less(b, a), b, a)

    private fun dtypeNamed(name: String): DType? = when (val upper = name.uppercase()) {
        "FP16", "F16", "FLOAT16" -> sk.ainet.lang.types.FP16
        "BF16", "BFLOAT16" -> sk.ainet.lang.types.BF16
        "FP32", "F32", "FLOAT32" -> sk.ainet.lang.types.FP32
        "FP64", "F64", "FLOAT64" -> sk.ainet.lang.types.FP64
        else -> DType.entries.firstOrNull { it.name.uppercase() == upper }
    }

    private fun isInputNode(node: GraphNode): Boolean =
        node.operationName in INPUT_OPS

    private fun namesInput(node: GraphNode, key: String): Boolean =
        node.id == key || node.outputs.any { it.name == key }

    private fun computeLastUseIndex(): Map<String, Int> {
        val out = mutableMapOf<String, Int>()
        // Walk topo order; for each node, mark the index as the last-use of
        // each of its source nodes.
        for ((idx, node) in topoOrder.withIndex()) {
            val bindings = inputEdgeMap[node.id] ?: continue
            for (binding in bindings) {
                val prev = out[binding.sourceNodeId] ?: -1
                if (idx > prev) out[binding.sourceNodeId] = idx
            }
        }
        // Output nodes and external-input nodes must outlive the loop.
        val keepAlive = topoOrder.size
        for (node in graph.getOutputNodes()) {
            out[node.id] = keepAlive
        }
        for (node in topoOrder) {
            if (isInputNode(node)) out[node.id] = keepAlive
        }
        return out
    }

    private fun buildInputMap(): Map<String, List<InputBinding>> {
        val map = mutableMapOf<String, MutableList<InputBinding>>()
        for (edge in graph.edges) {
            map.getOrPut(edge.destination.id) { mutableListOf() }.add(
                InputBinding(
                    sourceNodeId = edge.source.id,
                    sourceOutputIndex = edge.sourceOutputIndex,
                    destinationInputIndex = edge.destinationInputIndex
                )
            )
        }
        // Sort by destination input index to ensure correct ordering
        for ((_, bindings) in map) {
            bindings.sortBy { it.destinationInputIndex }
        }
        return map
    }

    private data class InputBinding(
        val sourceNodeId: String,
        val sourceOutputIndex: Int,
        val destinationInputIndex: Int
    )

    public companion object {
        // "onnx_initializer" marks imported ONNX initializer nodes: like inputs, their values
        // come from the caller (keyed by node id or tensor name), never from dispatching.
        private val INPUT_OPS = setOf("input", "weight", "parameter", "constant", "onnx_initializer")

        private val fusedOpHandlers = mutableMapOf<String, FusedOpHandler<*, *>>()

        /**
         * Register a handler for a fused operation type.
         *
         * Backends call this to register platform-specific implementations for
         * fused ops produced by optimization passes.
         *
         * @param opName The fused operation name (e.g., "fused_rms_norm")
         * @param handler The handler that executes this fused op
         */
        public fun registerFusedOp(opName: String, handler: FusedOpHandler<*, *>) {
            fusedOpHandlers[opName] = handler
        }
    }
}

/**
 * Reads a per-axis Int pair recorded either as a `Pair` (direct op parameters), a two-element
 * list (KSP traces and the ONNX importer), or a single number applied to both axes.
 */
private fun Map<String, Any>.intPair(key: String, default: Pair<Int, Int>): Pair<Int, Int> =
    when (val value = this[key]) {
        is Pair<*, *> -> ((value.first as? Number)?.toInt() ?: default.first) to
            ((value.second as? Number)?.toInt() ?: default.second)
        is List<*> -> if (value.size == 2 && value.all { it is Number }) {
            (value[0] as Number).toInt() to (value[1] as Number).toInt()
        } else {
            default
        }
        is Number -> value.toInt() to value.toInt()
        else -> default
    }

/**
 * Handler for executing a fused operation.
 *
 * Backends implement this to provide platform-specific kernels for fused ops.
 * For example, a Metal backend would register handlers for `fused_rms_norm` and
 * `fused_swiglu_ffn` that dispatch to Metal Performance Shaders.
 */
public fun interface FusedOpHandler<T : DType, V> {
    /**
     * Execute the fused operation.
     *
     * @param ops The tensor operations backend
     * @param inputs Input tensors
     * @param params Parameters from the fused graph node (includes `fused_from` list)
     * @return Output tensors
     */
    public fun execute(
        ops: TensorOps,
        inputs: List<Tensor<T, V>>,
        params: Map<String, Any>
    ): List<Tensor<T, V>>
}
