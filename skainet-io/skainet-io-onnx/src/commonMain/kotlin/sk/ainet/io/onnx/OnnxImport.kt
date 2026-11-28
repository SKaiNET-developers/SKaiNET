package sk.ainet.io.onnx

import onnx.AttributeProto
import onnx.ModelProto
import onnx.TensorProto
import onnx.ValueInfoProto
import sk.ainet.lang.graph.ComputeGraph
import sk.ainet.lang.graph.DefaultComputeGraph
import sk.ainet.lang.graph.GraphEdge
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tensor.ops.AddOperation
import sk.ainet.lang.tensor.ops.Conv2dOperation
import sk.ainet.lang.tensor.ops.DivideOperation
import sk.ainet.lang.tensor.ops.InputOperation
import sk.ainet.lang.tensor.ops.MatmulOperation
import sk.ainet.lang.tensor.ops.MaxPool2dOperation
import sk.ainet.lang.tensor.ops.MultiplyOperation
import sk.ainet.lang.tensor.ops.Operation
import sk.ainet.lang.tensor.ops.ReshapeOperation
import sk.ainet.lang.tensor.ops.ReluOperation
import sk.ainet.lang.tensor.ops.SigmoidOperation
import sk.ainet.lang.tensor.ops.SoftmaxOperation
import sk.ainet.lang.tensor.ops.SubtractOperation
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.tensor.ops.TransposeOperation
import sk.ainet.lang.tensor.ops.Upsample2dOperation
import sk.ainet.lang.tensor.ops.ValidationResult
import sk.ainet.lang.types.DType

/**
 * Minimal, proto-agnostic view of an ONNX graph.
 * This keeps the importer independent of the generated proto surface while
 * we wire in pbandk-generated classes.
 */
public data class OnnxGraphView(
    val nodes: List<OnnxNodeView>,
    val initializers: Map<String, OnnxTensorView>,
    val inputs: List<OnnxValueInfoView>,
    val outputs: List<OnnxValueInfoView>,
    val valueInfos: Map<String, OnnxValueInfoView>
)

public data class OnnxNodeView(
    val name: String,
    val opType: String,
    val inputs: List<String>,
    val outputs: List<String>,
    val attributes: Map<String, OnnxAttributeValue>
)

public data class OnnxTensorView(
    val name: String,
    val shape: List<Long>,
    val dtype: String,
    val proto: TensorProto
)

public data class OnnxValueInfoView(
    val name: String,
    val shape: List<Int>?,
    val dtype: String?
)

public data class OnnxAttributeValue(
    val name: String,
    val ints: List<Long> = emptyList(),
    val floats: List<Float> = emptyList(),
    val strings: List<String> = emptyList(),
    val tensor: TensorProto? = null,
    /** Subgraph attribute (ONNX `If`'s then/else branches); null for every other attribute. */
    val graph: onnx.GraphProto? = null,
    val graphs: List<onnx.GraphProto> = emptyList(),
)

/**
 * Options for [OnnxToComputeGraphImporter.import].
 *
 * [pinnedInputs] fixes a graph input to a scalar at import time, which lets control flow that
 * depends on it fold away: Silero VAD's sample-rate branch is `If(Equal(sr, 16000))` over the
 * *runtime* input `sr`, so pinning `sr = 16000` is what makes the `If` resolvable at import.
 */
public data class OnnxImportOptions(
    val pinnedInputs: Map<String, Long> = emptyMap(),
) {
    public companion object {
        public val DEFAULT: OnnxImportOptions = OnnxImportOptions()
    }
}

/**
 * Stub importer that will map an ONNX graph view to a ComputeGraph.
 * The mapping logic will be filled in as operator support lands.
 */
public class OnnxToComputeGraphImporter {

    private data class ProducedTensor(
        val node: GraphNode,
        val outputIndex: Int,
        val tensorSpec: TensorSpec
    )

    public fun import(graph: OnnxGraphView): ComputeGraph = import(graph, OnnxImportOptions.DEFAULT)

    public fun import(graphView: OnnxGraphView, options: OnnxImportOptions): ComputeGraph {
        val pinned = options.pinnedInputs.mapValues { (_, v) ->
            OnnxConstTensor.ofLongs(emptyList(), longArrayOf(v))
        }
        // Inline every If whose condition folds (possibly through the pinned inputs) before
        // the node loop sees it; the taken branch's nodes and initializers splice in.
        val graph = inlineFoldableIfs(graphView, pinned)

        val computeGraph = DefaultComputeGraph()
        val producers = mutableMapOf<String, ProducedTensor>()

        val tensorInfo = buildTensorInfo(graph)
        val folder = OnnxConstantFolder(graph.initializers, tensorInfo, pinned)

        // Add initializer-backed constant nodes first so downstream edges can connect.
        graph.initializers.values.forEach { initializer ->
            val spec = initializer.toTensorSpec()
            val node = GraphNode(
                id = "init_${initializer.name}",
                operation = InitializerOperation(initializer.name),
                inputs = emptyList(),
                outputs = listOf(spec),
                metadata = mapOf("initializer" to initializer.proto)
            )
            computeGraph.addNode(node)
            producers[initializer.name] = ProducedTensor(node, 0, spec)
        }

        // Add declared graph inputs (excluding those already covered by initializers).
        graph.inputs.forEachIndexed { idx, input ->
            if (producers.containsKey(input.name)) return@forEachIndexed
            val spec = input.toTensorSpec()
            val node = GraphNode(
                id = if (input.name.isNotEmpty()) input.name else "input_$idx",
                operation = InputOperation<DType, Any>(),
                inputs = emptyList(),
                outputs = listOf(spec),
                metadata = mapOf("onnxInput" to true)
            )
            computeGraph.addNode(node)
            producers[input.name] = ProducedTensor(node, 0, spec)
        }

        // Map each ONNX node to a ComputeGraph node and wire edges. A node whose inputs are
        // all import-time constants folds away entirely (shape math, Constant chains); its
        // value surfaces again only if a runtime op consumes it, as a synthetic initializer
        // (see ensureProducer).
        graph.nodes.forEach { nodeView ->
            if (folder.tryFold(nodeView)) return@forEach
            val op = nodeView.toOperation(graph.initializers, folder)

            // Ops like Clip/Pad fold their trailing initializer inputs (min/max, pads) into
            // parameters at import time — only the data input stays wired.
            val nodeInputs = if (op.parameters[ONNX_INPUTS_CONSUMED_AT_IMPORT] == true) {
                nodeView.inputs.take(1)
            } else {
                nodeView.inputs
            }

            val inputSpecs = nodeInputs.mapNotNull { inputName ->
                if (inputName.isEmpty()) return@mapNotNull null
                val produced = ensureProducer(inputName, tensorInfo, computeGraph, producers, folder)
                produced.tensorSpec
            }

            val outputSpecs = nodeView.outputs.mapIndexed { idx, outputName ->
                resolveTensorSpec(outputName, tensorInfo, inputSpecs, op, idx)
            }

            val initMetadata = graph.initializers.filterKeys { it in nodeInputs }
            val graphNode = GraphNode(
                id = nodeView.name,
                operation = op,
                inputs = inputSpecs,
                outputs = outputSpecs,
                metadata = buildMap<String, Any> {
                    put("attributes", nodeView.attributes)
                    if (initMetadata.isNotEmpty()) put("initializers", initMetadata)
                }
            )
            computeGraph.addNode(graphNode)

            // Wire edges now that we have a concrete destination.
            nodeInputs.forEachIndexed { inputIdx, inputName ->
                if (inputName.isEmpty()) return@forEachIndexed
                val produced = ensureProducer(inputName, tensorInfo, computeGraph, producers, folder)
                computeGraph.addEdge(
                    GraphEdge(
                        id = "${produced.node.id}->${graphNode.id}[$inputIdx]",
                        source = produced.node,
                        destination = graphNode,
                        sourceOutputIndex = produced.outputIndex,
                        destinationInputIndex = inputIdx,
                        tensorSpec = produced.tensorSpec
                    )
                )
            }

            // Register outputs as producers for downstream consumers.
            outputSpecs.forEachIndexed { idx, spec ->
                producers[spec.name] = ProducedTensor(graphNode, idx, spec)
            }
        }

        return computeGraph
    }

    /**
     * Repeatedly inlines the taken branch of every `If` whose condition is an import-time
     * constant (an initializer, a folded chain, or a pinned input). Each pass re-runs the
     * constant sweep, so an `If` nested inside an inlined branch resolves on the next round.
     * An `If` whose condition stays unknown is left for the converter's loud placeholder.
     */
    private fun inlineFoldableIfs(
        graph: OnnxGraphView,
        pinned: Map<String, OnnxConstTensor>,
    ): OnnxGraphView {
        var current = graph
        while (true) {
            val folder = OnnxConstantFolder(current.initializers, buildTensorInfo(current), pinned)
            current.nodes.forEach { folder.tryFold(it) }
            val ifNode = current.nodes.firstOrNull { node ->
                node.opType.uppercase() == "IF" &&
                    folder.constant(node.inputs.getOrNull(0))?.scalarLong() != null
            } ?: return current
            val takeThen = folder.constant(ifNode.inputs[0])!!.scalarLong() != 0L
            val branch = (if (takeThen) ifNode.attributes["then_branch"] else ifNode.attributes["else_branch"])
                ?.graph
                ?: error(
                    "ONNX If '${ifNode.name}' is missing its ${if (takeThen) "then" else "else"}_branch subgraph"
                )
            current = spliceBranch(current, ifNode, branch)
        }
    }

    /**
     * Replaces [ifNode] with the nodes of [branch]: branch outputs take over the If node's
     * output names, branch initializers and value infos hoist to the top level, and a branch
     * node whose name collides with an outer node is prefixed with the If node's name.
     * References to outer-scope values (ONNX subgraphs capture lexically) pass through.
     */
    private fun spliceBranch(
        graph: OnnxGraphView,
        ifNode: OnnxNodeView,
        branch: onnx.GraphProto,
    ): OnnxGraphView {
        val rename = branch.output.map { it.name }.zip(ifNode.outputs).toMap()
        val existingNames = graph.nodes.map { it.name }.toSet()
        val branchNodes = branch.node.mapIndexed { idx, node ->
            val base = node.name.ifEmpty { "${ifNode.name}_${idx}_${node.opType}" }
            OnnxNodeView(
                name = if (base in existingNames) "${ifNode.name}_$base" else base,
                opType = node.opType,
                inputs = node.input.map { rename[it] ?: it },
                outputs = node.output.map { rename[it] ?: it },
                attributes = node.attribute.associateBy { it.name }.mapValues { (_, attr) -> attr.toValue() },
            )
        }
        val branchInits = branch.initializer.associateBy { it.name }.mapValues { (name, tensor) ->
            OnnxTensorView(
                name = name,
                shape = tensor.dims,
                dtype = TensorProto.DataType.fromValue(tensor.dataType).name ?: tensor.dataType.toString(),
                proto = tensor,
            )
        }
        val branchValueInfos = branch.valueInfo.associate { vi ->
            val renamed = rename[vi.name] ?: vi.name
            renamed to vi.toView().copy(name = renamed)
        }
        return graph.copy(
            nodes = graph.nodes.flatMap { if (it === ifNode) branchNodes else listOf(it) },
            initializers = graph.initializers + branchInits,
            valueInfos = graph.valueInfos + branchValueInfos,
        )
    }

    private fun ensureProducer(
        inputName: String,
        tensorInfo: Map<String, OnnxValueInfoView>,
        computeGraph: DefaultComputeGraph,
        producers: MutableMap<String, ProducedTensor>,
        folder: OnnxConstantFolder? = null,
    ): ProducedTensor {
        producers[inputName]?.let { return it }
        // A folded constant consumed by a runtime op surfaces as a synthetic initializer, so
        // the regular weight-materialization path (metadata["initializer"]) can deliver it.
        folder?.constant(inputName)?.let { const ->
            val proto = const.toProto(inputName)
            val spec = TensorSpec(
                name = inputName,
                shape = const.dims,
                dtype = if (const.isInt) "INT64" else "FLOAT",
                metadata = mapOf("initializer" to true),
            )
            val node = GraphNode(
                id = "init_$inputName",
                operation = InitializerOperation(inputName),
                inputs = emptyList(),
                outputs = listOf(spec),
                metadata = mapOf("initializer" to proto, "foldedConstant" to true)
            )
            computeGraph.addNode(node)
            val produced = ProducedTensor(node, 0, spec)
            producers[inputName] = produced
            return produced
        }
        val spec = tensorInfo[inputName]?.toTensorSpec()
            ?: TensorSpec(name = inputName, shape = null, dtype = "unknown")
        val node = GraphNode(
            id = "implicit_input_$inputName",
            operation = InputOperation<DType, Any>(),
            inputs = emptyList(),
            outputs = listOf(spec),
            metadata = mapOf("onnxImplicitInput" to true)
        )
        computeGraph.addNode(node)
        val produced = ProducedTensor(node, 0, spec)
        producers[inputName] = produced
        return produced
    }

    private fun buildTensorInfo(graph: OnnxGraphView): Map<String, OnnxValueInfoView> {
        val fromValueInfo = graph.valueInfos
        val fromInputs = graph.inputs.associateBy { it.name }
        val fromOutputs = graph.outputs.associateBy { it.name }
        return buildMap {
            putAll(fromValueInfo)
            putAll(fromInputs)
            putAll(fromOutputs)
        }
    }

    private fun resolveTensorSpec(
        outputName: String,
        tensorInfo: Map<String, OnnxValueInfoView>,
        inputSpecs: List<TensorSpec>,
        op: Operation,
        outputIndex: Int
    ): TensorSpec {
        val info = tensorInfo[outputName]
        // A cast's own target wins: the value-info (or the input spec) carries the ONNX
        // spelling ("FLOAT"), which the executor's dtype lookup does not know.
        val dtype = (op as? OnnxCastOperation)?.targetDtype
            ?: info?.dtype
            ?: inputSpecs.firstOrNull()?.dtype
            ?: op.parameters["dtype"] as? String
            ?: "unknown"
        val shape = info?.shape
            ?: opShapeInference(op, inputSpecs, outputIndex)
            ?: broadcastShape(inputSpecs.map { it.shape })
        return TensorSpec(
            name = if (outputName.isNotEmpty()) outputName else "${op.name}_output_$outputIndex",
            shape = shape,
            dtype = dtype
        )
    }

    private fun OnnxNodeView.toOperation(
        initializers: Map<String, OnnxTensorView>,
        folder: OnnxConstantFolder,
    ): Operation {
        val upper = opType.uppercase()
        val attrInts = { key: String -> attributes[key]?.ints?.map { it.toSafeInt() } }
        /** Axes/sizes that arrive as an attribute (opset < 13) or as a constant input (13+). */
        val attrOrConstInputInts = { key: String, inputIdx: Int ->
            attrInts(key) ?: folder.constant(inputs.getOrNull(inputIdx))?.intList()
        }
        return when (upper) {
            "CONV" -> {
                val strides = attrInts("strides")
                val pads = attrInts("pads")
                val dilations = attrInts("dilations")
                val group = attributes["group"]?.ints?.firstOrNull()?.toSafeInt() ?: 1
                val kernel = attrInts("kernel_shape")
                val autoPad = attributes["auto_pad"]?.strings?.firstOrNull() ?: "NOTSET"
                // ONNX pads are [*_begins..., *_ends...]; SKaiNET convs take one symmetric
                // padding per axis, so asymmetric pads keep the placeholder (same rule as
                // ConvTranspose below).
                val spatialRank = kernel?.size
                    ?: strides?.size
                    ?: dilations?.size
                    ?: pads?.let { it.size / 2 }
                    ?: inputs.getOrNull(1)?.takeIf { it.isNotEmpty() }
                        ?.let { initializers[it]?.shape?.size?.minus(2) }
                val symmetricPads = pads == null ||
                    (pads.size % 2 == 0 &&
                        (0 until pads.size / 2).all { pads[it] == pads[it + pads.size / 2] })
                when {
                    autoPad != "NOTSET" || !symmetricPads -> OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "Conv supports auto_pad=NOTSET with symmetric pads",
                            "autoPad" to autoPad,
                            "pads" to (pads ?: emptyList<Int>()),
                        )
                    )
                    spatialRank == 1 -> OnnxConv1dOperation(
                        stride = strides?.get(0) ?: 1,
                        padding = pads?.get(0) ?: 0,
                        dilation = dilations?.get(0) ?: 1,
                        groups = group,
                    )
                    else -> Conv2dOperation<DType, Any>(
                        parameters = buildMap {
                            strides?.let { put("strides", it) }
                            pads?.let { put("pads", it) }
                            dilations?.let { put("dilations", it) }
                            put("groups", group)
                            kernel?.let { put("kernelShape", it) }
                        }
                    )
                }
            }
            "CONVTRANSPOSE" -> {
                // ONNX weight layout equals TensorOps.convTranspose{1,2}d ([C_in, C_out/groups, k...]).
                // ONNX pads are [*_begins..., *_ends...] per spatial axis while SKaiNET takes one
                // symmetric padding per axis, so asymmetric pads (and auto_pad/output_shape, which
                // derive pads at runtime) keep the placeholder and fail loudly on execute.
                val strides = attrInts("strides")
                val pads = attrInts("pads")
                val dilations = attrInts("dilations")
                val outputPadding = attrInts("output_padding")
                val group = attributes["group"]?.ints?.firstOrNull()?.toSafeInt() ?: 1
                val autoPad = attributes["auto_pad"]?.strings?.firstOrNull() ?: "NOTSET"
                val spatialRank = attrInts("kernel_shape")?.size
                    ?: strides?.size
                    ?: dilations?.size
                    ?: pads?.let { it.size / 2 }
                    ?: inputs.getOrNull(1)?.takeIf { it.isNotEmpty() }
                        ?.let { initializers[it]?.shape?.size?.minus(2) }
                val symmetricPads = pads == null ||
                    (pads.size == 2 * (spatialRank ?: 0) &&
                        (0 until pads.size / 2).all { pads[it] == pads[it + pads.size / 2] })
                val supported = autoPad == "NOTSET" && "output_shape" !in attributes &&
                    symmetricPads && (spatialRank == 1 || spatialRank == 2)
                when {
                    !supported -> OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "ConvTranspose supports 1D/2D with auto_pad=NOTSET, " +
                                "symmetric pads and no output_shape",
                            "autoPad" to autoPad,
                        )
                    )
                    spatialRank == 1 -> OnnxConvTranspose1dOperation(
                        stride = strides?.get(0) ?: 1,
                        padding = pads?.get(0) ?: 0,
                        outputPadding = outputPadding?.get(0) ?: 0,
                        dilation = dilations?.get(0) ?: 1,
                        groups = group,
                    )
                    else -> OnnxConvTranspose2dOperation(
                        stride = strides ?: listOf(1, 1),
                        padding = pads?.take(2) ?: listOf(0, 0),
                        outputPadding = outputPadding ?: listOf(0, 0),
                        dilation = dilations ?: listOf(1, 1),
                        groups = group,
                    )
                }
            }
            "RELU" -> ReluOperation<DType, Any>()
            "SIGMOID" -> SigmoidOperation<DType, Any>()
            "LEAKYRELU" -> OnnxMappedOperation(
                opName = "leakyRelu",
                type = "activation",
                // ONNX attribute `alpha` (default 0.01) is SKaiNET's negativeSlope.
                parameters = mapOf("negativeSlope" to (attributes["alpha"]?.floats?.firstOrNull() ?: 0.01f))
            )
            "SILU" -> OnnxMappedOperation(opName = "silu", type = "activation")
            "CLIP" -> {
                // Opset < 11 carries min/max as attributes; opset >= 11 as optional initializer
                // inputs. A min/max fed by a *dynamic* tensor cannot fold to a clamp — keep the
                // placeholder so execution fails loudly instead of silently not clipping.
                val minResolved = attributes["min"]?.floats?.firstOrNull()
                    ?: resolveScalarFloatInitializer(inputs.getOrNull(1), initializers)
                val maxResolved = attributes["max"]?.floats?.firstOrNull()
                    ?: resolveScalarFloatInitializer(inputs.getOrNull(2), initializers)
                val hasDynamicBound = listOfNotNull(inputs.getOrNull(1), inputs.getOrNull(2))
                    .any { it.isNotEmpty() && it !in initializers }
                if (hasDynamicBound) {
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf("reason" to "Clip with dynamic min/max inputs is not supported")
                    )
                } else {
                    OnnxMappedOperation(
                        opName = "clamp",
                        type = "activation",
                        parameters = mapOf(
                            "minVal" to (minResolved ?: -Float.MAX_VALUE),
                            "maxVal" to (maxResolved ?: Float.MAX_VALUE),
                            ONNX_INPUTS_CONSUMED_AT_IMPORT to true,
                        )
                    )
                }
            }
            "PAD" -> {
                // Constant mode: only the pad2d form (zero fill, 4D, spatial-only pads,
                // order [Nb, Cb, Hb, Wb, Ne, Ce, He, We]). Reflect mode: last-axis-only pads
                // (Silero's STFT context padding) — any other axis keeps the placeholder.
                val mode = attributes["mode"]?.strings?.firstOrNull() ?: "constant"
                val pads = attrInts("pads")
                    ?: folder.constant(inputs.getOrNull(1))?.intList()
                val constantValue = attributes["value"]?.floats?.firstOrNull()
                    ?: resolveScalarFloatInitializer(inputs.getOrNull(2), initializers)
                    ?: 0f
                val rank = pads?.size?.div(2) ?: 0
                val lastAxisOnly = pads != null && pads.size % 2 == 0 &&
                    (0 until rank - 1).all { pads[it] == 0 } &&
                    (rank until 2 * rank - 1).all { pads[it] == 0 }
                when {
                    mode == "constant" && constantValue == 0f &&
                        pads != null && pads.size == 8 &&
                        pads[0] == 0 && pads[1] == 0 && pads[4] == 0 && pads[5] == 0 ->
                        OnnxPadOperation(padTop = pads[2], padLeft = pads[3], padBottom = pads[6], padRight = pads[7])
                    mode == "reflect" && pads != null && lastAxisOnly ->
                        OnnxReflectPadOperation(left = pads[rank - 1], right = pads[2 * rank - 1])
                    else -> OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "Pad supports constant mode (zero value, 4D spatial-only pads) " +
                                "or reflect mode on the last axis",
                            "mode" to mode,
                            "pads" to (pads ?: emptyList<Int>()),
                        )
                    )
                }
            }
            "ADD" -> AddOperation<DType, Any>()
            "MUL" -> MultiplyOperation<DType, Any>()
            "DIV" -> DivideOperation<DType, Any>()
            "SUB" -> SubtractOperation<DType, Any>()
            "MATMUL" -> MatmulOperation<DType, Any>()
            "GEMM" -> OnnxGemmOperation(
                transA = (attributes["transA"]?.ints?.firstOrNull()?.toSafeInt() ?: 0) == 1,
                transB = (attributes["transB"]?.ints?.firstOrNull()?.toSafeInt() ?: 0) == 1,
                alpha = attributes["alpha"]?.floats?.firstOrNull() ?: 1f,
                beta = attributes["beta"]?.floats?.firstOrNull() ?: 1f,
            )
            "TANH" -> OnnxMappedOperation(opName = "tanh", type = "activation")
            "SQRT" -> OnnxMappedOperation(opName = "sqrt", type = "math")
            "REDUCEMEAN" -> {
                // Opset <= 17 carries axes as an attribute. keepdims defaults to 1; SKaiNET's
                // mean drops the reduced axis, so only the keepdims=0 single-axis form maps.
                val axes = attrInts("axes")
                val keepdims = attributes["keepdims"]?.ints?.firstOrNull()?.toSafeInt() ?: 1
                if (axes?.size == 1 && keepdims == 0 && inputs.size == 1) {
                    OnnxReduceMeanOperation(dim = axes[0])
                } else {
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "ReduceMean supports a single `axes` attribute entry with keepdims=0",
                            "axes" to (axes ?: emptyList<Int>()),
                            "keepdims" to keepdims,
                        )
                    )
                }
            }
            "MAXPOOL" -> MaxPool2dOperation<DType, Any>(
                parameters = attrInts("kernel_shape")?.let { mapOf("kernelShape" to it) } ?: emptyMap()
            )
            "UPSAMPLE", "RESIZE" -> Upsample2dOperation<DType, Any>(
                parameters = attrInts("scales")?.let { mapOf("scale" to it) } ?: emptyMap()
            )
            "RESHAPE" -> {
                // Opset < 5 carries the shape as an attribute; >= 5 as the second input, which
                // must be an import-time constant (0 = copy input dim, one -1 inferred — both
                // resolved by the executor against the runtime input).
                val newShape = attrOrConstInputInts("shape", 1)
                if (newShape != null) {
                    ReshapeOperation<DType, Any>(
                        parameters = mapOf(
                            "newShape" to newShape,
                            ONNX_INPUTS_CONSUMED_AT_IMPORT to true,
                        )
                    )
                } else {
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf("reason" to "Reshape needs a shape attribute or a constant shape input")
                    )
                }
            }
            "CAST" -> {
                val to = attributes["to"]?.ints?.firstOrNull()?.toSafeInt()
                val target = when (to) {
                    TensorProto.DataType.FLOAT.value -> "FP32"
                    TensorProto.DataType.FLOAT16.value -> "FP16"
                    TensorProto.DataType.BFLOAT16.value -> "BF16"
                    TensorProto.DataType.DOUBLE.value -> "FP64"
                    TensorProto.DataType.INT8.value -> "Int8"
                    TensorProto.DataType.INT16.value -> "Int16"
                    TensorProto.DataType.INT32.value -> "Int32"
                    TensorProto.DataType.INT64.value -> "Int64"
                    else -> null
                }
                if (target != null) {
                    OnnxCastOperation(target)
                } else {
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf("reason" to "Cast target type $to has no SKaiNET dtype")
                    )
                }
            }
            "GATHER" -> {
                val axis = attributes["axis"]?.ints?.firstOrNull()?.toSafeInt() ?: 0
                val indices = folder.constant(inputs.getOrNull(1))
                when {
                    // Constant scalar (or one-element) index: narrow + optional squeeze at
                    // execute — works on any axis and rank, unlike the runtime gather kernel.
                    indices != null && indices.count == 1 -> OnnxGatherConstOperation(
                        axis = axis,
                        index = indices.intList()[0],
                        keepAxis = indices.dims.isNotEmpty(),
                    )
                    // Runtime indices: the CPU gather kernel serves axis 0 on rank-2 data.
                    indices == null && axis == 0 -> OnnxMappedOperation(
                        opName = "gather",
                        type = "indexing",
                        parameters = mapOf("dim" to 0)
                    )
                    else -> OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "Gather supports a constant scalar index on any axis, " +
                                "or runtime indices on axis 0",
                            "axis" to axis,
                        )
                    )
                }
            }
            "UNSQUEEZE", "SQUEEZE" -> {
                val axes = attrOrConstInputInts("axes", 1)
                when {
                    axes != null || upper == "SQUEEZE" -> OnnxAxesOperation(
                        opName = if (upper == "UNSQUEEZE") "onnxUnsqueeze" else "onnxSqueeze",
                        axes = axes,
                    )
                    else -> OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf("reason" to "Unsqueeze needs axes (attribute or constant input)")
                    )
                }
            }
            "POW" -> {
                val exponent = folder.constant(inputs.getOrNull(1))?.scalarFloat()
                if (exponent != null) {
                    OnnxMappedOperation(
                        opName = "powScalar",
                        type = "math",
                        parameters = mapOf(
                            "exponent" to exponent,
                            ONNX_INPUTS_CONSUMED_AT_IMPORT to true,
                        )
                    )
                } else {
                    OnnxMappedOperation(opName = "pow", type = "math")
                }
            }
            "LSTM" -> {
                val hiddenSize = attributes["hidden_size"]?.ints?.firstOrNull()?.toSafeInt()
                val direction = attributes["direction"]?.strings?.firstOrNull() ?: "forward"
                val layout = attributes["layout"]?.ints?.firstOrNull()?.toSafeInt() ?: 0
                val activations = attributes["activations"]?.strings
                val defaultActivations = activations.isNullOrEmpty() ||
                    activations.map { it.lowercase() } == listOf("sigmoid", "tanh", "tanh")
                val hasSeqLens = inputs.getOrNull(4)?.isNotEmpty() == true
                val hasPeepholes = inputs.getOrNull(7)?.isNotEmpty() == true
                val supported = hiddenSize != null && direction == "forward" && layout == 0 &&
                    defaultActivations && !hasSeqLens && !hasPeepholes &&
                    "clip" !in attributes
                if (supported) {
                    OnnxLstmOperation(
                        hiddenSize = hiddenSize!!,
                        hasBias = inputs.getOrNull(3)?.isNotEmpty() == true,
                        hasInitialH = inputs.getOrNull(5)?.isNotEmpty() == true,
                        hasInitialC = inputs.getOrNull(6)?.isNotEmpty() == true,
                    )
                } else {
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "LSTM supports direction=forward, layout=0, default " +
                                "activations, no sequence_lens/peepholes/clip",
                            "direction" to direction,
                            "layout" to layout,
                        )
                    )
                }
            }
            "IF" -> OnnxPlaceholderOperation(
                opType = opType,
                type = "onnx",
                parameters = mapOf(
                    "reason" to "If requires a condition that folds at import; pin the deciding " +
                        "graph input via OnnxImportOptions(pinnedInputs) " +
                        "(condition: '${inputs.firstOrNull() ?: ""}')",
                )
            )
            "CONSTANT", "SHAPE", "CONSTANTOFSHAPE", "EQUAL", "WHERE" -> OnnxPlaceholderOperation(
                // These fold at import when their inputs are import-time constants; reaching
                // the converter means they depend on runtime values.
                opType = opType,
                type = "onnx",
                parameters = mapOf(
                    "reason" to "$opType is supported only when it folds at import " +
                        "(all inputs known at import time)",
                )
            )
            "TRANSPOSE" -> TransposeOperation<DType, Any>(
                // ONNX reverses all dimensions when `perm` is absent; SKaiNET's own transpose
                // swaps the last two, so the import states the ONNX default explicitly.
                parameters = attrInts("perm")?.let { mapOf("perm" to it) }
                    ?: mapOf(TransposeOperation.REVERSE_AXES to true)
            )
            "BATCHNORMALIZATION" -> OnnxMappedOperation(
                opName = "batchNorm",
                type = "normalization",
                // Inference-mode BN: inputs are (X, scale, B, mean, var); only epsilon matters
                // (momentum/spatial are training-time attributes).
                parameters = mapOf("epsilon" to (attributes["epsilon"]?.floats?.firstOrNull() ?: 1e-5f))
            )
            "CONCAT" -> OnnxConcatOperation(
                axis = attributes["axis"]?.ints?.firstOrNull()?.toSafeInt() ?: 0
            )
            "SLICE" -> {
                // Opset < 10 attributes, or >= 10 constant inputs (starts, ends, axes, steps).
                val starts = attrOrConstInputInts("starts", 1)
                val ends = attrOrConstInputInts("ends", 2)
                if (starts != null && ends != null) {
                    OnnxSliceOperation(
                        starts = starts,
                        ends = ends,
                        axes = attrOrConstInputInts("axes", 3),
                        steps = attrOrConstInputInts("steps", 4),
                        consumedInputs = inputs.size > 1,
                    )
                } else {
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf("reason" to "Slice needs constant starts/ends (attributes or inputs)")
                    )
                }
            }
            "SPLIT" -> OnnxSplitOperation(
                axis = attributes["axis"]?.ints?.firstOrNull()?.toSafeInt() ?: 0,
                split = attrOrConstInputInts("split", 1),
                consumedInputs = inputs.size > 1,
            )
            "SOFTMAX" -> SoftmaxOperation<DType, Any>()
            else -> OnnxPlaceholderOperation(
                opType = opType,
                type = "onnx",
                parameters = attributes.mapValues { (_, v) -> v.ints.ifEmpty { v.floats.ifEmpty { v.strings } } }
            )
        }
    }
}

/**
 * Utility to build a simplified graph view from a parsed ONNX model.
 */
public fun ModelProto.toGraphView(): OnnxGraphView {
    val g = graph ?: error("ONNX model is missing GraphProto")
    val initializerViews = g.initializer.associateBy { it.name }.mapValues { (name, tensor) ->
        OnnxTensorView(
            name = name,
            shape = tensor.dims,
            dtype = onnx.TensorProto.DataType.fromValue(tensor.dataType).name ?: tensor.dataType.toString(),
            proto = tensor
        )
    }
    val inputs = g.input.map { it.toView() }
    val outputs = g.output.map { it.toView() }
    val valueInfos = g.valueInfo.associateBy { it.name }.mapValues { it.value.toView() }
    val nodeViews = g.node.mapIndexed { idx, node ->
        OnnxNodeView(
            name = node.name.ifEmpty { "node_${idx}_${node.opType}" },
            opType = node.opType,
            inputs = node.input,
            outputs = node.output,
            attributes = node.attribute.associateBy { it.name }.mapValues { (_, attr) -> attr.toValue() }
        )
    }
    return OnnxGraphView(
        nodes = nodeViews,
        initializers = initializerViews,
        inputs = inputs,
        outputs = outputs,
        valueInfos = valueInfos
    )
}

private fun TensorProto.toTensorSpec(): TensorSpec = TensorSpec(
    name = name,
    shape = dims.map { it.toSafeInt() },
    dtype = TensorProto.DataType.fromValue(dataType).name ?: dataType.toString(),
    metadata = mapOf("initializer" to true)
)

private fun OnnxTensorView.toTensorSpec(): TensorSpec = TensorSpec(
    name = name,
    shape = shape.map { it.toSafeInt() },
    dtype = dtype,
    metadata = mapOf("initializer" to true)
)

private fun OnnxValueInfoView.toTensorSpec(): TensorSpec = TensorSpec(
    name = name,
    shape = shape,
    dtype = dtype ?: "unknown"
)

private fun opShapeInference(op: Operation, inputs: List<TensorSpec>, outputIndex: Int): List<Int>? {
    return when (op) {
        is OnnxConcatOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxSliceOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxSplitOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxPadOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxConvTranspose1dOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxConvTranspose2dOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxConv1dOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxGemmOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxReduceMeanOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxCastOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxLstmOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxGatherConstOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxAxesOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxReflectPadOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is Conv2dOperation<*, *> -> inputs.firstOrNull()?.shape
        is MaxPool2dOperation<*, *> -> inputs.firstOrNull()?.shape
        is Upsample2dOperation<*, *> -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is ReshapeOperation<*, *> -> (op.parameters["newShape"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
        is TransposeOperation<*, *> -> inputs.firstOrNull()?.shape?.reversed()
        else -> null
    }
}

private fun broadcastShape(shapes: List<List<Int>?>): List<Int>? {
    val present = shapes.filterNotNull()
    if (present.isEmpty()) return null
    val maxRank = present.maxOf { it.size }
    val padded = present.map { List(maxRank - it.size) { 1 } + it }
    val result = MutableList(maxRank) { 1 }
    for (dim in 0 until maxRank) {
        val dimsAt = padded.map { it[dim] }
        val target = dimsAt.maxOrNull() ?: 1
        if (dimsAt.any { it != 1 && it != target }) return null
        result[dim] = target
    }
    return result
}

private fun AttributeProto.toValue(): OnnxAttributeValue = OnnxAttributeValue(
    name = name,
    // The `type` field is authoritative since IR v3: an explicit scalar 0 is a present value
    // (`transB = 0`, `keepdims = 0`), which the old nonzero heuristic could not represent.
    // Untyped attributes (type UNDEFINED, ancient writers) keep the presence heuristic.
    ints = when (type) {
        AttributeProto.AttributeType.INT -> listOf(i)
        AttributeProto.AttributeType.INTS -> ints
        AttributeProto.AttributeType.UNDEFINED ->
            if (ints.isNotEmpty()) ints else if (i != 0L) listOf(i) else emptyList()
        else -> emptyList()
    },
    floats = when (type) {
        AttributeProto.AttributeType.FLOAT -> listOf(f)
        AttributeProto.AttributeType.FLOATS -> floats
        AttributeProto.AttributeType.UNDEFINED ->
            if (floats.isNotEmpty()) floats else if (f != 0f) listOf(f) else emptyList()
        else -> emptyList()
    },
    strings = if (s.array.isNotEmpty()) listOf(s.array.decodeToString()) else strings.map { it.array.decodeToString() },
    tensor = if (t != null && t != TensorProto.defaultInstance) t else null,
    graph = g,
    graphs = graphs,
)

private fun ValueInfoProto.toView(): OnnxValueInfoView = OnnxValueInfoView(
    name = name,
    // A symbolic (`dim_param`) or zero dim means the dimension is unknown. Dropping just that
    // dim would silently shrink the rank, so the whole shape becomes null instead and the
    // importer falls back to op shape inference.
    shape = type?.tensorType?.shape?.dim?.let { dims ->
        val resolved = dims.map { d -> d.dimValue?.takeIf { it > 0L }?.toSafeInt() }
        if (resolved.any { it == null }) null else resolved.filterNotNull()
    },
    dtype = type?.tensorType?.elemType?.let { TensorProto.DataType.fromValue(it).name }
)

private fun Long.toSafeInt(): Int = when {
    this > Int.MAX_VALUE -> Int.MAX_VALUE
    this < Int.MIN_VALUE -> Int.MIN_VALUE
    else -> toInt()
}

/**
 * Marks an operation whose trailing ONNX inputs (e.g. Clip's min/max, Pad's pads tensor) were
 * folded into [Operation.parameters] at import time: only the first (data) input is wired.
 */
internal const val ONNX_INPUTS_CONSUMED_AT_IMPORT: String = "onnxInputsConsumedAtImport"

/** Read a scalar FLOAT initializer (float_data or little-endian raw_data), or null. */
private fun resolveScalarFloatInitializer(
    inputName: String?,
    initializers: Map<String, OnnxTensorView>
): Float? {
    if (inputName.isNullOrEmpty()) return null
    val proto = initializers[inputName]?.proto ?: return null
    proto.floatData.firstOrNull()?.let { return it }
    val raw = proto.rawData.array
    if (proto.dataType == TensorProto.DataType.FLOAT.value && raw.size >= 4) {
        val bits = (raw[0].toInt() and 0xFF) or
            ((raw[1].toInt() and 0xFF) shl 8) or
            ((raw[2].toInt() and 0xFF) shl 16) or
            ((raw[3].toInt() and 0xFF) shl 24)
        return Float.fromBits(bits)
    }
    return null
}

/** Read an INT64 initializer as an Int list (int64_data or little-endian raw_data), or null. */
private fun OnnxTensorView.intListOrNull(): List<Int>? {
    if (proto.int64Data.isNotEmpty()) return proto.int64Data.map { it.toSafeInt() }
    val raw = proto.rawData.array
    if (proto.dataType == TensorProto.DataType.INT64.value && raw.isNotEmpty() && raw.size % 8 == 0) {
        return List(raw.size / 8) { i ->
            var v = 0L
            for (b in 7 downTo 0) {
                v = (v shl 8) or (raw[i * 8 + b].toLong() and 0xFF)
            }
            v.toSafeInt()
        }
    }
    return null
}

private class InitializerOperation(
    tensorName: String
) : BasePlaceholderOperation("onnx_initializer", mapOf("name" to tensorName))

/**
 * An ONNX node mapped to a real SKaiNET operation: the name matches the ComputeGraphExecutor
 * dispatch name and [parameters] carries the attributes it reads. `execute` is never called
 * directly — the executor dispatches on the operation name, the same way OnnxConcatOperation
 * and friends run.
 */
private class OnnxMappedOperation(
    opName: String,
    type: String,
    parameters: Map<String, Any> = emptyMap(),
) : BasePlaceholderOperation(opName, parameters, type)

/**
 * ONNX `Pad` folded to SKaiNET `pad2d` (constant mode, zero fill, 4D, spatial-only pads).
 * Carries its own shape inference: the output grows by the pads on H and W.
 */
private class OnnxPadOperation(
    private val padTop: Int,
    private val padLeft: Int,
    private val padBottom: Int,
    private val padRight: Int,
) : BasePlaceholderOperation(
    "pad2d",
    mapOf(
        "padTop" to padTop,
        "padLeft" to padLeft,
        "padBottom" to padBottom,
        "padRight" to padRight,
        ONNX_INPUTS_CONSUMED_AT_IMPORT to true,
    ),
    "shape",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val inputShape = inputs.firstOrNull()?.shape
        val outputShape = if (inputShape != null && inputShape.size == 4) {
            listOf(
                inputShape[0],
                inputShape[1],
                inputShape[2] + padTop + padBottom,
                inputShape[3] + padLeft + padRight,
            )
        } else {
            inputShape
        }
        return listOf(
            TensorSpec(
                name = "pad2d_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/**
 * ONNX `Conv` (1D) mapped to SKaiNET `conv1d` over NCL input. Output length is
 * `(in + 2 * padding - dilation * (k - 1) - 1) / stride + 1`.
 */
private class OnnxConv1dOperation(
    private val stride: Int,
    private val padding: Int,
    private val dilation: Int,
    private val groups: Int,
) : BasePlaceholderOperation(
    "conv1d",
    mapOf(
        "stride" to stride,
        "padding" to padding,
        "dilation" to dilation,
        "groups" to groups,
    ),
    "convolution",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.getOrNull(0)?.shape
        val w = inputs.getOrNull(1)?.shape
        val outputShape = if (x != null && w != null && x.size == 3 && w.size == 3) {
            listOf(
                x[0],
                w[0],
                (x[2] + 2 * padding - dilation * (w[2] - 1) - 1) / stride + 1,
            )
        } else {
            null
        }
        return listOf(
            TensorSpec(
                name = "conv1d_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/**
 * ONNX `Gemm`: `Y = alpha * A' * B' + beta * C` with per-operand transpose flags and a
 * unidirectionally broadcast optional C. Executed by the `onnxGemm` executor case.
 */
private class OnnxGemmOperation(
    private val transA: Boolean,
    private val transB: Boolean,
    alpha: Float,
    beta: Float,
) : BasePlaceholderOperation(
    "onnxGemm",
    mapOf(
        "transA" to transA,
        "transB" to transB,
        "alpha" to alpha,
        "beta" to beta,
    ),
    "linear",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val a = inputs.getOrNull(0)?.shape
        val b = inputs.getOrNull(1)?.shape
        val outputShape = if (a != null && b != null && a.size == 2 && b.size == 2) {
            listOf(if (transA) a[1] else a[0], if (transB) b[0] else b[1])
        } else {
            null
        }
        return listOf(
            TensorSpec(
                name = "onnxGemm_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/** ONNX `ReduceMean` (single axis, keepdims=0) mapped to SKaiNET `mean(dim)`. */
private class OnnxReduceMeanOperation(
    private val dim: Int,
) : BasePlaceholderOperation("mean", mapOf("dim" to dim), "reduction") {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val inputShape = inputs.firstOrNull()?.shape
        val outputShape = inputShape?.let { shape ->
            val axis = if (dim < 0) dim + shape.size else dim
            shape.filterIndexed { idx, _ -> idx != axis }
        }
        return listOf(
            TensorSpec(
                name = "mean_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/**
 * ONNX `ConvTranspose` (1D) mapped to SKaiNET `convTranspose1d`. Output length is
 * `(in - 1) * stride - 2 * padding + dilation * (k - 1) + outputPadding + 1`.
 */
private class OnnxConvTranspose1dOperation(
    private val stride: Int,
    private val padding: Int,
    private val outputPadding: Int,
    private val dilation: Int,
    private val groups: Int,
) : BasePlaceholderOperation(
    "convTranspose1d",
    mapOf(
        "stride" to stride,
        "padding" to padding,
        "outputPadding" to outputPadding,
        "dilation" to dilation,
        "groups" to groups,
    ),
    "convolution",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.getOrNull(0)?.shape
        val w = inputs.getOrNull(1)?.shape
        val outputShape = if (x != null && w != null && x.size == 3 && w.size == 3) {
            listOf(
                x[0],
                w[1] * groups,
                (x[2] - 1) * stride - 2 * padding + dilation * (w[2] - 1) + outputPadding + 1,
            )
        } else {
            x
        }
        return listOf(
            TensorSpec(
                name = "convTranspose1d_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/** ONNX `ConvTranspose` (2D) mapped to SKaiNET `convTranspose2d`; same output formula per H/W axis. */
private class OnnxConvTranspose2dOperation(
    private val stride: List<Int>,
    private val padding: List<Int>,
    private val outputPadding: List<Int>,
    private val dilation: List<Int>,
    private val groups: Int,
) : BasePlaceholderOperation(
    "convTranspose2d",
    mapOf(
        "stride" to stride,
        "padding" to padding,
        "outputPadding" to outputPadding,
        "dilation" to dilation,
        "groups" to groups,
    ),
    "convolution",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.getOrNull(0)?.shape
        val w = inputs.getOrNull(1)?.shape
        val outputShape = if (x != null && w != null && x.size == 4 && w.size == 4) {
            listOf(
                x[0],
                w[1] * groups,
                (x[2] - 1) * stride[0] - 2 * padding[0] + dilation[0] * (w[2] - 1) + outputPadding[0] + 1,
                (x[3] - 1) * stride[1] - 2 * padding[1] + dilation[1] * (w[3] - 1) + outputPadding[1] + 1,
            )
        } else {
            x
        }
        return listOf(
            TensorSpec(
                name = "convTranspose2d_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

private class OnnxPlaceholderOperation(
    opType: String,
    type: String = "onnx",
    parameters: Map<String, Any?> = emptyMap()
) : BasePlaceholderOperation(
    opType,
    parameters.entries.mapNotNull { (k, v) -> v?.let { k to it } }.toMap(),
    type
)

/**
 * ONNX `Cast` mapped to the executor's `cast`, which reads the target dtype from the node's
 * output spec — so this operation's one job is to pin that output dtype.
 */
private class OnnxCastOperation(
    val targetDtype: String,
) : BasePlaceholderOperation("cast", mapOf("to" to targetDtype), "dtype") {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> = listOf(
        TensorSpec(
            name = "cast_output",
            shape = inputs.firstOrNull()?.shape,
            dtype = targetDtype,
        )
    )
}

/**
 * ONNX `Gather` with a constant scalar (or one-element) index: `narrow` on [axis] at [index],
 * dropping the axis when the index was a scalar. Runs as the executor's `onnxGatherConst`.
 */
private class OnnxGatherConstOperation(
    private val axis: Int,
    private val index: Int,
    private val keepAxis: Boolean,
) : BasePlaceholderOperation(
    "onnxGatherConst",
    mapOf(
        "axis" to axis,
        "index" to index,
        "keepAxis" to keepAxis,
        ONNX_INPUTS_CONSUMED_AT_IMPORT to true,
    ),
    "indexing",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val inputShape = inputs.firstOrNull()?.shape
        val outputShape = inputShape?.let { shape ->
            val ax = if (axis < 0) axis + shape.size else axis
            when {
                ax !in shape.indices -> null
                keepAxis -> shape.mapIndexed { i, d -> if (i == ax) 1 else d }
                else -> shape.filterIndexed { i, _ -> i != ax }
            }
        }
        return listOf(
            TensorSpec(
                name = "onnxGatherConst_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown",
            )
        )
    }
}

/**
 * ONNX `Squeeze`/`Unsqueeze` with an axes list (attribute or constant input). Null axes on
 * squeeze means "drop every size-1 dim". Runs as `onnxSqueeze`/`onnxUnsqueeze`.
 */
private class OnnxAxesOperation(
    opName: String,
    private val axes: List<Int>?,
) : BasePlaceholderOperation(
    opName,
    buildMap<String, Any> {
        axes?.let { put("axes", it) }
        put(ONNX_INPUTS_CONSUMED_AT_IMPORT, true)
    },
    "shape",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val inputShape = inputs.firstOrNull()?.shape
        val outputShape = inputShape?.let { shape ->
            when (name) {
                "onnxUnsqueeze" -> axes?.sorted()?.fold(shape) { dims, a ->
                    val pos = if (a < 0) a + dims.size + 1 else a
                    if (pos in 0..dims.size) dims.subList(0, pos) + listOf(1) + dims.subList(pos, dims.size) else dims
                }
                else -> {
                    if (axes == null) {
                        shape.filter { it != 1 }
                    } else {
                        val norm = axes.map { if (it < 0) it + shape.size else it }.toSet()
                        shape.filterIndexed { i, _ -> i !in norm }
                    }
                }
            }
        }
        return listOf(
            TensorSpec(
                name = "${name}_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown",
            )
        )
    }
}

/**
 * ONNX `LSTM` (opset ≥ 7), forward direction, layout 0, default activations. The executor's
 * `onnxLstm` case implements the recurrence directly in ONNX terms: gate order i, o, f, c in
 * `W [1, 4H, in]` / `R [1, 4H, H]`, `B [1, 8H]` = Wb ++ Rb, inputs `X [seq, batch, in]`,
 * outputs `Y [seq, 1, batch, H]`, `Y_h`/`Y_c [1, batch, H]`. Optional inputs arrive compacted
 * (empty names are not wired), so their presence travels as parameters.
 */
private class OnnxLstmOperation(
    private val hiddenSize: Int,
    hasBias: Boolean,
    hasInitialH: Boolean,
    hasInitialC: Boolean,
) : BasePlaceholderOperation(
    "onnxLstm",
    mapOf(
        "hiddenSize" to hiddenSize,
        "hasBias" to hasBias,
        "hasInitialH" to hasInitialH,
        "hasInitialC" to hasInitialC,
    ),
    "recurrent",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.getOrNull(0)?.shape
        val seq = x?.getOrNull(0)
        val batch = x?.getOrNull(1)
        fun spec(name: String, shape: List<Int?>?) = TensorSpec(
            name = name,
            shape = shape?.takeIf { dims -> dims.all { it != null } }?.filterNotNull(),
            dtype = inputs.firstOrNull()?.dtype ?: "unknown",
        )
        return listOf(
            spec("onnxLstm_Y", listOf(seq, 1, batch, hiddenSize)),
            spec("onnxLstm_Y_h", listOf(1, batch, hiddenSize)),
            spec("onnxLstm_Y_c", listOf(1, batch, hiddenSize)),
        )
    }
}

/**
 * ONNX `Pad` in reflect mode over the last axis (the edge sample is not repeated:
 * a left pad of p takes `x[1..p]` mirrored). Runs as the executor's `onnxReflectPadLast`.
 */
private class OnnxReflectPadOperation(
    private val left: Int,
    private val right: Int,
) : BasePlaceholderOperation(
    "onnxReflectPadLast",
    mapOf(
        "left" to left,
        "right" to right,
        ONNX_INPUTS_CONSUMED_AT_IMPORT to true,
    ),
    "shape",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val inputShape = inputs.firstOrNull()?.shape
        val outputShape = inputShape?.toMutableList()?.also {
            if (it.isNotEmpty()) it[it.size - 1] = it.last() + left + right
        }
        return listOf(
            TensorSpec(
                name = "onnxReflectPadLast_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown",
            )
        )
    }
}

private class OnnxConcatOperation(
    private val axis: Int
) : BasePlaceholderOperation("concat", mapOf("axis" to axis), "shape") {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val baseShape = inputs.firstOrNull()?.shape
        val rank = baseShape?.size ?: return listOf(
            TensorSpec(name = "concat_output", shape = null, dtype = inputs.firstOrNull()?.dtype ?: "unknown")
        )
        val outDims = baseShape.toMutableList()
        inputs.drop(1).forEach { spec ->
            val shape = spec.shape ?: return@forEach
            if (shape.size == rank && axis in shape.indices && axis in outDims.indices) {
                outDims[axis] = outDims[axis] + shape[axis]
            }
        }
        return listOf(
            TensorSpec(
                name = "concat_output",
                shape = outDims,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

private class OnnxSliceOperation(
    private val starts: List<Int>,
    private val ends: List<Int>,
    private val axes: List<Int>?,
    private val steps: List<Int>?,
    consumedInputs: Boolean = false,
) : BasePlaceholderOperation(
    "slice",
    buildMap<String, Any> {
        put("starts", starts)
        put("ends", ends)
        axes?.let { put("axes", it) }
        steps?.let { put("steps", it) }
        if (consumedInputs) put(ONNX_INPUTS_CONSUMED_AT_IMPORT, true)
    },
    "shape"
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val inputShape = inputs.firstOrNull()?.shape ?: return listOf(
            TensorSpec(name = "slice_output", shape = null, dtype = inputs.firstOrNull()?.dtype ?: "unknown")
        )
        if (starts.isEmpty() || ends.isEmpty()) return listOf(
            TensorSpec(name = "slice_output", shape = inputShape, dtype = inputs.firstOrNull()?.dtype ?: "unknown")
        )
        val axesList = axes ?: (starts.indices).toList()
        val outDims = inputShape.toMutableList()
        axesList.forEachIndexed { idx, axis ->
            if (axis in outDims.indices) {
                val step = steps?.getOrNull(idx) ?: 1
                val length = ((ends.getOrNull(idx) ?: outDims[axis]) - (starts.getOrNull(idx)
                    ?: 0)) / step
                outDims[axis] = length.coerceAtLeast(0)
            }
        }
        return listOf(
            TensorSpec(
                name = "slice_output",
                shape = outDims,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

private class OnnxSplitOperation(
    private val axis: Int,
    private val split: List<Int>?,
    consumedInputs: Boolean = false,
) : BasePlaceholderOperation(
    "split",
    buildMap<String, Any> {
        put("axis", axis)
        split?.let { put("split", it) }
        if (consumedInputs) put(ONNX_INPUTS_CONSUMED_AT_IMPORT, true)
    },
    "shape"
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val input = inputs.firstOrNull() ?: return emptyList()
        val inputShape = input.shape
        if (inputShape == null) return listOf(
            TensorSpec(name = "split_output_0", shape = null, dtype = input.dtype)
        )
        val sizes = split ?: run {
            val parts = 2
            val dim = inputShape.getOrNull(axis)?.coerceAtLeast(0) ?: 0
            List(parts) { dim / parts }
        }
        val outputs = mutableListOf<TensorSpec>()
        sizes.forEachIndexed { idx, size ->
            val dims = inputShape.toMutableList()
            if (axis in dims.indices) dims[axis] = size
            outputs += TensorSpec(
                name = "split_output_$idx",
                shape = dims,
                dtype = input.dtype
            )
        }
        return outputs
    }
}

private open class BasePlaceholderOperation(
    opName: String,
    parameters: Map<String, Any> = emptyMap(),
    private val opType: String = "onnx"
) : sk.ainet.lang.tensor.ops.BaseOperation(opName, opType, parameters) {
    override fun <T2 : DType, V2> execute(inputs: List<sk.ainet.lang.tensor.Tensor<T2, V2>>): List<sk.ainet.lang.tensor.Tensor<T2, V2>> {
        throw UnsupportedOperationException("Placeholder operation '$name' cannot execute")
    }

    override fun validateInputs(inputs: List<TensorSpec>): ValidationResult = ValidationResult.Valid

    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val first = inputs.firstOrNull()
        val outputSpec = TensorSpec(
            name = "${name}_output",
            shape = first?.shape,
            dtype = first?.dtype ?: "unknown"
        )
        return listOf(outputSpec)
    }

    override fun clone(newParameters: Map<String, Any>): Operation =
        BasePlaceholderOperation(name, newParameters, opType)
}
