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
import sk.ainet.lang.tensor.ops.MultiplyOperation
import sk.ainet.lang.tensor.ops.Operation
import sk.ainet.lang.tensor.ops.ReshapeOperation
import sk.ainet.lang.tensor.ops.ReluOperation
import sk.ainet.lang.tensor.ops.SigmoidOperation
import sk.ainet.lang.tensor.ops.SoftmaxOperation
import sk.ainet.lang.tensor.ops.SubtractOperation
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.tensor.ops.TransposeOperation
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
    val valueInfos: Map<String, OnnxValueInfoView>,
    /**
     * The operator set versions the model declares, by domain; the default domain is
     * [OnnxOpset.DOMAIN]. Empty for a view that was not built from a model file, and then
     * the version is not checked.
     */
    val opsetImports: Map<String, Long> = emptyMap(),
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
 * The operator set versions of the default ONNX domain the importer reads.
 *
 * A model states its version in `opset_import`. An operator keeps its name from one version
 * to the next but can change its form: `ReduceMean` carries its axes as an attribute up to
 * version 17 and as an input from 18. The importer reads both forms of every such change
 * between [OLDEST] and [NEWEST] and refuses a model outside that range.
 */
public object OnnxOpset {
    /** The default domain; a model file writes it as an empty string. */
    public const val DOMAIN: String = "ai.onnx"

    /** The version the importer is tested and documented against: what PyTorch exports by default. */
    public const val TESTED: Int = 20

    /** The oldest version accepted. */
    public const val OLDEST: Int = 13

    /** The newest version accepted. */
    public const val NEWEST: Int = 20
}

/**
 * One reason a model can not be imported: its version, when [node] is `null`, or a node the
 * importer has no executable operation for.
 */
public data class OnnxImportProblem(
    /** The name of the node, or `null` for a problem of the whole model. */
    val node: String?,
    /** The ONNX operator of the node, or `null` for a problem of the whole model. */
    val opType: String?,
    val reason: String,
) {
    override fun toString(): String = if (node == null) reason else "node '$node' ($opType): $reason"
}

/** Thrown by [OnnxToComputeGraphImporter.import] with every reason the model can not run. */
public class OnnxImportException(
    public val problems: List<OnnxImportProblem>,
) : IllegalArgumentException(
    buildString {
        append("The ONNX model can not be imported (")
        append(if (problems.size == 1) "1 problem" else "${problems.size} problems")
        append("):")
        problems.forEach { append("\n- ").append(it) }
        append("\nPass OnnxImportOptions(lenient = true) to import the graph anyway, for inspection; ")
        append("the nodes listed fail when the graph runs.")
    }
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
    /**
     * `false`, the default, refuses a model that can not run: [OnnxImportException] lists the
     * version outside [OnnxOpset.OLDEST]..[OnnxOpset.NEWEST] and every node without an
     * executable operation. `true` imports such a model anyway, with a placeholder for each
     * of those nodes that fails when the graph runs. Use it to look at a graph.
     */
    val lenient: Boolean = false,
) {
    public companion object {
        public val DEFAULT: OnnxImportOptions = OnnxImportOptions()
    }
}

/**
 * Maps an ONNX graph to a [ComputeGraph] that [sk.ainet.lang.graph.exec.ComputeGraphExecutor]
 * runs. Nodes whose inputs are all known at import are computed at import and leave no node.
 */
public class OnnxToComputeGraphImporter {

    private data class ProducedTensor(
        val node: GraphNode,
        val outputIndex: Int,
        val tensorSpec: TensorSpec
    )

    public fun import(graph: OnnxGraphView): ComputeGraph = import(graph, OnnxImportOptions.DEFAULT)

    /**
     * Imports [graphView]. Unless [OnnxImportOptions.lenient] is set, a model that can not run
     * is refused with an [OnnxImportException] that lists every reason.
     */
    public fun import(graphView: OnnxGraphView, options: OnnxImportOptions): ComputeGraph {
        val problems = mutableListOf<OnnxImportProblem>()
        val computeGraph = importInto(graphView, options, problems)
        if (!options.lenient && problems.isNotEmpty()) throw OnnxImportException(problems)
        return computeGraph
    }

    /**
     * Every reason [graphView] can not run, without throwing: empty when [import] accepts it.
     */
    public fun problems(
        graphView: OnnxGraphView,
        options: OnnxImportOptions = OnnxImportOptions.DEFAULT,
    ): List<OnnxImportProblem> = mutableListOf<OnnxImportProblem>().also { importInto(graphView, options, it) }

    private fun opsetProblem(graphView: OnnxGraphView): OnnxImportProblem? {
        val version = graphView.opsetImports[OnnxOpset.DOMAIN] ?: graphView.opsetImports[""] ?: return null
        if (version in OnnxOpset.OLDEST..OnnxOpset.NEWEST) return null
        return OnnxImportProblem(
            node = null,
            opType = null,
            reason = "the model uses opset $version of ${OnnxOpset.DOMAIN}; versions " +
                "${OnnxOpset.OLDEST} to ${OnnxOpset.NEWEST} are supported. Export the model again " +
                "with opset ${OnnxOpset.TESTED}",
        )
    }

    private fun importInto(
        graphView: OnnxGraphView,
        options: OnnxImportOptions,
        problems: MutableList<OnnxImportProblem>,
    ): ComputeGraph {
        opsetProblem(graphView)?.let(problems::add)
        val pinned = options.pinnedInputs.mapValues { (_, v) ->
            OnnxConstTensor.ofLongs(emptyList(), longArrayOf(v))
        }
        // Inline every If whose condition folds (possibly through the pinned inputs) before
        // the node loop sees it; the taken branch's nodes and initializers splice in.
        val graph = inlineFoldableIfs(graphView, pinned)

        val computeGraph = DefaultComputeGraph()
        val producers = mutableMapOf<String, ProducedTensor>()

        val tensorInfo = buildTensorInfo(graph)
        val folder = OnnxConstantFolder(graph.initializers, tensorInfo, pinned) { producers[it]?.tensorSpec?.shape }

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
            val op = nodeView.toOperation(graph.initializers, folder, graph.opsetImports[OnnxOpset.DOMAIN] ?: graph.opsetImports[""])
            if (op is OnnxPlaceholderOperation) {
                problems += OnnxImportProblem(
                    node = nodeView.name,
                    opType = nodeView.opType,
                    reason = op.parameters["reason"] as? String ?: UNSUPPORTED_OPERATOR,
                )
            }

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
                dtype = if (const.isBool) "BOOL" else if (const.isInt) "INT64" else "FLOAT",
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
        // So does the Bool result of a comparison or a logic operation. `Where` takes its type
        // from a branch, not from the condition, which is its first input.
        val logic = op as? OnnxLogicOperation
        val dtype = (op as? OnnxCastOperation)?.targetDtype
            ?: logic?.resultDtype
            // The indices ArgMax gives are INT64 whatever it reads.
            ?: "INT64".takeIf { op.name == "onnxArgMax" || op.name == "onnxArgMin" }
            // So are the positions TopK gives as its second output.
            ?: (op as? OnnxIndexOperation)?.dtypeOf(outputIndex)
            ?: info?.dtype
            ?: inputSpecs.getOrNull(logic?.dtypeInput ?: 0)?.dtype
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
        opset: Long?,
    ): Operation {
        val upper = opType.uppercase()
        val attrInts = { key: String -> attributes[key]?.ints?.map { it.toSafeInt() } }
        /** Axes/sizes that arrive as an attribute (opset < 13) or as a constant input (13+). */
        val attrOrConstInputInts = { key: String, inputIdx: Int ->
            attrInts(key) ?: folder.constant(inputs.getOrNull(inputIdx))?.intList()
        }
        val attrInt = { key: String -> attributes[key]?.ints?.firstOrNull()?.toSafeInt() }
        val attrFloat = { key: String -> attributes[key]?.floats?.firstOrNull() }
        val attrString = { key: String -> attributes[key]?.strings?.firstOrNull() }
        val unsupported = { reason: String ->
            OnnxPlaceholderOperation(opType = opType, type = "onnx", parameters = mapOf("reason" to reason))
        }
        // OnnxOperators is the list of what is imported: a node of any other operator is
        // reported as not supported, with its attributes kept for whoever inspects the graph.
        if (OnnxOperators.find(opType) == null) {
            return OnnxPlaceholderOperation(
                opType = opType,
                type = "onnx",
                parameters = attributes.filterKeys { it != "reason" }
                    .mapValues { (_, v) -> v.ints.ifEmpty { v.floats.ifEmpty { v.strings } } }
            )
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
                // A bound of an integer tensor is an integer and is kept as one, every bit of it.
                // A bound can also be the output of a `Constant` node, which the folder holds.
                fun bound(input: String?): Number? = resolveScalarFloatInitializer(input, initializers)
                    ?: folder.constant(input)?.let { if (it.isInt && !it.isBool) it.scalarLong() else it.scalarFloat() }
                val minResolved: Number? = attributes["min"]?.floats?.firstOrNull() ?: bound(inputs.getOrNull(1))
                val maxResolved: Number? = attributes["max"]?.floats?.firstOrNull() ?: bound(inputs.getOrNull(2))
                val hasDynamicBound = listOfNotNull(inputs.getOrNull(1), inputs.getOrNull(2))
                    .any { it.isNotEmpty() && it !in initializers && !folder.isConstant(it) }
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
            "REDUCEMEAN", "REDUCESUM", "REDUCEPROD", "REDUCEMAX", "REDUCEMIN" -> {
                // Opset <= 17 (ReduceSum: <= 12) carries axes as an attribute, later versions
                // as an optional input that must be known at import. No axes reduces every axis.
                val axesInput = inputs.getOrNull(1)?.takeIf { it.isNotEmpty() }
                val axes = attrInts("axes") ?: folder.constant(axesInput)?.intList()
                val keepDims = (attrInt("keepdims") ?: 1) != 0
                val noop = (attrInt("noop_with_empty_axes") ?: 0) != 0
                when {
                    axesInput != null && axes == null ->
                        unsupported("$opType needs axes that are known at import (attribute or constant input)")
                    axes.isNullOrEmpty() && noop -> OnnxMappedOperation(
                        opName = "identity",
                        type = "shape",
                        parameters = mapOf(ONNX_INPUTS_CONSUMED_AT_IMPORT to true),
                    )
                    else -> OnnxReduceOperation(
                        kind = upper.removePrefix("REDUCE").lowercase(),
                        axes = axes?.takeIf { it.isNotEmpty() },
                        keepDims = keepDims,
                    )
                }
            }
            "MAXPOOL", "AVERAGEPOOL" -> {
                val kernel = attrInts("kernel_shape")
                val strides = attrInts("strides") ?: kernel?.map { 1 }
                val pads = attrInts("pads") ?: kernel?.flatMap { listOf(0, 0) }
                val dilations = attrInts("dilations")
                val autoPad = attrString("auto_pad") ?: "NOTSET"
                val symmetricPads = pads != null && kernel != null && pads.size == 2 * kernel.size &&
                    kernel.indices.all { pads[it] == pads[it + kernel.size] }
                when {
                    kernel?.size != 2 || strides?.size != 2 ->
                        unsupported("$opType supports 2D pooling (a kernel_shape of two entries)")
                    autoPad != "NOTSET" || !symmetricPads ->
                        unsupported("$opType supports auto_pad=NOTSET with symmetric pads")
                    (attrInt("ceil_mode") ?: 0) != 0 -> unsupported("$opType supports ceil_mode=0")
                    dilations != null && dilations.any { it != 1 } -> unsupported("$opType supports dilations of 1")
                    (attrInt("storage_order") ?: 0) != 0 -> unsupported("$opType supports storage_order=0")
                    outputs.getOrNull(1)?.isNotEmpty() == true ->
                        unsupported("$opType does not provide the Indices output")
                    else -> OnnxPool2dOperation(
                        opName = if (upper == "MAXPOOL") "maxPool2d" else "avgPool2d",
                        kernel = kernel,
                        strides = strides,
                        pads = pads!!.take(2),
                        // ONNX leaves the padding out of the average unless told otherwise.
                        countIncludePad = (attrInt("count_include_pad") ?: 0) != 0,
                    )
                }
            }
            "GLOBALAVERAGEPOOL" -> OnnxGlobalPoolOperation("onnxGlobalAvgPool")
            "GLOBALMAXPOOL" -> OnnxGlobalPoolOperation("onnxGlobalMaxPool")
            "FLATTEN" -> OnnxFlattenOperation(axis = attrInt("axis") ?: 1)
            "IDENTITY" -> OnnxMappedOperation(opName = "identity", type = "shape")
            "DROPOUT" -> when {
                // Inference: the data passes through. The ratio and training_mode inputs are not read.
                outputs.getOrNull(1)?.isNotEmpty() == true -> unsupported("Dropout does not provide the mask output")
                else -> OnnxMappedOperation(
                    opName = "identity",
                    type = "shape",
                    parameters = mapOf(ONNX_INPUTS_CONSUMED_AT_IMPORT to true),
                )
            }
            "UPSAMPLE", "RESIZE" -> {
                // Upsample (deprecated in opset 10, still written by old exporters) has scales as
                // an attribute or as input 1; Resize as input 2, after roi. Nearest neighbour with
                // whole-number scales gives the same result for the coordinate modes listed
                // below, so those import as upsample2d; every other form is refused.
                val mode = attrString("mode") ?: "nearest"
                val scales = attributes["scales"]?.floats?.takeIf { it.isNotEmpty() }
                    ?: folder.constant(inputs.getOrNull(if (upper == "UPSAMPLE") 1 else 2))?.floatList()
                val coordinates = attrString("coordinate_transformation_mode")
                    ?: if (upper == "UPSAMPLE") "asymmetric" else "half_pixel"
                val nearest = attrString("nearest_mode") ?: if (upper == "UPSAMPLE") "floor" else "round_prefer_floor"
                val sameAsRepeat = (coordinates == "asymmetric" && nearest == "floor") ||
                    (coordinates in setOf("half_pixel", "pytorch_half_pixel") && nearest == "round_prefer_floor")
                val wholeScales = scales != null && scales.size == 4 && scales[0] == 1f && scales[1] == 1f &&
                    scales.drop(2).all { it >= 1f && it == it.toInt().toFloat() }
                // Resize to a given size (`sizes`, input 3): what `interpolate(size=...)` of
                // PyTorch exports, in every feature pyramid. The source row and column of each
                // output position are worked out here, from the shape of the input.
                val from = folder.shapeOf(inputs.getOrNull(0))
                val sizes = if (upper == "RESIZE" && scales == null) folder.constant(inputs.getOrNull(3))?.intList() else null
                val toSize = sizes != null && from != null && from.size == 4 && sizes.size == 4 &&
                    sizes[0] == from[0] && sizes[1] == from[1] && sizes[2] > 0 && sizes[3] > 0
                if (mode == "nearest" && sameAsRepeat && wholeScales) {
                    OnnxUpsampleOperation(scaleH = scales!![2].toInt(), scaleW = scales[3].toInt())
                } else if (mode == "nearest" && sameAsRepeat && toSize) {
                    val halfPixel = coordinates != "asymmetric"
                    OnnxResizeNearestOperation(
                        rows = nearestSources(from!![2], sizes!![2], halfPixel),
                        columns = nearestSources(from[3], sizes[3], halfPixel),
                    )
                } else {
                    unsupported(
                        "$opType supports mode=nearest on a 4D input with constant whole-number `scales` for H and W, " +
                            "or with constant `sizes` and an input of known shape " +
                            "(coordinate modes asymmetric+floor or half_pixel+round_prefer_floor)"
                    )
                }
            }
            "HARDSIGMOID" -> OnnxMappedOperation(
                opName = "onnxHardSigmoid",
                type = "activation",
                parameters = mapOf("alpha" to (attrFloat("alpha") ?: 0.2f), "beta" to (attrFloat("beta") ?: 0.5f)),
            )
            // HardSwish is x * HardSigmoid(x) with alpha = 1/6 and beta = 0.5; it has no attributes.
            "HARDSWISH" -> OnnxMappedOperation(opName = "onnxHardSwish", type = "activation")
            "ELU" -> OnnxMappedOperation(
                opName = "elu",
                type = "activation",
                parameters = mapOf("alpha" to (attrFloat("alpha") ?: 1f)),
            )
            "PRELU" -> OnnxMappedOperation(opName = "onnxPRelu", type = "activation")
            "MAX" -> OnnxMappedOperation(opName = "onnxMax", type = "math")
            "MIN" -> OnnxMappedOperation(opName = "onnxMin", type = "math")
            "SUM" -> OnnxMappedOperation(opName = "onnxSum", type = "math")
            "NEG" -> OnnxMappedOperation(opName = "onnxNeg", type = "math")
            "ABS" -> OnnxMappedOperation(opName = "abs", type = "math")
            "ERF" -> OnnxMappedOperation(opName = "erf", type = "math")
            "RECIPROCAL" -> OnnxMappedOperation(opName = "onnxReciprocal", type = "math")
            // Gelu (opset 20) is exact unless `approximate` is "tanh".
            "GELU" -> OnnxMappedOperation(
                opName = "gelu",
                type = "activation",
                parameters = mapOf("approximate" to (attrString("approximate") == "tanh")),
            )
            "LOGSOFTMAX" -> OnnxMappedOperation(
                opName = "logSoftmax",
                type = "activation",
                parameters = mapOf("dim" to (attrInt("axis") ?: -1)),
            )
            // Normalizes over the axes from `axis` to the last; inputs are (X, Scale, B).
            "LAYERNORMALIZATION" -> OnnxMappedOperation(
                opName = "onnxLayerNorm",
                type = "normalization",
                parameters = mapOf(
                    "axis" to (attrInt("axis") ?: -1),
                    "epsilon" to (attrFloat("epsilon") ?: 1e-5f),
                ),
            )
            // One mean and variance per sample and channel; inputs are (X, scale, B).
            "INSTANCENORMALIZATION" -> OnnxMappedOperation(
                opName = "onnxInstanceNorm",
                type = "normalization",
                parameters = mapOf("epsilon" to (attrFloat("epsilon") ?: 1e-5f)),
            )
            "SIN" -> OnnxMappedOperation(opName = "sin", type = "math")
            "COS" -> OnnxMappedOperation(opName = "cos", type = "math")
            "SIGN" -> OnnxMappedOperation(opName = "sign", type = "math")
            "FLOOR" -> OnnxMappedOperation(opName = "floor", type = "math")
            // fmod=0 (the default) has the sign of the divisor, fmod=1 that of the dividend.
            "MOD" -> OnnxMappedOperation(opName = if ((attrInt("fmod") ?: 0) != 0) "fmod" else "remainder", type = "math")
            // The axis is the second input and has to be known at import.
            "CUMSUM" -> {
                val axis = folder.constant(inputs.getOrNull(1))?.intList()?.singleOrNull()
                when {
                    axis == null -> unsupported("CumSum needs an axis that is known at import (a constant input)")
                    (attrInt("reverse") ?: 0) != 0 -> unsupported("CumSum with reverse=1 is not supported")
                    (attrInt("exclusive") ?: 0) != 0 -> unsupported("CumSum with exclusive=1 is not supported")
                    else -> OnnxMappedOperation(
                        opName = "cumSum",
                        type = "math",
                        parameters = mapOf("dim" to axis, ONNX_INPUTS_CONSUMED_AT_IMPORT to true),
                    )
                }
            }
            "CEIL" -> OnnxMappedOperation(opName = "ceil", type = "math")
            "ROUND" -> OnnxMappedOperation(opName = "round", type = "math")
            "ARGMAX", "ARGMIN" -> if ((attrInt("select_last_index") ?: 0) != 0) {
                unsupported("$opType with select_last_index is not supported")
            } else {
                OnnxShapedOperation(
                    opName = if (upper == "ARGMIN") "onnxArgMin" else "onnxArgMax",
                    type = "reduction",
                    parameters = mapOf("axis" to (attrInt("axis") ?: 0), "keepDims" to ((attrInt("keepdims") ?: 1) != 0)),
                ) { shape, params ->
                    val axis = (params["axis"] as Int).let { if (it < 0) it + shape.size else it }
                    shape.mapIndexedNotNull { i, d -> if (i != axis) d else if (params["keepDims"] == true) 1 else null }
                }
            }
            // The shape is the second input and has to be known at import. It broadcasts with
            // the shape of the data in both directions.
            "EXPAND" -> folder.constant(inputs.getOrNull(1))?.intList()?.let { target ->
                OnnxShapedOperation(
                    opName = "onnxExpand",
                    type = "shape",
                    parameters = mapOf("shape" to target, ONNX_INPUTS_CONSUMED_AT_IMPORT to true),
                ) { shape, _ -> broadcastShape(listOf(shape, target)) }
            } ?: unsupported("Expand needs a shape that is known at import")
            "TILE" -> folder.constant(inputs.getOrNull(1))?.intList()?.let { repeats ->
                OnnxShapedOperation(
                    opName = "onnxTile",
                    type = "shape",
                    parameters = mapOf("repeats" to repeats, ONNX_INPUTS_CONSUMED_AT_IMPORT to true),
                ) { shape, _ -> if (shape.size == repeats.size) shape.mapIndexed { i, d -> d * repeats[i] } else null }
            } ?: unsupported("Tile needs repeats that are known at import")
            "EXP" -> OnnxMappedOperation(opName = "exp", type = "math")
            "LOG" -> OnnxMappedOperation(opName = "log", type = "math")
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
                    TensorProto.DataType.BOOL.value -> "Bool"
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
                    // The indices take the place of the axis in the shape.
                    indices == null && axis == 0 -> OnnxIndexOperation("gather", mapOf("dim" to 0)) { shapes, _ ->
                        val data = shapes.getOrNull(0)
                        val index = shapes.getOrNull(1)
                        listOf(if (data == null || index == null || data.isEmpty()) null else index + data.drop(1))
                    }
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
            // One element for every index, along an axis. A negative index counts from the end.
            "GATHERELEMENTS" -> OnnxIndexOperation(
                "gatherElements",
                mapOf("dim" to (attrInt("axis") ?: 0), "fromTheEnd" to true),
            ) { shapes, _ -> listOf(shapes.getOrNull(1)) }
            // An element or a slice for every row of positions.
            "GATHERND" -> OnnxIndexOperation(
                "gatherNd",
                mapOf("batchDims" to (attrInt("batch_dims") ?: 0), "fromTheEnd" to true),
            ) { shapes, params ->
                val data = shapes.getOrNull(0)
                val index = shapes.getOrNull(1)
                val batchDims = params["batchDims"] as Int
                if (data == null || index == null || index.isEmpty() || batchDims + index.last() > data.size) {
                    listOf(null)
                } else {
                    listOf(index.dropLast(1) + data.drop(batchDims + index.last()))
                }
            }
            // A grid of fixed size out of each region of a feature map. Before opset 16 there is
            // no coordinate_transformation_mode and no half pixel shift (`output_half_pixel`).
            "ROIALIGN" -> {
                val transformation = attrString("coordinate_transformation_mode")
                    ?: if (opset != null && opset < 16) "output_half_pixel" else "half_pixel"
                val mode = when (attrString("mode") ?: "avg") {
                    "avg" -> "AVERAGE"
                    "max" -> "MAX"
                    else -> null
                }
                when {
                    mode == null -> unsupported("RoiAlign supports the modes avg and max")
                    transformation != "half_pixel" && transformation != "output_half_pixel" ->
                        unsupported("RoiAlign supports coordinate_transformation_mode half_pixel and output_half_pixel")
                    else -> OnnxIndexOperation(
                        "roiAlign",
                        mapOf(
                            "outputHeight" to (attrInt("output_height") ?: 1),
                            "outputWidth" to (attrInt("output_width") ?: 1),
                            "samplingRatio" to (attrInt("sampling_ratio") ?: 0),
                            "spatialScale" to (attrFloat("spatial_scale") ?: 1f),
                            "aligned" to (transformation == "half_pixel"),
                            "mode" to mode,
                        ),
                    ) { shapes, params ->
                        val regions = shapes.getOrNull(1)?.firstOrNull()
                        val channels = shapes.getOrNull(0)?.getOrNull(1)
                        listOf(
                            if (regions == null || channels == null) null
                            else listOf(regions, channels, params["outputHeight"] as Int, params["outputWidth"] as Int)
                        )
                    }
                }
            }
            // A copy of the data with the updates written at the index rows.
            "SCATTERND" -> {
                val reduction = when (attributes["reduction"]?.strings?.firstOrNull() ?: "none") {
                    "none" -> "NONE"
                    "add" -> "ADD"
                    "mul" -> "MULTIPLY"
                    "max" -> "MAX"
                    "min" -> "MIN"
                    else -> null
                }
                if (reduction == null) {
                    unsupported("ScatterND supports the reductions none, add, mul, max and min")
                } else {
                    OnnxIndexOperation("scatterNd", mapOf("reduction" to reduction, "fromTheEnd" to true)) { shapes, _ ->
                        listOf(shapes.getOrNull(0))
                    }
                }
            }
            // The rows [batch, class, box] of the boxes that are kept, INT64. How many there
            // are depends on the values, so the first axis of the result has no size here.
            // The three limits are optional inputs and have to be known at import.
            "NONMAXSUPPRESSION" -> {
                fun limit(index: Int): OnnxConstTensor? = inputs.getOrNull(index)?.takeIf { it.isNotEmpty() }
                    ?.let { folder.constant(it) }
                val dynamic = (2..4).any { i -> !inputs.getOrNull(i).isNullOrEmpty() && limit(i) == null }
                if (dynamic) {
                    unsupported("NonMaxSuppression needs constant max_output_boxes_per_class, iou_threshold and score_threshold")
                } else {
                    val maxBoxes = (limit(2)?.scalarLong() ?: 0L).coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
                    val parameters = buildMap<String, Any> {
                        put("maxOutputBoxesPerClass", maxBoxes)
                        put("iouThreshold", limit(3)?.scalarFloat() ?: 0f)
                        // Without a score threshold no score is too low.
                        limit(4)?.scalarFloat()?.let { put("scoreThreshold", it) }
                        put("centerPointBox", (attrInt("center_point_box") ?: 0) != 0)
                    }
                    OnnxIndexOperation("nonMaxSuppression", parameters, outputDtypes = listOf("INT64")) { _, _ ->
                        listOf(null)
                    }
                }
            }
            // The k largest or smallest along an axis, as two outputs: the values and their
            // INT64 positions. `k` is the second input and has to be known at import.
            // `sorted = 0` leaves the order open; the sorted result is one of the allowed ones.
            "TOPK" -> {
                val k = folder.constant(inputs.getOrNull(1))?.intList()?.singleOrNull()
                if (k == null) {
                    unsupported("TopK needs a constant k")
                } else {
                    OnnxIndexOperation(
                        "topK",
                        mapOf("k" to k, "dim" to (attrInt("axis") ?: -1), "largest" to ((attrInt("largest") ?: 1) != 0)),
                        outputDtypes = listOf(null, "INT64"),
                    ) { shapes, params ->
                        val shape = shapes.getOrNull(0)?.let { data ->
                            val axis = (params["dim"] as Int).let { if (it < 0) it + data.size else it }
                            if (axis in data.indices) data.mapIndexed { i, d -> if (i == axis) params["k"] as Int else d } else null
                        }
                        listOf(shape, shape)
                    }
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
            "GRU" -> {
                val hiddenSize = attributes["hidden_size"]?.ints?.firstOrNull()?.toSafeInt()
                val direction = attributes["direction"]?.strings?.firstOrNull() ?: "forward"
                val layout = attributes["layout"]?.ints?.firstOrNull()?.toSafeInt() ?: 0
                val activations = attributes["activations"]?.strings
                val defaultActivations = activations.isNullOrEmpty() ||
                    activations.map { it.lowercase() } == listOf("sigmoid", "tanh")
                val hasSeqLens = inputs.getOrNull(4)?.isNotEmpty() == true
                val supported = hiddenSize != null && direction == "forward" && layout == 0 &&
                    defaultActivations && !hasSeqLens && "clip" !in attributes
                if (supported) {
                    OnnxGruOperation(
                        hiddenSize = hiddenSize!!,
                        hasBias = inputs.getOrNull(3)?.isNotEmpty() == true,
                        hasInitialH = inputs.getOrNull(5)?.isNotEmpty() == true,
                        linearBeforeReset = (attrInt("linear_before_reset") ?: 0) != 0,
                    )
                } else {
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "GRU supports direction=forward, layout=0, default " +
                                "activations, no sequence_lens/clip",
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
            // A comparison gives a Bool tensor; the logic operators take and give one.
            "GREATER" -> OnnxLogicOperation("greater")
            "GREATEROREQUAL" -> OnnxLogicOperation("greaterEqual")
            "LESS" -> OnnxLogicOperation("less")
            "LESSOREQUAL" -> OnnxLogicOperation("lessEqual")
            "EQUAL" -> OnnxLogicOperation("equal")
            "NOT" -> OnnxLogicOperation("logicalNot")
            "AND" -> OnnxLogicOperation("logicalAnd")
            "OR" -> OnnxLogicOperation("logicalOr")
            "XOR" -> OnnxLogicOperation("logicalXor")
            "WHERE" -> OnnxLogicOperation("where", resultDtype = null, dtypeInput = 1)
            "CONSTANT", "SHAPE", "CONSTANTOFSHAPE", "RANGE" -> OnnxPlaceholderOperation(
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
                val steps = attrOrConstInputInts("steps", 4)
                if (steps != null && steps.any { it < 1 }) {
                    // Backwards needs the elements of an axis in reverse; with a constant input
                    // the node is computed at import and does not get here.
                    OnnxPlaceholderOperation(
                        opType = opType,
                        type = "onnx",
                        parameters = mapOf(
                            "reason" to "Slice of a run-time input needs steps of 1 or more, got $steps",
                        )
                    )
                } else if (starts != null && ends != null) {
                    OnnxSliceOperation(
                        starts = starts,
                        ends = ends,
                        axes = attrOrConstInputInts("axes", 3),
                        steps = steps,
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
                // Without sizes the parts are equal: `num_outputs` from opset 18, else one per output.
                numOutputs = attrInt("num_outputs") ?: outputs.size,
                consumedInputs = inputs.size > 1,
            )
            // From opset 13 Softmax works on one axis, the last one unless `axis` says otherwise.
            "SOFTMAX" -> SoftmaxOperation<DType, Any>(parameters = mapOf("dim" to (attrInt("axis") ?: -1)))
            else -> error("OnnxOperators lists '$opType', but the importer has no mapping for it")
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
    val opsets = opsetImport.associate { it.domain.ifEmpty { OnnxOpset.DOMAIN } to it.version }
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
        valueInfos = valueInfos,
        opsetImports = opsets,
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
        is OnnxShapedOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxIndexOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxReduceOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxPool2dOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxGlobalPoolOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxFlattenOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxUpsampleOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxResizeNearestOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxCastOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxLstmOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxGruOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxGatherConstOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxAxesOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is OnnxReflectPadOperation -> op.inferOutputs(inputs).getOrNull(outputIndex)?.shape
        is Conv2dOperation<*, *> -> conv2dShape(op, inputs)
        is ReshapeOperation<*, *> -> reshapeShape(op, inputs)
        is TransposeOperation<*, *> -> inputs.firstOrNull()?.shape?.let { shape ->
            val perm = (op.parameters["perm"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
            if (perm != null && perm.size == shape.size) perm.map { shape[it] } else shape.reversed()
        }
        is MatmulOperation<*, *> -> matmulShape(inputs)
        else -> null
    }
}

/**
 * The shape a `Reshape` gives: a 0 keeps the dimension of the input at that position and one
 * -1 takes what is left. `null` when that needs the shape of the input and it is not known.
 */
private fun reshapeShape(op: Operation, inputs: List<TensorSpec>): List<Int>? {
    val target = (op.parameters["newShape"] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() } ?: return null
    if (target.none { it == 0 || it == -1 }) return target
    val input = inputs.firstOrNull()?.shape ?: return null
    val resolved = target.mapIndexed { i, d -> if (d == 0) input.getOrNull(i) ?: return null else d }
    val known = resolved.filter { it != -1 }.fold(1) { a, b -> a * b }
    if (known == 0) return null
    return resolved.map { if (it == -1) input.fold(1) { a, b -> a * b } / known else it }
}

/**
 * The shape of a matrix product: the leading dimensions broadcast, the last two are multiplied.
 * A vector on either side is a row or a column that does not appear in the result.
 */
private fun matmulShape(inputs: List<TensorSpec>): List<Int>? {
    val a = inputs.getOrNull(0)?.shape?.takeIf { it.isNotEmpty() } ?: return null
    val b = inputs.getOrNull(1)?.shape?.takeIf { it.isNotEmpty() } ?: return null
    val left = if (a.size == 1) listOf(1) + a else a
    val right = if (b.size == 1) b + listOf(1) else b
    val batch = broadcastShape(listOf(left.dropLast(2), right.dropLast(2))) ?: return null
    return batch + listOfNotNull(left[left.size - 2].takeIf { a.size > 1 }, right.last().takeIf { b.size > 1 })
}

/**
 * The output of a 2D convolution: `[N, C_out, H', W']` with the channels of the weight and
 * `(in + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1` per spatial axis. `null` when
 * the shape of the input or of the weight is not known.
 */
private fun conv2dShape(op: Operation, inputs: List<TensorSpec>): List<Int>? {
    val x = inputs.getOrNull(0)?.shape?.takeIf { it.size == 4 } ?: return null
    val w = inputs.getOrNull(1)?.shape?.takeIf { it.size == 4 } ?: return null
    fun ints(key: String): List<Int>? = (op.parameters[key] as? List<*>)?.mapNotNull { (it as? Number)?.toInt() }
    val strides = ints("strides") ?: listOf(1, 1)
    val pads = ints("pads") ?: listOf(0, 0, 0, 0)
    val dilations = ints("dilations") ?: listOf(1, 1)
    return listOf(x[0], w[0]) + (0..1).map { axis ->
        (x[2 + axis] + 2 * pads[axis] - dilations[axis] * (w[2 + axis] - 1) - 1) / strides[axis] + 1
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
private const val UNSUPPORTED_OPERATOR: String = "the operator is not supported"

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
/**
 * An operation that reads values at indices: [shapesOf] works out the shape of every output
 * from the shapes of all inputs, the data and the indices. [outputDtypes] names the type of an
 * output that is not the type of the data, such as the INT64 positions of `TopK`.
 */
private class OnnxIndexOperation(
    opName: String,
    parameters: Map<String, Any>,
    private val outputDtypes: List<String?> = emptyList(),
    private val shapesOf: (List<List<Int>?>, Map<String, Any>) -> List<List<Int>?>,
) : BasePlaceholderOperation(opName, parameters, "indexing") {
    /** The type of output [index] when it differs from the type of the data. */
    fun dtypeOf(index: Int): String? = outputDtypes.getOrNull(index)

    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> =
        shapesOf(inputs.map { it.shape }, parameters).mapIndexed { i, shape ->
            TensorSpec(
                name = "${name}_output_$i",
                shape = shape,
                dtype = dtypeOf(i) ?: inputs.firstOrNull()?.dtype ?: "unknown",
            )
        }
}

/** An operation with one output whose shape [shapeOf] works out from the shape of the first input. */
private class OnnxShapedOperation(
    opName: String,
    type: String,
    parameters: Map<String, Any>,
    private val shapeOf: (List<Int>, Map<String, Any>) -> List<Int>?,
) : BasePlaceholderOperation(opName, parameters, type) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> = listOf(
        TensorSpec(
            name = "${name}_output",
            shape = inputs.firstOrNull()?.shape?.let { shapeOf(it, parameters) },
            dtype = inputs.firstOrNull()?.dtype ?: "unknown",
        )
    )
}

private class OnnxMappedOperation(
    opName: String,
    type: String,
    parameters: Map<String, Any> = emptyMap(),
) : BasePlaceholderOperation(opName, parameters, type)

/**
 * A comparison, a logic operation or `where`, under the name the executor dispatches on. The
 * result is of [resultDtype]; `null` means it has the type of input [dtypeInput].
 */
private class OnnxLogicOperation(
    opName: String,
    val resultDtype: String? = "Bool",
    val dtypeInput: Int = 0,
) : BasePlaceholderOperation(opName, emptyMap(), "logic")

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

/**
 * ONNX `ReduceMean` / `ReduceSum` over [axes] (every axis when `null`), run by the executor's
 * `onnxReduce` case: one `mean(dim)` or `sum(dim)` per axis, then a reshape that puts the
 * reduced axes back as 1 when [keepDims] is set.
 */
private class OnnxReduceOperation(
    kind: String,
    private val axes: List<Int>?,
    private val keepDims: Boolean,
) : BasePlaceholderOperation(
    "onnxReduce",
    buildMap {
        put("kind", kind)
        axes?.let { put("axes", it) }
        put("keepDims", keepDims)
        put(ONNX_INPUTS_CONSUMED_AT_IMPORT, true)
    },
    "reduction",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val outputShape = inputs.firstOrNull()?.shape?.let { shape ->
            val reduced = axes?.map { if (it < 0) it + shape.size else it }?.toSet() ?: shape.indices.toSet()
            shape.mapIndexedNotNull { idx, dim -> if (idx !in reduced) dim else if (keepDims) 1 else null }
        }
        return listOf(
            TensorSpec(
                name = "onnxReduce_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/**
 * ONNX `MaxPool` / `AveragePool` over NCHW input, run as `maxPool2d` / `avgPool2d`. Output size
 * per axis is `(in + 2 * pad - kernel) / stride + 1`.
 */
private class OnnxPool2dOperation(
    opName: String,
    private val kernel: List<Int>,
    private val strides: List<Int>,
    private val pads: List<Int>,
    countIncludePad: Boolean,
) : BasePlaceholderOperation(
    opName,
    mapOf(
        "kernelShape" to kernel,
        "strides" to strides,
        "pads" to pads,
        "countIncludePad" to countIncludePad,
    ),
    "pooling",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.firstOrNull()?.shape
        val outputShape = if (x != null && x.size == 4) {
            listOf(x[0], x[1]) + (0..1).map { (x[2 + it] + 2 * pads[it] - kernel[it]) / strides[it] + 1 }
        } else {
            null
        }
        return listOf(
            TensorSpec(name = "${name}_output", shape = outputShape, dtype = inputs.firstOrNull()?.dtype ?: "unknown")
        )
    }
}

/** ONNX `GlobalAveragePool` / `GlobalMaxPool`: NCHW in, `[N, C, 1, 1]` out. */
private class OnnxGlobalPoolOperation(opName: String) : BasePlaceholderOperation(opName, emptyMap(), "pooling") {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.firstOrNull()?.shape
        return listOf(
            TensorSpec(
                name = "${name}_output",
                shape = if (x != null && x.size == 4) listOf(x[0], x[1], 1, 1) else null,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/** ONNX `Flatten`: the axes before [axis] become the first dimension, the rest the second. */
private class OnnxFlattenOperation(
    private val axis: Int,
) : BasePlaceholderOperation("onnxFlatten", mapOf("axis" to axis), "shape") {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val outputShape = inputs.firstOrNull()?.shape?.let { shape ->
            val split = if (axis < 0) axis + shape.size else axis
            listOf(shape.take(split).fold(1) { a, b -> a * b }, shape.drop(split).fold(1) { a, b -> a * b })
        }
        return listOf(
            TensorSpec(
                name = "onnxFlatten_output",
                shape = outputShape,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/** ONNX `Resize` / `Upsample`, nearest neighbour with whole-number scales, run as `upsample2d`. */
private class OnnxUpsampleOperation(
    private val scaleH: Int,
    private val scaleW: Int,
) : BasePlaceholderOperation(
    "upsample2d",
    mapOf("scale" to listOf(scaleH, scaleW), ONNX_INPUTS_CONSUMED_AT_IMPORT to true),
    "nn",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.firstOrNull()?.shape
        return listOf(
            TensorSpec(
                name = "upsample2d_output",
                shape = if (x != null && x.size == 4) listOf(x[0], x[1], x[2] * scaleH, x[3] * scaleW) else null,
                dtype = inputs.firstOrNull()?.dtype ?: "unknown"
            )
        )
    }
}

/**
 * The source position of every output position of a nearest-neighbour `Resize` from [from] to
 * [to] elements: `floor(i * from / to)` for the coordinate mode asymmetric with `floor`, and
 * the position nearest to `(i + 0.5) * from / to - 0.5` (a tie goes down) for half_pixel with
 * `round_prefer_floor`.
 */
private fun nearestSources(from: Int, to: Int, halfPixel: Boolean): List<Int> = List(to) { i ->
    val source = if (halfPixel) {
        val x = (i + 0.5) * from / to - 0.5
        kotlin.math.ceil(x - 0.5).toInt()
    } else {
        (i.toLong() * from / to).toInt()
    }
    source.coerceIn(0, from - 1)
}

/** ONNX `Resize` (nearest) of a 4D tensor to a given size: the rows and columns it reads. */
private class OnnxResizeNearestOperation(
    private val rows: List<Int>,
    private val columns: List<Int>,
) : BasePlaceholderOperation(
    "resizeNearest",
    mapOf("rows" to rows, "columns" to columns, ONNX_INPUTS_CONSUMED_AT_IMPORT to true),
    "nn",
) {
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        val x = inputs.firstOrNull()?.shape
        return listOf(
            TensorSpec(
                name = "resizeNearest_output",
                shape = if (x != null && x.size == 4) listOf(x[0], x[1], rows.size, columns.size) else null,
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
 * ONNX `GRU` (opset ≥ 7), forward direction, layout 0, default activations. The executor's
 * `onnxGru` case implements the recurrence in ONNX terms: gate order z, r, h in
 * `W [1, 3H, in]` / `R [1, 3H, H]`, `B [1, 6H]` = Wb ++ Rb, inputs `X [seq, batch, in]`,
 * outputs `Y [seq, 1, batch, H]` and `Y_h [1, batch, H]`. Optional inputs arrive compacted
 * (empty names are not wired), so their presence travels as parameters.
 */
private class OnnxGruOperation(
    private val hiddenSize: Int,
    hasBias: Boolean,
    hasInitialH: Boolean,
    linearBeforeReset: Boolean,
) : BasePlaceholderOperation(
    "onnxGru",
    mapOf(
        "hiddenSize" to hiddenSize,
        "hasBias" to hasBias,
        "hasInitialH" to hasInitialH,
        "linearBeforeReset" to linearBeforeReset,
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
            spec("onnxGru_Y", listOf(seq, 1, batch, hiddenSize)),
            spec("onnxGru_Y_h", listOf(1, batch, hiddenSize)),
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
        val at = if (axis < 0) axis + rank else axis
        val outDims = baseShape.toMutableList()
        inputs.drop(1).forEach { spec ->
            val shape = spec.shape ?: return@forEach
            if (shape.size == rank && at in shape.indices) {
                outDims[at] = outDims[at] + shape[at]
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
        // As the executor does it: a negative bound counts from the end, and a bound outside
        // the axis is moved to its edge (an exporter writes "to the end" as a huge number).
        axesList.forEachIndexed { idx, rawAxis ->
            val axis = if (rawAxis < 0) rawAxis + outDims.size else rawAxis
            if (axis in outDims.indices) {
                val size = outDims[axis]
                fun bound(value: Int) = (if (value < 0) value + size else value).coerceIn(0, size)
                val start = bound(starts.getOrNull(idx) ?: 0)
                val end = bound(ends.getOrNull(idx) ?: size)
                val step = steps?.getOrNull(idx) ?: 1
                // Every step-th element of the run: its length divided by the step, rounded up.
                outDims[axis] = ((end - start).coerceAtLeast(0) + step - 1) / step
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
    private val numOutputs: Int,
    consumedInputs: Boolean = false,
) : BasePlaceholderOperation(
    "split",
    buildMap<String, Any> {
        put("axis", axis)
        if (split != null) put("split", split) else put("numOutputs", numOutputs)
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
        val at = if (axis < 0) axis + inputShape.size else axis
        val sizes = split ?: run {
            val dim = inputShape.getOrNull(at)?.coerceAtLeast(0) ?: 0
            val size = (dim + numOutputs - 1) / numOutputs
            List(numOutputs) { (dim - it * size).coerceIn(0, size) }
        }
        val outputs = mutableListOf<TensorSpec>()
        sizes.forEachIndexed { idx, size ->
            val dims = inputShape.toMutableList()
            if (at in dims.indices) dims[at] = size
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
