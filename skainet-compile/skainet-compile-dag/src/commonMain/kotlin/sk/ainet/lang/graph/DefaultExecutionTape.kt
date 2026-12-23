package sk.ainet.lang.graph

import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.tensor.ops.Operation
import sk.ainet.lang.tensor.ops.TensorSpec
import sk.ainet.lang.tensor.ops.withTensorEncoding
import sk.ainet.lang.tensor.ops.withBlockOrder
import sk.ainet.lang.tensor.ops.withTensorId
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType
import sk.ainet.lang.trace.OpTrace
import sk.ainet.lang.trace.TraceToGraphBuilder
import sk.ainet.lang.tensor.ops.DifferentiableTensorOps
import sk.ainet.tape.ExecutionTape
import sk.ainet.tape.GradientTape
import sk.ainet.tape.RecordedOperation
import sk.ainet.tape.TapeStack
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.sqrt
import sk.ainet.lang.tensor.data.DenseFloatArrayTensorData
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.memory.Storage
import sk.ainet.lang.tensor.ops.ScatterReduction
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.Int64
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.operators.OpsBoundTensor
import sk.ainet.lang.tensor.ops.AttentionMask
import sk.ainet.lang.tensor.ops.ScaledDotProductAttentionOperation
import sk.ainet.lang.tensor.ops.AddOperation
import sk.ainet.lang.tensor.ops.DivideOperation
import sk.ainet.lang.tensor.ops.MatmulOperation
import sk.ainet.lang.tensor.ops.MultiplyOperation
import sk.ainet.lang.tensor.ops.ReluOperation
import sk.ainet.lang.tensor.ops.SoftmaxOperation
import sk.ainet.lang.tensor.ops.SubtractOperation

/**
 * Default implementation of ExecutionTape
 */
public open class DefaultExecutionTape(
    public var session: sk.ainet.lang.trace.TraceSession = sk.ainet.lang.trace.TraceSession()
) : ExecutionTape {

    /**
     * The operations this tape computes with when it replays or differentiates: those of the context
     * that records on it. The context sets them when it starts the tape. A tape that was started by
     * hand has none and takes the operations of a tensor (SKEEP-013 removes that fallback).
     */
    internal var tapeOps: sk.ainet.lang.tensor.ops.TensorOps? = null

    @Suppress("DEPRECATION")
    internal fun opsFor(tensor: Tensor<*, *>): sk.ainet.lang.tensor.ops.TensorOps =
        tapeOps ?: tensor.ops // tensor-ops-fallback


    public val sessionRef: sk.ainet.lang.trace.TraceSession get() = session

    protected var _isRecording: Boolean = false
    protected var _recordingStrategy: sk.ainet.tape.TapeRecordingStrategy = sk.ainet.tape.ActiveRecordingStrategy()
    protected val _operations: MutableList<RecordedOperation> = mutableListOf()
    protected var _operationCounter: Long = 0L
    protected val _traces: MutableList<OpTrace> = mutableListOf()

    override val isRecording: Boolean get() = _isRecording
    public var recordingStrategy: sk.ainet.tape.TapeRecordingStrategy
        get() = _recordingStrategy
        set(value) { _recordingStrategy = value }
    override val operations: List<RecordedOperation> get() = _operations.toList()
    public val traces: List<OpTrace> get() = _traces.toList()

    override fun startRecording() {
        _isRecording = true
    }

    override fun stopRecording() {
        _isRecording = false
    }

    /** Record a high-level OpTrace into this tape (used by TapeSink). */
    public open fun recordTrace(trace: OpTrace) {
        if (!_isRecording) return
        
        val prevSize = _traces.size
        _recordingStrategy.recordTrace(trace, _traces)
        if (_traces.size == prevSize) return // Strategy ignored it

        // Ensure tensors in trace are registered in our session
        // This is crucial for computeGradients to find them using its own session
        trace.inputs.forEach { session.refOf(session.resolve(it) ?: return@forEach) }
        trace.outputs.forEach { session.refOf(session.resolve(it) ?: return@forEach) }

        // Also append a minimal RecordedOperation so legacy tests that assert on `operations`
        // continue to work while we transition to OpTrace-first recording.
        runCatching {
            val inputShapes = (trace.attributes["inputShapes"] as? List<*>)?.map { it as? List<Int> }
            val inputDTypes = (trace.attributes["inputDTypes"] as? List<*>)?.map { it?.toString() }
            val outputShapes = (trace.attributes["outputShapes"] as? List<*>)?.map { it as? List<Int> }
            val outputDTypes = (trace.attributes["outputDTypes"] as? List<*>)?.map { it?.toString() }

            val inputs = List(trace.inputs.size) { i ->
                val ref = trace.inputs[i]
                TensorSpec(
                    name = ref.id,
                    shape = inputShapes?.getOrNull(i) ?: ref.shape.dimensions.toList(),
                    dtype = inputDTypes?.getOrNull(i) ?: ref.dtype.name,
                ).withTensorEncoding(ref.encoding).withTensorId(ref.tensorId).withBlockOrder(ref.blockOrder)
            }
            val outputs = List(trace.outputs.size) { i ->
                val ref = trace.outputs[i]
                TensorSpec(
                    name = ref.id,
                    shape = outputShapes?.getOrNull(i) ?: ref.shape.dimensions.toList(),
                    dtype = outputDTypes?.getOrNull(i) ?: ref.dtype.name,
                ).withTensorEncoding(ref.encoding).withTensorId(ref.tensorId).withBlockOrder(ref.blockOrder)
            }

            val op = object : sk.ainet.lang.tensor.ops.Operation {
                override val name: String = trace.opType
                override val type: String = "trace"
                override val parameters: Map<String, Any> =
                    trace.attributes.filter { (key, value) -> value != null && key !in TRACE_METADATA_KEYS } as Map<String, Any>
                override fun <T : sk.ainet.lang.types.DType, V> execute(inputs: List<sk.ainet.lang.tensor.Tensor<T, V>>): List<sk.ainet.lang.tensor.Tensor<T, V>> = emptyList()
                override fun validateInputs(inputs: List<TensorSpec>): sk.ainet.lang.tensor.ops.ValidationResult = sk.ainet.lang.tensor.ops.ValidationResult.Valid
                override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> = outputs
                override fun clone(newParameters: Map<String, Any>): sk.ainet.lang.tensor.ops.Operation = this
                override fun serialize(): Map<String, Any> = mapOf("name" to name, "type" to type, "parameters" to parameters)
            }

            val recordedOp = RecordedOperation(
                operation = op,
                inputs = inputs,
                outputs = outputs,
                timestamp = _operationCounter++
            )
            _recordingStrategy.recordOperation(recordedOp, _operations)
        }
    }

    override fun <T : DType, V> recordOperation(
        operation: Operation,
        inputs: List<Tensor<T, V>>,
        outputs: List<Tensor<T, V>>
    ) {
        if (!_isRecording) return

        val inputSpecs = inputs.map { tensor ->
            val ref = session.refOf(tensor)
            TensorSpec(
                name = ref.id,
                shape = tensor.shape.dimensions.toList(),
                dtype = tensor.dtype.toString(),
                requiresGrad = tensor.requiresGrad
            ).withTensorEncoding(ref.encoding).withTensorId(ref.tensorId).withBlockOrder(ref.blockOrder)
        }

        val outputSpecs = outputs.map { tensor ->
            val ref = session.refOf(tensor)
            TensorSpec(
                name = ref.id,
                shape = tensor.shape.dimensions.toList(),
                dtype = tensor.dtype.toString(),
                requiresGrad = tensor.requiresGrad
            ).withTensorEncoding(ref.encoding).withTensorId(ref.tensorId).withBlockOrder(ref.blockOrder)
        }

        val recordedOp = RecordedOperation(
            operation = operation,
            inputs = inputSpecs,
            outputs = outputSpecs,
            timestamp = _operationCounter++
        )

        _recordingStrategy.recordOperation(recordedOp, _operations)
    }

    override fun <T : DType, V> replay(): List<Tensor<T, V>> {
        if (_operations.isEmpty()) return emptyList()
        var lastOutputs: List<Tensor<T, V>> = emptyList()
        for (op in _operations) {
            val inputs = op.inputs.map { spec ->
                session.resolve(spec.name) ?: throw IllegalStateException("Input ${spec.name} not found")
            }
            
            @Suppress("UNCHECKED_CAST")
            val typedInputs = inputs as List<Tensor<DType, Any>>
            
            // Try to use typedInputs[0].ops if available, else fallback to session-resolved tensor's ops
            val firstTensor = typedInputs.firstOrNull()
            lastOutputs = if (firstTensor != null) {
                val ops = opsFor(firstTensor)
                val opName = op.operation.name
                val params = op.operation.parameters
                
                @Suppress("UNCHECKED_CAST")
                val result = when (opName) {
                    "add" -> listOf(ops.add(typedInputs[0], typedInputs[1]))
                    "subtract" -> listOf(ops.subtract(typedInputs[0], typedInputs[1]))
                    "multiply" -> listOf(ops.multiply(typedInputs[0], typedInputs[1]))
                    "divide" -> listOf(ops.divide(typedInputs[0], typedInputs[1]))
                    "remainder" -> listOf(ops.remainder(typedInputs[0], typedInputs[1]))
                    "fmod" -> listOf(ops.fmod(typedInputs[0], typedInputs[1]))
                    "matmul" -> listOf(ops.matmul(typedInputs[0], typedInputs[1]))
                    "relu" -> listOf(ops.relu(typedInputs[0]))
                    "sigmoid" -> listOf(ops.sigmoid(typedInputs[0]))
                    "tanh" -> listOf(ops.tanh(typedInputs[0]))
                    "sum" -> listOf(ops.sum(typedInputs[0], params["dim"] as? Int))
                    "prod" -> listOf(ops.prod(typedInputs[0], params["dim"] as? Int))
                    "cumSum" -> listOf(ops.cumSum(typedInputs[0], (params["dim"] as Number).toInt()))
                    "mean" -> listOf(ops.mean(typedInputs[0], params["dim"] as? Int))
                    "concat" -> listOf(ops.concat(typedInputs, params["dim"] as Int))
                    "abs" -> listOf(ops.abs(typedInputs[0]))
                    "sign" -> listOf(ops.sign(typedInputs[0]))
                    "floor" -> listOf(ops.floor(typedInputs[0]))
                    "ceil" -> listOf(ops.ceil(typedInputs[0]))
                    "round" -> listOf(ops.round(typedInputs[0]))
                    "gatherElements" -> listOf(ops.gatherElements(typedInputs[0], inputs[1] as Tensor<DType, *>, params["dim"] as Int))
                    "gatherNd" -> listOf(ops.gatherNd(typedInputs[0], inputs[1] as Tensor<DType, *>, params["batchDims"] as Int))
                    "scatterNd" -> listOf(
                        ops.scatterNd(
                            typedInputs[0], inputs[1] as Tensor<DType, *>, typedInputs[2],
                            sk.ainet.lang.tensor.ops.ScatterReduction.valueOf(params["reduction"] as String),
                        )
                    )
                    "nonMaxSuppression" -> listOf(
                        ops.nonMaxSuppression(
                            typedInputs[0], typedInputs[1], params["maxOutputBoxesPerClass"] as Int,
                            params["iouThreshold"] as Float, params["scoreThreshold"] as Float,
                            params["centerPointBox"] as Boolean,
                        ) as Tensor<T, V>
                    )
                    "roiAlign" -> listOf(
                        ops.roiAlign(
                            typedInputs[0], typedInputs[1], inputs[2] as Tensor<DType, *>,
                            params["outputHeight"] as Int, params["outputWidth"] as Int, params["samplingRatio"] as Int,
                            params["spatialScale"] as Float, params["aligned"] as Boolean,
                            sk.ainet.lang.tensor.ops.RoiAlignMode.valueOf(params["mode"] as String),
                        )
                    )
                    "topK" -> ops.topK(typedInputs[0], params["k"] as Int, params["dim"] as Int, params["largest"] as Boolean)
                        .let { listOf(it.values, it.indices as Tensor<T, V>) }
                    "clamp" -> listOf(ops.clamp(typedInputs[0], params["minVal"] as Float, params["maxVal"] as Float))
                    "lt" -> listOf(ops.lt(typedInputs[0], params["value"] as Float))
                    "ge" -> listOf(ops.ge(typedInputs[0], params["value"] as Float))
                    "greater" -> listOf(ops.greater(typedInputs[0], typedInputs[1]))
                    "greaterEqual" -> listOf(ops.greaterEqual(typedInputs[0], typedInputs[1]))
                    "less" -> listOf(ops.less(typedInputs[0], typedInputs[1]))
                    "lessEqual" -> listOf(ops.lessEqual(typedInputs[0], typedInputs[1]))
                    "equal" -> listOf(ops.equal(typedInputs[0], typedInputs[1]))
                    "notEqual" -> listOf(ops.notEqual(typedInputs[0], typedInputs[1]))
                    "logicalNot" -> listOf(ops.logicalNot(inputs[0] as Tensor<Bool, Boolean>))
                    "logicalAnd" -> listOf(ops.logicalAnd(inputs[0] as Tensor<Bool, Boolean>, inputs[1] as Tensor<Bool, Boolean>))
                    "logicalOr" -> listOf(ops.logicalOr(inputs[0] as Tensor<Bool, Boolean>, inputs[1] as Tensor<Bool, Boolean>))
                    "logicalXor" -> listOf(ops.logicalXor(inputs[0] as Tensor<Bool, Boolean>, inputs[1] as Tensor<Bool, Boolean>))
                    "where" -> listOf(ops.where(inputs[0] as Tensor<Bool, Boolean>, typedInputs[1], typedInputs[2]))
                    "narrow" -> listOf(ops.narrow(typedInputs[0], params["dim"] as Int, params["start"] as Int, params["length"] as Int))
                    "pad2d" -> listOf(ops.pad2d(typedInputs[0], params["padLeft"] as Int, params["padRight"] as Int, params["padTop"] as Int, params["padBottom"] as Int))
                    "unfold" -> listOf(ops.unfold(typedInputs[0], params["dim"] as Int, params["size"] as Int, params["step"] as Int))
                    else -> op.operation.execute(typedInputs)
                } as List<Tensor<T, V>>
                result
            } else {
                @Suppress("UNCHECKED_CAST")
                op.operation.execute(typedInputs) as List<Tensor<T, V>>
            }
            
            // Register outputs in session for subsequent ops
            lastOutputs.forEach { t ->
                session.refOf(t)
            }
        }
        return lastOutputs
    }

    override fun clear() {
        _operations.clear()
        _operationCounter = 0L
        _traces.clear()
    }

    override fun copy(): ExecutionTape {
        val copy = DefaultExecutionTape(session)
        copy._isRecording = this._isRecording
        copy._operations.addAll(this._operations)
        copy._operationCounter = this._operationCounter
        copy._traces.addAll(this._traces)
        return copy
    }

    override fun optimize(): ExecutionTape {
        // Minimal implementation: just return a copy for now,
        // or we could implement simple constant folding or op fusion here.
        return copy()
    }

    override fun prune(keepOutputs: Set<String>): ExecutionTape {
        // Minimal implementation: dead code elimination based on keepOutputs
        val prunedOperations = mutableListOf<RecordedOperation>()
        val needed = keepOutputs.toMutableSet()

        // Traverse backwards
        for (i in _operations.indices.reversed()) {
            val op = _operations[i]
            if (op.outputs.any { it.name in needed }) {
                prunedOperations.add(0, op)
                op.inputs.forEach { needed.add(it.name) }
            }
        }

        val newTape = DefaultExecutionTape(session)
        newTape._operations.addAll(prunedOperations)
        return newTape
    }

    public fun toComputeGraph(
        synthesizeExternalInputs: Boolean = false,
        inputTensorIds: Set<String> = emptySet(),
        embedConstants: Boolean = true,
        packedConstants: sk.ainet.lang.trace.PackedConstantHandling =
            sk.ainet.lang.trace.PackedConstantHandling.FAIL
    ): ComputeGraph {
        // Prefer trace-based offline build when traces are available to ensure
        // consistency with online GraphSink wiring rules (PRD FR6).
        if (_traces.isNotEmpty()) {
            val graph = DefaultComputeGraph()
            val builder = TraceToGraphBuilder(
                graph, session,
                embedWeightData = embedConstants,
                packedConstants = packedConstants
            )
            builder.addAll(_traces)
            if (synthesizeExternalInputs) {
                builder.finalize(inputTensorIds, embedConstants = embedConstants)
            }
            return graph
        }

        // Fallback to legacy RecordedOperation-based graph if no traces are present
        val graph = DefaultComputeGraph()
        val nodeIdToNode = mutableMapOf<String, GraphNode>()

        // Create nodes for each operation
        _operations.forEach { recordedOp ->
            val opName = recordedOp.operation.name
            val nodeId = "${opName}_${recordedOp.timestamp}"
            val node = GraphNode(
                id = nodeId,
                operation = recordedOp.operation,
                inputs = recordedOp.inputs,
                outputs = recordedOp.outputs
            )
            graph.addNode(node)
            nodeIdToNode[nodeId] = node
        }

        // Synthesize explicit input nodes for operation inputs with no known producer.
        // This stabilizes minimal graphs for exports/tests in legacy mode.
        _operations.forEach { recordedOp ->
            val currNodeId = "${recordedOp.operation.name}_${recordedOp.timestamp}"
            val currNode = nodeIdToNode[currNodeId] ?: return@forEach
            recordedOp.inputs.forEachIndexed { inIdx, spec ->
                val inputNodeId = "input_${currNodeId}_$inIdx"
                val inputNode = GraphNode(
                    id = inputNodeId,
                    operation = object : sk.ainet.lang.tensor.ops.Operation {
                        override val name: String = "input"
                        override val type: String = "stub"
                        override val parameters: Map<String, Any> = emptyMap()
                        override fun <T : sk.ainet.lang.types.DType, V> execute(inputs: List<sk.ainet.lang.tensor.Tensor<T, V>>): List<sk.ainet.lang.tensor.Tensor<T, V>> = emptyList()
                        override fun validateInputs(inputs: List<sk.ainet.lang.tensor.ops.TensorSpec>): sk.ainet.lang.tensor.ops.ValidationResult = sk.ainet.lang.tensor.ops.ValidationResult.Valid
                        override fun inferOutputs(inputs: List<sk.ainet.lang.tensor.ops.TensorSpec>): List<sk.ainet.lang.tensor.ops.TensorSpec> = listOf(spec)
                        override fun clone(newParameters: Map<String, Any>): sk.ainet.lang.tensor.ops.Operation = this
                        override fun serialize(): Map<String, Any> = emptyMap()
                    },
                    inputs = emptyList(),
                    outputs = listOf(spec)
                )
                graph.addNode(inputNode)
                // Wire edge from synthesized input to the operation's input port
                graph.addEdge(
                    GraphEdge(
                        id = "edge_${inputNodeId}_to_${currNodeId}_$inIdx",
                        source = inputNode,
                        destination = currNode,
                        sourceOutputIndex = 0,
                        destinationInputIndex = inIdx,
                        tensorSpec = spec
                    )
                )
            }
        }

        // Create edges between consecutive nodes based on simple sequence (legacy heuristic)
        for (i in 1 until _operations.size) {
            val prevOp = _operations[i - 1]
            val currOp = _operations[i]
            val prevNodeId = "${prevOp.operation.name}_${prevOp.timestamp}"
            val currNodeId = "${currOp.operation.name}_${currOp.timestamp}"
            val prevNode = nodeIdToNode[prevNodeId]!!
            val currNode = nodeIdToNode[currNodeId]!!

            if (prevNode.outputs.isNotEmpty() && currNode.inputs.isNotEmpty()) {
                val edge = GraphEdge(
                    id = "edge_${prevNodeId}_to_${currNodeId}",
                    source = prevNode,
                    destination = currNode,
                    tensorSpec = prevNode.outputs.first()
                )
                graph.addEdge(edge)
            }
        }

        return graph
    }
}

/**
 * Default implementation of TapeStack
 */
public class DefaultTapeStack : TapeStack {

    private val _tapes = mutableListOf<ExecutionTape>()

    override val currentTape: ExecutionTape? get() = _tapes.lastOrNull()
    override val tapes: List<ExecutionTape> get() = _tapes.toList()

    override fun pushTape(tape: ExecutionTape) {
        _tapes.add(tape)
    }

    override fun popTape(): ExecutionTape? {
        return if (_tapes.isNotEmpty()) {
            _tapes.removeAt(_tapes.size - 1)
        } else {
            null
        }
    }

    override fun clear() {
        _tapes.clear()
    }

    override fun isRecording(): Boolean {
        return _tapes.any { it.isRecording }
    }
}

/**
 * Default implementation of GradientTape
 */
public class DefaultGradientTape(
    override val computeGradients: Boolean = true
) : DefaultExecutionTape(), GradientTape, DifferentiableTensorOps<DType, Any> {

    private val watchedTensors = mutableSetOf<String>() // Using string IDs for simplicity

    /**
     * When > 0, recordTrace() skips recording backward ops.
     * Used by CustomFunction to prevent internal ops from being recorded
     * (the custom backward handles the entire gradient computation).
     */
    private var suppressCount: Int = 0

    /** Suppress recording of backward ops (internal ops won't be tracked). */
    public fun suppressRecording() { suppressCount++ }

    /** Resume recording of backward ops. */
    public fun resumeRecording() { suppressCount-- }

    private data class BackwardOp<T : DType, V>(
        val inputs: List<Tensor<T, V>>,
        val output: Tensor<T, V>,
        val backward: (upstream: Tensor<T, V>) -> List<Tensor<T, V>?>
    )

    private val backwardOps = mutableListOf<BackwardOp<*, *>>()

    override fun <T : DType, V> computeGradients(
        targets: List<Tensor<T, V>>,
        sources: List<Tensor<T, V>>
    ): Map<Tensor<T, V>, Tensor<T, V>> {
        if (!computeGradients) return emptyMap()
        if (_recordingStrategy is sk.ainet.tape.NoOpRecordingStrategy) return emptyMap()
        val prevStrategy = _recordingStrategy
        _recordingStrategy = sk.ainet.tape.NoOpRecordingStrategy()
        try {
            val gradMap = mutableMapOf<String, Tensor<*, *>>() // Key by Tensor ID

            // Seed target gradients with 1s
            targets.forEach { t ->
                @Suppress("UNCHECKED_CAST")
                val seeded = onesLike(t) as Tensor<T, V>
                val ref = session.refOf(t)
                gradMap[ref.id] = seeded
            }

            backwardOps.asReversed().forEach { op ->
                val outRef = session.refOf(op.output)
                @Suppress("UNCHECKED_CAST")
                val upstream = gradMap[outRef.id] as Tensor<DType, Any>? ?: return@forEach

                @Suppress("UNCHECKED_CAST")
                val castOp = op as BackwardOp<DType, Any>
                val inputGrads = castOp.backward(upstream)
                castOp.inputs.zip(inputGrads).forEach { (input, g) ->
                    if (g == null) return@forEach
                    val inRef = session.refOf(input)
                    @Suppress("UNCHECKED_CAST")
                    val prev = gradMap[inRef.id] as Tensor<DType, Any>?
                    val accum = prev?.let { opsFor(input).add(it, g) } ?: g
                    gradMap[inRef.id] = accum
                }
            }

            // Populate tensor grad slots for convenience
            gradMap.forEach { (id, g) ->
                val t = session.resolve(id)
                if (t != null) {
                    @Suppress("UNCHECKED_CAST")
                    (t as Tensor<DType, Any>).accumulateGrad(g as Tensor<DType, Any>)
                }
            }

            // Ensure requested sources have a non-null grad set on the tensor, even if zero.
            // Some callers (tests) read Tensor.grad directly instead of using the returned map.
            sources.forEach { src ->
                val ref = session.refOf(src)
                @Suppress("UNCHECKED_CAST")
                val g = (gradMap[ref.id] as Tensor<T, V>?) ?: zerosLike(src)
                // Only accumulate explicitly if it wasn't already set through gradMap loop
                if (gradMap[ref.id] == null) {
                    @Suppress("UNCHECKED_CAST")
                    (src as Tensor<DType, Any>).accumulateGrad(g as Tensor<DType, Any>)
                }
            }

            return sources.associateWith { src ->
                @Suppress("UNCHECKED_CAST")
                (gradMap[session.refOf(src).id] as Tensor<T, V>?) ?: zerosLike(src)
            }
        } finally {
            _recordingStrategy = prevStrategy
        }
    }

    override fun <T : DType, V> watch(tensors: List<Tensor<T, V>>) {
        tensors.forEach { tensor ->
            val ref = session.refOf(tensor)
            watchedTensors.add(ref.id)
            // Ensure watched tensors also have requiresGrad true if they are to be sources
            if (computeGradients && !tensor.requiresGrad) {
                (tensor as? Tensor<DType, Any>)?.withRequiresGrad(true)
            }
        }
    }

    override fun <T : DType, V> stopWatching(tensors: List<Tensor<T, V>>) {
        tensors.forEach { tensor ->
            val ref = session.refOf(tensor)
            watchedTensors.remove(ref.id)
        }
    }

    override fun <T : DType, V> recordOperation(
        operation: sk.ainet.lang.tensor.ops.Operation,
        inputs: List<Tensor<T, V>>,
        outputs: List<Tensor<T, V>>
    ) {
        super.recordOperation(operation, inputs, outputs)
        if (!computeGradients || _recordingStrategy is sk.ainet.tape.NoOpRecordingStrategy) return
        val out = outputs.firstOrNull() ?: return
        if (!out.requiresGrad && inputs.none { it.requiresGrad }) return
        val backward = buildBackward(operation, inputs, out) ?: return
        backwardOps += backward
    }

    override fun recordTrace(trace: OpTrace) {
        if (!isRecording || _recordingStrategy is sk.ainet.tape.NoOpRecordingStrategy) return
        if (suppressCount > 0) return
        
        // Ensure tensors in trace are registered in our session
        // This is crucial for computeGradients to find them using its own session
        trace.inputs.forEach { id -> 
            session.resolve(id)?.let { session.refOf(it) }
        }
        trace.outputs.forEach { id ->
            session.resolve(id)?.let { session.refOf(it) }
        }

        val outputs = trace.outputs.mapNotNull { session.resolve(it) as? Tensor<DType, Any> }
        // Workaround for KSP bug in concat: inputs might be empty in OpTrace, check attributes
        val inputs = if (trace.opType == "concat" && trace.inputs.isEmpty()) {
            (trace.attributes["tensors"] as? List<*>)?.mapNotNull { it as? Tensor<DType, Any> } ?: emptyList()
        } else {
            trace.inputs.mapNotNull { session.resolve(it) as? Tensor<DType, Any> }
        }
        val out = outputs.firstOrNull() ?: return

        val anyInputRequiresGrad = inputs.any { it.requiresGrad }

        // Propagate requiresGrad to output if any input requires it.
        // For multi-output ops (split) propagate to every chunk so the user
        // can attach a loss to any of them.
        if (anyInputRequiresGrad) {
            outputs.forEach { o ->
                if (!o.requiresGrad) (o as? Tensor<DType, Any>)?.withRequiresGrad(true)
            }
        }

        // Special-case split: the standard "one backward per opTrace" shape
        // doesn't fit because each chunk is its own tensor with its own
        // upstream gradient. Register one backward op per chunk; each
        // contributes a sparse input grad (zero everywhere except the slice
        // it produced). Standard tape accumulation concats them naturally.
        if (trace.opType == "split" && outputs.size > 1 && anyInputRequiresGrad) {
            registerSplitBackwards(trace, inputs[0], outputs)
            return
        }

        if (!out.requiresGrad) {
            return
        }

        val backward = buildBackwardFromTrace(trace, inputs, out) ?: return
        backwardOps += backward
    }

    private fun registerSplitBackwards(
        trace: OpTrace,
        input: Tensor<DType, Any>,
        outputs: List<Tensor<DType, Any>>,
    ) {
        val splitSize = (trace.attributes["splitSize"] as? Number)?.toInt() ?: return
        val dim = (trace.attributes["dim"] as? Number)?.toInt() ?: 0
        outputs.forEachIndexed { chunkIndex, chunkOut ->
            val offset = chunkIndex * splitSize
            backwardOps += BackwardOp(listOf(input), chunkOut) { upstream ->
                val grad = zerosLike(input)
                scatterAlongDim(grad, upstream, dim, offset)
                listOf<Tensor<DType, Any>?>(grad)
            }
        }
    }

    /**
     * Copy every element of [src] into [dest] at position `[offset, offset + src.shape[dim])`
     * along [dim], leaving the rest of [dest] untouched. Used by the split
     * backward to scatter each chunk's upstream gradient back into the right
     * region of the input gradient.
     */
    private fun scatterAlongDim(
        dest: Tensor<DType, Any>,
        src: Tensor<DType, Any>,
        dim: Int,
        offset: Int,
    ) {
        val destDims = dest.shape.dimensions
        val srcDims = src.shape.dimensions
        val rank = destDims.size
        val destIdx = IntArray(rank)
        val srcIdx = IntArray(rank)
        fun walk(d: Int) {
            if (d == rank) {
                @Suppress("UNCHECKED_CAST")
                dest.data.set(*destIdx, value = src.data.get(*srcIdx) as Any)
                return
            }
            val len = if (d == dim) srcDims[dim] else destDims[d]
            for (i in 0 until len) {
                srcIdx[d] = i
                destIdx[d] = if (d == dim) i + offset else i
                walk(d + 1)
            }
        }
        walk(0)
    }

    override fun addBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(matchShape(upstream, inputs[0]), matchShape(upstream, inputs[1]))

    override fun subtractBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(matchShape(upstream, inputs[0]), matchShape(opsFor(upstream).mulScalar(upstream, -1), inputs[1]))

    override fun multiplyBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(matchShape(opsFor(upstream).multiply(upstream, inputs[1]), inputs[0]), matchShape(opsFor(upstream).multiply(upstream, inputs[0]), inputs[1]))

    override fun divideBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val ga = matchShape(opsFor(upstream).divide(upstream, inputs[1]), inputs[0])
        val bSquared = opsFor(upstream).multiply(inputs[1], inputs[1])
        val gbRaw = opsFor(upstream).multiply(upstream, inputs[0]).let { tmp -> opsFor(upstream).divide(tmp, bSquared) }
        val gb = matchShape(opsFor(upstream).mulScalar(gbRaw, -1), inputs[1])
        return listOf(ga, gb)
    }

    // a - floor(a / b) * b: the quotient is constant almost everywhere, so the gradient is 1 for
    // the dividend and minus the whole quotient for the divisor.
    override fun remainderBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val ops = opsFor(upstream)
        val quotient = ops.floor(ops.divide(inputs[0], inputs[1]))
        return listOf(
            matchShape(upstream, inputs[0]),
            matchShape(ops.mulScalar(ops.multiply(upstream, quotient), -1), inputs[1]),
        )
    }

    // The same with the quotient cut toward zero: trunc(q) = sign(q) * floor(|q|).
    override fun fmodBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val ops = opsFor(upstream)
        val exact = ops.divide(inputs[0], inputs[1])
        val quotient = ops.multiply(ops.sign(exact), ops.floor(ops.abs(exact)))
        return listOf(
            matchShape(upstream, inputs[0]),
            matchShape(ops.mulScalar(ops.multiply(upstream, quotient), -1), inputs[1]),
        )
    }

    override fun addScalarBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(matchShape(upstream, inputs[0]))

    override fun subScalarBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(matchShape(upstream, inputs[0]))

    override fun mulScalarBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val b = attrAsNumber(attributes, "b", 1.0)
        return listOf(matchShape(opsFor(upstream).mulScalar(upstream, b), inputs[0]))
    }

    override fun divScalarBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val b = attrAsNumber(attributes, "b", 1.0)
        return listOf(matchShape(opsFor(upstream).divScalar(upstream, b), inputs[0]))
    }

    override fun rsubScalarBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(matchShape(opsFor(upstream).mulScalar(upstream, -1), inputs[0]))

    override fun rdivScalarBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val a = attrAsNumber(attributes, "a", 1.0)
        val bSquared = opsFor(upstream).multiply(inputs[0], inputs[0])
        val gbRaw = opsFor(upstream).mulScalar(upstream, a).let { tmp -> opsFor(upstream).divide(tmp, bSquared) }
        val gb = matchShape(opsFor(upstream).mulScalar(gbRaw, -1), inputs[0])
        return listOf(gb)
    }

    override fun matmulBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val a = inputs[0]; val b = inputs[1]
        
        // Handle vector-matrix matmul if a or b is rank 1 by unsqueezing
        val a2d = if (a.rank == 1) opsFor(a).unsqueeze(a, 0) else a
        val b2d = if (b.rank == 1) opsFor(b).unsqueeze(b, 1) else b
        val upstream2d = if (upstream.rank == 1) {
            if (a.rank == 1) opsFor(upstream).unsqueeze(upstream, 0)
            else opsFor(upstream).unsqueeze(upstream, 1)
        } else upstream

        val bT = opsFor(b2d).transpose(b2d)
        
        val ga2d = opsFor(upstream2d).matmul(upstream2d, bT)
        val gb = flattenedWeightGradient(a, b, upstream, opsFor(upstream)) ?: matchShape(opsFor(upstream2d).matmul(opsFor(a2d).transpose(a2d), upstream2d), b)

        val ga = matchShape(ga2d, a)

        return listOf(ga, gb)
    }

    override fun transposeBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(opsFor(upstream).transpose(upstream))

    override fun permuteBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Gradient of permute(t, axes) is permute(upstream, inverseAxes)
        // where inverseAxes[axes[i]] = i. The trace records axes as a List<Int> (axes.toList()).
        val axes = when (val a = attributes["axes"]) {
            is IntArray -> a
            is List<*> -> IntArray(a.size) { (a[it] as Number).toInt() }
            else -> error("permuteBackward: missing 'axes' attribute")
        }
        val inverse = IntArray(axes.size)
        for (i in axes.indices) inverse[axes[i]] = i
        return listOf(opsFor(upstream).permute(upstream, inverse))
    }

    override fun reluBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(reluGrad(upstream, inputs[0], output))

    override fun sumBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val dim = (attributes["dim"] as? Int) ?: -1
        return listOf(sumGrad(upstream, inputs[0], dim))
    }

    override fun cumSumBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(cumSumGrad(upstream, (attributes["dim"] as Number).toInt()))

    override fun prodBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> =
        listOf(prodGrad(upstream, inputs[0], attributes["dim"] as? Int))

    override fun meanBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val dim = (attributes["dim"] as? Int) ?: -1
        return listOf(meanGrad(upstream, inputs[0], dim))
    }

    override fun softmaxBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val dim = (attributes["dim"] as? Int) ?: (output.rank - 1)
        return listOf(softmaxGrad(upstream, output, dim))
    }

    override fun logSoftmaxBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val dim = (attributes["dim"] as? Int) ?: (output.rank - 1)
        return listOf(logSoftmaxGrad(upstream, output, dim))
    }

    override fun conv1dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val input = inputs[0]
        val weight = inputs[1]
        val bias = inputs.getOrNull(2)
        val stride = (attributes["stride"] as? Number)?.toInt() ?: 1
        val padding = (attributes["padding"] as? Number)?.toInt() ?: 0
        val dilation = (attributes["dilation"] as? Number)?.toInt() ?: 1
        val groups = (attributes["groups"] as? Number)?.toInt() ?: 1
        return conv1dGrads(upstream, input, weight, bias, stride, padding, dilation, groups)
    }

    override fun powBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // c = a^b
        //   ∂c/∂a = b * a^(b-1) * upstream
        //   ∂c/∂b = a^b * log(a) * upstream   (note: log(a) is undefined for a <= 0)
        val a = inputs[0]
        val b = inputs[1]
        val ops = opsFor(a)
        // ∂c/∂a = b * a^(b-1) * upstream
        // Compute a^(b-1) via a^b / a = output / a (cheaper, reuses cached output).
        val aPowBMinus1 = ops.divide(output, a)
        val dA = ops.multiply(upstream, ops.multiply(b, aPowBMinus1))
        // ∂c/∂b = output * log(a) * upstream
        val logA = ops.log(a)
        val dB = ops.multiply(upstream, ops.multiply(output, logA))
        return listOf(dA, dB)
    }

    override fun powScalarBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // c = a^n (n is the scalar exponent — stashed by KSP as "n" String,
        // by RecordingTensorOpsDecorator as "scalar_exponent" Number).
        //   ∂c/∂a = n * a^(n-1) * upstream
        // n isn't differentiable — single-input op, single-output gradient.
        val a = inputs[0]
        val nRaw = attributes["n"] ?: attributes["scalar_exponent"]
            ?: error("powScalarBackward requires attributes['n'] or ['scalar_exponent']; got attrs=$attributes")
        val n = when (nRaw) {
            is Number -> nRaw.toFloat()
            is String -> nRaw.toFloat()
            else -> error("powScalarBackward: unexpected exponent type ${nRaw::class}")
        }
        val ops = opsFor(a)
        // a^(n-1) — compute directly (cheaper than output / a which has a 0-divide
        // hazard when a contains zeros and n > 0).
        val aPowNMinus1 = ops.powScalar(a, n - 1f)
        val dA = ops.mulScalar(ops.multiply(upstream, aPowNMinus1), n)
        return listOf(dA)
    }

    override fun logBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // ∂log(a)/∂a = 1/a, so da = upstream / a.
        val a = inputs[0]
        return listOf(opsFor(a).divide(upstream, a))
    }

    override fun log2Backward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // ∂log2(a)/∂a = 1/(a · ln 2), so da = upstream / (a · ln 2).
        val a = inputs[0]
        val ops = opsFor(a)
        val gradAOverA = ops.divide(upstream, a)
        return listOf(ops.divScalar(gradAOverA, kotlin.math.ln(2.0)))
    }

    override fun log10Backward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // ∂log10(a)/∂a = 1/(a · ln 10).
        val a = inputs[0]
        val ops = opsFor(a)
        val gradAOverA = ops.divide(upstream, a)
        return listOf(ops.divScalar(gradAOverA, kotlin.math.ln(10.0)))
    }

    override fun conv2dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val input = inputs[0]
        val weight = inputs[1]
        val bias = inputs.getOrNull(2)
        val stride = pair2(attributes["stride"], 1)
        val padding = pair2(attributes["padding"], 0)
        val dilation = pair2(attributes["dilation"], 1)
        val groups = (attributes["groups"] as? Number)?.toInt() ?: 1
        return conv2dGrads(upstream, input, weight, bias, stride, padding, dilation, groups)
    }

    override fun conv3dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val input = inputs[0]
        val weight = inputs[1]
        val bias = inputs.getOrNull(2)
        val stride = triple3(attributes["stride"], 1)
        val padding = triple3(attributes["padding"], 0)
        val dilation = triple3(attributes["dilation"], 1)
        val groups = (attributes["groups"] as? Number)?.toInt() ?: 1
        return conv3dGrads(upstream, input, weight, bias, stride, padding, dilation, groups)
    }

    override fun maxPool2dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val input = inputs[0]
        val kernel = pair2(attributes["kernelSize"], 1)
        val stride = pair2(attributes["stride"], 1)
        val padding = pair2(attributes["padding"], 0)
        return listOf(maxPool2dGrad(upstream, input, kernel, stride, padding))
    }

    override fun avgPool2dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val input = inputs[0]
        val kernel = pair2(attributes["kernelSize"], 1)
        val stride = pair2(attributes["stride"], 1)
        val padding = pair2(attributes["padding"], 0)
        val countIncludePad = (attributes["countIncludePad"] as? Boolean) ?: true
        return listOf(avgPool2dGrad(upstream, input, kernel, stride, padding, countIncludePad))
    }

    override fun upsample2dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val input = inputs[0]
        val scale = pair2(attributes["scale"], 1)
        val mode = (attributes["mode"] as? String) ?: "Nearest"
        val alignCorners = (attributes["alignCorners"] as? Boolean) ?: false
        return listOf(upsample2dGrad(upstream, input, scale, mode, alignCorners))
    }

    override fun leakyReluBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val negativeSlope = (attributes["negativeSlope"] as? Float) ?: 0.01f
        return listOf(leakyReluGrad(upstream, inputs[0], output, negativeSlope))
    }

    override fun eluBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val alpha = (attributes["alpha"] as? Float) ?: 1.0f
        return listOf(eluGrad(upstream, inputs[0], output, alpha))
    }

    override fun reshapeBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> = listOf(opsFor(upstream).reshape(upstream, inputs[0].shape))
    override fun flattenBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> = listOf(opsFor(upstream).reshape(upstream, inputs[0].shape))
    
    override fun concatBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val rawDim = (attributes["dim"] as? Int) ?: 0
        val dim = if (rawDim < 0) upstream.shape.rank + rawDim else rawDim
        // Each input's gradient is its own slice of the upstream along `dim`, at the offset where
        // the forward placed it. `narrow` takes any slice length, so inputs of different sizes
        // along `dim` get the right slice (splitting the upstream by one input's size and
        // indexing `offset / size` only worked when every input had the same size).
        var offset = 0
        return inputs.map { input ->
            val size = input.shape[dim]
            val grad = if (size == 0) null else opsFor(upstream).narrow(upstream, dim, offset, size)
            offset += size
            grad
        }
    }

    override fun splitBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Unused: split's per-chunk backwards are registered directly by
        // recordTrace via registerSplitBackwards, because a single
        // BackwardOp(output=...) can't carry N upstream gradients.
        // Kept here only to satisfy the DifferentiableTensorOps interface.
        return listOf(null)
    }
    // squeeze only drops size-1 axes, so the gradient is the upstream laid out in the input's
    // shape — whichever axes `dim = null` removed (unsqueezing dim 0 alone got the shape wrong).
    override fun squeezeBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> = listOf(opsFor(upstream).reshape(upstream, inputs[0].shape))
    override fun unsqueezeBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> = listOf(opsFor(upstream).squeeze(upstream, (attributes["dim"] as? Int) ?: 0))
    override fun sigmoidBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x)) = output * (1 - output)
        val oneMinusOutput = opsFor(output).rsubScalar(1.0, output)
        val grad = opsFor(upstream).multiply(upstream, opsFor(output).multiply(output, oneMinusOutput))
        return listOf(grad)
    }

    override fun tanhBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(tanh(x))/dx = 1 - tanh(x)^2 = 1 - output^2
        val oneMinusSquare = opsFor(output).rsubScalar(1.0, opsFor(output).multiply(output, output))
        val grad = opsFor(upstream).multiply(upstream, oneMinusSquare)
        return listOf(grad)
    }

    override fun siluBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // silu(x) = x * sigmoid(x)
        // d(silu(x))/dx = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x)) = sigmoid(x) + silu(x) * (1 - sigmoid(x))
        val x = inputs[0]
        val sigX = opsFor(x).sigmoid(x)
        val oneMinusSigX = opsFor(sigX).rsubScalar(1.0, sigX)
        val gradX = opsFor(sigX).add(sigX, opsFor(output).multiply(output, oneMinusSigX))
        val grad = opsFor(upstream).multiply(upstream, gradX)
        return listOf(grad)
    }

    override fun geluBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val approximate = attributes["approximate"] as? Boolean ?: true
        if (!approximate) {
            // Exact form: GELU(x) = x · Φ(x) with Φ(x) = 0.5 · (1 + erf(x / √2))
            // dGELU/dx = Φ(x) + x · φ(x), φ(x) = exp(−x² / 2) / √(2π)
            val x = inputs[0]
            val ops = opsFor(x)
            val cdf = ops.mulScalar(ops.addScalar(ops.erf(ops.mulScalar(x, 0.7071067811865476)), 1.0), 0.5)
            val pdf = ops.mulScalar(ops.exp(ops.mulScalar(ops.multiply(x, x), -0.5)), 0.3989422804014327)
            val gradX = ops.add(cdf, ops.multiply(x, pdf))
            return listOf(ops.multiply(upstream, gradX))
        }
        // GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
        // dGELU(x)/dx = 0.5 * (1 + erf(x / sqrt(2))) + (x / sqrt(2*pi)) * exp(-x^2 / 2)
        // Using approximation:
        // GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        // dGELU/dx ≈ 0.5 * (1 + tanh(h)) + 0.5 * x * (1 - tanh^2(h)) * (sqrt(2/pi) * (1 + 3 * 0.044715 * x^2))
        // where h = sqrt(2/pi) * (x + 0.044715 * x^3)

        val x = inputs[0]
        val sqrt2overPi = 0.7978845608
        val coeff = 0.044715

        val x2 = opsFor(x).multiply(x, x)
        val x3 = opsFor(x).multiply(x2, x)
        val inner = opsFor(x).mulScalar(opsFor(x).add(x, opsFor(x3).mulScalar(x3, coeff)), sqrt2overPi)

        // Since we don't have tanh yet, we can use: tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
        // or just use a simpler approximation if tanh is missing.
        // Actually, let's implement a simple tanh using sigmoid if possible.
        // tanh(x) = 2 * sigmoid(2x) - 1
        fun tanh(v: Tensor<DType, Any>): Tensor<DType, Any> {
            val s = opsFor(v).sigmoid(opsFor(v).mulScalar(v, 2.0))
            return opsFor(v).subScalar(opsFor(v).mulScalar(s, 2.0), 1.0)
        }

        val th = tanh(inner)
        val term1 = opsFor(th).addScalar(th, 1.0).ops.mulScalar(opsFor(th).addScalar(th, 1.0), 0.5)

        val sech2 = opsFor(th).rsubScalar(1.0, opsFor(th).multiply(th, th))
        val dInner = opsFor(x).mulScalar(opsFor(x).addScalar(opsFor(x2).mulScalar(x2, 3.0 * coeff), 1.0), sqrt2overPi)
        val term2 = opsFor(x).mulScalar(opsFor(x).multiply(x, opsFor(sech2).multiply(sech2, dInner)), 0.5)

        val gradX = opsFor(term1).add(term1, term2)
        return listOf(opsFor(upstream).multiply(upstream, gradX))
    }

    override fun varianceBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Biased variance: var(x) = E[(x - E[x])^2];  d(var)/dx = (2/N)(x - E[x]).
        // Both the mean and the upstream gradient carry the reduced shape, so
        // they are expanded back over the reduced axis before combining —
        // otherwise the subtract/multiply cannot broadcast for rank >= 2.
        val x = inputs[0]
        val nd = (attributes["dim"] as? Int)?.let { if (it < 0) it + x.rank else it }

        val meanX = opsFor(x).mean(x, nd)
        val meanKeep = if (nd != null) opsFor(x).unsqueeze(meanX, nd) else meanX
        val diff = opsFor(x).subtract(x, meanKeep)

        val n = (if (nd != null) x.shape[nd] else x.shape.volume).coerceAtLeast(1)
        val gradX = opsFor(diff).mulScalar(diff, 2.0 / n)

        val upstreamFull = broadcastToInput(upstream, x, nd)
        return listOf(opsFor(gradX).multiply(gradX, upstreamFull))
    }

    override fun sqrtBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(sqrt(x))/dx = 1 / (2 * sqrt(x)) = 1 / (2 * output)
        val twoOutput = opsFor(output).mulScalar(output, 2.0)
        val gradX = opsFor(upstream).divide(upstream, twoOutput)
        return listOf(gradX)
    }

    override fun absBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d|x|/dx = sign(x) (0 at x=0 by convention)
        return listOf(absGrad(upstream, inputs[0]))
    }

    override fun clampBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val minVal = (attributes["minVal"] as? Float) ?: Float.NEGATIVE_INFINITY
        val maxVal = (attributes["maxVal"] as? Float) ?: Float.POSITIVE_INFINITY
        return listOf(clampGrad(upstream, inputs[0], minVal, maxVal))
    }

    override fun narrowBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Backward of narrow: scatter upstream gradient into a zeros tensor at the sliced position
        val input = inputs[0]
        val dim = attributes["dim"] as Int
        val start = attributes["start"] as Int
        val actualDim = if (dim < 0) input.shape.rank + dim else dim
        val gradOut = zerosLike(input)
        val dims = upstream.shape.dimensions
        val idx = IntArray(dims.size)
        fun fill(pos: Int) {
            if (pos == dims.size) {
                val dstIdx = idx.copyOf()
                dstIdx[actualDim] = dstIdx[actualDim] + start
                gradOut.data.set(*dstIdx, value = upstream.data.get(*idx))
                return
            }
            for (i in 0 until dims[pos]) {
                idx[pos] = i
                fill(pos + 1)
            }
        }
        fill(0)
        return listOf(gradOut)
    }

    override fun pad2dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Backward of pad2d: extract the non-padded region from upstream gradient
        val input = inputs[0]
        val padTop = attributes["padTop"] as Int
        val padLeft = attributes["padLeft"] as Int
        // narrow is the inverse of pad: extract the original region
        val ops = opsFor(input)
        return listOf(ops.narrow(ops.narrow(upstream, 2, padTop, input.shape.dimensions[2]), 3, padLeft, input.shape.dimensions[3]))
    }

    override fun expBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(exp(x))/dx = exp(x) = output
        return listOf(opsFor(upstream).multiply(upstream, output))
    }

    override fun expm1Backward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(expm1(x))/dx = exp(x) = output + 1
        val ops = opsFor(upstream)
        val expX = ops.addScalar(output, 1f)
        return listOf(ops.multiply(upstream, expX))
    }

    override fun log1pBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(log1p(x))/dx = 1 / (1 + x)
        val ops = opsFor(upstream)
        return listOf(ops.divide(upstream, ops.addScalar(inputs[0], 1f)))
    }

    override fun stopGradientBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // The result is a constant for the backward pass: nothing goes back to the input.
        return listOf(null)
    }

    override fun erfBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(erf(x))/dx = (2 / √π) · exp(−x²)
        val x = inputs[0]
        val ops = opsFor(x)
        val gradX = ops.mulScalar(ops.exp(ops.mulScalar(ops.multiply(x, x), -1.0)), 1.1283791670955126)
        return listOf(ops.multiply(upstream, gradX))
    }

    /**
     * The attention adjoint (#1384). With `S = s·Q·Kᵀ + M`, `P = softmax(S)`, `O = P·V`:
     *
     * ```
     * dV = Pᵀ·dO          dP = dO·Vᵀ          dS = P ⊙ (dP − rowsum(dP ⊙ P))
     * dQ = s·dS·K         dK = s·dSᵀ·Q        dM = dS, summed to the mask's shape
     * ```
     *
     * `P` is recomputed instead of stored. Everything runs in a rank-5 layout
     * `[batch, kvHeads, nRep, seqQ, …]`: grouped-query K/V (`[batch, kvHeads, 1, …]`) broadcast
     * against the `nRep` query heads of their group in `matmul`, and their gradients come back
     * through one `sum` over the `nRep` axis. The structural rules (causal, window, key padding)
     * are rebuilt from [AttentionMask.additive], the definition the forward kernel reads, so a
     * masked score has `P = 0` and therefore exactly zero gradient; the dense mask is added on top,
     * trailing-aligned like the forward. `keyLengths` is integer and gets no gradient.
     *
     * A query row whose rules leave no attended key (#1572) is the exception to `P = 0`: every score
     * of the row is [AttentionMask.MASKED], so `P` is uniform over all keys and the output is the
     * mean of the value rows. That output does not depend on `Q`, `K` or the dense mask, so `dS` of
     * such a row is set to zero; `dV` keeps the uniform weights, as the forward uses them.
     */
    override fun scaledDotProductAttentionBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val layout = ScaledDotProductAttentionOperation.operandLayout(inputs.size, attributes)
        val q = inputs[0]; val k = inputs[1]; val v = inputs[2]
        val mask = layout.maskIndex?.let { inputs[it] }
        val lengths = layout.lengthsIndex?.let { inputs[it] }
        val causal = when (val c = attributes["causal"]) { is Boolean -> c; is String -> c.toBoolean(); else -> false }
        val window = (attributes["window"] as? Number)?.toInt() ?: 0
        val rightContext = (attributes["rightContext"] as? Number)?.toInt() ?: 0
        val ops = opsFor(q)

        val batch = q.shape[0]; val heads = q.shape[1]; val seqQ = q.shape[2]; val headDim = q.shape[3]
        val kvHeads = k.shape[1]; val seqKV = k.shape[2]
        val nRep = heads / kvHeads
        val scaleAttr = (attributes["scale"] as? Number)?.toFloat() ?: 0f
        val scale = if (scaleAttr == 0f) (1.0 / sqrt(headDim.toDouble())).toFloat() else scaleAttr
        val lastTwo = intArrayOf(0, 1, 2, 4, 3)

        val q5 = ops.reshape(q, Shape(batch, kvHeads, nRep, seqQ, headDim))
        val k5 = ops.reshape(k, Shape(batch, kvHeads, 1, seqKV, headDim))
        val v5 = ops.reshape(v, Shape(batch, kvHeads, 1, seqKV, headDim))
        val dO5 = ops.reshape(upstream, Shape(batch, kvHeads, nRep, seqQ, headDim))

        var rowKeep: Tensor<DType, Any>? = null
        // S = s·Q·Kᵀ + structural mask + dense mask, then P = softmax(S)
        var scores = ops.mulScalar(ops.matmul(q5, ops.permute(k5, lastTwo)), scale)
        if (causal || window > 0 || lengths != null) {
            val lens = lengths?.let { t -> IntArray(batch) { b -> (t.data.get(b) as Number).toInt() } }
            val additive = AttentionMask.additive(batch, seqQ, seqKV, causal, window, rightContext, lens)
            @Suppress("UNCHECKED_CAST")
            val data = DenseFloatArrayTensorData<DType>(Shape(batch, 1, 1, seqQ, seqKV), additive) as TensorData<DType, Any>
            scores = ops.add(scores, OpsBoundTensor.fromData(data, q.dtype, ops))
            // A query row with no attended key: 1 keeps the row's dS, 0 drops it (see the KDoc).
            val keep = FloatArray(batch * seqQ) { i ->
                val length = lens?.get(i / seqQ) ?: seqKV
                if (AttentionMask.keyRange(i % seqQ, seqQ, seqKV, causal, window, rightContext, length).isEmpty()) 0f else 1f
            }
            if (keep.any { it == 0f }) {
                @Suppress("UNCHECKED_CAST")
                val keepData = DenseFloatArrayTensorData<DType>(Shape(batch, 1, 1, seqQ, 1), keep) as TensorData<DType, Any>
                rowKeep = OpsBoundTensor.fromData(keepData, q.dtype, ops)
            }
        }
        val mask5 = mask?.let { ops.reshape(it, sdpaMaskShape5(it.shape, heads, kvHeads, nRep)) }
        if (mask5 != null) scores = ops.add(scores, mask5)
        val p = ops.softmax(scores, 4)

        val dV5 = ops.sum(ops.matmul(ops.permute(p, lastTwo), dO5), 2)
        val dP = ops.matmul(dO5, ops.permute(v5, lastTwo))
        val dS = softmaxGrad(dP, p, 4).let { g -> rowKeep?.let { ops.multiply(g, it) } ?: g }
        val dQ5 = ops.mulScalar(ops.matmul(dS, k5), scale)
        val dK5 = ops.mulScalar(ops.sum(ops.matmul(ops.permute(dS, lastTwo), q5), 2), scale)

        val grads = arrayOfNulls<Tensor<DType, Any>>(inputs.size)
        grads[0] = ops.reshape(dQ5, q.shape)
        grads[1] = ops.reshape(dK5, k.shape)
        grads[2] = ops.reshape(dV5, v.shape)
        if (mask != null && mask5 != null) {
            grads[layout.maskIndex!!] = ops.reshape(sumToShape(dS, mask5.shape), mask.shape)
        }
        return grads.toList()
    }

    /**
     * The rank-5 view of an SDPA dense mask, trailing-aligned to `[batch | 1, heads | kvHeads | 1, seqQ | 1, seqKV | 1]`
     * as the forward broadcasts it: the head axis splits into `[kvHeads, nRep]`, `[kvHeads, 1]` or `[1, 1]`.
     */
    private fun sdpaMaskShape5(mask: Shape, heads: Int, kvHeads: Int, nRep: Int): Shape {
        val d = mask.dimensions
        require(d.size <= 4) { "SDPA mask rank ${d.size} > 4" }
        val padded = IntArray(4) { i -> val j = i - (4 - d.size); if (j >= 0) d[j] else 1 }
        val (h0, h1) = when (padded[1]) {
            1 -> 1 to 1
            kvHeads -> kvHeads to 1
            heads -> kvHeads to nRep
            else -> throw IllegalArgumentException("SDPA mask head dimension ${padded[1]} is neither 1, kvHeads ($kvHeads) nor heads ($heads)")
        }
        return Shape(padded[0], h0, h1, padded[2], padded[3])
    }

    /** Sum [t] over every axis where [target] is 1 and [t] is not; same rank in and out. */
    private fun <T : DType, V> sumToShape(t: Tensor<T, V>, target: Shape): Tensor<T, V> {
        var g = t
        for (i in target.dimensions.indices) {
            if (target.dimensions[i] == 1 && g.shape.dimensions[i] != 1) g = opsFor(g).unsqueeze(opsFor(g).sum(g, i), i)
        }
        return g
    }

    override fun sinBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(sin(x))/dx = cos(x)
        val x = inputs[0]
        return listOf(opsFor(upstream).multiply(upstream, opsFor(x).cos(x)))
    }

    override fun cosBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(cos(x))/dx = -sin(x)
        val x = inputs[0]
        val negSin = opsFor(x).mulScalar(opsFor(x).sin(x), -1.0)
        return listOf(opsFor(upstream).multiply(upstream, negSin))
    }

    override fun trilBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // tril zeroes the strict upper triangle; the gradient keeps the same lower-triangular region.
        val k = (attributes["k"] as? Int) ?: 0
        return listOf(opsFor(upstream).tril(upstream, k))
    }

    override fun whereBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // The gradient goes to the branch that was chosen and is zero in the other one. The
        // condition is boolean and has none.
        @Suppress("UNCHECKED_CAST")
        val condition = inputs[0] as Tensor<Bool, Boolean>
        val ops = opsFor(upstream)
        val zeros = zerosWhateverIn(upstream)
        return listOf(
            null,
            matchShape(ops.where(condition, upstream, zeros), inputs[1]),
            matchShape(ops.where(condition, zeros, upstream), inputs[2]),
        )
    }

    override fun convertBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // d(convert)/dx is taken as the identity: the rounding of a narrowing cast is passed
        // straight through. The gradient goes back in the source dtype, so a gradient entering
        // an FP16 / BF16 region is itself rounded to that format, as the forward values are.
        val input = inputs[0]
        // A backend may return its input for a same-dtype cast. That call is still recorded,
        // with one tensor as both input and output; a gradient for it would be added to itself.
        if (session.refOf(input).id == session.refOf(output).id) return listOf(null)
        val sourceType = floatDTypeOf(input) ?: return listOf(null)
        if (floatDTypeOf(output) == null) return listOf(null)
        return listOf(opsFor(upstream).convert(upstream, sourceType))
    }

    override fun fakeQuantizeBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Rounding onto the grid has a zero gradient almost everywhere, which would stop all
        // training in front of the op. The gradient is handed through unchanged instead
        // (straight-through estimate), as for the rounding of a narrowing `convert`.
        return listOf(upstream)
    }

    /** The dtype instance of a floating-point tensor that `convert` can target, else `null`. */
    private fun floatDTypeOf(tensor: Tensor<DType, Any>): DType? = when (tensor.dtype) {
        sk.ainet.lang.types.FP32::class -> sk.ainet.lang.types.FP32
        sk.ainet.lang.types.FP16::class -> sk.ainet.lang.types.FP16
        sk.ainet.lang.types.BF16::class -> sk.ainet.lang.types.BF16
        else -> null
    }

    override fun gatherBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // gather(input[vocab,emb], indices, dim=0) -> backward scatter-adds upstream rows into the gathered rows.
        // Differentiable w.r.t. input only; indices gradient is null.
        val input = inputs[0]
        val indices = inputs[1]
        val gradInput = zerosLike(input)
        val numIndices = indices.volume
        // indices.data[it] requires exactly one coordinate per dimension (arity check in
        // calcFlatIndex), so it only works when indices is rank 1. copyToFloatArray() unravels
        // the flat position for us and reads correctly for any indices rank (e.g. a batched
        // [B,T] token-id lookup).
        val indexFloats = indices.data.copyToFloatArray()
        val indexList = IntArray(numIndices) { indexFloats[it].toInt() }
        fun rowOf(outIdx: IntArray): Int {
            val flatIdx = if (outIdx.size == 2) outIdx[0] else {
                var flat = 0
                for (d in 0 until outIdx.size - 1) {
                    flat = flat * (if (d < indices.rank) indices.shape[d] else 1) + outIdx[d]
                }
                flat
            }
            return indexList[flatIdx]
        }
        val upDims = upstream.shape.dimensions
        val outIdx = IntArray(upDims.size)
        val srcIdx = IntArray(2)
        fun walk(d: Int) {
            if (d == upDims.size) {
                srcIdx[0] = rowOf(outIdx)
                srcIdx[1] = outIdx[upDims.size - 1]
                accumulateAt(gradInput, srcIdx, upstream, outIdx)
                return
            }
            for (i in 0 until upDims[d]) { outIdx[d] = i; walk(d + 1) }
        }
        walk(0)
        return listOf(gradInput, null)
    }

    /**
     * The values of an index tensor as 64-bit integers, in row-major order. Dense `Int64` data on
     * the heap is read from its array, asked of the view; other data through its floats, which
     * hold every position below 2^24 exactly.
     */
    private fun indexValues(indices: Tensor<*, *>): LongArray {
        val data = indices.data
        val count = indices.shape.volume
        val view = data.view
        val heap = view?.storage as? Storage.Heap
        val longs = heap?.longs
        if (view != null && heap != null && longs != null && view.format.isDense && view.isContiguous) {
            val start = heap.arrayOffset + view.layout.offsetElements.toInt()
            return longs.copyOfRange(start, start + count)
        }
        return data.copyToFloatArray().let { floats -> LongArray(count) { floats[it].toLong() } }
    }

    private fun indexTensor(shape: Shape, values: LongArray, ops: TensorOps): Tensor<DType, Any> {
        val data = indexData.fromLongArray<Int64, Long>(shape, Int64::class, values)
        @Suppress("UNCHECKED_CAST")
        return OpsBoundTensor.fromData(data, Int64::class, ops) as Tensor<DType, Any>
    }

    private val indexData = DenseTensorDataFactory()

    /**
     * Index rows for `scatterNd` that name single elements: `[positions.shape..., rank]`, where
     * column [dim] holds the position and every other column the place of the element on that
     * axis. This is index bookkeeping; the scatter
     * itself runs in the kernel.
     */
    private fun elementRows(positions: Tensor<*, *>, dim: Int, ops: TensorOps): Tensor<DType, Any> {
        val dims = positions.shape.dimensions
        val rank = dims.size
        val values = indexValues(positions)
        val rows = LongArray(values.size * rank)
        val at = IntArray(rank)
        for (flat in values.indices) {
            val base = flat * rank
            for (axis in 0 until rank) rows[base + axis] = at[axis].toLong()
            rows[base + dim] = values[flat]
            var axis = rank - 1
            while (axis >= 0 && ++at[axis] == dims[axis]) at[axis--] = 0
        }
        return indexTensor(Shape(*(dims + rank)), rows, ops)
    }

    /** [upstream] added into zeros of the shape of [input] at the elements [positions] names along [dim]. */
    private fun addBackAlong(input: Tensor<DType, Any>, positions: Tensor<*, *>, dim: Int, upstream: Tensor<DType, Any>): Tensor<DType, Any> {
        val ops = opsFor(upstream)
        val axis = if (dim < 0) dim + input.rank else dim
        val rows = elementRows(positions, axis, ops)
        return ops.scatterNd(zerosLike(input), rows, upstream, ScatterReduction.ADD)
    }

    override fun gatherElementsBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Each output element came from one input element: its gradient is added back there, so
        // an element read several times collects every one of them.
        val dim = (attributes["dim"] as? Number)?.toInt() ?: 0
        return listOf(addBackAlong(inputs[0], inputs[1], dim, upstream), null)
    }

    override fun gatherNdBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // The inverse of reading slices at index rows is adding them back at the same rows.
        val input = inputs[0]
        val indices = inputs[1]
        val ops = opsFor(upstream)
        val batchDims = (attributes["batchDims"] as? Number)?.toInt() ?: 0
        val rows = if (batchDims == 0) indices else withBatchPositions(indices, batchDims, ops)
        return listOf(ops.scatterNd(zerosLike(input), rows, upstream, ScatterReduction.ADD), null)
    }

    /**
     * The index rows of a `gatherNd` with batch axes as rows into the whole tensor: the place of
     * the row on each batch axis in front of its positions.
     */
    private fun withBatchPositions(indices: Tensor<*, *>, batchDims: Int, ops: TensorOps): Tensor<DType, Any> {
        val dims = indices.shape.dimensions
        val width = dims.last()
        val rowCount = indices.shape.volume / width
        val values = indexValues(indices)
        val rows = LongArray(rowCount * (batchDims + width))
        val at = IntArray(dims.size - 1)
        for (row in 0 until rowCount) {
            val base = row * (batchDims + width)
            for (axis in 0 until batchDims) rows[base + axis] = at[axis].toLong()
            for (column in 0 until width) rows[base + batchDims + column] = values[row * width + column]
            var axis = at.size - 1
            while (axis >= 0 && ++at[axis] == dims[axis]) at[axis--] = 0
        }
        return indexTensor(Shape(*(dims.copyOf(dims.size - 1) + (batchDims + width))), rows, ops)
    }

    override fun scatterNdBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        val input = inputs[0]
        val indices = inputs[1]
        val updates = inputs[2]
        val ops = opsFor(upstream)
        val arrived = ops.gatherNd(upstream, indices, 0)
        return when (val reduction = attributes["reduction"]?.toString() ?: "NONE") {
            // A written position no longer depends on the input; the update that was written
            // takes its gradient. Where one position is written twice the standard leaves the
            // result open, and so is the gradient of those updates.
            "NONE" -> listOf(ops.scatterNd(upstream, indices, zerosLike(updates), ScatterReduction.NONE), null, arrived)
            "ADD" -> listOf(upstream, null, arrived)
            // The gradient goes to what gave the result: the input where it stayed, the update
            // where it won. Where several are equal, each of them takes it.
            "MAX", "MIN" -> listOf(
                ops.where(ops.equal(input, output), upstream, zerosLike(upstream)),
                null,
                ops.where(ops.equal(updates, ops.gatherNd(output, indices, 0)), arrived, zerosLike(arrived)),
            )
            "MULTIPLY" -> {
                // A position holds the input times every update written to it. Each factor's
                // gradient is the product of the others, taken here without dividing by a
                // factor that is zero: the product of the updates that are not zero, and the
                // number of those that are.
                val zero = zerosLike(updates)
                val one = onesLike(updates)
                val isZero = ops.equal(updates, zero)
                val product = ops.scatterNd(onesLike(input), indices, ops.where(isZero, one, updates), ScatterReduction.MULTIPLY)
                val zeros = ops.scatterNd(zerosLike(input), indices, ops.where(isZero, one, zero), ScatterReduction.ADD)
                val all = ops.where(ops.equal(zeros, zerosLike(input)), product, zerosLike(input))
                val productAt = ops.gatherNd(product, indices, 0)
                val zerosAt = ops.gatherNd(zeros, indices, 0)
                val others = ops.where(
                    isZero,
                    // The only zero at its position: the others are the whole product.
                    ops.where(ops.equal(zerosAt, one), productAt, zero),
                    ops.where(ops.equal(zerosAt, zero), ops.divide(productAt, ops.where(isZero, one, updates)), zero),
                )
                listOf(
                    ops.multiply(upstream, all),
                    null,
                    ops.multiply(ops.multiply(arrived, ops.gatherNd(input, indices, 0)), others),
                )
            }
            else -> error("scatterNd: unknown reduction $reduction")
        }
    }

    override fun roiAlignBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // For the feature map only: the regions and their picture numbers get no gradient.
        val input = inputs[0]
        val dims = input.shape.dimensions
        val max = attributes["mode"]?.toString() == "MAX"
        val grad = RoiAlignGradient.run(
            upstream = upstream.data.copyToFloatArray(),
            map = if (max) input.data.copyToFloatArray() else null,
            pictureCount = dims[0], channels = dims[1], height = dims[2], width = dims[3],
            rois = inputs[1].data.copyToFloatArray(),
            pictures = indexValues(inputs[2]),
            outH = (attributes["outputHeight"] as? Number)?.toInt() ?: 1,
            outW = (attributes["outputWidth"] as? Number)?.toInt() ?: 1,
            samplingRatio = (attributes["samplingRatio"] as? Number)?.toInt() ?: 0,
            scale = (attributes["spatialScale"] as? Number)?.toFloat() ?: 1f,
            aligned = attributes["aligned"] as? Boolean ?: true,
        )
        val data = indexData.fromFloatArray<DType, Any>(input.shape, input.dtype, grad)
        return listOf(OpsBoundTensor.fromData(data, input.dtype, opsFor(upstream)), null, null)
    }

    override fun topKBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // The values are elements of the input: their gradient goes back to where each came
        // from. The positions (the second result) have none. They are found again here, which
        // gives the same ones: the operation breaks ties by position.
        val input = inputs[0]
        val k = (attributes["k"] as Number).toInt()
        val dim = (attributes["dim"] as? Number)?.toInt() ?: -1
        val largest = attributes["largest"] as? Boolean ?: true
        val positions = opsFor(input).topK(input, k, dim, largest).indices
        return listOf(addBackAlong(input, positions, dim, upstream))
    }

    override fun indexSelectBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // indexSelect(input, indices, dim) -> backward scatter-adds upstream slices into the selected positions.
        val input = inputs[0]
        val indices = inputs[1]
        val dim = (attributes["dim"] as? Int) ?: 0
        val gradInput = zerosLike(input)
        val numIndices = indices.volume
        // See gatherBackward above: indices.data[it] only supports rank-1 indices.
        val indexFloats = indices.data.copyToFloatArray()
        val indexList = IntArray(numIndices) { indexFloats[it].toInt() }
        val upDims = upstream.shape.dimensions
        val outIdx = IntArray(upDims.size)
        val srcIdx = IntArray(upDims.size)
        fun walk(d: Int) {
            if (d == upDims.size) {
                for (k in upDims.indices) srcIdx[k] = if (k == dim) indexList[outIdx[dim]] else outIdx[k]
                accumulateAt(gradInput, srcIdx, upstream, outIdx)
                return
            }
            for (i in 0 until upDims[d]) { outIdx[d] = i; walk(d + 1) }
        }
        walk(0)
        return listOf(gradInput, null)
    }

    override fun unfoldBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // unfold extracts overlapping windows; backward folds the window gradients back (overlapping-sum).
        val input = inputs[0]
        val rank = input.shape.rank
        val dim = (attributes["dim"] as? Int) ?: 0
        val step = (attributes["step"] as? Int) ?: 1
        val actualDim = if (dim < 0) rank + dim else dim
        val gradInput = zerosLike(input)
        val upDims = upstream.shape.dimensions // rank + 1
        val outIdx = IntArray(upDims.size)
        val srcIdx = IntArray(rank)
        fun walk(d: Int) {
            if (d == upDims.size) {
                val windowIdx = outIdx[rank]
                for (i in 0 until rank) srcIdx[i] = if (i == actualDim) outIdx[i] * step + windowIdx else outIdx[i]
                accumulateAt(gradInput, srcIdx, upstream, outIdx)
                return
            }
            for (i in 0 until upDims[d]) { outIdx[d] = i; walk(d + 1) }
        }
        walk(0)
        return listOf(gradInput)
    }

    override fun convTranspose1dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Adjoint of convTranspose1d forward: out[b,oc,ol] += in[b,ic,il]*w[ic,oc,k], ol = il*stride - padding + k*dilation.
        val input = inputs[0]
        val weight = inputs[1]
        val hasBias = inputs.size > 2
        val stride = (attributes["stride"] as? Int) ?: 1
        val padding = (attributes["padding"] as? Int) ?: 0
        val dilation = (attributes["dilation"] as? Int) ?: 1
        val groups = (attributes["groups"] as? Int) ?: 1

        val batch = input.shape[0]
        val inChannels = input.shape[1]
        val inLength = input.shape[2]
        val outChannelsPerGroup = weight.shape[1]
        val kernelSize = weight.shape[2]
        val outLength = upstream.shape[2]
        val inChPerGroup = inChannels / groups

        val gradInput = zerosLike(input)
        val gradWeight = zerosLike(weight)
        val gIdx = IntArray(3)
        val wIdx = IntArray(3)
        val uIdx = IntArray(3)

        for (b in 0 until batch) {
            for (g in 0 until groups) {
                for (ic in 0 until inChPerGroup) {
                    val inCh = g * inChPerGroup + ic
                    for (oc in 0 until outChannelsPerGroup) {
                        val outCh = g * outChannelsPerGroup + oc
                        for (il in 0 until inLength) {
                            for (k in 0 until kernelSize) {
                                val ol = il * stride - padding + k * dilation
                                if (ol < 0 || ol >= outLength) continue
                                uIdx[0] = b; uIdx[1] = outCh; uIdx[2] = ol
                                val up = (upstream.data.get(*uIdx) as Number).toFloat()
                                wIdx[0] = inCh; wIdx[1] = oc; wIdx[2] = k
                                val w = (weight.data.get(*wIdx) as Number).toFloat()
                                gIdx[0] = b; gIdx[1] = inCh; gIdx[2] = il
                                val xVal = (input.data.get(*gIdx) as Number).toFloat()
                                accumulateScalar(gradInput, gIdx, up * w)
                                accumulateScalar(gradWeight, wIdx, xVal * up)
                            }
                        }
                    }
                }
            }
        }

        val grads = mutableListOf<Tensor<DType, Any>?>(gradInput, gradWeight)
        if (hasBias) {
            val bias = inputs[2]
            val gradBias = zerosLike(bias)
            val bIdx = IntArray(1)
            val outChannels = outChannelsPerGroup * groups
            for (oc in 0 until outChannels) {
                var acc = 0f
                for (b in 0 until batch) {
                    for (ol in 0 until outLength) {
                        uIdx[0] = b; uIdx[1] = oc; uIdx[2] = ol
                        acc += (upstream.data.get(*uIdx) as Number).toFloat()
                    }
                }
                bIdx[0] = oc
                accumulateScalar(gradBias, bIdx, acc)
            }
            grads.add(gradBias)
        }
        return grads
    }

    override fun convTranspose2dBackward(upstream: Tensor<DType, Any>, output: Tensor<DType, Any>, inputs: List<Tensor<DType, Any>>, attributes: Map<String, Any?>): List<Tensor<DType, Any>?> {
        // Adjoint of convTranspose2d forward: out[b,oc,oh,ow] += in[b,ic,ih,iw]*w[ic,oc,kh,kw],
        // oh = ih*sH - pH + kh*dH, ow = iw*sW - pW + kw*dW.
        val input = inputs[0]
        val weight = inputs[1]
        val hasBias = inputs.size > 2
        val (sH, sW) = pair2(attributes["stride"], 1)
        val (pH, pW) = pair2(attributes["padding"], 0)
        val (dH, dW) = pair2(attributes["dilation"], 1)
        val groups = (attributes["groups"] as? Number)?.toInt() ?: 1

        val batch = input.shape[0]
        val inChannels = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val outChannelsPerGroup = weight.shape[1]
        val kH = weight.shape[2]
        val kW = weight.shape[3]
        val outH = upstream.shape[2]
        val outW = upstream.shape[3]
        val inChPerGroup = inChannels / groups

        val gradInput = zerosLike(input)
        val gradWeight = zerosLike(weight)
        val gIdx = IntArray(4)
        val wIdx = IntArray(4)
        val uIdx = IntArray(4)

        for (b in 0 until batch) {
            for (g in 0 until groups) {
                for (ic in 0 until inChPerGroup) {
                    val inCh = g * inChPerGroup + ic
                    for (oc in 0 until outChannelsPerGroup) {
                        val outCh = g * outChannelsPerGroup + oc
                        for (ih in 0 until inH) {
                            for (iw in 0 until inW) {
                                for (kh in 0 until kH) {
                                    val oh = ih * sH - pH + kh * dH
                                    if (oh < 0 || oh >= outH) continue
                                    for (kw in 0 until kW) {
                                        val ow = iw * sW - pW + kw * dW
                                        if (ow < 0 || ow >= outW) continue
                                        uIdx[0] = b; uIdx[1] = outCh; uIdx[2] = oh; uIdx[3] = ow
                                        val up = (upstream.data.get(*uIdx) as Number).toFloat()
                                        wIdx[0] = inCh; wIdx[1] = oc; wIdx[2] = kh; wIdx[3] = kw
                                        val w = (weight.data.get(*wIdx) as Number).toFloat()
                                        gIdx[0] = b; gIdx[1] = inCh; gIdx[2] = ih; gIdx[3] = iw
                                        val xVal = (input.data.get(*gIdx) as Number).toFloat()
                                        accumulateScalar(gradInput, gIdx, up * w)
                                        accumulateScalar(gradWeight, wIdx, xVal * up)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        val grads = mutableListOf<Tensor<DType, Any>?>(gradInput, gradWeight)
        if (hasBias) {
            val bias = inputs[2]
            val gradBias = zerosLike(bias)
            val bIdx = IntArray(1)
            val outChannels = outChannelsPerGroup * groups
            for (oc in 0 until outChannels) {
                var acc = 0f
                for (b in 0 until batch) {
                    for (oh in 0 until outH) {
                        for (ow in 0 until outW) {
                            uIdx[0] = b; uIdx[1] = oc; uIdx[2] = oh; uIdx[3] = ow
                            acc += (upstream.data.get(*uIdx) as Number).toFloat()
                        }
                    }
                }
                bIdx[0] = oc
                accumulateScalar(gradBias, bIdx, acc)
            }
            grads.add(gradBias)
        }
        return grads
    }

    /** Read-add-write [src]'s value at [srcIdx] into [dest] at [destIdx]; used by scatter-add backwards. */
    private fun accumulateAt(dest: Tensor<DType, Any>, destIdx: IntArray, src: Tensor<DType, Any>, srcIdx: IntArray) {
        accumulateScalar(dest, destIdx, (src.data.get(*srcIdx) as Number).toFloat())
    }

    /** Add [delta] into [dest] at [idx]. */
    private fun accumulateScalar(dest: Tensor<DType, Any>, idx: IntArray, delta: Float) {
        val cur = (dest.data.get(*idx) as Number).toFloat()
        dest.data.set(*idx, value = (cur + delta))
    }

    /**
     * Trace-op-name → adjoint rule. Backward funcs all share the
     * `(upstream, output, inputs, attributes) -> List<Tensor?>` signature, so each arm is a member
     * reference. This table is the single source of dispatch truth; [dispatchedOpNames] exposes its
     * keys to the autodiff-coverage guard (AutodiffCoverageTest) which asserts every `@Diff` op
     * (the KSP-generated DifferentiableTensorOpsRules.ruleNames) is present here — preventing the
     * silent "implemented-but-not-wired" drift that previously dropped elu/leakyRelu/permute grads.
     */
    private val backwardDispatch:
        Map<String, (Tensor<DType, Any>, Tensor<DType, Any>, List<Tensor<DType, Any>>, Map<String, Any?>) -> List<Tensor<DType, Any>?>> =
        mapOf(
            "add" to ::addBackward,
            "addScalar" to ::addScalarBackward,
            "subtract" to ::subtractBackward,
            "subScalar" to ::subScalarBackward,
            "rsubScalar" to ::rsubScalarBackward,
            "multiply" to ::multiplyBackward,
            "mulScalar" to ::mulScalarBackward,
            "divide" to ::divideBackward,
            "remainder" to ::remainderBackward,
            "fmod" to ::fmodBackward,
            "divScalar" to ::divScalarBackward,
            "rdivScalar" to ::rdivScalarBackward,
            "matmul" to ::matmulBackward,
            "transpose" to ::transposeBackward,
            "permute" to ::permuteBackward,
            "relu" to ::reluBackward,
            "leakyRelu" to ::leakyReluBackward,
            "elu" to ::eluBackward,
            "sum" to ::sumBackward,
            "prod" to ::prodBackward,
            "cumSum" to ::cumSumBackward,
            "mean" to ::meanBackward,
            "softmax" to ::softmaxBackward,
            "logSoftmax" to ::logSoftmaxBackward,
            "reshape" to ::reshapeBackward,
            "flatten" to ::flattenBackward,
            "squeeze" to ::squeezeBackward,
            "unsqueeze" to ::unsqueezeBackward,
            "sigmoid" to ::sigmoidBackward,
            "tanh" to ::tanhBackward,
            "silu" to ::siluBackward,
            "gelu" to ::geluBackward,
            "variance" to ::varianceBackward,
            "sqrt" to ::sqrtBackward,
            "pow" to ::powBackward,
            "powScalar" to ::powScalarBackward,
            "log" to ::logBackward,
            "log2" to ::log2Backward,
            "log10" to ::log10Backward,
            "abs" to ::absBackward,
            "clamp" to ::clampBackward,
            "narrow" to ::narrowBackward,
            "pad2d" to ::pad2dBackward,
            "conv1d" to ::conv1dBackward,
            "conv2d" to ::conv2dBackward,
            "conv3d" to ::conv3dBackward,
            "convTranspose1d" to ::convTranspose1dBackward,
            "convTranspose2d" to ::convTranspose2dBackward,
            "maxPool2d" to ::maxPool2dBackward,
            "avgPool2d" to ::avgPool2dBackward,
            "upsample2d" to ::upsample2dBackward,
            "concat" to ::concatBackward,
            "split" to ::splitBackward,
            "exp" to ::expBackward,
            "expm1" to ::expm1Backward,
            "log1p" to ::log1pBackward,
            "stopGradient" to ::stopGradientBackward,
            "erf" to ::erfBackward,
            "sin" to ::sinBackward,
            "cos" to ::cosBackward,
            "tril" to ::trilBackward,
            "convert" to ::convertBackward,
            "where" to ::whereBackward,
            "fakeQuantize" to ::fakeQuantizeBackward,
            "gather" to ::gatherBackward,
            "indexSelect" to ::indexSelectBackward,
            "gatherElements" to ::gatherElementsBackward,
            "gatherNd" to ::gatherNdBackward,
            "scatterNd" to ::scatterNdBackward,
            "roiAlign" to ::roiAlignBackward,
            "topK" to ::topKBackward,
            "unfold" to ::unfoldBackward,
            "scaledDotProductAttention" to ::scaledDotProductAttentionBackward,
        )

    /** Trace op names with a wired backward rule. Consumed by the autodiff-coverage guard test. */
    internal val dispatchedOpNames: Set<String> get() = backwardDispatch.keys

    /**
     * Dispatched ops whose backward rule is still a stub. Rendered as ❌ in the Backward column
     * of the operator coverage matrix (BackwardCoverageDumpTest). Remove an entry in the change
     * that implements its rule. Empty since `roiAlign` got its rule (#1751).
     */
    internal val stubbedBackwardOpNames: Set<String> =
        emptySet()

    private fun buildBackwardFromTrace(
        trace: OpTrace,
        inputs: List<Tensor<DType, Any>>,
        output: Tensor<DType, Any>
    ): BackwardOp<DType, Any>? {
        val rule = backwardDispatch[trace.opType]
        if (rule != null) {
            return BackwardOp(inputs, output) { upstream -> rule(upstream, output, inputs, trace.attributes) }
        }
        // Support custom backward functions passed via trace attributes
        @Suppress("UNCHECKED_CAST")
        val customBackward = trace.attributes["_backwardFn"]
            as? (Tensor<DType, Any>, Tensor<DType, Any>, List<Tensor<DType, Any>>, Map<String, Any?>) -> List<Tensor<DType, Any>?>
        return if (customBackward != null) {
            BackwardOp(inputs, output) { upstream -> customBackward(upstream, output, inputs, trace.attributes) }
        } else {
            null
        }
    }

    override fun copy(): ExecutionTape {
        val copy = DefaultGradientTape(computeGradients)
        copy.tapeOps = tapeOps
        copy._isRecording = this._isRecording
        copy._operations.addAll(this._operations)
        copy._operationCounter = this._operationCounter
        copy.watchedTensors.addAll(this.watchedTensors)
        copy.backwardOps.addAll(this.backwardOps)
        return copy
    }

    override fun clear() {
        super.clear()
        backwardOps.clear()
    }

    private fun <T : DType, V> buildBackward(
        operation: sk.ainet.lang.tensor.ops.Operation,
        inputs: List<Tensor<T, V>>,
        output: Tensor<T, V>
    ): BackwardOp<T, V>? {
        return when {
            operation is AddOperation<*, *> -> BackwardOp(inputs, output) { upstream ->
                listOf(
                    matchShape(upstream, inputs[0]),
                    matchShape(upstream, inputs[1])
                )
            }
            operation is SubtractOperation<*, *> -> BackwardOp(inputs, output) { upstream ->
                val g = matchShape(upstream, inputs[0])
                val gb = matchShape(opsFor(upstream).mulScalar(upstream, -1), inputs[1])
                listOf(g, gb)
            }
            operation is MultiplyOperation<*, *> -> BackwardOp(inputs, output) { upstream ->
                val ga = matchShape(opsFor(upstream).multiply(upstream, inputs[1]), inputs[0])
                val gb = matchShape(opsFor(upstream).multiply(upstream, inputs[0]), inputs[1])
                listOf(ga, gb)
            }
            operation is DivideOperation<*, *> -> BackwardOp(inputs, output) { upstream ->
                val ga = matchShape(opsFor(upstream).divide(upstream, inputs[1]), inputs[0])
                val bSquared = opsFor(upstream).multiply(inputs[1], inputs[1])
                val gbRaw = opsFor(upstream).multiply(upstream, inputs[0]).let { tmp ->
                    opsFor(upstream).divide(tmp, bSquared)
                }
                val gb = matchShape(opsFor(upstream).mulScalar(gbRaw, -1), inputs[1])
                listOf(ga, gb)
            }
            operation is MatmulOperation<*, *> -> BackwardOp(inputs, output) { upstream ->
                val a = inputs[0]; val b = inputs[1]
                
                // Handle vector-matrix matmul if a or b is rank 1 by unsqueezing
                val a2d = if (a.rank == 1) opsFor(a).unsqueeze(a, 0) else a
                val b2d = if (b.rank == 1) opsFor(b).unsqueeze(b, 1) else b
                val upstream2d = if (upstream.rank == 1) {
                    if (a.rank == 1) opsFor(upstream).unsqueeze(upstream, 0)
                    else opsFor(upstream).unsqueeze(upstream, 1)
                } else upstream

                val bT = opsFor(b2d).transpose(b2d)
                
                val ga2d = opsFor(upstream2d).matmul(upstream2d, bT)
                val gb = flattenedWeightGradient(a, b, upstream, opsFor(upstream)) ?: matchShape(opsFor(upstream2d).matmul(opsFor(a2d).transpose(a2d), upstream2d), b)

                val ga = matchShape(ga2d, a)

                listOf(ga, gb)
            }
            operation is ReluOperation<*, *> -> BackwardOp(inputs, output) { upstream ->
                listOf(reluGrad(upstream, inputs[0], output))
            }
            operation.name == "sum" -> BackwardOp(inputs, output) { upstream ->
                val dim = (operation.parameters["dim"] as? Int) ?: -1
                listOf(sumGrad(upstream, inputs[0], dim))
            }
            operation.name == "cumSum" -> BackwardOp(inputs, output) { upstream ->
                listOf(cumSumGrad(upstream, (operation.parameters["dim"] as Number).toInt()))
            }
            operation.name == "prod" -> BackwardOp(inputs, output) { upstream ->
                listOf(prodGrad(upstream, inputs[0], operation.parameters["dim"] as? Int))
            }
            operation.name == "mean" -> BackwardOp(inputs, output) { upstream ->
                val dim = (operation.parameters["dim"] as? Int) ?: -1
                listOf(meanGrad(upstream, inputs[0], dim))
            }
            operation is SoftmaxOperation<*, *> || operation.name == "softmax" -> BackwardOp(inputs, output) { upstream ->
                val dim = (operation.parameters["dim"] as? Int) ?: (output.rank - 1)
                val isLog = (operation.parameters["log"] as? Boolean) ?: false
                listOf(if (isLog) logSoftmaxGrad(upstream, output, dim) else softmaxGrad(upstream, output, dim))
            }
            else -> null
        }
    }

    // Zeros whatever [tensor] holds: `x < -inf` is false for every value, NaN included, so the
    // mask is 0 (never -0) in the type of the tensor. `tensor * 0` is NaN at ±inf and at NaN.
    private fun <T : DType, V> zerosWhateverIn(tensor: Tensor<T, V>): Tensor<T, V> =
        opsFor(tensor).lt(tensor, Float.NEGATIVE_INFINITY)

    // A target that is not finite must still seed its backward pass with 1.
    private fun <T : DType, V> onesLike(tensor: Tensor<T, V>): Tensor<T, V> =
        opsFor(tensor).addScalar(zerosWhateverIn(tensor), 1.0)

    // Clamped first: 0 * ±inf is NaN, so a tensor holding an infinity (a masked logit, its
    // log-probability of -inf) would give NaN "zeros" and a NaN gradient for the whole row.
    private fun <T : DType, V> zerosLike(tensor: Tensor<T, V>): Tensor<T, V> =
        opsFor(tensor).mulScalar(opsFor(tensor).clamp(tensor, -Float.MAX_VALUE, Float.MAX_VALUE), 0.0)

    private fun <T : DType, V> matchShape(grad: Tensor<T, V>, target: Tensor<T, V>): Tensor<T, V> {
        if (grad.shape == target.shape) return grad
        var g: Tensor<T, V> = grad
        
        // 1. Handle rank reduction if g has more dimensions than target
        while (g.rank > target.rank) {
            g = opsFor(g).sum(g, 0)
            // Only while there is a dimension too many: a leading 1 can also belong to the target.
            if (g.rank > target.rank && g.shape.dimensions[0] == 1) {
                g = opsFor(g).reshape(g, Shape(*g.shape.dimensions.drop(1).toIntArray()))
            }
        }
        
        // 2. Handle broadcasting for shared ranks (e.g. [N, 1] vs [N, M])
        val targetDims = target.shape.dimensions
        for (idx in targetDims.indices.reversed()) {
            if (targetDims[idx] == 1 && g.shape.dimensions.size > idx && g.shape.dimensions[idx] != 1) {
                g = opsFor(g).sum(g, idx)
                // sum() squeezes the dim, so unsqueeze it back to restore rank
                g = opsFor(g).unsqueeze(g, idx)
            }
        }
        return g
    }

    private fun <T : DType, V> broadcastToInput(grad: Tensor<T, V>, input: Tensor<T, V>, dim: Int?, scale: Number? = null): Tensor<T, V> {
        val scaled = scale?.let { opsFor(grad).divScalar(grad, it) } ?: grad
        var expanded = scaled
        val targetDim = dim ?: -1
        if (targetDim >= 0 && targetDim <= input.rank) {
            expanded = opsFor(expanded).unsqueeze(expanded, targetDim)
        }
        val zero = zerosLike(input)
        return opsFor(zero).add(zero, expanded)
    }

    private fun <T : DType, V> sumGrad(upstream: Tensor<T, V>, input: Tensor<T, V>, dim: Int): Tensor<T, V> {
        return if (dim == -1) {
            val zero = zerosLike(input)
            opsFor(zero).add(zero, upstream)
        } else {
            broadcastToInput(upstream, input, dim)
        }
    }

    /**
     * The gradient of a running sum: element `i` reaches the outputs `i..n-1`, so it gets the
     * sum of the upstream gradient from `i` to the end of its line. That is the whole sum of
     * the line, less the running sum up to `i`, plus the element itself.
     */
    private fun <T : DType, V> cumSumGrad(upstream: Tensor<T, V>, dim: Int): Tensor<T, V> {
        val ops = opsFor(upstream)
        val axis = if (dim < 0) dim + upstream.rank else dim
        val whole = ops.add(zerosLike(upstream), ops.unsqueeze(ops.sum(upstream, axis), axis))
        return ops.add(ops.subtract(whole, ops.cumSum(upstream, axis)), upstream)
    }

    /**
     * The gradient of a product: for each element the product of the others of its group
     * ([dim], or the whole tensor when it is `null`). Taken without dividing by an element that
     * is zero: the product of the elements that are not zero, and the number of those that are.
     */
    private fun <T : DType, V> prodGrad(upstream: Tensor<T, V>, input: Tensor<T, V>, dim: Int?): Tensor<T, V> {
        val ops = opsFor(input)
        val zero = zerosLike(input)
        val one = onesLike(input)
        val isZero = ops.equal(input, zero)
        val notZero = ops.where(isZero, one, input)
        val axis = dim?.let { if (it < 0) it + input.rank else it }
        // A value for each group, repeated over the elements of the group.
        fun overTheGroup(perGroup: Tensor<T, V>): Tensor<T, V> =
            ops.add(zero, if (axis == null) perGroup else ops.unsqueeze(perGroup, axis))
        val product = overTheGroup(ops.prod(notZero, axis))
        val zeros = overTheGroup(ops.sum(ops.where(isZero, one, zero), axis))
        val others = ops.where(
            isZero,
            // The only zero of its group: the others are the whole product.
            ops.where(ops.equal(zeros, one), product, zero),
            ops.where(ops.equal(zeros, zero), ops.divide(product, notZero), zero),
        )
        return ops.multiply(overTheGroup(upstream), others)
    }

    private fun <T : DType, V> meanGrad(upstream: Tensor<T, V>, input: Tensor<T, V>, dim: Int): Tensor<T, V> {
        return if (dim == -1) {
            val volume = if (input.volume == 0) 1 else input.volume
            val scaled = opsFor(upstream).divScalar(upstream, volume)
            val zero = zerosLike(input)
            opsFor(zero).add(zero, scaled)
        } else {
            val size = input.shape[dim].coerceAtLeast(1)
            val scaled = opsFor(upstream).divScalar(upstream, size)
            broadcastToInput(scaled, input, dim)
        }
    }

    private fun <T : DType, V> softmaxGrad(upstream: Tensor<T, V>, output: Tensor<T, V>, dim: Int): Tensor<T, V> {
        // softmax reduces exactly one axis: normalize a negative dim (e.g. -1
        // from `softmax(dim = -1)`) so the reduced axis is re-expanded correctly
        // by broadcastToInput, which reserves -1 as a "no-unsqueeze" sentinel.
        val d = if (dim < 0) dim + output.rank else dim
        val dot = opsFor(upstream).multiply(upstream, output)
        val sum = opsFor(upstream).sum(dot, d)
        val expanded = broadcastToInput(sum, output, d)
        val diff = opsFor(upstream).subtract(upstream, expanded)
        return zeroSum(opsFor(output).multiply(output, diff), output, d)
    }

    /**
     * The gradient of softmax or log-softmax along [dim] sums to zero. Computed from the
     * probabilities, the entry at a dominating logit is `q - 1` with `q` rounded to 1, so it
     * comes out as 0 and the sum is the missing part (softmax collapse: Barron et al. 2026,
     * arXiv:2610.31642). This gives the sum back, weighted by the probabilities:
     * `g - q * sum(g)`. In exact arithmetic the sum is 0 and nothing changes; in floating point
     * the dominating entry gets `-(sum of the other entries)`, which is its value.
     */
    private fun <T : DType, V> zeroSum(grad: Tensor<T, V>, probabilities: Tensor<T, V>, dim: Int): Tensor<T, V> {
        val residual = broadcastToInput(opsFor(grad).sum(grad, dim), probabilities, dim)
        return opsFor(grad).subtract(grad, opsFor(probabilities).multiply(probabilities, residual))
    }

    private fun <T : DType, V> logSoftmaxGrad(upstream: Tensor<T, V>, logOutput: Tensor<T, V>, dim: Int): Tensor<T, V> {
        val d = if (dim < 0) dim + logOutput.rank else dim
        val softmaxApprox = expTensor(logOutput)
        val sum = opsFor(upstream).sum(upstream, d)
        val expanded = broadcastToInput(sum, logOutput, d)
        val scaled = opsFor(softmaxApprox).multiply(softmaxApprox, expanded)
        return zeroSum(opsFor(upstream).subtract(upstream, scaled), softmaxApprox, d)
    }

    private fun <T : DType, V> reluGrad(upstream: Tensor<T, V>, input: Tensor<T, V>, output: Tensor<T, V>): Tensor<T, V> {
        val matchedUpstream = matchShape(upstream, output)
        val gradOut = zerosLike(input)
        val zeroTemplate = zerosLike(input)
        val dims = input.shape.dimensions
        val idx = IntArray(dims.size)

        fun fill(pos: Int) {
            if (pos == dims.size) {
                // Use input instead of output to determine gradient pass-through.
                // Output might be slightly negative due to precision or 0.0,
                // while input > 0 is a more robust check for ReLU.
                val v = input.data.get(*idx)
                val pass = when {
                    v is Float -> v > 0.0f
                    v is Double -> v > 0.0
                    v is Int -> v > 0
                    v is Number -> v.toDouble() > 0.0
                    else -> false
                }
                if (pass) {
                    val g = matchedUpstream.data.get(*idx)
                    gradOut.data.set(*idx, value = g)
                }
                return
            }
            for (i in 0 until dims[pos]) {
                idx[pos] = i
                fill(pos + 1)
            }
        }
        fill(0)
        return gradOut
    }

    private fun <T : DType, V> leakyReluGrad(upstream: Tensor<T, V>, input: Tensor<T, V>, output: Tensor<T, V>, negativeSlope: Float): Tensor<T, V> {
        val matchedUpstream = matchShape(upstream, output)
        val gradOut = zerosLike(input)
        val dims = input.shape.dimensions
        val idx = IntArray(dims.size)

        fun fill(pos: Int) {
            if (pos == dims.size) {
                val v = input.data.get(*idx)
                val g = matchedUpstream.data.get(*idx) ?: return
                val grad: Any = when (v) {
                    is Float -> if (v >= 0.0f) g else (g as Float) * negativeSlope
                    is Double -> if (v >= 0.0) g else (g as Double) * negativeSlope
                    is Int -> if (v >= 0) g else ((g as Int).toFloat() * negativeSlope).toInt()
                    is Number -> if (v.toDouble() >= 0.0) g else ((g as Number).toFloat() * negativeSlope)
                    else -> g
                }
                @Suppress("UNCHECKED_CAST")
                gradOut.data.set(*idx, value = grad as V)
                return
            }
            for (i in 0 until dims[pos]) {
                idx[pos] = i
                fill(pos + 1)
            }
        }
        fill(0)
        return gradOut
    }

    private fun <T : DType, V> eluGrad(upstream: Tensor<T, V>, input: Tensor<T, V>, output: Tensor<T, V>, alpha: Float): Tensor<T, V> {
        val matchedUpstream = matchShape(upstream, output)
        val gradOut = zerosLike(input)
        val dims = input.shape.dimensions
        val idx = IntArray(dims.size)

        fun fill(pos: Int) {
            if (pos == dims.size) {
                val v = input.data.get(*idx) ?: return
                val o = output.data.get(*idx) ?: return
                val g = matchedUpstream.data.get(*idx) ?: return
                // ELU gradient: 1 for x >= 0, output + alpha for x < 0
                val grad: Any = when (v) {
                    is Float -> if (v >= 0.0f) g else (g as Float) * ((o as Float) + alpha)
                    is Double -> if (v >= 0.0) g else (g as Double) * ((o as Double) + alpha)
                    is Int -> if (v >= 0) g else ((g as Int).toFloat() * ((o as Int).toFloat() + alpha)).toInt()
                    is Number -> if (v.toDouble() >= 0.0) g else ((g as Number).toFloat() * ((o as Number).toFloat() + alpha))
                    else -> g
                }
                @Suppress("UNCHECKED_CAST")
                gradOut.data.set(*idx, value = grad as V)
                return
            }
            for (i in 0 until dims[pos]) {
                idx[pos] = i
                fill(pos + 1)
            }
        }
        fill(0)
        return gradOut
    }

    private fun <T : DType, V> absGrad(upstream: Tensor<T, V>, input: Tensor<T, V>): Tensor<T, V> {
        val matchedUpstream = matchShape(upstream, input)
        val gradOut = zerosLike(input)
        val dims = input.shape.dimensions
        val idx = IntArray(dims.size)

        fun fill(pos: Int) {
            if (pos == dims.size) {
                val v = input.data.get(*idx)
                val g = matchedUpstream.data.get(*idx) ?: return
                // sign(x): +1 for positive, -1 for negative, 0 at zero
                val grad: Any = when (v) {
                    is Float -> if (v > 0.0f) g else if (v < 0.0f) -(g as Float) else 0.0f
                    is Double -> if (v > 0.0) g else if (v < 0.0) -(g as Double) else 0.0
                    is Int -> if (v > 0) g else if (v < 0) -(g as Int) else 0
                    is Number -> if (v.toDouble() > 0.0) g else if (v.toDouble() < 0.0) -(g as Number).toFloat() else 0.0f
                    else -> g
                }
                @Suppress("UNCHECKED_CAST")
                gradOut.data.set(*idx, value = grad as V)
                return
            }
            for (i in 0 until dims[pos]) {
                idx[pos] = i
                fill(pos + 1)
            }
        }
        fill(0)
        return gradOut
    }

    /**
     * Coerce a Pair-shaped attribute (KSP records pairs as `List<Int>` of size 2,
     * the decorator may record them as `Pair<Int, Int>`) to a `Pair<Int, Int>`,
     * falling back to (default, default).
     */
    private fun pair2(raw: Any?, default: Int): Pair<Int, Int> = when (raw) {
        is List<*> -> {
            val a = (raw.getOrNull(0) as? Number)?.toInt() ?: default
            val b = (raw.getOrNull(1) as? Number)?.toInt() ?: default
            a to b
        }
        is Pair<*, *> -> {
            val a = (raw.first as? Number)?.toInt() ?: default
            val b = (raw.second as? Number)?.toInt() ?: default
            a to b
        }
        else -> default to default
    }

    private fun triple3(raw: Any?, default: Int): Triple<Int, Int, Int> = when (raw) {
        is List<*> -> Triple(
            (raw.getOrNull(0) as? Number)?.toInt() ?: default,
            (raw.getOrNull(1) as? Number)?.toInt() ?: default,
            (raw.getOrNull(2) as? Number)?.toInt() ?: default,
        )
        is Triple<*, *, *> -> Triple(
            (raw.first as? Number)?.toInt() ?: default,
            (raw.second as? Number)?.toInt() ?: default,
            (raw.third as? Number)?.toInt() ?: default,
        )
        else -> Triple(default, default, default)
    }

    /**
     * Direct CPU loops for conv2d backward. Correctness-first first-cut; perf
     * follow-up tracked separately. Reuses the forward windowing formula
     * (`ih = oh*sH - pH + kh*dH`) — the closed-form derivatives are:
     *   dInput[b, ic, ih, iw]    += upstream[b, oc, oh, ow] * weight[oc, kc, kh, kw]
     *   dWeight[oc, kc, kh, kw]  += upstream[b, oc, oh, ow] * input[b, ic, ih, iw]
     *   dBias[oc]                += upstream[b, oc, oh, ow]
     */
    private fun conv2dGrads(
        upstream: Tensor<DType, Any>,
        input: Tensor<DType, Any>,
        weight: Tensor<DType, Any>,
        bias: Tensor<DType, Any>?,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        dilation: Pair<Int, Int>,
        groups: Int,
    ): List<Tensor<DType, Any>?> {
        val n = input.shape[0]
        val cIn = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val cOut = weight.shape[0]
        val cInPerGroup = weight.shape[1]
        val kH = weight.shape[2]
        val kW = weight.shape[3]
        val outH = upstream.shape[2]
        val outW = upstream.shape[3]
        val (sH, sW) = stride
        val (pH, pW) = padding
        val (dH, dW) = dilation

        val dInput = zerosLike(input)
        val dWeight = zerosLike(weight)
        val dBias = bias?.let { zerosLike(it) }
        val biasRank = bias?.rank ?: 0

        for (b in 0 until n) {
            for (oc in 0 until cOut) {
                val groupIdx = (oc * groups) / cOut
                val inCStart = groupIdx * cInPerGroup
                for (oh in 0 until outH) {
                    val hBase = oh * sH - pH
                    for (ow in 0 until outW) {
                        val wBase = ow * sW - pW
                        val gOut = (upstream.data.get(b, oc, oh, ow) as Number).toFloat()
                        if (dBias != null) {
                            val cur = when (biasRank) {
                                1 -> (dBias.data.get(oc) as Number).toFloat()
                                4 -> (dBias.data.get(0, oc, 0, 0) as Number).toFloat()
                                else -> 0f
                            }
                            val updated = cur + gOut
                            @Suppress("UNCHECKED_CAST")
                            when (biasRank) {
                                1 -> dBias.data.set(oc, value = updated as Any)
                                4 -> dBias.data.set(0, oc, 0, 0, value = updated as Any)
                            }
                        }
                        for (kc in 0 until cInPerGroup) {
                            val ic = inCStart + kc
                            for (kh in 0 until kH) {
                                val ih = hBase + kh * dH
                                if (ih !in 0 until inH) continue
                                for (kw in 0 until kW) {
                                    val iw = wBase + kw * dW
                                    if (iw !in 0 until inW) continue
                                    val vIn = (input.data.get(b, ic, ih, iw) as Number).toFloat()
                                    val vW = (weight.data.get(oc, kc, kh, kw) as Number).toFloat()
                                    val curIn = (dInput.data.get(b, ic, ih, iw) as Number).toFloat()
                                    @Suppress("UNCHECKED_CAST")
                                    dInput.data.set(b, ic, ih, iw, value = (curIn + gOut * vW) as Any)
                                    val curW = (dWeight.data.get(oc, kc, kh, kw) as Number).toFloat()
                                    @Suppress("UNCHECKED_CAST")
                                    dWeight.data.set(oc, kc, kh, kw, value = (curW + gOut * vIn) as Any)
                                }
                            }
                        }
                    }
                }
            }
        }
        return listOf(dInput, dWeight, dBias)
    }

    /** conv1d backward — 1D analogue of conv2dGrads (input [N, C, L]). */
    private fun conv1dGrads(
        upstream: Tensor<DType, Any>,
        input: Tensor<DType, Any>,
        weight: Tensor<DType, Any>,
        bias: Tensor<DType, Any>?,
        stride: Int,
        padding: Int,
        dilation: Int,
        groups: Int,
    ): List<Tensor<DType, Any>?> {
        val n = input.shape[0]
        val inL = input.shape[2]
        val cOut = weight.shape[0]
        val cInPerGroup = weight.shape[1]
        val kL = weight.shape[2]
        val outL = upstream.shape[2]

        val dInput = zerosLike(input)
        val dWeight = zerosLike(weight)
        val dBias = bias?.let { zerosLike(it) }
        val biasRank = bias?.rank ?: 0

        for (b in 0 until n) {
            for (oc in 0 until cOut) {
                val groupIdx = (oc * groups) / cOut
                val inCStart = groupIdx * cInPerGroup
                for (ol in 0 until outL) {
                    val lBase = ol * stride - padding
                    val gOut = (upstream.data.get(b, oc, ol) as Number).toFloat()
                    if (dBias != null) {
                        val cur = when (biasRank) {
                            1 -> (dBias.data.get(oc) as Number).toFloat()
                            else -> 0f
                        }
                        @Suppress("UNCHECKED_CAST")
                        if (biasRank == 1) dBias.data.set(oc, value = (cur + gOut) as Any)
                    }
                    for (kc in 0 until cInPerGroup) {
                        val ic = inCStart + kc
                        for (kl in 0 until kL) {
                            val il = lBase + kl * dilation
                            if (il !in 0 until inL) continue
                            val vIn = (input.data.get(b, ic, il) as Number).toFloat()
                            val vW = (weight.data.get(oc, kc, kl) as Number).toFloat()
                            val curIn = (dInput.data.get(b, ic, il) as Number).toFloat()
                            @Suppress("UNCHECKED_CAST")
                            dInput.data.set(b, ic, il, value = (curIn + gOut * vW) as Any)
                            val curW = (dWeight.data.get(oc, kc, kl) as Number).toFloat()
                            @Suppress("UNCHECKED_CAST")
                            dWeight.data.set(oc, kc, kl, value = (curW + gOut * vIn) as Any)
                        }
                    }
                }
            }
        }
        return listOf(dInput, dWeight, dBias)
    }

    /** conv3d backward — 3D analogue (input [N, C, D, H, W]). */
    private fun conv3dGrads(
        upstream: Tensor<DType, Any>,
        input: Tensor<DType, Any>,
        weight: Tensor<DType, Any>,
        bias: Tensor<DType, Any>?,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        dilation: Triple<Int, Int, Int>,
        groups: Int,
    ): List<Tensor<DType, Any>?> {
        val n = input.shape[0]
        val inD = input.shape[2]
        val inH = input.shape[3]
        val inW = input.shape[4]
        val cOut = weight.shape[0]
        val cInPerGroup = weight.shape[1]
        val kD = weight.shape[2]
        val kH = weight.shape[3]
        val kW = weight.shape[4]
        val outD = upstream.shape[2]
        val outH = upstream.shape[3]
        val outW = upstream.shape[4]
        val (sD, sH, sW) = stride
        val (pD, pH, pW) = padding
        val (eD, eH, eW) = dilation

        val dInput = zerosLike(input)
        val dWeight = zerosLike(weight)
        val dBias = bias?.let { zerosLike(it) }
        val biasRank = bias?.rank ?: 0

        for (b in 0 until n) {
            for (oc in 0 until cOut) {
                val groupIdx = (oc * groups) / cOut
                val inCStart = groupIdx * cInPerGroup
                for (od in 0 until outD) {
                    val dBaseI = od * sD - pD
                    for (oh in 0 until outH) {
                        val hBase = oh * sH - pH
                        for (ow in 0 until outW) {
                            val wBase = ow * sW - pW
                            val gOut = (upstream.data.get(b, oc, od, oh, ow) as Number).toFloat()
                            if (dBias != null && biasRank == 1) {
                                val cur = (dBias.data.get(oc) as Number).toFloat()
                                @Suppress("UNCHECKED_CAST")
                                dBias.data.set(oc, value = (cur + gOut) as Any)
                            }
                            for (kc in 0 until cInPerGroup) {
                                val ic = inCStart + kc
                                for (kd in 0 until kD) {
                                    val id = dBaseI + kd * eD
                                    if (id !in 0 until inD) continue
                                    for (kh in 0 until kH) {
                                        val ih = hBase + kh * eH
                                        if (ih !in 0 until inH) continue
                                        for (kw in 0 until kW) {
                                            val iw = wBase + kw * eW
                                            if (iw !in 0 until inW) continue
                                            val vIn = (input.data.get(b, ic, id, ih, iw) as Number).toFloat()
                                            val vW = (weight.data.get(oc, kc, kd, kh, kw) as Number).toFloat()
                                            val curIn = (dInput.data.get(b, ic, id, ih, iw) as Number).toFloat()
                                            @Suppress("UNCHECKED_CAST")
                                            dInput.data.set(b, ic, id, ih, iw, value = (curIn + gOut * vW) as Any)
                                            val curW = (dWeight.data.get(oc, kc, kd, kh, kw) as Number).toFloat()
                                            @Suppress("UNCHECKED_CAST")
                                            dWeight.data.set(oc, kc, kd, kh, kw, value = (curW + gOut * vIn) as Any)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return listOf(dInput, dWeight, dBias)
    }

    /**
     * maxPool2d backward — re-runs argmax over each window from the cached
     * input and routes the upstream gradient to that single position. Ties
     * resolved by taking the first encountered max (matches forward iteration
     * order — kh outer, kw inner).
     */
    private fun maxPool2dGrad(
        upstream: Tensor<DType, Any>,
        input: Tensor<DType, Any>,
        kernel: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
    ): Tensor<DType, Any> {
        val n = input.shape[0]
        val c = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val (kH, kW) = kernel
        val (sH, sW) = stride
        val (pH, pW) = padding
        val outH = upstream.shape[2]
        val outW = upstream.shape[3]
        val dInput = zerosLike(input)

        for (b in 0 until n) {
            for (ch in 0 until c) {
                for (oh in 0 until outH) {
                    val hBase = oh * sH - pH
                    for (ow in 0 until outW) {
                        val wBase = ow * sW - pW
                        var bestH = -1
                        var bestW = -1
                        var bestVal = Float.NEGATIVE_INFINITY
                        for (kh in 0 until kH) {
                            val ih = hBase + kh
                            if (ih !in 0 until inH) continue
                            for (kw in 0 until kW) {
                                val iw = wBase + kw
                                if (iw !in 0 until inW) continue
                                val v = (input.data.get(b, ch, ih, iw) as Number).toFloat()
                                if (v > bestVal) {
                                    bestVal = v
                                    bestH = ih
                                    bestW = iw
                                }
                            }
                        }
                        if (bestH < 0) continue
                        val gOut = (upstream.data.get(b, ch, oh, ow) as Number).toFloat()
                        val cur = (dInput.data.get(b, ch, bestH, bestW) as Number).toFloat()
                        @Suppress("UNCHECKED_CAST")
                        dInput.data.set(b, ch, bestH, bestW, value = (cur + gOut) as Any)
                    }
                }
            }
        }
        return dInput
    }

    /**
     * avgPool2d backward — distribute each upstream element uniformly across
     * the pooling window it came from. Divisor matches the forward rule:
     *   countIncludePad = true → always `kH * kW`
     *   countIncludePad = false → number of in-bounds positions per window
     */
    private fun avgPool2dGrad(
        upstream: Tensor<DType, Any>,
        input: Tensor<DType, Any>,
        kernel: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        countIncludePad: Boolean,
    ): Tensor<DType, Any> {
        val n = input.shape[0]
        val c = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val (kH, kW) = kernel
        val (sH, sW) = stride
        val (pH, pW) = padding
        val outH = upstream.shape[2]
        val outW = upstream.shape[3]
        val dInput = zerosLike(input)

        for (b in 0 until n) {
            for (ch in 0 until c) {
                for (oh in 0 until outH) {
                    val hBase = oh * sH - pH
                    for (ow in 0 until outW) {
                        val wBase = ow * sW - pW
                        // Count valid positions when countIncludePad=false (matches forward).
                        var valid = 0
                        for (kh in 0 until kH) {
                            val ih = hBase + kh
                            if (ih !in 0 until inH) continue
                            for (kw in 0 until kW) {
                                val iw = wBase + kw
                                if (iw in 0 until inW) valid++
                            }
                        }
                        val divisor = if (countIncludePad) (kH * kW) else maxOf(valid, 1)
                        val gOut = (upstream.data.get(b, ch, oh, ow) as Number).toFloat() / divisor
                        for (kh in 0 until kH) {
                            val ih = hBase + kh
                            if (ih !in 0 until inH) continue
                            for (kw in 0 until kW) {
                                val iw = wBase + kw
                                if (iw !in 0 until inW) continue
                                val cur = (dInput.data.get(b, ch, ih, iw) as Number).toFloat()
                                @Suppress("UNCHECKED_CAST")
                                dInput.data.set(b, ch, ih, iw, value = (cur + gOut) as Any)
                            }
                        }
                    }
                }
            }
        }
        return dInput
    }

    /**
     * upsample2d backward — the transpose (scatter) of the forward sampler.
     * Nearest: each input position sums the upstream gradients of every output
     * position it produced (the scaleH × scaleW block above-left of
     * [ih*scaleH, iw*scaleW]). Bilinear: each output gradient is distributed
     * back to the same 4 source neighbors with the same bilinear weights used
     * in the forward blend.
     */
    private fun upsample2dGrad(
        upstream: Tensor<DType, Any>,
        input: Tensor<DType, Any>,
        scale: Pair<Int, Int>,
        mode: String,
        alignCorners: Boolean,
    ): Tensor<DType, Any> {
        val n = input.shape[0]
        val c = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val (scaleH, scaleW) = scale
        val outH = upstream.shape[2]
        val outW = upstream.shape[3]
        val dInput = zerosLike(input)

        fun accumulate(b: Int, ch: Int, ih: Int, iw: Int, delta: Float) {
            val cur = (dInput.data.get(b, ch, ih, iw) as Number).toFloat()
            @Suppress("UNCHECKED_CAST")
            dInput.data.set(b, ch, ih, iw, value = (cur + delta) as Any)
        }

        when (mode.lowercase()) {
            "nearest" -> {
                for (b in 0 until n) {
                    for (ch in 0 until c) {
                        for (oh in 0 until outH) {
                            val ih = oh / scaleH
                            if (ih !in 0 until inH) continue
                            for (ow in 0 until outW) {
                                val iw = ow / scaleW
                                if (iw !in 0 until inW) continue
                                val gOut = (upstream.data.get(b, ch, oh, ow) as Number).toFloat()
                                accumulate(b, ch, ih, iw, gOut)
                            }
                        }
                    }
                }
            }

            "bilinear" -> {
                for (b in 0 until n) {
                    for (ch in 0 until c) {
                        for (oh in 0 until outH) {
                            val srcH = upsampleSourceCoord(oh, scaleH, inH, alignCorners)
                            val ih0 = floor(srcH).toInt().coerceIn(0, inH - 1)
                            val ih1 = (ih0 + 1).coerceIn(0, inH - 1)
                            val wh = (srcH - ih0).coerceIn(0.0f, 1.0f)
                            for (ow in 0 until outW) {
                                val srcW = upsampleSourceCoord(ow, scaleW, inW, alignCorners)
                                val iw0 = floor(srcW).toInt().coerceIn(0, inW - 1)
                                val iw1 = (iw0 + 1).coerceIn(0, inW - 1)
                                val ww = (srcW - iw0).coerceIn(0.0f, 1.0f)
                                val gOut = (upstream.data.get(b, ch, oh, ow) as Number).toFloat()
                                accumulate(b, ch, ih0, iw0, gOut * (1f - wh) * (1f - ww))
                                accumulate(b, ch, ih0, iw1, gOut * (1f - wh) * ww)
                                accumulate(b, ch, ih1, iw0, gOut * wh * (1f - ww))
                                accumulate(b, ch, ih1, iw1, gOut * wh * ww)
                            }
                        }
                    }
                }
            }

            else -> throw IllegalArgumentException("upsample2dBackward: unsupported mode '$mode'")
        }
        return dInput
    }

    /** Output→source coordinate map for upsampling (PyTorch convention); see DefaultCpuOps.sourceCoord. */
    private fun upsampleSourceCoord(out: Int, scale: Int, inDim: Int, alignCorners: Boolean): Float {
        val outDim = inDim * scale
        return if (alignCorners) {
            if (outDim <= 1) 0f else out.toFloat() * (inDim - 1) / (outDim - 1)
        } else {
            (out + 0.5f) / scale - 0.5f
        }
    }

    private fun <T : DType, V> clampGrad(upstream: Tensor<T, V>, input: Tensor<T, V>, minVal: Float, maxVal: Float): Tensor<T, V> {
        val matchedUpstream = matchShape(upstream, input)
        val gradOut = zerosLike(input)
        val dims = input.shape.dimensions
        val idx = IntArray(dims.size)

        fun fill(pos: Int) {
            if (pos == dims.size) {
                val v = input.data.get(*idx)
                val vf = when (v) {
                    is Float -> v
                    is Double -> v.toFloat()
                    is Int -> v.toFloat()
                    is Number -> v.toFloat()
                    else -> return
                }
                // Gradient passes through only where input is within [minVal, maxVal]
                if (vf >= minVal && vf <= maxVal) {
                    val g = matchedUpstream.data.get(*idx)
                    gradOut.data.set(*idx, value = g)
                }
                return
            }
            for (i in 0 until dims[pos]) {
                idx[pos] = i
                fill(pos + 1)
            }
        }
        fill(0)
        return gradOut
    }

    /**
     * Parse an attribute value as a Number, handling both Number and String types.
     * KSP-generated ops store scalar attributes via `.toString()`, so they arrive as Strings.
     */
    private fun attrAsNumber(attributes: Map<String, Any?>, key: String, default: Number = 1.0): Number {
        return when (val raw = attributes[key]) {
            is Number -> raw
            is String -> raw.toDoubleOrNull() ?: default
            else -> default
        }
    }

    private fun <T : DType, V> expTensor(logTensor: Tensor<T, V>): Tensor<T, V> {
        val out = zerosLike(logTensor)
        val dims = logTensor.shape.dimensions
        val idx = IntArray(dims.size)
        fun fill(pos: Int) {
            if (pos == dims.size) {
                val v = logTensor.data.get(*idx)
                val expv: Any = when (v) {
                    is Float -> exp(v.toDouble()).toFloat()
                    is Double -> exp(v)
                    is Int -> exp(v.toDouble()).toFloat()
                    else -> 0.0
                }
                @Suppress("UNCHECKED_CAST")
                out.data.set(*idx, value = expv as V)
                return
            }
            for (i in 0 until dims[pos]) {
                idx[pos] = i
                fill(pos + 1)
            }
        }
        fill(0)
        return out
    }
}

/**
 * The gradient of `b` in `a · b` when `a` has batch dimensions and `b` is a matrix — a projection
 * applied to `[batch…, rows, k]` activations (#1607). The leading dimensions of `a` and of the
 * upstream gradient fold into their rows, and the gradient is the single 2-D product
 * `reshape(a, [M, k])ᵀ · reshape(upstream, [M, n])`, already `b`'s shape. Written as the batched
 * product `aᵀ · upstream` summed over the batch, it is the same sum in another grouping, but a
 * batched matmul no CPU kernel serves. `null` for every other shape pair.
 */
private fun <T : DType, V> flattenedWeightGradient(
    a: Tensor<T, V>,
    b: Tensor<T, V>,
    upstream: Tensor<T, V>,
    ops: sk.ainet.lang.tensor.ops.TensorOps,
): Tensor<T, V>? {
    if (a.rank <= 2 || b.rank != 2) return null
    val k = a.shape.dimensions.last()
    val n = b.shape.dimensions[1]
    val rows = a.shape.volume / k
    if (k == 0 || k != b.shape.dimensions[0] || upstream.shape.volume != rows * n) return null
    val a2d = ops.reshape(a, Shape(rows, k))
    val up2d = ops.reshape(upstream, Shape(rows, n))
    return ops.matmul(ops.transpose(a2d), up2d)
}
