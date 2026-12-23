package sk.ainet.tape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.ops.*
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.Int64

/**
 * Global execution helper that manages a TapeStack and provides simple recording scopes
 * so NN code does not need to know about recording at all.
 */

public object Execution {
    /** Global tape stack used for nested recording scopes */
    public val tapeStack: TapeStack = TapeStackImpl()

    /** Returns the current tape or null if not recording */
    public val currentTape: ExecutionTape? get() = tapeStack.currentTape

    /**
     * Execute the given block with a fresh tape pushed on the stack and recording enabled.
     * The tape is returned after the block finishes (even if it throws).
     */
    public fun withTape(block: () -> Unit): ExecutionTape {
        val tape = SimpleExecutionTape()
        tapeStack.pushTape(tape)
        try {
            tape.startRecording()
            block()
        } finally {
            tape.stopRecording()
            // Keep the tape available to the caller but remove from stack
            tapeStack.popTape()
        }
        return tape
    }

    /**
     * Utility to wrap a base TensorOps with a recording decorator that uses the global tape stack.
     */
    public fun recordingOps(base: TensorOps): TensorOps = RecordingTensorOpsDecorator(base)
}

/**
 * Minimal production TapeStack implementation supporting nesting.
 */
public class TapeStackImpl : TapeStack {
    private val stack = ArrayDeque<ExecutionTape>()

    override val currentTape: ExecutionTape? get() = stack.lastOrNull()
    override val tapes: List<ExecutionTape> get() = stack.toList()

    override fun pushTape(tape: ExecutionTape) { stack.addLast(tape) }
    override fun popTape(): ExecutionTape? = if (stack.isEmpty()) null else stack.removeLast()
    override fun clear() { stack.clear() }
    override fun isRecording(): Boolean = stack.any { it.isRecording }
}

/**
 * A simple ExecutionTape that records operations and can convert to a very simple linear graph.
 * This is intentionally minimal to enable the RecorderExecution workflow; robust wiring is tracked
 * in auto-graph-tasks.md and can replace this later.
 */
public class SimpleExecutionTape : ExecutionTape {
    private var recording: Boolean = false
    private val _operations = mutableListOf<RecordedOperation>()
    private var counter: Long = 0

    override val isRecording: Boolean get() = recording
    override val operations: List<RecordedOperation> get() = _operations.toList()

    override fun startRecording() { recording = true }
    override fun stopRecording() { recording = false }

    override fun <T : DType, V> recordOperation(
        operation: Operation,
        inputs: List<Tensor<T, V>>,
        outputs: List<Tensor<T, V>>
    ) {
        if (!recording) return
        val ts = counter++
        // Encode a stable-ish tensor identity into metadata so we can wire by provenance later.
        // We rely on object hashCode equality across the short recording window.
        val inputSpecs = inputs.mapIndexed { idx, t ->
            val name = stableInputName(operation, idx, inputs.size)
            TensorSpec(
                name = name,
                shape = t.shape.dimensions.toList(),
                dtype = (t.dtype.simpleName ?: t.dtype.toString()),
                requiresGrad = false,
                metadata = mapOf("tid" to t.hashCode())
            )
        }
        val outputSpecs = outputs.mapIndexed { idx, t ->
            val name = stableOutputName(operation, idx, outputs.size)
            TensorSpec(
                name = name,
                shape = t.shape.dimensions.toList(),
                dtype = (t.dtype.simpleName ?: t.dtype.toString()),
                requiresGrad = false,
                metadata = mapOf("tid" to t.hashCode())
            )
        }
        _operations += RecordedOperation(operation = operation, inputs = inputSpecs, outputs = outputSpecs, timestamp = ts)
    }

    override fun <T : DType, V> replay(): List<Tensor<T, V>> = emptyList()
    override fun clear() { _operations.clear(); counter = 0 }
    override fun copy(): ExecutionTape = SimpleExecutionTape().also { c ->
        if (recording) c.startRecording() else c.stopRecording()
        _operations.forEach { cOp -> (c as SimpleExecutionTape)._operations += cOp }
        (c as SimpleExecutionTape).counter = this.counter
    }
    override fun optimize(): ExecutionTape = this
    override fun prune(keepOutputs: Set<String>): ExecutionTape = this
}

// (No toComputeGraph wiring here; graph conversion is provided by DAG module DefaultExecutionTape.)

// Stable naming helpers to align with Exporters.kt expectations
private fun stableInputName(op: Operation, index: Int, total: Int): String = when (op) {
    is Conv1dOperation<*, *>, is Conv2dOperation<*, *>, is Conv3dOperation<*, *> -> when (index) {
        0 -> "input"
        1 -> "weight"
        2 -> "bias"
        else -> "input_$index"
    }
    is AddOperation<*, *> -> if (index == 0) "a" else if (index == 1) "b" else "input_$index"
    is SubtractOperation<*, *> -> if (index == 0) "a" else if (index == 1) "b" else "input_$index"
    is MultiplyOperation<*, *> -> if (index == 0) "a" else if (index == 1) "b" else "input_$index"
    is DivideOperation<*, *> -> if (index == 0) "a" else if (index == 1) "b" else "input_$index"
    is MatmulOperation<*, *> -> if (index == 0) "a" else if (index == 1) "b" else "input_$index"
    is TransposeOperation<*, *> -> "input"
    is MaxPool2dOperation<*, *> -> "input"
    is ReshapeOperation<*, *> -> if (index == 0) "input" else "input_$index"
    is FlattenOperation<*, *> -> "input"
    is ReluOperation<*, *> -> "input"
    is SoftmaxOperation<*, *> -> "input"
    is SigmoidOperation<*, *> -> "input"
    is TanhOperation<*, *> -> "input"
    is SqueezeOperation<*, *> -> "input"
    is UnsqueezeOperation<*, *> -> "input"
    else -> if (total == 1) "input" else "input_$index"
}

private fun stableOutputName(op: Operation, index: Int, total: Int): String =
    if (total == 1) "output" else "output_$index"

/**
 * Decorator over TensorOps that records every operation applied through it
 * into the current tape (if present). NN code uses this wrapper instead of
 * modifying model logic.
 */
internal class RecordingTensorOpsDecorator(private val base: TensorOps) : TensorOps {

    private fun currentTape(): ExecutionTape? = Execution.currentTape?.takeIf { it.isRecording }

    private fun <T : DType, V> record(
        operation: Operation,
        inputs: List<Tensor<T, V>>,
        outputs: List<Tensor<T, V>>
    ) { currentTape()?.recordOperation(operation, inputs, outputs) }

    // --- Arithmetic ---
    override fun <T : DType, V> add(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.add(a, b)
        record(AddOperation<T, V>(), listOf(a, b), listOf(out))
        return out
    }

    override fun <T : DType, V> subtract(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.subtract(a, b)
        record(SubtractOperation<T, V>(), listOf(a, b), listOf(out))
        return out
    }

    override fun <T : DType, V> multiply(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.multiply(a, b)
        record(MultiplyOperation<T, V>(), listOf(a, b), listOf(out))
        return out
    }

    override fun <T : DType, V> divide(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.divide(a, b)
        record(DivideOperation<T, V>(), listOf(a, b), listOf(out))
        return out
    }

    // --- Power ops ---
    override fun <T : DType, V> pow(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.pow(a, b)
        record(PowOperation<T, V>(), listOf(a, b), listOf(out))
        return out
    }

    override fun <T : DType, V> powScalar(a: Tensor<T, V>, n: Number): Tensor<T, V> {
        val out = base.powScalar(a, n)
        // Single-input + scalar exponent stashed in parameters so the
        // backward formula can recover it (a-partial is n * a^(n-1)).
        record(PowOperation<T, V>(parameters = mapOf("scalar_exponent" to n)), listOf(a), listOf(out))
        return out
    }

    // --- Scalar ops ---
    override fun <T : DType, V> addScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val out = base.addScalar(a, b)
        record(AddOperation<T, V>(), listOf(a), listOf(out))
        return out
    }

    override fun <T : DType, V> subScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val out = base.subScalar(a, b)
        record(SubtractOperation<T, V>(), listOf(a), listOf(out))
        return out
    }

    override fun <T : DType, V> mulScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val out = base.mulScalar(a, b)
        record(MultiplyOperation<T, V>(), listOf(a), listOf(out))
        return out
    }

    override fun <T : DType, V> divScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val out = base.divScalar(a, b)
        record(DivideOperation<T, V>(), listOf(a), listOf(out))
        return out
    }

    override fun <T : DType, V> rsubScalar(a: Number, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.rsubScalar(a, b)
        record(SubtractOperation<T, V>(), listOf(b), listOf(out))
        return out
    }

    override fun <T : DType, V> rdivScalar(a: Number, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.rdivScalar(a, b)
        record(DivideOperation<T, V>(), listOf(b), listOf(out))
        return out
    }

    // --- Linalg ---
    override fun <T : DType, V> matmul(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        val out = base.matmul(a, b)
        record(MatmulOperation<T, V>(), listOf(a, b), listOf(out))
        return out
    }

    override fun <T : DType, V> transpose(tensor: Tensor<T, V>): Tensor<T, V> {
        val out = base.transpose(tensor)
        record(TransposeOperation<T, V>(), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> permute(tensor: Tensor<T, V>, axes: IntArray): Tensor<T, V> {
        val out = base.permute(tensor, axes)
        // The axes are the whole meaning of the node: without them a consumer of the tape cannot
        // tell which way the data was turned (#1730).
        record(CallOperation("permute", "linalg", mapOf("axes" to axes.toList())), listOf(tensor), listOf(out))
        return out
    }

    // --- Conv/Pool ---
    override fun <T : DType, V> conv1d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Int,
        padding: Int,
        dilation: Int,
        groups: Int
    ): Tensor<T, V> {
        val out = base.conv1d(input, weight, bias, stride, padding, dilation, groups)
        val params = mapOf(
            "stride" to stride,
            "padding" to padding,
            "dilation" to dilation,
            "groups" to groups
        )
        @Suppress("UNCHECKED_CAST")
        record(
            Conv1dOperation<T, V>(params),
            listOf(input, weight) + listOfNotNull(bias) as List<Tensor<T, V>>,
            listOf(out)
        )
        return out
    }

    override fun <T : DType, V> conv2d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        dilation: Pair<Int, Int>,
        groups: Int
    ): Tensor<T, V> {
        val out = base.conv2d(input, weight, bias, stride, padding, dilation, groups)
        val params = mapOf(
            "stride" to stride,
            "padding" to padding,
            "dilation" to dilation,
            "groups" to groups
        )
        @Suppress("UNCHECKED_CAST")
        record(
            Conv2dOperation<T, V>(params),
            listOf(input, weight) + listOfNotNull(bias) as List<Tensor<T, V>>,
            listOf(out)
        )
        return out
    }

    override fun <T : DType, V> conv3d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        dilation: Triple<Int, Int, Int>,
        groups: Int
    ): Tensor<T, V> {
        val out = base.conv3d(input, weight, bias, stride, padding, dilation, groups)
        val params = mapOf(
            "stride" to stride,
            "padding" to padding,
            "dilation" to dilation,
            "groups" to groups
        )
        @Suppress("UNCHECKED_CAST")
        record(
            Conv3dOperation<T, V>(params),
            listOf(input, weight) + listOfNotNull(bias) as List<Tensor<T, V>>,
            listOf(out)
        )
        return out
    }

    override fun <T : DType, V> maxPool2d(
        input: Tensor<T, V>,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>
    ): Tensor<T, V> {
        val out = base.maxPool2d(input, kernelSize, stride, padding)
        val params = mapOf(
            "kernelSize" to kernelSize,
            "stride" to stride,
            "padding" to padding
        )
        record(MaxPool2dOperation<T, V>(params), listOf(input), listOf(out))
        return out
    }

    override fun <T : DType, V> upsample2d(
        input: Tensor<T, V>,
        scale: Pair<Int, Int>,
        mode: UpsampleMode,
        alignCorners: Boolean
    ): Tensor<T, V> {
        val out = base.upsample2d(input, scale, mode, alignCorners)
        val params = mapOf(
            "scale" to scale.toList(),
            "mode" to mode.name,
            "alignCorners" to alignCorners
        )
        record(Upsample2dOperation<T, V>(params), listOf(input), listOf(out))
        return out
    }

    override fun <T : DType, V> concat(tensors: List<Tensor<T, V>>, dim: Int): Tensor<T, V> {
        val out = base.concat(tensors, dim)
        record(
            ConcatRecordingOperation(mapOf("dim" to dim, "count" to tensors.size)),
            tensors,
            listOf(out)
        )
        return out
    }

    override fun <T : DType, V> silu(tensor: Tensor<T, V>): Tensor<T, V> {
        val out = base.silu(tensor)
        record(SimpleActivationOperation("silu"), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> gelu(tensor: Tensor<T, V>, approximate: Boolean): Tensor<T, V> {
        val out = base.gelu(tensor, approximate)
        // The flag is the node parameter every later stage reads (executor, backward, exporters).
        record(GeluOperation<T, V>(mapOf(GeluOperation.APPROXIMATE to approximate)), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> erf(tensor: Tensor<T, V>): Tensor<T, V> {
        val out = base.erf(tensor)
        record(ErfOperation<T, V>(), listOf(tensor), listOf(out))
        return out
    }

    // --- Shape ops ---
    override fun <T : DType, V> reshape(tensor: Tensor<T, V>, newShape: Shape): Tensor<T, V> {
        val out = base.reshape(tensor, newShape)
        record(ReshapeOperation<T, V>(mapOf("newShape" to newShape.dimensions)), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> flatten(tensor: Tensor<T, V>, startDim: Int, endDim: Int): Tensor<T, V> {
        val out = base.flatten(tensor, startDim, endDim)
        record(FlattenOperation<T, V>(mapOf("startDim" to startDim, "endDim" to endDim)), listOf(tensor), listOf(out))
        return out
    }

    // --- Activations ---
    override fun <T : DType, V> relu(tensor: Tensor<T, V>): Tensor<T, V> {
        val out = base.relu(tensor)
        record(ReluOperation<T, V>(), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> softmax(tensor: Tensor<T, V>, dim: Int): Tensor<T, V> {
        val out = base.softmax(tensor, dim)
        record(SoftmaxOperation<T, V>(mapOf("dim" to dim)), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> logSoftmax(tensor: Tensor<T, V>, dim: Int): Tensor<T, V> {
        val out = base.logSoftmax(tensor, dim)
        record(SoftmaxOperation<T, V>(mapOf("dim" to dim, "log" to true)), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> sigmoid(tensor: Tensor<T, V>): Tensor<T, V> {
        val out = base.sigmoid(tensor)
        record(SigmoidOperation<T, V>(), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> tanh(tensor: Tensor<T, V>): Tensor<T, V> {
        val out = base.tanh(tensor)
        record(TanhOperation<T, V>(), listOf(tensor), listOf(out))
        return out
    }

    // --- Misc ---
    override fun <T : DType, V> squeeze(tensor: Tensor<T, V>, dim: Int?): Tensor<T, V> {
        val out = base.squeeze(tensor, dim)
        record(SqueezeOperation<T, V>(mapOf("dim" to (dim ?: -1))), listOf(tensor), listOf(out))
        return out
    }

    override fun <T : DType, V> unsqueeze(tensor: Tensor<T, V>, dim: Int): Tensor<T, V> {
        val out = base.unsqueeze(tensor, dim)
        record(UnsqueezeOperation<T, V>(mapOf("dim" to dim)), listOf(tensor), listOf(out))
        return out
    }

    // --- The rest of the interface ---
    // Every operation is recorded (#1730): one that was only passed on to the base left a hole in
    // the tape, and whatever read the tape saw a different computation than the one that ran. A
    // node has the name of the operation and its non-tensor arguments under their parameter
    // names, as the generated tracing wrapper (KspTensorOps) records them; an argument that is
    // `null` is left out.

    /** Records [name] with the operands [inputs], whatever their element types, and returns [out]. */
    private fun <R : Tensor<*, *>> call(
        name: String,
        type: String,
        out: R,
        vararg inputs: Tensor<*, *>,
        parameters: Map<String, Any> = emptyMap(),
    ): R {
        @Suppress("UNCHECKED_CAST")
        record(
            CallOperation(name, type, parameters),
            inputs.toList() as List<Tensor<DType, Any?>>,
            listOf(out as Tensor<DType, Any?>),
        )
        return out
    }

    override fun <T : DType, V> split(tensor: Tensor<T, V>, splitSize: Int, dim: Int): List<Tensor<T, V>> {
        val parts = base.split(tensor, splitSize, dim)
        record(CallOperation("split", "shape", mapOf("splitSize" to splitSize, "dim" to dim)), listOf(tensor), parts)
        return parts
    }

    override fun <T : DType, V> leakyRelu(tensor: Tensor<T, V>, negativeSlope: Float): Tensor<T, V> =
        call("leakyRelu", "activation", base.leakyRelu(tensor, negativeSlope), tensor, parameters = mapOf("negativeSlope" to negativeSlope))
    override fun <T : DType, V> elu(tensor: Tensor<T, V>, alpha: Float): Tensor<T, V> =
        call("elu", "activation", base.elu(tensor, alpha), tensor, parameters = mapOf("alpha" to alpha))
    override fun <T : DType, V> avgPool2d(input: Tensor<T, V>, kernelSize: Pair<Int, Int>, stride: Pair<Int, Int>, padding: Pair<Int, Int>, countIncludePad: Boolean): Tensor<T, V> =
        call(
            "avgPool2d", "nn", base.avgPool2d(input, kernelSize, stride, padding, countIncludePad), input,
            parameters = mapOf(
                "kernelSize" to kernelSize.toList(), "stride" to stride.toList(), "padding" to padding.toList(),
                "countIncludePad" to countIncludePad,
            ),
        )

    private fun dimOf(dim: Int?): Map<String, Any> = if (dim == null) emptyMap() else mapOf("dim" to dim)

    override fun <T : DType, V> remainder(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> =
        call("remainder", "math", base.remainder(a, b), a, b)
    override fun <T : DType, V> fmod(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> =
        call("fmod", "math", base.fmod(a, b), a, b)
    override fun <T : DType, V> cumSum(tensor: Tensor<T, V>, dim: Int): Tensor<T, V> =
        call("cumSum", "math", base.cumSum(tensor, dim), tensor, parameters = mapOf("dim" to dim))
    override fun <T : DType, V> prod(tensor: Tensor<T, V>, dim: Int?): Tensor<T, V> =
        call("prod", "reduction", base.prod(tensor, dim), tensor, parameters = dimOf(dim))
    override fun <T : DType, V> sum(tensor: Tensor<T, V>, dim: Int?): Tensor<T, V> =
        call("sum", "reduction", base.sum(tensor, dim), tensor, parameters = dimOf(dim))
    override fun <T : DType, V> mean(tensor: Tensor<T, V>, dim: Int?): Tensor<T, V> =
        call("mean", "reduction", base.mean(tensor, dim), tensor, parameters = dimOf(dim))
    override fun <T : DType, V> variance(tensor: Tensor<T, V>, dim: Int?): Tensor<T, V> =
        call("variance", "reduction", base.variance(tensor, dim), tensor, parameters = dimOf(dim))
    override fun <T : DType, V> argMin(tensor: Tensor<T, V>, dim: Int): Tensor<Int64, Long> =
        call("argMin", "reduction", base.argMin(tensor, dim), tensor, parameters = mapOf("dim" to dim))
    override fun <T : DType, V> argMax(tensor: Tensor<T, V>, dim: Int): Tensor<Int64, Long> =
        call("argMax", "reduction", base.argMax(tensor, dim), tensor, parameters = mapOf("dim" to dim))

    override fun <T : DType, V> sqrt(tensor: Tensor<T, V>): Tensor<T, V> = call("sqrt", "math", base.sqrt(tensor), tensor)
    override fun <T : DType, V> log(tensor: Tensor<T, V>): Tensor<T, V> = call("log", "math", base.log(tensor), tensor)
    override fun <T : DType, V> log2(tensor: Tensor<T, V>): Tensor<T, V> = call("log2", "math", base.log2(tensor), tensor)
    override fun <T : DType, V> log10(tensor: Tensor<T, V>): Tensor<T, V> = call("log10", "math", base.log10(tensor), tensor)
    override fun <T : DType, V> abs(tensor: Tensor<T, V>): Tensor<T, V> = call("abs", "math", base.abs(tensor), tensor)
    override fun <T : DType, V> sign(tensor: Tensor<T, V>): Tensor<T, V> = call("sign", "math", base.sign(tensor), tensor)
    override fun <T : DType, V> floor(tensor: Tensor<T, V>): Tensor<T, V> = call("floor", "math", base.floor(tensor), tensor)
    override fun <T : DType, V> ceil(tensor: Tensor<T, V>): Tensor<T, V> = call("ceil", "math", base.ceil(tensor), tensor)
    override fun <T : DType, V> round(tensor: Tensor<T, V>): Tensor<T, V> = call("round", "math", base.round(tensor), tensor)
    override fun <T : DType, V> exp(tensor: Tensor<T, V>): Tensor<T, V> = call("exp", "math", base.exp(tensor), tensor)
    override fun <T : DType, V> expm1(tensor: Tensor<T, V>): Tensor<T, V> = call("expm1", "math", base.expm1(tensor), tensor)
    override fun <T : DType, V> log1p(tensor: Tensor<T, V>): Tensor<T, V> = call("log1p", "math", base.log1p(tensor), tensor)
    override fun <T : DType, V> sin(tensor: Tensor<T, V>): Tensor<T, V> = call("sin", "math", base.sin(tensor), tensor)
    override fun <T : DType, V> cos(tensor: Tensor<T, V>): Tensor<T, V> = call("cos", "math", base.cos(tensor), tensor)
    override fun <T : DType, V> stopGradient(tensor: Tensor<T, V>): Tensor<T, V> =
        call("stopGradient", "math", base.stopGradient(tensor), tensor)
    override fun <T : DType, V> clamp(tensor: Tensor<T, V>, minVal: Float, maxVal: Float): Tensor<T, V> =
        call("clamp", "math", base.clamp(tensor, minVal, maxVal), tensor, parameters = mapOf("minVal" to minVal, "maxVal" to maxVal))
    override fun <T : DType, V> tril(tensor: Tensor<T, V>, k: Int): Tensor<T, V> =
        call("tril", "linalg", base.tril(tensor, k), tensor, parameters = mapOf("k" to k))
    override fun <T : DType, V> fakeQuantize(x: Tensor<T, V>, mode: sk.ainet.lang.tensor.ops.FakeQuantMode): Tensor<T, V> =
        call("fakeQuantize", "math", base.fakeQuantize(x, mode), x, parameters = mapOf("mode" to mode.name))

    override fun <T : DType, V> lt(tensor: Tensor<T, V>, value: Float): Tensor<T, V> =
        call("lt", "comparison", base.lt(tensor, value), tensor, parameters = mapOf("value" to value))
    override fun <T : DType, V> ge(tensor: Tensor<T, V>, value: Float): Tensor<T, V> =
        call("ge", "comparison", base.ge(tensor, value), tensor, parameters = mapOf("value" to value))
    override fun <T : DType, V> greater(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        call("greater", "comparison", base.greater(a, b), a, b)
    override fun <T : DType, V> greaterEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        call("greaterEqual", "comparison", base.greaterEqual(a, b), a, b)
    override fun <T : DType, V> less(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        call("less", "comparison", base.less(a, b), a, b)
    override fun <T : DType, V> lessEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        call("lessEqual", "comparison", base.lessEqual(a, b), a, b)
    override fun <T : DType, V> equal(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        call("equal", "comparison", base.equal(a, b), a, b)
    override fun <T : DType, V> notEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        call("notEqual", "comparison", base.notEqual(a, b), a, b)
    override fun logicalNot(tensor: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> =
        call("logicalNot", "logical", base.logicalNot(tensor), tensor)
    override fun logicalAnd(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> =
        call("logicalAnd", "logical", base.logicalAnd(a, b), a, b)
    override fun logicalOr(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> =
        call("logicalOr", "logical", base.logicalOr(a, b), a, b)
    override fun logicalXor(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> =
        call("logicalXor", "logical", base.logicalXor(a, b), a, b)
    override fun <T : DType, V> where(condition: Tensor<Bool, Boolean>, a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> =
        call("where", "logical", base.where(condition, a, b), condition, a, b)

    override fun <T : DType, V> narrow(tensor: Tensor<T, V>, dim: Int, start: Int, length: Int): Tensor<T, V> =
        call("narrow", "shape", base.narrow(tensor, dim, start, length), tensor, parameters = mapOf("dim" to dim, "start" to start, "length" to length))
    override fun <T : DType, V> pad2d(tensor: Tensor<T, V>, padLeft: Int, padRight: Int, padTop: Int, padBottom: Int): Tensor<T, V> =
        call(
            "pad2d", "shape", base.pad2d(tensor, padLeft, padRight, padTop, padBottom), tensor,
            parameters = mapOf("padLeft" to padLeft, "padRight" to padRight, "padTop" to padTop, "padBottom" to padBottom),
        )
    override fun <T : DType, V> unfold(tensor: Tensor<T, V>, dim: Int, size: Int, step: Int): Tensor<T, V> =
        call("unfold", "shape", base.unfold(tensor, dim, size, step), tensor, parameters = mapOf("dim" to dim, "size" to size, "step" to step))
    override fun <T : DType, TTo : DType, V> convert(tensor: Tensor<T, V>, targetType: TTo): Tensor<TTo, V> =
        call("convert", "cast", base.convert(tensor, targetType), tensor, parameters = mapOf("targetType" to targetType.toString()))
    override fun <T : DType, V> gather(input: Tensor<T, V>, indices: Tensor<DType, *>, dim: Int): Tensor<T, V> =
        call("gather", "indexing", base.gather(input, indices, dim), input, indices, parameters = mapOf("dim" to dim))
    override fun <T : DType, V> indexSelect(input: Tensor<T, V>, indices: Tensor<DType, *>, dim: Int): Tensor<T, V> =
        call("indexSelect", "indexing", base.indexSelect(input, indices, dim), input, indices, parameters = mapOf("dim" to dim))
    override fun <T : DType, V> gatherElements(input: Tensor<T, V>, indices: Tensor<DType, *>, dim: Int): Tensor<T, V> =
        call("gatherElements", "indexing", base.gatherElements(input, indices, dim), input, indices, parameters = mapOf("dim" to dim))
    override fun <T : DType, V> gatherNd(input: Tensor<T, V>, indices: Tensor<DType, *>, batchDims: Int): Tensor<T, V> =
        call("gatherNd", "indexing", base.gatherNd(input, indices, batchDims), input, indices, parameters = mapOf("batchDims" to batchDims))
    override fun <T : DType, V> scatterNd(
        input: Tensor<T, V>,
        indices: Tensor<DType, *>,
        updates: Tensor<T, V>,
        reduction: sk.ainet.lang.tensor.ops.ScatterReduction,
    ): Tensor<T, V> = call(
        "scatterNd", "indexing", base.scatterNd(input, indices, updates, reduction), input, indices, updates,
        parameters = mapOf("reduction" to reduction.name),
    )
    override fun <T : DType, V> nonMaxSuppression(
        boxes: Tensor<T, V>,
        scores: Tensor<T, V>,
        maxOutputBoxesPerClass: Int,
        iouThreshold: Float,
        scoreThreshold: Float,
        centerPointBox: Boolean,
    ): Tensor<sk.ainet.lang.types.Int64, Long> = call(
        "nonMaxSuppression", "indexing",
        base.nonMaxSuppression(boxes, scores, maxOutputBoxesPerClass, iouThreshold, scoreThreshold, centerPointBox),
        boxes, scores,
        parameters = mapOf(
            "maxOutputBoxesPerClass" to maxOutputBoxesPerClass, "iouThreshold" to iouThreshold,
            "scoreThreshold" to scoreThreshold, "centerPointBox" to centerPointBox,
        ),
    )
    override fun <T : DType, V> roiAlign(
        input: Tensor<T, V>,
        rois: Tensor<T, V>,
        batchIndices: Tensor<DType, *>,
        outputHeight: Int,
        outputWidth: Int,
        samplingRatio: Int,
        spatialScale: Float,
        aligned: Boolean,
        mode: sk.ainet.lang.tensor.ops.RoiAlignMode,
    ): Tensor<T, V> = call(
        "roiAlign", "indexing",
        base.roiAlign(input, rois, batchIndices, outputHeight, outputWidth, samplingRatio, spatialScale, aligned, mode),
        input, rois, batchIndices,
        parameters = mapOf(
            "outputHeight" to outputHeight, "outputWidth" to outputWidth, "samplingRatio" to samplingRatio,
            "spatialScale" to spatialScale, "aligned" to aligned, "mode" to mode.name,
        ),
    )

    /** One operation with two outputs: the values, then their positions. */
    override fun <T : DType, V> topK(tensor: Tensor<T, V>, k: Int, dim: Int, largest: Boolean): sk.ainet.lang.tensor.ops.TopK<T, V> {
        val top = base.topK(tensor, k, dim, largest)
        @Suppress("UNCHECKED_CAST")
        record(
            CallOperation("topK", "indexing", mapOf("k" to k, "dim" to dim, "largest" to largest)),
            listOf(tensor as Tensor<DType, Any?>),
            listOf(top.values as Tensor<DType, Any?>, top.indices as Tensor<DType, Any?>),
        )
        return top
    }

    override fun <T : DType, V> convTranspose1d(
        input: Tensor<T, V>, weight: Tensor<T, V>, bias: Tensor<T, V>?,
        stride: Int, padding: Int, outputPadding: Int, dilation: Int, groups: Int
    ): Tensor<T, V> = call(
        "convTranspose1d", "nn",
        base.convTranspose1d(input, weight, bias, stride, padding, outputPadding, dilation, groups),
        *listOfNotNull(input, weight, bias).toTypedArray(),
        parameters = mapOf(
            "stride" to stride, "padding" to padding, "outputPadding" to outputPadding, "dilation" to dilation,
            "groups" to groups,
        ),
    )
    override fun <T : DType, V> convTranspose2d(
        input: Tensor<T, V>, weight: Tensor<T, V>, bias: Tensor<T, V>?,
        stride: Pair<Int, Int>, padding: Pair<Int, Int>, outputPadding: Pair<Int, Int>, dilation: Pair<Int, Int>, groups: Int
    ): Tensor<T, V> = call(
        "convTranspose2d", "nn",
        base.convTranspose2d(input, weight, bias, stride, padding, outputPadding, dilation, groups),
        *listOfNotNull(input, weight, bias).toTypedArray(),
        parameters = mapOf(
            "stride" to stride.toList(), "padding" to padding.toList(), "outputPadding" to outputPadding.toList(),
            "dilation" to dilation.toList(), "groups" to groups,
        ),
    )
    override fun <T : DType, V> scaledDotProductAttention(
        query: Tensor<T, V>, key: Tensor<T, V>, value: Tensor<T, V>,
        mask: Tensor<T, V>?, scale: Float, causal: Boolean,
        keyLengths: Tensor<DType, *>?, window: Int, rightContext: Int
    ): Tensor<T, V> {
        val out = base.scaledDotProductAttention(query, key, value, mask, scale, causal, keyLengths, window, rightContext)
        // #1343: the mask rules travel as parameters (`maskKind` derived from them) and `keyLengths`
        // as the last operand, after the optional dense mask — the layout
        // ScaledDotProductAttentionOperation.operandLayout resolves.
        val params = ScaledDotProductAttentionOperation.parameters(scale, causal, window, rightContext, keyLengths != null)
        @Suppress("UNCHECKED_CAST")
        val inputs = listOfNotNull(query, key, value, mask, keyLengths) as List<Tensor<T, V>>
        record(ScaledDotProductAttentionOperation(params), inputs, listOf(out))
        return out
    }
}

/**
 * An operation the tape knows by its [name] and [parameters] only: what the decorator records for
 * every operation that has no class of its own under `sk.ainet.lang.tensor.ops`.
 */
private class CallOperation(
    name: String,
    type: String,
    override val parameters: Map<String, Any> = emptyMap(),
) : BaseOperation(name, type, parameters) {
    override fun <T : DType, V> execute(inputs: List<Tensor<T, V>>): List<Tensor<T, V>> =
        throw UnsupportedOperationException("execute not supported in recording op")

    override fun validateInputs(inputs: List<TensorSpec>): ValidationResult =
        if (inputs.isEmpty()) ValidationResult.Invalid(listOf("$name requires an input")) else ValidationResult.Valid

    /** Not known here: the recorded node carries the shapes and types of the tensors that were computed. */
    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> = emptyList()

    override fun clone(newParameters: Map<String, Any>): Operation = CallOperation(name, type, newParameters)
}

private class ConcatRecordingOperation(
    override val parameters: Map<String, Any> = emptyMap()
) : BaseOperation("concat", "shape", parameters) {
    override fun <T : DType, V> execute(inputs: List<Tensor<T, V>>): List<Tensor<T, V>> =
        throw UnsupportedOperationException("execute not supported in recording op")

    override fun validateInputs(inputs: List<TensorSpec>): ValidationResult =
        if (inputs.size < 2) ValidationResult.Invalid(listOf("concat requires at least 2 inputs")) else ValidationResult.Valid

    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> {
        // validateInputs ensures at least 2 inputs, so first() is safe
        val first = inputs.first()
        return listOf(
            TensorSpec(
                name = "concat_output",
                shape = first.shape,
                dtype = first.dtype,
                requiresGrad = inputs.any { it.requiresGrad }
            )
        )
    }

    override fun clone(newParameters: Map<String, Any>): Operation = ConcatRecordingOperation(newParameters)
}

private class SimpleActivationOperation(
    activationName: String
) : BaseOperation(activationName, "activation", emptyMap()) {
    override fun <T : DType, V> execute(inputs: List<Tensor<T, V>>): List<Tensor<T, V>> =
        throw UnsupportedOperationException("execute not supported in recording op")

    override fun validateInputs(inputs: List<TensorSpec>): ValidationResult =
        if (inputs.size != 1) ValidationResult.Invalid(listOf("Activation requires 1 input")) else ValidationResult.Valid

    override fun inferOutputs(inputs: List<TensorSpec>): List<TensorSpec> =
        listOf(
            TensorSpec(
                name = "activation_output",
                // validateInputs ensures exactly 1 input, so first() is safe
                shape = inputs.first().shape,
                dtype = inputs.first().dtype,
                requiresGrad = inputs.any { it.requiresGrad }
            )
        )

    override fun clone(newParameters: Map<String, Any>): Operation = SimpleActivationOperation(name)
}
