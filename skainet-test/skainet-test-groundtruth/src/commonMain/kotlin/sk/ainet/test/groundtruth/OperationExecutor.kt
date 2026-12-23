package sk.ainet.test.groundtruth

import sk.ainet.lang.tensor.DataTensor

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.normalization.GroupNormalization
import sk.ainet.lang.tensor.GradState
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.hardSigmoid
import sk.ainet.lang.tensor.hardSwish
import sk.ainet.lang.nn.loss.CrossEntropyLoss
import sk.ainet.lang.nn.loss.DistillationLoss
import sk.ainet.lang.nn.loss.Loss
import sk.ainet.lang.nn.loss.MAPELoss
import sk.ainet.lang.nn.loss.MSLELoss
import sk.ainet.lang.nn.loss.Reduction
import sk.ainet.lang.tensor.avgPool1d
import sk.ainet.lang.tensor.crop2d
import sk.ainet.lang.tensor.globalAvgPool2d
import sk.ainet.lang.tensor.globalMaxPool2d
import sk.ainet.lang.tensor.maxPool1d
import sk.ainet.lang.tensor.mish
import sk.ainet.lang.tensor.prelu
import sk.ainet.lang.tensor.relu6
import sk.ainet.lang.tensor.selu
import sk.ainet.lang.tensor.softplus
import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import kotlin.reflect.KClass

/**
 * Executes SKaiNET operations based on ground truth test cases.
 * Maps operation names to their corresponding TensorOps methods.
 *
 * An operation the reference has as a function but SKaiNET has as a layer (`group_norm`) is
 * run through that layer, built with the case's inputs as its parameters. A layer's forward
 * pass needs an execution context, so such a case needs [context].
 */
public class OperationExecutor(
    private val ops: TensorOps,
    private val dataFactory: TensorDataFactory = DenseTensorDataFactory(),
    private val context: ExecutionContext? = null
) {

    /**
     * The context the composite operations (the ones that are extensions, not members of [TensorOps])
     * take their operations from: [context], or one that has only [ops].
     */
    private val scope: ExecutionContext = context ?: OpsOnlyContext(ops, dataFactory)

    /**
     * Execute an operation from a ground truth test case.
     *
     * @param testCase The test case containing inputs and operation name
     * @param params Optional operation parameters (stride, padding, etc.)
     * @return The output tensor from SKaiNET
     */
    public fun execute(
        testCase: GroundTruthTestCase,
        params: OperationParams = OperationParams()
    ): Tensor<FP32, Float> {
        // Convert ground truth inputs to SKaiNET tensors
        val inputs = testCase.inputs.mapValues { (_, gtTensor) ->
            createTensor(gtTensor)
        }

        return executeOperation(testCase.operationName, inputs, params)
    }

    /**
     * Execute a named operation with the given inputs.
     */
    public fun executeOperation(
        operationName: String,
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams = OperationParams()
    ): Tensor<FP32, Float> {
        context(scope) {
            val normalizedName = normalizeOperationName(operationName)

            return when (normalizedName) {
                // Basic arithmetic
                "add" -> {
                    val (a, b) = getTwoInputs(inputs)
                    ops.add(a, b)
                }
                "subtract", "sub" -> {
                    val (a, b) = getTwoInputs(inputs)
                    ops.subtract(a, b)
                }
                "multiply", "mul" -> {
                    val (a, b) = getTwoInputs(inputs)
                    ops.multiply(a, b)
                }
                "divide", "div" -> {
                    val (a, b) = getTwoInputs(inputs)
                    ops.divide(a, b)
                }

                // Matrix operations
                "matmul", "mm", "bmm" -> {
                    val (a, b) = getTwoInputs(inputs)
                    ops.matmul(a, b)
                }
                "transpose" -> {
                    val a = getSingleInput(inputs)
                    ops.transpose(a)
                }
                "permute" -> {
                    val a = getSingleInput(inputs)
                    val axes = requireNotNull(params.axes) { "permute: the case has no op.dims" }
                    ops.permute(a, axes.toIntArray())
                }

                // Convolution operations
                "conv2d", "basic_2d_convolution", "strided_convolution", "padded_convolution",
                "dilated_convolution", "depthwise_convolution", "grouped_convolution" -> {
                    executeConv2d(inputs, params)
                }
                "conv1d" -> {
                    executeConv1d(inputs, params)
                }
                "conv_transpose2d", "convtranspose2d" -> {
                    executeConvTranspose2d(inputs, params)
                }

                // Normalization
                "group_norm", "groupnorm" -> {
                    executeGroupNorm(inputs, params)
                }

                // Padding and cropping of a feature map: [left, right, top, bottom]
                "zero_pad2d" -> {
                    val (left, right, top, bottom) = fourSides(params.pad, "zero_pad2d", "op.pad")
                    ops.pad2d(getSingleInput(inputs), left, right, top, bottom)
                }
                "crop2d" -> {
                    val (left, right, top, bottom) = fourSides(params.crop, "crop2d", "op.crop")
                    getSingleInput(inputs).crop2d(left, right, top, bottom)
                }

                // Losses: input_0 holds the predictions, input_1 the targets
                "msle_loss" -> executeLoss(MSLELoss(), inputs, params)
                "mape_loss" -> executeLoss(MAPELoss(), inputs, params)
                // Distillation: input_0 holds the student logits, input_1 the teacher logits
                "distillation" -> executeLoss(DistillationLoss(params.temperature ?: 1f), inputs, params)
                // Cross-entropy: input_1 holds the class index of each sample
                "cross_entropy" -> executeCrossEntropy(inputs, params)

                // Attention
                "scaled_dot_product_attention", "sdpa" -> {
                    executeAttention(inputs, params)
                }

                // Pooling operations
                "maxpool2d", "max_pool2d" -> {
                    val input = getInput(inputs, "input", "input_0", "x")
                    ops.maxPool2d(
                        input,
                        kernelSize = params.kernelSize ?: (2 to 2),
                        stride = params.stride ?: params.kernelSize ?: (2 to 2),
                        padding = params.padding ?: (0 to 0)
                    )
                }
                "avgpool2d", "avg_pool2d" -> {
                    val input = getInput(inputs, "input", "input_0", "x")
                    ops.avgPool2d(
                        input,
                        kernelSize = params.kernelSize ?: (2 to 2),
                        stride = params.stride ?: params.kernelSize ?: (2 to 2),
                        padding = params.padding ?: (0 to 0)
                    )
                }

                "global_avg_pool2d" -> getSingleInput(inputs).globalAvgPool2d(params.keepDims ?: false)
                "global_max_pool2d" -> getSingleInput(inputs).globalMaxPool2d(params.keepDims ?: false)
                // A fixture writes a 1D kernel, stride or padding as one number, which is read as a pair.
                "max_pool1d" -> {
                    val kernel = requireNotNull(params.kernelSize) { "max_pool1d needs op.kernel_size" }.first
                    getSingleInput(inputs).maxPool1d(kernel, params.stride?.first ?: kernel, params.padding?.first ?: 0)
                }
                "avg_pool1d" -> {
                    val kernel = requireNotNull(params.kernelSize) { "avg_pool1d needs op.kernel_size" }.first
                    getSingleInput(inputs).avgPool1d(
                        kernel,
                        params.stride?.first ?: kernel,
                        params.padding?.first ?: 0,
                        params.countIncludePad ?: true,
                    )
                }

                // Activation functions
                "relu" -> {
                    val a = getSingleInput(inputs)
                    ops.relu(a)
                }
                "leakyrelu", "leaky_relu" -> {
                    val a = getSingleInput(inputs)
                    ops.leakyRelu(a, params.negativeSlope ?: 0.01f)
                }
                "elu" -> {
                    val a = getSingleInput(inputs)
                    ops.elu(a, params.alpha ?: 1.0f)
                }
                "sigmoid" -> {
                    val a = getSingleInput(inputs)
                    ops.sigmoid(a)
                }
                "relu6" -> getSingleInput(inputs).relu6()
                "hardsigmoid", "hard_sigmoid" -> getSingleInput(inputs).hardSigmoid()
                "hardswish", "hard_swish" -> getSingleInput(inputs).hardSwish()
                "softplus" -> getSingleInput(inputs).softplus(params.beta ?: 1f)
                "mish" -> getSingleInput(inputs).mish()
                "selu" -> getSingleInput(inputs).selu()
                "prelu" -> {
                    val input = getInput(inputs, "input", "input_0", "x")
                    input.prelu(getInput(inputs, "weight", "input_1"))
                }
                "silu", "swish" -> {
                    val a = getSingleInput(inputs)
                    ops.silu(a)
                }
                "gelu" -> {
                    val a = getSingleInput(inputs)
                    ops.gelu(a, params.approximate ?: true)
                }
                "erf" -> {
                    val a = getSingleInput(inputs)
                    ops.erf(a)
                }
                "softmax" -> {
                    val a = getSingleInput(inputs)
                    ops.softmax(a, params.dim ?: -1)
                }
                "logsoftmax", "log_softmax" -> {
                    val a = getSingleInput(inputs)
                    ops.logSoftmax(a, params.dim ?: -1)
                }

                // Shape operations
                "flatten" -> {
                    val a = getSingleInput(inputs)
                    ops.flatten(a, params.startDim ?: 0, params.endDim ?: -1)
                }
                "reshape" -> {
                    val a = getSingleInput(inputs)
                    // Reshape target shape should come from params or expected output
                    throw UnsupportedOperationException("Reshape requires target shape parameter")
                }
                "squeeze" -> {
                    val a = getSingleInput(inputs)
                    ops.squeeze(a, params.dim)
                }
                "unsqueeze" -> {
                    val a = getSingleInput(inputs)
                    ops.unsqueeze(a, params.dim ?: 0)
                }

                // Reduction operations
                "sum" -> {
                    val a = getSingleInput(inputs)
                    ops.sum(a, params.dim)
                }
                "mean" -> {
                    val a = getSingleInput(inputs)
                    ops.mean(a, params.dim)
                }
                "variance", "var" -> {
                    val a = getSingleInput(inputs)
                    ops.variance(a, params.dim)
                }

                // Comparisons, logic and where (TS-024). A fixture stores a boolean tensor as 1 and
                // 0, so a boolean operand is cast to Bool on the way in and a result on the way out.
                "greater" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.greater(a, b)) }
                "greater_equal" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.greaterEqual(a, b)) }
                "less" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.less(a, b)) }
                "less_equal" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.lessEqual(a, b)) }
                "equal" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.equal(a, b)) }
                "not_equal" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.notEqual(a, b)) }
                "logical_not" -> asNumber(ops.logicalNot(asBool(getSingleInput(inputs))))
                "logical_and" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.logicalAnd(asBool(a), asBool(b))) }
                "logical_or" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.logicalOr(asBool(a), asBool(b))) }
                "logical_xor" -> getTwoInputs(inputs).let { (a, b) -> asNumber(ops.logicalXor(asBool(a), asBool(b))) }
                "where" -> ops.where(
                    asBool(getInput(inputs, "condition", "input_0")),
                    getInput(inputs, "input_1"),
                    getInput(inputs, "input_2"),
                )

                else -> throw UnsupportedOperationException(
                    "Operation '$operationName' (normalized: '$normalizedName') is not supported"
                )
            }
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun asBool(tensor: Tensor<FP32, Float>): Tensor<Bool, Boolean> =
        ops.convert(tensor, Bool) as Tensor<Bool, Boolean>

    @Suppress("UNCHECKED_CAST")
    private fun asNumber(mask: Tensor<Bool, Boolean>): Tensor<FP32, Float> =
        ops.convert(mask, FP32) as Tensor<FP32, Float>

    /**
     * Create a SKaiNET tensor from a ground truth tensor.
     */
    public fun createTensor(gtTensor: GroundTruthTensor): Tensor<FP32, Float> {
        val data = dataFactory.fromFloatArray<FP32, Float>(gtTensor.shape, FP32::class, gtTensor.data)
        return DataTensor(data, FP32::class)
    }

    private fun executeConv2d(
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams
    ): Tensor<FP32, Float> {
        val input = getInput(inputs, "input", "input_0", "x")
        val weight = getInput(inputs, "weight", "input_1", "conv.weight")
        val bias = getInputOrNull(inputs, "bias", "input_2", "conv.bias")

        return ops.conv2d(
            input = input,
            weight = weight,
            bias = bias,
            stride = params.stride ?: (1 to 1),
            padding = params.padding ?: (0 to 0),
            dilation = params.dilation ?: (1 to 1),
            groups = params.groups ?: 1
        )
    }

    private fun executeConv1d(
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams
    ): Tensor<FP32, Float> {
        val input = getInput(inputs, "input", "input_0", "x")
        val weight = getInput(inputs, "weight", "input_1")
        val bias = getInputOrNull(inputs, "bias", "input_2")

        return ops.conv1d(
            input = input,
            weight = weight,
            bias = bias,
            stride = params.stride?.first ?: 1,
            padding = params.padding?.first ?: 0,
            dilation = params.dilation?.first ?: 1,
            groups = params.groups ?: 1
        )
    }

    private fun executeConvTranspose2d(
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams
    ): Tensor<FP32, Float> {
        val input = getInput(inputs, "input", "input_0", "x")
        val weight = getInput(inputs, "weight", "input_1")
        val bias = getInputOrNull(inputs, "bias", "input_2")

        return ops.convTranspose2d(
            input = input,
            weight = weight,
            bias = bias,
            stride = params.stride ?: (1 to 1),
            padding = params.padding ?: (0 to 0),
            outputPadding = params.outputPadding ?: (0 to 0),
            dilation = params.dilation ?: (1 to 1),
            groups = params.groups ?: 1
        )
    }

    private fun fourSides(values: List<Int>?, operation: String, key: String): List<Int> {
        require(values != null && values.size == 4) { "$operation needs $key = [left, right, top, bottom], found $values" }
        return values
    }

    /** A loss case: `op.reduction` is required, and a loss needs an execution context. */
    private fun executeLoss(
        loss: Loss,
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams,
    ): Tensor<FP32, Float> {
        val ctx = requireNotNull(context) { "A loss case needs an execution context: GroundTruthValidator(context)" }
        val reduction = when (params.reduction) {
            "mean" -> Reduction.MEAN
            "sum" -> Reduction.SUM
            "none" -> Reduction.NONE
            else -> throw IllegalArgumentException("A loss case needs op.reduction (mean, sum or none), found ${params.reduction}")
        }
        return loss.forward(getInput(inputs, "input_0"), getInput(inputs, "input_1"), ctx, reduction)
    }

    /**
     * `cross_entropy` runs [CrossEntropyLoss] with class indices: `input_0` is the logits
     * `[N, C]`, `input_1` the class index of each sample, stored as a float like every tensor
     * of a case. `op.reduction` is `mean`, `sum` or `none`.
     */
    private fun executeCrossEntropy(
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams
    ): Tensor<FP32, Float> {
        val ctx = requireNotNull(context) {
            "cross_entropy runs a loss and needs an execution context: create the executor or the validator with one"
        }
        val logits = getInput(inputs, "input_0")
        val classes = getInput(inputs, "input_1")
        val targets = ctx.fromIntArray<Int32, Int>(
            classes.shape,
            Int32::class,
            IntArray(classes.shape.volume) { classes.data.copyToFloatArray()[it].toInt() },
        )
        val reduction = when (params.reduction) {
            "mean" -> Reduction.MEAN
            "sum" -> Reduction.SUM
            "none" -> Reduction.NONE
            else -> throw IllegalArgumentException(
                "cross_entropy needs op.reduction (mean, sum or none), found ${params.reduction}"
            )
        }
        return CrossEntropyLoss().forward(logits, targets, ctx, reduction)
    }

    /**
     * `group_norm` runs the [GroupNormalization] layer. With a weight (`input_1`) and a bias
     * (`input_2`) the layer is affine and takes them as its parameters; with the input alone
     * it is not affine. The default `eps` is that of the reference, `1e-5`.
     */
    private fun executeGroupNorm(
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams
    ): Tensor<FP32, Float> {
        val ctx = requireNotNull(context) {
            "group_norm runs a layer and needs an execution context: " +
                "create the executor or the validator with one"
        }
        val input = getInput(inputs, "input", "input_0", "x")
        val weight = getInputOrNull(inputs, "weight", "input_1")
        val bias = getInputOrNull(inputs, "bias", "input_2")
        require((weight == null) == (bias == null)) {
            "group_norm takes the input alone, or the input with a weight and a bias; found ${inputs.keys}"
        }
        val numGroups = requireNotNull(params.numGroups) { "group_norm needs op.num_groups" }
        require(input.shape.rank >= 2) { "group_norm needs an input [N, C, ...], found ${input.shape}" }

        val layer = GroupNormalization<FP32, Float>(
            numGroups = numGroups,
            numChannels = input.shape.dimensions[1],
            eps = params.eps ?: 1e-5,
            affine = weight != null,
            name = "group_norm",
            initGamma = weight,
            initBeta = bias,
        )
        return layer.forward(input, ctx)
    }

    /**
     * `scaled_dot_product_attention` takes query, key and value as `input_0 … input_2` and an
     * additive dense mask as an optional `input_3`. The mask rules are parameters: `op.causal`,
     * `op.key_lengths` (one length per batch row), `op.window` and `op.right_context`. Without
     * `op.scale` the scores are scaled by `1/sqrt(headDim)`, as in the reference.
     */
    private fun executeAttention(
        inputs: Map<String, Tensor<FP32, Float>>,
        params: OperationParams
    ): Tensor<FP32, Float> {
        val query = getInput(inputs, "query", "input_0")
        val key = getInput(inputs, "key", "input_1")
        val value = getInput(inputs, "value", "input_2")
        val mask = getInputOrNull(inputs, "mask", "input_3")

        val keyLengths = params.keyLengths?.let { lengths ->
            val batch = query.shape.dimensions[0]
            require(lengths.size == batch) {
                "scaled_dot_product_attention: op.key_lengths has ${lengths.size} value(s), the batch has $batch"
            }
            val data = dataFactory.fromIntArray<Int32, Int>(Shape(batch), Int32::class, lengths.toIntArray())
            @Suppress("UNCHECKED_CAST")
            DataTensor(data, Int32::class) as Tensor<DType, *>
        }

        return ops.scaledDotProductAttention(
            query = query,
            key = key,
            value = value,
            mask = mask,
            scale = params.scale ?: 0f,
            causal = params.causal ?: false,
            keyLengths = keyLengths,
            window = params.window ?: 0,
            rightContext = params.rightContext ?: 0
        )
    }

    private fun normalizeOperationName(name: String): String {
        return name.lowercase()
            .replace(" ", "_")
            .replace("-", "_")
            .trim()
    }

    private fun getSingleInput(inputs: Map<String, Tensor<FP32, Float>>): Tensor<FP32, Float> {
        return when {
            inputs.size == 1 -> inputs.values.first()
            inputs.containsKey("input") -> inputs["input"]!!
            inputs.containsKey("input_0") -> inputs["input_0"]!!
            inputs.containsKey("x") -> inputs["x"]!!
            else -> throw IllegalArgumentException(
                "Cannot determine single input from keys: ${inputs.keys}"
            )
        }
    }

    private fun getTwoInputs(
        inputs: Map<String, Tensor<FP32, Float>>
    ): Pair<Tensor<FP32, Float>, Tensor<FP32, Float>> {
        return when {
            inputs.size == 2 -> {
                val sorted = inputs.entries.sortedBy { it.key }
                sorted[0].value to sorted[1].value
            }
            inputs.containsKey("a") && inputs.containsKey("b") -> {
                inputs["a"]!! to inputs["b"]!!
            }
            inputs.containsKey("input_0") && inputs.containsKey("input_1") -> {
                inputs["input_0"]!! to inputs["input_1"]!!
            }
            else -> throw IllegalArgumentException(
                "Cannot determine two inputs from keys: ${inputs.keys}"
            )
        }
    }

    private fun getInput(
        inputs: Map<String, Tensor<FP32, Float>>,
        vararg names: String
    ): Tensor<FP32, Float> {
        for (name in names) {
            inputs[name]?.let { return it }
        }
        throw IllegalArgumentException(
            "No input found with names: ${names.toList()}, available: ${inputs.keys}"
        )
    }

    private fun getInputOrNull(
        inputs: Map<String, Tensor<FP32, Float>>,
        vararg names: String
    ): Tensor<FP32, Float>? {
        for (name in names) {
            inputs[name]?.let { return it }
        }
        return null
    }
}

/**
 * Builder for creating operation parameters from test case metadata or defaults.
 */
public class OperationParamsBuilder {
    private var stride: Pair<Int, Int>? = null
    private var padding: Pair<Int, Int>? = null
    private var dilation: Pair<Int, Int>? = null
    private var groups: Int? = null
    private var kernelSize: Pair<Int, Int>? = null
    private var dim: Int? = null
    private var startDim: Int? = null
    private var endDim: Int? = null
    private var negativeSlope: Float? = null
    private var alpha: Float? = null
    private var approximate: Boolean? = null
    private var outputPadding: Pair<Int, Int>? = null
    private var numGroups: Int? = null
    private var eps: Double? = null
    private var scale: Float? = null
    private var causal: Boolean? = null
    private var keyLengths: List<Int>? = null
    private var axes: List<Int>? = null
    private var window: Int? = null
    private var rightContext: Int? = null
    private var beta: Float? = null

    public fun stride(h: Int, w: Int): OperationParamsBuilder {
        stride = h to w
        return this
    }

    public fun stride(value: Int): OperationParamsBuilder = stride(value, value)

    public fun padding(h: Int, w: Int): OperationParamsBuilder {
        padding = h to w
        return this
    }

    public fun padding(value: Int): OperationParamsBuilder = padding(value, value)

    public fun dilation(h: Int, w: Int): OperationParamsBuilder {
        dilation = h to w
        return this
    }

    public fun dilation(value: Int): OperationParamsBuilder = dilation(value, value)

    public fun outputPadding(h: Int, w: Int): OperationParamsBuilder {
        outputPadding = h to w
        return this
    }

    public fun outputPadding(value: Int): OperationParamsBuilder = outputPadding(value, value)

    public fun numGroups(value: Int): OperationParamsBuilder {
        numGroups = value
        return this
    }

    public fun eps(value: Double): OperationParamsBuilder {
        eps = value
        return this
    }

    public fun scale(value: Float): OperationParamsBuilder {
        scale = value
        return this
    }

    public fun causal(value: Boolean = true): OperationParamsBuilder {
        causal = value
        return this
    }

    /** The input axis each output axis of a permute takes. */
    public fun axes(vararg dims: Int): OperationParamsBuilder {
        axes = dims.toList()
        return this
    }

    public fun keyLengths(vararg lengths: Int): OperationParamsBuilder {
        keyLengths = lengths.toList()
        return this
    }

    /** A sliding window of [size] keys, with [rightContext] keys of lookahead. */
    public fun window(size: Int, rightContext: Int = 0): OperationParamsBuilder {
        window = size
        this.rightContext = rightContext
        return this
    }

    public fun beta(value: Float): OperationParamsBuilder {
        beta = value
        return this
    }

    public fun groups(value: Int): OperationParamsBuilder {
        groups = value
        return this
    }

    public fun kernelSize(h: Int, w: Int): OperationParamsBuilder {
        kernelSize = h to w
        return this
    }

    public fun kernelSize(value: Int): OperationParamsBuilder = kernelSize(value, value)

    public fun dim(value: Int): OperationParamsBuilder {
        dim = value
        return this
    }

    public fun startDim(value: Int): OperationParamsBuilder {
        startDim = value
        return this
    }

    public fun endDim(value: Int): OperationParamsBuilder {
        endDim = value
        return this
    }

    public fun negativeSlope(value: Float): OperationParamsBuilder {
        negativeSlope = value
        return this
    }

    public fun approximate(value: Boolean): OperationParamsBuilder {
        approximate = value
        return this
    }

    public fun alpha(value: Float): OperationParamsBuilder {
        alpha = value
        return this
    }

    public fun build(): OperationParams = OperationParams(
        stride = stride,
        padding = padding,
        dilation = dilation,
        groups = groups,
        kernelSize = kernelSize,
        dim = dim,
        startDim = startDim,
        endDim = endDim,
        negativeSlope = negativeSlope,
        alpha = alpha,
        approximate = approximate,
        outputPadding = outputPadding,
        numGroups = numGroups,
        eps = eps,
        scale = scale,
        causal = causal,
        keyLengths = keyLengths,
        window = window,
        rightContext = rightContext,
        axes = axes,
        beta = beta
    )
}

/**
 * DSL function for building operation parameters.
 */
public fun operationParams(block: OperationParamsBuilder.() -> Unit): OperationParams {
    return OperationParamsBuilder().apply(block).build()
}

/** A context with the given operations and nothing else of its own. */
private class OpsOnlyContext(
    override val ops: TensorOps,
    dataFactory: TensorDataFactory,
) : ExecutionContext by sk.ainet.context.DataOnlyExecutionContext(dataFactory)
