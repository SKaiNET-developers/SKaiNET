package sk.ainet.test.groundtruth

import sk.ainet.lang.tensor.Shape

/**
 * Represents a single ground truth test case loaded from a GGUF file.
 * Contains input tensors, expected output, and metadata about the operation being tested.
 */
public data class GroundTruthTestCase(
    /** Human-readable description of the test case */
    val description: String,

    /** Name of the operation being tested (e.g., "conv2d", "matmul", "relu") */
    val operationName: String,

    /** Input tensors mapped by name */
    val inputs: Map<String, GroundTruthTensor>,

    /** Expected output tensor from PyTorch execution */
    val expectedOutput: GroundTruthTensor,

    /** Optional expected gradients for each input (for backward pass validation) */
    val expectedGradients: Map<String, GroundTruthTensor>? = null,

    /** Test suite identifier (e.g., "TS-001") */
    val testSuite: String? = null,

    /** Use case identifier (e.g., "UC-001") */
    val useCase: String? = null,

    /** Path to the source GGUF file */
    val sourcePath: String? = null,

    /**
     * Operation parameters as written by the Python side's `op.*` GGUF metadata keys
     * (e.g. `op.padding` -> `"padding" to 1`), decoded to Int/Float/String/List<Int>/List<Float>
     * per value. See [resolvedParams] to turn this into a typed [OperationParams].
     */
    val rawOpParams: Map<String, Any> = emptyMap()
)

/**
 * Maps [GroundTruthTestCase.rawOpParams] onto [OperationParams]'s named, typed fields.
 * A scalar value (`op.padding = 1`) becomes a symmetric pair for the height/width-style
 * params, matching how [OperationParamsBuilder.padding] already turns a single Int into
 * `(value, value)` — the Python side writes symmetric params as a plain scalar, not a
 * 2-element array (see `skainet-ground-truth`'s `op_params={"padding": 1, ...}` usage).
 */
public fun GroundTruthTestCase.resolvedParams(): OperationParams {
    fun pair(name: String): Pair<Int, Int>? = when (val v = rawOpParams[name]) {
        is Int -> v to v
        is Float -> v.toInt() to v.toInt()
        is List<*> -> when (v.size) {
            1 -> (v[0] as Number).toInt().let { it to it }
            else -> (v.getOrNull(0) as? Number)?.toInt()?.let { h ->
                (v.getOrNull(1) as? Number)?.toInt()?.let { w -> h to w }
            }
        }
        else -> null
    }

    fun int(name: String): Int? = (rawOpParams[name] as? Number)?.toInt()
        ?: (rawOpParams[name] as? List<*>)?.firstOrNull().let { (it as? Number)?.toInt() }

    fun float(name: String): Float? = (rawOpParams[name] as? Number)?.toFloat()

    // An option is written as 0 or 1.
    fun flag(name: String): Boolean? = (rawOpParams[name] as? Number)?.let { it.toInt() != 0 }

    fun ints(name: String): List<Int>? = when (val v = rawOpParams[name]) {
        is Number -> listOf(v.toInt())
        is List<*> -> v.map { (it as Number).toInt() }
        else -> null
    }

    // A float32 in the file was written from a Python literal: `1e-5` arrives as `1e-5f`.
    // Its shortest decimal form is that literal again (see CaseParams.double).
    fun double(name: String): Double? = when (val v = rawOpParams[name]) {
        is Float -> v.toString().toDouble()
        is Number -> v.toDouble()
        else -> null
    }

    return OperationParams(
        stride = pair("stride"),
        padding = pair("padding"),
        dilation = pair("dilation"),
        outputPadding = pair("output_padding") ?: pair("outputPadding"),
        groups = int("groups"),
        numGroups = int("num_groups") ?: int("numGroups"),
        eps = double("eps"),
        kernelSize = pair("kernel_size") ?: pair("kernelSize"),
        dim = int("dim"),
        startDim = int("start_dim") ?: int("startDim"),
        endDim = int("end_dim") ?: int("endDim"),
        negativeSlope = float("negative_slope") ?: float("negativeSlope"),
        alpha = float("alpha"),
        scale = float("scale"),
        causal = flag("causal"),
        keyLengths = ints("key_lengths") ?: ints("keyLengths"),
        window = int("window"),
        rightContext = int("right_context") ?: int("rightContext"),
        axes = ints("dims") ?: ints("axes"),
        beta = float("beta"),
        countIncludePad = flag("count_include_pad") ?: flag("countIncludePad"),
        keepDims = flag("keep_dims") ?: flag("keepDims"),
        reduction = rawOpParams["reduction"] as? String,
        temperature = float("temperature"),
        pad = ints("pad"),
        crop = ints("crop")
    )
}

/**
 * Represents a tensor loaded from ground truth GGUF file.
 * Stores the raw float data and shape information, and for a tensor of integers its exact
 * values too.
 */
public data class GroundTruthTensor(
    /** Tensor name as stored in GGUF */
    val name: String,

    /** Tensor shape (e.g., [1, 3, 32, 32] for NCHW image) */
    val shape: Shape,

    /** Raw float data in row-major order */
    val data: FloatArray,

    /**
     * The exact values of a tensor the file holds as 32-bit or 64-bit integers, in row-major
     * order; `null` for any other tensor. [data] holds the same values as floats, which rounds
     * an integer beyond 2^24.
     */
    val longs: LongArray? = null,

    /** 64 or 32 for a tensor of integers ([longs] is set), otherwise 0. */
    val integerBits: Int = 0,
) {
    /** Number of elements in the tensor */
    val size: Int get() = data.size

    /** Tensor rank (number of dimensions) */
    val rank: Int get() = shape.rank

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is GroundTruthTensor) return false
        return name == other.name &&
               shape == other.shape &&
               data.contentEquals(other.data) &&
               integerBits == other.integerBits &&
               (longs?.contentEquals(other.longs) ?: (other.longs == null))
    }

    override fun hashCode(): Int {
        var result = name.hashCode()
        result = 31 * result + shape.hashCode()
        result = 31 * result + data.contentHashCode()
        result = 31 * result + (longs?.contentHashCode() ?: 0)
        result = 31 * result + integerBits
        return result
    }

    override fun toString(): String {
        return "GroundTruthTensor(name='$name', shape=${shape.dimensions.contentToString()}, size=$size)"
    }
}

/**
 * Operation parameters extracted from ground truth test case.
 * Used to configure SKaiNET operations to match PyTorch behavior.
 */
public data class OperationParams(
    /** Stride for convolution operations */
    val stride: Pair<Int, Int>? = null,

    /** Padding for convolution/pooling operations */
    val padding: Pair<Int, Int>? = null,

    /** Dilation for convolution operations */
    val dilation: Pair<Int, Int>? = null,

    /** Groups for grouped/depthwise convolution */
    val groups: Int? = null,

    /** Kernel size for pooling operations */
    val kernelSize: Pair<Int, Int>? = null,

    /** Dimension for reduction/softmax operations */
    val dim: Int? = null,

    /** Start dimension for flatten */
    val startDim: Int? = null,

    /** End dimension for flatten */
    val endDim: Int? = null,

    /** Negative slope for LeakyReLU */
    val negativeSlope: Float? = null,

    /** Alpha for ELU */
    val alpha: Float? = null,

    /** GELU form: `false` = exact erf, `true`/null = tanh approximation */
    val approximate: Boolean? = null,

    /** Output padding for transposed convolution */
    val outputPadding: Pair<Int, Int>? = null,

    /** Number of groups for group normalization */
    val numGroups: Int? = null,

    /** Value added to the variance in a normalization */
    val eps: Double? = null,

    /** Attention: factor on the scores; absent selects `1/sqrt(headDim)` */
    val scale: Float? = null,

    /** Attention: a query attends to no later key */
    val causal: Boolean? = null,

    /** Attention: per batch row, the number of keys that are not padding */
    val keyLengths: List<Int>? = null,

    /** Attention: sliding-window size in keys */
    val window: Int? = null,

    /** Attention: lookahead of the sliding window in keys */
    val rightContext: Int? = null,

    /** Permute: the input axis each output axis takes, PyTorch's `dims` (`op.dims`) */
    val axes: List<Int>? = null,

    /** Softplus: sharpness of the curve */
    val beta: Float? = null,

    /** Average pooling: whether a padded position counts in the divisor */
    val countIncludePad: Boolean? = null,

    /** Global pooling: whether the result keeps the pooled dimensions with size 1 */
    val keepDims: Boolean? = null,

    /** Loss: `mean`, `sum` or `none` */
    val reduction: String? = null,

    /** Distillation: the temperature both sets of logits are divided by */
    val temperature: Float? = null,

    /** Zero padding of a feature map: `[left, right, top, bottom]` */
    val pad: List<Int>? = null,

    /** Cropping of a feature map: `[left, right, top, bottom]` */
    val crop: List<Int>? = null
)
