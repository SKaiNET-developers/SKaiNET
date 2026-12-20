package sk.ainet.io.onnx

/** An ONNX operator the importer reads, with the forms of it that run. */
public data class OnnxOperatorSupport(
    /** The operator as ONNX spells it, such as `AveragePool`. */
    val name: String,
    /** What the importer needs of a node of this operator; empty when every form runs. */
    val limits: String = "",
)

/**
 * The operators of the default domain that [OnnxToComputeGraphImporter] imports, for opsets
 * [OnnxOpset.OLDEST] to [OnnxOpset.NEWEST]. A node of any other operator, or a node outside
 * the [limits][OnnxOperatorSupport.limits] of its operator, is reported at import.
 *
 * The reference page `reference/onnx-operators.adoc` is this list; a test keeps both the page
 * and the importer in step with it.
 */
public object OnnxOperators {

    private const val CONSTANT_ONLY = "only when every input is known at import; the node is then computed at import"

    private const val NUMBERS_AS_FLOATS = "an integer constant of the model is compared as a 32-bit float"

    public val supported: List<OnnxOperatorSupport> = listOf(
        OnnxOperatorSupport("Abs"),
        OnnxOperatorSupport("Add"),
        OnnxOperatorSupport("And"),
        OnnxOperatorSupport("ArgMax", "`select_last_index=0`; the indices are floating-point numbers"),
        OnnxOperatorSupport(
            "AveragePool",
            "2D; `auto_pad=NOTSET`; the same padding on both sides of an axis; `ceil_mode=0`; `dilations` of 1",
        ),
        OnnxOperatorSupport("BatchNormalization", "inference form: one output, the stored mean and variance are used"),
        OnnxOperatorSupport("Cast", "to a float, signed integer or Bool type"),
        OnnxOperatorSupport("Ceil"),
        OnnxOperatorSupport("Clip", "`min` and `max` as attributes or constant inputs"),
        OnnxOperatorSupport("Concat"),
        OnnxOperatorSupport("Constant", CONSTANT_ONLY),
        OnnxOperatorSupport("ConstantOfShape", CONSTANT_ONLY),
        OnnxOperatorSupport("Conv", "1D and 2D; `auto_pad=NOTSET`; the same padding on both sides of an axis"),
        OnnxOperatorSupport(
            "ConvTranspose",
            "1D and 2D; `auto_pad=NOTSET`; the same padding on both sides of an axis; no `output_shape`",
        ),
        OnnxOperatorSupport("Cos"),
        OnnxOperatorSupport("Div"),
        OnnxOperatorSupport("Dropout", "inference: the data passes through; the `mask` output is not provided"),
        OnnxOperatorSupport("Elu"),
        OnnxOperatorSupport("Equal", NUMBERS_AS_FLOATS),
        OnnxOperatorSupport("Erf"),
        OnnxOperatorSupport("Exp"),
        OnnxOperatorSupport("Expand", "constant `shape`"),
        OnnxOperatorSupport("Flatten"),
        OnnxOperatorSupport("Floor"),
        OnnxOperatorSupport("Gather", "one constant index on any axis, or indices given at run time on axis 0"),
        OnnxOperatorSupport("Gelu"),
        OnnxOperatorSupport("Gemm"),
        OnnxOperatorSupport("GlobalAveragePool", "4D input"),
        OnnxOperatorSupport("GlobalMaxPool", "4D input"),
        OnnxOperatorSupport("Greater", NUMBERS_AS_FLOATS),
        OnnxOperatorSupport("GreaterOrEqual", NUMBERS_AS_FLOATS),
        OnnxOperatorSupport(
            "GRU",
            "`direction=forward`; `layout=0`; default activations; no `sequence_lens` or `clip`",
        ),
        OnnxOperatorSupport("HardSigmoid"),
        OnnxOperatorSupport("HardSwish"),
        OnnxOperatorSupport("Identity"),
        OnnxOperatorSupport(
            "If",
            "the condition must be known at import, if need be through `OnnxImportOptions(pinnedInputs)`; " +
                "the branch taken replaces the node",
        ),
        OnnxOperatorSupport("InstanceNormalization"),
        OnnxOperatorSupport("LayerNormalization", "the `Y` output; `Mean` and `InvStdDev` are not provided"),
        OnnxOperatorSupport("LeakyRelu"),
        OnnxOperatorSupport("Less", NUMBERS_AS_FLOATS),
        OnnxOperatorSupport("LessOrEqual", NUMBERS_AS_FLOATS),
        OnnxOperatorSupport("Log"),
        OnnxOperatorSupport("LogSoftmax"),
        OnnxOperatorSupport(
            "LSTM",
            "`direction=forward`; `layout=0`; default activations; no `sequence_lens`, peepholes or `clip`",
        ),
        OnnxOperatorSupport("MatMul"),
        OnnxOperatorSupport("Max"),
        OnnxOperatorSupport(
            "MaxPool",
            "2D; `auto_pad=NOTSET`; the same padding on both sides of an axis; `ceil_mode=0`; `dilations` of 1; " +
                "the `Indices` output is not provided",
        ),
        OnnxOperatorSupport("Min"),
        OnnxOperatorSupport("Mul"),
        OnnxOperatorSupport("Neg"),
        OnnxOperatorSupport("Not"),
        OnnxOperatorSupport("Or"),
        OnnxOperatorSupport(
            "Pad",
            "constant mode with value 0 on H and W of a 4D input, or reflect mode on the last axis; constant `pads`",
        ),
        OnnxOperatorSupport("Pow"),
        OnnxOperatorSupport("PRelu"),
        OnnxOperatorSupport("Range", CONSTANT_ONLY),
        OnnxOperatorSupport("Reciprocal"),
        OnnxOperatorSupport("ReduceMax", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("ReduceMean", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("ReduceMin", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("ReduceSum", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("Relu"),
        OnnxOperatorSupport("Reshape", "constant `shape`"),
        OnnxOperatorSupport(
            "Resize",
            "`mode=nearest` on a 4D input; constant whole-number `scales` for H and W, 1 for N and C; coordinate " +
                "modes `asymmetric` with `floor`, or `half_pixel` / `pytorch_half_pixel` with `round_prefer_floor`",
        ),
        OnnxOperatorSupport("Shape", CONSTANT_ONLY),
        OnnxOperatorSupport("Sigmoid"),
        OnnxOperatorSupport("Sign"),
        OnnxOperatorSupport("Silu", "not an operator of the standard; some exporters write it"),
        OnnxOperatorSupport("Sin"),
        OnnxOperatorSupport(
            "Slice",
            "constant `starts`, `ends`, `axes` and `steps`; a negative step only when the input is known at import",
        ),
        OnnxOperatorSupport("Softmax"),
        OnnxOperatorSupport("Split", "constant `split` sizes, or equal parts"),
        OnnxOperatorSupport("Sqrt"),
        OnnxOperatorSupport("Squeeze", "constant `axes`"),
        OnnxOperatorSupport("Sub"),
        OnnxOperatorSupport("Sum"),
        OnnxOperatorSupport("Tanh"),
        OnnxOperatorSupport("Tile", "constant `repeats`"),
        OnnxOperatorSupport("Transpose"),
        OnnxOperatorSupport("Unsqueeze", "constant `axes`"),
        OnnxOperatorSupport(
            "Upsample",
            "`mode=nearest` on a 4D input; constant whole-number `scales` for H and W, 1 for N and C",
        ),
        OnnxOperatorSupport("Where"),
        OnnxOperatorSupport("Xor"),
    )

    private val byUpperName: Map<String, OnnxOperatorSupport> = supported.associateBy { it.name.uppercase() }

    /** The entry of [opType], which is matched without regard to case, or `null` when it is not imported. */
    public fun find(opType: String): OnnxOperatorSupport? = byUpperName[opType.uppercase()]
}
