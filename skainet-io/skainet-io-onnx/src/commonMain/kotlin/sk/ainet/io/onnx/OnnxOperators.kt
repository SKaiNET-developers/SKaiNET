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

    private const val FLOATS_ONLY = "float tensors only"

    public val supported: List<OnnxOperatorSupport> = listOf(
        OnnxOperatorSupport("Abs"),
        OnnxOperatorSupport("Add"),
        OnnxOperatorSupport("And"),
        OnnxOperatorSupport("ArgMax", "`select_last_index=0`"),
        OnnxOperatorSupport("ArgMin", "`select_last_index=0`"),
        OnnxOperatorSupport(
            "AveragePool",
            "2D; `auto_pad=NOTSET`; the same padding on both sides of an axis; `ceil_mode=0`; `dilations` of 1",
        ),
        OnnxOperatorSupport("BatchNormalization", "inference form: one output, the stored mean and variance are used"),
        OnnxOperatorSupport("Cast", "to a float, signed integer or Bool type"),
        OnnxOperatorSupport("Ceil"),
        OnnxOperatorSupport("Clip", "`min` and `max` as attributes or constant inputs (initializers or `Constant` nodes)"),
        OnnxOperatorSupport("Concat"),
        OnnxOperatorSupport("Constant", CONSTANT_ONLY),
        OnnxOperatorSupport("ConstantOfShape", CONSTANT_ONLY),
        OnnxOperatorSupport("Conv", "1D and 2D; `auto_pad=NOTSET`; the same padding on both sides of an axis"),
        OnnxOperatorSupport(
            "ConvTranspose",
            "1D and 2D; `auto_pad=NOTSET`; the same padding on both sides of an axis; no `output_shape`",
        ),
        OnnxOperatorSupport("Cos"),
        OnnxOperatorSupport("CumSum", "a constant `axis`; `reverse=0`; `exclusive=0`"),
        OnnxOperatorSupport("Div"),
        OnnxOperatorSupport("Dropout", "inference: the data passes through; the `mask` output is not provided"),
        OnnxOperatorSupport("Elu"),
        OnnxOperatorSupport("Equal"),
        OnnxOperatorSupport("Erf"),
        OnnxOperatorSupport("Exp"),
        OnnxOperatorSupport("Expand", "constant `shape`"),
        OnnxOperatorSupport("Flatten"),
        OnnxOperatorSupport("Floor"),
        OnnxOperatorSupport("Gather", "one constant index on any axis, or indices given at run time on axis 0"),
        OnnxOperatorSupport("GatherElements"),
        OnnxOperatorSupport("GatherND"),
        OnnxOperatorSupport("Gelu"),
        OnnxOperatorSupport("Gemm"),
        OnnxOperatorSupport("GlobalAveragePool", "4D input"),
        OnnxOperatorSupport("GlobalMaxPool", "4D input"),
        OnnxOperatorSupport("Greater"),
        OnnxOperatorSupport("GreaterOrEqual"),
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
        OnnxOperatorSupport("Less"),
        OnnxOperatorSupport("LessOrEqual"),
        OnnxOperatorSupport("Log"),
        OnnxOperatorSupport("LogSoftmax"),
        OnnxOperatorSupport(
            "LSTM",
            "`direction=forward`; `layout=0`; default activations; no `sequence_lens`, peepholes or `clip`",
        ),
        OnnxOperatorSupport("MatMul", FLOATS_ONLY),
        OnnxOperatorSupport("Max"),
        OnnxOperatorSupport(
            "MaxPool",
            "2D; `auto_pad=NOTSET`; the same padding on both sides of an axis; `ceil_mode=0`; `dilations` of 1; " +
                "the `Indices` output is not provided",
        ),
        OnnxOperatorSupport("Min"),
        OnnxOperatorSupport("Mod"),
        OnnxOperatorSupport("Mul"),
        OnnxOperatorSupport("Neg"),
        OnnxOperatorSupport(
            "NonMaxSuppression",
            "constant `max_output_boxes_per_class`, `iou_threshold` and `score_threshold`",
        ),
        OnnxOperatorSupport("Not"),
        OnnxOperatorSupport("Or"),
        OnnxOperatorSupport(
            "Pad",
            "constant mode with value 0 on H and W of a 4D input, or reflect mode on the last axis; constant `pads`",
        ),
        OnnxOperatorSupport("Pow", FLOATS_ONLY),
        OnnxOperatorSupport("PRelu"),
        OnnxOperatorSupport("Range", CONSTANT_ONLY),
        OnnxOperatorSupport("Reciprocal"),
        OnnxOperatorSupport("ReduceMax", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("ReduceMean", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("ReduceMin", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("ReduceProd", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("ReduceSum", "`axes` as attribute or constant input"),
        OnnxOperatorSupport("Relu"),
        OnnxOperatorSupport("Reshape", "constant `shape`"),
        OnnxOperatorSupport(
            "Resize",
            "`mode=nearest` on a 4D input; constant whole-number `scales` for H and W, 1 for N and C, or constant " +
                "`sizes` for H and W on an input of known shape; coordinate " +
                "modes `asymmetric` with `floor`, or `half_pixel` / `pytorch_half_pixel` with `round_prefer_floor`",
        ),
        OnnxOperatorSupport("RoiAlign"),
        OnnxOperatorSupport("Round"),
        OnnxOperatorSupport("ScatterND"),
        OnnxOperatorSupport(
            "Shape",
            "only when the shape of its input is known at import, declared by the model or worked out by the " +
                "importer; the node is then computed at import",
        ),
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
        OnnxOperatorSupport("TopK", "constant `k`; with `sorted=0` the result is sorted as well"),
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
