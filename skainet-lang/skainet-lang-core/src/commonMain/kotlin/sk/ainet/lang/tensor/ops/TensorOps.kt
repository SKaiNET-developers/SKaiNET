package sk.ainet.lang.tensor.ops

import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.Int64
import sk.ainet.lang.trace.GenerateTracingWrapper
import sk.ainet.lang.trace.Diff
import sk.ainet.lang.nn.dsl.GenerateNetworkDsl
import sk.ainet.lang.nn.dsl.ActivationDsl
import sk.ainet.lang.ops.DarcValidated
import sk.ainet.lang.ops.Lowering

@GenerateTracingWrapper
@GenerateNetworkDsl
public interface TensorOps {
    // Basic mathematical operations
    @Diff
    public fun <T : DType, V> add(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>
    @Diff
    public fun <T : DType, V> subtract(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>
    @Diff
    public fun <T : DType, V> multiply(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>
    @Diff
    public fun <T : DType, V> divide(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>

    // Scalar elementwise operations (broadcast a Number across the tensor)
    @Diff
    public fun <T : DType, V> addScalar(a: Tensor<T, V>, b: Number): Tensor<T, V>
    @Diff
    public fun <T : DType, V> subScalar(a: Tensor<T, V>, b: Number): Tensor<T, V>
    @Diff
    public fun <T : DType, V> mulScalar(a: Tensor<T, V>, b: Number): Tensor<T, V>
    @Diff
    public fun <T : DType, V> divScalar(a: Tensor<T, V>, b: Number): Tensor<T, V>

    // Reversed scalar operations (Number op Tensor)
    @Diff
    public fun <T : DType, V> rsubScalar(a: Number, b: Tensor<T, V>): Tensor<T, V>
    @Diff
    public fun <T : DType, V> rdivScalar(a: Number, b: Tensor<T, V>): Tensor<T, V>

    // Linear algebra operations
    /**
     * Matrix product of two tensors. For 2-D inputs this is the standard
     * matrix multiplication `C = A · B`; for higher-rank inputs the leading
     * dimensions are broadcast and the last two are contracted.
     *
     * @param a left operand, shape `[…, m, k]`. The last dimension `k` must
     *   match the second-to-last dimension of [b].
     * @param b right operand, shape `[…, k, n]`. Leading dimensions are
     *   broadcast against [a] using the usual broadcasting rules.
     */
    @Diff
    @DarcValidated(by = "SKaiNET docs maintainers", on = "2026-05-24")
    public fun <T : DType, V> matmul(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>

    /**
     * `x · Wᵀ` with the weight given as `[out, in]` — the primitive every reference implementation
     * actually has (ggml's `mul_mat`, BLAS's `op(B)`), and the one a `Linear` layer wants
     * (#973/#1096).
     *
     * `matmul(x, transpose(w))` is not the same thing for a **block-quantized** weight. Blocks
     * quantize runs along the input dimension, so a real transpose would need requantization; what
     * `transpose` does to a packed weight is a *layout conversion* wearing transpose's name, and
     * since it happens per forward pass it copies the whole weight on every call. Asking for
     * `x · Wᵀ` directly lets an implementation do the right thing — or nothing at all, when the
     * weight is already in the order its kernel reads.
     *
     * The default keeps today's behaviour exactly, so no implementation has to change: it is
     * literally `matmul(x, transpose(w))`. Backends override it where they can do better.
     *
     * @param x activations, `[batch, in]` or `[in]`
     * @param weight `[out, in]` — **not** pre-transposed
     */
    public fun <T : DType, V> matmulWeightTransposed(x: Tensor<T, V>, weight: Tensor<T, V>): Tensor<T, V> =
        matmul(x, transpose(weight))

    /**
     * A block-packed weight's bytes rearranged into the order its kernels read (#973/#1096) — the
     * operation `transpose` used to perform on packed data, under its own name.
     *
     * Callers who want a *product* should ask for [matmulWeightTransposed], which runs this once per
     * weight rather than once per call. This exists for the ones who genuinely want the permuted
     * bytes: a converter, a test, a benchmark.
     *
     * The default refuses, because a backend that has no packed kernels has no such order to
     * produce.
     */
    public fun <T : DType, V> relayoutPackedWeightForKernels(weight: Tensor<T, V>): Tensor<T, V> =
        throw UnsupportedOperationException(
            "this backend has no packed kernel order to relayout ${weight.data::class.simpleName} into",
        )

    @Diff
    public fun <T : DType, V> transpose(tensor: Tensor<T, V>): Tensor<T, V>

    /**
     * Permute the dimensions of [tensor] according to [axes].
     *
     * `axes` is a permutation of `0..tensor.rank-1`; the i-th axis of the
     * result is the `axes[i]`-th axis of the input. On a rank-3 tensor of
     * shape `[A, B, C]`, `permute(t, intArrayOf(1, 0, 2))` returns shape
     * `[B, A, C]`.
     *
     * `permute(t, intArrayOf(0, 1, ..., rank-3, rank-1, rank-2))` is
     * equivalent to [transpose].
     *
     * @param tensor input tensor, any rank ≥ 1
     * @param axes a permutation of `0..tensor.rank-1` (length must equal
     *   `tensor.rank`, every value in `[0, rank)` exactly once)
     */
    @Diff
    public fun <T : DType, V> permute(tensor: Tensor<T, V>, axes: IntArray): Tensor<T, V>

    // Convolutional operations
    @Diff
    public fun <T : DType, V> conv1d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>? = null,
        stride: Int = 1,
        padding: Int = 0,
        dilation: Int = 1,
        groups: Int = 1
    ): Tensor<T, V>

    @Diff
    public fun <T : DType, V> conv2d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>? = null,
        stride: Pair<Int, Int> = 1 to 1,
        padding: Pair<Int, Int> = 0 to 0,
        dilation: Pair<Int, Int> = 1 to 1,
        groups: Int = 1
    ): Tensor<T, V>

    @Diff
    public fun <T : DType, V> conv3d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>? = null,
        stride: Triple<Int, Int, Int> = Triple(1, 1, 1),
        padding: Triple<Int, Int, Int> = Triple(0, 0, 0),
        dilation: Triple<Int, Int, Int> = Triple(1, 1, 1),
        groups: Int = 1
    ): Tensor<T, V>

    // Transposed convolutional operations
    @Diff
    public fun <T : DType, V> convTranspose1d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>? = null,
        stride: Int = 1,
        padding: Int = 0,
        outputPadding: Int = 0,
        dilation: Int = 1,
        groups: Int = 1
    ): Tensor<T, V>

    /**
     * 2D transposed convolution (a.k.a. deconvolution) over NCHW [input].
     *
     * [weight] is laid out `[C_in, C_out / groups, kH, kW]` (PyTorch `ConvTranspose2d`). Output
     * spatial size per axis is `(in - 1) * stride - 2 * padding + dilation * (k - 1) + outputPadding + 1`.
     */
    @Diff
    @DarcValidated(by = "Michal Harakal", on = "2026-11-25", commit = "8e5236f6")
    public fun <T : DType, V> convTranspose2d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>? = null,
        stride: Pair<Int, Int> = 1 to 1,
        padding: Pair<Int, Int> = 0 to 0,
        outputPadding: Pair<Int, Int> = 0 to 0,
        dilation: Pair<Int, Int> = 1 to 1,
        groups: Int = 1
    ): Tensor<T, V>

    // Pooling operations
    @Diff
    public fun <T : DType, V> maxPool2d(
        input: Tensor<T, V>,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int> = kernelSize,
        padding: Pair<Int, Int> = 0 to 0
    ): Tensor<T, V>
    @Diff
    public fun <T : DType, V> avgPool2d(
        input: Tensor<T, V>,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int> = kernelSize,
        padding: Pair<Int, Int> = 0 to 0,
        countIncludePad: Boolean = true
    ): Tensor<T, V>
    @Diff
    public fun <T : DType, V> upsample2d(
        input: Tensor<T, V>,
        scale: Pair<Int, Int>,
        mode: UpsampleMode = UpsampleMode.Nearest,
        alignCorners: Boolean = false
    ): Tensor<T, V>

    // Shape operations
    @Diff
    public fun <T : DType, V> reshape(tensor: Tensor<T, V>, newShape: Shape): Tensor<T, V>
    @Diff
    public fun <T : DType, V> flatten(tensor: Tensor<T, V>, startDim: Int = 0, endDim: Int = -1): Tensor<T, V>
    @Diff
    public fun <T : DType, V> concat(tensors: List<Tensor<T, V>>, dim: Int): Tensor<T, V>
    @Diff
    public fun <T : DType, V> split(tensor: Tensor<T, V>, splitSize: Int, dim: Int): List<Tensor<T, V>>
    @Diff
    public fun <T : DType, V> squeeze(tensor: Tensor<T, V>, dim: Int? = null): Tensor<T, V>
    @Diff
    public fun <T : DType, V> unsqueeze(tensor: Tensor<T, V>, dim: Int): Tensor<T, V>

    // Activation functions
    @Diff
    @ActivationDsl
    public fun <T : DType, V> relu(tensor: Tensor<T, V>): Tensor<T, V>
    @Diff
    @ActivationDsl
    public fun <T : DType, V> leakyRelu(tensor: Tensor<T, V>, negativeSlope: Float = 0.01f): Tensor<T, V>
    @Diff
    @ActivationDsl
    public fun <T : DType, V> elu(tensor: Tensor<T, V>, alpha: Float = 1.0f): Tensor<T, V>
    @Diff
    public fun <T : DType, V> softmax(tensor: Tensor<T, V>, dim: Int = -1): Tensor<T, V>
    @Diff
    public fun <T : DType, V> logSoftmax(tensor: Tensor<T, V>, dim: Int = -1): Tensor<T, V>
    @Diff
    @ActivationDsl
    public fun <T : DType, V> sigmoid(tensor: Tensor<T, V>): Tensor<T, V>
    @Diff
    @ActivationDsl
    public fun <T : DType, V> tanh(tensor: Tensor<T, V>): Tensor<T, V>
    @Diff
    @ActivationDsl
    public fun <T : DType, V> silu(tensor: Tensor<T, V>): Tensor<T, V>
    /**
     * Gaussian Error Linear Unit.
     *
     * `approximate = true` (default) is the tanh form `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`,
     * numerically unchanged from earlier releases. `approximate = false` is the exact form
     * `0.5·x·(1 + erf(x/√2))` used by BERT-class encoders trained with `hidden_act = "gelu"`;
     * the two differ by at most ≈ 4.7e-4 (near |x| ≈ 2.7). The flag is recorded as the
     * operation parameter `approximate` so the compiled path and exporters see the same choice.
     */
    @Diff
    @ActivationDsl
    @Lowering(composite = "skainet.gelu")
    public fun <T : DType, V> gelu(tensor: Tensor<T, V>, approximate: Boolean = true): Tensor<T, V>

    // Reduction operations
    @Diff
    public fun <T : DType, V> sum(tensor: Tensor<T, V>, dim: Int? = null): Tensor<T, V>

    /**
     * The product of the elements: of all of them when [dim] is `null`, along [dim] otherwise,
     * which is then removed from the shape. The shapes are those of [sum]. The product over no
     * element is 1. Integers are multiplied as integers and wrap around past the end of their
     * range, as a `Long` or an `Int` does.
     *
     * The gradient of an element is the product of the other elements of its group, taken
     * without a division by the element, so a zero among the values gives a finite gradient.
     */
    @Diff
    public fun <T : DType, V> prod(tensor: Tensor<T, V>, dim: Int? = null): Tensor<T, V>

    /**
     * The running sum along [dim]: the result has the shape of [tensor], and element `i` along
     * [dim] is the sum of the elements `0..i`, so `cumSum([1, 2, 3, 4]) = [1, 3, 6, 10]`.
     * Integers are summed as integers. Floats are summed in order, one running value for each
     * line along the axis, so every platform gives the same bits.
     *
     * The gradient of an element is the sum of the upstream gradient from its position to the
     * end of the line.
     */
    @Diff
    public fun <T : DType, V> cumSum(tensor: Tensor<T, V>, dim: Int): Tensor<T, V>
    @Diff
    public fun <T : DType, V> mean(tensor: Tensor<T, V>, dim: Int? = null): Tensor<T, V>
    @Diff
    public fun <T : DType, V> variance(tensor: Tensor<T, V>, dim: Int? = null): Tensor<T, V>

    /**
     * Index of the maximum value along [dim]. The reduced dimension is removed from
     * the output (no keepdim); ties resolve to the LOWEST index (numpy/greedy
     * semantics). Non-differentiable by design (index selection).
     *
     * The positions are an `Int64` tensor whatever the type of [tensor], as in PyTorch and
     * ONNX, and are the index type `gather` and `indexSelect` take (#1766). The StableHLO
     * export gives `i64`; convert the result to `Int32` before the output where a target
     * wants `i32`.
     *
     * Like [scaledDotProductAttention], this stays a single op and is lowered at the
     * StableHLO stage (`ArgMaxOperationsConverter`: reduce-max → broadcast → compare →
     * iota → select → reduce-min) rather than having a dedicated hardware kernel.
     */
    public fun <T : DType, V> argMax(tensor: Tensor<T, V>, dim: Int): Tensor<Int64, Long>

    /**
     * Index of the minimum value along [dim], the mirror of [argMax]: the reduced dimension is
     * removed from the output, equal values resolve to the LOWEST index, and the positions are
     * an `Int64` tensor whatever the type of [tensor]. A `NaN` is never the minimum; where every
     * value along [dim] is `NaN` the position is 0. Non-differentiable (index selection).
     *
     * Exported to StableHLO by `ArgMaxOperationsConverter`, with the minimum in place of the
     * maximum.
     */
    public fun <T : DType, V> argMin(tensor: Tensor<T, V>, dim: Int): Tensor<Int64, Long>

    // Mathematical functions
    @Diff
    public fun <T : DType, V> sqrt(tensor: Tensor<T, V>): Tensor<T, V>

    /**
     * The remainder of the division of [a] by [b] with the sign of the divisor, element-wise
     * and with the broadcasting of [divide]: `a - floor(a / b) * b`, Python's `%` and
     * `torch.remainder`. `remainder(-7, 3) = 2`, `remainder(7, -3) = -2`. A float remainder of
     * zero has the sign of the divisor as well, as in Python and NumPy.
     *
     * A float divisor of zero gives `NaN`. Int32 and Int64 are computed in integers; an
     * integer divisor of zero gives the dividend, since the integer [divide] gives 0 there.
     *
     * The gradient is 1 for [a] and `-floor(a / b)` for [b].
     */
    @Diff
    public fun <T : DType, V> remainder(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>

    /**
     * The remainder of the division of [a] by [b] with the sign of the dividend, element-wise
     * and with the broadcasting of [divide]: `a - trunc(a / b) * b`, C's `fmod` and
     * `torch.fmod`. `fmod(-7, 3) = -1`, `fmod(7, -3) = 1`.
     *
     * A float divisor of zero gives `NaN`. Int32 and Int64 are computed in integers; an
     * integer divisor of zero gives the dividend, since the integer [divide] gives 0 there.
     *
     * The gradient is 1 for [a] and `-trunc(a / b)` for [b].
     */
    @Diff
    public fun <T : DType, V> fmod(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>

    /**
     * Element-wise power with a tensor exponent: `c[i] = a[i] ^ b[i]`.
     * Shape of [b] must broadcast against [a]. Mirror of `stablehlo.power`.
     */
    @Diff
    public fun <T : DType, V> pow(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>

    /**
     * Element-wise power with a scalar exponent: `c[i] = a[i] ^ n`.
     * Backward formula only differentiates w.r.t. [a]; [n] is a constant.
     */
    @Diff
    public fun <T : DType, V> powScalar(a: Tensor<T, V>, n: Number): Tensor<T, V>

    /** Element-wise natural logarithm: `c[i] = ln(a[i])`. Mirror of `stablehlo.log`. */
    @Diff
    public fun <T : DType, V> log(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise base-2 logarithm: `c[i] = log2(a[i])`. */
    @Diff
    public fun <T : DType, V> log2(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise base-10 logarithm: `c[i] = log10(a[i])`. */
    @Diff
    public fun <T : DType, V> log10(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise absolute value: |x| */
    @Diff
    public fun <T : DType, V> abs(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise sign: -1 for negative, 0 for zero, +1 for positive. Non-differentiable. */
    public fun <T : DType, V> sign(tensor: Tensor<T, V>): Tensor<T, V>

    /**
     * Element-wise floor: the largest whole number that is not above x. A whole number, an
     * infinity and NaN stay as they are, and so does a tensor of an integer type.
     * Non-differentiable.
     */
    public fun <T : DType, V> floor(tensor: Tensor<T, V>): Tensor<T, V>

    /**
     * Element-wise ceiling: the smallest whole number that is not below x. A whole number, an
     * infinity and NaN stay as they are, and so does a tensor of an integer type.
     * Non-differentiable.
     */
    public fun <T : DType, V> ceil(tensor: Tensor<T, V>): Tensor<T, V>

    /**
     * Element-wise rounding to the nearest whole number. A value halfway between two whole
     * numbers goes to the even one: 0.5 to 0, 1.5 to 2, 2.5 to 2, -0.5 to -0. This is the
     * rounding of IEEE 754, of `kotlin.math.round`, of `torch.round` and of ONNX `Round`. A
     * whole number, an infinity and NaN stay as they are, and so does a tensor of an integer
     * type. Non-differentiable.
     */
    public fun <T : DType, V> round(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise clamp: min(max(x, minVal), maxVal) */
    @Diff
    public fun <T : DType, V> clamp(tensor: Tensor<T, V>, minVal: Float, maxVal: Float): Tensor<T, V>

    // Slice operations

    /** Extract a sub-tensor along dimension [dim] starting at [start] with the given [length]. */
    @Diff
    public fun <T : DType, V> narrow(tensor: Tensor<T, V>, dim: Int, start: Int, length: Int): Tensor<T, V>

    // Padding operations

    /** Zero-pad a 4D tensor [N, C, H, W] on the spatial dimensions. */
    @Diff
    public fun <T : DType, V> pad2d(tensor: Tensor<T, V>, padLeft: Int, padRight: Int, padTop: Int, padBottom: Int): Tensor<T, V>

    // Unfold (im2col) operations

    /** Extract sliding windows of size [size] along dimension [dim] with stride [step].
     *  Result has one extra dimension appended containing the window elements. */
    @Diff
    public fun <T : DType, V> unfold(tensor: Tensor<T, V>, dim: Int, size: Int, step: Int): Tensor<T, V>

    // Comparisons with a scalar that return a numeric mask in the type of the input (1 where
    // true, 0 where false). The comparisons further down return a `Bool` tensor.

    /** Element-wise less than: x < value → 1.0, else 0.0. Non-differentiable by design (boolean mask). */
    public fun <T : DType, V> lt(tensor: Tensor<T, V>, value: Float): Tensor<T, V>

    /** Element-wise greater than or equal: x >= value → 1.0, else 0.0. Non-differentiable by design (boolean mask). */
    public fun <T : DType, V> ge(tensor: Tensor<T, V>, value: Float): Tensor<T, V>

    // Comparisons with a boolean result. Both operands have the same element type and broadcast
    // against each other; the result is a `Bool` tensor of the broadcast shape. None of them has
    // a gradient. A comparison with NaN is false, except `notEqual`, which is true.

    /** Element-wise `a > b` as a `Bool` tensor. */
    public fun <T : DType, V> greater(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean>

    /** Element-wise `a >= b` as a `Bool` tensor. */
    public fun <T : DType, V> greaterEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean>

    /** Element-wise `a < b` as a `Bool` tensor. */
    public fun <T : DType, V> less(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean>

    /** Element-wise `a <= b` as a `Bool` tensor. */
    public fun <T : DType, V> lessEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean>

    /** Element-wise `a == b` as a `Bool` tensor. Also defined for two `Bool` tensors. */
    public fun <T : DType, V> equal(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean>

    /** Element-wise `a != b` as a `Bool` tensor. Also defined for two `Bool` tensors. */
    public fun <T : DType, V> notEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean>

    // Logic on `Bool` tensors. The two-operand forms broadcast.

    /** Element-wise negation: true where [tensor] is false. */
    public fun logicalNot(tensor: Tensor<Bool, Boolean>): Tensor<Bool, Boolean>

    /** Element-wise conjunction: true where both [a] and [b] are true. */
    public fun logicalAnd(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean>

    /** Element-wise disjunction: true where [a] or [b] is true. */
    public fun logicalOr(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean>

    /** Element-wise exclusive or: true where exactly one of [a] and [b] is true. */
    public fun logicalXor(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean>

    /**
     * Element-wise choice: the element of [a] where [condition] is true, the element of [b]
     * where it is false. The three shapes broadcast against each other.
     *
     * The element that is not chosen is never read into the result, so `where` is how a mask
     * with an infinite value is applied: `where(mask, x, minusInfinity)` holds no NaN, while
     * `x + mask * minusInfinity` does wherever the mask is 0.
     *
     * Differentiable in [a] and [b]: the gradient flows to [a] where [condition] is true and to
     * [b] where it is false. [condition] has no gradient.
     */
    @Diff
    public fun <T : DType, V> where(condition: Tensor<Bool, Boolean>, a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>

    // Matrix utilities
    @Diff
    public fun <T : DType, V> tril(tensor: Tensor<T, V>, k: Int = 0): Tensor<T, V>

    /**
     * Casts [tensor] to [targetType]. Narrowing to FP16 / BF16 rounds to the format.
     *
     * Differentiable between floating-point dtypes (SKEEP-008 phase A3): the backward pass
     * casts the upstream gradient back to the dtype of [tensor], treating the rounding as
     * the identity (a straight-through estimate). A cast from or to an integer dtype has no
     * gradient.
     */
    @Diff
    public fun <TFrom : DType, TTo : DType, V> convert(
        tensor: Tensor<TFrom, V>,
        targetType: TTo
    ): Tensor<TTo, V>

    /**
     * Rounds [x] onto the quantization grid of [mode] and returns it in its own dtype: the values
     * are quantized, the tensor stays floating point ("quantize, then dequantize", #1505).
     *
     * A layer whose weight asks for quantized activations calls this before its matmul, so the
     * rounding is part of the recorded graph and every backend and every export computes the
     * same numbers. Floating-point dtypes only.
     *
     * Differentiable: rounding has a zero gradient almost everywhere, so the backward pass hands
     * the upstream gradient through unchanged (a straight-through estimate, as [convert] does).
     */
    @Diff
    @Lowering(composite = "skainet.fake_quantize")
    public fun <T : DType, V> fakeQuantize(x: Tensor<T, V>, mode: FakeQuantMode): Tensor<T, V>

    // --- LLM / Transformer primitives ---

    /** Gather rows from [input] along [dim] using integer [indices].
     *  Primary use: embedding lookup (dim=0, indices=token IDs).
     *  Differentiable w.r.t. [input] only (scatter-add); [indices] are discrete. */
    @Diff
    public fun <T : DType, V> gather(
        input: Tensor<T, V>,
        indices: Tensor<DType, *>,
        dim: Int = 0
    ): Tensor<T, V>

    /** Select elements from [input] along [dim] at the given [indices].
     *  Similar to gather but for general index selection patterns.
     *  Differentiable w.r.t. [input] only (scatter-add); [indices] are discrete. */
    @Diff
    public fun <T : DType, V> indexSelect(
        input: Tensor<T, V>,
        indices: Tensor<DType, *>,
        dim: Int = 0
    ): Tensor<T, V>

    /**
     * One element of [input] for every element of [indices], read along [dim]: the result has
     * the shape of [indices], and for `dim = 1` of a 3D tensor
     * `result[i, j, k] = input[i, indices[i, j, k], k]`. This is `torch.gather` and the ONNX
     * operator `GatherElements`; [gather] and [indexSelect] read whole rows instead.
     *
     * [indices] is an [Int64][sk.ainet.lang.types.Int64] or
     * [Int32][sk.ainet.lang.types.Int32] tensor of the rank of [input]. On every axis but [dim]
     * it is at most as long as [input]. A position outside `0 until input.shape[dim]` throws
     * `IndexOutOfBoundsException`; positions are not counted from the end.
     *
     * The gradient of each element goes back to the element it was read from; the positions have none.
     */
    @Diff
    public fun <T : DType, V> gatherElements(
        input: Tensor<T, V>,
        indices: Tensor<DType, *>,
        dim: Int
    ): Tensor<T, V>

    /**
     * The elements or slices of [input] that the rows of [indices] name. The last axis of
     * [indices] holds index rows of `K` positions, one for each of the axes of [input] that
     * follow the first [batchDims]. A row of as many positions as there are such axes names one
     * element; a shorter row names the slice behind its positions. The result has the shape
     * `indices.shape.dropLast(1) + input.shape.drop(batchDims + K)`.
     *
     * With [batchDims] above 0 the first [batchDims] axes of [input] and [indices] are the same
     * batch axes, and an index row reads from its own batch. This is the ONNX operator
     * `GatherND` and TensorFlow's `gather_nd`.
     *
     * [indices] is an [Int64][sk.ainet.lang.types.Int64] or
     * [Int32][sk.ainet.lang.types.Int32] tensor. A position outside its axis throws
     * `IndexOutOfBoundsException`; positions are not counted from the end.
     *
     * The gradient of each slice is added back at its index row; the indices have none.
     */
    @Diff
    public fun <T : DType, V> gatherNd(
        input: Tensor<T, V>,
        indices: Tensor<DType, *>,
        batchDims: Int = 0
    ): Tensor<T, V>

    /**
     * A copy of [input] with [updates] written where the rows of [indices] say: the opposite
     * direction of [gatherNd]. The last axis of [indices] holds index rows of `K` positions on
     * the first `K` axes of [input]; a full row names one element and a shorter one the slice
     * behind its positions. [updates] has the shape
     * `indices.shape.dropLast(1) + input.shape.drop(K)`: one element or slice for every row.
     *
     * With [reduction] an update is combined with what is there instead of taking its place,
     * so an element that several rows name takes all of their updates. Without one
     * ([ScatterReduction.NONE]) the update of the last such row stays.
     *
     * [indices] is an [Int64][sk.ainet.lang.types.Int64] or
     * [Int32][sk.ainet.lang.types.Int32] tensor; a position outside its axis throws
     * `IndexOutOfBoundsException`. [input] is FP32, Int64 or Int32. This is the ONNX operator
     * `ScatterND`.
     * The gradient of a written position goes to its update and the rest to the input; with `ADD`
     * both take it, with `MAX` and `MIN` whichever gave the result, and with `MULTIPLY` each factor
     * of a position (the input and every update written to it) takes the product of the others.
     */
    @Diff
    public fun <T : DType, V> scatterNd(
        input: Tensor<T, V>,
        indices: Tensor<DType, *>,
        updates: Tensor<T, V>,
        reduction: ScatterReduction = ScatterReduction.NONE
    ): Tensor<T, V>

    /**
     * The boxes that are left when, of every two boxes that overlap too much, the one with the
     * lower score is dropped: the last step of an object detector, and the ONNX operator
     * `NonMaxSuppression`.
     *
     * [boxes] has the shape `[batches, boxes, 4]` and [scores] the shape
     * `[batches, classes, boxes]`. A box is two opposite corners `[y1, x1, y2, x2]` in any
     * order, or with [centerPointBox] its centre and size `[xCenter, yCenter, width, height]`.
     * For every batch and class on its own, the boxes are taken in the order of their scores,
     * the best first (the lower position first between equal scores). A box is kept unless its
     * overlap with a box kept before it, the area of the intersection divided by the area of
     * the union, is above [iouThreshold]. A box with a score that is not above [scoreThreshold]
     * is not considered, and at most [maxOutputBoxesPerClass] boxes are kept per batch and class.
     *
     * The result is an [Int64][sk.ainet.lang.types.Int64] tensor of shape `[kept, 3]` with one
     * row `[batch, class, box]` for every box that is kept, by batch, then class, then score.
     * Its length depends on the values, not only on the shapes: the operation runs eagerly and
     * in the graph executor, and cannot be compiled to a graph of static shapes. It has no
     * gradient.
     */
    public fun <T : DType, V> nonMaxSuppression(
        boxes: Tensor<T, V>,
        scores: Tensor<T, V>,
        maxOutputBoxesPerClass: Int,
        iouThreshold: Float = 0f,
        scoreThreshold: Float = Float.NEGATIVE_INFINITY,
        centerPointBox: Boolean = false
    ): Tensor<sk.ainet.lang.types.Int64, Long>

    /**
     * A grid of [outputHeight] by [outputWidth] values for every region of [rois], read out of
     * the feature map [input] by bilinear interpolation: the operation that gives the regions a
     * detector proposes one size, and the ONNX operator `RoiAlign`.
     *
     * [input] has the shape `[pictures, channels, height, width]`. [rois] has one row
     * `[x1, y1, x2, y2]` for a region, in the coordinates of the picture, and [batchIndices]
     * (an [Int64][sk.ainet.lang.types.Int64] or [Int32][sk.ainet.lang.types.Int32] tensor with
     * one element for a region) names the picture it lies in. The result has the shape
     * `[regions, channels, outputHeight, outputWidth]`.
     *
     * A coordinate is multiplied by [spatialScale], the size of the map divided by the size of
     * the picture. With [aligned] it is then moved by half a pixel, so that it names the same
     * place in the map as in the picture; without, a region is at least one pixel wide and high
     * (the older form). Each output element stands for one cell of the region and is computed
     * from [samplingRatio] by [samplingRatio] points spread evenly over the cell; with 0 the
     * number of points on an axis is the size of the cell in pixels, rounded up. A point
     * outside the map by more than a pixel counts as 0.
     *
     * [RoiAlignMode.AVERAGE] gives the mean of the interpolated points.
     * [RoiAlignMode.MAX] gives, as ONNX Runtime and the reference implementation of ONNX do,
     * the largest of the four neighbours of any point after each is multiplied by its
     * interpolation weight; this is not the largest interpolated value.
     * The gradient goes to [input] only: in mode average each neighbour of a sample point takes its
     * interpolation weight of the cell's gradient, divided by the number of points; in mode max the
     * one neighbour that gave the cell takes its weight of it. The regions have no gradient.
     */
    @Diff
    public fun <T : DType, V> roiAlign(
        input: Tensor<T, V>,
        rois: Tensor<T, V>,
        batchIndices: Tensor<DType, *>,
        outputHeight: Int = 1,
        outputWidth: Int = 1,
        samplingRatio: Int = 0,
        spatialScale: Float = 1f,
        aligned: Boolean = true,
        mode: RoiAlignMode = RoiAlignMode.AVERAGE
    ): Tensor<T, V>

    /**
     * The [k] largest elements of [tensor] along [dim], or the [k] smallest with
     * `largest = false`, and the positions they had. Both results have the shape of [tensor]
     * with [dim] of size [k], and are sorted: the largest first, or the smallest first.
     *
     * Of two equal elements the one at the lower position comes first, in both directions.
     * `-0.0` and `0.0` are equal. `NaN` counts as larger than every number.
     *
     * The positions are [Int64][sk.ainet.lang.types.Int64], as in PyTorch (`torch.topk`) and in
     * the ONNX operator `TopK`.
     * The gradient of each value goes back to the element it was taken from; the positions have none.
     */
    @Diff
    public fun <T : DType, V> topK(
        tensor: Tensor<T, V>,
        k: Int,
        dim: Int = -1,
        largest: Boolean = true
    ): TopK<T, V>

    /** Element-wise exponential: e^x */
    @Diff
    @ActivationDsl
    public fun <T : DType, V> exp(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise exp(x) - 1, numerically stable for small x. */
    @Diff
    @ActivationDsl
    public fun <T : DType, V> expm1(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise log(1 + x), numerically stable for small x: the inverse of [expm1]. */
    @Diff
    @ActivationDsl
    public fun <T : DType, V> log1p(tensor: Tensor<T, V>): Tensor<T, V>

    /**
     * The value of [tensor], treated as a constant by the backward pass: no gradient reaches
     * [tensor] through the result. The forward value is unchanged.
     *
     * It is the building block of a custom gradient. A function whose value is `v` and whose
     * gradient with respect to `x` should be `g` is written as
     * `stopGradient(v - sum(g * x)) + sum(stopGradient(g) * x)`.
     */
    @Diff
    public fun <T : DType, V> stopGradient(tensor: Tensor<T, V>): Tensor<T, V>

    /** Element-wise Gauss error function `erf(x) = 2/√π · ∫₀ˣ e^(−t²) dt`, odd, saturating at ±1. */
    @Diff
    @ActivationDsl
    @Lowering(composite = "skainet.erf")
    public fun <T : DType, V> erf(tensor: Tensor<T, V>): Tensor<T, V>

    // Trigonometric operations
    @Diff
    public fun <T : DType, V> sin(tensor: Tensor<T, V>): Tensor<T, V>

    @Diff
    public fun <T : DType, V> cos(tensor: Tensor<T, V>): Tensor<T, V>

    /**
     * Scaled dot-product attention.
     *
     * Computes: softmax((Q @ K^T) * scale + mask) @ V
     *
     * This is a first-class op (not a composition) because it maps directly to
     * platform-specific fused kernels: Flash Attention on CUDA, MPSGraph SDPA on
     * Apple Silicon, etc.
     *
     * Grouped-query attention is native: `nKVHeads` must divide `nHeads`, and query head `h`
     * attends to K/V head `h / (nHeads / nKVHeads)` — the same mapping the transformer modules
     * use — so K/V are never tiled to the query head count (SKEEP-005 phase 2).
     *
     * Masks are *rules over positions*, defined once in [AttentionMask] and shared by the CPU
     * kernel, the recorded graph and the StableHLO lowering (#1343): [causal], a sliding
     * [window] with [rightContext] lookahead, and key padding given as per-row [keyLengths].
     * Several rules intersect; a masked score gets [AttentionMask.MASKED] (`-1e30`, finite).
     * The rules are recorded as `parameters["causal" | "window" | "rightContext" | "maskKind"]`
     * and [keyLengths] as the last operand, so a compiled target can lower them to a fused kernel
     * that takes lengths or to an `iota`/`compare`/`select` decomposition instead of inheriting a
     * `[batch, 1, seqLen, kvLen]` constant. The dense additive [mask] remains the generic
     * fallback and is added on top of the rules.
     *
     * @param query  [batch, nHeads, seqLen, headDim]
     * @param key    [batch, nKVHeads, kvLen, headDim]
     * @param value  [batch, nKVHeads, kvLen, headDim]
     * @param mask   optional additive mask broadcastable to [batch, 1, seqLen, kvLen]
     * @param scale  scaling factor, `0` selects 1/sqrt(headDim)
     * @param causal if true, query `q` attends to keys `k <= kvLen - seqLen + q` only
     * @param keyLengths optional `[batch]` integer tensor: row `b` attends to keys `< keyLengths[b]`
     * @param window sliding-window size in keys, `0` for none: query `q` attends to keys
     *               `>= kvLen - seqLen + q - window + 1`
     * @param rightContext bounded lookahead of the window band in keys (needs `window > 0`):
     *               query `q` attends to keys `<= kvLen - seqLen + q + rightContext`
     * @return       [batch, nHeads, seqLen, headDim]
     */
    @Diff
    @Lowering(composite = "skainet.sdpa")
    public fun <T : DType, V> scaledDotProductAttention(
        query: Tensor<T, V>,
        key: Tensor<T, V>,
        value: Tensor<T, V>,
        mask: Tensor<T, V>? = null,
        scale: Float = 0f,
        causal: Boolean = false,
        keyLengths: Tensor<DType, *>? = null,
        window: Int = 0,
        rightContext: Int = 0
    ): Tensor<T, V>
}
