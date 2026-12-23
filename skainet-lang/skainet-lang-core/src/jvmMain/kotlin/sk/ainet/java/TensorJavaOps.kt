@file:JvmName("TensorJavaOps")

package sk.ainet.java

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.RoiAlignMode
import sk.ainet.lang.tensor.ops.ScatterReduction
import sk.ainet.lang.tensor.ops.TopK
import sk.ainet.lang.tensor.ops.FakeQuantMode
import sk.ainet.lang.tensor.ops.UpsampleMode
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType

/**
 * Java-friendly static utility class wrapping the most common tensor operations.
 *
 * All methods are static and accept/return `Tensor<*, *>` to avoid requiring
 * Java developers to deal with Kotlin generic type parameters.
 *
 * Example usage from Java:
 * ```java
 * var c = TensorJavaOps.matmul(ctx, a, b);
 * var d = TensorJavaOps.relu(ctx, c);
 * var e = TensorJavaOps.softmax(ctx, d, -1);
 * ```
 */
public object TensorJavaOps {

    // ---- Arithmetic ----

    /** Element-wise addition of two tensors. */
    @JvmStatic
    public fun add(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.add(ta, tb)
    }

    /** Element-wise subtraction: a - b. */
    @JvmStatic
    public fun subtract(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.subtract(ta, tb)
    }

    /** Element-wise multiplication of two tensors. */
    @JvmStatic
    public fun multiply(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.multiply(ta, tb)
    }

    /** Element-wise division: a / b. */
    @JvmStatic
    public fun divide(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.divide(ta, tb)
    }

    // ---- Scalar Arithmetic ----

    /** Add a scalar value to every element. */
    @JvmStatic
    public fun addScalar(ctx: ExecutionContext, a: Tensor<*, *>, value: Number): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.addScalar(ta, value)
    }

    /** Subtract a scalar value from every element. */
    @JvmStatic
    public fun subScalar(ctx: ExecutionContext, a: Tensor<*, *>, value: Number): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.subScalar(ta, value)
    }

    /** Multiply every element by a scalar value. */
    @JvmStatic
    public fun mulScalar(ctx: ExecutionContext, a: Tensor<*, *>, value: Number): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.mulScalar(ta, value)
    }

    /** Divide every element by a scalar value. */
    @JvmStatic
    public fun divScalar(ctx: ExecutionContext, a: Tensor<*, *>, value: Number): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.divScalar(ta, value)
    }

    // ---- Linear Algebra ----

    /** Matrix multiplication of two tensors. */
    @JvmStatic
    public fun matmul(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.matmul(ta, tb)
    }

    /** Transpose a 2D tensor. */
    @JvmStatic
    public fun transpose(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.transpose(ta)
    }

    // ---- Activation Functions ----

    /** ReLU activation: max(0, x). */
    @JvmStatic
    public fun relu(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.relu(ta)
    }

    /** Leaky ReLU activation. */
    @JvmStatic
    @JvmOverloads
    public fun leakyRelu(ctx: ExecutionContext, a: Tensor<*, *>, negativeSlope: Float = 0.01f): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.leakyRelu(ta, negativeSlope)
    }

    /** ELU activation. */
    @JvmStatic
    @JvmOverloads
    public fun elu(ctx: ExecutionContext, a: Tensor<*, *>, alpha: Float = 1.0f): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.elu(ta, alpha)
    }

    /** Sigmoid activation: 1 / (1 + exp(-x)). */
    @JvmStatic
    public fun sigmoid(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.sigmoid(ta)
    }

    /** SiLU (Swish) activation: x * sigmoid(x). */
    @JvmStatic
    public fun silu(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.silu(ta)
    }

    /** GELU activation (Gaussian Error Linear Unit); `approximate = false` selects the exact erf form. */
    @JvmStatic
    @JvmOverloads
    public fun gelu(ctx: ExecutionContext, a: Tensor<*, *>, approximate: Boolean = true): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.gelu(ta, approximate)
    }

    /** Element-wise Gauss error function. */
    @JvmStatic
    public fun erf(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.erf(ta)
    }

    /** Rounds a float tensor onto the grid of [mode] and returns it in its own dtype. */
    @JvmStatic
    public fun fakeQuantize(ctx: ExecutionContext, a: Tensor<*, *>, mode: FakeQuantMode): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.fakeQuantize(ta, mode)
    }

    /** Softmax along the given dimension. */
    @JvmStatic
    @JvmOverloads
    public fun softmax(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int = -1): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.softmax(ta, dim)
    }

    /** Log-softmax along the given dimension. */
    @JvmStatic
    @JvmOverloads
    public fun logSoftmax(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int = -1): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.logSoftmax(ta, dim)
    }

    // ---- Reduction ----

    /** The product of all elements, or along a dimension if dim is specified. */
    @JvmStatic
    @JvmOverloads
    public fun prod(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int? = null): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.prod(ta, dim)
    }

    /** The remainder of a / b with the sign of the divisor b, as Python's % gives it. */
    @JvmStatic
    public fun remainder(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.remainder(ta, tb)
    }

    /** The remainder of a / b with the sign of the dividend a, as C's fmod gives it. */
    @JvmStatic
    public fun fmod(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.fmod(ta, tb)
    }

    /** The running sum along a dimension: element i is the sum of the elements 0..i. */
    @JvmStatic
    public fun cumSum(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.cumSum(ta, dim)
    }

    /** Sum all elements, or sum along a dimension if dim is specified. */
    @JvmStatic
    public fun sum(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int? = null): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.sum(ta, dim)
    }

    /** Mean of all elements, or mean along a dimension. */
    @JvmStatic
    public fun mean(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int? = null): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.mean(ta, dim)
    }

    /** Variance of all elements, or variance along a dimension. */
    @JvmStatic
    public fun variance(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int? = null): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.variance(ta, dim)
    }

    // ---- Element-wise Math ----

    /** Element-wise square root. */
    @JvmStatic
    public fun sqrt(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.sqrt(ta)
    }

    /** Element-wise absolute value. */
    @JvmStatic
    public fun abs(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.abs(ta)
    }

    /** Element-wise sign (-1, 0, or 1). */
    @JvmStatic
    public fun sign(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.sign(ta)
    }

    /** Element-wise floor: the largest whole number that is not above each value. */
    @JvmStatic
    public fun floor(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.floor(ta)
    }

    /** Element-wise ceiling: the smallest whole number that is not below each value. */
    @JvmStatic
    public fun ceil(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.ceil(ta)
    }

    /** Element-wise rounding to the nearest whole number; a half goes to the even one. */
    @JvmStatic
    public fun round(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.round(ta)
    }

    /**
     * Index of the largest value along [dim], an Int64 tensor without that dimension. Equal
     * values give the lowest index.
     */
    @JvmStatic
    public fun argMax(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.argMax(ta, dim)
    }

    /**
     * Index of the smallest value along [dim], an Int64 tensor without that dimension. Equal
     * values give the lowest index.
     */
    @JvmStatic
    public fun argMin(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.argMin(ta, dim)
    }

    /**
     * One element of [input] along [dim] for every element of [indices], an Int64 or Int32
     * tensor of the rank of [input]. The result has the shape of [indices].
     */
    @JvmStatic
    public fun gatherElements(ctx: ExecutionContext, input: Tensor<*, *>, indices: Tensor<*, *>, dim: Int): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = input as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        return ctx.ops.gatherElements(ta, indices as Tensor<DType, *>, dim)
    }

    /**
     * The elements or slices of [input] that the rows of [indices] name: the last axis of
     * [indices] holds one position for each of the first axes of [input] after [batchDims].
     */
    @JvmStatic
    @JvmOverloads
    public fun gatherNd(ctx: ExecutionContext, input: Tensor<*, *>, indices: Tensor<*, *>, batchDims: Int = 0): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = input as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        return ctx.ops.gatherNd(ta, indices as Tensor<DType, *>, batchDims)
    }

    /**
     * A copy of [input] with [updates] written where the rows of [indices] say; with a
     * [reduction] an update is combined with the element it meets.
     */
    @JvmStatic
    @JvmOverloads
    public fun scatterNd(
        ctx: ExecutionContext,
        input: Tensor<*, *>,
        indices: Tensor<*, *>,
        updates: Tensor<*, *>,
        reduction: ScatterReduction = ScatterReduction.NONE,
    ): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = input as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        return ctx.ops.scatterNd(ta, indices as Tensor<DType, *>, updates as Tensor<DType, Any?>, reduction)
    }

    /**
     * Non-maximum suppression: the rows `[batch, class, box]` of the boxes that are kept, as an
     * Int64 tensor. [boxes] is `[batches, boxes, 4]` and [scores] `[batches, classes, boxes]`.
     */
    @JvmStatic
    @JvmOverloads
    public fun nonMaxSuppression(
        ctx: ExecutionContext,
        boxes: Tensor<*, *>,
        scores: Tensor<*, *>,
        maxOutputBoxesPerClass: Int,
        iouThreshold: Float = 0f,
        scoreThreshold: Float = Float.NEGATIVE_INFINITY,
        centerPointBox: Boolean = false,
    ): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val tb = boxes as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        return ctx.ops.nonMaxSuppression(
            tb, scores as Tensor<DType, Any?>, maxOutputBoxesPerClass, iouThreshold, scoreThreshold, centerPointBox,
        )
    }

    /**
     * A grid of [outputHeight] by [outputWidth] values for every region `[x1, y1, x2, y2]` of
     * [rois], read out of the feature map [input] (`[pictures, channels, height, width]`) by
     * bilinear interpolation. [batchIndices] names the picture of each region.
     */
    @JvmStatic
    @JvmOverloads
    public fun roiAlign(
        ctx: ExecutionContext,
        input: Tensor<*, *>,
        rois: Tensor<*, *>,
        batchIndices: Tensor<*, *>,
        outputHeight: Int = 1,
        outputWidth: Int = 1,
        samplingRatio: Int = 0,
        spatialScale: Float = 1f,
        aligned: Boolean = true,
        mode: RoiAlignMode = RoiAlignMode.AVERAGE,
    ): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = input as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        return ctx.ops.roiAlign(
            ta, rois as Tensor<DType, Any?>, batchIndices as Tensor<DType, *>,
            outputHeight, outputWidth, samplingRatio, spatialScale, aligned, mode,
        )
    }

    /**
     * The [k] largest elements of [a] along [dim], or the smallest with `largest = false`,
     * sorted, with their Int64 positions: `result.getValues()` and `result.getIndices()`.
     */
    @JvmStatic
    @JvmOverloads
    public fun topK(ctx: ExecutionContext, a: Tensor<*, *>, k: Int, dim: Int = -1, largest: Boolean = true): TopK<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.topK(ta, k, dim, largest)
    }

    /** Clamp values to [minVal, maxVal]. */
    @JvmStatic
    public fun clamp(ctx: ExecutionContext, a: Tensor<*, *>, minVal: Float, maxVal: Float): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.clamp(ta, minVal, maxVal)
    }

    // ---- Shape Operations ----

    /** Reshape the tensor to the given dimensions. */
    @JvmStatic
    public fun reshape(ctx: ExecutionContext, a: Tensor<*, *>, newShape: IntArray): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.reshape(ta, Shape(*newShape))
    }

    /** Flatten the tensor between startDim and endDim. */
    @JvmStatic
    @JvmOverloads
    public fun flatten(ctx: ExecutionContext, a: Tensor<*, *>, startDim: Int = 0, endDim: Int = -1): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.flatten(ta, startDim, endDim)
    }

    /** Remove dimensions of size 1. */
    @JvmStatic
    public fun squeeze(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int? = null): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.squeeze(ta, dim)
    }

    /** Add a dimension of size 1 at the given position. */
    @JvmStatic
    public fun unsqueeze(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.unsqueeze(ta, dim)
    }

    /** Extract a narrow slice along a dimension. */
    @JvmStatic
    public fun narrow(ctx: ExecutionContext, a: Tensor<*, *>, dim: Int, start: Int, length: Int): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.narrow(ta, dim, start, length)
    }

    // ---- Comparison ----

    /** Element-wise less-than comparison. */
    @JvmStatic
    public fun lt(ctx: ExecutionContext, a: Tensor<*, *>, value: Float): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.lt(ta, value)
    }

    /** Element-wise greater-than-or-equal comparison. */
    @JvmStatic
    public fun ge(ctx: ExecutionContext, a: Tensor<*, *>, value: Float): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.ge(ta, value)
    }

    // ---- Comparisons and logic on Bool tensors ----

    /** Element-wise `a > b` as a Bool tensor. The operands have one element type and broadcast. */
    @JvmStatic
    public fun greater(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.greater(ta, tb)
    }

    /** Element-wise `a >= b` as a Bool tensor. The operands have one element type and broadcast. */
    @JvmStatic
    public fun greaterEqual(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.greaterEqual(ta, tb)
    }

    /** Element-wise `a < b` as a Bool tensor. The operands have one element type and broadcast. */
    @JvmStatic
    public fun less(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.less(ta, tb)
    }

    /** Element-wise `a <= b` as a Bool tensor. The operands have one element type and broadcast. */
    @JvmStatic
    public fun lessEqual(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.lessEqual(ta, tb)
    }

    /** Element-wise `a == b` as a Bool tensor. The operands have one element type and broadcast. */
    @JvmStatic
    public fun equal(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.equal(ta, tb)
    }

    /** Element-wise `a != b` as a Bool tensor. The operands have one element type and broadcast. */
    @JvmStatic
    public fun notEqual(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.notEqual(ta, tb)
    }

    /** Element-wise negation of a Bool tensor. */
    @JvmStatic
    public fun logicalNot(ctx: ExecutionContext, a: Tensor<*, *>): Tensor<*, *> {
        val ta = boolTensor(a, "logicalNot")
        return ctx.ops.logicalNot(ta)
    }

    /** Element-wise conjunction of two Bool tensors. The operands broadcast. */
    @JvmStatic
    public fun logicalAnd(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        val ta = boolTensor(a, "logicalAnd")
        return ctx.ops.logicalAnd(ta, boolTensor(b, "logicalAnd"))
    }

    /** Element-wise disjunction of two Bool tensors. The operands broadcast. */
    @JvmStatic
    public fun logicalOr(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        val ta = boolTensor(a, "logicalOr")
        return ctx.ops.logicalOr(ta, boolTensor(b, "logicalOr"))
    }

    /** Element-wise exclusive or of two Bool tensors. The operands broadcast. */
    @JvmStatic
    public fun logicalXor(ctx: ExecutionContext, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        val ta = boolTensor(a, "logicalXor")
        return ctx.ops.logicalXor(ta, boolTensor(b, "logicalXor"))
    }

    /**
     * The element of [a] where [condition] is true and the element of [b] where it is false.
     * [condition] is a Bool tensor; the three shapes broadcast.
     */
    @JvmStatic
    public fun where(ctx: ExecutionContext, condition: Tensor<*, *>, a: Tensor<*, *>, b: Tensor<*, *>): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        @Suppress("UNCHECKED_CAST")
        val tb = b as Tensor<DType, Any?>
        return ctx.ops.where(boolTensor(condition, "where"), ta, tb)
    }

    private fun boolTensor(tensor: Tensor<*, *>, operation: String): Tensor<Bool, Boolean> {
        require(tensor.dtype == Bool::class) { "$operation needs a Bool tensor, got ${tensor.dtype.simpleName}" }
        @Suppress("UNCHECKED_CAST")
        return tensor as Tensor<Bool, Boolean>
    }

    // ---- Lower triangular ----

    /** Returns the lower triangular part of a matrix. */
    @JvmStatic
    @JvmOverloads
    public fun tril(ctx: ExecutionContext, a: Tensor<*, *>, k: Int = 0): Tensor<*, *> {
        @Suppress("UNCHECKED_CAST")
        val ta = a as Tensor<DType, Any?>
        return ctx.ops.tril(ta, k)
    }
}
