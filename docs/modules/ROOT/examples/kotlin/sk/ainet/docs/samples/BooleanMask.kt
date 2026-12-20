package sk.ainet.docs.samples

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toBooleanArray
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32

/**
 * `Bool` tensors: a mask written by hand, casts to and from numbers, and a mask taken from a
 * comparison. Used by the explanation page "Booleans, masks and comparisons"; `SamplesTest` runs it.
 */
object BooleanMask {

    /** A mask over four positions: the last one is padding. */
    // tag::create[]
    fun padding(ctx: DirectCpuExecutionContext): Tensor<Bool, Boolean> =
        ctx.fromBooleanArray(Shape(4), booleanArrayOf(true, true, true, false))
    // end::create[]

    /** Numbers to booleans: everything except zero is true. */
    // tag::to-bool[]
    fun fromNumbers(ctx: DirectCpuExecutionContext): BooleanArray {
        val x = ctx.fromFloatArray<FP32, Float>(
            Shape(5), FP32::class, floatArrayOf(0f, -0f, 0.5f, Float.NaN, Float.NEGATIVE_INFINITY),
        )

        // [false, false, true, true, true]
        return x.ops.convert(x, Bool).toBooleanArray()
    }
    // end::to-bool[]

    /** Booleans to numbers: true is 1, false is 0. */
    // tag::to-float[]
    fun asNumbers(ctx: DirectCpuExecutionContext): FloatArray {
        val mask = padding(ctx)

        // [1.0, 1.0, 1.0, 0.0]
        return mask.ops.convert(mask, FP32).data.copyToFloatArray()
    }
    // end::to-float[]

    /** The positions of the negative values. */
    // tag::compare[]
    fun negatives(ctx: DirectCpuExecutionContext): BooleanArray {
        val x = ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, floatArrayOf(1.5f, -2f, 0f, -0.1f))

        val lessThanZero = x.ops.lt(x, 0f) // 1.0 where x < 0, in the type of x
        // [false, true, false, true]
        return x.ops.convert(lessThanZero, Bool).toBooleanArray()
    }
    // end::compare[]
}
