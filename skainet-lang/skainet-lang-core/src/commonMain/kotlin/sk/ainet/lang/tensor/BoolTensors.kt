package sk.ainet.lang.tensor

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.DType

/** Every element of a [Bool] tensor in row-major order, in a new array. */
public fun Tensor<Bool, *>.toBooleanArray(): BooleanArray {
    val bits = data.copyToFloatArray()
    return BooleanArray(bits.size) { bits[it] != 0f }
}

/** Element-wise `this > other` as a [Bool] tensor. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun <T : DType, V> Tensor<T, V>.greater(other: Tensor<T, V>): Tensor<Bool, Boolean> = ctx.ops.greater(this, other)

/** Element-wise `this >= other` as a [Bool] tensor. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun <T : DType, V> Tensor<T, V>.greaterEqual(other: Tensor<T, V>): Tensor<Bool, Boolean> = ctx.ops.greaterEqual(this, other)

/** Element-wise `this < other` as a [Bool] tensor. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun <T : DType, V> Tensor<T, V>.less(other: Tensor<T, V>): Tensor<Bool, Boolean> = ctx.ops.less(this, other)

/** Element-wise `this <= other` as a [Bool] tensor. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun <T : DType, V> Tensor<T, V>.lessEqual(other: Tensor<T, V>): Tensor<Bool, Boolean> = ctx.ops.lessEqual(this, other)

/** Element-wise `this == other` as a [Bool] tensor. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun <T : DType, V> Tensor<T, V>.equal(other: Tensor<T, V>): Tensor<Bool, Boolean> = ctx.ops.equal(this, other)

/** Element-wise `this != other` as a [Bool] tensor. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun <T : DType, V> Tensor<T, V>.notEqual(other: Tensor<T, V>): Tensor<Bool, Boolean> = ctx.ops.notEqual(this, other)

/** Element-wise negation, written `!mask`. */
context(ctx: ExecutionContext)
public operator fun Tensor<Bool, Boolean>.not(): Tensor<Bool, Boolean> = ctx.ops.logicalNot(this)

/** Element-wise conjunction, written `a and b`. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun Tensor<Bool, Boolean>.and(other: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> = ctx.ops.logicalAnd(this, other)

/** Element-wise disjunction, written `a or b`. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun Tensor<Bool, Boolean>.or(other: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> = ctx.ops.logicalOr(this, other)

/** Element-wise exclusive or, written `a xor b`. The operands broadcast. */
context(ctx: ExecutionContext)
public infix fun Tensor<Bool, Boolean>.xor(other: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> = ctx.ops.logicalXor(this, other)

/**
 * The element of [a] where this condition is true and the element of [b] where it is false,
 * written `mask.where(a, b)`. The three shapes broadcast.
 */
context(ctx: ExecutionContext)
public fun <T : DType, V> Tensor<Bool, Boolean>.where(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> = ctx.ops.where(this, a, b)
