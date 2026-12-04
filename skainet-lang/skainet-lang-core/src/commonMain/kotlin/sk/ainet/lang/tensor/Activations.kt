package sk.ainet.lang.tensor

import sk.ainet.lang.types.DType

// Activations composed from existing operations. A composition needs no kernel of its own:
// every backend, the gradient tape and the graph export handle it as the operations it is made of.

/** `scale` and `alpha` of SELU (Klambauer et al., 2017), rounded to float. */
private const val SELU_ALPHA: Float = 1.6732632f
private const val SELU_SCALE: Float = 1.0507009f

/**
 * Above this value of `beta * x`, softplus is `x`: `log(1 + exp(20))` is `20` in a 32-bit float.
 * The exponential is not evaluated beyond it, so it cannot overflow.
 */
private const val SOFTPLUS_LINEAR_ABOVE: Float = 20f

/** ReLU6: `min(max(x, 0), 6)`. */
public fun <T : DType, V> Tensor<T, V>.relu6(): Tensor<T, V> = ops.clamp(this, 0f, 6f)

/** Hard sigmoid: `relu6(x + 3) / 6`, a piecewise linear sigmoid. */
public fun <T : DType, V> Tensor<T, V>.hardSigmoid(): Tensor<T, V> =
    ops.divScalar(ops.clamp(ops.addScalar(this, 3f), 0f, 6f), 6f)

/** Hard swish: `x * relu6(x + 3) / 6`, a piecewise approximation of SiLU. */
public fun <T : DType, V> Tensor<T, V>.hardSwish(): Tensor<T, V> = ops.multiply(this, hardSigmoid())

/**
 * Softplus: `log(1 + exp(beta * x)) / beta`, a smooth ReLU.
 *
 * Where `beta * x` is above 20 the result is `x`, which is the same value in a 32-bit float.
 */
public fun <T : DType, V> Tensor<T, V>.softplus(beta: Float = 1f): Tensor<T, V> {
    require(beta > 0f) { "beta must be positive, got $beta" }
    val z = if (beta == 1f) this else ops.mulScalar(this, beta)
    val curved = ops.log(ops.addScalar(ops.exp(ops.clamp(z, -Float.MAX_VALUE, SOFTPLUS_LINEAR_ABOVE)), 1f))
    val linear = ops.relu(ops.subScalar(z, SOFTPLUS_LINEAR_ABOVE))
    val result = ops.add(curved, linear)
    return if (beta == 1f) result else ops.divScalar(result, beta)
}

/** Mish: `x * tanh(softplus(x))`. */
public fun <T : DType, V> Tensor<T, V>.mish(): Tensor<T, V> = ops.multiply(this, ops.tanh(softplus()))

/** SELU: `scale * elu(x, alpha)` with the constants that make a network self-normalizing. */
public fun <T : DType, V> Tensor<T, V>.selu(): Tensor<T, V> = ops.mulScalar(ops.elu(this, SELU_ALPHA), SELU_SCALE)

/**
 * PReLU: `max(x, 0) + slope * min(x, 0)` with a learned [slope].
 *
 * @param slope one slope for the whole input, or one per channel: a tensor of `C` elements for an
 *   input `[N, C, ...]`
 */
public fun <T : DType, V> Tensor<T, V>.prelu(slope: Tensor<T, V>): Tensor<T, V> {
    val count = slope.shape.volume
    val perChannel = if (count == 1) {
        slope
    } else {
        require(shape.rank >= 2 && shape.dimensions[1] == count) {
            "prelu: $count slopes need an input [N, $count, ...], found $shape"
        }
        // [C] -> [1, C, 1, ...], so that the slope broadcasts along the channels
        ops.reshape(slope, Shape(*IntArray(shape.rank) { if (it == 1) count else 1 }))
    }
    val negativePart = ops.relu(ops.mulScalar(this, -1f))
    return ops.subtract(ops.relu(this), ops.multiply(perChannel, negativePart))
}
