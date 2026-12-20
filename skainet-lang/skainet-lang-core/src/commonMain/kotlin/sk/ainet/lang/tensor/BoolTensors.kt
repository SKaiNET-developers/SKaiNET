package sk.ainet.lang.tensor

import sk.ainet.lang.types.Bool

/** Every element of a [Bool] tensor in row-major order, in a new array. */
public fun Tensor<Bool, *>.toBooleanArray(): BooleanArray {
    val bits = data.copyToFloatArray()
    return BooleanArray(bits.size) { bits[it] != 0f }
}
