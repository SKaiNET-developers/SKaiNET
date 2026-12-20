package sk.ainet.exec.tensor.ops

import sk.ainet.lang.tensor.Shape

/** The six comparisons that return a `Bool` tensor. */
internal enum class Comparison {
    GREATER, GREATER_EQUAL, LESS, LESS_EQUAL, EQUAL, NOT_EQUAL;

    /** IEEE comparison: with a NaN operand only [NOT_EQUAL] holds. */
    fun holds(x: Double, y: Double): Boolean = when (this) {
        GREATER -> x > y
        GREATER_EQUAL -> x >= y
        LESS -> x < y
        LESS_EQUAL -> x <= y
        EQUAL -> x == y
        NOT_EQUAL -> x != y
    }
}

/**
 * For each element of a tensor of shape [out], in row-major order, the row-major position of
 * the element of a tensor of shape [source] that broadcasts to it. `null` when the two shapes
 * are equal, so the position is the index itself.
 */
internal fun broadcastPositions(source: Shape, out: Shape): IntArray? {
    if (source == out) return null
    val outDims = out.dimensions
    val rank = outDims.size
    val lead = rank - source.rank
    val strides = IntArray(rank)
    var stride = 1
    for (i in rank - 1 downTo 0) {
        val extent = if (i < lead) 1 else source.dimensions[i - lead]
        strides[i] = if (extent == 1) 0 else stride
        stride *= extent
    }
    val count = out.volume
    val positions = IntArray(count)
    val index = IntArray(rank)
    for (flat in 0 until count) {
        var position = 0
        for (i in 0 until rank) position += index[i] * strides[i]
        positions[flat] = position
        var d = rank - 1
        while (d >= 0) {
            index[d]++
            if (index[d] < outDims[d]) break
            index[d] = 0
            d--
        }
    }
    return positions
}

/** A tensor element as a double: a number, an unsigned number or a boolean (1 and 0). */
internal fun elementAsDouble(value: Any?): Double = when (value) {
    is Number -> value.toDouble()
    is Boolean -> if (value) 1.0 else 0.0
    is UByte -> value.toDouble()
    is UShort -> value.toDouble()
    is UInt -> value.toDouble()
    is ULong -> value.toDouble()
    else -> throw IllegalArgumentException("Not a numeric tensor element: $value")
}
