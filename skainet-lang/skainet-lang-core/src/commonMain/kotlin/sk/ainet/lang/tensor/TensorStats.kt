package sk.ainet.lang.tensor

import kotlin.math.sqrt

/**
 * What the values of a tensor look like, from one read of all of them: see [stats].
 *
 * [min], [max], [mean] and [std] are of the finite values only, and are `NaN` when there is none.
 * [std] is the population standard deviation, as `numpy.std` gives it.
 *
 * @property count all elements, the not-a-number and infinite ones included.
 * @property nanCount elements that are not a number.
 * @property infiniteCount elements that are plus or minus infinity.
 */
public data class TensorStats(
    val count: Long,
    val min: Double,
    val max: Double,
    val mean: Double,
    val std: Double,
    val nanCount: Long,
    val infiniteCount: Long,
) {
    /** `true` when every element is a finite number: the first thing to ask when a loss turns to NaN. */
    val isFinite: Boolean get() = nanCount == 0L && infiniteCount == 0L

    /** One line: `count=6 min=-2.0000 max=10.0000 mean=2.1456 std=4.0210`, and the bad values when there are any. */
    override fun toString(): String = buildString {
        append("count=").append(count)
        val (lo, hi, avg, dev) = formatFloats(listOf(min, max, mean, std), TensorPrintOptions.default.precision)
        append(" min=").append(lo).append(" max=").append(hi)
        append(" mean=").append(avg).append(" std=").append(dev)
        if (nanCount > 0) append(" nan=").append(nanCount)
        if (infiniteCount > 0) append(" inf=").append(infiniteCount)
    }
}

/**
 * Minimum, maximum, mean and standard deviation of this tensor, and how many of its values are not a
 * number or infinite.
 *
 * ```kotlin
 * println(weights.stats())            // count=1310720 min=-0.0712 max=0.0698 mean=0.0000 std=0.0200
 * check(loss.stats().isFinite)
 * ```
 *
 * It reads every element, so it is a call of its own and not part of `toString()`. A boolean tensor
 * counts `true` as 1 and `false` as 0.
 */
public fun Tensor<*, *>.stats(): TensorStats {
    val acc = StatsAccumulator()
    val dims = shape.dimensions
    val volume = dims.fold(1L) { a, d -> a * d }
    if (volume == 0L) return acc.result()
    if (dtype.simpleName in FLOATING_TYPES) {
        // One bulk read; two passes over the array, the second for the deviation.
        val values = data.copyToFloatArray()
        for (v in values) acc.add(v.toDouble())
        val mean = acc.mean()
        var squares = 0.0
        for (v in values) if (v.isFinite()) { val d = v - mean; squares += d * d }
        return acc.result(squares)
    }
    val collected = elementsAsDoubles()
    for (v in collected) acc.add(v)
    val mean = acc.mean()
    var squares = 0.0
    for (v in collected) if (v.isFinite()) { val d = v - mean; squares += d * d }
    return acc.result(squares)
}

/** Every element as a double, in row-major order, read one by one: for the types without a bulk read. */
internal fun Tensor<*, *>.elementsAsDoubles(): DoubleArray {
    val dims = shape.dimensions
    val volume = dims.fold(1L) { a, d -> a * d }.toInt()
    val out = DoubleArray(volume)
    val index = IntArray(dims.size)
    for (flat in 0 until volume) {
        var rem = flat
        for (d in dims.size - 1 downTo 0) { index[d] = rem % dims[d]; rem /= dims[d] }
        out[flat] = when (val element = data.get(*index)) {
            is Number -> element.toDouble()
            is Boolean -> if (element) 1.0 else 0.0
            else -> Double.NaN
        }
    }
    return out
}

private class StatsAccumulator {
    private var count = 0L
    private var finite = 0L
    private var sum = 0.0
    private var min = Double.POSITIVE_INFINITY
    private var max = Double.NEGATIVE_INFINITY
    private var nan = 0L
    private var infinite = 0L

    fun add(v: Double) {
        count++
        when {
            v.isNaN() -> nan++
            v.isInfinite() -> infinite++
            else -> {
                finite++; sum += v
                if (v < min) min = v
                if (v > max) max = v
            }
        }
    }

    fun mean(): Double = if (finite == 0L) Double.NaN else sum / finite

    fun result(squares: Double = 0.0): TensorStats =
        if (finite == 0L) TensorStats(count, Double.NaN, Double.NaN, Double.NaN, Double.NaN, nan, infinite)
        else TensorStats(count, min, max, mean(), sqrt(squares / finite), nan, infinite)
}
