package sk.ainet.lang.tensor

import kotlin.math.floor

/**
 * How the values of a tensor are spread: [counts]`[i]` values lie between [edges]`[i]` and
 * [edges]`[i + 1]`. See [histogram].
 *
 * A bucket includes its lower edge and not its upper one; the last bucket includes both, as in
 * `numpy.histogram`.
 *
 * @property edges the bucket borders, one more than there are buckets, rising.
 * @property counts the values in each bucket.
 * @property outsideCount finite values below the first edge or above the last; 0 unless a range was given.
 * @property nanCount values that are not a number.
 * @property infiniteCount values that are plus or minus infinity.
 */
public class TensorHistogram(
    public val edges: DoubleArray,
    public val counts: LongArray,
    public val outsideCount: Long,
    public val nanCount: Long,
    public val infiniteCount: Long,
) {
    init {
        require(edges.size == counts.size + 1) { "edges must be one more than counts: ${edges.size} and ${counts.size}" }
    }

    /** The number of buckets. */
    public val buckets: Int get() = counts.size

    /** All values counted in a bucket. */
    public val total: Long get() = counts.sum()

    /**
     * One line for each bucket, with a bar as long as its share of the fullest bucket:
     *
     * ```
     * [-1.0000, -0.5000)   2 ██████████
     * [-0.5000,  0.0000)   1 █████
     * [ 0.0000,  0.5000)   0
     * [ 0.5000,  1.0000]   4 ████████████████████
     * ```
     */
    override fun toString(): String = render(width = 20)

    /** As [toString], with bars of at most [width] characters; 0 leaves the bars out. */
    public fun render(width: Int = 20): String {
        require(width >= 0) { "width must not be negative, was $width" }
        val texts = formatFloats(edges.toList(), TensorPrintOptions.default.precision)
        val edgeWidth = texts.maxOf { it.length }
        val countWidth = counts.maxOf { it.toString().length }
        val most = counts.max()
        return buildString {
            for (i in counts.indices) {
                if (i > 0) append('\n')
                append('[').append(texts[i].padStart(edgeWidth)).append(", ").append(texts[i + 1].padStart(edgeWidth))
                append(if (i == counts.lastIndex) ']' else ')')
                append(' ').append(counts[i].toString().padStart(countWidth))
                if (width > 0 && most > 0 && counts[i] > 0) {
                    // A bucket that has a value shows at least one character.
                    val bar = ((counts[i] * width + most / 2) / most).toInt().coerceAtLeast(1)
                    append(' ').append("█".repeat(bar))
                }
            }
            if (outsideCount > 0) append("\noutside=").append(outsideCount)
            if (nanCount > 0) append(if (outsideCount > 0) " " else "\n").append("nan=").append(nanCount)
            if (infiniteCount > 0) append(if (outsideCount > 0 || nanCount > 0) " " else "\n").append("inf=").append(infiniteCount)
        }
    }
}

/**
 * The values of this tensor counted into [buckets] of equal width, as `numpy.histogram` does.
 *
 * ```kotlin
 * val h = weights.histogram(buckets = 20)
 * println(h)                      // one line with a bar for each bucket
 * chart.bars(h.edges, h.counts)   // or draw it yourself
 * ```
 *
 * Without a [range] the buckets span from the smallest to the largest finite value; when all values
 * are equal they span one unit around that value. With a [range], values outside it are counted in
 * [TensorHistogram.outsideCount]. Values that are not finite are counted apart and are in no bucket.
 *
 * It reads every element once more than [stats] does, so call it when you want it. A boolean tensor
 * counts `true` as 1 and `false` as 0.
 */
public fun Tensor<*, *>.histogram(buckets: Int = 10, range: ClosedFloatingPointRange<Double>? = null): TensorHistogram {
    require(buckets >= 1) { "buckets must be at least 1, was $buckets" }
    if (range != null) {
        require(range.start.isFinite() && range.endInclusive.isFinite() && range.start < range.endInclusive) {
            "range must be finite and rising, was $range"
        }
    }
    val floats = if (dtype.simpleName in FLOATING_TYPES && shape.volume > 0) data.copyToFloatArray() else null
    val doubles = if (floats == null && shape.volume > 0) elementsAsDoubles() else null
    val size = floats?.size ?: doubles?.size ?: 0
    fun value(i: Int): Double = floats?.get(i)?.toDouble() ?: doubles!![i]

    var lo = Double.POSITIVE_INFINITY
    var hi = Double.NEGATIVE_INFINITY
    var nan = 0L
    var infinite = 0L
    for (i in 0 until size) {
        val v = value(i)
        when {
            v.isNaN() -> nan++
            v.isInfinite() -> infinite++
            else -> { if (v < lo) lo = v; if (v > hi) hi = v }
        }
    }
    when {
        range != null -> { lo = range.start; hi = range.endInclusive }
        lo > hi -> { lo = 0.0; hi = 1.0 }                  // no finite value
        lo == hi -> { lo -= 0.5; hi += 0.5 }
    }
    val width = (hi - lo) / buckets
    val edges = DoubleArray(buckets + 1) { if (it == buckets) hi else lo + it * width }
    val counts = LongArray(buckets)
    var outside = 0L
    for (i in 0 until size) {
        val v = value(i)
        if (!v.isFinite()) continue
        if (v < lo || v > hi) { outside++; continue }
        // The upper edge belongs to the last bucket.
        val bucket = floor((v - lo) / width).toInt().coerceIn(0, buckets - 1)
        counts[bucket]++
    }
    return TensorHistogram(edges, counts, outside, nan, infinite)
}
