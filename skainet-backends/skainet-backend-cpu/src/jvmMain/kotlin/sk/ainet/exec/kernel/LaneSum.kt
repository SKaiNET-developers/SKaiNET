package sk.ainet.exec.kernel

import jdk.incubator.vector.FloatVector

/**
 * The sum of the lanes of a float vector, added in one fixed order.
 *
 * Use this in place of `reduceLanes(VectorOperators.ADD)`. The Vector API leaves the order of that
 * reduction open, and HotSpot uses more than one: the interpreter and C1 add the lanes one after
 * the other, C2 adds them as a tree. A float sum depends on the order, so the first calls of a
 * kernel in a JVM gave a result that differed in the last bit from every call after the kernel was
 * compiled (#1261). With a fixed order a kernel gives the same bits whenever it runs.
 *
 * The order is the tree C2 uses, so compiled code computes what it did before this function:
 *
 * - AArch64 adds neighbours first: `(l0 + l1) + (l2 + l3)`. Measured with four lanes on JDK 21 and 25.
 * - x86-64 folds the upper half onto the lower one, again and again:
 *   `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`. Measured with eight lanes (AVX2) on JDK 25.
 *   JDK 21 on x86-64 adds the lanes one after the other even when compiled, so there the last bit
 *   of a result differs from what it was.
 *
 * The two orders give different bits. The platforms differ in the number of lanes anyway, so their
 * results were never the same bit for bit.
 */
internal fun FloatVector.sumLanes(): Float = when (length()) {
    4 -> sum4(lane(0), lane(1), lane(2), lane(3))
    8 -> sum8(lane(0), lane(1), lane(2), lane(3), lane(4), lane(5), lane(6), lane(7))
    else -> sumLanesOfAnyLength()
}

// Kept small so that C2 inlines it into the kernel loops. Measured on an Apple M-series core, JDK 21,
// against reduceLanes: the tiled FP32 matmul takes 3 to 10 % longer (512x512x512: 0.64 -> 0.66 ms).
private fun sum4(a: Float, b: Float, c: Float, d: Float): Float =
    if (NEIGHBOURS_FIRST) (a + b) + (c + d) else (a + c) + (b + d)

private fun sum8(a: Float, b: Float, c: Float, d: Float, e: Float, f: Float, g: Float, h: Float): Float =
    if (NEIGHBOURS_FIRST) ((a + b) + (c + d)) + ((e + f) + (g + h)) else ((a + e) + (c + g)) + ((b + f) + (d + h))

/** Any other power of two (two lanes, AVX-512, wide SVE): the same tree, over an array. */
private fun FloatVector.sumLanesOfAnyLength(): Float = sumInLaneOrder(toArray(), NEIGHBOURS_FIRST)

/** The tree [sumLanes] computes, on plain floats. [lanes] is overwritten. Its size is a power of two. */
internal fun sumInLaneOrder(lanes: FloatArray, neighboursFirst: Boolean = NEIGHBOURS_FIRST): Float {
    var n = lanes.size
    while (n > 1) {
        n /= 2
        for (i in 0 until n) lanes[i] = if (neighboursFirst) lanes[2 * i] + lanes[2 * i + 1] else lanes[i] + lanes[i + n]
    }
    return lanes[0]
}

private val NEIGHBOURS_FIRST: Boolean = System.getProperty("os.arch").let { it == "aarch64" || it == "arm64" }
