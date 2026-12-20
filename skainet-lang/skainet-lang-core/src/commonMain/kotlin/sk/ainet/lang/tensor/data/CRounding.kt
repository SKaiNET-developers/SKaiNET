package sk.ainet.lang.tensor.data

import kotlin.math.abs
import kotlin.math.truncate

/**
 * C's `roundf` and `lroundf`: the nearest integer, and a value halfway between two integers goes
 * away from zero (2.5 to 3, -2.5 to -3).
 *
 * The ggml reference quantizers round with these, and a quantizer that writes ggml's blocks has to
 * as well. Kotlin's `roundToInt` sends a halfway value towards positive infinity (-2.5 to -2), and
 * `round` sends it to the even neighbour (2.5 to 2); both give another code for such a value.
 */
internal fun roundHalfAwayFromZero(value: Float): Int {
    val whole = truncate(value)
    // value - whole is exact: both are floats of the same magnitude or smaller.
    return if (abs(value - whole) >= 0.5f) whole.toInt() + (if (value < 0f) -1 else 1) else whole.toInt()
}
