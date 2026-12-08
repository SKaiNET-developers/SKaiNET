package sk.ainet.index.turbovec

import kotlin.math.sqrt

/**
 * The deterministic orthogonal rotation of the turbovec index format, for one fixed [dim].
 *
 * A port of `turbovec/src/rotation.rs` (turbovec 1.1.2). The output is bit-identical to the
 * Rust implementation for every input; the golden tests pin that.
 *
 * One round is, in this order:
 *
 * 1. a permutation over all [dim] coordinates (`out[i] = in[perm[i]]`),
 * 2. a sign flip of every coordinate,
 * 3. a Walsh-Hadamard transform scaled by `1/sqrt(B)` on each block of [block] coordinates,
 *    where `B` is the largest power of two that divides [dim].
 *
 * The rotation is [ROUNDS] rounds. Signs and permutations come from one [ChaCha8] stream with
 * a fixed seed: for each round, [dim] sign draws, then a Fisher-Yates shuffle.
 *
 * Bit-exactness rests on the arithmetic being only `+`, `-` and single multiplies in a fixed
 * order, with each result stored as a 32-bit float before it is used again. Do not reorder
 * operations, merge the multiplies or keep intermediate values in wider variables.
 *
 * Instances are immutable after construction and safe to share between threads; the scratch
 * buffer is the caller's.
 */
internal class BlockHadamardRotation(val dim: Int) {

    /** Largest power-of-two divisor of [dim]; the size of one Walsh-Hadamard block. */
    val block: Int

    private val invSqrtBlock: Float
    private val signs: Array<FloatArray>
    private val perms: Array<IntArray>

    /** Round-1 signs moved to their source positions: `signs1Pre[perms[1][i]] == signs[1][i]`. */
    private val signs1Pre: FloatArray

    init {
        require(dim > 0 && dim % 8 == 0) { "rotation dim must be a positive multiple of 8, got $dim" }
        require(dim <= MAX_DIM) { "rotation dim $dim exceeds MAX_DIM ($MAX_DIM)" }
        block = dim.takeLowestOneBit()
        invSqrtBlock = f32(1.0f / f32(sqrt(block.toFloat())))

        val rng = ChaCha8(ROTATION_SEED)
        signs = Array(ROUNDS) { FloatArray(dim) }
        perms = Array(ROUNDS) { IntArray(dim) }
        for (round in 0 until ROUNDS) {
            val signRow = signs[round]
            for (i in 0 until dim) {
                signRow[i] = if (rng.nextInt() and 1 == 1) -1.0f else 1.0f
            }
            fisherYates(perms[round], rng)
        }

        signs1Pre = FloatArray(dim)
        for (i in 0 until dim) signs1Pre[perms[1][i]] = signs[1][i]
    }

    /**
     * Rotates [row] in place. [scratch] is overwritten; its previous content has no effect.
     * Both arrays must have exactly [dim] elements.
     */
    fun apply(row: FloatArray, scratch: FloatArray = FloatArray(dim)) {
        require(row.size == dim) { "rotation input row must have length $dim, got ${row.size}" }
        require(scratch.size == dim) { "rotation scratch must have length $dim, got ${scratch.size}" }
        // Two rounds: row -> scratch -> row.
        gatherSigned(row, perms[0], signs[0], scratch)
        hadamardBlocks(scratch)
        gatherSigned(scratch, perms[1], signs[1], row)
        hadamardBlocks(row)
    }

    /**
     * Rotates `src * inv` into [dst] and leaves [src] unchanged. This is the entry point of the
     * encoder, where `inv` is the reciprocal of the row's norm.
     *
     * The result is bit-identical to scaling the row by [inv] and then calling [apply].
     * The row is the [dim] elements of [src] from [srcOffset], so a row of a row-major batch can
     * be rotated without a copy. [dst] and [scratch] are overwritten, must have exactly [dim]
     * elements and must not be [src]. [inv] must be a value of 32-bit precision (see [f32]).
     */
    fun applyScaledInto(src: FloatArray, inv: Float, dst: FloatArray, scratch: FloatArray, srcOffset: Int = 0) {
        require(srcOffset >= 0 && src.size - srcOffset >= dim) {
            "rotation input needs $dim elements from offset $srcOffset, array has ${src.size}"
        }
        require(dst.size == dim) { "rotation output row must have length $dim, got ${dst.size}" }
        require(scratch.size == dim) { "rotation scratch must have length $dim, got ${scratch.size}" }

        // Round 0: scale and sign ride the gather, as (src[p] * inv) * sign.
        val perm0 = perms[0]
        val sign0 = signs[0]
        for (i in 0 until dim) {
            scratch[i] = (src[srcOffset + perm0[i]] * inv) * sign0[i]
        }
        hadamardBlocks(scratch)

        // Round 1's sign is applied at the source position, so its gather is a plain move.
        // Per element this is still (x * 1/sqrt(B)) * sign, the order apply() uses.
        for (i in 0 until dim) scratch[i] *= signs1Pre[i]
        val perm1 = perms[1]
        for (i in 0 until dim) dst[i] = scratch[perm1[i]]
        hadamardBlocks(dst)
    }

    private fun gatherSigned(src: FloatArray, perm: IntArray, sign: FloatArray, dst: FloatArray) {
        for (i in 0 until dim) dst[i] = src[perm[i]] * sign[i]
    }

    /**
     * Unnormalized butterflies on each block, then one multiply by `1/sqrt(B)` per element.
     *
     * The first three stages (distances 1, 2 and 4) are written out for eight elements at a
     * time. They are the same butterflies on the same pairs as the general loop below would
     * do, each result stored to the array before it is used, so the output is unchanged; the
     * general loop is slow when its inner loop runs one, two or four times.
     */
    private fun hadamardBlocks(buf: FloatArray) {
        // A block is a multiple of 8 elements, so these stages never cross a block.
        var o = 0
        while (o < dim) {
            var a = buf[o]; var b = buf[o + 1]
            buf[o] = a + b; buf[o + 1] = a - b
            a = buf[o + 2]; b = buf[o + 3]
            buf[o + 2] = a + b; buf[o + 3] = a - b
            a = buf[o + 4]; b = buf[o + 5]
            buf[o + 4] = a + b; buf[o + 5] = a - b
            a = buf[o + 6]; b = buf[o + 7]
            buf[o + 6] = a + b; buf[o + 7] = a - b

            a = buf[o]; b = buf[o + 2]
            buf[o] = a + b; buf[o + 2] = a - b
            a = buf[o + 1]; b = buf[o + 3]
            buf[o + 1] = a + b; buf[o + 3] = a - b
            a = buf[o + 4]; b = buf[o + 6]
            buf[o + 4] = a + b; buf[o + 6] = a - b
            a = buf[o + 5]; b = buf[o + 7]
            buf[o + 5] = a + b; buf[o + 7] = a - b

            a = buf[o]; b = buf[o + 4]
            buf[o] = a + b; buf[o + 4] = a - b
            a = buf[o + 1]; b = buf[o + 5]
            buf[o + 1] = a + b; buf[o + 5] = a - b
            a = buf[o + 2]; b = buf[o + 6]
            buf[o + 2] = a + b; buf[o + 6] = a - b
            a = buf[o + 3]; b = buf[o + 7]
            buf[o + 3] = a + b; buf[o + 7] = a - b
            o += 8
        }
        var offset = 0
        while (offset < dim) {
            var len = 8
            while (len < block) {
                var i = offset
                val end = offset + block
                while (i < end) {
                    for (j in i until i + len) {
                        val a = buf[j]
                        val b = buf[j + len]
                        buf[j] = a + b
                        buf[j + len] = a - b
                    }
                    i += 2 * len
                }
                len = len shl 1
            }
            offset += block
        }
        for (i in 0 until dim) buf[i] *= invSqrtBlock
    }

    internal companion object {
        /** Number of rounds. Part of the format; not a tunable. */
        const val ROUNDS: Int = 2

        /** Largest supported dimension (turbovec `MAX_DIM`). */
        const val MAX_DIM: Int = 16384

        /**
         * The ChaCha8 seed of the format: the `rand_core` 0.6 `seed_from_u64(42)` expansion,
         * frozen as bytes by turbovec. Changing it invalidates every index ever written.
         */
        private val ROTATION_SEED: ByteArray = intArrayOf(
            164, 143, 161, 123, 88, 50, 61, 10, 234, 184, 161, 204, 105, 1, 20, 184, 43, 140, 200,
            117, 24, 180, 247, 84, 141, 68, 110, 161, 228, 223, 32, 242,
        ).let { bytes -> ByteArray(bytes.size) { bytes[it].toByte() } }

        /** Shuffles `0 until perm.size` with `next_u64() % (i + 1)` as the swap index. */
        private fun fisherYates(perm: IntArray, rng: ChaCha8) {
            for (i in perm.indices) perm[i] = i
            for (i in perm.size - 1 downTo 1) {
                val j = (rng.nextLong().toULong() % (i + 1).toULong()).toInt()
                val t = perm[i]
                perm[i] = perm[j]
                perm[j] = t
            }
        }
    }
}
