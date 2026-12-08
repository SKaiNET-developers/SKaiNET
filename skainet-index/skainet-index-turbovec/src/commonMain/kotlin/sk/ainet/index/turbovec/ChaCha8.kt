package sk.ainet.index.turbovec

/**
 * ChaCha with 8 rounds as a word stream, matching `rand_chacha` 0.3.1 `ChaCha8Rng::from_seed`.
 *
 * The stream is part of the index format: the rotation's sign flips and permutations are drawn
 * from it, so a single differing word changes every encoded vector. What is fixed here:
 *
 * - the 32 seed bytes are the key, read as eight little-endian words;
 * - the block counter is 64 bits wide (state words 12 and 13) and starts at 0;
 * - the stream id (state words 14 and 15) is 0;
 * - the output is the sixteen words of block 0, then of block 1, and so on;
 * - [nextLong] takes two consecutive words, low half first. `rand_chacha` buffers four blocks
 *   at a time, but its `next_u64` joins the last word of one buffer with the first of the next,
 *   so the buffer size is not visible in the stream.
 *
 * Not a general-purpose random source and not for cryptographic use.
 */
internal class ChaCha8(seed: ByteArray) {
    private val state = IntArray(16)
    private val block = IntArray(16)
    private var index = 16

    init {
        require(seed.size == 32) { "ChaCha8 seed must be 32 bytes, got ${seed.size}" }
        // "expand 32-byte k"
        state[0] = 0x61707865
        state[1] = 0x3320646e
        state[2] = 0x79622d32
        state[3] = 0x6b206574
        for (i in 0 until 8) {
            val o = 4 * i
            state[4 + i] = (seed[o].toInt() and 0xFF) or
                ((seed[o + 1].toInt() and 0xFF) shl 8) or
                ((seed[o + 2].toInt() and 0xFF) shl 16) or
                ((seed[o + 3].toInt() and 0xFF) shl 24)
        }
    }

    /** The next 32-bit word of the stream (`next_u32`). */
    fun nextInt(): Int {
        if (index == 16) refill()
        return block[index++]
    }

    /** The next two words as one 64-bit value, low word first (`next_u64`). */
    fun nextLong(): Long {
        val lo = nextInt()
        val hi = nextInt()
        return (hi.toLong() shl 32) or (lo.toLong() and 0xFFFFFFFFL)
    }

    private fun refill() {
        val x = block
        state.copyInto(x)
        repeat(4) {
            quarterRound(x, 0, 4, 8, 12)
            quarterRound(x, 1, 5, 9, 13)
            quarterRound(x, 2, 6, 10, 14)
            quarterRound(x, 3, 7, 11, 15)
            quarterRound(x, 0, 5, 10, 15)
            quarterRound(x, 1, 6, 11, 12)
            quarterRound(x, 2, 7, 8, 13)
            quarterRound(x, 3, 4, 9, 14)
        }
        for (i in 0 until 16) x[i] += state[i]
        if (++state[12] == 0) state[13]++
        index = 0
    }

    private fun quarterRound(x: IntArray, a: Int, b: Int, c: Int, d: Int) {
        x[a] += x[b]; x[d] = (x[d] xor x[a]).rotateLeft(16)
        x[c] += x[d]; x[b] = (x[b] xor x[c]).rotateLeft(12)
        x[a] += x[b]; x[d] = (x[d] xor x[a]).rotateLeft(8)
        x[c] += x[d]; x[b] = (x[b] xor x[c]).rotateLeft(7)
    }
}
