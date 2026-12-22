package sk.ainet.data.common

/**
 * Raised by the built-in decoders ([Inflater], [Gzip], [Tar]) for input that is not a valid stream,
 * is cut short, or would decode to more than the caller allows. It is the only exception they
 * raise for bad input.
 */
public class DatasetArchiveFormatException(message: String) : IllegalArgumentException(message)

internal fun corrupt(message: String): Nothing = throw DatasetArchiveFormatException(message)

/**
 * Decoder for the DEFLATE format, RFC 1951, in plain Kotlin for every target (#1769).
 *
 * The input is not trusted: it comes from the network. So
 *  - every loop reads at least one bit or fails, there is no input on which it does not end;
 *  - the output is limited by `maxOutputBytes`, a small file cannot expand without bound;
 *  - a code-length set that is over-subscribed, or incomplete where the format does not allow it,
 *    a distance before the start of the output, a stored block whose length and complement do not
 *    agree, and input that ends inside a block are refused with [DatasetArchiveFormatException].
 *
 * Codes are decoded bit by bit from the canonical counts, as in Mark Adler's `puff.c`; no lookup
 * tables. That is slower than zlib and enough for a dataset that is read once.
 */
internal object Inflater {

    /** The decoded bytes and the offset of the first input byte after the DEFLATE stream. */
    class Result(val bytes: ByteArray, val size: Int, val nextOffset: Int) {
        fun toByteArray(): ByteArray = if (size == bytes.size) bytes else bytes.copyOf(size)
    }

    fun inflate(input: ByteArray, offset: Int = 0, maxOutputBytes: Long, sizeHint: Int = 0): Result {
        require(maxOutputBytes >= 0) { "maxOutputBytes must be non-negative, got $maxOutputBytes" }
        require(offset in 0..input.size) { "offset $offset is outside the input (${input.size} bytes)" }
        val state = State(input, offset, maxOutputBytes, sizeHint)
        var last: Boolean
        do {
            last = state.bits(1) == 1
            when (state.bits(2)) {
                0 -> state.stored()
                1 -> state.codes(FIXED_LITERALS, FIXED_DISTANCES)
                2 -> state.dynamic()
                else -> corrupt("deflate: block type 3 is reserved")
            }
        } while (!last)
        return Result(state.out, state.outSize, state.pos)
    }

    /** A canonical Huffman code: how many codes there are of each length, and the symbols in code order. */
    private class Huffman(val count: IntArray, val symbol: IntArray)

    /**
     * Builds the code for [n] code lengths. Returns the code and what is left of the code space:
     * 0 for a complete set, positive for an incomplete one. An over-subscribed set is refused.
     */
    private fun huffman(lengths: IntArray, n: Int): Pair<Huffman, Int> {
        val count = IntArray(MAX_BITS + 1)
        for (i in 0 until n) count[lengths[i]]++
        var left = 1
        for (len in 1..MAX_BITS) {
            left = left shl 1
            left -= count[len]
            if (left < 0) corrupt("deflate: over-subscribed code lengths")
        }
        val offsets = IntArray(MAX_BITS + 2)
        for (len in 1..MAX_BITS) offsets[len + 1] = offsets[len] + count[len]
        val symbol = IntArray(n)
        for (i in 0 until n) if (lengths[i] != 0) symbol[offsets[lengths[i]]++] = i
        // With no code at all the space is empty, not "all left"; the callers decide what that means.
        return Huffman(count, symbol) to (if (count[0] == n) 0 else left)
    }

    private class State(val input: ByteArray, var pos: Int, val maxOutput: Long, sizeHint: Int) {
        // Neither the default size nor the hint may pass the limit of the caller. The hint is not trusted
        // either: DEFLATE cannot expand more than 1032 times, so a hint beyond that for this input is
        // ignored and cannot make a small file allocate a large array.
        var out = ByteArray(
            maxOf(sizeHint, INITIAL_OUTPUT).toLong()
                .coerceAtMost(minOf(maxOutput, MAX_ARRAY.toLong(), (input.size - pos).toLong() * MAX_EXPANSION))
                .toInt()
        )
        var outSize = 0
        private var bitBuffer = 0
        private var bitCount = 0

        /** Reads [n] bits, 0..16, least significant first. */
        fun bits(n: Int): Int {
            while (bitCount < n) {
                if (pos >= input.size) corrupt("deflate: the input ends inside a block")
                bitBuffer = bitBuffer or ((input[pos++].toInt() and 0xFF) shl bitCount)
                bitCount += 8
            }
            val value = bitBuffer and ((1 shl n) - 1)
            bitBuffer = bitBuffer ushr n
            bitCount -= n
            return value
        }

        private fun reserve(extra: Int) {
            val needed = outSize.toLong() + extra
            if (needed > maxOutput) corrupt("deflate: the output is longer than the limit of $maxOutput bytes")
            if (needed > MAX_ARRAY) corrupt("deflate: the output is longer than an array can hold")
            if (needed > out.size) {
                val grown = maxOf(needed, minOf(out.size.toLong() * 2, maxOutput, MAX_ARRAY.toLong()))
                out = out.copyOf(grown.toInt())
            }
        }

        fun stored() {
            // The rest of the current byte is not used; the bit buffer holds less than one byte here
            // only if nothing was read ahead, which bits() never does beyond the byte it needs.
            bitBuffer = 0
            bitCount = 0
            if (input.size - pos < 4) corrupt("deflate: the input ends inside a stored block header")
            val len = (input[pos].toInt() and 0xFF) or ((input[pos + 1].toInt() and 0xFF) shl 8)
            val nlen = (input[pos + 2].toInt() and 0xFF) or ((input[pos + 3].toInt() and 0xFF) shl 8)
            pos += 4
            if (len != (nlen.inv() and 0xFFFF)) corrupt("deflate: stored block length and its complement do not agree")
            if (input.size - pos < len) corrupt("deflate: the input ends inside a stored block")
            reserve(len)
            input.copyInto(out, outSize, pos, pos + len)
            outSize += len
            pos += len
        }

        private fun decode(h: Huffman): Int {
            var code = 0
            var first = 0
            var index = 0
            for (len in 1..MAX_BITS) {
                code = code or bits(1)
                val count = h.count[len]
                if (code - count < first) return h.symbol[index + (code - first)]
                index += count
                first += count
                first = first shl 1
                code = code shl 1
            }
            corrupt("deflate: a bit sequence that is no code")
        }

        fun codes(literals: Huffman, distances: Huffman) {
            while (true) {
                val symbol = decode(literals)
                when {
                    symbol < 256 -> {
                        reserve(1)
                        out[outSize++] = symbol.toByte()
                    }
                    symbol == 256 -> return
                    else -> {
                        val l = symbol - 257
                        if (l >= LENGTH_BASE.size) corrupt("deflate: length symbol $symbol is not defined")
                        val length = LENGTH_BASE[l] + bits(LENGTH_EXTRA[l])
                        val d = decode(distances)
                        if (d >= DISTANCE_BASE.size) corrupt("deflate: distance symbol $d is not defined")
                        val distance = DISTANCE_BASE[d] + bits(DISTANCE_EXTRA[d])
                        if (distance > outSize) corrupt("deflate: a distance of $distance reaches before the start of the output")
                        reserve(length)
                        // Byte by byte on purpose: source and target overlap when distance < length.
                        var from = outSize - distance
                        repeat(length) { out[outSize++] = out[from++] }
                    }
                }
            }
        }

        fun dynamic() {
            val nlen = bits(5) + 257
            val ndist = bits(5) + 1
            val ncode = bits(4) + 4
            if (nlen > MAX_LITERAL_CODES || ndist > MAX_DISTANCE_CODES) corrupt("deflate: too many length or distance codes")

            val lengths = IntArray(MAX_LITERAL_CODES + MAX_DISTANCE_CODES)
            for (i in 0 until ncode) lengths[CODE_LENGTH_ORDER[i]] = bits(3)
            val (lengthCode, lengthLeft) = huffman(lengths, 19)
            if (lengthLeft != 0 || lengthCode.count[0] == 19) corrupt("deflate: the code-length code is not complete")

            var index = 0
            val scratch = IntArray(nlen + ndist)
            while (index < nlen + ndist) {
                val symbol = decode(lengthCode)
                if (symbol < 16) {
                    scratch[index++] = symbol
                } else {
                    var previous = 0
                    val repeat = when (symbol) {
                        16 -> {
                            if (index == 0) corrupt("deflate: repeat of a code length with none before it")
                            previous = scratch[index - 1]
                            3 + bits(2)
                        }
                        17 -> 3 + bits(3)
                        else -> 11 + bits(7)
                    }
                    if (index + repeat > nlen + ndist) corrupt("deflate: more code lengths than announced")
                    repeat(repeat) { scratch[index++] = previous }
                }
            }
            if (scratch[256] == 0) corrupt("deflate: the block has no end-of-block code")

            val literalLengths = scratch.copyOfRange(0, nlen)
            val (literals, literalLeft) = huffman(literalLengths, nlen)
            // An incomplete set is allowed only when it is a single code of length one.
            if (literalLeft != 0 && nlen != literals.count[0] + literals.count[1]) corrupt("deflate: incomplete literal/length code")
            val distanceLengths = scratch.copyOfRange(nlen, nlen + ndist)
            val (distances, distanceLeft) = huffman(distanceLengths, ndist)
            if (distanceLeft != 0 && ndist != distances.count[0] + distances.count[1]) corrupt("deflate: incomplete distance code")

            codes(literals, distances)
        }
    }

    private const val MAX_BITS = 15
    private const val MAX_LITERAL_CODES = 286
    private const val MAX_DISTANCE_CODES = 30
    private const val INITIAL_OUTPUT = 1024
    private const val MAX_EXPANSION = 1032L

    /** The largest array every target can allocate. */
    internal const val MAX_ARRAY = Int.MAX_VALUE - 16

    private val LENGTH_BASE = intArrayOf(3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258)
    private val LENGTH_EXTRA = intArrayOf(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0)
    private val DISTANCE_BASE = intArrayOf(1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577)
    private val DISTANCE_EXTRA = intArrayOf(0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13)
    private val CODE_LENGTH_ORDER = intArrayOf(16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)

    private val FIXED_LITERALS: Huffman = huffman(IntArray(288) { if (it < 144) 8 else if (it < 256) 9 else if (it < 280) 7 else 8 }, 288).first
    private val FIXED_DISTANCES: Huffman = huffman(IntArray(30) { 5 }, 30).first
}
