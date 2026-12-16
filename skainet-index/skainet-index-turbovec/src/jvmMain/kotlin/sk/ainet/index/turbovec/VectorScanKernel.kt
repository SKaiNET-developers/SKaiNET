package sk.ainet.index.turbovec

import jdk.incubator.vector.ByteVector
import jdk.incubator.vector.ShortVector
import jdk.incubator.vector.VectorOperators

/**
 * The scan with the JVM Vector API, 32 rows at a time, on blocked codes.
 *
 * For one byte group of a block the 32 code bytes are adjacent. Their high and low nibbles
 * select from the group's two 16-entry tables with a byte shuffle, the two results are added,
 * and the 32 bytes are accumulated. The integer sums are the ones the scalar kernel computes,
 * so the scores are bit-identical.
 *
 * Accumulation: the 32 byte sums are read as 16 unsigned 16-bit lanes. One accumulator adds
 * the lanes as they are (even byte + 256 * odd byte, wrapping), a second adds the odd bytes
 * alone; the even sums are the first minus 256 times the second. A byte sum is at most 254,
 * so the accumulators are emptied every [FLUSH] groups, before a 16-bit lane can overflow.
 *
 * This class links against `jdk.incubator.vector`: load it only through [JvmScanKernels].
 */
internal object VectorScanKernel : ScanKernel {
    private const val BLOCK = 32

    /** Groups between two flushes: `254 * 128` fits an unsigned 16-bit lane. */
    private const val FLUSH = 128

    private val BYTES = ByteVector.SPECIES_256
    private val SHORTS = ShortVector.SPECIES_256

    /** Added to a nibble in the upper 16 lanes, where a table's second copy is. */
    private val UPPER: ByteVector = ByteVector.fromArray(BYTES, ByteArray(BLOCK) { if (it < 16) 0 else 16 }, 0)
    private val NIBBLE: ByteVector = ByteVector.broadcast(BYTES, 15.toByte())

    /** Whether this CPU has vectors of at least 256 bits; with narrower ones the kernel does not pay. */
    fun isSupported(): Boolean = ByteVector.SPECIES_PREFERRED.length() >= BLOCK

    override val blocked: Boolean get() = true

    override fun scan(
        tables: QueryTables,
        bias: Float,
        codes: ByteArray,
        byteGroups: Int,
        rowScales: FloatArray,
        count: Int,
        allowed: LongArray?,
        top: TopK,
    ) {
        // A shuffle over 32 lanes selects from 32 bytes: each 16-entry table twice.
        val t = tables.tables
        val doubled = ByteArray(byteGroups * 64)
        for (g in 0 until byteGroups) {
            t.copyInto(doubled, g * 64, g * 32, g * 32 + 16)
            t.copyInto(doubled, g * 64 + 16, g * 32, g * 32 + 16)
            t.copyInto(doubled, g * 64 + 32, g * 32 + 16, g * 32 + 32)
            t.copyInto(doubled, g * 64 + 48, g * 32 + 16, g * 32 + 32)
        }
        val scale = tables.scale
        val sums = IntArray(BLOCK)
        val lanes = ShortArray(BLOCK / 2)
        val blocks = (count + BLOCK - 1) / BLOCK
        for (b in 0 until blocks) {
            val first = b * BLOCK
            // The 32 allowlist bits of this block.
            val bits = if (allowed == null) -1 else (allowed[b ushr 1] ushr ((b and 1) * BLOCK)).toInt()
            if (bits == 0) continue
            blockSums(doubled, codes, b * byteGroups * BLOCK, byteGroups, sums, lanes)
            val rows = minOf(BLOCK, count - first)
            for (lane in 0 until rows) {
                if ((bits ushr lane) and 1 == 0) continue
                val v = first + lane
                top.offer(Scan.score(sums[lane], scale, bias, rowScales[v]), v)
            }
        }
    }

    /** The 32 integer sums of the block whose codes start at [base]. */
    private fun blockSums(doubled: ByteArray, codes: ByteArray, base: Int, byteGroups: Int, sums: IntArray, lanes: ShortArray) {
        sums.fill(0)
        var g = 0
        while (g < byteGroups) {
            val end = minOf(byteGroups, g + FLUSH)
            var mixed = ShortVector.zero(SHORTS)
            var odd = ShortVector.zero(SHORTS)
            while (g < end) {
                val c = ByteVector.fromArray(BYTES, codes, base + g * BLOCK)
                val high = c.lanewise(VectorOperators.LSHR, 4L).and(NIBBLE).or(UPPER)
                val low = c.and(NIBBLE).or(UPPER)
                val s = high.selectFrom(ByteVector.fromArray(BYTES, doubled, g * 64))
                    .add(low.selectFrom(ByteVector.fromArray(BYTES, doubled, g * 64 + 32)))
                val pairs = s.reinterpretAsShorts()
                mixed = mixed.add(pairs)
                odd = odd.add(pairs.lanewise(VectorOperators.LSHR, 8L))
                g++
            }
            mixed.sub(odd.lanewise(VectorOperators.LSHL, 8L)).intoArray(lanes, 0)
            for (i in 0 until BLOCK / 2) sums[2 * i] += lanes[i].toInt() and 0xFFFF
            odd.intoArray(lanes, 0)
            for (i in 0 until BLOCK / 2) sums[2 * i + 1] += lanes[i].toInt() and 0xFFFF
        }
    }
}
