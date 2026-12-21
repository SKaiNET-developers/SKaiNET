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

    /** The comparison that holds for `(y, x)` exactly when this one holds for `(x, y)`. */
    val mirrored: Comparison
        get() = when (this) {
            GREATER -> LESS
            GREATER_EQUAL -> LESS_EQUAL
            LESS -> GREATER
            LESS_EQUAL -> GREATER_EQUAL
            EQUAL -> EQUAL
            NOT_EQUAL -> NOT_EQUAL
        }
}

/** The logic operations of two operands. All three are symmetric. */
internal enum class Logic { AND, OR, XOR }

/**
 * How operands that broadcast to [out] are walked by a kernel that works on plain arrays: the
 * result is cut into [count] runs of [length] elements, and within a run each operand is either
 * [length] elements in a row ([step] 1) or one value ([step] 0).
 *
 * A run is the longest tail of dimensions over which no operand changes between the two. Equal
 * shapes are one run; a tensor against one value is one run; `[3, 1, 4]` against `[2, 1]` is six
 * runs of four. So the element loop of a kernel has no index arithmetic in it, whatever the
 * shapes.
 */
internal class BroadcastRuns(out: Shape, vararg sources: Shape) {
    /** Elements in a run. */
    val length: Int

    /** Number of runs; run `r` is the elements `r * length` until `(r + 1) * length` of the result. */
    val count: Int

    private val steps = IntArray(sources.size)
    private val starts: Array<IntArray?>

    init {
        val outDims = out.dimensions
        val rank = outDims.size
        val modes = IntArray(sources.size) { UNSET }
        var first = rank
        var dim = rank - 1
        while (dim >= 0) {
            if (outDims[dim] != 1) {
                var fits = true
                for (s in sources.indices) {
                    val wanted = if (extent(sources[s], rank, dim) == outDims[dim]) 1 else 0
                    if (modes[s] != UNSET && modes[s] != wanted) fits = false
                }
                if (!fits) break
                for (s in sources.indices) {
                    modes[s] = if (extent(sources[s], rank, dim) == outDims[dim]) 1 else 0
                }
            }
            first = dim
            dim--
        }
        var runLength = 1
        for (i in first until rank) runLength *= outDims[i]
        var runCount = 1
        for (i in 0 until first) runCount *= outDims[i]
        length = runLength
        count = if (runLength == 0) 0 else runCount
        for (s in sources.indices) steps[s] = if (modes[s] == 1) 1 else 0
        starts = arrayOfNulls(sources.size)
        if (count > 1) {
            for (s in sources.indices) starts[s] = runStarts(sources[s], outDims, first, count)
        }
    }

    /** 1 when operand [source] is [length] elements in a row within a run, 0 when it is one value. */
    fun step(source: Int): Int = steps[source]

    /** The row-major position in operand [source] of its first element of run [run]. */
    fun start(source: Int, run: Int): Int = starts[source]?.get(run) ?: 0

    private companion object {
        const val UNSET = -1

        /** The extent of [shape] in dimension [dim] of a rank of [rank], 1 in the dimensions it lacks. */
        fun extent(shape: Shape, rank: Int, dim: Int): Int {
            val lead = rank - shape.rank
            return if (dim < lead) 1 else shape.dimensions[dim - lead]
        }

        /** Where each run starts in an operand of [shape]; `null` when every run starts at 0. */
        fun runStarts(shape: Shape, outDims: IntArray, first: Int, count: Int): IntArray? {
            val rank = outDims.size
            val strides = IntArray(first)
            var stride = 1
            var moves = false
            for (i in rank - 1 downTo 0) {
                val e = extent(shape, rank, i)
                if (i < first && e != 1) {
                    strides[i] = stride
                    moves = true
                }
                stride *= e
            }
            if (!moves) return null
            val result = IntArray(count)
            val index = IntArray(first)
            var position = 0
            for (run in 0 until count) {
                result[run] = position
                var d = first - 1
                while (d >= 0) {
                    index[d]++
                    position += strides[d]
                    if (index[d] < outDims[d]) break
                    position -= strides[d] * index[d]
                    index[d] = 0
                    d--
                }
            }
            return result
        }
    }
}

/**
 * The scalar kernels behind the comparisons, the logic operations and `where` (#1705): loops
 * over plain arrays, with the choice of operation made once, outside the loop. Every platform
 * has them; a platform with wider instructions replaces some (see `DefaultCpuOpsJvm`).
 *
 * A `Bool` element is a byte, false when 0 and true otherwise. A kernel writes only 0 and 1.
 */
internal object BoolKernels {
    private const val ZERO: Byte = 0

    /** `out[oo + i] = a[ao + i] <comparison> b[bo + i]` for `i` in `0 until n`. */
    fun compareFloats(c: Comparison, a: FloatArray, ao: Int, b: FloatArray, bo: Int, out: ByteArray, oo: Int, n: Int) {
        when (c) {
            Comparison.GREATER -> for (i in 0 until n) out[oo + i] = if (a[ao + i] > b[bo + i]) 1 else 0
            Comparison.GREATER_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] >= b[bo + i]) 1 else 0
            Comparison.LESS -> for (i in 0 until n) out[oo + i] = if (a[ao + i] < b[bo + i]) 1 else 0
            Comparison.LESS_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] <= b[bo + i]) 1 else 0
            Comparison.EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] == b[bo + i]) 1 else 0
            Comparison.NOT_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] != b[bo + i]) 1 else 0
        }
    }

    /** `out[oo + i] = a[ao + i] <comparison> y` for `i` in `0 until n`. */
    fun compareFloatsWithValue(c: Comparison, a: FloatArray, ao: Int, y: Float, out: ByteArray, oo: Int, n: Int) {
        when (c) {
            Comparison.GREATER -> for (i in 0 until n) out[oo + i] = if (a[ao + i] > y) 1 else 0
            Comparison.GREATER_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] >= y) 1 else 0
            Comparison.LESS -> for (i in 0 until n) out[oo + i] = if (a[ao + i] < y) 1 else 0
            Comparison.LESS_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] <= y) 1 else 0
            Comparison.EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] == y) 1 else 0
            Comparison.NOT_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] != y) 1 else 0
        }
    }

    /** [compareFloats] for 32-bit integers. */
    fun compareInts(c: Comparison, a: IntArray, ao: Int, b: IntArray, bo: Int, out: ByteArray, oo: Int, n: Int) {
        when (c) {
            Comparison.GREATER -> for (i in 0 until n) out[oo + i] = if (a[ao + i] > b[bo + i]) 1 else 0
            Comparison.GREATER_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] >= b[bo + i]) 1 else 0
            Comparison.LESS -> for (i in 0 until n) out[oo + i] = if (a[ao + i] < b[bo + i]) 1 else 0
            Comparison.LESS_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] <= b[bo + i]) 1 else 0
            Comparison.EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] == b[bo + i]) 1 else 0
            Comparison.NOT_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] != b[bo + i]) 1 else 0
        }
    }

    /** [compareFloatsWithValue] for 32-bit integers. */
    fun compareIntsWithValue(c: Comparison, a: IntArray, ao: Int, y: Int, out: ByteArray, oo: Int, n: Int) {
        when (c) {
            Comparison.GREATER -> for (i in 0 until n) out[oo + i] = if (a[ao + i] > y) 1 else 0
            Comparison.GREATER_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] >= y) 1 else 0
            Comparison.LESS -> for (i in 0 until n) out[oo + i] = if (a[ao + i] < y) 1 else 0
            Comparison.LESS_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] <= y) 1 else 0
            Comparison.EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] == y) 1 else 0
            Comparison.NOT_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] != y) 1 else 0
        }
    }

    /** [compareFloats] for 64-bit integers. */
    fun compareLongs(c: Comparison, a: LongArray, ao: Int, b: LongArray, bo: Int, out: ByteArray, oo: Int, n: Int) {
        when (c) {
            Comparison.GREATER -> for (i in 0 until n) out[oo + i] = if (a[ao + i] > b[bo + i]) 1 else 0
            Comparison.GREATER_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] >= b[bo + i]) 1 else 0
            Comparison.LESS -> for (i in 0 until n) out[oo + i] = if (a[ao + i] < b[bo + i]) 1 else 0
            Comparison.LESS_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] <= b[bo + i]) 1 else 0
            Comparison.EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] == b[bo + i]) 1 else 0
            Comparison.NOT_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] != b[bo + i]) 1 else 0
        }
    }

    /** [compareFloatsWithValue] for 64-bit integers. */
    fun compareLongsWithValue(c: Comparison, a: LongArray, ao: Int, y: Long, out: ByteArray, oo: Int, n: Int) {
        when (c) {
            Comparison.GREATER -> for (i in 0 until n) out[oo + i] = if (a[ao + i] > y) 1 else 0
            Comparison.GREATER_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] >= y) 1 else 0
            Comparison.LESS -> for (i in 0 until n) out[oo + i] = if (a[ao + i] < y) 1 else 0
            Comparison.LESS_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] <= y) 1 else 0
            Comparison.EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] == y) 1 else 0
            Comparison.NOT_EQUAL -> for (i in 0 until n) out[oo + i] = if (a[ao + i] != y) 1 else 0
        }
    }

    /** 1 for a true element and 0 for a false one, without a branch: any byte but 0 is true. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun bit(element: Byte): Int = ((element.toInt() and 0xFF) + 0xFF) ushr 8

    /**
     * `out[oo + i] = a[ao + i] <op> b[bo + i]` for `i` in `0 until n`.
     *
     * On bits, not with `&&`: the operands of a mask are as good as random, and a loop that
     * branches on them is several times slower.
     */
    fun logic(op: Logic, a: ByteArray, ao: Int, b: ByteArray, bo: Int, out: ByteArray, oo: Int, n: Int) {
        when (op) {
            Logic.AND -> for (i in 0 until n) out[oo + i] = (bit(a[ao + i]) and bit(b[bo + i])).toByte()
            Logic.OR -> for (i in 0 until n) out[oo + i] = (bit(a[ao + i]) or bit(b[bo + i])).toByte()
            Logic.XOR -> for (i in 0 until n) out[oo + i] = (bit(a[ao + i]) xor bit(b[bo + i])).toByte()
        }
    }

    /** `out[oo + i] = a[ao + i] <op> y` for `i` in `0 until n`. */
    fun logicWithValue(op: Logic, a: ByteArray, ao: Int, y: Boolean, out: ByteArray, oo: Int, n: Int) {
        when (op) {
            Logic.AND -> if (y) copy(a, ao, out, oo, n) else out.fill(0, oo, oo + n)
            Logic.OR -> if (y) out.fill(1, oo, oo + n) else copy(a, ao, out, oo, n)
            Logic.XOR -> if (y) not(a, ao, out, oo, n) else copy(a, ao, out, oo, n)
        }
    }

    /** `out[oo + i] = !a[ao + i]` for `i` in `0 until n`. */
    fun not(a: ByteArray, ao: Int, out: ByteArray, oo: Int, n: Int) {
        for (i in 0 until n) out[oo + i] = (bit(a[ao + i]) xor 1).toByte()
    }

    /** Copies `n` elements, writing 1 for every true one whatever its byte was. */
    fun copy(a: ByteArray, ao: Int, out: ByteArray, oo: Int, n: Int) {
        for (i in 0 until n) out[oo + i] = bit(a[ao + i]).toByte()
    }

    /**
     * `out[oo + i] = if (condition[co + i]) a[ao + i * sa] else b[bo + i * sb]` for `i` in
     * `0 until n`. The steps [sa] and [sb] are 1 for `n` elements in a row and 0 for one value.
     */
    fun selectFloats(
        condition: ByteArray, co: Int,
        a: FloatArray, ao: Int, sa: Int,
        b: FloatArray, bo: Int, sb: Int,
        out: FloatArray, oo: Int, n: Int,
    ) {
        if (n <= 0) return
        if (sa == 1 && sb == 1) {
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) a[ao + i] else b[bo + i]
        } else if (sa == 1) {
            val y = b[bo]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) a[ao + i] else y
        } else if (sb == 1) {
            val x = a[ao]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) x else b[bo + i]
        } else {
            val x = a[ao]
            val y = b[bo]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) x else y
        }
    }

    /** [selectFloats] for 32-bit integers. */
    fun selectInts(
        condition: ByteArray, co: Int,
        a: IntArray, ao: Int, sa: Int,
        b: IntArray, bo: Int, sb: Int,
        out: IntArray, oo: Int, n: Int,
    ) {
        if (n <= 0) return
        if (sa == 1 && sb == 1) {
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) a[ao + i] else b[bo + i]
        } else if (sa == 1) {
            val y = b[bo]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) a[ao + i] else y
        } else if (sb == 1) {
            val x = a[ao]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) x else b[bo + i]
        } else {
            val x = a[ao]
            val y = b[bo]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) x else y
        }
    }

    /** [selectFloats] for 64-bit integers. */
    fun selectLongs(
        condition: ByteArray, co: Int,
        a: LongArray, ao: Int, sa: Int,
        b: LongArray, bo: Int, sb: Int,
        out: LongArray, oo: Int, n: Int,
    ) {
        if (n <= 0) return
        if (sa == 1 && sb == 1) {
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) a[ao + i] else b[bo + i]
        } else if (sa == 1) {
            val y = b[bo]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) a[ao + i] else y
        } else if (sb == 1) {
            val x = a[ao]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) x else b[bo + i]
        } else {
            val x = a[ao]
            val y = b[bo]
            for (i in 0 until n) out[oo + i] = if (condition[co + i] != ZERO) x else y
        }
    }
}

/**
 * For each element of a tensor of shape [out], in row-major order, the row-major position of
 * the element of a tensor of shape [source] that broadcasts to it. `null` when the two shapes
 * are equal, so the position is the index itself.
 *
 * As large as the result: for the element types without a kernel only.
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
