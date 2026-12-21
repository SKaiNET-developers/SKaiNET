package sk.ainet.exec.tensor.ops

/**
 * The index arithmetic of `gatherElements`, `gatherNd` and `topK` over plain arrays. Each
 * function turns indices into offsets into the row-major data of the input, or into positions
 * on one axis; the caller then moves the values with one loop per element type.
 */
internal object IndexKernels {

    /** The row-major stride of every axis of [dims]. */
    fun strides(dims: IntArray): IntArray {
        val strides = IntArray(dims.size)
        var stride = 1
        for (d in dims.size - 1 downTo 0) {
            strides[d] = stride
            stride *= dims[d]
        }
        return strides
    }

    /**
     * For every element of the indices of `gatherElements`, in row-major order, the offset of
     * the element of the input it names: the element's own position on every axis but [dim],
     * and [positions]`[i]` on [dim].
     */
    fun elementOffsets(inDims: IntArray, indexDims: IntArray, dim: Int, positions: LongArray): IntArray {
        val rank = inDims.size
        val stride = strides(inDims)
        val dimStride = stride[dim]
        val size = inDims[dim]
        val offsets = IntArray(positions.size)
        val counter = IntArray(rank)
        var base = 0 // the offset of the current element without its part on `dim`
        for (i in positions.indices) {
            val p = positions[i]
            if (p < 0 || p >= size) {
                throw IndexOutOfBoundsException("gatherElements: index $p at $i is outside 0 until $size")
            }
            offsets[i] = base + p.toInt() * dimStride
            var d = rank - 1
            while (d >= 0) {
                counter[d]++
                if (d != dim) base += stride[d]
                if (counter[d] < indexDims[d]) break
                if (d != dim) base -= stride[d] * indexDims[d]
                counter[d] = 0
                d--
            }
        }
        return offsets
    }

    /**
     * For every index row of `gatherNd`, the offset at which its element or slice starts.
     * [rows] holds the rows one after the other, [rowLength] positions each; the rows are split
     * evenly over the batches of the first [batchDims] axes of the input.
     */
    fun sliceStarts(inDims: IntArray, batchDims: Int, rowLength: Int, rows: LongArray, op: String = "gatherNd"): IntArray {
        val stride = strides(inDims)
        var batches = 1
        for (d in 0 until batchDims) batches *= inDims[d]
        val batchSize = if (batchDims == 0) 0 else stride[batchDims - 1]
        val count = rows.size / rowLength
        val rowsPerBatch = if (batches == 0) 0 else count / batches
        val starts = IntArray(count)
        for (r in 0 until count) {
            var start = if (batchDims == 0) 0 else (r / rowsPerBatch) * batchSize
            for (j in 0 until rowLength) {
                val p = rows[r * rowLength + j]
                val size = inDims[batchDims + j]
                if (p < 0 || p >= size) {
                    throw IndexOutOfBoundsException("$op: index $p at position $j of row $r is outside 0 until $size")
                }
                start += p.toInt() * stride[batchDims + j]
            }
            starts[r] = start
        }
        return starts
    }

    // --- scatterNd: one small function for every element type and way of combining, so that
    // each loop is compiled on its own. `mode` is the ordinal of a ScatterReduction. ---

    fun scatterFloats(out: FloatArray, starts: IntArray, inner: Int, upd: FloatArray, updOff: Int, mode: Int) {
        when (mode) {
            0 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                if (inner >= 16) upd.copyInto(out, to, from, from + inner)
                else for (i in 0 until inner) out[to + i] = upd[from + i]
            }
            1 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] += upd[from + i]
            }
            2 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] *= upd[from + i]
            }
            3 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] = maxOf(out[to + i], upd[from + i])
            }
            else -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] = minOf(out[to + i], upd[from + i])
            }
        }
    }

    fun scatterLongs(out: LongArray, starts: IntArray, inner: Int, upd: LongArray, updOff: Int, mode: Int) {
        when (mode) {
            0 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                if (inner >= 16) upd.copyInto(out, to, from, from + inner)
                else for (i in 0 until inner) out[to + i] = upd[from + i]
            }
            1 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] += upd[from + i]
            }
            2 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] *= upd[from + i]
            }
            3 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] = maxOf(out[to + i], upd[from + i])
            }
            else -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] = minOf(out[to + i], upd[from + i])
            }
        }
    }

    fun scatterInts(out: IntArray, starts: IntArray, inner: Int, upd: IntArray, updOff: Int, mode: Int) {
        when (mode) {
            0 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                if (inner >= 16) upd.copyInto(out, to, from, from + inner)
                else for (i in 0 until inner) out[to + i] = upd[from + i]
            }
            1 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] += upd[from + i]
            }
            2 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] *= upd[from + i]
            }
            3 -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] = maxOf(out[to + i], upd[from + i])
            }
            else -> for (r in starts.indices) {
                val to = starts[r]
                val from = updOff + r * inner
                for (i in 0 until inner) out[to + i] = minOf(out[to + i], upd[from + i])
            }
        }
    }

    // --- nonMaxSuppression ---

    /**
     * The boxes of one batch as corners `[yMin, xMin, yMax, xMax]`, four floats a box, with the
     * smaller coordinate first whichever way round the corners were given. [raw] holds four
     * floats a box from [from] on: two corners, or with [centers] a centre and a size.
     */
    fun corners(raw: FloatArray, from: Int, count: Int, centers: Boolean): FloatArray {
        val out = FloatArray(count * 4)
        for (i in 0 until count) {
            val a = raw[from + i * 4]
            val b = raw[from + i * 4 + 1]
            val c = raw[from + i * 4 + 2]
            val d = raw[from + i * 4 + 3]
            if (centers) {
                // [xCenter, yCenter, width, height]
                val halfW = c / 2
                val halfH = d / 2
                out[i * 4] = b - halfH
                out[i * 4 + 1] = a - halfW
                out[i * 4 + 2] = b + halfH
                out[i * 4 + 3] = a + halfW
            } else {
                out[i * 4] = minOf(a, c)
                out[i * 4 + 1] = minOf(b, d)
                out[i * 4 + 2] = maxOf(a, c)
                out[i * 4 + 3] = maxOf(b, d)
            }
        }
        return out
    }

    /**
     * The positions of the boxes with a score above [scoreThreshold], the best score first and
     * the lower position first between equal scores. The scores of the class are the [count]
     * floats of [scores] from [from] on. One sort of 64-bit keys, score in the upper half and
     * position in the lower: a primitive sort, without an object for every box.
     */
    fun byScore(scores: FloatArray, from: Int, count: Int, scoreThreshold: Float): IntArray {
        var n = 0
        val keys = LongArray(count)
        for (i in 0 until count) {
            val s = scores[from + i]
            if (s > scoreThreshold) {
                // The bits of a float order like the float once those of a negative one are
                // flipped; adding 0 makes -0.0 the same as 0.0.
                val bits = (s + 0f).toRawBits()
                val ordered = if (bits < 0) bits xor 0x7fffffff else bits
                keys[n++] = ((-ordered.toLong()) shl 32) or i.toLong()
            }
        }
        keys.sort(0, n)
        return IntArray(n) { (keys[it] and 0xffffffffL).toInt() }
    }

    /**
     * Greedy suppression of one class: of the boxes in [order], each is kept unless it overlaps
     * a box kept before it by more than [iouThreshold]. The positions of the kept boxes go to
     * [kept]; their number is returned, at most `kept.size`. [keptBoxes] is scratch space of
     * five floats for every box that can be kept: the corners and the area of the kept boxes
     * one after the other, so that the inner loop reads memory in order.
     */
    fun suppress(box: FloatArray, order: IntArray, iouThreshold: Float, kept: IntArray, keptBoxes: FloatArray): Int {
        var n = 0
        val limit = kept.size
        var c = 0
        while (c < order.size && n < limit) {
            val i = order[c++]
            val y1 = box[i * 4]
            val x1 = box[i * 4 + 1]
            val y2 = box[i * 4 + 2]
            val x2 = box[i * 4 + 3]
            val area = (y2 - y1) * (x2 - x1)
            var free = true
            if (area > 0f) {
                var o = 0
                val end = n * 5
                while (o < end) {
                    val bottom = minOf(y2, keptBoxes[o + 2])
                    val top = maxOf(y1, keptBoxes[o])
                    if (bottom > top) {
                        val right = minOf(x2, keptBoxes[o + 3])
                        val left = maxOf(x1, keptBoxes[o + 1])
                        if (right > left) {
                            val otherArea = keptBoxes[o + 4]
                            val intersection = (bottom - top) * (right - left)
                            val union = area + otherArea - intersection
                            if (otherArea > 0f && union > 0f && intersection / union > iouThreshold) {
                                free = false
                                break
                            }
                        }
                    }
                    o += 5
                }
            }
            if (free) {
                keptBoxes[n * 5] = y1
                keptBoxes[n * 5 + 1] = x1
                keptBoxes[n * 5 + 2] = y2
                keptBoxes[n * 5 + 3] = x2
                keptBoxes[n * 5 + 4] = area
                kept[n++] = i
            }
        }
        return n
    }

    /**
     * How two floats compare for `topK`: a positive number when [a] is the larger. `-0.0` and
     * `0.0` are equal, and NaN is larger than every number and equal to itself, so that the
     * order is total.
     */
    @Suppress("NOTHING_TO_INLINE")
    inline fun order(a: Float, b: Float): Int = when {
        a > b -> 1
        a < b -> -1
        a == b -> 0
        a != a -> if (b != b) 0 else 1
        else -> -1
    }

    /**
     * The [k] best of the positions `0 until n`, best first, into [kept]`[0 until k]`.
     * [better]`(i, j)` says that position `i` comes before position `j`; it has to be a strict
     * total order, which the caller gets by letting the lower position win between equal values.
     *
     * A heap of [k] positions with the worst of them on top takes one comparison for most of
     * the other `n - k` positions, so the cost is about `n + k log k` for a small [k].
     */
    inline fun selectTop(n: Int, k: Int, kept: IntArray, better: (Int, Int) -> Boolean) {
        if (k == 0) return
        for (i in 0 until k) kept[i] = i
        var node = k / 2 - 1
        while (node >= 0) {
            sink(kept, node, k, better)
            node--
        }
        for (i in k until n) {
            if (better(i, kept[0])) {
                kept[0] = i
                sink(kept, 0, k, better)
            }
        }
        // The worst goes to the end of what is left, again and again: the best ends up first.
        var size = k
        while (size > 1) {
            size--
            val worst = kept[0]
            kept[0] = kept[size]
            kept[size] = worst
            sink(kept, 0, size, better)
        }
    }

    /**
     * The positions of the [k] largest (or smallest) of the [n] floats `arr[base + i * step]`,
     * best first, into [kept]. Between equal values the lower position comes first.
     */
    fun topFloats(arr: FloatArray, base: Int, step: Int, n: Int, k: Int, kept: IntArray, largest: Boolean) {
        if (largest) {
            selectTop(n, k, kept) { i, j ->
                val order = order(arr[base + i * step], arr[base + j * step])
                if (order == 0) i < j else order > 0
            }
        } else {
            selectTop(n, k, kept) { i, j ->
                val order = order(arr[base + i * step], arr[base + j * step])
                if (order == 0) i < j else order < 0
            }
        }
    }

    /** [topFloats] for 64-bit integers, which are compared as integers. */
    fun topLongs(arr: LongArray, base: Int, step: Int, n: Int, k: Int, kept: IntArray, largest: Boolean) {
        if (largest) {
            selectTop(n, k, kept) { i, j ->
                val a = arr[base + i * step]
                val b = arr[base + j * step]
                if (a == b) i < j else a > b
            }
        } else {
            selectTop(n, k, kept) { i, j ->
                val a = arr[base + i * step]
                val b = arr[base + j * step]
                if (a == b) i < j else a < b
            }
        }
    }

    /** [topFloats] for 32-bit integers. */
    fun topInts(arr: IntArray, base: Int, step: Int, n: Int, k: Int, kept: IntArray, largest: Boolean) {
        if (largest) {
            selectTop(n, k, kept) { i, j ->
                val a = arr[base + i * step]
                val b = arr[base + j * step]
                if (a == b) i < j else a > b
            }
        } else {
            selectTop(n, k, kept) { i, j ->
                val a = arr[base + i * step]
                val b = arr[base + j * step]
                if (a == b) i < j else a < b
            }
        }
    }

    /** Moves the position at [start] down the heap of [size] until both its children are better. */
    inline fun sink(heap: IntArray, start: Int, size: Int, better: (Int, Int) -> Boolean) {
        var node = start
        val moving = heap[node]
        while (true) {
            var child = 2 * node + 1
            if (child >= size) break
            if (child + 1 < size && better(heap[child], heap[child + 1])) child++ // the worse child
            if (!better(moving, heap[child])) break
            heap[node] = heap[child]
            node = child
        }
        heap[node] = moving
    }
}
