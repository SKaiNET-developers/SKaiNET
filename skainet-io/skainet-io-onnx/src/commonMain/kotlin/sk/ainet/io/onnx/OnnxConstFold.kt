package sk.ainet.io.onnx

import onnx.TensorProto

/**
 * A small constant materialized at import time: int64 or float32 values with explicit dims.
 * A Bool constant holds its values as the integers 1 and 0 and says so with [isBool].
 * This is the working currency of [OnnxConstantFolder] — big enough for shape math, pad
 * vectors, split sizes and gather indices, deliberately not a general tensor.
 */
internal class OnnxConstTensor private constructor(
    val dims: List<Int>,
    val longs: LongArray?,
    val floats: FloatArray?,
    val isBool: Boolean = false,
) {
    val count: Int get() = longs?.size ?: floats!!.size
    val isInt: Boolean get() = longs != null

    fun longList(): List<Long> = longs?.toList() ?: floats!!.map { it.toLong() }
    fun intList(): List<Int> = longList().map { it.toSafeIntValue() }
    fun floatList(): List<Float> = floats?.toList() ?: longs!!.map { it.toFloat() }
    fun scalarLong(): Long? = if (count == 1) longList()[0] else null
    fun scalarFloat(): Float? = if (count == 1) floatList()[0] else null

    fun withDims(newDims: List<Int>): OnnxConstTensor = OnnxConstTensor(newDims, longs, floats, isBool)

    fun toProto(name: String): TensorProto = if (isBool) {
        TensorProto(
            name = name,
            dims = dims.map { it.toLong() },
            dataType = TensorProto.DataType.BOOL.value,
            int32Data = longs!!.map { if (it != 0L) 1 else 0 },
        )
    } else if (isInt) {
        TensorProto(
            name = name,
            dims = dims.map { it.toLong() },
            dataType = TensorProto.DataType.INT64.value,
            int64Data = longs!!.toList(),
        )
    } else {
        TensorProto(
            name = name,
            dims = dims.map { it.toLong() },
            dataType = TensorProto.DataType.FLOAT.value,
            floatData = floats!!.toList(),
        )
    }

    companion object {
        fun ofLongs(dims: List<Int>, values: LongArray): OnnxConstTensor =
            OnnxConstTensor(dims, values, null)

        fun ofFloats(dims: List<Int>, values: FloatArray): OnnxConstTensor =
            OnnxConstTensor(dims, null, values)

        /** A Bool constant: element i is true when [isTrue] says so. */
        fun ofBools(dims: List<Int>, count: Int, isTrue: (Int) -> Boolean): OnnxConstTensor =
            OnnxConstTensor(dims, LongArray(count) { if (isTrue(it)) 1L else 0L }, null, isBool = true)

        /** Decodes FLOAT, INT64, INT32 and BOOL tensors (typed fields or little-endian raw data). */
        fun fromProto(proto: TensorProto): OnnxConstTensor? {
            val dims = proto.dims.map { it.toSafeIntValue() }
            val count = dims.fold(1) { a, b -> a * b }
            val raw = proto.rawData.array
            return when (proto.dataType) {
                TensorProto.DataType.FLOAT.value -> when {
                    proto.floatData.isNotEmpty() -> ofFloats(dims, proto.floatData.toFloatArray())
                    raw.size == count * 4 -> ofFloats(dims, FloatArray(count) { Float.fromBits(raw.leInt(it * 4)) })
                    else -> null
                }
                TensorProto.DataType.INT64.value -> when {
                    proto.int64Data.isNotEmpty() -> ofLongs(dims, proto.int64Data.toLongArray())
                    raw.size == count * 8 -> ofLongs(dims, LongArray(count) { raw.leLong(it * 8) })
                    else -> null
                }
                TensorProto.DataType.INT32.value -> when {
                    proto.int32Data.isNotEmpty() -> ofLongs(dims, proto.int32Data.map { it.toLong() }.toLongArray())
                    raw.size == count * 4 -> ofLongs(dims, LongArray(count) { raw.leInt(it * 4).toLong() })
                    else -> null
                }
                TensorProto.DataType.BOOL.value -> when {
                    proto.int32Data.isNotEmpty() -> ofBools(dims, proto.int32Data.size) { proto.int32Data[it] != 0 }
                    raw.size == count -> ofBools(dims, count) { raw[it].toInt() != 0 }
                    else -> null
                }
                else -> null
            }
        }

        private fun ByteArray.leInt(offset: Int): Int =
            (this[offset].toInt() and 0xFF) or
                ((this[offset + 1].toInt() and 0xFF) shl 8) or
                ((this[offset + 2].toInt() and 0xFF) shl 16) or
                ((this[offset + 3].toInt() and 0xFF) shl 24)

        private fun ByteArray.leLong(offset: Int): Long {
            var v = 0L
            for (b in 7 downTo 0) v = (v shl 8) or (this[offset + b].toLong() and 0xFF)
            return v
        }

        private fun Long.toSafeIntValue(): Int = when {
            this > Int.MAX_VALUE -> Int.MAX_VALUE
            this < Int.MIN_VALUE -> Int.MIN_VALUE
            else -> toInt()
        }
    }
}

private fun Long.toSafeIntValue(): Int = when {
    this > Int.MAX_VALUE -> Int.MAX_VALUE
    this < Int.MIN_VALUE -> Int.MIN_VALUE
    else -> toInt()
}

/**
 * Import-time constant propagation. Seeded from the graph's initializers (and the caller's
 * pinned inputs); [tryFold] evaluates a node whose inputs are all known and records its
 * outputs, so whole shape-computation chains (Silero's STFT padding block: Constant →
 * ConstantOfShape → Concat → Reshape → Slice → Transpose → Reshape → Cast) disappear at
 * import. A node that cannot fold is simply left to the regular converter.
 */
internal class OnnxConstantFolder(
    initializers: Map<String, OnnxTensorView>,
    private val tensorInfo: Map<String, OnnxValueInfoView>,
    pinned: Map<String, OnnxConstTensor> = emptyMap(),
    /**
     * The shape the importer worked out for a value a node before this one produces, where
     * the model declares none: an exporter that writes no `value_info` (PyTorch) leaves every
     * `Shape` inside the graph to this.
     */
    private val inferredShape: (String) -> List<Int>? = { null },
) {
    private val values = mutableMapOf<String, OnnxConstTensor>()

    init {
        initializers.forEach { (name, view) ->
            OnnxConstTensor.fromProto(view.proto)?.let { values[name] = it }
        }
        values.putAll(pinned)
    }

    fun constant(name: String?): OnnxConstTensor? = name?.takeIf { it.isNotEmpty() }?.let { values[it] }

    fun isConstant(name: String): Boolean = name in values

    /** The static shape of [name]: declared by the model, or worked out by the importer. */
    fun shapeOf(name: String?): List<Int>? = name?.takeIf { it.isNotEmpty() }?.let {
        tensorInfo[it]?.shape ?: inferredShape(it)?.takeIf { dims -> dims.all { d -> d > 0 } }
    }

    /** Evaluates [node] if every needed input is constant; true = folded, outputs recorded. */
    fun tryFold(node: OnnxNodeView): Boolean {
        val result = evaluate(node) ?: return false
        node.outputs.firstOrNull()?.takeIf { it.isNotEmpty() }?.let { values[it] = result }
        return true
    }

    private fun evaluate(node: OnnxNodeView): OnnxConstTensor? {
        val ins = node.inputs.map { constant(it) }
        fun need(i: Int): OnnxConstTensor? = ins.getOrNull(i)
        return when (node.opType.uppercase()) {
            "CONSTANT" -> {
                node.attributes["value"]?.tensor?.let { OnnxConstTensor.fromProto(it) }
                    ?: node.attributes["value_int"]?.ints?.firstOrNull()
                        ?.let { OnnxConstTensor.ofLongs(emptyList(), longArrayOf(it)) }
                    ?: node.attributes["value_ints"]?.ints?.takeIf { it.isNotEmpty() }
                        ?.let { OnnxConstTensor.ofLongs(listOf(it.size), it.toLongArray()) }
                    ?: node.attributes["value_float"]?.floats?.firstOrNull()
                        ?.let { OnnxConstTensor.ofFloats(emptyList(), floatArrayOf(it)) }
                    ?: node.attributes["value_floats"]?.floats?.takeIf { it.isNotEmpty() }
                        ?.let { OnnxConstTensor.ofFloats(listOf(it.size), it.toFloatArray()) }
            }
            "SHAPE" -> {
                val dims = need(0)?.dims
                    ?: shapeOf(node.inputs.getOrNull(0))
                    ?: return null
                val start = node.attributes["start"]?.ints?.firstOrNull()?.toSafeIntValue() ?: 0
                val end = node.attributes["end"]?.ints?.firstOrNull()?.toSafeIntValue() ?: dims.size
                val s = (if (start < 0) start + dims.size else start).coerceIn(0, dims.size)
                val e = (if (end < 0) end + dims.size else end).coerceIn(s, dims.size)
                val slice = dims.subList(s, e)
                OnnxConstTensor.ofLongs(listOf(slice.size), slice.map { it.toLong() }.toLongArray())
            }
            "CONSTANTOFSHAPE" -> {
                val shape = need(0)?.intList() ?: return null
                val count = shape.fold(1) { a, b -> a * b }
                val fill = node.attributes["value"]?.tensor?.let { OnnxConstTensor.fromProto(it) }
                when {
                    fill == null -> OnnxConstTensor.ofFloats(shape, FloatArray(count))
                    fill.isInt -> OnnxConstTensor.ofLongs(shape, LongArray(count) { fill.longList()[0] })
                    else -> OnnxConstTensor.ofFloats(shape, FloatArray(count) { fill.floatList()[0] })
                }
            }
            "CAST" -> {
                val x = need(0) ?: return null
                when (node.attributes["to"]?.ints?.firstOrNull()?.toSafeIntValue()) {
                    TensorProto.DataType.FLOAT.value ->
                        OnnxConstTensor.ofFloats(x.dims, x.floatList().toFloatArray())
                    TensorProto.DataType.INT64.value, TensorProto.DataType.INT32.value ->
                        OnnxConstTensor.ofLongs(x.dims, x.longList().toLongArray())
                    // Any value other than zero is true, a fraction and NaN included.
                    TensorProto.DataType.BOOL.value ->
                        if (x.isInt) OnnxConstTensor.ofBools(x.dims, x.count) { x.longs!![it] != 0L }
                        else OnnxConstTensor.ofBools(x.dims, x.count) { x.floats!![it] != 0f }
                    else -> null
                }
            }
            "CONCAT" -> {
                if (ins.any { it == null } || ins.isEmpty()) return null
                val parts = ins.filterNotNull()
                val axis = node.attributes["axis"]?.ints?.firstOrNull()?.toSafeIntValue() ?: 0
                if (parts.any { it.dims.size != 1 } || (axis != 0 && axis != -1)) return null
                if (parts.all { it.isInt }) {
                    val all = parts.flatMap { it.longList() }
                    OnnxConstTensor.ofLongs(listOf(all.size), all.toLongArray())
                } else {
                    val all = parts.flatMap { it.floatList() }
                    OnnxConstTensor.ofFloats(listOf(all.size), all.toFloatArray())
                }
            }
            "RESHAPE" -> {
                val x = need(0) ?: return null
                val target = need(1)?.intList() ?: return null
                val resolved = resolveReshape(x.dims, target) ?: return null
                x.withDims(resolved)
            }
            "TRANSPOSE" -> {
                val x = need(0) ?: return null
                if (x.dims.size != 2) return null
                val perm = node.attributes["perm"]?.ints?.map { it.toSafeIntValue() } ?: listOf(1, 0)
                if (perm != listOf(1, 0)) return null
                val (r, c) = x.dims
                if (x.isInt) {
                    val src = x.longs!!
                    OnnxConstTensor.ofLongs(listOf(c, r), LongArray(src.size) { i -> src[(i % r) * c + (i / r)] })
                } else {
                    val src = x.floats!!
                    OnnxConstTensor.ofFloats(listOf(c, r), FloatArray(src.size) { i -> src[(i % r) * c + (i / r)] })
                }
            }
            "SLICE" -> {
                val x = need(0) ?: return null
                val starts = need(1)?.intList() ?: node.attributes["starts"]?.ints?.map { it.toSafeIntValue() } ?: return null
                val ends = need(2)?.intList() ?: node.attributes["ends"]?.ints?.map { it.toSafeIntValue() } ?: return null
                val axes = need(3)?.intList() ?: node.attributes["axes"]?.ints?.map { it.toSafeIntValue() }
                    ?: starts.indices.toList()
                val steps = need(4)?.intList() ?: node.attributes["steps"]?.ints?.map { it.toSafeIntValue() }
                    ?: List(starts.size) { 1 }
                foldSlice(x, starts, ends, axes, steps)
            }
            "UNSQUEEZE" -> {
                val x = need(0) ?: return null
                val axes = (need(1)?.intList() ?: node.attributes["axes"]?.ints?.map { it.toSafeIntValue() })
                    ?.sorted() ?: return null
                var dims = x.dims
                for (a in axes) {
                    val pos = if (a < 0) a + dims.size + 1 else a
                    if (pos !in 0..dims.size) return null
                    dims = dims.subList(0, pos) + listOf(1) + dims.subList(pos, dims.size)
                }
                x.withDims(dims)
            }
            "SQUEEZE" -> {
                val x = need(0) ?: return null
                val axes = need(1)?.intList() ?: node.attributes["axes"]?.ints?.map { it.toSafeIntValue() }
                val dims = if (axes == null) {
                    x.dims.filter { it != 1 }
                } else {
                    val norm = axes.map { if (it < 0) it + x.dims.size else it }.toSet()
                    if (norm.any { x.dims.getOrNull(it) != 1 }) return null
                    x.dims.filterIndexed { idx, _ -> idx !in norm }
                }
                x.withDims(dims)
            }
            "GATHER" -> {
                val x = need(0) ?: return null
                val idx = need(1) ?: return null
                val axis = node.attributes["axis"]?.ints?.firstOrNull()?.toSafeIntValue() ?: 0
                if (x.dims.size != 1 || axis != 0) return null
                val picked = idx.longList().map { raw ->
                    val i = (if (raw < 0) raw + x.count else raw).toSafeIntValue()
                    if (i !in 0 until x.count) return null
                    i
                }
                if (x.isInt) {
                    OnnxConstTensor.ofLongs(idx.dims, picked.map { x.longs!![it] }.toLongArray())
                } else {
                    OnnxConstTensor.ofFloats(idx.dims, picked.map { x.floats!![it] }.toFloatArray())
                }
            }
            "EQUAL" -> {
                val a = need(0) ?: return null
                val b = need(1) ?: return null
                if (!a.isInt || !b.isInt) return null // float equality must not round through Long
                val n = maxOf(a.count, b.count)
                if (a.count != n && a.count != 1) return null
                if (b.count != n && b.count != 1) return null
                val av = a.longList()
                val bv = b.longList()
                val dims = if (a.count >= b.count) a.dims else b.dims
                OnnxConstTensor.ofBools(dims, n) { i -> av[i % av.size] == bv[i % bv.size] }
            }
            "WHERE" -> {
                val cond = need(0) ?: return null
                val a = need(1) ?: return null
                val b = need(2) ?: return null
                if (cond.count != a.count || a.count != b.count || a.isInt != b.isInt) return null
                val mask = cond.longList()
                if (a.isInt) {
                    OnnxConstTensor.ofLongs(a.dims, LongArray(a.count) { i -> if (mask[i] != 0L) a.longs!![i] else b.longs!![i] })
                } else {
                    OnnxConstTensor.ofFloats(a.dims, FloatArray(a.count) { i -> if (mask[i] != 0L) a.floats!![i] else b.floats!![i] })
                }
            }
            "RANGE" -> {
                // start, start + delta, ... up to but not including limit; all three are single values.
                val start = need(0) ?: return null
                val limit = need(1) ?: return null
                val delta = need(2) ?: return null
                if (start.count != 1 || limit.count != 1 || delta.count != 1) return null
                if (start.isInt && limit.isInt && delta.isInt) {
                    val s = start.longs!![0]
                    val d = delta.longs!![0]
                    if (d == 0L) return null
                    val n = kotlin.math.ceil((limit.longs!![0] - s).toDouble() / d).coerceAtLeast(0.0)
                    if (n > MAX_RANGE_ELEMENTS) return null
                    OnnxConstTensor.ofLongs(listOf(n.toInt()), LongArray(n.toInt()) { s + it * d })
                } else {
                    val s = start.floatList()[0]
                    val d = delta.floatList()[0]
                    if (d == 0f) return null
                    val n = kotlin.math.ceil((limit.floatList()[0] - s).toDouble() / d).coerceAtLeast(0.0)
                    if (n.isNaN() || n > MAX_RANGE_ELEMENTS) return null
                    OnnxConstTensor.ofFloats(listOf(n.toInt()), FloatArray(n.toInt()) { s + it * d })
                }
            }
            "FLOOR", "CEIL", "ROUND" -> {
                val x = need(0) ?: return null
                val values = x.floats ?: return null
                val whole: (Float) -> Float = when (node.opType.uppercase()) {
                    "CEIL" -> { v -> kotlin.math.ceil(v) }
                    "ROUND" -> { v -> kotlin.math.round(v) } // a half to the even neighbour, as ONNX rounds
                    else -> { v -> kotlin.math.floor(v) }
                }
                OnnxConstTensor.ofFloats(x.dims, FloatArray(values.size) { whole(values[it]) })
            }
            "ADD", "SUB", "MUL", "DIV" -> {
                val a = need(0) ?: return null
                val b = need(1) ?: return null
                if (!a.isInt || !b.isInt) return null
                val n = maxOf(a.count, b.count)
                if ((a.count != n && a.count != 1) || (b.count != n && b.count != 1)) return null
                val av = a.longList()
                val bv = b.longList()
                val dims = if (a.count >= b.count) a.dims else b.dims
                val out = LongArray(n) { i ->
                    val x = av[i % av.size]
                    val y = bv[i % bv.size]
                    when (node.opType.uppercase()) {
                        "ADD" -> x + y
                        "SUB" -> x - y
                        "MUL" -> x * y
                        else -> if (y == 0L) return null else x / y
                    }
                }
                OnnxConstTensor.ofLongs(dims, out)
            }
            else -> null
        }
    }

    /** A Range longer than this is not computed at import. */
    private val MAX_RANGE_ELEMENTS = 16_000_000.0

    /** ONNX Reshape dim resolution: 0 copies the input dim (allowzero=0), one -1 is inferred. */
    private fun resolveReshape(inDims: List<Int>, target: List<Int>): List<Int>? {
        val total = inDims.fold(1) { a, b -> a * b }
        val out = target.mapIndexed { i, d -> if (d == 0) inDims.getOrNull(i) ?: return null else d }
        val minusOnes = out.count { it == -1 }
        if (minusOnes > 1) return null
        if (minusOnes == 1) {
            val known = out.filter { it != -1 }.fold(1) { a, b -> a * b }
            if (known == 0 || total % known != 0) return null
            return out.map { if (it == -1) total / known else it }
        }
        return if (out.fold(1) { a, b -> a * b } == total) out else null
    }

    /** General n-d slice over a materialized constant; steps of ±1 and beyond are all fine. */
    private fun foldSlice(
        x: OnnxConstTensor,
        starts: List<Int>,
        ends: List<Int>,
        axes: List<Int>,
        steps: List<Int>,
    ): OnnxConstTensor? {
        val rank = x.dims.size
        // Per-axis index sequences, default = identity.
        val indexSeqs = Array(rank) { d -> (0 until x.dims[d]).toList() }
        axes.forEachIndexed { i, axRaw ->
            val ax = if (axRaw < 0) axRaw + rank else axRaw
            if (ax !in 0 until rank) return null
            val dim = x.dims[ax]
            val step = steps.getOrNull(i) ?: 1
            if (step == 0) return null
            var s = starts[i].let { if (it < 0) it + dim else it }
            var e = ends[i].let { if (it < 0) it + dim else it }
            if (step > 0) {
                s = s.coerceIn(0, dim); e = e.coerceIn(0, dim)
                indexSeqs[ax] = (s until e step step).toList()
            } else {
                s = s.coerceIn(0, dim - 1); e = e.coerceAtLeast(-1)
                val seq = mutableListOf<Int>()
                var p = s
                while (p > e) { seq.add(p); p += step }
                indexSeqs[ax] = seq
            }
        }
        val outDims = indexSeqs.map { it.size }
        val outCount = outDims.fold(1) { a, b -> a * b }
        val inStrides = IntArray(rank)
        var acc = 1
        for (d in rank - 1 downTo 0) { inStrides[d] = acc; acc *= x.dims[d] }
        fun srcIndex(flat: Int): Int {
            var rem = flat
            var src = 0
            for (d in rank - 1 downTo 0) {
                val sz = outDims[d]
                val od = rem % sz
                rem /= sz
                src += indexSeqs[d][od] * inStrides[d]
            }
            return src
        }
        return if (x.isInt) {
            OnnxConstTensor.ofLongs(outDims, LongArray(outCount) { x.longs!![srcIndex(it)] })
        } else {
            OnnxConstTensor.ofFloats(outDims, FloatArray(outCount) { x.floats!![srcIndex(it)] })
        }
    }
}
