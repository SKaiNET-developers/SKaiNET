package sk.ainet.exec.tensor.ops

import sk.ainet.lang.tensor.DataTensor

import sk.ainet.lang.tensor.GradState
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType
import sk.ainet.lang.ops.Backend
import sk.ainet.lang.ops.TensorOp
import sk.ainet.backend.api.kernel.KernelDispatch
import sk.ainet.backend.api.kernel.KernelKey
import sk.ainet.backend.api.kernel.KernelPacks
import sk.ainet.backend.api.kernel.LayoutClass
import sk.ainet.backend.api.kernel.OperandKey
import sk.ainet.backend.api.kernel.reshapeContiguous
import sk.ainet.lang.memory.BlockOrder
import sk.ainet.lang.memory.Format
import sk.ainet.lang.memory.I8Absmax
import sk.ainet.lang.memory.Storage
import sk.ainet.lang.memory.TensorView
import sk.ainet.lang.tensor.data.packedBlockTensorData
import sk.ainet.lang.tensor.data.RowDequantSource
import sk.ainet.lang.tensor.data.TransposedWeightTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.FakeQuantMode
import sk.ainet.lang.tensor.ops.UpsampleMode
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.Bf16Codec
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Fp16Codec
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64
import sk.ainet.lang.types.Int8
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log10 as kmLog10
import kotlin.math.log2 as kmLog2
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.reflect.KClass

/**
 * Below this many multiply-adds a scaled-dot-product-attention call runs on the caller's thread
 * regardless of the context's schedule: a coroutine region costs more than it saves (SKEEP-005).
 * 8 heads × 64 keys × 128 dims × 2 ≈ 131k is well under it; a 512-token prefill chunk is far over.
 */
internal const val SDPA_PARALLEL_MIN_WORK: Long = 1L shl 20

@Backend(id = "cpu", displayName = "CPU")
public open class DefaultCpuOpsBase(
    protected val dataFactory: TensorDataFactory,
    /** How this ops instance maps independent work onto cores (SKEEP-005); [Schedule.Sequential] by default. */
    final override val schedule: sk.ainet.context.schedule.Schedule,
) : TensorOps, sk.ainet.context.schedule.ScheduledOps, sk.ainet.lang.tensor.ops.FusedNormOps,
    sk.ainet.lang.tensor.ops.ResidentTensorOps {
    public constructor(dataFactory: TensorDataFactory) : this(dataFactory, sk.ainet.context.schedule.Schedule.Sequential)

    /**
     * The same ops family under [schedule] (SKEEP-005 phase 2). Subclasses that add kernels
     * override this to rebuild their own class so nothing is lost on the way.
     */
    override fun withSchedule(schedule: sk.ainet.context.schedule.Schedule): TensorOps =
        if (schedule === this.schedule) this else DefaultCpuOps(dataFactory, schedule)


    protected fun <T : DType, V> gradStateFrom(vararg tensors: Tensor<T, V>): GradState<T, V> {
        val requires = tensors.any { it.requiresGrad }
        return GradState(requiresGrad = requires)
    }

    protected fun <T : DType, V> newTensor(
        data: sk.ainet.lang.tensor.data.TensorData<T, V>,
        dtype: kotlin.reflect.KClass<T>,
        vararg inputs: Tensor<T, V>
    ): Tensor<T, V> = DataTensor(data, dtype, gradStateFrom(*inputs))

    private fun rowMajorStrides(shape: Shape): IntArray {
        val strides = IntArray(shape.rank)
        var stride = 1
        for (i in shape.rank - 1 downTo 0) {
            strides[i] = stride
            stride *= shape[i]
        }
        return strides
    }

    private fun flatIndexToIndices(flatIndex: Int, strides: IntArray): IntArray {
        val indices = IntArray(strides.size)
        var remaining = flatIndex
        for (i in strides.indices) {
            indices[i] = remaining / strides[i]
            remaining %= strides[i]
        }
        return indices
    }

    /** The values of [tensor] as floats, in row-major order, in a new array. */
    private fun <T : DType, V> copyTensorValuesAsFloatArray(tensor: Tensor<T, V>): FloatArray {
        val data = tensor.data
        val count = tensor.shape.volume
        // A Bool element is not a Number: true reads as 1, false as 0.
        if (tensor.dtype == Bool::class) return data.copyToFloatArray()
        val floats = heapFloatWindow(data)
        if (floats != null) return floats.arr.copyOfRange(floats.off, floats.off + count)
        val ints = heapIntWindow(data)
        if (ints != null) return FloatArray(count) { ints.arr[ints.off + it].toFloat() }
        // A 64-bit integer beyond 2^24 is rounded to the nearest float.
        val longs = heapLongWindow(data)
        if (longs != null) return FloatArray(count) { longs.arr[longs.off + it].toFloat() }
        val strides = rowMajorStrides(tensor.shape)
        return FloatArray(count) { flatIndex ->
            val indices = flatIndexToIndices(flatIndex, strides)
            (data.get(*indices) as Number).toFloat()
        }
    }

    /** A `LongArray` and the index of element 0 in it. */
    internal class LongWindow(val arr: LongArray, val off: Int)

    /**
     * The heap `LongArray` behind dense, gap-free Int64 data and the index of its element 0, or
     * `null`. Asked of the view, as [heapIntWindow] is.
     */
    internal fun heapLongWindow(data: TensorData<*, *>): LongWindow? {
        if (data.heapFloats != null) return null
        val view = data.view ?: return null
        if (!view.format.isDense || !view.isContiguous) return null
        val heap = view.storage as? Storage.Heap ?: return null
        val longs = heap.longs ?: return null
        return LongWindow(longs, heap.arrayOffset + view.layout.offsetElements.toInt())
    }

    /**
     * The values of [tensor] as 64-bit integers, in row-major order, in a new array. An integer
     * is taken exactly and `true` is 1. A float loses its fraction (toward zero); one outside
     * the range of a 64-bit integer becomes the nearest end of that range, and NaN becomes 0.
     */
    private fun copyTensorValuesAsLongArray(tensor: Tensor<*, *>): LongArray {
        val data = tensor.data
        val count = tensor.shape.volume
        if (tensor.dtype == Bool::class) return data.copyToFloatArray().let { bits -> LongArray(count) { bits[it].toLong() } }
        val longs = heapLongWindow(data)
        if (longs != null) return longs.arr.copyOfRange(longs.off, longs.off + count)
        val ints = heapIntWindow(data)
        if (ints != null) return LongArray(count) { ints.arr[ints.off + it].toLong() }
        val floats = heapFloatWindow(data)
        if (floats != null) return LongArray(count) { floats.arr[floats.off + it].toLong() }
        val strides = rowMajorStrides(tensor.shape)
        return LongArray(count) { flatIndex ->
            val indices = flatIndexToIndices(flatIndex, strides)
            (data.get(*indices) as Number).toLong()
        }
    }

    /**
     * The values of [tensor] as ints, in row-major order, in a new array. Floats are truncated.
     *
     * Also how `gather` and `indexSelect` read their indices: the element accessor takes one
     * coordinate per dimension, so a flat `data[i]` throws for indices of rank 2 and more.
     */
    private fun copyTensorValuesAsIntArray(tensor: Tensor<*, *>): IntArray {
        val data = tensor.data
        val count = tensor.shape.volume
        if (tensor.dtype == Bool::class) return data.copyToFloatArray().let { bits -> IntArray(count) { bits[it].toInt() } }
        val ints = heapIntWindow(data)
        if (ints != null) return ints.arr.copyOfRange(ints.off, ints.off + count)
        // A 64-bit integer outside the range of an Int keeps its low 32 bits, as a cast in C does.
        val longs = heapLongWindow(data)
        if (longs != null) return IntArray(count) { longs.arr[longs.off + it].toInt() }
        val floats = heapFloatWindow(data)
        if (floats != null) return IntArray(count) { floats.arr[floats.off + it].toInt() }
        val strides = rowMajorStrides(tensor.shape)
        return IntArray(count) { flatIndex ->
            val indices = flatIndexToIndices(flatIndex, strides)
            (data.get(*indices) as Number).toInt()
        }
    }

    protected fun broadcastShapes(a: Shape, b: Shape): Shape {
        val ad = a.dimensions
        val bd = b.dimensions
        val maxRank = maxOf(ad.size, bd.size)
        val out = IntArray(maxRank)
        var ai = ad.size - 1
        var bi = bd.size - 1
        for (oi in maxRank - 1 downTo 0) {
            val asz = if (ai >= 0) ad[ai] else 1
            val bsz = if (bi >= 0) bd[bi] else 1
            if (asz != bsz && asz != 1 && bsz != 1) {
                throw IllegalArgumentException("Shapes ${a.dimensions.contentToString()} and ${b.dimensions.contentToString()} cannot be broadcasted")
            }
            // Not the larger of the two: 0 against 1 is 0, a tensor without elements.
            out[oi] = if (asz == 1) bsz else asz
            ai--; bi--
        }
        return Shape(out)
    }

    protected fun mapIndex(idx: IntArray, inShape: Shape): IntArray {
        // Map output index to input index with broadcasting: if input dim == 1, use 0 for that dim.
        val inDims = inShape.dimensions
        val outRank = idx.size
        val inRank = inDims.size
        val mapped = IntArray(inRank)
        var ir = inRank - 1
        var or = outRank - 1
        while (ir >= 0) {
            val inDim = inDims[ir]
            val outIndex = if (or >= 0) idx[or] else 0
            mapped[ir] = if (inDim == 1) 0 else outIndex
            ir--; or--
        }
        return mapped
    }

    protected fun <T : DType, V> requireSameDType(a: Tensor<T, V>, b: Tensor<T, V>) {
        require(a.dtype == b.dtype) { "the operands differ in element type, ${a.dtype.simpleName} and ${b.dtype.simpleName}" }
    }

    protected fun <T : DType, V> elementwise(
        a: Tensor<T, V>,
        b: Tensor<T, V>,
        op: (av: V, bv: V, dtype: kotlin.reflect.KClass<T>) -> V
    ): Tensor<T, V> {
        requireSameDType(a, b)
        val outShape = broadcastShapes(a.shape, b.shape)
        val outData = dataFactory.init<T, V>(outShape, a.dtype) { outIdx ->
            val ai = mapIndex(outIdx, a.shape)
            val bi = mapIndex(outIdx, b.shape)
            val av = a.data.get(*ai)
            val bv = b.data.get(*bi)
            op(av, bv, a.dtype)
        }
        return newTensor(outData, a.dtype, a, b)
    }

    // ---- FP32 primitive fast paths (#949) --------------------------------
    //
    // The generic paths in this class pay, per element: IntArray allocations
    // for broadcast index mapping, a vararg-spread boxed `data.get`, a KClass
    // `when (dtype)` comparison, and a boxed lambda round-trip. On ART that
    // overhead dominates LLM decode (#949: 83% of e2e decode on a Pixel 8a
    // was non-matmul overhead, most of it these mechanics). The helpers below
    // give the hot ops a flat primitive loop over the dense FloatArray buffer;
    // every caller falls back to the generic path for other dtypes/layouts.
    // `inline` is load-bearing: a non-inlined `(Float, Float) -> Float` lambda
    // would box through `Function2` and reintroduce the very churn removed.

    /**
     * A dense FP32 tensor as one whole array from index 0: its own array when the view covers it
     * exactly, one copy of its window otherwise (a slab-backed activation, #1145/#1146). The copy
     * still beats the boxed generic path by orders of magnitude (#949); the zero-copy path for the
     * hot trio is [floatWindowOf].
     */
    private fun <T : DType, V> floatBufferOf(t: Tensor<T, V>): FloatArray? {
        val win = heapFloatWindow(t.data) ?: return null
        val n = t.shape.volume
        return if (win.off == 0 && win.arr.size == n) win.arr else win.arr.copyOfRange(win.off, win.off + n)
    }

    /** Zero-copy dense-FP32 window: the backing array plus the base offset of element 0 (#1146). */
    protected class FloatWindow(@kotlin.jvm.JvmField public val arr: FloatArray, @kotlin.jvm.JvmField public val off: Int)

    private fun <T : DType, V> floatWindowOf(t: Tensor<T, V>): FloatWindow? = heapFloatWindow(t.data)

    /**
     * The floats behind [data] when it is dense FP32, gap-free and on the heap; `null` otherwise.
     * Read off what the data says about itself — [TensorData.heapFloats], or the format, layout
     * and storage of its view — not off its class (SKEEP-003, #1507), so any data that describes
     * itself this way gets the fast paths: an array, a slab window, a contiguous slice.
     */
    protected fun heapFloatWindow(data: TensorData<*, *>): FloatWindow? {
        // The data's own two-read answer first: building a view per call costs more than a small
        // op's arithmetic. It is the same answer the view gives. Kept this small on purpose, with
        // the view path in its own function, so the JIT inlines it into the op loops.
        val floats = data.heapFloats
        return if (floats != null) FloatWindow(floats, data.heapFloatsOffset) else heapFloatWindowOfView(data)
    }

    /**
     * The whole array of dense FP32 heap data — element 0 at index 0, as long as the tensor — or
     * `null`. For kernels that take an array without an offset (the conv kernels, Accelerate).
     * Also `null` for a tensor without elements: such a kernel is handed the address of element
     * 0, which an empty array does not have, and there is nothing for it to compute.
     */
    protected fun floatsFromZero(data: TensorData<*, *>): FloatArray? {
        val floats = data.heapFloats ?: return null
        if (floats.isEmpty()) return null
        return if (data.heapFloatsOffset == 0 && floats.size == data.shape.volume) floats else null
    }

    internal class IntWindow(val arr: IntArray, val off: Int)

    /**
     * The heap `IntArray` behind dense, gap-free data and the index of its element 0, or `null`.
     * Asked of the view: no per-element op reads ints, so one view per call is cheap enough here.
     */
    internal fun heapIntWindow(data: TensorData<*, *>): IntWindow? {
        if (data.heapFloats != null) return null
        val view = data.view ?: return null
        // Dense only: a packed encoding keeps something else than the elements in its array.
        if (!view.format.isDense || !view.isContiguous) return null
        val heap = view.storage as? Storage.Heap ?: return null
        val ints = heap.ints ?: return null
        return IntWindow(ints, heap.arrayOffset + view.layout.offsetElements.toInt())
    }

    private fun heapFloatWindowOfView(data: TensorData<*, *>): FloatWindow? {
        val view = data.view ?: return null
        if (view.format != DENSE_FP32 || !view.isContiguous) return null
        val heap = view.storage as? Storage.Heap ?: return offHeapFloatWindow(view)
        val floats = heap.floats ?: return null
        return FloatWindow(floats, heap.arrayOffset + view.layout.offsetElements.toInt())
    }

    /**
     * Heap floats for a dense FP32, gap-free [view] whose storage is not on the heap, when the
     * tier keeps a heap copy of such storage (the browser tier's mirror of sidecar memory); `null`
     * here. The offset is the view's element offset into that copy.
     */
    protected open fun offHeapFloatWindow(view: TensorView): FloatWindow? = null

    /**
     * [data]'s view for a kernel that reads operands on the heap: the view itself when it is over
     * heap storage or the data has no heap floats, else a view over the data's [TensorData.heapFloats].
     * Only data whose heap floats are a copy of off-heap bytes takes the second branch.
     */
    private fun heapPreferredView(data: TensorData<*, *>): TensorView? {
        val view = data.view ?: return null
        if (view.storage is Storage.Heap) return view
        val floats = data.heapFloats ?: return view
        if (data.heapFloatsOffset != 0 || floats.size != data.shape.volume) return view
        return TensorView.dense(Storage.Heap.wrap(floats), data.shape, FP32)
    }

    /**
     * The scope the factory is placing outputs in, or `Ambient` — passed to kernel dispatch so
     * adapter allocations (requantized activations, prepacked weights) land in the slab too (#1146).
     */
    protected fun dispatchScope(): sk.ainet.lang.memory.Scope =
        (dataFactory as? sk.ainet.lang.tensor.data.ScopedTensorDataFactory)?.currentScope
            ?: sk.ainet.lang.memory.Scope.Ambient

    /**
     * A freshly computed dense-FP32 result, adopted through the factory — the single funnel a
     * scope-aware factory (#1146) intercepts to place op outputs in the active scope. [buf] is
     * ops-owned and never touched again; the default factory adopts it zero-copy.
     */
    protected fun <T : DType, V> floatResult(
        shape: Shape,
        dtype: kotlin.reflect.KClass<T>,
        buf: FloatArray,
        vararg inputs: Tensor<T, V>,
    ): Tensor<T, V> {
        @Suppress("UNCHECKED_CAST")
        val outData = dataFactory.adoptFloatArray<T, Float>(shape, dtype, buf)
            as sk.ainet.lang.tensor.data.TensorData<T, V>
        return newTensor(outData, dtype, *inputs)
    }

    // ---- Resident tensors (SKEEP-015) ----

    /** A resident tensor of this backend is a heap array outside every scope; the collector frees it. */
    override val residentDomain: sk.ainet.lang.tensor.storage.MemoryDomain
        get() = sk.ainet.lang.tensor.storage.MemoryDomain.HOST_HEAP

    /** Common code cannot ask the platform for the free heap; the JVM ops answer. */
    override fun residentBytesAvailable(): Long? = null

    /**
     * Zeros in an array of its own, not in the slab of the step scope the data factory may draw
     * from, so `ForwardScope.reset()` leaves it alone.
     */
    override fun <T : DType, V> allocateResident(shape: Shape, dtype: KClass<T>): Tensor<T, V> {
        require(dtype == FP32::class) { "allocateResident: FP32 only, got ${dtype.simpleName}" }
        @Suppress("UNCHECKED_CAST")
        val data = sk.ainet.lang.tensor.data.DenseFloatArrayTensorData<T>(shape, FloatArray(shape.volume))
            as TensorData<T, V>
        return DataTensor(data, dtype, GradState(requiresGrad = false))
    }

    /** Block copies into the array of [target]; returns [target] itself. */
    override fun <T : DType, V> writeSlice(target: Tensor<T, V>, update: Tensor<T, V>, dim: Int, start: Int): Tensor<T, V> {
        val rank = target.shape.rank
        val axis = if (dim < 0) rank + dim else dim
        require(axis in 0 until rank) { "writeSlice dim $dim out of bounds for rank $rank" }
        require(update.shape.rank == rank) { "writeSlice: update has rank ${update.shape.rank}, target has rank $rank" }
        val targetDims = target.shape.dimensions
        val updateDims = update.shape.dimensions
        for (i in 0 until rank) {
            require(i == axis || targetDims[i] == updateDims[i]) {
                "writeSlice: update ${update.shape} does not fit target ${target.shape} outside dim $axis"
            }
        }
        require(start >= 0 && start + updateDims[axis] <= targetDims[axis]) {
            "writeSlice: start=$start length=${updateDims[axis]} exceeds dim size ${targetDims[axis]}"
        }
        // Asked of the data, not of its class (SKEEP-003): heap floats that no step scope owns.
        val dst = heapFloatWindow(target.data)
        require(dst != null && target.data.view?.storage?.scope != sk.ainet.lang.memory.ScopeKind.FORWARD) {
            "writeSlice: target is not a resident tensor of this backend"
        }
        val src = heapFloatWindow(update.data) ?: FloatWindow(update.data.copyToFloatArray(), 0)
        var inner = 1
        for (i in axis + 1 until rank) inner *= targetDims[i]
        var outer = 1
        for (i in 0 until axis) outer *= targetDims[i]
        val srcRun = updateDims[axis] * inner
        val dstRun = targetDims[axis] * inner
        if (srcRun > 0) {
            for (o in 0 until outer) {
                src.arr.copyInto(dst.arr, dst.off + o * dstRun + start * inner, src.off + o * srcRun, src.off + (o + 1) * srcRun)
            }
        }
        return target
    }

    /** Every operation of this backend has run when it returns: nothing to do. */
    override fun evaluate(tensors: List<Tensor<*, *>>) {}

    /** The collector frees the array once nothing refers to the tensor. */
    override fun release(tensor: Tensor<*, *>) {}

    /** From this many floats on, one `copyInto` beats the loop that moves them one by one. */
    private val BLOCK_COPY_FROM = 16

    private inline fun <T : DType, V> floatUnaryFast(
        t: Tensor<T, V>,
        op: (Float) -> Float,
    ): Tensor<T, V>? {
        val src = floatWindowOf(t) ?: return null
        val n = t.shape.volume
        val sa = src.arr
        val so = src.off
        val out = FloatArray(n)
        for (i in 0 until n) out[i] = op(sa[so + i])
        return floatResult(t.shape, t.dtype, out, t)
    }

    /** [op] on every element of a dense Int64 tensor, over its `LongArray`; `null` for any other tensor. */
    private inline fun <T : DType, V> longUnaryFast(
        t: Tensor<T, V>,
        op: (Long) -> Long,
    ): Tensor<T, V>? {
        val src = int64Window(t) ?: return null
        val n = t.shape.volume
        val sa = src.arr
        val so = src.off
        val out = LongArray(n)
        for (i in 0 until n) out[i] = op(sa[so + i])
        return longResult(t.shape, t.dtype, out, t)
    }

    private inline fun <T : DType, V> floatBinaryFast(
        a: Tensor<T, V>,
        b: Tensor<T, V>,
        op: (Float, Float) -> Float,
    ): Tensor<T, V>? {
        if (a.dtype != b.dtype) return null
        val aw = floatWindowOf(a) ?: return null
        val bw = floatWindowOf(b) ?: return null
        val ab = aw.arr
        val ao = aw.off
        val bb = bw.arr
        val bo = bw.off
        val outShape = try {
            broadcastShapes(a.shape, b.shape)
        } catch (e: IllegalArgumentException) {
            return null
        }
        val n = outShape.volume
        if (a.shape == b.shape) {
            val out = FloatArray(n)
            for (i in 0 until n) out[i] = op(ab[ao + i], bb[bo + i])
            return floatResult(outShape, a.dtype, out, a, b)
        }
        if (a.shape.volume == 1) {
            val av = ab[ao]
            val out = FloatArray(n)
            for (i in 0 until n) out[i] = op(av, bb[bo + i])
            return floatResult(outShape, a.dtype, out, a, b)
        }
        if (b.shape.volume == 1) {
            val bv = bb[bo]
            val out = FloatArray(n)
            for (i in 0 until n) out[i] = op(ab[ao + i], bv)
            return floatResult(outShape, a.dtype, out, a, b)
        }
        // Last-dim ("bias") broadcast, mirroring DefaultCpuOpsJvm.vectorFloatBinary.
        val outLast = outShape.dimensions.lastOrNull() ?: return null
        if (outLast <= 0) return null
        val groups = n / outLast
        val bIsBias = b.shape.rank >= 1 && b.shape[b.shape.rank - 1] == outLast &&
            b.shape.dimensions.dropLast(1).all { it == 1 }
        val aIsBias = a.shape.rank >= 1 && a.shape[a.shape.rank - 1] == outLast &&
            a.shape.dimensions.dropLast(1).all { it == 1 }
        if (bIsBias && a.shape.volume == n) {
            val out = FloatArray(n)
            for (g in 0 until groups) {
                val off = g * outLast
                for (i in 0 until outLast) out[off + i] = op(ab[ao + off + i], bb[bo + i])
            }
            return floatResult(outShape, a.dtype, out, a, b)
        }
        if (aIsBias && b.shape.volume == n) {
            val out = FloatArray(n)
            for (g in 0 until groups) {
                val off = g * outLast
                for (i in 0 until outLast) out[off + i] = op(ab[ao + i], bb[bo + off + i])
            }
            return floatResult(outShape, a.dtype, out, a, b)
        }
        // Any other broadcast (#1639): a `[..., s, 1]` against `[..., s, s]`, a dimension of 1 in
        // the middle, both operands broadcasting. One pass over the output with a source offset per
        // operand, kept by an odometer over all dimensions but the last; a dimension an operand
        // broadcasts over does not move its offset.
        val rank = outShape.rank
        val outDims = outShape.dimensions
        val aStride = broadcastStrides(a.shape.dimensions, outDims)
        val bStride = broadcastStrides(b.shape.dimensions, outDims)
        val aStep = aStride[rank - 1]
        val bStep = bStride[rank - 1]
        val out = FloatArray(n)
        val index = IntArray(rank)
        var aOff = ao
        var bOff = bo
        var o = 0
        while (o < n) {
            for (i in 0 until outLast) out[o + i] = op(ab[aOff + i * aStep], bb[bOff + i * bStep])
            o += outLast
            var d = rank - 2
            while (d >= 0) {
                index[d]++
                aOff += aStride[d]
                bOff += bStride[d]
                if (index[d] < outDims[d]) break
                aOff -= aStride[d] * outDims[d]
                bOff -= bStride[d] * outDims[d]
                index[d] = 0
                d--
            }
        }
        return floatResult(outShape, a.dtype, out, a, b)
    }

    /** An Int64 tensor of [shape] over [buf], which becomes its storage. */
    protected fun <T : DType, V> longResult(
        shape: Shape,
        dtype: KClass<T>,
        buf: LongArray,
        vararg inputs: Tensor<T, V>,
    ): Tensor<T, V> {
        @Suppress("UNCHECKED_CAST")
        val outData = dataFactory.wrapLongArray<T, Long>(shape, dtype, buf) as TensorData<T, V>
        return newTensor(outData, dtype, *inputs)
    }
    /** An Int32 tensor of [shape] over [buf], which becomes its storage. */
    protected fun <T : DType, V> intResult(
        shape: Shape,
        dtype: KClass<T>,
        buf: IntArray,
        vararg inputs: Tensor<T, V>,
    ): Tensor<T, V> {
        @Suppress("UNCHECKED_CAST")
        val outData = dataFactory.wrapIntArray<T, Int>(shape, dtype, buf) as TensorData<T, V>
        return newTensor(outData, dtype, *inputs)
    }

    /**
     * [op] on two Int64 tensors, element by element over their `LongArray`s, with broadcasting.
     * `null` when an operand is not dense Int64 on the heap or the shapes do not broadcast; the
     * caller then takes the path that reads one element at a time.
     *
     * One loop per case, so that the loop body is the operation alone: both operands of one shape,
     * one operand of a single value, and any other broadcast through an odometer over all
     * dimensions but the last (as in [floatBinaryFast]).
     */
    private inline fun <T : DType, V> longBinaryFast(
        a: Tensor<T, V>,
        b: Tensor<T, V>,
        op: (Long, Long) -> Long,
    ): Tensor<T, V>? {
        if (a.dtype != Int64::class || b.dtype != Int64::class) return null
        val aw = heapLongWindow(a.data) ?: return null
        val bw = heapLongWindow(b.data) ?: return null
        val ab = aw.arr
        val ao = aw.off
        val bb = bw.arr
        val bo = bw.off
        val outShape = try {
            broadcastShapes(a.shape, b.shape)
        } catch (e: IllegalArgumentException) {
            return null
        }
        val n = outShape.volume
        val out = LongArray(n)
        if (n == 0) return longResult(outShape, a.dtype, out, a, b)
        if (a.shape == b.shape) {
            for (i in 0 until n) out[i] = op(ab[ao + i], bb[bo + i])
            return longResult(outShape, a.dtype, out, a, b)
        }
        if (a.shape.volume == 1) {
            val av = ab[ao]
            for (i in 0 until n) out[i] = op(av, bb[bo + i])
            return longResult(outShape, a.dtype, out, a, b)
        }
        if (b.shape.volume == 1) {
            val bv = bb[bo]
            for (i in 0 until n) out[i] = op(ab[ao + i], bv)
            return longResult(outShape, a.dtype, out, a, b)
        }
        val rank = outShape.rank
        val outDims = outShape.dimensions
        val outLast = outDims[rank - 1]
        val aStride = broadcastStrides(a.shape.dimensions, outDims)
        val bStride = broadcastStrides(b.shape.dimensions, outDims)
        val aStep = aStride[rank - 1]
        val bStep = bStride[rank - 1]
        val index = IntArray(rank)
        var aOff = ao
        var bOff = bo
        var o = 0
        while (o < n) {
            for (i in 0 until outLast) out[o + i] = op(ab[aOff + i * aStep], bb[bOff + i * bStep])
            o += outLast
            var d = rank - 2
            while (d >= 0) {
                index[d]++
                aOff += aStride[d]
                bOff += bStride[d]
                if (index[d] < outDims[d]) break
                aOff -= aStride[d] * outDims[d]
                bOff -= bStride[d] * outDims[d]
                index[d] = 0
                d--
            }
        }
        return longResult(outShape, a.dtype, out, a, b)
    }
    /**
     * [op] on two Int32 tensors, element by element over their `IntArray`s, with broadcasting.
     * `null` when an operand is not dense Int32 on the heap or the shapes do not broadcast; the
     * caller then takes the path that reads one element at a time.
     *
     * One loop per case, so that the loop body is the operation alone: both operands of one shape,
     * one operand of a single value, and any other broadcast through an odometer over all
     * dimensions but the last (as in [floatBinaryFast]).
     */
    private inline fun <T : DType, V> intBinaryFast(
        a: Tensor<T, V>,
        b: Tensor<T, V>,
        op: (Int, Int) -> Int,
    ): Tensor<T, V>? {
        if (a.dtype != sk.ainet.lang.types.Int32::class || b.dtype != sk.ainet.lang.types.Int32::class) return null
        val aw = heapIntWindow(a.data) ?: return null
        val bw = heapIntWindow(b.data) ?: return null
        val ab = aw.arr
        val ao = aw.off
        val bb = bw.arr
        val bo = bw.off
        val outShape = try {
            broadcastShapes(a.shape, b.shape)
        } catch (e: IllegalArgumentException) {
            return null
        }
        val n = outShape.volume
        val out = IntArray(n)
        if (n == 0) return intResult(outShape, a.dtype, out, a, b)
        if (a.shape == b.shape) {
            for (i in 0 until n) out[i] = op(ab[ao + i], bb[bo + i])
            return intResult(outShape, a.dtype, out, a, b)
        }
        if (a.shape.volume == 1) {
            val av = ab[ao]
            for (i in 0 until n) out[i] = op(av, bb[bo + i])
            return intResult(outShape, a.dtype, out, a, b)
        }
        if (b.shape.volume == 1) {
            val bv = bb[bo]
            for (i in 0 until n) out[i] = op(ab[ao + i], bv)
            return intResult(outShape, a.dtype, out, a, b)
        }
        val rank = outShape.rank
        val outDims = outShape.dimensions
        val outLast = outDims[rank - 1]
        val aStride = broadcastStrides(a.shape.dimensions, outDims)
        val bStride = broadcastStrides(b.shape.dimensions, outDims)
        val aStep = aStride[rank - 1]
        val bStep = bStride[rank - 1]
        val index = IntArray(rank)
        var aOff = ao
        var bOff = bo
        var o = 0
        while (o < n) {
            for (i in 0 until outLast) out[o + i] = op(ab[aOff + i * aStep], bb[bOff + i * bStep])
            o += outLast
            var d = rank - 2
            while (d >= 0) {
                index[d]++
                aOff += aStride[d]
                bOff += bStride[d]
                if (index[d] < outDims[d]) break
                aOff -= aStride[d] * outDims[d]
                bOff -= bStride[d] * outDims[d]
                index[d] = 0
                d--
            }
        }
        return intResult(outShape, a.dtype, out, a, b)
    }

    /**
     * Row-major strides of an operand of shape [dims] read at the positions of the broadcast shape
     * [outDims] (aligned at the right): 0 for a dimension the operand lacks or has with size 1.
     */
    protected fun broadcastStrides(dims: IntArray, outDims: IntArray): IntArray {
        val rank = outDims.size
        val lead = rank - dims.size
        val strides = IntArray(rank)
        var step = 1
        for (i in rank - 1 downTo 0) {
            val d = if (i >= lead) dims[i - lead] else 1
            strides[i] = if (d == 1 && outDims[i] != 1) 0 else step
            step *= d
        }
        return strides
    }

    /** The transpose of a [rows] x [cols] matrix that starts at [off], column by column of the source so the writes are in order. */
    private fun transposeLongs(src: LongArray, off: Int, rows: Int, cols: Int): LongArray {
        val out = LongArray(rows * cols)
        var o = 0
        for (c in 0 until cols) {
            var p = off + c
            for (r in 0 until rows) { out[o++] = src[p]; p += cols }
        }
        return out
    }

    /** The transpose of a [rows] x [cols] matrix that starts at [off], column by column of the source so the writes are in order. */
    private fun transposeInts(src: IntArray, off: Int, rows: Int, cols: Int): IntArray {
        val out = IntArray(rows * cols)
        var o = 0
        for (c in 0 until cols) {
            var p = off + c
            for (r in 0 until rows) { out[o++] = src[p]; p += cols }
        }
        return out
    }

    /**
     * The elements of a permuted tensor in row-major order: an odometer over the output
     * dimensions, one run of the last of them at a time. [srcStride] is the distance in [src]
     * between neighbours along each output dimension.
     */
    private fun permuteLongs(src: LongArray, off: Int, outDims: IntArray, srcStride: IntArray): LongArray {
        val rank = outDims.size
        var total = 1
        for (d in outDims) total *= d
        val out = LongArray(total)
        if (total == 0) return out
        val last = outDims[rank - 1]
        val lastStride = srcStride[rank - 1]
        val outIdx = IntArray(rank)
        var p = off
        var o = 0
        while (o < total) {
            if (lastStride == 1) {
                src.copyInto(out, o, p, p + last)
            } else {
                for (i in 0 until last) out[o + i] = src[p + i * lastStride]
            }
            o += last
            var d = rank - 2
            while (d >= 0) {
                outIdx[d]++
                p += srcStride[d]
                if (outIdx[d] < outDims[d]) break
                p -= srcStride[d] * outDims[d]
                outIdx[d] = 0
                d--
            }
        }
        return out
    }

    /**
     * The elements of a permuted tensor in row-major order: an odometer over the output
     * dimensions, one run of the last of them at a time. [srcStride] is the distance in [src]
     * between neighbours along each output dimension.
     */
    private fun permuteInts(src: IntArray, off: Int, outDims: IntArray, srcStride: IntArray): IntArray {
        val rank = outDims.size
        var total = 1
        for (d in outDims) total *= d
        val out = IntArray(total)
        if (total == 0) return out
        val last = outDims[rank - 1]
        val lastStride = srcStride[rank - 1]
        val outIdx = IntArray(rank)
        var p = off
        var o = 0
        while (o < total) {
            if (lastStride == 1) {
                src.copyInto(out, o, p, p + last)
            } else {
                for (i in 0 until last) out[o + i] = src[p + i * lastStride]
            }
            o += last
            var d = rank - 2
            while (d >= 0) {
                outIdx[d]++
                p += srcStride[d]
                if (outIdx[d] < outDims[d]) break
                p -= srcStride[d] * outDims[d]
                outIdx[d] = 0
                d--
            }
        }
        return out
    }

    /**
     * The windows of `unfold` along [axis] of a tensor with [dims] that starts at [off]: [windows]
     * of them, [size] long, [step] apart. The result has the window as its last dimension.
     */
    private fun unfoldLongs(sa: LongArray, off: Int, dims: IntArray, axis: Int, windows: Int, size: Int, step: Int): LongArray {
        var inner = 1
        for (i in axis + 1 until dims.size) inner *= dims[i]
        var outer = 1
        for (i in 0 until axis) outer *= dims[i]
        val srcRun = dims[axis] * inner
        val out = LongArray(outer * windows * inner * size)
        var o = 0
        val windowStride = step * inner
        for (block in 0 until outer) {
            var windowBase = off + block * srcRun
            when {
                // One element per window is a slice with a step: the rest of the axes in one block,
                size == 1 && inner >= BLOCK_COPY_FROM -> for (w in 0 until windows) {
                    sa.copyInto(out, o, windowBase, windowBase + inner)
                    o += inner
                    windowBase += windowStride
                }
                // or, on the last axis, every step-th element.
                size == 1 && inner == 1 -> for (w in 0 until windows) {
                    out[o++] = sa[windowBase]
                    windowBase += step
                }
                else -> for (w in 0 until windows) {
                    for (i in 0 until inner) {
                        var p = windowBase + i
                        for (k in 0 until size) {
                            out[o++] = sa[p]
                            p += inner
                        }
                    }
                    windowBase += windowStride
                }
            }
        }
        return out
    }

    /**
     * The windows of `unfold` along [axis] of a tensor with [dims] that starts at [off]: [windows]
     * of them, [size] long, [step] apart. The result has the window as its last dimension.
     */
    private fun unfoldInts(sa: IntArray, off: Int, dims: IntArray, axis: Int, windows: Int, size: Int, step: Int): IntArray {
        var inner = 1
        for (i in axis + 1 until dims.size) inner *= dims[i]
        var outer = 1
        for (i in 0 until axis) outer *= dims[i]
        val srcRun = dims[axis] * inner
        val out = IntArray(outer * windows * inner * size)
        var o = 0
        val windowStride = step * inner
        for (block in 0 until outer) {
            var windowBase = off + block * srcRun
            when {
                // One element per window is a slice with a step: the rest of the axes in one block,
                size == 1 && inner >= BLOCK_COPY_FROM -> for (w in 0 until windows) {
                    sa.copyInto(out, o, windowBase, windowBase + inner)
                    o += inner
                    windowBase += windowStride
                }
                // or, on the last axis, every step-th element.
                size == 1 && inner == 1 -> for (w in 0 until windows) {
                    out[o++] = sa[windowBase]
                    windowBase += step
                }
                else -> for (w in 0 until windows) {
                    for (i in 0 until inner) {
                        var p = windowBase + i
                        for (k in 0 until size) {
                            out[o++] = sa[p]
                            p += inner
                        }
                    }
                    windowBase += windowStride
                }
            }
        }
        return out
    }

    // The array loops of the four arithmetic operations, each in a function of its own. With the
    // loops of all three element types inlined into one function, a WebAssembly engine optimized
    // only the one that ran first: the others stayed about three times slower (4.2 ms against
    // 1.2 ms for a million Int32 on Node, #1767). The JVM and the native targets do not care.
    private fun <T : DType, V> addFloats(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = floatBinaryFast(a, b) { x, y -> x + y }
    private fun <T : DType, V> addLongs(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = longBinaryFast(a, b) { x, y -> x + y }
    private fun <T : DType, V> addInts(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = intBinaryFast(a, b) { x, y -> x + y }
    private fun <T : DType, V> subtractFloats(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = floatBinaryFast(a, b) { x, y -> x - y }
    private fun <T : DType, V> subtractLongs(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = longBinaryFast(a, b) { x, y -> x - y }
    private fun <T : DType, V> subtractInts(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = intBinaryFast(a, b) { x, y -> x - y }
    private fun <T : DType, V> multiplyFloats(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = floatBinaryFast(a, b) { x, y -> x * y }
    private fun <T : DType, V> multiplyLongs(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = longBinaryFast(a, b) { x, y -> x * y }
    private fun <T : DType, V> multiplyInts(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = intBinaryFast(a, b) { x, y -> x * y }
    private fun <T : DType, V> divideFloats(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = floatBinaryFast(a, b) { x, y -> x / y }
    private fun <T : DType, V> divideLongs(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = longBinaryFast(a, b) { x, y -> if (y == 0L) 0L else x / y }
    private fun <T : DType, V> divideInts(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? = intBinaryFast(a, b) { x, y -> if (y == 0) 0 else x / y }

    // Scalar ops implemented via materializing a full-like tensor and delegating to elementwise ops
    override fun <T : DType, V> addScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val s = b.toFloat()
        floatUnaryFast(a) { x -> x + s }?.let { return it }
        if (a.dtype == Int64::class) {
            val l = b.toLong()
            longUnaryFast(a) { x -> x + l }?.let { return it }
        }
        val sb = newTensor(
            dataFactory.full<T, V>(a.shape, a.dtype, b),
            a.dtype,
            a
        )
        return add(a, sb)
    }

    override fun <T : DType, V> subScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val s = b.toFloat()
        floatUnaryFast(a) { x -> x - s }?.let { return it }
        if (a.dtype == Int64::class) {
            val l = b.toLong()
            longUnaryFast(a) { x -> x - l }?.let { return it }
        }
        val sb = newTensor(
            dataFactory.full<T, V>(a.shape, a.dtype, b),
            a.dtype,
            a
        )
        return subtract(a, sb)
    }

    override fun <T : DType, V> mulScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val s = b.toFloat()
        floatUnaryFast(a) { x -> x * s }?.let { return it }
        if (a.dtype == Int64::class) {
            val l = b.toLong()
            longUnaryFast(a) { x -> x * l }?.let { return it }
        }
        val sb = newTensor(
            dataFactory.full<T, V>(a.shape, a.dtype, b),
            a.dtype,
            a
        )
        return multiply(a, sb)
    }

    override fun <T : DType, V> divScalar(a: Tensor<T, V>, b: Number): Tensor<T, V> {
        val s = b.toFloat()
        floatUnaryFast(a) { x -> x / s }?.let { return it }
        if (a.dtype == Int64::class) {
            val l = b.toLong()
            longUnaryFast(a) { x -> if (l == 0L) 0L else x / l }?.let { return it }
        }
        val sb = newTensor(
            dataFactory.full<T, V>(a.shape, a.dtype, b),
            a.dtype,
            a
        )
        return divide(a, sb)
    }

    override fun <T : DType, V> rsubScalar(a: Number, b: Tensor<T, V>): Tensor<T, V> {
        val s = a.toFloat()
        floatUnaryFast(b) { x -> s - x }?.let { return it }
        if (b.dtype == Int64::class) {
            val l = a.toLong()
            longUnaryFast(b) { x -> l - x }?.let { return it }
        }
        val ta = newTensor(
            dataFactory.full<T, V>(b.shape, b.dtype, a),
            b.dtype,
            b
        )
        return subtract(ta, b)
    }

    override fun <T : DType, V> rdivScalar(a: Number, b: Tensor<T, V>): Tensor<T, V> {
        val s = a.toFloat()
        floatUnaryFast(b) { x -> s / x }?.let { return it }
        if (b.dtype == Int64::class) {
            val l = a.toLong()
            longUnaryFast(b) { x -> if (x == 0L) 0L else l / x }?.let { return it }
        }
        val ta = newTensor(
            dataFactory.full<T, V>(b.shape, b.dtype, a),
            b.dtype,
            b
        )
        return divide(ta, b)
    }

    @TensorOp()
    override fun <T : DType, V> add(
        a: Tensor<T, V>,
        b: Tensor<T, V>
    ): Tensor<T, V> {
        addFloats(a, b)?.let { return it }
        // Past the end of the range the result wraps around.
        addLongs(a, b)?.let { return it }
        addInts(a, b)?.let { return it }
        return elementwise(a, b) { av, bv, dtype ->
            when (dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = av as Float;
                    val y = bv as Float; (x + y) as V
                }

                sk.ainet.lang.types.Int32::class -> {
                    val x = av as Int;
                    val y = bv as Int; (x + y) as V
                }

                else -> throw IllegalArgumentException("Unsupported dtype for add: ${'$'}dtype")
            }
        }
    }

    @TensorOp()
    override fun <T : DType, V> subtract(
        a: Tensor<T, V>,
        b: Tensor<T, V>
    ): Tensor<T, V> {
        subtractFloats(a, b)?.let { return it }
        // Past the end of the range the result wraps around.
        subtractLongs(a, b)?.let { return it }
        subtractInts(a, b)?.let { return it }
        return elementwise(a, b) { av, bv, dtype ->
            when (dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = av as Float;
                    val y = bv as Float; (x - y) as V
                }

                sk.ainet.lang.types.Int32::class -> {
                    val x = av as Int;
                    val y = bv as Int; (x - y) as V
                }

                else -> throw IllegalArgumentException("Unsupported dtype for subtract: ${'$'}dtype")
            }
        }
    }

    @TensorOp()
    override fun <T : DType, V> multiply(
        a: Tensor<T, V>,
        b: Tensor<T, V>
    ): Tensor<T, V> {
        multiplyFloats(a, b)?.let { return it }
        // Past the end of the range the result wraps around.
        multiplyLongs(a, b)?.let { return it }
        multiplyInts(a, b)?.let { return it }
        return elementwise(a, b) { av, bv, dtype ->
            when (dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = av as Float;
                    val y = bv as Float; (x * y) as V
                }

                sk.ainet.lang.types.Int32::class -> {
                    val x = av as Int;
                    val y = bv as Int; (x * y) as V
                }

                else -> throw IllegalArgumentException("Unsupported dtype for multiply: ${'$'}dtype")
            }
        }
    }

    @TensorOp()
    override fun <T : DType, V> divide(
        a: Tensor<T, V>,
        b: Tensor<T, V>
    ): Tensor<T, V> {
        divideFloats(a, b)?.let { return it }
        // Cut toward zero. Division by zero gives 0, as it does for Int32.
        divideLongs(a, b)?.let { return it }
        divideInts(a, b)?.let { return it }
        return elementwise(a, b) { av, bv, dtype ->
            when (dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = av as Float;
                    val y = bv as Float; (x / y) as V
                }

                sk.ainet.lang.types.Int32::class -> {
                    val x = av as Int;
                    val y = bv as Int; if (y == 0) 0 as V else (x / y) as V
                }

                else -> throw IllegalArgumentException("Unsupported dtype for divide: ${'$'}dtype")
            }
        }
    }

    @TensorOp()
    /**
     * Hook to populate [KernelRegistry] before the platform-neutral packed-quant
     * dispatch resolves kernels. No-op in the base (callers register providers
     * directly, e.g. the non-JVM platform factories register [ScalarKernelProvider]);
     * the JVM ops override this to auto-install ServiceLoader-discovered providers.
     */
    protected open fun ensureKernelProviders() {}

    // ── kernels of a registered provider for dense FP32 (#910) ──────────────────────────────────
    //
    // A provider above the scalar reference may carry kernels for softmax, the normalizations,
    // attention and dense matmul: the cinterop provider on Kotlin/Native, the FFM provider on the
    // JVM. The functions below ask for them on every call, since a provider can be registered
    // after this ops instance was built; the list holds one or two providers.

    /** The kernel [pick] takes from the first available provider that has one, in priority order. */
    private inline fun <K : Any> providerKernel(pick: (sk.ainet.backend.api.kernel.KernelProvider) -> K?): K? {
        ensureKernelProviders()
        for (provider in sk.ainet.backend.api.kernel.KernelRegistry.providers()) {
            if (!provider.isAvailable()) continue
            pick(provider)?.let { return it }
        }
        return null
    }

    /**
     * The dense FP32 matmul kernel of the best provider when that provider is above the scalar
     * reference (priority 0), else `null`: the loops of this class are that reference already.
     * A tier with its own dense matmul path (the JVM, Accelerate) returns `null` here.
     */
    protected open fun providerDenseMatmulKernel(): sk.ainet.backend.api.kernel.Fp32MatmulKernel? {
        ensureKernelProviders()
        val best = sk.ainet.backend.api.kernel.KernelRegistry.bestAvailable() ?: return null
        return if (best.priority > 0) best.matmulFp32() else null
    }

    /** As [providerDenseMatmulKernel], for the direct `x · Wᵀ` kernel. */
    private fun providerMatmulWtKernel(): sk.ainet.backend.api.kernel.Fp32MatmulWtKernel? {
        ensureKernelProviders()
        val best = sk.ainet.backend.api.kernel.KernelRegistry.bestAvailable() ?: return null
        return if (best.priority > 0) best.matmulFp32Wt() else null
    }

    /**
     * Below this many multiply-adds a dense product stays on the loop of this class: the call into
     * a provider's kernel and its set-up cost more than the arithmetic.
     */
    private val PROVIDER_MATMUL_MIN_WORK: Long = 4096L

    /** Below this many elements softmax stays on the loop of this class. */
    private val PROVIDER_SOFTMAX_MIN_ELEMENTS: Int = 1024

    /** A dense FP32 tensor as one whole array from index 0: its own array when it is one, a copy otherwise. */
    private fun wholeFloatsOf(t: Tensor<*, *>): FloatArray = floatsFromZero(t.data) ?: t.data.copyToFloatArray()

    /** Softmax or log-softmax over the last dimension through a provider's kernel, or `null`. */
    private fun <T : DType, V> softmaxByProvider(tensor: Tensor<T, V>, dim: Int, log: Boolean): Tensor<T, V>? {
        if (tensor.dtype != FP32::class) return null
        val rank = tensor.rank
        if (rank == 0) return null
        val nd = if (dim < 0) dim + rank else dim
        if (nd != rank - 1) return null
        val cols = tensor.shape[nd]
        val n = tensor.shape.volume
        if (cols <= 0 || n < PROVIDER_SOFTMAX_MIN_ELEMENTS) return null
        val kernel = providerKernel { it.softmaxFp32() } ?: return null
        val src = heapFloatWindow(tensor.data) ?: return null
        val out = FloatArray(n)
        kernel.softmaxRows(src.arr, src.off, out, 0, n / cols, cols, log)
        return floatResult(tensor.shape, tensor.dtype, out, tensor)
    }

    private fun <T : DType, V> normByProvider(
        input: Tensor<T, V>, gamma: Tensor<T, V>?, beta: Tensor<T, V>?, eps: Float, normalizedRank: Int, rms: Boolean,
    ): Tensor<T, V>? {
        if (input.dtype != FP32::class) return null
        val rank = input.rank
        if (normalizedRank !in 1..rank) return null
        var cols = 1
        for (i in rank - normalizedRank until rank) cols *= input.shape[i]
        val n = input.shape.volume
        if (cols == 0 || n == 0) return null
        if (gamma != null && gamma.shape.volume != cols) return null
        if (beta != null && beta.shape.volume != cols) return null
        val kernel = providerKernel { it.normFp32() } ?: return null
        val src = heapFloatWindow(input.data) ?: return null
        val g = gamma?.let { wholeFloatsOf(it) }
        val b = beta?.let { wholeFloatsOf(it) }
        val out = FloatArray(n)
        if (rms) kernel.rmsNorm(src.arr, src.off, g, out, 0, n / cols, cols, eps)
        else kernel.layerNorm(src.arr, src.off, g, b, out, 0, n / cols, cols, eps)
        return floatResult(input.shape, input.dtype, out, input)
    }

    /** Layer norm in one call through a provider's kernel; `null` when there is none, and the caller composes it. */
    override fun <T : DType, V> layerNorm(input: Tensor<T, V>, gamma: Tensor<T, V>?, beta: Tensor<T, V>?, eps: Float, normalizedRank: Int): Tensor<T, V>? =
        normByProvider(input, gamma, beta, eps, normalizedRank, rms = false)

    /** RMS norm in one call through a provider's kernel; `null` when there is none, and the caller composes it. */
    override fun <T : DType, V> rmsNorm(input: Tensor<T, V>, gamma: Tensor<T, V>?, eps: Float, normalizedRank: Int): Tensor<T, V>? =
        normByProvider(input, gamma, null, eps, normalizedRank, rms = true)

    /**
     * `conv1d`, `conv2d` or `conv3d` ([spatial] = 1, 2, 3) through a provider's kernel, or `null`:
     * for operands that are not dense FP32 on the heap, for a small convolution, and for anything
     * the validation of the common path would reject, which then raises its own message.
     */
    private fun <T : DType, V> convByProvider(
        input: Tensor<T, V>, weight: Tensor<T, V>, bias: Tensor<T, V>?,
        spatial: Int, stride: IntArray, padding: IntArray, dilation: IntArray, groups: Int,
    ): Tensor<T, V>? {
        if (input.dtype != FP32::class || weight.dtype != FP32::class || (bias != null && bias.dtype != FP32::class)) return null
        val rank = spatial + 2
        if (input.rank != rank || weight.rank != rank || groups < 1) return null
        val n = input.shape[0]
        val cIn = input.shape[1]
        val cOut = weight.shape[0]
        if (n <= 0 || cOut <= 0 || cIn % groups != 0 || cOut % groups != 0 || weight.shape[1] != cIn / groups) return null
        if (bias != null) {
            val fits = (bias.rank == 1 && bias.shape[0] == cOut) || (bias.rank == rank && bias.shape[1] == cOut && bias.shape.volume == cOut)
            if (!fits) return null
        }
        // Three spatial dimensions for the kernel; a lower rank fills the leading ones with the identity.
        val geometry = IntArray(sk.ainet.backend.api.kernel.Fp32ConvKernel.GEOMETRY_INTS) { 1 }
        geometry[0] = n; geometry[1] = cIn; geometry[2] = cOut; geometry[3] = groups
        for (j in 13..15) geometry[j] = 0
        var patches = 1L
        var kernelSize = 1L
        for (i in 0 until spatial) {
            val j = 3 - spatial + i
            val size = input.shape[2 + i]
            val k = weight.shape[2 + i]
            val s = stride[i]; val p = padding[i]; val d = dilation[i]
            if (s <= 0 || d <= 0 || k <= 0 || p < 0) return null
            val outSize = (size + 2 * p - d * (k - 1) - 1) / s + 1
            if (size + 2 * p - d * (k - 1) - 1 < 0 || outSize <= 0) return null
            geometry[4 + j] = size; geometry[7 + j] = k; geometry[10 + j] = s
            geometry[13 + j] = p; geometry[16 + j] = d; geometry[19 + j] = outSize
            patches *= outSize
            kernelSize *= k
        }
        val colSize = (cIn / groups) * kernelSize
        if (colSize <= 0 || patches * colSize > Int.MAX_VALUE || n.toLong() * cOut * patches > Int.MAX_VALUE) return null
        if (patches * colSize * cOut < PROVIDER_MATMUL_MIN_WORK) return null
        val kernel = providerKernel { it.convFp32() } ?: return null
        val src = heapFloatWindow(input.data) ?: return null
        val w = heapFloatWindow(weight.data) ?: return null
        val outShape = Shape(*(intArrayOf(n, cOut) + geometry.copyOfRange(22 - spatial, 22)))
        val out = FloatArray(outShape.volume)
        kernel.conv(src.arr, src.off, w.arr, w.off, bias?.let { wholeFloatsOf(it) }, out, 0, geometry)
        @Suppress("UNCHECKED_CAST")
        val outData = dataFactory.adoptFloatArray<T, Float>(outShape, input.dtype, out) as TensorData<T, V>
        return newTensor(outData, input.dtype, *listOfNotNull(input, weight, bias).toTypedArray())
    }

    /** Below this many elements GELU stays on the loop of this class. */
    private val PROVIDER_GELU_MIN_ELEMENTS: Int = 4096

    /** GELU through a provider's kernel, or `null`: for a tensor that is not dense FP32 on the heap, and for a small one. */
    private fun <T : DType, V> geluByProvider(tensor: Tensor<T, V>, exact: Boolean): Tensor<T, V>? {
        if (tensor.dtype != FP32::class) return null
        val n = tensor.shape.volume
        if (n < PROVIDER_GELU_MIN_ELEMENTS) return null
        val kernel = providerKernel { it.geluFp32() } ?: return null
        val src = heapFloatWindow(tensor.data) ?: return null
        val out = FloatArray(n)
        kernel.gelu(src.arr, src.off, out, 0, n, exact)
        return floatResult(tensor.shape, tensor.dtype, out, tensor)
    }

    /** Attention through a provider's kernel, or `null`. The operands are checked by the caller. */
    private fun <T : DType, V> attentionByProvider(
        query: Tensor<T, V>, key: Tensor<T, V>, value: Tensor<T, V>, mask: Tensor<T, V>?,
        scale: Float, causal: Boolean, keyLengths: Tensor<DType, *>?, window: Int, rightContext: Int,
    ): Tensor<T, V>? {
        if (query.dtype != FP32::class || key.dtype != FP32::class || value.dtype != FP32::class) return null
        val kernel = providerKernel { it.attentionFp32() } ?: return null
        val batch = query.shape[0]
        val heads = query.shape[1]
        val seqQ = query.shape[2]
        val headDim = query.shape[3]
        val kvHeads = key.shape[1]
        val seqKV = key.shape[2]
        val lengths = sdpaKeyLengths(keyLengths, batch, seqKV)
        val maskDims = sdpaMaskDims(mask, batch, heads, kvHeads, seqQ, seqKV)
        val effectiveScale = if (scale == 0f) (1.0 / kotlin.math.sqrt(headDim.toDouble())).toFloat() else scale
        val out = FloatArray(batch * heads * seqQ * headDim)
        kernel.sdpa(
            wholeFloatsOf(query), wholeFloatsOf(key), wholeFloatsOf(value), out,
            batch, heads, kvHeads, seqQ, seqKV, headDim,
            effectiveScale, causal, window, rightContext,
            lengths, mask?.let { wholeFloatsOf(it) }, maskDims,
        )
        return floatResult(Shape(batch, heads, seqQ, headDim), query.dtype, out, query, key, value)
    }

    private var packedKernelsInstalled = false

    protected val DENSE_FP32: Format = Format.dense(FP32)
    private val DENSE_FP32_OPERAND: OperandKey = OperandKey.contiguous(DENSE_FP32)

    /**
     * Make sure [KernelDispatch] holds the packed kernels of the registered providers. The
     * dispatcher installs itself once per process; providers registered after that (a platform
     * factory, the JVM service loader behind [ensureKernelProviders]) are added here.
     */
    private fun ensurePackedKernelsInstalled() {
        if (packedKernelsInstalled) return
        ensureKernelProviders()
        KernelDispatch.ensureInstalled()
        KernelPacks.installMissingPacked()
        packedKernelsInstalled = true
    }

    /**
     * Platform-neutral packed-quant matmul: `FP32 input × packed-quant weight` with the weight as
     * the `[in, out]` right-hand operand. The kernel is looked up in [KernelDispatch] by the key of
     * the two views (scalar on Native/JS/WASM, Panama/native-FFM on JVM). Returns `null` when the
     * weight is not block-packed or no kernel is registered for it, so callers fall through. The
     * JVM ops intercept Q4_K/Q6_K/Q8_0/Q4_0 (+ MemSeg) before this runs; Q5_1/Q5_0 (and the whole
     * set on non-JVM) resolve here.
     *
     * Activations of any rank are served: attention projections pass `[..., in]` and an
     * incremental decode step passes `[in]`; the leading dimensions are flattened to one batch
     * dimension for the kernel and restored on the result (#991, #993).
     */
    protected fun <T : DType, V> chooseQuantizedMatmulHeap(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? {
        if (a.dtype != FP32::class || b.shape.rank != 2 || a.shape.rank < 1) return null
        if (a.shape.dimensions.last() != b.shape[0]) return null
        val wView = feedOrderViewOfRightOperand(b) ?: return null
        return matmulPackedExact(a, wView, b)
    }

    /**
     * The `[out, in]` weight view behind a packed right-hand `matmul` operand [b] (`[in, out]`).
     *
     * A label that says what it is — blocks along axis 0, as [rewrapFeedOrderWeight] and
     * [relayoutPackedWeightForKernels] produce — is simply transposed. A packed operand that does
     * not say so is read as feed-order bytes all the same: that has been the contract of a packed
     * right-hand operand since the kernels existed (#973), and callers outside this repository
     * build such tensors by hand. It is the one place where bytes are read against their label.
     */
    private fun feedOrderViewOfRightOperand(b: Tensor<*, *>): TensorView? {
        // Every dense matmul passes here first: dense heap floats are not packed, and saying so
        // must not cost a view.
        if (b.data.heapFloats != null) return null
        val bView = b.data.view ?: return null
        if (!bView.layout.blocked) return null
        return try {
            if (bView.layout.shape.rank == 2 && bView.layout.blockAxis == 0) {
                bView.transpose()
            } else {
                if (bView.layout.offsetElements != 0L) return null
                val decoder = bView.decoderOrNull() ?: return null
                TensorView.packed(
                    storage = bView.storage,
                    shape = Shape(b.shape[1], b.shape[0]),
                    encoding = bView.format.encoding,
                    decoder = decoder,
                    dtype = bView.format.dtype,
                    blockOrder = BlockOrder.INPUT_BLOCK_MAJOR,
                )
            }
        } catch (_: IllegalArgumentException) {
            null
        } catch (_: IllegalStateException) {
            null
        }
    }

    /**
     * Whether a packed weight goes to the feed-order kernels (one cached relayout per weight) before
     * a kernel that reads it in file order. `false` here: the row-major packs decode the weight
     * where it lies. The JVM tier answers `true`, because its vectorised feed-order kernels are the
     * faster path there (#1096).
     */
    protected open fun preferFeedOrderPackedKernels(): Boolean = false

    /** `x · Wᵀ` through the feed-order kernel of [wView]'s format, relayouting once per weight; `null` when there is none. */
    private fun <T : DType, V> matmulPackedFeedOrder(x: Tensor<T, V>, wView: TensorView, weight: Tensor<T, V>): Tensor<T, V>? {
        if (!feedOrderKernelRegistered(wView)) return null
        val feedOrder = cachedFeedOrderView(wView) ?: return null
        return matmulPackedExact(x, feedOrder, weight)
    }

    /** `true` when a feed-order kernel is registered for [wView]'s format and a dense FP32 activation. */
    private fun feedOrderKernelRegistered(wView: TensorView): Boolean {
        ensurePackedKernelsInstalled()
        return KernelDispatch.hasKernel(
            KernelKey("matmul", listOf(DENSE_FP32_OPERAND, OperandKey(wView.format, LayoutClass.BLOCKED_INPUT_MAJOR))),
        )
    }

    /**
     * `x · Wᵀ` for a packed `[out, in]` weight view [wView], run by the kernel registered for
     * exactly this pair of views; `null` when there is none. [weight] is only the gradient parent.
     *
     * The feed-order kernels take a heap `FloatArray` activation, so for a feed-order weight an
     * activation that is anything else is copied to the heap first (#991). A weight in file order
     * is offered the activation as it lies, because the row-major packs read off-heap operands.
     */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> matmulPackedExact(x: Tensor<T, V>, wView: TensorView, weight: Tensor<T, V>): Tensor<T, V>? {
        if (x.dtype != FP32::class || x.shape.rank < 1 || wView.shape.rank != 2) return null
        val k = x.shape.dimensions.last()
        if (k != wView.shape[1]) return null
        val n = wView.shape[0]
        val rows = if (k == 0) 0 else x.shape.volume / k
        ensurePackedKernelsInstalled()
        val feedOrder = wView.layout.blockOrder == BlockOrder.INPUT_BLOCK_MAJOR
        val xView = heapPreferredView(x.data)
        val asItLies = xView != null && xView.isContiguous && xView.format == DENSE_FP32 &&
            (!feedOrder || (xView.storage as? Storage.Heap)?.floats != null)
        // Look the kernel up before copying anything: a miss must cost nothing.
        val probe = if (asItLies) xView!! else null
        val key = if (probe != null) KernelKey.matmul(probe, wView) else KernelKey("matmul", listOf(DENSE_FP32_OPERAND, OperandKey.of(wView)))
        if (!KernelDispatch.hasKernel(key)) return null
        val aView = when {
            probe == null -> TensorView.dense(Storage.Heap.wrap(x.data.copyToFloatArray()), Shape(rows, k), FP32)
            probe.shape.rank == 2 -> probe
            else -> probe.reshapeContiguous(Shape(rows, k))
        }
        val outArray = FloatArray(rows * n)
        val outView = TensorView.dense(Storage.Heap.wrap(outArray), Shape(rows, n), FP32)
        if (!KernelDispatch.matmulExact(aView, wView, outView, schedule = schedule)) return null
        val outShape = if (x.shape.rank == 2) Shape(rows, n) else Shape(*(x.shape.dimensions.copyOf(x.shape.rank - 1) + n))
        val outData = dataFactory.adoptFloatArray<T, Float>(outShape, x.dtype, outArray) as TensorData<T, V>
        return newTensor(outData, x.dtype, x, weight)
    }

    override fun <T : DType, V> matmul(
        a: Tensor<T, V>,
        b: Tensor<T, V>
    ): Tensor<T, V> {
        require(a.rank >= 1 && b.rank >= 1) { "Matrix multiplication requires tensors with at least 1 dimension per operand" }
        require(a.dtype == b.dtype) { "DType mismatch: ${a.dtype} vs ${b.dtype}" }

        // `x · Wᵀ` written as two steps (#1108). Must be first: below this line the weight would be
        // probed for packed storage, and the marker deliberately answers no
        // to all of them, so it would fall through to a dense path and read a packed payload as
        // floats. Routing it here is what makes `x.matmul(w.t())` mean the same thing whatever the
        // weight is stored as.
        untransposedWeight(b)?.let { return matmulWeightTransposed(a, it) }

        // Packed-quant fast path (FP32 input × packed weight), resolved via KernelRegistry.
        KernelProfile.timeQuant { chooseQuantizedMatmulHeap(a, b) }?.let { return it }

        // Fast path: 2D × 2D with dense FP32 backing (array or slab window, #1146) — direct
        // buffer access, no per-element allocation
        if (a.rank == 2 && b.rank == 2 && (a.dtype == FP32::class)) {
            val aWin = floatWindowOf(a)
            val bWin = floatWindowOf(b)
            if (aWin != null && bWin != null) {
                return KernelProfile.timeFp32 {
                    val aBuf = aWin.arr
                    val aBase = aWin.off
                    val bBuf = bWin.arr
                    val bBase = bWin.off
                    val m = a.shape[0]
                    val k = a.shape[1]
                    val n = b.shape[1]
                    require(k == b.shape[0]) { "Matrix multiplication shape mismatch: ${a.shape} vs ${b.shape}" }
                    val out = FloatArray(m * n)
                    val kernel = if (m.toLong() * n * k >= PROVIDER_MATMUL_MIN_WORK) providerDenseMatmulKernel() else null
                    if (kernel != null) {
                        kernel.matmul(aBuf, aBase, k, bBuf, bBase, n, out, 0, n, m, n, k)
                        @Suppress("UNCHECKED_CAST")
                        val kernelData = dataFactory.adoptFloatArray<T, Float>(Shape(m, n), a.dtype, out) as sk.ainet.lang.tensor.data.TensorData<T, V>
                        return@timeFp32 newTensor(kernelData, a.dtype, a, b)
                    }
                    // Loop order i-p-j, not i-j-p. The inner statement below walks `b` and `out`
                    // contiguously; the j-inner-p form it replaces read `b` with stride n, touching
                    // a fresh cache line on nearly every multiply — for a [1536, 256] weight that is
                    // 1536 lines per output element. Each output still accumulates its products in
                    // ascending p, so the result is bit-identical, not merely close.
                    for (i in 0 until m) {
                        val aOff = aBase + i * k
                        val outOff = i * n
                        for (p in 0 until k) {
                            val av = aBuf[aOff + p]
                            if (av == 0f) continue
                            val bOff = bBase + p * n
                            for (j in 0 until n) {
                                out[outOff + j] += av * bBuf[bOff + j]
                            }
                        }
                    }
                    @Suppress("UNCHECKED_CAST")
                    val outData = dataFactory.adoptFloatArray<T, Float>(Shape(m, n), a.dtype, out) as sk.ainet.lang.tensor.data.TensorData<T, V>
                    newTensor(outData, a.dtype, a, b)
                }
            }
        }

        // Dense FP32 operands with batch dimensions (#1636): the rank-2 loop above, once per pair of
        // trailing matrices, instead of the per-element loop at the end of this function.
        if (a.dtype == FP32::class && (a.rank > 2 || b.rank > 2)) {
            KernelProfile.timeFp32 { batchedDenseMatmul(a, b, ::denseMatmulLoop) }?.let { return it }
        }

        // Everything else: the kernel registry first (SKEEP-003 §5.1) — rank is normalised once as
        // views and packed operands are read through decoding get(), so a rank-1 decode step against
        // a packed weight is correct by construction rather than a ClassCastException (#993). The
        // per-element loop below is only for what the dispatcher cannot express (integer dtypes,
        // operands without a view).
        return KernelProfile.timeGeneric {
            dispatchMatmulViaRegistry(a, b) ?: run {
                // Fail-fast point shared by every tier: the legacy per-element path is the silent
                // fallback strict mode exists to catch (the JVM subclass checks its SPI paths first).
                sk.ainet.backend.api.kernel.KernelStrictness.failIfStrict {
                    "matmul (${a.dtype.simpleName} ${a.shape} × ${b.dtype.simpleName} ${b.shape}) is not " +
                        "expressible for KernelDispatch; would fall back to the generic per-element loop"
                }
                matmulGeneric(a, b)
            }
        }
    }

    /**
     * Run `matmul` through [KernelDispatch] when both operands can describe themselves as views and
     * the result is float-typed; `null` means "not expressible here, use the legacy path".
     */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> dispatchMatmulViaRegistry(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V>? {
        if (a.dtype != FP32::class) return null
        if (b.shape.rank != 2) return null
        val aView = heapPreferredView(a.data) ?: return null
        val bView = heapPreferredView(b.data) ?: return null
        // b is [k, n] here; the kernels take the weight output-major, which is a transposed *view*.
        val bT = try {
            bView.transpose()
        } catch (_: IllegalArgumentException) {
            return null
        } catch (_: IllegalStateException) {
            // A packed view whose blocks span rows (a ternary weight held as one block) has no
            // transposed view. Its decoded copy has one, and decodes the scale with it.
            try { bView.materialize().transpose() } catch (_: RuntimeException) { return null }
        }
        val (aNorm, leading) = try {
            sk.ainet.backend.api.kernel.KernelDispatch.normalizeActivation(aView)
        } catch (_: IllegalArgumentException) {
            return null
        }
        val m = aNorm.shape[0]
        val k = aNorm.shape[1]
        val n = bT.shape[0]
        if (k != bT.shape[1]) return null
        val outArray = FloatArray(m * n)
        val outView = sk.ainet.lang.memory.TensorView.dense(
            sk.ainet.lang.memory.Storage.Heap.wrap(outArray),
            Shape(m, n),
            FP32,
        )
        sk.ainet.backend.api.kernel.KernelDispatch.matmul(aNorm, bT, outView, dispatchScope())
        val outShape = when {
            a.shape.rank == 1 -> Shape(n)                    // [k] x [k, n] -> [n]
            leading.isEmpty() -> Shape(m, n)
            else -> Shape(*(leading + n))
        }
        val outData = dataFactory.adoptFloatArray<T, Float>(outShape, a.dtype, outArray) as sk.ainet.lang.tensor.data.TensorData<T, V>
        return newTensor(outData, a.dtype, a, b)
    }

    /**
     * `out[m, n] += a[m, k] · b[k, n]` on windows of three arrays, `out` zeroed by the caller. Loop
     * order i-p-j: the inner statement walks `b` and `out` contiguously, and each output accumulates
     * its products in ascending p.
     */
    protected fun denseMatmulLoop(
        a: FloatArray, aOff: Int, b: FloatArray, bOff: Int, out: FloatArray, outOff: Int, m: Int, n: Int, k: Int,
    ) {
        for (i in 0 until m) {
            val aRow = aOff + i * k
            val outRow = outOff + i * n
            for (p in 0 until k) {
                val av = a[aRow + p]
                if (av == 0f) continue
                val bRow = bOff + p * n
                for (j in 0 until n) out[outRow + j] += av * b[bRow + j]
            }
        }
    }

    /**
     * `[..., m, k] · [..., k, n]` on dense heap FP32 operands of rank 2 or more (#1636): [multiply]
     * once per pair of trailing matrices, each call writing one `[m, n]` block of a zeroed output.
     * The leading dimensions broadcast as PyTorch's `matmul` does (aligned at the right; equal, or 1
     * on one side), so attention's `[b, h, 1, s, d] · [b, h, r, d, s]` is covered.
     *
     * The matrices are independent, so they are what the [schedule] splits, above
     * [BATCHED_PARALLEL_MIN_WORK]. Each matrix is one [multiply] call whichever task runs it, so a
     * scheduled run is bit-identical to a sequential one whenever [multiply] is deterministic.
     * [multiply] must not allocate through a context nor open a region of its own.
     *
     * Returns null for anything else (a rank-1 operand, packed or off-heap data, shapes that do not
     * broadcast, an output beyond one array); the caller then takes the path it took before.
     */
    protected fun <T : DType, V> batchedDenseMatmul(
        a: Tensor<T, V>,
        b: Tensor<T, V>,
        multiply: (a: FloatArray, aOff: Int, b: FloatArray, bOff: Int, out: FloatArray, outOff: Int, m: Int, n: Int, k: Int) -> Unit,
    ): Tensor<T, V>? {
        val aDims = a.shape.dimensions
        val bDims = b.shape.dimensions
        if (aDims.size < 2 || bDims.size < 2) return null
        val m = aDims[aDims.size - 2]
        val k = aDims[aDims.size - 1]
        val n = bDims[bDims.size - 1]
        if (bDims[bDims.size - 2] != k) return null
        val aWin = heapFloatWindow(a.data) ?: return null
        val bWin = heapFloatWindow(b.data) ?: return null

        val batchRank = maxOf(aDims.size, bDims.size) - 2
        val aLead = aDims.size - 2
        val bLead = bDims.size - 2
        val aBatch = IntArray(batchRank) { i -> if (i >= batchRank - aLead) aDims[i - (batchRank - aLead)] else 1 }
        val bBatch = IntArray(batchRank) { i -> if (i >= batchRank - bLead) bDims[i - (batchRank - bLead)] else 1 }
        val outBatch = IntArray(batchRank)
        for (i in 0 until batchRank) {
            val x = aBatch[i]
            val y = bBatch[i]
            if (x != y && x != 1 && y != 1) return null
            outBatch[i] = maxOf(x, y)
        }
        var count = 1L
        for (d in outBatch) count *= d
        if (count * m * n > Int.MAX_VALUE) return null
        val matrices = count.toInt()
        val outShape = Shape(outBatch + intArrayOf(m, n))
        val out = FloatArray(matrices * m * n)
        if (out.isEmpty() || k == 0) return floatResult(outShape, a.dtype, out)

        // Row-major strides of the two batch index spaces; a broadcast dimension contributes 0, so
        // every output index along it reads the operand's single matrix.
        val aStride = IntArray(batchRank)
        val bStride = IntArray(batchRank)
        var aStep = 1
        var bStep = 1
        for (i in batchRank - 1 downTo 0) {
            aStride[i] = if (aBatch[i] == 1) 0 else aStep
            bStride[i] = if (bBatch[i] == 1) 0 else bStep
            aStep *= aBatch[i]
            bStep *= bBatch[i]
        }
        val body = { from: Int, to: Int ->
            for (index in from until to) {
                var rest = index
                var aIndex = 0
                var bIndex = 0
                for (i in batchRank - 1 downTo 0) {
                    val d = rest % outBatch[i]
                    rest /= outBatch[i]
                    aIndex += d * aStride[i]
                    bIndex += d * bStride[i]
                }
                multiply(aWin.arr, aWin.off + aIndex * m * k, bWin.arr, bWin.off + bIndex * k * n, out, index * m * n, m, n, k)
            }
        }
        if (matrices > 1 && schedule.parallelism > 1 && count * m * n * k >= BATCHED_PARALLEL_MIN_WORK) {
            schedule.forRange(matrices, 1, body)
        } else {
            body(0, matrices)
        }
        return floatResult(outShape, a.dtype, out)
    }

    private fun <T : DType, V> matmulGeneric(
        a: Tensor<T, V>,
        b: Tensor<T, V>
    ): Tensor<T, V> {
        val aDims = a.shape.dimensions
        val bDims = b.shape.dimensions
        val aRank = aDims.size
        val bRank = bDims.size
        val aIs1D = aRank == 1
        val bIs1D = bRank == 1

        // Effective shapes (virtually unsqueeze 1D operands):
        val aEff = if (aIs1D) intArrayOf(1, aDims[0]) else aDims
        val bEff = if (bIs1D) intArrayOf(bDims[0], 1) else bDims
        val aEffRank = aEff.size
        val bEffRank = bEff.size

        val kA = aEff[aEffRank - 1]
        val kB = bEff[bEffRank - 2]
        require(kA == kB) { "Matrix multiplication shape mismatch: inner dimensions must match ($kA vs $kB)" }

        // Validate batch dims broadcastability on effective shapes (excluding last two dims)
        val maxEffRank = maxOf(aEffRank, bEffRank)
        for (i in 0 until maxEffRank - 2) {
            val aDim = if (i < aEffRank - 2) aEff[i] else 1
            val bDim = if (i < bEffRank - 2) bEff[i] else 1
            if (aDim != bDim && aDim != 1 && bDim != 1) {
                throw IllegalArgumentException("Matrix multiplication batch dimension mismatch at position $i: $aDim vs $bDim")
            }
        }

        // Compute output shape according to PyTorch rules (squeeze for 1D operands)
        val batchRank = maxEffRank - 2
        val outBatch = IntArray(batchRank) { i ->
            val aDim = if (i < aEffRank - 2) aEff[i] else 1
            val bDim = if (i < bEffRank - 2) bEff[i] else 1
            maxOf(aDim, bDim)
        }
        val m = aEff[aEffRank - 2]
        val n = bEff[bEffRank - 1]

        val outShape = when {
            aIs1D && bIs1D -> Shape(intArrayOf())
            aIs1D -> {
                val dims = IntArray(outBatch.size + 1)
                if (outBatch.isNotEmpty()) outBatch.copyInto(dims, 0)
                dims[dims.size - 1] = n
                Shape(dims)
            }
            bIs1D -> {
                val dims = IntArray(outBatch.size + 1)
                if (outBatch.isNotEmpty()) outBatch.copyInto(dims, 0)
                dims[dims.size - 1] = m
                Shape(dims)
            }
            else -> {
                val dims = IntArray(outBatch.size + 2)
                if (outBatch.isNotEmpty()) outBatch.copyInto(dims, 0)
                dims[dims.size - 2] = m
                dims[dims.size - 1] = n
                Shape(dims)
            }
        }

        fun mapBatchIndexEff(batchIdx: IntArray, effDims: IntArray): IntArray {
            val inBatchRank = effDims.size - 2
            val mapped = IntArray(inBatchRank)
            var or = batchIdx.size - 1
            var ir = inBatchRank - 1
            while (ir >= 0) {
                val inDim = effDims[ir]
                val outIndex = if (or >= 0) batchIdx[or] else 0
                mapped[ir] = if (inDim == 1) 0 else outIndex
                ir--; or--
            }
            return mapped
        }

        // Safety net for TensorData implementations whose generic per-element get() doesn't
        // return the tensor's own dtype — e.g. a packed-quant weight wrapped in a
        // PreTransposedWeight marker (PreTransposedQ4_K/Q5_K/Q6_K/...), whose delegated get()
        // surfaces the raw packed byte rather than a dequantized Float. The dispatchers above
        // this fallback (chooseQuantizedMatmulHeap et al.) now route both prefill (rank > 2) and
        // single-token decode (rank == 1) activations to the packed-quant kernels, so this should
        // no longer be hit on that path — kept as defense in depth for any other TensorData
        // implementation with the same gap, materializing the dequantized array lazily (once,
        // only if actually needed) rather than up front for every matmulGeneric call.
        var aFallback: FloatArray? = null
        var bFallback: FloatArray? = null

        fun flatIndex(dims: IntArray, indices: IntArray): Int {
            var offset = 0
            for (i in dims.indices) offset = offset * dims[i] + indices[i]
            return offset
        }

        fun floatAt(data: TensorData<T, V>, dims: IntArray, indices: IntArray, isA: Boolean): Float {
            val raw = data.get(*indices)
            if (raw is Float) return raw
            val fallback = if (isA) {
                aFallback ?: data.copyToFloatArray().also { aFallback = it }
            } else {
                bFallback ?: data.copyToFloatArray().also { bFallback = it }
            }
            return fallback[flatIndex(dims, indices)]
        }

        val outData = dataFactory.init<T, V>(outShape, a.dtype) { outIdx ->
            val (batchIdx, mIdx, nIdx) = when {
                aIs1D && bIs1D -> Triple(IntArray(0), -1, -1)
                aIs1D -> {
                    val batchLen = outIdx.size - 1
                    val batch = if (batchLen > 0) outIdx.copyOf(batchLen) else IntArray(0)
                    Triple(batch, -1, outIdx.last())
                }
                bIs1D -> {
                    val batchLen = outIdx.size - 1
                    val batch = if (batchLen > 0) outIdx.copyOf(batchLen) else IntArray(0)
                    Triple(batch, outIdx.last(), -1)
                }
                else -> {
                    val batchLen = outIdx.size - 2
                    val batch = if (batchLen > 0) outIdx.copyOf(batchLen) else IntArray(0)
                    Triple(batch, outIdx[outIdx.size - 2], outIdx[outIdx.size - 1])
                }
            }

            val aBatchIdx = mapBatchIndexEff(batchIdx, aEff)
            val bBatchIdx = mapBatchIndexEff(batchIdx, bEff)

            when (a.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    var acc = 0.0f
                    var k = 0
                    while (k < kA) {
                        val av: Float = if (aIs1D) {
                            floatAt(a.data, aDims, intArrayOf(k), isA = true)
                        } else {
                            val aIdx = IntArray(aRank)
                            if (aBatchIdx.isNotEmpty()) aBatchIdx.copyInto(aIdx)
                            aIdx[aRank - 2] = mIdx
                            aIdx[aRank - 1] = k
                            floatAt(a.data, aDims, aIdx, isA = true)
                        }
                        val bv: Float = if (bIs1D) {
                            floatAt(b.data, bDims, intArrayOf(k), isA = false)
                        } else {
                            val bIdx = IntArray(bRank)
                            if (bBatchIdx.isNotEmpty()) bBatchIdx.copyInto(bIdx)
                            bIdx[bRank - 2] = k
                            bIdx[bRank - 1] = nIdx
                            floatAt(b.data, bDims, bIdx, isA = false)
                        }
                        acc += av * bv
                        k++
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }

                sk.ainet.lang.types.Int32::class,
                sk.ainet.lang.types.Int8::class -> {
                    var acc = 0
                    var k = 0
                    while (k < kA) {
                        val av: Int = if (aIs1D) {
                            a.data.get(*intArrayOf(k)) as Int
                        } else {
                            val aIdx = IntArray(aRank)
                            if (aBatchIdx.isNotEmpty()) aBatchIdx.copyInto(aIdx)
                            aIdx[aRank - 2] = mIdx
                            aIdx[aRank - 1] = k
                            a.data.get(*aIdx) as Int
                        }
                        val bv: Int = if (bIs1D) {
                            b.data.get(*intArrayOf(k)) as Int
                        } else {
                            val bIdx = IntArray(bRank)
                            if (bBatchIdx.isNotEmpty()) bBatchIdx.copyInto(bIdx)
                            bIdx[bRank - 2] = k
                            bIdx[bRank - 1] = nIdx
                            b.data.get(*bIdx) as Int
                        }
                        acc += av * bv
                        k++
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }

                else -> throw IllegalArgumentException("Unsupported dtype for matmul: ${a.dtype}")
            }
        }
        return newTensor(outData, a.dtype, a, b)
    }

    /**
     * Weights already relayouted into kernel feed order, keyed by the identity of the packed bytes
     * they came from (#973/#1096).
     *
     * The relayout is O(bytes). Doing it inside [matmulWeightTransposed] once per weight instead of
     * once per call is what removes the per-forward copy `Linear.onForward` used to pay: a model's
     * weights are stable, so the first forward pass converts and every later one reuses. Bounded,
     * because a cache that grows without limit on a 2 GB device is its own bug; a model with more
     * than [PREPACK_CACHE_LIMIT] distinct packed weights simply converts the overflow each time,
     * which is exactly the old behaviour.
     */
    /**
     * `Wᵀ` for a **dense** 2-D float weight, materialized once per weight instead of once per call.
     *
     * `transpose` cannot hand back a view here: the kernels want the weight input-major
     * (`Fp32ViewMatmulKernel` declines anything whose `strides[0] != 1`), and no view of a
     * row-major `[out, in]` buffer has that layout — only a copy does. The copy itself is a
     * cache-hostile scatter over every element, so doing it per call is what actually costs: on
     * Gemma 4 E2B the two dense per-layer-embedding projections are transposed 70 times per token,
     * ~27M scattered element copies, and profiling attributed **84% of decode time** to those two
     * matmuls while the packed projections beside them — 8x larger — ran 22x faster.
     *
     * This is the dense counterpart of [prepackedWeights], which has cached the packed relayout
     * "once per weight instead of once per call" since #1096; the dense path simply never got the
     * same treatment. Keyed on buffer identity, so it holds only for the immutable parameter a
     * decode loop reuses; anything else falls through to a fresh transpose.
     */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> transposedDenseWeight(weight: Tensor<T, V>): Tensor<T, V>? {
        if (weight.shape.rank != 2) return null
        // Key on the TensorData itself, not a FloatArray: a weight staged by the MemorySegment
        // factory is not FloatArray-backed, and that is precisely the case that hurts most —
        // `transpose` then falls all the way to its generic per-element fallback.
        val source: Any = weight.data
        transposedDenseWeights.firstOrNull { it.first === source }?.let { return it.second as Tensor<T, V> }
        // Materialize onto the HEAP, not through `transpose`/`dataFactory`. Two reasons: a
        // MemorySegment-backed dense weight sends `transpose` to its generic per-element fallback,
        // and — the bigger one — the vectorized FP32 kernels only accept heap `FloatArray`
        // operands, so a segment-backed transpose is condemned to the decoding reference kernel
        // afterwards. Since the cache pays for one copy anyway, it may as well land where the fast
        // kernels can read it.
        val transposed = heapTransposeFp32(weight) ?: transpose(weight)
        if (transposedDenseWeights.size >= TRANSPOSED_DENSE_CACHE_LIMIT) transposedDenseWeights.removeAt(0)
        transposedDenseWeights.add(Pair(source, transposed as Tensor<*, *>))
        return transposed
    }

    /** `Wᵀ` as a heap-backed dense FP32 tensor, or null when [weight] is not dense FP32. */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> heapTransposeFp32(weight: Tensor<T, V>): Tensor<T, V>? {
        if (weight.dtype != FP32::class) return null
        val rows = weight.shape[0]
        val cols = weight.shape[1]
        val src = runCatching { weight.data.copyToFloatArray() }.getOrNull() ?: return null
        if (src.size != rows * cols) return null
        val out = FloatArray(src.size)
        for (r in 0 until rows) {
            val base = r * cols
            for (c in 0 until cols) out[c * rows + r] = src[base + c]
        }
        return newTensor(
            sk.ainet.lang.tensor.data.DenseFloatArrayTensorData<T>(Shape(cols, rows), out)
                as sk.ainet.lang.tensor.data.TensorData<T, V>,
            weight.dtype,
            weight,
        )
    }

    private val transposedDenseWeights: MutableList<Pair<Any, Tensor<*, *>>> = mutableListOf()

    /** Big enough for a deep model's dense projections (Gemma 4 E2B has 70) without unbounded growth. */
    private val TRANSPOSED_DENSE_CACHE_LIMIT: Int = 256

    private val prepackedWeights: MutableList<Pair<ByteArray, TensorView>> = mutableListOf()

    /** How many relayouted weights to keep; beyond this the oldest is dropped and reconverted on demand. */
    private val PREPACK_CACHE_LIMIT: Int = 64

    /**
     * `x · Wᵀ` with the weight as `[out, in]` — the primitive, and the way out of the per-forward
     * copy (#973 "the deeper semantic problem", #1096).
     *
     * For a block-quantized weight this relayouts **once** and reuses the result; for anything else
     * it is the ordinary `matmul(x, transpose(w))`, which for dense data is a free shape swap.
     */
    /**
     * The weight behind a `Wᵀ` marker (#1108), or `null` when [b] is an ordinary operand.
     *
     * `protected` because every `matmul` override has to consult it *before* its own fast paths:
     * the marker reports no packed storage by design, so any check that asks "is this packed?"
     * gets the wrong answer and a dense path would read the packed payload as floats.
     */
    protected fun <T : DType, V> untransposedWeight(b: Tensor<T, V>): Tensor<T, V>? {
        val weight = b.data.transposeOf ?: return null
        return newTensor(weight, b.dtype, b)
    }

    @Suppress("UNCHECKED_CAST")
    override fun <T : DType, V> matmulWeightTransposed(x: Tensor<T, V>, weight: Tensor<T, V>): Tensor<T, V> {
        if (weight.shape.rank != 2 || !isHeapPackedWeight(weight.data)) {
            // Dense weight. A heap FP32 `[out, in]` matrix is already the layout a row-dot wants —
            // every output is one contiguous dot product — so a tier without a vectorised `[k, n]`
            // kernel computes the product in place (SKEEP-007 §T0.2) instead of paying a scattered
            // transpose copy per weight and caching it (~0.5 GB for a 22-layer encoder). The JVM
            // and Apple tiers keep the cached transpose: their `[k, n]` kernels are the fast path.
            if (preferDirectWeightTransposed()) {
                matmulDenseWeightTransposedDirect(x, weight)?.let { return it }
            }
            return matmul(x, transposedDenseWeight(weight) ?: transpose(weight))
        }
        // Packed weight (SKEEP-007 §T0.1). The kernel is looked up by the key of the two views —
        // their formats and layouts — never by the weight's class (SKEEP-003, #1507). In order:
        //  1. a kernel registered for the weight as it lies: the JVM FFM, Android JNI and browser
        //     packs read the canonical row-major order natively (#1124), and a weight the loader
        //     already stored in feed order (#1120) is an exact hit for the packed kernels;
        //  2. the one-time, cached relayout into kernel feed order, when a feed-order kernel is
        //     registered for this encoding — the scalar packed kernels every target carries;
        //  3. the decoding reference kernel through views — correct for any encoding, ~1000× slower,
        //     and the last resort rather than the default.
        // A tier whose feed-order kernels are its fastest ([preferFeedOrderPackedKernels], the JVM)
        // takes step 2 before step 1.
        val wView = weight.data.view
        if (wView != null) {
            val feedOrderFirst = preferFeedOrderPackedKernels()
            if (feedOrderFirst) matmulPackedFeedOrder(x, wView, weight)?.let { return it }
            matmulPackedExact(x, wView, weight)?.let { return it }
            if (!feedOrderFirst) matmulPackedFeedOrder(x, wView, weight)?.let { return it }
        }
        matmulWeightTransposedViaViews(x, weight)?.let { return it }
        return matmulGeneric(x, transpose(weight))
    }

    /**
     * Whether a dense `[out, in]` FP32 weight is multiplied in place by [matmulDenseWeightTransposedDirect]
     * (`true`, the common default) or transposed once and handed to `matmul` (the JVM and Apple
     * tiers, whose `[k, n]` kernels are vectorised). SKEEP-007 §T0.2.
     */
    protected open fun preferDirectWeightTransposed(): Boolean = true

    /**
     * [wView] in kernel feed order, permuted once and cached by the identity of its bytes
     * ([prepackedWeights]); `null` when the bytes are not a whole heap array.
     */
    private fun cachedFeedOrderView(wView: TensorView): TensorView? {
        if (wView.layout.blockOrder == BlockOrder.INPUT_BLOCK_MAJOR) return wView
        val source = wholeHeapBytes(wView) ?: return null
        prepackedWeights.firstOrNull { it.first === source }?.let { return it.second }
        val relayouted = prepackFeedOrder(wView) ?: return null
        if (prepackedWeights.size >= PREPACK_CACHE_LIMIT) prepackedWeights.removeAt(0)
        prepackedWeights.add(Pair(source, relayouted))
        return relayouted
    }

    /**
     * `x · Wᵀ` for a heap FP32 `[out, in]` weight computed straight from the weight's own rows
     * (SKEEP-007 §T0.2): every output is a contiguous dot product, four weight rows and four
     * activation rows per tile so the weight is streamed once per four activation rows instead of
     * once per row. Each output accumulates its products in ascending `p` in one accumulator, so the
     * result is bit-identical to the transpose-then-`matmul` path it replaces. `null` when either
     * operand is not heap FP32.
     */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> matmulDenseWeightTransposedDirect(x: Tensor<T, V>, weight: Tensor<T, V>): Tensor<T, V>? {
        if (x.dtype != FP32::class || weight.dtype != FP32::class || x.rank < 1) return null
        val wWin = floatWindowOf(weight) ?: return null
        val xWin = floatWindowOf(x) ?: return null
        val n = weight.shape[0]
        val k = weight.shape[1]
        if (x.shape.dimensions.last() != k) return null
        val m = if (k == 0) 0 else x.shape.volume / k
        val out = FloatArray(m * n)
        val kernel = if (m.toLong() * n * k >= PROVIDER_MATMUL_MIN_WORK) providerMatmulWtKernel() else null
        KernelProfile.timeFp32 {
            if (kernel != null) kernel.matmulWt(xWin.arr, xWin.off, wWin.arr, wWin.off, out, 0, m, n, k)
            else denseRowDotTiled(xWin.arr, xWin.off, wWin.arr, wWin.off, out, m, n, k)
        }
        val outShape = if (x.rank == 1) Shape(n) else Shape(*(x.shape.dimensions.copyOf(x.rank - 1) + n))
        val outData = dataFactory.adoptFloatArray<T, Float>(outShape, x.dtype, out) as sk.ainet.lang.tensor.data.TensorData<T, V>
        return newTensor(outData, x.dtype, x, weight)
    }

    /**
     * `x · Wᵀ` with [weight] as `[out, in]`, computed by decoding through views (#1124).
     *
     * Correct for any packed encoding, because the reference kernel reads through the decoding
     * `get()`; slower than a packed kernel, which is why [DefaultCpuOpsJvm] overrides this with the
     * relayout-and-cache path its vectorized kernels can use. `null` when the operands cannot
     * describe themselves as views.
     */
    @Suppress("UNCHECKED_CAST")
    protected fun <T : DType, V> matmulWeightTransposedViaViews(x: Tensor<T, V>, weight: Tensor<T, V>): Tensor<T, V>? {
        if (x.dtype != FP32::class) return null
        val xView = heapPreferredView(x.data) ?: return null
        val wView = weight.data.view ?: return null
        val (xNorm, leading) = try {
            sk.ainet.backend.api.kernel.KernelDispatch.normalizeActivation(xView)
        } catch (_: IllegalArgumentException) {
            return null
        }
        val m = xNorm.shape[0]
        val k = xNorm.shape[1]
        val n = wView.shape[0]                       // weight is [out, in]; the dispatcher wants it that way
        if (k != wView.shape[1]) return null
        val outArray = FloatArray(m * n)
        val outView = sk.ainet.lang.memory.TensorView.dense(
            sk.ainet.lang.memory.Storage.Heap.wrap(outArray), Shape(m, n), FP32,
        )
        sk.ainet.backend.api.kernel.KernelDispatch.matmul(xNorm, wView, outView, dispatchScope())
        val outShape = when {
            x.shape.rank == 1 -> Shape(n)
            leading.isEmpty() -> Shape(m, n)
            else -> Shape(*(leading + n))
        }
        val outData = dataFactory.adoptFloatArray<T, Float>(outShape, x.dtype, outArray) as sk.ainet.lang.tensor.data.TensorData<T, V>
        return newTensor(outData, x.dtype, x, weight)
    }


    /**
     * The block-grid permutation that used to live in `transpose` (#973/#1096).
     *
     * The packed matmul kernels read `packedData` as **input-block-major** —
     * `(blockIdx * outputDim + o)`, every output row's block for one input block contiguous —
     * whatever shape the tensor declares. Canonical packed storage, as loaded from a GGUF or built
     * by any row-major producer, is the other order. The two coincide only at one block per row, so
     * for a real weight a bare shape relabel hands the kernel bytes in the wrong physical order and
     * it reads garbage without failing (#968, and downstream SKaiNET-transformers#307).
     *
     * So this is a real O(bytes) permutation, and [matmulWeightTransposed] runs it **once** per
     * weight rather than once per call — which is the difference #1096 exists to make.
     *
     * @return the relayouted weight, or `null` for a data type with no packed relayout
     */
    /** The heap packed data types whose kernels read input-block-major bytes. */
    protected fun isHeapPackedWeight(data: sk.ainet.lang.tensor.data.TensorData<*, *>): Boolean =
        // Any block-packed weight, read off the view's layout rather than off the class (#1507), and
        // not an enumeration of formats (#1136 physiology: kernels are selected by the weight's
        // storage format, and so is the Wᵀ-marker path that reaches them). A hardcoded Q-list
        // silently excluded the ternary types, so `transpose` dense-copied them through a decoding
        // get() that returns CODES, not values. The JVM tier keeps its own narrower list
        // (isHeapPackedWeightForJvm) for the formats its relayout-and-cache kernels actually read;
        // everything else lands in matmulWeightTransposedViaViews, which serves any encoding
        // through KernelDispatch.
        // Dense heap floats say so in two reads; only other data pays for the view.
        data.heapFloats == null && data.view?.layout?.blocked == true

    /**
     * The block relayout by its own name (#973/#1096) — what `transpose` used to do to a packed
     * weight, for the callers that genuinely want the permuted bytes rather than a product.
     *
     * Prefer [matmulWeightTransposed], which does this once per weight instead of once per call.
     *
     * @throws UnsupportedOperationException for a data type with no packed relayout
     */
    override fun <T : DType, V> relayoutPackedWeightForKernels(weight: Tensor<T, V>): Tensor<T, V> =
        transposePackedWeight(weight)
            ?: throw UnsupportedOperationException(
                "no packed relayout for ${weight.data::class.simpleName}",
            )

    /**
     * The canonical packed [tensor] permuted into kernel feed order, as the `[in, out]` label the
     * kernels take; `null` when [tensor] is not a heap block-packed weight with a block class.
     */
    @Suppress("UNCHECKED_CAST")
    private fun <T : DType, V> transposePackedWeight(tensor: Tensor<T, V>): Tensor<T, V>? {
        if (tensor.shape.rank != 2) return null
        val view = tensor.data.view ?: return null
        if (!view.layout.blocked) return null
        val feedOrder = prepackFeedOrder(view) ?: return null
        val bytes = wholeHeapBytes(feedOrder) ?: return null
        val relabelled = packedBlockTensorData(
            view.format.encoding, Shape(tensor.shape[1], tensor.shape[0]), bytes,
            BlockOrder.INPUT_BLOCK_MAJOR, blockAxis = 0,
        ) ?: return null
        return newTensor(relabelled as TensorData<T, V>, tensor.dtype, tensor)
    }

    /** The byte array behind [view] when the view covers the whole of a heap array, else `null`. */
    private fun wholeHeapBytes(view: TensorView): ByteArray? {
        val heap = view.storage as? Storage.Heap ?: return null
        val bytes = heap.bytes ?: return null
        if (heap.arrayOffset != 0 || view.layout.offsetElements != 0L) return null
        return bytes
    }

    /**
     * [view] with its blocks in kernel feed order: the view itself when it already is, a permuted
     * copy otherwise. `null` when the bytes are not on the heap.
     *
     * @throws IllegalArgumentException when the weight's rows are not whole blocks
     */
    private fun prepackFeedOrder(view: TensorView): TensorView? {
        if (view.shape.rank != 2) return null
        if (view.storage !is Storage.Heap) return null
        val blockSize = view.decoderOrNull()?.blockSize ?: return null
        val cols = view.shape[1]
        require(cols % blockSize == 0) {
            "${view.format.encoding.name} transpose: inputDim $cols is not a multiple of the block size $blockSize " +
                "— packed weight is not row-block-aligned, cannot compute a physical block-grid transpose"
        }
        return view.prepack(BlockOrder.INPUT_BLOCK_MAJOR)
    }

    /** Writes the transpose of the `[rows, cols]` matrix that starts at [base] in [src] to [out]. */
    private fun transposeRows(src: FloatArray, base: Int, rows: Int, cols: Int, out: FloatArray) {
        for (r in 0 until rows) {
            val rowStart = base + r * cols
            for (c in 0 until cols) {
                out[c * rows + r] = src[rowStart + c]
            }
        }
    }

    /**
     * The transpose of rank-2 narrow-float [data] as ordinary row-major data over the same bytes,
     * when the data is stored input-major: its view is strided, and the view's transpose is the
     * whole heap byte array, gap-free. `null` for everything else.
     */
    private fun narrowFloatTransposeInPlace(data: TensorData<*, *>): TensorData<*, *>? {
        if (data.heapFloats != null) return null
        val view = data.view ?: return null
        if (view.format.encoding != NARROW_FLOAT_ENCODING || view.isContiguous) return null
        val codec = when (view.format.dtype) {
            sk.ainet.lang.types.FP16 -> sk.ainet.lang.types.Fp16Codec
            sk.ainet.lang.types.BF16 -> sk.ainet.lang.types.Bf16Codec
            else -> return null
        }
        val transposed = view.transpose()
        if (!transposed.isContiguous || transposed.layout.offsetElements != 0L) return null
        val heap = transposed.storage as? Storage.Heap ?: return null
        val bytes = heap.bytes ?: return null
        if (heap.arrayOffset != 0) return null
        return sk.ainet.lang.tensor.data.NarrowFloatDenseTensorData(transposed.shape, bytes, codec)
    }

    private val NARROW_FLOAT_ENCODING: sk.ainet.lang.tensor.storage.TensorEncoding =
        sk.ainet.lang.tensor.storage.TensorEncoding.Dense(2)

    @TensorOp()
    override fun <T : DType, V> transpose(tensor: Tensor<T, V>): Tensor<T, V> {
        val rank = tensor.shape.rank
        require(rank >= 2) { "Transpose requires at least 2 dimensions" }
        val rows = tensor.shape[rank - 2]
        val cols = tensor.shape[rank - 1]

        // Transposing a transposed weight is the weight (#1108). Restoring this involution is half
        // the point of the marker: `w.t().t()` has not been `w` for as long as packed data existed.
        val untransposed = tensor.data.transposeOf
        if (untransposed != null) {
            return newTensor(untransposed, tensor.dtype, tensor)
        }

        // Only the *heap* packed types, whose kernels read input-block-major bytes. The
        // MemorySegment tier reads canonical bytes, so for those a shape swap is genuinely correct
        // and stays where it is — census contradiction #3, now stated instead of implied.
        val heapPacked = rank == 2 && isHeapPackedWeight(tensor.data)
        if (heapPacked) {
            // Transposing block-quantized bytes is still not a representable operation (#973):
            // blocks quantize runs along the input dimension, so a real transpose needs
            // requantization. #1096 answered that by making `x · Wᵀ` a primitive and having this
            // throw; #1108 keeps the primitive and drops the throw, because refusing here forced
            // the *caller* to know how the weight was stored — which depends on the file loaded and
            // the device it runs on, not on the model.
            //
            // So this returns `Wᵀ` as an unmaterialized marker instead. It carries no `packedData`,
            // so no kernel can read the bytes through it as if they were the transpose's; `matmul`
            // recognises it and asks `matmulWeightTransposed` for the product, which relayouts
            // properly and once per weight. That is the distinction from the relabel this replaced.
            return newTensor(TransposedWeightTensorData(tensor.data), tensor.dtype, tensor)
        }

        // Narrow floats (FP16/BF16) relaid input-major at load are a *view* rewrap, not a packed
        // relayout: the transpose is the same buffer read with the other shape's strides, which is
        // what lets a KEEP_NATIVE weight survive Linear's weight handling and reach the narrow
        // matmul kernel (#888). Only the block-quantized types are refused above (#973).
        // Recognised by the view (SKEEP-003, #1507): two-byte floats whose transpose is the heap
        // buffer as it lies.
        if (rank == 2) {
            val narrow = narrowFloatTransposeInPlace(tensor.data)
            if (narrow != null) {
                @Suppress("UNCHECKED_CAST")
                return newTensor(narrow as TensorData<T, V>, tensor.dtype, tensor)
            }
        }

        // Fast path: 2D float tensor — direct buffer swap
        val window = if (rank == 2) heapFloatWindow(tensor.data) else null
        if (window != null) {
            val out = FloatArray(rows * cols)
            transposeRows(window.arr, window.off, rows, cols, out)
            @Suppress("UNCHECKED_CAST")
            val outData = dataFactory.adoptFloatArray<T, Float>(Shape(cols, rows), tensor.dtype, out) as sk.ainet.lang.tensor.data.TensorData<T, V>
            return newTensor(outData, tensor.dtype, tensor)
        }

        // Int64 and Int32 matrices: the same swap over a `LongArray` or an `IntArray`.
        val longs = if (rank == 2) int64Window(tensor) else null
        if (longs != null) {
            return longResult(Shape(cols, rows), tensor.dtype, transposeLongs(longs.arr, longs.off, rows, cols), tensor)
        }
        val ints = if (rank == 2) int32Window(tensor) else null
        if (ints != null) {
            return intResult(Shape(cols, rows), tensor.dtype, transposeInts(ints.arr, ints.off, rows, cols), tensor)
        }

        // Generic fallback
        val outDims = tensor.shape.dimensions.copyOf()
        outDims[rank - 1] = rows
        outDims[rank - 2] = cols
        val outShape = Shape(outDims)
        val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { outIdx ->
            val inIdx = outIdx.copyOf()
            inIdx[rank - 2] = outIdx[rank - 1]
            inIdx[rank - 1] = outIdx[rank - 2]
            tensor.data.get(*inIdx)
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> permute(tensor: Tensor<T, V>, axes: IntArray): Tensor<T, V> {
        val rank = tensor.shape.rank
        require(axes.size == rank) {
            "permute: axes length ${axes.size} must match tensor rank $rank"
        }
        val seen = BooleanArray(rank)
        for (a in axes) {
            require(a in 0 until rank) { "permute: axis $a out of range [0, $rank)" }
            require(!seen[a]) { "permute: axis $a appears more than once in ${axes.toList()}" }
            seen[a] = true
        }

        val inDims = tensor.shape.dimensions
        val outDims = IntArray(rank) { i -> inDims[axes[i]] }
        val outShape = Shape(outDims)

        // Identity permute: no copy of the data, but a tensor of its own. Returning the input itself
        // made the result and the input one node for a gradient tape, and the backward pass then
        // added the gradient to it twice (found by TS-020 of skainet-ground-truth, #1639).
        var isIdentity = true
        for (i in 0 until rank) if (axes[i] != i) { isIdentity = false; break }
        if (isIdentity) return newTensor(tensor.data, tensor.dtype, tensor)

        // Row-major strides for input and output. inStrides[k] is the
        // distance in the source buffer between consecutive indices on
        // input axis k.
        val inStrides = IntArray(rank).also { s ->
            s[rank - 1] = 1
            for (i in rank - 2 downTo 0) s[i] = s[i + 1] * inDims[i + 1]
        }
        // Int64 and Int32: the odometer of the float path below, over a `LongArray` or an `IntArray`.
        val longs = int64Window(tensor)
        if (longs != null) {
            val srcStride = IntArray(rank) { i -> inStrides[axes[i]] }
            return longResult(outShape, tensor.dtype, permuteLongs(longs.arr, longs.off, outDims, srcStride), tensor)
        }
        val ints = int32Window(tensor)
        if (ints != null) {
            val srcStride = IntArray(rank) { i -> inStrides[axes[i]] }
            return intResult(outShape, tensor.dtype, permuteInts(ints.arr, ints.off, outDims, srcStride), tensor)
        }
        // Fast path: source is a contiguous FloatArray.
        val window = heapFloatWindow(tensor.data)
        if (window != null) {
            val srcBuf = window.arr
            val total = outShape.volume
            val out = FloatArray(total)
            if (total > 0) {
                // The output in order, with the source offset kept by an odometer over all output
                // axes but the last (#1639). Along the last output axis the source moves by one
                // fixed stride, so the inner loop is a strided copy, without a division per element.
                val srcStride = IntArray(rank) { i -> inStrides[axes[i]] }
                val last = outDims[rank - 1]
                val lastStride = srcStride[rank - 1]
                val outIdx = IntArray(rank)
                var src = window.off
                var o = 0
                while (o < total) {
                    if (lastStride == 1) {
                        srcBuf.copyInto(out, o, src, src + last)
                    } else {
                        for (i in 0 until last) out[o + i] = srcBuf[src + i * lastStride]
                    }
                    o += last
                    var d = rank - 2
                    while (d >= 0) {
                        outIdx[d]++
                        src += srcStride[d]
                        if (outIdx[d] < outDims[d]) break
                        src -= srcStride[d] * outDims[d]
                        outIdx[d] = 0
                        d--
                    }
                }
            }
            @Suppress("UNCHECKED_CAST")
            val outData = dataFactory.adoptFloatArray<T, Float>(outShape, tensor.dtype, out)
                as sk.ainet.lang.tensor.data.TensorData<T, V>
            return newTensor(outData, tensor.dtype, tensor)
        }

        // Generic fallback: defer to dataFactory.init with element access.
        val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { outIdx ->
            val inIdx = IntArray(rank)
            for (i in 0 until rank) inIdx[axes[i]] = outIdx[i]
            tensor.data.get(*inIdx)
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /**
     * A convolution of dense FP32 tensors on the heap, through a kernel over their arrays (#1776):
     * [kernel] computes the output channels `[from, to)` into a zeroed array, and the channels are
     * split over the [schedule] when there is enough work. [workPerElement] is the number of
     * multiplications that one output element takes. `null` for any other element type, for data
     * that is not an array on the heap and for an output without elements: the caller then goes
     * element by element.
     */
    private inline fun <T : DType, V> floatConvolution(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        outShape: Shape,
        outChannels: Int,
        workPerElement: Long,
        crossinline kernel: (x: FloatWindow, w: FloatWindow, b: FloatWindow?, out: FloatArray, from: Int, to: Int) -> Unit,
    ): Tensor<T, V>? {
        if (input.dtype != sk.ainet.lang.types.FP32::class || outShape.volume == 0) return null
        val x = heapFloatWindow(input.data) ?: return null
        val w = heapFloatWindow(weight.data) ?: return null
        val b = if (bias == null) null else heapFloatWindow(bias.data) ?: return null
        val out = FloatArray(outShape.volume)
        val body = { from: Int, to: Int -> kernel(x, w, b, out, from, to) }
        if (outChannels > 1 && schedule.parallelism > 1 && outShape.volume * workPerElement >= BATCHED_PARALLEL_MIN_WORK) {
            schedule.forRange(outChannels, 1, body)
        } else {
            body(0, outChannels)
        }
        return if (bias != null) floatResult(outShape, input.dtype, out, input, weight, bias)
        else floatResult(outShape, input.dtype, out, input, weight)
    }

    @TensorOp()
    override fun <T : DType, V> conv2d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        dilation: Pair<Int, Int>,
        groups: Int
    ): Tensor<T, V> {
        convByProvider(input, weight, bias, 2, intArrayOf(stride.first, stride.second), intArrayOf(padding.first, padding.second), intArrayOf(dilation.first, dilation.second), groups)?.let { return it }
        // Validate shapes
        require(input.rank == 4) { "conv2d: input must be 4D (N, C_in, H, W), got ${input.shape.dimensions.contentToString()}" }
        require(weight.rank == 4) { "conv2d: weight must be 4D (C_out, C_in/groups, kH, kW), got ${weight.shape.dimensions.contentToString()}" }
        require(groups >= 1) { "conv2d: groups must be >= 1" }
        require(input.dtype == weight.dtype) { "conv2d: dtype mismatch between input and weight: ${input.dtype} vs ${weight.dtype}" }
        bias?.let { require(it.dtype == input.dtype) { "conv2d: dtype mismatch for bias" } }

        val n = input.shape[0]
        val cIn = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]

        val cOut = weight.shape[0]
        val cInPerGroup = weight.shape[1]
        val kH = weight.shape[2]
        val kW = weight.shape[3]

        require(cIn % groups == 0) { "conv2d: input channels ${cIn} not divisible by groups ${groups}" }
        require(cOut % groups == 0) { "conv2d: output channels ${cOut} not divisible by groups ${groups}" }
        require(cInPerGroup == cIn / groups) { "conv2d: weight input channels ${cInPerGroup} must equal C_in/groups ${cIn / groups}" }

        val (sH, sW) = stride
        val (pH, pW) = padding
        val (dH, dW) = dilation

        fun outDim(inDim: Int, k: Int, s: Int, p: Int, d: Int): Int {
            return ((inDim + 2 * p - d * (k - 1) - 1) / s) + 1
        }
        val outH = outDim(inH, kH, sH, pH, dH)
        val outW = outDim(inW, kW, sW, pW, dW)
        require(outH >= 0 && outW >= 0) { "conv2d: computed negative output shape (H=${outH}, W=${outW})" }

        // Validate bias shape if provided (accept [C_out] or [1,C_out,1,1])
        if (bias != null) {
            when (bias.rank) {
                1 -> require(bias.shape[0] == cOut) { "conv2d: bias shape must be [C_out], got ${bias.shape.dimensions.contentToString()}" }
                4 -> {
                    require(bias.shape[0] == 1 && bias.shape[1] == cOut && bias.shape[2] == 1 && bias.shape[3] == 1) {
                        "conv2d: bias shape must be [1,C_out,1,1] when 4D, got ${bias.shape.dimensions.contentToString()}"
                    }
                }
                else -> error("conv2d: unsupported bias rank ${bias.rank}")
            }
        }

        val outShape = Shape(n, cOut, outH, outW)
        floatConvolution(input, weight, bias, outShape, cOut, cInPerGroup.toLong() * kH * kW) { x, w, b, out, from, to ->
            Conv2dKernel.run(
                x.arr, x.off, n, cIn, inH, inW, w.arr, w.off, cOut, kH, kW, b?.arr, b?.off ?: 0,
                sH, sW, pH, pW, dH, dW, groups, outH, outW, out, from, to,
            )
        }?.let { return it }
        val outData = dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
            val bIdx = outIdx[0]
            val oc = outIdx[1]
            val oh = outIdx[2]
            val ow = outIdx[3]

            when (input.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    var acc = 0.0f
                    val groupIdx = (oc * groups) / cOut
                    val inCStart = groupIdx * cInPerGroup
                    val inCEnd = inCStart + cInPerGroup
                    val hBase = oh * sH - pH
                    val wBase = ow * sW - pW

                    var ic = inCStart
                    while (ic < inCEnd) {
                        val kc = ic - inCStart
                        var kh = 0
                        while (kh < kH) {
                            val ih = hBase + kh * dH
                            if (ih >= 0 && ih < inH) {
                                var kw = 0
                                while (kw < kW) {
                                    val iw = wBase + kw * dW
                                    if (iw >= 0 && iw < inW) {
                                        val vIn = input.data.get(bIdx, ic, ih, iw) as Float
                                        val vW = weight.data.get(oc, kc, kh, kw) as Float
                                        acc += vIn * vW
                                    }
                                    kw++
                                }
                            }
                            kh++
                        }
                        ic++
                    }
                    if (bias != null) {
                        val b = when (bias.rank) {
                            1 -> bias.data.get(oc) as Float
                            4 -> bias.data.get(0, oc, 1 - 1, 1 - 1) as Float // [1, C_out, 1, 1]
                            else -> 0.0f
                        }
                        acc += b
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    var acc = 0
                    val groupIdx = (oc * groups) / cOut
                    val inCStart = groupIdx * cInPerGroup
                    val inCEnd = inCStart + cInPerGroup
                    val hBase = oh * sH - pH
                    val wBase = ow * sW - pW

                    var ic = inCStart
                    while (ic < inCEnd) {
                        val kc = ic - inCStart
                        var kh = 0
                        while (kh < kH) {
                            val ih = hBase + kh * dH
                            if (ih >= 0 && ih < inH) {
                                var kw = 0
                                while (kw < kW) {
                                    val iw = wBase + kw * dW
                                    if (iw >= 0 && iw < inW) {
                                        val vIn = input.data.get(bIdx, ic, ih, iw) as Int
                                        val vW = weight.data.get(oc, kc, kh, kw) as Int
                                        acc += vIn * vW
                                    }
                                    kw++
                                }
                            }
                            kh++
                        }
                        ic++
                    }
                    if (bias != null) {
                        val b = when (bias.rank) {
                            1 -> bias.data.get(oc) as Int
                            4 -> bias.data.get(0, oc, 0, 0) as Int
                            else -> 0
                        }
                        acc += b
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for conv2d: ${input.dtype}")
            }
        }
        return if (bias != null) {
            newTensor(outData, input.dtype, input, weight, bias)
        } else {
            newTensor(outData, input.dtype, input, weight)
        }
    }

    @TensorOp()
    override fun <T : DType, V> conv1d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Int,
        padding: Int,
        dilation: Int,
        groups: Int
    ): Tensor<T, V> {
        convByProvider(input, weight, bias, 1, intArrayOf(stride), intArrayOf(padding), intArrayOf(dilation), groups)?.let { return it }
        // Validate shapes
        require(input.rank == 3) { "conv1d: input must be 3D (N, C_in, L), got ${input.shape.dimensions.contentToString()}" }
        require(weight.rank == 3) { "conv1d: weight must be 3D (C_out, C_in/groups, K), got ${weight.shape.dimensions.contentToString()}" }
        require(groups >= 1) { "conv1d: groups must be >= 1" }
        require(input.dtype == weight.dtype) { "conv1d: dtype mismatch between input and weight: ${input.dtype} vs ${weight.dtype}" }
        bias?.let { require(it.dtype == input.dtype) { "conv1d: dtype mismatch for bias" } }

        val n = input.shape[0]
        val cIn = input.shape[1]
        val inL = input.shape[2]

        val cOut = weight.shape[0]
        val cInPerGroup = weight.shape[1]
        val kL = weight.shape[2]

        require(cIn % groups == 0) { "conv1d: input channels ${cIn} not divisible by groups ${groups}" }
        require(cOut % groups == 0) { "conv1d: output channels ${cOut} not divisible by groups ${groups}" }
        require(cInPerGroup == cIn / groups) { "conv1d: weight input channels ${cInPerGroup} must equal C_in/groups ${cIn / groups}" }

        fun outDim(inDim: Int, k: Int, s: Int, p: Int, d: Int): Int {
            return ((inDim + 2 * p - d * (k - 1) - 1) / s) + 1
        }
        val outL = outDim(inL, kL, stride, padding, dilation)
        require(outL >= 0) { "conv1d: computed negative output length (L=${outL})" }

        // Validate bias shape if provided
        if (bias != null) {
            when (bias.rank) {
                1 -> require(bias.shape[0] == cOut) { "conv1d: bias shape must be [C_out], got ${bias.shape.dimensions.contentToString()}" }
                3 -> {
                    require(bias.shape[0] == 1 && bias.shape[1] == cOut && bias.shape[2] == 1) {
                        "conv1d: bias shape must be [1,C_out,1] when 3D, got ${bias.shape.dimensions.contentToString()}"
                    }
                }
                else -> error("conv1d: unsupported bias rank ${bias.rank}")
            }
        }

        val outShape = Shape(n, cOut, outL)
        // One row of a map: the kernel of conv2d, with the same order of the terms (#1776).
        floatConvolution(input, weight, bias, outShape, cOut, cInPerGroup.toLong() * kL) { x, w, b, out, from, to ->
            Conv2dKernel.run(
                x.arr, x.off, n, cIn, 1, inL, w.arr, w.off, cOut, 1, kL, b?.arr, b?.off ?: 0,
                1, stride, 0, padding, 1, dilation, groups, 1, outL, out, from, to,
            )
        }?.let { return it }
        val outData = dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
            val bIdx = outIdx[0]
            val oc = outIdx[1]
            val ol = outIdx[2]

            when (input.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    var acc = 0.0f
                    val groupIdx = (oc * groups) / cOut
                    val inCStart = groupIdx * cInPerGroup
                    val inCEnd = inCStart + cInPerGroup
                    val lBase = ol * stride - padding

                    var ic = inCStart
                    while (ic < inCEnd) {
                        val kc = ic - inCStart
                        var kl = 0
                        while (kl < kL) {
                            val il = lBase + kl * dilation
                            if (il >= 0 && il < inL) {
                                val vIn = input.data.get(bIdx, ic, il) as Float
                                val vW = weight.data.get(oc, kc, kl) as Float
                                acc += vIn * vW
                            }
                            kl++
                        }
                        ic++
                    }
                    if (bias != null) {
                        val b = when (bias.rank) {
                            1 -> bias.data.get(oc) as Float
                            3 -> bias.data.get(0, oc, 0) as Float
                            else -> 0.0f
                        }
                        acc += b
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    var acc = 0
                    val groupIdx = (oc * groups) / cOut
                    val inCStart = groupIdx * cInPerGroup
                    val inCEnd = inCStart + cInPerGroup
                    val lBase = ol * stride - padding

                    var ic = inCStart
                    while (ic < inCEnd) {
                        val kc = ic - inCStart
                        var kl = 0
                        while (kl < kL) {
                            val il = lBase + kl * dilation
                            if (il >= 0 && il < inL) {
                                val vIn = input.data.get(bIdx, ic, il) as Int
                                val vW = weight.data.get(oc, kc, kl) as Int
                                acc += vIn * vW
                            }
                            kl++
                        }
                        ic++
                    }
                    if (bias != null) {
                        val b = when (bias.rank) {
                            1 -> bias.data.get(oc) as Int
                            3 -> bias.data.get(0, oc, 0) as Int
                            else -> 0
                        }
                        acc += b
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for conv1d: ${input.dtype}")
            }
        }
        return if (bias != null) {
            newTensor(outData, input.dtype, input, weight, bias)
        } else {
            newTensor(outData, input.dtype, input, weight)
        }
    }

    override fun <T : DType, V> convTranspose1d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Int,
        padding: Int,
        outputPadding: Int,
        dilation: Int,
        groups: Int
    ): Tensor<T, V> {
        // input: [batch, C_in, L]; weight: [C_in, C_out/groups, K] (PyTorch ConvTranspose1d layout).
        require(input.rank == 3) { "convTranspose1d: input must be 3D (N, C_in, L), got ${input.shape.dimensions.contentToString()}" }
        require(weight.rank == 3) { "convTranspose1d: weight must be 3D (C_in, C_out/groups, K), got ${weight.shape.dimensions.contentToString()}" }
        require(groups >= 1) { "convTranspose1d: groups must be >= 1" }
        require(input.dtype == weight.dtype) { "convTranspose1d: dtype mismatch between input and weight: ${input.dtype} vs ${weight.dtype}" }
        bias?.let { require(it.dtype == input.dtype) { "convTranspose1d: dtype mismatch for bias" } }
        // #1421: the same dtypes as conv1d. The float family reads and writes Float values, Int32 Int;
        // anything else is rejected here instead of failing on a cast inside the loop.
        val floatFamily = input.dtype == sk.ainet.lang.types.FP32::class ||
            input.dtype == sk.ainet.lang.types.FP16::class ||
            input.dtype == sk.ainet.lang.types.BF16::class
        require(floatFamily || input.dtype == sk.ainet.lang.types.Int32::class) {
            "Unsupported dtype for convTranspose1d: ${input.dtype}"
        }

        val batch = input.shape[0]
        val inChannels = input.shape[1]
        val inLength = input.shape[2]
        require(weight.shape[0] == inChannels) { "convTranspose1d: weight C_in ${weight.shape[0]} must equal input channels $inChannels" }
        require(inChannels % groups == 0) { "convTranspose1d: input channels $inChannels not divisible by groups $groups" }
        require(stride > 0) { "convTranspose1d: stride must be positive, got $stride" }
        require(dilation > 0) { "convTranspose1d: dilation must be positive, got $dilation" }
        require(padding >= 0) { "convTranspose1d: padding must be non-negative, got $padding" }
        // PyTorch: output padding must be smaller than either stride or dilation.
        require(outputPadding >= 0 && outputPadding < maxOf(stride, dilation)) {
            "convTranspose1d: outputPadding $outputPadding must be smaller than stride or dilation"
        }

        val outChannelsPerGroup = weight.shape[1]
        val kernelSize = weight.shape[2]
        val outChannels = outChannelsPerGroup * groups
        val outLength = (inLength - 1) * stride - 2 * padding + dilation * (kernelSize - 1) + outputPadding + 1
        require(outLength > 0) { "convTranspose1d: computed non-positive output length (L=$outLength)" }

        if (bias != null) {
            when (bias.rank) {
                1 -> require(bias.shape[0] == outChannels) { "convTranspose1d: bias shape must be [C_out], got ${bias.shape.dimensions.contentToString()}" }
                3 -> require(bias.shape[0] == 1 && bias.shape[1] == outChannels && bias.shape[2] == 1) {
                    "convTranspose1d: bias shape must be [1,C_out,1] when 3D, got ${bias.shape.dimensions.contentToString()}"
                }
                else -> error("convTranspose1d: unsupported bias rank ${bias.rank}")
            }
        }

        // One row of a map: the kernel of convTranspose2d, with the same order of the terms (#1776).
        floatConvolution(
            input, weight, bias, Shape(batch, outChannels, outLength), outChannels,
            (inChannels / groups).toLong() * kernelSize * inLength / maxOf(1, outLength),
        ) { x, w, b, out, from, to ->
            ConvTranspose2dKernel.run(
                x.arr, x.off, batch, inChannels, 1, inLength, w.arr, w.off, outChannelsPerGroup, 1, kernelSize, b?.arr, b?.off ?: 0,
                1, stride, 0, padding, 1, dilation, groups, 1, outLength, out, from, to,
            )
        }?.let { return it }
        val outData = dataFactory.zeros<T, V>(Shape(batch, outChannels, outLength), input.dtype)

        val inData = input.data
        val wData = weight.data

        val inChPerGroup = inChannels / groups

        // Scatter-add: out[b, oc, il*stride - padding + k*dilation] += in[b, ic, il] * w[ic, oc, k]
        for (b in 0 until batch) {
            for (g in 0 until groups) {
                for (ic in 0 until inChPerGroup) {
                    val inCh = g * inChPerGroup + ic
                    for (oc in 0 until outChannelsPerGroup) {
                        val outCh = g * outChannelsPerGroup + oc
                        for (il in 0 until inLength) {
                            if (floatFamily) {
                                val inputVal = inData.get(b, inCh, il) as Float
                                if (inputVal == 0f) continue
                                for (k in 0 until kernelSize) {
                                    val ol = il * stride - padding + k * dilation
                                    if (ol < 0 || ol >= outLength) continue
                                    val weightVal = wData.get(inCh, oc, k) as Float
                                    val existing = outData.get(b, outCh, ol) as Float
                                    @Suppress("UNCHECKED_CAST")
                                    outData.set(b, outCh, ol, value = (existing + inputVal * weightVal) as V)
                                }
                            } else {
                                val inputVal = inData.get(b, inCh, il) as Int
                                if (inputVal == 0) continue
                                for (k in 0 until kernelSize) {
                                    val ol = il * stride - padding + k * dilation
                                    if (ol < 0 || ol >= outLength) continue
                                    val weightVal = wData.get(inCh, oc, k) as Int
                                    val existing = outData.get(b, outCh, ol) as Int
                                    @Suppress("UNCHECKED_CAST")
                                    outData.set(b, outCh, ol, value = (existing + inputVal * weightVal) as V)
                                }
                            }
                        }
                    }
                }
            }
        }

        // Add bias
        if (bias != null) {
            val biasData = bias.data
            for (b in 0 until batch) {
                for (oc in 0 until outChannels) {
                    val biasVal: Any? = if (bias.rank == 1) biasData.get(oc) else biasData.get(0, oc, 0)
                    for (ol in 0 until outLength) {
                        @Suppress("UNCHECKED_CAST")
                        val sum = if (floatFamily) {
                            ((outData.get(b, oc, ol) as Float) + (biasVal as Float)) as V
                        } else {
                            ((outData.get(b, oc, ol) as Int) + (biasVal as Int)) as V
                        }
                        outData.set(b, oc, ol, value = sum)
                    }
                }
            }
        }

        return if (bias != null) {
            newTensor(outData, input.dtype, input, weight, bias)
        } else {
            newTensor(outData, input.dtype, input, weight)
        }
    }

    override fun <T : DType, V> convTranspose2d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        outputPadding: Pair<Int, Int>,
        dilation: Pair<Int, Int>,
        groups: Int
    ): Tensor<T, V> {
        // input: [batch, C_in, H, W]; weight: [C_in, C_out/groups, kH, kW] (PyTorch ConvTranspose2d layout).
        require(input.rank == 4) { "convTranspose2d: input must be 4D (N, C_in, H, W), got ${input.shape.dimensions.contentToString()}" }
        require(weight.rank == 4) { "convTranspose2d: weight must be 4D (C_in, C_out/groups, kH, kW), got ${weight.shape.dimensions.contentToString()}" }
        require(groups >= 1) { "convTranspose2d: groups must be >= 1" }
        require(input.dtype == weight.dtype) { "convTranspose2d: dtype mismatch between input and weight: ${input.dtype} vs ${weight.dtype}" }
        bias?.let { require(it.dtype == input.dtype) { "convTranspose2d: dtype mismatch for bias" } }
        require(
            input.dtype == sk.ainet.lang.types.FP32::class ||
                input.dtype == sk.ainet.lang.types.FP16::class ||
                input.dtype == sk.ainet.lang.types.BF16::class
        ) {
            "Unsupported dtype for convTranspose2d: ${input.dtype}"
        }

        val batch = input.shape[0]
        val inChannels = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]

        require(weight.shape[0] == inChannels) { "convTranspose2d: weight C_in ${weight.shape[0]} must equal input channels $inChannels" }
        require(inChannels % groups == 0) { "convTranspose2d: input channels $inChannels not divisible by groups $groups" }

        val outChannelsPerGroup = weight.shape[1]
        val kH = weight.shape[2]
        val kW = weight.shape[3]
        val outChannels = outChannelsPerGroup * groups

        val (sH, sW) = stride
        val (pH, pW) = padding
        val (opH, opW) = outputPadding
        val (dH, dW) = dilation
        require(sH > 0 && sW > 0) { "convTranspose2d: stride must be positive, got ($sH, $sW)" }
        require(dH > 0 && dW > 0) { "convTranspose2d: dilation must be positive, got ($dH, $dW)" }
        require(pH >= 0 && pW >= 0) { "convTranspose2d: padding must be non-negative, got ($pH, $pW)" }
        // PyTorch: output padding must be smaller than either stride or dilation on each axis.
        require(opH >= 0 && opH < maxOf(sH, dH) && opW >= 0 && opW < maxOf(sW, dW)) {
            "convTranspose2d: outputPadding ($opH, $opW) must be smaller than stride or dilation"
        }

        val outH = (inH - 1) * sH - 2 * pH + dH * (kH - 1) + opH + 1
        val outW = (inW - 1) * sW - 2 * pW + dW * (kW - 1) + opW + 1
        require(outH > 0 && outW > 0) { "convTranspose2d: computed non-positive output shape (H=$outH, W=$outW)" }

        if (bias != null) {
            when (bias.rank) {
                1 -> require(bias.shape[0] == outChannels) { "convTranspose2d: bias shape must be [C_out], got ${bias.shape.dimensions.contentToString()}" }
                4 -> require(bias.shape[0] == 1 && bias.shape[1] == outChannels && bias.shape[2] == 1 && bias.shape[3] == 1) {
                    "convTranspose2d: bias shape must be [1,C_out,1,1] when 4D, got ${bias.shape.dimensions.contentToString()}"
                }
                else -> error("convTranspose2d: unsupported bias rank ${bias.rank}")
            }
        }

        floatConvolution(
            input, weight, bias, Shape(batch, outChannels, outH, outW), outChannels,
            (inChannels / groups).toLong() * kH * kW * inH * inW / maxOf(1, outH * outW),
        ) { x, w, b, out, from, to ->
            ConvTranspose2dKernel.run(
                x.arr, x.off, batch, inChannels, inH, inW, w.arr, w.off, outChannelsPerGroup, kH, kW, b?.arr, b?.off ?: 0,
                sH, sW, pH, pW, dH, dW, groups, outH, outW, out, from, to,
            )
        }?.let { return it }
        val outData = dataFactory.zeros<T, V>(Shape(batch, outChannels, outH, outW), input.dtype)
        val inData = input.data
        val wData = weight.data
        val inChPerGroup = inChannels / groups

        // Scatter-add over the output, mirroring convTranspose1d:
        // out[b, oc, ih*sH - pH + kh*dH, iw*sW - pW + kw*dW] += in[b, ic, ih, iw] * w[ic, oc, kh, kw]
        for (b in 0 until batch) {
            for (g in 0 until groups) {
                for (ic in 0 until inChPerGroup) {
                    val inCh = g * inChPerGroup + ic
                    for (oc in 0 until outChannelsPerGroup) {
                        val outCh = g * outChannelsPerGroup + oc
                        for (ih in 0 until inH) {
                            val ohBase = ih * sH - pH
                            for (iw in 0 until inW) {
                                val inputVal = inData.get(b, inCh, ih, iw) as Float
                                if (inputVal == 0f) continue
                                val owBase = iw * sW - pW
                                for (kh in 0 until kH) {
                                    val oh = ohBase + kh * dH
                                    if (oh < 0 || oh >= outH) continue
                                    for (kw in 0 until kW) {
                                        val ow = owBase + kw * dW
                                        if (ow < 0 || ow >= outW) continue
                                        val weightVal = wData.get(inCh, oc, kh, kw) as Float
                                        val existing = outData.get(b, outCh, oh, ow) as Float
                                        @Suppress("UNCHECKED_CAST")
                                        outData.set(b, outCh, oh, ow, value = (existing + inputVal * weightVal) as V)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (bias != null) {
            val biasData = bias.data
            for (b in 0 until batch) {
                for (oc in 0 until outChannels) {
                    val biasVal = when (bias.rank) {
                        1 -> biasData.get(oc) as Float
                        else -> biasData.get(0, oc, 0, 0) as Float
                    }
                    for (oh in 0 until outH) {
                        for (ow in 0 until outW) {
                            val existing = outData.get(b, oc, oh, ow) as Float
                            @Suppress("UNCHECKED_CAST")
                            outData.set(b, oc, oh, ow, value = (existing + biasVal) as V)
                        }
                    }
                }
            }
        }

        return if (bias != null) {
            newTensor(outData, input.dtype, input, weight, bias)
        } else {
            newTensor(outData, input.dtype, input, weight)
        }
    }

    @TensorOp()
    override fun <T : DType, V> conv3d(
        input: Tensor<T, V>,
        weight: Tensor<T, V>,
        bias: Tensor<T, V>?,
        stride: Triple<Int, Int, Int>,
        padding: Triple<Int, Int, Int>,
        dilation: Triple<Int, Int, Int>,
        groups: Int
    ): Tensor<T, V> {
        convByProvider(input, weight, bias, 3, intArrayOf(stride.first, stride.second, stride.third), intArrayOf(padding.first, padding.second, padding.third), intArrayOf(dilation.first, dilation.second, dilation.third), groups)?.let { return it }
        // Validate shapes
        require(input.rank == 5) { "conv3d: input must be 5D (N, C_in, D, H, W), got ${input.shape.dimensions.contentToString()}" }
        require(weight.rank == 5) { "conv3d: weight must be 5D (C_out, C_in/groups, kD, kH, kW), got ${weight.shape.dimensions.contentToString()}" }
        require(groups >= 1) { "conv3d: groups must be >= 1" }
        require(input.dtype == weight.dtype) { "conv3d: dtype mismatch between input and weight: ${input.dtype} vs ${weight.dtype}" }
        bias?.let { require(it.dtype == input.dtype) { "conv3d: dtype mismatch for bias" } }

        val n = input.shape[0]
        val cIn = input.shape[1]
        val inD = input.shape[2]
        val inH = input.shape[3]
        val inW = input.shape[4]

        val cOut = weight.shape[0]
        val cInPerGroup = weight.shape[1]
        val kD = weight.shape[2]
        val kH = weight.shape[3]
        val kW = weight.shape[4]

        require(cIn % groups == 0) { "conv3d: input channels ${cIn} not divisible by groups ${groups}" }
        require(cOut % groups == 0) { "conv3d: output channels ${cOut} not divisible by groups ${groups}" }
        require(cInPerGroup == cIn / groups) { "conv3d: weight input channels ${cInPerGroup} must equal C_in/groups ${cIn / groups}" }

        val (sD, sH, sW) = stride
        val (pD, pH, pW) = padding
        val (dD, dH, dW) = dilation

        fun outDim(inDim: Int, k: Int, s: Int, p: Int, d: Int): Int {
            return ((inDim + 2 * p - d * (k - 1) - 1) / s) + 1
        }
        val outD = outDim(inD, kD, sD, pD, dD)
        val outH = outDim(inH, kH, sH, pH, dH)
        val outW = outDim(inW, kW, sW, pW, dW)
        require(outD >= 0 && outH >= 0 && outW >= 0) { "conv3d: computed negative output shape (D=${outD}, H=${outH}, W=${outW})" }

        // Validate bias shape if provided
        if (bias != null) {
            when (bias.rank) {
                1 -> require(bias.shape[0] == cOut) { "conv3d: bias shape must be [C_out], got ${bias.shape.dimensions.contentToString()}" }
                5 -> {
                    require(bias.shape[0] == 1 && bias.shape[1] == cOut && bias.shape[2] == 1 && bias.shape[3] == 1 && bias.shape[4] == 1) {
                        "conv3d: bias shape must be [1,C_out,1,1,1] when 5D, got ${bias.shape.dimensions.contentToString()}"
                    }
                }
                else -> error("conv3d: unsupported bias rank ${bias.rank}")
            }
        }

        val outShape = Shape(n, cOut, outD, outH, outW)
        floatConvolution(input, weight, bias, outShape, cOut, cInPerGroup.toLong() * kD * kH * kW) { x, w, b, out, from, to ->
            Conv3dKernel.run(
                x.arr, x.off, n, cIn, inD, inH, inW, w.arr, w.off, cOut, kD, kH, kW, b?.arr, b?.off ?: 0,
                sD, sH, sW, pD, pH, pW, dD, dH, dW, groups, outD, outH, outW, out, from, to,
            )
        }?.let { return it }
        val outData = dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
            val bIdx = outIdx[0]
            val oc = outIdx[1]
            val od = outIdx[2]
            val oh = outIdx[3]
            val ow = outIdx[4]

            when (input.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    var acc = 0.0f
                    val groupIdx = (oc * groups) / cOut
                    val inCStart = groupIdx * cInPerGroup
                    val inCEnd = inCStart + cInPerGroup
                    val dBase = od * sD - pD
                    val hBase = oh * sH - pH
                    val wBase = ow * sW - pW

                    var ic = inCStart
                    while (ic < inCEnd) {
                        val kc = ic - inCStart
                        var kd = 0
                        while (kd < kD) {
                            val id = dBase + kd * dD
                            if (id >= 0 && id < inD) {
                                var kh = 0
                                while (kh < kH) {
                                    val ih = hBase + kh * dH
                                    if (ih >= 0 && ih < inH) {
                                        var kw = 0
                                        while (kw < kW) {
                                            val iw = wBase + kw * dW
                                            if (iw >= 0 && iw < inW) {
                                                val vIn = input.data.get(bIdx, ic, id, ih, iw) as Float
                                                val vW = weight.data.get(oc, kc, kd, kh, kw) as Float
                                                acc += vIn * vW
                                            }
                                            kw++
                                        }
                                    }
                                    kh++
                                }
                            }
                            kd++
                        }
                        ic++
                    }
                    if (bias != null) {
                        val b = when (bias.rank) {
                            1 -> bias.data.get(oc) as Float
                            5 -> bias.data.get(0, oc, 0, 0, 0) as Float
                            else -> 0.0f
                        }
                        acc += b
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    var acc = 0
                    val groupIdx = (oc * groups) / cOut
                    val inCStart = groupIdx * cInPerGroup
                    val inCEnd = inCStart + cInPerGroup
                    val dBase = od * sD - pD
                    val hBase = oh * sH - pH
                    val wBase = ow * sW - pW

                    var ic = inCStart
                    while (ic < inCEnd) {
                        val kc = ic - inCStart
                        var kd = 0
                        while (kd < kD) {
                            val id = dBase + kd * dD
                            if (id >= 0 && id < inD) {
                                var kh = 0
                                while (kh < kH) {
                                    val ih = hBase + kh * dH
                                    if (ih >= 0 && ih < inH) {
                                        var kw = 0
                                        while (kw < kW) {
                                            val iw = wBase + kw * dW
                                            if (iw >= 0 && iw < inW) {
                                                val vIn = input.data.get(bIdx, ic, id, ih, iw) as Int
                                                val vW = weight.data.get(oc, kc, kd, kh, kw) as Int
                                                acc += vIn * vW
                                            }
                                            kw++
                                        }
                                    }
                                    kh++
                                }
                            }
                            kd++
                        }
                        ic++
                    }
                    if (bias != null) {
                        val b = when (bias.rank) {
                            1 -> bias.data.get(oc) as Int
                            5 -> bias.data.get(0, oc, 0, 0, 0) as Int
                            else -> 0
                        }
                        acc += b
                    }
                    @Suppress("UNCHECKED_CAST")
                    acc as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for conv3d: ${input.dtype}")
            }
        }
        return if (bias != null) {
            newTensor(outData, input.dtype, input, weight, bias)
        } else {
            newTensor(outData, input.dtype, input, weight)
        }
    }

    @TensorOp()
    override fun <T : DType, V> upsample2d(
        input: Tensor<T, V>,
        scale: Pair<Int, Int>,
        mode: UpsampleMode,
        alignCorners: Boolean
    ): Tensor<T, V> {
        require(input.rank == 4) { "upsample2d: input must be 4D (N, C, H, W)" }
        val (scaleH, scaleW) = scale
        require(scaleH > 0 && scaleW > 0) { "upsample2d: scale factors must be positive" }

        val n = input.shape[0]
        val c = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val outH = inH * scaleH
        val outW = inW * scaleW
        val outShape = Shape(n, c, outH, outW)

        val outData = when (mode) {
            UpsampleMode.Nearest -> dataFactory.init<T, V>(outShape, input.dtype) { idx ->
                val oh = idx[2]
                val ow = idx[3]
                val ih = oh / scaleH
                val iw = ow / scaleW
                input.data.get(idx[0], idx[1], ih, iw)
            }

            UpsampleMode.Bilinear -> {
                require(input.dtype == FP32::class || input.dtype == FP16::class || input.dtype == BF16::class) {
                    "upsample2d: Bilinear mode is only implemented for float dtypes (got ${input.dtype})"
                }
                dataFactory.init<T, V>(outShape, input.dtype) { idx ->
                    val b = idx[0]
                    val ch = idx[1]
                    val srcH = sourceCoord(idx[2], scaleH, inH, alignCorners)
                    val srcW = sourceCoord(idx[3], scaleW, inW, alignCorners)
                    val ih0 = floor(srcH).toInt().coerceIn(0, inH - 1)
                    val ih1 = (ih0 + 1).coerceIn(0, inH - 1)
                    val iw0 = floor(srcW).toInt().coerceIn(0, inW - 1)
                    val iw1 = (iw0 + 1).coerceIn(0, inW - 1)
                    val wh = (srcH - ih0).coerceIn(0.0f, 1.0f)
                    val ww = (srcW - iw0).coerceIn(0.0f, 1.0f)
                    val v00 = (input.data.get(b, ch, ih0, iw0) as Number).toFloat()
                    val v01 = (input.data.get(b, ch, ih0, iw1) as Number).toFloat()
                    val v10 = (input.data.get(b, ch, ih1, iw0) as Number).toFloat()
                    val v11 = (input.data.get(b, ch, ih1, iw1) as Number).toFloat()
                    val blend = v00 * (1f - wh) * (1f - ww) +
                        v01 * (1f - wh) * ww +
                        v10 * wh * (1f - ww) +
                        v11 * wh * ww
                    @Suppress("UNCHECKED_CAST")
                    (blend as V)
                }
            }
        }
        return newTensor(outData, input.dtype, input)
    }

    /**
     * Maps an output coordinate to the (fractional) source coordinate for upsampling,
     * matching the PyTorch convention. With [alignCorners] = false the sample centers are
     * `(o + 0.5) / scale - 0.5`; with align corners the endpoints are pinned via
     * `o * (in - 1) / (out - 1)`. The result may fall outside `[0, in-1]`; callers clamp.
     */
    private fun sourceCoord(out: Int, scale: Int, inDim: Int, alignCorners: Boolean): Float {
        val outDim = inDim * scale
        return if (alignCorners) {
            if (outDim <= 1) 0f else out.toFloat() * (inDim - 1) / (outDim - 1)
        } else {
            (out + 0.5f) / scale - 0.5f
        }
    }

    @TensorOp()
    override fun <T : DType, V> maxPool2d(
        input: Tensor<T, V>,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>
    ): Tensor<T, V> {
        require(input.rank == 4) { "maxPool2d: input must be 4D (N, C, H, W)" }
        val n = input.shape[0]
        val c = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val (kH, kW) = kernelSize
        val (sH, sW) = stride
        val (pH, pW) = padding
        require(kH > 0 && kW > 0) { "maxPool2d: kernel must be > 0" }
        require(sH > 0 && sW > 0) { "maxPool2d: stride must be > 0" }
        fun outDim(inDim: Int, k: Int, s: Int, p: Int): Int = ((inDim + 2 * p - k) / s) + 1
        val outH = outDim(inH, kH, sH, pH)
        val outW = outDim(inW, kW, sW, pW)
        require(outH >= 0 && outW >= 0) { "maxPool2d: negative output size (H=${outH}, W=${outW})" }
        val outShape = Shape(n, c, outH, outW)
        val outData = dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
            val bIdx = outIdx[0]
            val ch = outIdx[1]
            val oh = outIdx[2]
            val ow = outIdx[3]
            val hBase = oh * sH - pH
            val wBase = ow * sW - pW
            when (input.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    var best = Float.NEGATIVE_INFINITY
                    var kh = 0
                    while (kh < kH) {
                        val ih = hBase + kh
                        if (ih in 0 until inH) {
                            var kw = 0
                            while (kw < kW) {
                                val iw = wBase + kw
                                if (iw in 0 until inW) {
                                    val v = input.data.get(bIdx, ch, ih, iw) as Float
                                    if (v > best) best = v
                                }
                                kw++
                            }
                        }
                        kh++
                    }
                    @Suppress("UNCHECKED_CAST")
                    best as V
                }
                sk.ainet.lang.types.Int32::class, sk.ainet.lang.types.Int8::class -> {
                    var best = Int.MIN_VALUE
                    var kh = 0
                    while (kh < kH) {
                        val ih = hBase + kh
                        if (ih in 0 until inH) {
                            var kw = 0
                            while (kw < kW) {
                                val iw = wBase + kw
                                if (iw in 0 until inW) {
                                    val v = input.data.get(bIdx, ch, ih, iw) as Int
                                    if (v > best) best = v
                                }
                                kw++
                            }
                        }
                        kh++
                    }
                    @Suppress("UNCHECKED_CAST")
                    best as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for maxPool2d: ${input.dtype}")
            }
        }
        return newTensor(outData, input.dtype, input)
    }

    @TensorOp()
    override fun <T : DType, V> avgPool2d(
        input: Tensor<T, V>,
        kernelSize: Pair<Int, Int>,
        stride: Pair<Int, Int>,
        padding: Pair<Int, Int>,
        countIncludePad: Boolean
    ): Tensor<T, V> {
        require(input.rank == 4) { "avgPool2d: input must be 4D (N, C, H, W)" }
        val n = input.shape[0]
        val c = input.shape[1]
        val inH = input.shape[2]
        val inW = input.shape[3]
        val (kH, kW) = kernelSize
        val (sH, sW) = stride
        val (pH, pW) = padding
        require(kH > 0 && kW > 0) { "avgPool2d: kernel must be > 0" }
        require(sH > 0 && sW > 0) { "avgPool2d: stride must be > 0" }
        fun outDim(inDim: Int, k: Int, s: Int, p: Int): Int = ((inDim + 2 * p - k) / s) + 1
        val outH = outDim(inH, kH, sH, pH)
        val outW = outDim(inW, kW, sW, pW)
        require(outH >= 0 && outW >= 0) { "avgPool2d: negative output size (H=${outH}, W=${outW})" }
        val outShape = Shape(n, c, outH, outW)
        val outData = dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
            val bIdx = outIdx[0]
            val ch = outIdx[1]
            val oh = outIdx[2]
            val ow = outIdx[3]
            val hBase = oh * sH - pH
            val wBase = ow * sW - pW
            when (input.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    var sum = 0.0f
                    var count = 0
                    var kh = 0
                    while (kh < kH) {
                        val ih = hBase + kh
                        var kw = 0
                        while (kw < kW) {
                            val iw = wBase + kw
                            if (ih in 0 until inH && iw in 0 until inW) {
                                val v = input.data.get(bIdx, ch, ih, iw) as Float
                                sum += v
                                count++
                            } else if (countIncludePad) {
                                // Include padding as zero in the count
                                count++
                            }
                            kw++
                        }
                        kh++
                    }
                    // If countIncludePad is true but no valid elements, use kernel size
                    val divisor = if (countIncludePad) (kH * kW) else maxOf(count, 1)
                    @Suppress("UNCHECKED_CAST")
                    (sum / divisor) as V
                }
                sk.ainet.lang.types.Int32::class, sk.ainet.lang.types.Int8::class -> {
                    var sum = 0
                    var count = 0
                    var kh = 0
                    while (kh < kH) {
                        val ih = hBase + kh
                        var kw = 0
                        while (kw < kW) {
                            val iw = wBase + kw
                            if (ih in 0 until inH && iw in 0 until inW) {
                                val v = input.data.get(bIdx, ch, ih, iw) as Int
                                sum += v
                                count++
                            } else if (countIncludePad) {
                                count++
                            }
                            kw++
                        }
                        kh++
                    }
                    val divisor = if (countIncludePad) (kH * kW) else maxOf(count, 1)
                    @Suppress("UNCHECKED_CAST")
                    (sum / divisor) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for avgPool2d: ${input.dtype}")
            }
        }
        return newTensor(outData, input.dtype, input)
    }

    @TensorOp()
    override fun <T : DType, V> reshape(
        tensor: Tensor<T, V>,
        newShape: Shape
    ): Tensor<T, V> {
        // Support -1 dimension inference and validate total elements
        val dims = newShape.dimensions.copyOf()
        var negOneIdx = -1
        var knownProduct = 1
        for (i in dims.indices) {
            val d = dims[i]
            if (d == -1) {
                require(negOneIdx == -1) { "Only one dimension can be -1 in reshape" }
                negOneIdx = i
            } else {
                require(d >= 0) { "Shape dims must be >=0 or -1 for inference: ${d}" }
                knownProduct *= if (d == 0 && dims.size == 0) 1 else d
            }
        }
        val inVol = tensor.shape.volume
        if (negOneIdx >= 0) {
            require(knownProduct != 0) { "Cannot infer dimension with zero known product" }
            require(inVol % knownProduct == 0) { "Cannot infer dimension: input volume ${inVol} not divisible by known product ${knownProduct}" }
            dims[negOneIdx] = inVol / knownProduct
        }
        val finalShape = Shape(dims)
        require(finalShape.volume == inVol) { "Reshape volume mismatch: input=${inVol}, output=${finalShape.volume}" }
        floatBufferOf(tensor)?.let { src ->
            return floatResult(finalShape, tensor.dtype, src.copyOf(), tensor)
        }
        int64Window(tensor)?.let { src ->
            return longResult(finalShape, tensor.dtype, src.arr.copyOfRange(src.off, src.off + inVol), tensor)
        }
        int32Window(tensor)?.let { src ->
            return intResult(finalShape, tensor.dtype, src.arr.copyOfRange(src.off, src.off + inVol), tensor)
        }
        // Reinitialize data by mapping flat index order
        val outData = dataFactory.init<T, V>(finalShape, tensor.dtype) { outIdx ->
            // Compute flat index in output (row-major)
            val outStrides = IntArray(finalShape.rank).apply {
                var s = 1
                for (i in finalShape.rank - 1 downTo 0) {
                    this[i] = s
                    s *= finalShape[i]
                }
            }
            var flat = 0
            for (i in outIdx.indices) flat += outIdx[i] * outStrides[i]
            // Map flat index to input indices using input shape strides
            val inShape = tensor.shape
            val inStrides = IntArray(inShape.rank).apply {
                var s = 1
                for (i in inShape.rank - 1 downTo 0) {
                    this[i] = s
                    s *= inShape[i]
                }
            }
            val inIdx = IntArray(inShape.rank)
            var rem = flat
            for (i in 0 until inShape.rank) {
                inIdx[i] = rem / inStrides[i]
                rem %= inStrides[i]
            }
            tensor.data.get(*inIdx)
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> flatten(
        tensor: Tensor<T, V>,
        startDim: Int,
        endDim: Int
    ): Tensor<T, V> {
        val rank = tensor.rank
        require(rank >= 0) { "Invalid tensor rank" }
        fun normDim(d: Int, allowEqRank: Boolean = false): Int {
            val max = if (allowEqRank) rank else rank - 1
            val nd = if (d < 0) d + rank else d
            require(nd in 0..max) { "Dimension out of range: ${d} for rank ${rank}" }
            return nd
        }
        val s = normDim(startDim)
        val e = if (endDim == -1) rank - 1 else normDim(endDim)
        require(s <= e) { "startDim must be <= endDim: start=${s}, end=${e}" }
        if (rank == 0) return tensor // scalar no-op
        // Build new shape
        val newDims = mutableListOf<Int>()
        for (i in 0 until s) newDims += tensor.shape[i]
        var prod = 1
        for (i in s..e) prod *= tensor.shape[i]
        newDims += prod
        for (i in e + 1 until rank) newDims += tensor.shape[i]
        return reshape(tensor, Shape(newDims.toIntArray()))
    }

    @TensorOp()
    override fun <T : DType, V> concat(
        tensors: List<Tensor<T, V>>,
        dim: Int
    ): Tensor<T, V> {
        require(tensors.isNotEmpty()) { "concat: tensors list must not be empty" }
        val first = tensors.first()
        val rank = first.rank
        // Normalize dim allowing dim==rank for scalars to create 1D
        val nd = if (dim < 0) dim + maxOf(rank, 1) else dim
        require(nd >= 0 && nd <= rank) { "concat: dim ${dim} out of range for rank ${rank}" }
        // Allow concatenation along any valid dimension (including dim 0 for rank > 1)
        // Validate shapes and dtype, compute output dims
        var concatSize = 0
        val outDims = IntArray(if (rank == 0) 1 else rank) { i -> if (rank == 0) 0 else first.shape[i] }
        tensors.forEachIndexed { idx, t ->
            require(t.dtype == first.dtype) { "concat: dtype mismatch at tensor ${idx}" }
            if (rank == 0) {
                // scalars: treat as 1D concat
                concatSize += 1
            } else {
                require(t.rank == rank) { "concat: rank mismatch at tensor ${idx}" }
                for (i in 0 until rank) {
                    if (i == nd) continue
                    require(t.shape[i] == first.shape[i]) { "concat: shape mismatch at dim ${i} for tensor ${idx}" }
                }
                concatSize += t.shape[nd]
            }
        }
        if (rank == 0) {
            outDims[0] = concatSize
        } else {
            outDims[nd] = concatSize
        }
        val outShape = Shape(outDims)
        val dtype = first.dtype
        val prefixSums = IntArray(tensors.size + 1)
        for (i in tensors.indices) {
            val sz = if (rank == 0) 1 else tensors[i].shape[nd]
            prefixSums[i + 1] = prefixSums[i] + sz
        }
        if (rank > 0 && nd < rank) {
            var allFloat = true
            val buffers = arrayOfNulls<FloatArray>(tensors.size)
            for (ti in tensors.indices) {
                val fb = floatBufferOf(tensors[ti])
                if (fb == null) { allFloat = false; break }
                buffers[ti] = fb
            }
            if (allFloat) {
                var inner = 1
                for (i2 in nd + 1 until rank) inner *= first.shape[i2]
                var outer = 1
                for (i2 in 0 until nd) outer *= first.shape[i2]
                val out = FloatArray(outShape.volume)
                var dst = 0
                for (o in 0 until outer) {
                    for (ti in tensors.indices) {
                        val block = tensors[ti].shape[nd] * inner
                        val srcOff = o * block
                        buffers[ti]!!.copyInto(out, dst, srcOff, srcOff + block)
                        dst += block
                    }
                }
                return floatResult(outShape, dtype, out, *tensors.toTypedArray())
            }
            // Int64: the same blocks, out of `LongArray`s.
            val windows = if (dtype == Int64::class) tensors.map { heapLongWindow(it.data) } else emptyList()
            val intWindows = if (dtype == sk.ainet.lang.types.Int32::class) tensors.map { heapIntWindow(it.data) } else emptyList()
            if (windows.isNotEmpty() && windows.all { it != null }) {
                var inner = 1
                for (i2 in nd + 1 until rank) inner *= first.shape[i2]
                var outer = 1
                for (i2 in 0 until nd) outer *= first.shape[i2]
                val out = LongArray(outShape.volume)
                var dst = 0
                for (o in 0 until outer) {
                    for (ti in tensors.indices) {
                        val window = windows[ti]!!
                        val block = tensors[ti].shape[nd] * inner
                        val srcOff = window.off + o * block
                        window.arr.copyInto(out, dst, srcOff, srcOff + block)
                        dst += block
                    }
                }
                return longResult(outShape, dtype, out, *tensors.toTypedArray())
            }
            if (intWindows.isNotEmpty() && intWindows.all { it != null }) {
                var inner = 1
                for (i2 in nd + 1 until rank) inner *= first.shape[i2]
                var outer = 1
                for (i2 in 0 until nd) outer *= first.shape[i2]
                val out = IntArray(outShape.volume)
                var dst = 0
                for (o in 0 until outer) {
                    for (ti in tensors.indices) {
                        val intWindow = intWindows[ti]!!
                        val block = tensors[ti].shape[nd] * inner
                        val srcOff = intWindow.off + o * block
                        intWindow.arr.copyInto(out, dst, srcOff, srcOff + block)
                        dst += block
                    }
                }
                return intResult(outShape, dtype, out, *tensors.toTypedArray())
            }
        }
        val outData = dataFactory.init<T, V>(outShape, dtype) { outIdx ->
            var k = 0
            val along = if (rank == 0) outIdx[0] else outIdx[nd]
            while (k < tensors.size && prefixSums[k + 1] <= along) k++
            val src = tensors[k]
            val localIdx = along - prefixSums[k]
            val inIdx = if (rank == 0) IntArray(0) else outIdx.copyOf()
            if (rank != 0) inIdx[nd] = localIdx
            src.data.get(*inIdx)
        }
        return newTensor(outData, dtype, *tensors.toTypedArray())
    }

    @TensorOp()
    override fun <T : DType, V> split(
        tensor: Tensor<T, V>,
        splitSize: Int,
        dim: Int
    ): List<Tensor<T, V>> {
        require(splitSize > 0) { "split: splitSize must be > 0" }
        val rank = tensor.rank
        require(rank >= 0) { "split: invalid rank" }
        val nd = if (dim < 0) dim + rank else dim
        require(nd in 0 until rank) { "split: dim ${dim} out of range for rank ${rank}" }
        val total = tensor.shape[nd]
        val chunks = (total + splitSize - 1) / splitSize
        val result = ArrayList<Tensor<T, V>>(chunks)

        // Dense-FP32 fast path: each chunk is `outer` contiguous runs of `size * inner` floats,
        // copied with copyInto. The generic path below costs two IntArray copies (outIdx.copyOf
        // + the vararg spread) and a boxed value per element — RoPE's per-step split made it a
        // top decode allocation site (#1357).
        val win = floatWindowOf(tensor)
        if (win != null) {
            val dims = tensor.shape.dimensions
            var outer = 1
            for (i in 0 until nd) outer *= dims[i]
            var inner = 1
            for (i in nd + 1 until rank) inner *= dims[i]
            var start = 0
            for (c in 0 until chunks) {
                val size = minOf(splitSize, total - start)
                val run = size * inner
                val out = FloatArray(outer * run)
                for (o in 0 until outer) {
                    val from = win.off + (o * total + start) * inner
                    win.arr.copyInto(out, destinationOffset = o * run, startIndex = from, endIndex = from + run)
                }
                val newDims = dims.copyOf()
                newDims[nd] = size
                result += floatResult(Shape(newDims), tensor.dtype, out, tensor)
                start += size
            }
            return result
        }
        val longs = int64Window(tensor)
        if (longs != null) {
            var start = 0
            for (c in 0 until chunks) {
                val size = minOf(splitSize, total - start)
                result += narrowLongs(tensor, longs, nd, start, size)
                start += size
            }
            return result
        }
        val ints = int32Window(tensor)
        if (ints != null) {
            var start = 0
            for (c in 0 until chunks) {
                val size = minOf(splitSize, total - start)
                result += narrowInts(tensor, ints, nd, start, size)
                start += size
            }
            return result
        }

        var offset = 0
        for (c in 0 until chunks) {
            val size = minOf(splitSize, total - offset)
            val newDims = tensor.shape.dimensions.copyOf()
            newDims[nd] = size
            val outShape = Shape(newDims)
            val dtype = tensor.dtype
            val outData = dataFactory.init<T, V>(outShape, dtype) { outIdx ->
                val inIdx = outIdx.copyOf()
                inIdx[nd] = inIdx[nd] + offset
                tensor.data.get(*inIdx)
            }
            result += newTensor(outData, dtype, tensor)
            offset += size
        }
        return result
    }

    @TensorOp()
    override fun <T : DType, V> squeeze(
        tensor: Tensor<T, V>,
        dim: Int?
    ): Tensor<T, V> {
        val rank = tensor.rank
        require(rank > 0) { "squeeze: tensor must have rank > 0" }
        val dims = tensor.shape.dimensions
        val newDims = if (dim == null) {
            val kept = dims.filter { it != 1 }
            if (kept.isEmpty()) intArrayOf(1) else kept.toIntArray()
        } else {
            val nd = if (dim < 0) dim + rank else dim
            require(nd in 0 until rank) { "squeeze: dim ${dim} out of range for rank ${rank}" }
            require(dims[nd] == 1) { "squeeze: dimension ${dim} must be of size 1" }
            val list = dims.toMutableList()
            list.removeAt(nd)
            if (list.isEmpty()) intArrayOf(1) else list.toIntArray()
        }
        if (newDims.contentEquals(dims)) return tensor
        return reshape(tensor, Shape(newDims))
    }

    @TensorOp()
    override fun <T : DType, V> unsqueeze(
        tensor: Tensor<T, V>,
        dim: Int
    ): Tensor<T, V> {
        val rank = tensor.rank
        val nd = if (dim < 0) dim + (rank + 1) else dim
        require(nd in 0..rank) { "unsqueeze: dim ${dim} out of range for rank ${rank}" }
        val newDims = IntArray(rank + 1)
        for (i in 0 until nd) newDims[i] = tensor.shape[i]
        newDims[nd] = 1
        for (i in nd until rank) newDims[i + 1] = tensor.shape[i]
        return reshape(tensor, Shape(newDims))
    }

    @TensorOp()
    override fun <T : DType, V> relu(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> if (x < 0f) 0f else x }?.let { return it }
        longUnaryFast(tensor) { x -> if (x < 0L) 0L else x }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    (if (v < 0f) 0f else v) as V
                }
                sk.ainet.lang.types.Int32::class, sk.ainet.lang.types.Int8::class -> {
                    val v = tensor.data.get(*idx) as Int
                    @Suppress("UNCHECKED_CAST")
                    (if (v < 0) 0 else v) as V
                }
                Int64::class -> {
                    val v = tensor.data.get(*idx) as Long
                    @Suppress("UNCHECKED_CAST")
                    (if (v < 0L) 0L else v) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for relu: ${tensor.dtype.simpleName}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> leakyRelu(tensor: Tensor<T, V>, negativeSlope: Float): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> if (x < 0f) negativeSlope * x else x }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    (if (v < 0f) negativeSlope * v else v) as V
                }
                sk.ainet.lang.types.Int32::class, sk.ainet.lang.types.Int8::class -> {
                    val v = tensor.data.get(*idx) as Int
                    @Suppress("UNCHECKED_CAST")
                    (if (v < 0) (negativeSlope * v).toInt() else v) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for leakyRelu: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> elu(tensor: Tensor<T, V>, alpha: Float): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> if (x >= 0f) x else alpha * (kotlin.math.exp(x) - 1f) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    (if (v >= 0f) v else alpha * (kotlin.math.exp(v) - 1f)) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for elu: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> softmax(
        tensor: Tensor<T, V>,
        dim: Int
    ): Tensor<T, V> {
        // Stable softmax along dim
        val rank = tensor.rank
        require(rank > 0) { "softmax: tensor must have rank > 0" }
        val nd = if (dim < 0) dim + rank else dim
        require(nd in 0 until rank) { "softmax: dim ${dim} out of range for rank ${rank}" }
        softmaxByProvider(tensor, dim, log = false)?.let { return it }
        if (nd == rank - 1) {
            val src = floatBufferOf(tensor)
            val last = tensor.shape[nd]
            if (src != null && last > 0) {
                val rows = src.size / last
                val out = FloatArray(src.size)
                for (r in 0 until rows) {
                    val off = r * last
                    var maxVal = Float.NEGATIVE_INFINITY
                    for (k in 0 until last) if (src[off + k] > maxVal) maxVal = src[off + k]
                    var denom = 0.0f
                    for (k in 0 until last) {
                        val e = kotlin.math.exp(src[off + k] - maxVal)
                        out[off + k] = e
                        denom += e
                    }
                    for (k in 0 until last) out[off + k] /= denom
                }
                return floatResult(tensor.shape, tensor.dtype, out, tensor)
            }
        }
        when (tensor.dtype) {
            sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { outIdx ->
                    // For the slice defined by outIdx except for nd, compute softmax at that position
                    val idxMax = outIdx.copyOf()
                    // compute max along nd
                    var maxVal = Float.NEGATIVE_INFINITY
                    for (k in 0 until tensor.shape[nd]) {
                        idxMax[nd] = k
                        val x = tensor.data.get(*idxMax) as Float
                        if (x > maxVal) maxVal = x
                    }
                    // compute denom
                    var denom = 0.0f
                    val idxDen = outIdx.copyOf()
                    for (k in 0 until tensor.shape[nd]) {
                        idxDen[nd] = k
                        val x = tensor.data.get(*idxDen) as Float
                        denom += kotlin.math.exp(x - maxVal)
                    }
                    // numerator for current position
                    val xOut = tensor.data.get(*outIdx) as Float
                    val num = kotlin.math.exp(xOut - maxVal)
                    @Suppress("UNCHECKED_CAST")
                    (num / denom) as V
                }
                return newTensor(outData, tensor.dtype, tensor)
            }
            else -> throw IllegalArgumentException("Unsupported dtype for softmax: ${tensor.dtype}")
        }
    }

    @TensorOp()
    override fun <T : DType, V> logSoftmax(
        tensor: Tensor<T, V>,
        dim: Int
    ): Tensor<T, V> {
        // (x_k - max) - log1p(sum of exp(x_j - max) over the entries other than the largest).
        // The usual x_k - (max + log(sum of all)) returns exactly 0 at the largest entry once the
        // others no longer change the sum (a margin of about 16.6 in FP32), and the cross-entropy
        // built on it then has no gradient at the target. See Barron et al. (2026), arXiv:2610.31642.
        val rank = tensor.rank
        require(rank > 0) { "logSoftmax: tensor must have rank > 0" }
        val nd = if (dim < 0) dim + rank else dim
        require(nd in 0 until rank) { "logSoftmax: dim ${dim} out of range for rank ${rank}" }
        softmaxByProvider(tensor, dim, log = true)?.let { return it }
        if (nd == rank - 1) {
            val src = floatBufferOf(tensor)
            val last = tensor.shape[nd]
            if (src != null && last > 0) {
                val rows = src.size / last
                val out = FloatArray(src.size)
                for (r in 0 until rows) {
                    val off = r * last
                    var maxAt = 0
                    for (k in 1 until last) if (src[off + k] > src[off + maxAt]) maxAt = k
                    val maxVal = src[off + maxAt]
                    var others = 0.0f
                    for (k in 0 until last) {
                        if (k != maxAt) others += kotlin.math.exp((src[off + k] - maxVal).toDouble()).toFloat()
                    }
                    val logOnePlusOthers = kotlin.math.ln1p(others.toDouble()).toFloat()
                    for (k in 0 until last) out[off + k] = (src[off + k] - maxVal) - logOnePlusOthers
                }
                return floatResult(tensor.shape, tensor.dtype, out, tensor)
            }
        }
        when (tensor.dtype) {
            sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { outIdx ->
                    val idx = outIdx.copyOf()
                    var maxAt = 0
                    var maxVal = Float.NEGATIVE_INFINITY
                    for (k in 0 until tensor.shape[nd]) {
                        idx[nd] = k
                        val x = tensor.data.get(*idx) as Float
                        if (x > maxVal) { maxVal = x; maxAt = k }
                    }
                    var others = 0.0f
                    for (k in 0 until tensor.shape[nd]) {
                        if (k == maxAt) continue
                        idx[nd] = k
                        val x = tensor.data.get(*idx) as Float
                        others += kotlin.math.exp((x - maxVal).toDouble()).toFloat()
                    }
                    val logOnePlusOthers = kotlin.math.ln1p(others.toDouble()).toFloat()
                    val xOut = tensor.data.get(*outIdx) as Float
                    @Suppress("UNCHECKED_CAST")
                    ((xOut - maxVal) - logOnePlusOthers) as V
                }
                return newTensor(outData, tensor.dtype, tensor)
            }
            else -> throw IllegalArgumentException("Unsupported dtype for logSoftmax: ${tensor.dtype}")
        }
    }

    @TensorOp()
    override fun <T : DType, V> sigmoid(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> 1.0f / (1.0f + kotlin.math.exp(-x)) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    (1.0f / (1.0f + kotlin.math.exp(-x))) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for sigmoid: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> silu(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> x * (1.0f / (1.0f + kotlin.math.exp(-x))) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = tensor.data.get(*idx) as Float
                    val s = 1.0f / (1.0f + kotlin.math.exp(-x))
                    @Suppress("UNCHECKED_CAST")
                    (x * s) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for silu: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> gelu(tensor: Tensor<T, V>, approximate: Boolean): Tensor<T, V> {
        geluByProvider(tensor, exact = !approximate)?.let { return it }
        if (!approximate) return geluExact(tensor)
        floatUnaryFast(tensor) { x ->
            val inner = x + 0.044715f * (x * x * x)
            0.5f * x * (1.0f + kotlin.math.tanh(0.7978845608f * inner))
        }?.let { return it }
        // Tanh approximation of GELU
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = tensor.data.get(*idx) as Float
                    val x3 = x * x * x
                    val inner = x + 0.044715f * x3
                    val c = 0.7978845608f // sqrt(2/pi)
                    val t = kotlin.math.tanh(c * inner)
                    val y = 0.5f * x * (1.0f + t)
                    @Suppress("UNCHECKED_CAST")
                    y as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for gelu: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /** Exact GELU `0.5·x·(1 + erf(x/√2))`; erf from [ErfKernel] (|err| < 1.5e-7, evaluated in double). */
    private fun <T : DType, V> geluExact(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> ErfKernel.geluExact(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    ErfKernel.geluExact(x) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for gelu: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> erf(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> ErfKernel.erf(x.toDouble()).toFloat() }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    ErfKernel.erf(x.toDouble()).toFloat() as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for erf: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> tril(tensor: Tensor<T, V>, k: Int): Tensor<T, V> {
        val rank = tensor.rank
        // Apply over last two dims; for rank < 2, just copy
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { outIdx ->
            if (rank < 2) {
                @Suppress("UNCHECKED_CAST")
                return@init tensor.data.get(*outIdx) as V
            }
            val rows = tensor.shape[rank - 2]
            val cols = tensor.shape[rank - 1]
            val i = outIdx[rank - 2]
            val j = outIdx[rank - 1]
            val keep = j - i <= k
            if (keep) {
                @Suppress("UNCHECKED_CAST")
                tensor.data.get(*outIdx) as V
            } else {
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        @Suppress("UNCHECKED_CAST")
                        0.0f as V
                    }
                    sk.ainet.lang.types.Int32::class, sk.ainet.lang.types.Int8::class -> {
                        @Suppress("UNCHECKED_CAST")
                        0 as V
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for tril: ${'$'}{tensor.dtype}")
                }
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> sum(
        tensor: Tensor<T, V>,
        dim: Int?
    ): Tensor<T, V> {
        val rank = tensor.rank
        // Int64: an exact sum over the LongArray; past the end of the range it wraps around.
        int64Window(tensor)?.let { src ->
            val arr = src.arr
            val first = src.off
            if (dim == null) {
                var acc = 0L
                for (i in 0 until tensor.shape.volume) acc += arr[first + i]
                return longResult(Shape(), tensor.dtype, longArrayOf(acc), tensor)
            }
            val nd = if (dim < 0) dim + rank else dim
            require(nd in 0 until rank) { "sum: dim $dim is outside a tensor of rank $rank" }
            val dims = tensor.shape.dimensions
            var outer = 1
            for (i in 0 until nd) outer *= dims[i]
            val red = dims[nd]
            var inner = 1
            for (i in nd + 1 until rank) inner *= dims[i]
            val out = LongArray(outer * inner)
            for (o in 0 until outer) {
                val srcBase = first + o * red * inner
                val outBase = o * inner
                if (inner == 1) {
                    // The last axis: one running sum per output element.
                    var acc = 0L
                    for (k in 0 until red) acc += arr[srcBase + k]
                    out[outBase] = acc
                } else {
                    for (k in 0 until red) {
                        val rowBase = srcBase + k * inner
                        for (x in 0 until inner) out[outBase + x] += arr[rowBase + x]
                    }
                }
            }
            val outDims = IntArray(rank - 1)
            var oi = 0
            for (i in 0 until rank) { if (i == nd) continue; outDims[oi++] = dims[i] }
            return longResult(Shape(outDims), tensor.dtype, out, tensor)
        }
        // Determine reduction mode
        floatBufferOf(tensor)?.let { src ->
            if (dim == null) {
                var acc = 0.0f
                for (i in src.indices) acc += src[i]
                return floatResult(Shape(), tensor.dtype, floatArrayOf(acc), tensor)
            }
            val nd = if (dim < 0) dim + rank else dim
            if (nd in 0 until rank) {
                val dims = tensor.shape.dimensions
                var outer = 1
                for (i in 0 until nd) outer *= dims[i]
                val red = dims[nd]
                var inner = 1
                for (i in nd + 1 until rank) inner *= dims[i]
                val out = FloatArray(outer * inner)
                for (o in 0 until outer) {
                    val srcBase = o * red * inner
                    val outBase = o * inner
                    for (k in 0 until red) {
                        val rowBase = srcBase + k * inner
                        for (x in 0 until inner) out[outBase + x] += src[rowBase + x]
                    }
                }
                val outDims = IntArray(rank - 1)
                var oi = 0
                for (i in 0 until rank) { if (i == nd) continue; outDims[oi++] = dims[i] }
                return floatResult(Shape(outDims), tensor.dtype, out, tensor)
            }
        }
        if (dim == null) {
            // Reduce all elements to a scalar (rank-0)
            val outShape = Shape()
            val outData = dataFactory.init<T, V>(outShape, tensor.dtype) {
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        var acc = 0.0f
                        val dims = tensor.shape.dimensions
                        if (dims.isEmpty()) {
                            acc = tensor.data.get() as Float
                        } else if (dims.any { it == 0 }) {
                            // Empty tensor: by convention sum over all dims is zero
                            acc = 0.0f
                        } else {
                            val idx = IntArray(dims.size) { 0 }
                            while (true) {
                                acc += tensor.data.get(*idx) as Float
                                var d = dims.size - 1
                                while (d >= 0) {
                                    idx[d]++
                                    if (idx[d] < dims[d]) break
                                    idx[d] = 0
                                    d--
                                }
                                if (d < 0) break
                            }
                        }
                        @Suppress("UNCHECKED_CAST")
                        acc as V
                    }
                    sk.ainet.lang.types.Int32::class -> {
                        var acc = 0
                        val dims = tensor.shape.dimensions
                        if (dims.isEmpty()) {
                            acc = tensor.data.get() as Int
                        } else if (dims.any { it == 0 }) {
                            // Empty tensor: sum is zero
                            acc = 0
                        } else {
                            val idx = IntArray(dims.size) { 0 }
                            while (true) {
                                acc += tensor.data.get(*idx) as Int
                                var d = dims.size - 1
                                while (d >= 0) {
                                    idx[d]++
                                    if (idx[d] < dims[d]) break
                                    idx[d] = 0
                                    d--
                                }
                                if (d < 0) break
                            }
                        }
                        @Suppress("UNCHECKED_CAST")
                        acc as V
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for sum: ${tensor.dtype}")
                }
            }
            return newTensor(outData, tensor.dtype, tensor)
        } else {
            val nd = if (dim < 0) dim + rank else dim
            require(nd in 0 until rank) { "sum: dim ${dim} out of range for rank ${rank}" }
            val inDims = tensor.shape.dimensions
            val outDims = IntArray(rank - 1) { 0 }
            var oi = 0
            for (i in 0 until rank) {
                if (i == nd) continue
                outDims[oi++] = inDims[i]
            }
            val outShape = Shape(outDims)
            val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { outIdx ->
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        var acc = 0.0f
                        val inIdx = IntArray(rank)
                        var o = 0
                        for (i in 0 until rank) {
                            if (i == nd) continue
                            inIdx[i] = outIdx[o++]
                        }
                        for (k in 0 until inDims[nd]) {
                            inIdx[nd] = k
                            acc += tensor.data.get(*inIdx) as Float
                        }
                        @Suppress("UNCHECKED_CAST")
                        acc as V
                    }
                    sk.ainet.lang.types.Int32::class -> {
                        var acc = 0
                        val inIdx = IntArray(rank)
                        var o = 0
                        for (i in 0 until rank) {
                            if (i == nd) continue
                            inIdx[i] = outIdx[o++]
                        }
                        for (k in 0 until inDims[nd]) {
                            inIdx[nd] = k
                            acc += tensor.data.get(*inIdx) as Int
                        }
                        @Suppress("UNCHECKED_CAST")
                        acc as V
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for sum: ${tensor.dtype}")
                }
            }
            return newTensor(outData, tensor.dtype, tensor)
        }
    }

    @TensorOp()
    override fun <T : DType, V> argMax(tensor: Tensor<T, V>, dim: Int): Tensor<Int64, Long> = argExtreme(tensor, dim, max = true)

    @TensorOp()
    override fun <T : DType, V> argMin(tensor: Tensor<T, V>, dim: Int): Tensor<Int64, Long> = argExtreme(tensor, dim, max = false)

    /**
     * The position of the largest ([max]) or the smallest value along [dim]. A strict comparison
     * keeps the LOWEST index among equal values, and a NaN, which compares false, never wins.
     */
    private fun <T : DType, V> argExtreme(tensor: Tensor<T, V>, dim: Int, max: Boolean): Tensor<Int64, Long> {
        val name = if (max) "argMax" else "argMin"
        val rank = tensor.rank
        require(rank >= 1) { "$name: input must have rank >= 1" }
        val nd = if (dim < 0) dim + rank else dim
        require(nd in 0 until rank) { "$name: dim $dim out of range for rank $rank" }
        val inDims = tensor.shape.dimensions
        // Reduced (dim removed) shape; scalar -> Shape(1) to match VoidTensorOps.
        val reduced = IntArray(rank - 1)
        run { var o = 0; for (i in 0 until rank) if (i != nd) reduced[o++] = inDims[i] }
        val outShape = if (reduced.isEmpty()) Shape(1) else Shape(reduced)
        val outCount = reduced.fold(1) { a, b -> a * b }
        val n = inDims[nd]
        var inner = 1
        for (i in nd + 1 until rank) inner *= inDims[i]
        val outer = if (n * inner == 0) 0 else tensor.shape.volume / (n * inner)
        // Int64: the values are compared as integers, since two of them past 2^53 can be the
        // same double.
        int64Window(tensor)?.let { w ->
            val arr = w.arr
            val out = LongArray(outCount)
            for (o in 0 until outer) {
                val base = w.off + o * n * inner
                for (s in 0 until inner) {
                    var bestK = 0
                    var bestV = arr[base + s]
                    for (k in 1 until n) {
                        val v = arr[base + k * inner + s]
                        if (if (max) v > bestV else v < bestV) { bestV = v; bestK = k }
                    }
                    out[o * inner + s] = bestK.toLong()
                }
            }
            return int64Positions(outShape, out)
        }
        // Dense FP32: over the array, without a boxed read for each element. The best value
        // starts at the infinity no value beats, as in the path below, so the two agree on NaN.
        if (tensor.dtype == sk.ainet.lang.types.FP32::class) heapFloatWindow(tensor.data)?.let { w ->
            val arr = w.arr
            val out = LongArray(outCount)
            if (inner == 1) {
                // The last axis: one run of the array for each position.
                for (o in 0 until outer) {
                    val base = w.off + o * n
                    var bestK = 0
                    var bestV = if (max) Float.NEGATIVE_INFINITY else Float.POSITIVE_INFINITY
                    if (max) {
                        for (k in 0 until n) { val v = arr[base + k]; if (v > bestV) { bestV = v; bestK = k } }
                    } else {
                        for (k in 0 until n) { val v = arr[base + k]; if (v < bestV) { bestV = v; bestK = k } }
                    }
                    out[o] = bestK.toLong()
                }
            } else {
                // Any other axis: one pass over the rows of the block, with the best value of
                // every position kept beside its index, so the array is read in order.
                val best = FloatArray(inner)
                for (o in 0 until outer) {
                    val base = w.off + o * n * inner
                    val to = o * inner
                    best.fill(if (max) Float.NEGATIVE_INFINITY else Float.POSITIVE_INFINITY)
                    for (k in 0 until n) {
                        val row = base + k * inner
                        val position = k.toLong()
                        if (max) {
                            for (s in 0 until inner) { val v = arr[row + s]; if (v > best[s]) { best[s] = v; out[to + s] = position } }
                        } else {
                            for (s in 0 until inner) { val v = arr[row + s]; if (v < best[s]) { best[s] = v; out[to + s] = position } }
                        }
                    }
                }
            }
            return int64Positions(outShape, out)
        }
        // Every other type is compared as Double, which holds each Float, Int32, Int16 and Int8
        // value exactly.
        val positions = LongArray(outCount)
        val outIdx = IntArray(reduced.size)
        val inIdx = IntArray(rank)
        for (flat in 0 until outCount) {
            run { var o = 0; for (i in 0 until rank) if (i != nd) inIdx[i] = outIdx[o++] }
            var bestK = 0
            var bestV = if (max) Double.NEGATIVE_INFINITY else Double.POSITIVE_INFINITY
            for (k in 0 until inDims[nd]) {
                inIdx[nd] = k
                val v = (tensor.data.get(*inIdx) as Number).toDouble()
                if (if (max) v > bestV else v < bestV) { bestV = v; bestK = k }
            }
            positions[flat] = bestK.toLong()
            var d = reduced.size - 1
            while (d >= 0) { outIdx[d]++; if (outIdx[d] < reduced[d]) break; outIdx[d] = 0; d-- }
        }
        return int64Positions(outShape, positions)
    }

    /**
     * The product of every element, or along [dim]. One loop over the array for Int64, Int32
     * and dense FP32, in the order of the elements, so every platform gives the same bits.
     */
    @TensorOp()
    override fun <T : DType, V> prod(tensor: Tensor<T, V>, dim: Int?): Tensor<T, V> {
        val rank = tensor.rank
        val dims = tensor.shape.dimensions
        val volume = tensor.shape.volume
        val nd = dim?.let { if (it < 0) it + rank else it }
        if (nd != null) require(nd in 0 until rank) { "prod: dim $dim is outside a tensor of rank $rank" }
        // The blocks of the reduction: [outer] groups of [red] rows of [inner] elements.
        var outer = 1
        var inner = 1
        val red = if (nd == null) volume else dims[nd]
        if (nd != null) {
            for (i in 0 until nd) outer *= dims[i]
            for (i in nd + 1 until rank) inner *= dims[i]
        }
        val outShape = if (nd == null) Shape() else Shape(IntArray(rank - 1) { dims[if (it < nd) it else it + 1] })
        int64Window(tensor)?.let { src ->
            val arr = src.arr
            val out = LongArray(outer * inner) { 1L }
            for (o in 0 until outer) {
                val base = src.off + o * red * inner
                val to = o * inner
                if (inner == 1) {
                    var acc = 1L
                    for (k in 0 until red) acc *= arr[base + k]
                    out[to] = acc
                } else {
                    for (k in 0 until red) {
                        val row = base + k * inner
                        for (x in 0 until inner) out[to + x] *= arr[row + x]
                    }
                }
            }
            return longResult(outShape, tensor.dtype, out, tensor)
        }
        int32Window(tensor)?.let { src ->
            val arr = src.arr
            val out = IntArray(outer * inner) { 1 }
            for (o in 0 until outer) {
                val base = src.off + o * red * inner
                val to = o * inner
                if (inner == 1) {
                    var acc = 1
                    for (k in 0 until red) acc *= arr[base + k]
                    out[to] = acc
                } else {
                    for (k in 0 until red) {
                        val row = base + k * inner
                        for (x in 0 until inner) out[to + x] *= arr[row + x]
                    }
                }
            }
            @Suppress("UNCHECKED_CAST")
            return newTensor(dataFactory.wrapIntArray<T, Int>(outShape, tensor.dtype, out) as TensorData<T, V>, tensor.dtype, tensor)
        }
        if (tensor.dtype == sk.ainet.lang.types.FP32::class) heapFloatWindow(tensor.data)?.let { src ->
            val arr = src.arr
            val out = FloatArray(outer * inner) { 1f }
            for (o in 0 until outer) {
                val base = src.off + o * red * inner
                val to = o * inner
                if (inner == 1) {
                    var acc = 1f
                    for (k in 0 until red) acc *= arr[base + k]
                    out[to] = acc
                } else {
                    for (k in 0 until red) {
                        val row = base + k * inner
                        for (x in 0 until inner) out[to + x] *= arr[row + x]
                    }
                }
            }
            return floatResult(outShape, tensor.dtype, out, tensor)
        }
        // Every other type: element by element, as a Double, which holds each of their values.
        val out = DoubleArray(outer * inner) { 1.0 }
        val at = IntArray(rank)
        for (flat in 0 until volume) {
            var rest = flat
            for (d in rank - 1 downTo 0) { at[d] = rest % dims[d]; rest /= dims[d] }
            val group = if (nd == null) 0 else (flat / (red * inner)) * inner + flat % inner
            out[group] *= (tensor.data.get(*at) as Number).toDouble()
        }
        val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { index ->
            var flat = 0
            for (d in index.indices) flat = flat * outShape.dimensions[d] + index[d]
            @Suppress("UNCHECKED_CAST")
            when (tensor.dtype) {
                sk.ainet.lang.types.FP64::class -> out[flat]
                sk.ainet.lang.types.Int16::class -> out[flat].toInt().toShort()
                sk.ainet.lang.types.Int8::class -> out[flat].toInt().toByte()
                else -> out[flat].toFloat()
            } as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /**
     * The running sum along [dim]. One pass over the array for Int64, Int32 and dense FP32: a
     * row of the block is the row before it plus the input row, so the array is read and
     * written in order and every line is summed from its start.
     */
    @TensorOp()
    override fun <T : DType, V> cumSum(tensor: Tensor<T, V>, dim: Int): Tensor<T, V> {
        val rank = tensor.rank
        val dims = tensor.shape.dimensions
        val nd = if (dim < 0) dim + rank else dim
        require(nd in 0 until rank) { "cumSum: dim $dim is outside a tensor of rank $rank" }
        val n = dims[nd]
        var inner = 1
        for (i in nd + 1 until rank) inner *= dims[i]
        val volume = tensor.shape.volume
        val block = n * inner
        val outer = if (block == 0) 0 else volume / block
        int64Window(tensor)?.let { src ->
            val out = src.arr.copyOfRange(src.off, src.off + volume)
            for (o in 0 until outer) {
                val base = o * block
                if (inner == 1) {
                    var acc = 0L
                    for (k in 0 until n) { acc += out[base + k]; out[base + k] = acc }
                } else {
                    for (i in base + inner until base + block) out[i] += out[i - inner]
                }
            }
            return longResult(tensor.shape, tensor.dtype, out, tensor)
        }
        int32Window(tensor)?.let { src ->
            val out = src.arr.copyOfRange(src.off, src.off + volume)
            for (o in 0 until outer) {
                val base = o * block
                if (inner == 1) {
                    var acc = 0
                    for (k in 0 until n) { acc += out[base + k]; out[base + k] = acc }
                } else {
                    for (i in base + inner until base + block) out[i] += out[i - inner]
                }
            }
            @Suppress("UNCHECKED_CAST")
            return newTensor(dataFactory.wrapIntArray<T, Int>(tensor.shape, tensor.dtype, out) as TensorData<T, V>, tensor.dtype, tensor)
        }
        if (tensor.dtype == sk.ainet.lang.types.FP32::class) heapFloatWindow(tensor.data)?.let { src ->
            val out = src.arr.copyOfRange(src.off, src.off + volume)
            for (o in 0 until outer) {
                val base = o * block
                if (inner == 1) {
                    var acc = 0f
                    for (k in 0 until n) { acc += out[base + k]; out[base + k] = acc }
                } else {
                    for (i in base + inner until base + block) out[i] += out[i - inner]
                }
            }
            return floatResult(tensor.shape, tensor.dtype, out, tensor)
        }
        // Every other type: element by element, as a Double, which holds each of their values.
        val out = DoubleArray(volume)
        val at = IntArray(rank)
        for (flat in 0 until volume) {
            var rest = flat
            for (d in rank - 1 downTo 0) { at[d] = rest % dims[d]; rest /= dims[d] }
            val before = if (at[nd] == 0) 0.0 else out[flat - inner]
            out[flat] = before + (tensor.data.get(*at) as Number).toDouble()
        }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { index ->
            var flat = 0
            for (d in index.indices) flat = flat * dims[d] + index[d]
            @Suppress("UNCHECKED_CAST")
            when (tensor.dtype) {
                sk.ainet.lang.types.FP64::class -> out[flat]
                sk.ainet.lang.types.Int16::class -> out[flat].toInt().toShort()
                sk.ainet.lang.types.Int8::class -> out[flat].toInt().toByte()
                else -> out[flat].toFloat()
            } as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /**
     * The remainder with the sign of the divisor. Kotlin's `%` is exact and has the sign of the
     * dividend; the divisor is added where the two signs differ and the remainder is not zero.
     */
    @TensorOp()
    override fun <T : DType, V> remainder(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        floatBinaryFast(a, b) { x, y ->
            floatRemainder(x, y)
        }?.let { return it }
        longBinaryFast(a, b) { x, y ->
            if (y == 0L) x else {
                val r = x % y
                if (r != 0L && (r < 0L) != (y < 0L)) r + y else r
            }
        }?.let { return it }
        return elementwise(a, b) { av, bv, dtype ->
            @Suppress("UNCHECKED_CAST")
            when (dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = av as Float
                    val y = bv as Float
                    floatRemainder(x, y) as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    val x = av as Int
                    val y = bv as Int
                    if (y == 0) x as V else {
                        val r = x % y
                        (if (r != 0 && (r < 0) != (y < 0)) r + y else r) as V
                    }
                }
                else -> throw IllegalArgumentException("Unsupported dtype for remainder: $dtype")
            }
        }
    }

    /** A zero remainder takes the sign of the divisor too, as in Python and NumPy. */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun floatRemainder(x: Float, y: Float): Float {
        val r = floatFmod(x, y)
        return when {
            r == 0f -> if (y < 0f) -0f else 0f
            (r < 0f) != (y < 0f) -> r + y
            else -> r
        }
    }

    /**
     * `x % y` for floats, to the last bit, without the library call `%` is on every target
     * (#1788: one million of them took 10 ms on the JVM and 20 ms on Wasm, a division 0.5 ms).
     * Both floats are exact doubles, and while the quotient is below 2^28 the product of its
     * whole part and the divisor is one too, so `x - trunc(x / y) * y` is exact in doubles; the
     * quotient cannot be so near a whole number that its rounding moves it across. Anything
     * else (a larger quotient, an infinity, a NaN) goes to `%`.
     */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun floatFmod(x: Float, y: Float): Float {
        val xd = x.toDouble()
        val yd = y.toDouble()
        val q = xd / yd
        if (q > -2.68435456E8 && q < 2.68435456E8) {
            val r = (xd - q.toInt().toDouble() * yd).toFloat()
            // A zero has the sign of the dividend; a NaN here is 0 * infinity, which `%` answers.
            if (r == r) return if (r == 0f) (if (x.toRawBits() < 0) -0f else 0f) else r
        }
        return x % y
    }

    /** The remainder with the sign of the dividend, exact as Kotlin's `%` is. */
    @TensorOp()
    override fun <T : DType, V> fmod(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        floatBinaryFast(a, b) { x, y -> floatFmod(x, y) }?.let { return it }
        longBinaryFast(a, b) { x, y -> if (y == 0L) x else x % y }?.let { return it }
        return elementwise(a, b) { av, bv, dtype ->
            @Suppress("UNCHECKED_CAST")
            when (dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class ->
                    floatFmod(av as Float, bv as Float) as V
                sk.ainet.lang.types.Int32::class -> {
                    val x = av as Int
                    val y = bv as Int
                    (if (y == 0) x else x % y) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for fmod: $dtype")
            }
        }
    }

    /** The result of [argMax] and [argMin]: positions are Int64 whatever was searched, and carry no gradient. */
    private fun int64Positions(shape: Shape, positions: LongArray): Tensor<Int64, Long> {
        val data = dataFactory.wrapLongArray<Int64, Long>(shape, Int64::class, positions)
        return DataTensor(data, Int64::class, GradState(requiresGrad = false))
    }

    @TensorOp()
    override fun <T : DType, V> mean(
        tensor: Tensor<T, V>,
        dim: Int?
    ): Tensor<T, V> {
        val rank = tensor.rank
        if (tensor.dtype == Int64::class && tensor.volume > 0) {
            // As for Int32: the exact sum divided by the count, the quotient cut toward zero.
            val nd = if (dim == null) -1 else if (dim < 0) dim + rank else dim
            if (dim == null || nd in 0 until rank) {
                val count = if (dim == null) tensor.volume.toLong() else tensor.shape.dimensions[nd].toLong()
                longUnaryFast(sum(tensor, dim)) { x -> x / count }?.let { return it }
            }
        }
        if (tensor.volume > 0) floatBufferOf(tensor)?.let { src ->
            if (dim == null) {
                var acc = 0.0f
                for (i in src.indices) acc += src[i]
                return floatResult(Shape(), tensor.dtype, floatArrayOf(acc / tensor.volume.toFloat()), tensor)
            }
            val nd = if (dim < 0) dim + rank else dim
            if (nd in 0 until rank) {
                val dims = tensor.shape.dimensions
                var outer = 1
                for (i in 0 until nd) outer *= dims[i]
                val red = dims[nd]
                if (red > 0) {
                    var inner = 1
                    for (i in nd + 1 until rank) inner *= dims[i]
                    val out = FloatArray(outer * inner)
                    for (o in 0 until outer) {
                        val srcBase = o * red * inner
                        val outBase = o * inner
                        for (k in 0 until red) {
                            val rowBase = srcBase + k * inner
                            for (x in 0 until inner) out[outBase + x] += src[rowBase + x]
                        }
                    }
                    val invN = red.toFloat()
                    for (x in out.indices) out[x] /= invN
                    val outDims = IntArray(rank - 1)
                    var oi = 0
                    for (i in 0 until rank) { if (i == nd) continue; outDims[oi++] = dims[i] }
                    return floatResult(Shape(outDims), tensor.dtype, out, tensor)
                }
            }
        }
        if (dim == null) {
            val outShape = Shape()
            val count = if (tensor.volume == 0) 0 else tensor.volume
            val outData = dataFactory.init<T, V>(outShape, tensor.dtype) {
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        if (count == 0) {
                            @Suppress("UNCHECKED_CAST") (0.0f as V)
                        } else {
                            var acc = 0.0f
                            val dims = tensor.shape.dimensions
                            if (dims.isEmpty()) {
                                acc = tensor.data.get() as Float
                            } else {
                                val idx = IntArray(dims.size)
                                while (true) {
                                    acc += tensor.data.get(*idx) as Float
                                    var d = dims.size - 1
                                    while (d >= 0) {
                                        idx[d]++
                                        if (idx[d] < dims[d]) break
                                        idx[d] = 0
                                        d--
                                    }
                                    if (d < 0) break
                                }
                            }
                            @Suppress("UNCHECKED_CAST") (acc / count.toFloat()) as V
                        }
                    }
                    sk.ainet.lang.types.Int32::class -> {
                        if (count == 0) {
                            @Suppress("UNCHECKED_CAST") (0 as V)
                        } else {
                            var acc = 0
                            val dims = tensor.shape.dimensions
                            if (dims.isEmpty()) {
                                acc = tensor.data.get() as Int
                            } else {
                                val idx = IntArray(dims.size)
                                while (true) {
                                    acc += tensor.data.get(*idx) as Int
                                    var d = dims.size - 1
                                    while (d >= 0) {
                                        idx[d]++
                                        if (idx[d] < dims[d]) break
                                        idx[d] = 0
                                        d--
                                    }
                                    if (d < 0) break
                                }
                            }
                            @Suppress("UNCHECKED_CAST") (acc / count) as V
                        }
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for mean: ${tensor.dtype}")
                }
            }
            return newTensor(outData, tensor.dtype, tensor)
        } else {
            val nd = if (dim < 0) dim + rank else dim
            require(nd in 0 until rank) { "mean: dim ${dim} out of range for rank ${rank}" }
            val inDims = tensor.shape.dimensions
            val outDims = IntArray(rank - 1)
            var oi = 0
            for (i in 0 until rank) {
                if (i == nd) continue
                outDims[oi++] = inDims[i]
            }
            val outShape = Shape(outDims)
            val n = inDims[nd]
            val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { outIdx ->
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        if (n == 0) {
                            @Suppress("UNCHECKED_CAST") (0.0f as V)
                        } else {
                            var acc = 0.0f
                            val inIdx = IntArray(rank)
                            var o = 0
                            for (i in 0 until rank) {
                                if (i == nd) continue
                                inIdx[i] = outIdx[o++]
                            }
                            for (k in 0 until n) {
                                inIdx[nd] = k
                                acc += tensor.data.get(*inIdx) as Float
                            }
                            @Suppress("UNCHECKED_CAST") (acc / n.toFloat()) as V
                        }
                    }
                    sk.ainet.lang.types.Int32::class -> {
                        if (n == 0) {
                            @Suppress("UNCHECKED_CAST") (0 as V)
                        } else {
                            var acc = 0
                            val inIdx = IntArray(rank)
                            var o = 0
                            for (i in 0 until rank) {
                                if (i == nd) continue
                                inIdx[i] = outIdx[o++]
                            }
                            for (k in 0 until n) {
                                inIdx[nd] = k
                                acc += tensor.data.get(*inIdx) as Int
                            }
                            @Suppress("UNCHECKED_CAST") (acc / n) as V
                        }
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for mean: ${tensor.dtype}")
                }
            }
            return newTensor(outData, tensor.dtype, tensor)
        }
    }

    @TensorOp()
    override fun <T : DType, V> variance(
        tensor: Tensor<T, V>,
        dim: Int?
    ): Tensor<T, V> {
        val rank = tensor.rank
        if (dim == null) {
            val outShape = Shape()
            val n = tensor.volume
            val outData = dataFactory.init<T, V>(outShape, tensor.dtype) {
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        if (n == 0) {
                            @Suppress("UNCHECKED_CAST") (0.0f as V)
                        } else {
                            var sum = 0.0f
                            var sumSq = 0.0f
                            val dims = tensor.shape.dimensions
                            if (dims.isEmpty()) {
                                val x = tensor.data.get() as Float
                                sum = x
                                sumSq = x * x
                            } else {
                                val idx = IntArray(dims.size)
                                while (true) {
                                    val x = tensor.data.get(*idx) as Float
                                    sum += x
                                    sumSq += x * x
                                    var d = dims.size - 1
                                    while (d >= 0) {
                                        idx[d]++
                                        if (idx[d] < dims[d]) break
                                        idx[d] = 0
                                        d--
                                    }
                                    if (d < 0) break
                                }
                            }
                            val mean = sum / n.toFloat()
                            val varVal = (sumSq / n.toFloat()) - mean * mean
                            @Suppress("UNCHECKED_CAST") varVal as V
                        }
                    }
                    sk.ainet.lang.types.Int32::class -> {
                        if (n == 0) {
                            @Suppress("UNCHECKED_CAST") (0 as V)
                        } else {
                            var sum = 0L
                            var sumSq = 0L
                            val dims = tensor.shape.dimensions
                            if (dims.isEmpty()) {
                                val x = (tensor.data.get() as Int).toLong()
                                sum = x
                                sumSq = x * x
                            } else {
                                val idx = IntArray(dims.size)
                                while (true) {
                                    val x = (tensor.data.get(*idx) as Int).toLong()
                                    sum += x
                                    sumSq += x * x
                                    var d = dims.size - 1
                                    while (d >= 0) {
                                        idx[d]++
                                        if (idx[d] < dims[d]) break
                                        idx[d] = 0
                                        d--
                                    }
                                    if (d < 0) break
                                }
                            }
                            val meanNum = sum / n.toLong()
                            val varNum = (sumSq / n.toLong()) - meanNum * meanNum
                            @Suppress("UNCHECKED_CAST") (varNum.toInt() as V)
                        }
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for variance: ${tensor.dtype}")
                }
            }
            return newTensor(outData, tensor.dtype, tensor)
        } else {
            val nd = if (dim < 0) dim + rank else dim
            require(nd in 0 until rank) { "variance: dim ${dim} out of range for rank ${rank}" }
            val inDims = tensor.shape.dimensions
            val outDims = IntArray(rank - 1)
            var oi = 0
            for (i in 0 until rank) {
                if (i == nd) continue
                outDims[oi++] = inDims[i]
            }
            val outShape = Shape(outDims)
            val n = inDims[nd]
            val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { outIdx ->
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        if (n == 0) {
                            @Suppress("UNCHECKED_CAST") (0.0f as V)
                        } else {
                            var sum = 0.0f
                            var sumSq = 0.0f
                            val inIdx = IntArray(rank)
                            var o = 0
                            for (i in 0 until rank) {
                                if (i == nd) continue
                                inIdx[i] = outIdx[o++]
                            }
                            for (k in 0 until n) {
                                inIdx[nd] = k
                                val x = tensor.data.get(*inIdx) as Float
                                sum += x
                                sumSq += x * x
                            }
                            val mean = sum / n.toFloat()
                            val varVal = (sumSq / n.toFloat()) - mean * mean
                            @Suppress("UNCHECKED_CAST") varVal as V
                        }
                    }
                    sk.ainet.lang.types.Int32::class -> {
                        if (n == 0) {
                            @Suppress("UNCHECKED_CAST") (0 as V)
                        } else {
                            var sum = 0L
                            var sumSq = 0L
                            val inIdx = IntArray(rank)
                            var o = 0
                            for (i in 0 until rank) {
                                if (i == nd) continue
                                inIdx[i] = outIdx[o++]
                            }
                            for (k in 0 until n) {
                                inIdx[nd] = k
                                val x = (tensor.data.get(*inIdx) as Int).toLong()
                                sum += x
                                sumSq += x * x
                            }
                            val meanNum = sum / n.toLong()
                            val varNum = (sumSq / n.toLong()) - meanNum * meanNum
                            @Suppress("UNCHECKED_CAST") (varNum.toInt() as V)
                        }
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for variance: ${tensor.dtype}")
                }
            }
            return newTensor(outData, tensor.dtype, tensor)
        }
    }

    @TensorOp()
    override fun <T : DType, V> sqrt(tensor: Tensor<T, V>): Tensor<T, V> {
        require(
            tensor.dtype == sk.ainet.lang.types.FP32::class ||
                tensor.dtype == sk.ainet.lang.types.FP16::class ||
                tensor.dtype == sk.ainet.lang.types.BF16::class
        ) { "sqrt supports only FP16/FP32, got ${tensor.dtype}" }

        floatUnaryFast(tensor) { x -> sqrt(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val v = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            sqrt(v) as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /**
     * Element-wise power: `c[i] = a[i] ^ b[i]`. Integer-valued exponents
     * use repeated multiply for stability; everything else routes through
     * `kotlin.math.pow`. Shape contract: shapes must match exactly (no
     * broadcasting yet — caller's responsibility).
     */
    override fun <T : DType, V> pow(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        require(
            a.dtype == sk.ainet.lang.types.FP32::class ||
                a.dtype == sk.ainet.lang.types.FP16::class ||
                a.dtype == sk.ainet.lang.types.BF16::class
        ) { "pow supports only FP16/FP32, got ${a.dtype}" }
        require(a.shape == b.shape) { "pow requires matching shapes; got ${a.shape} and ${b.shape}" }
        floatBinaryFast(a, b) { x, y -> scalarPow(x, y) }?.let { return it }
        val outData = dataFactory.init<T, V>(a.shape, a.dtype) { idx ->
            val av = a.data.get(*idx) as Float
            val bv = b.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            scalarPow(av, bv) as V
        }
        return newTensor(outData, a.dtype, a)
    }

    /**
     * Element-wise scalar power: `c[i] = a[i] ^ n`. Small-integer
     * exponents (|n| <= 16) use repeated multiply for exactness; all
     * other values route through `kotlin.math.pow`.
     */
    override fun <T : DType, V> powScalar(a: Tensor<T, V>, n: Number): Tensor<T, V> {
        require(
            a.dtype == sk.ainet.lang.types.FP32::class ||
                a.dtype == sk.ainet.lang.types.FP16::class ||
                a.dtype == sk.ainet.lang.types.BF16::class
        ) { "powScalar supports only FP16/FP32, got ${a.dtype}" }
        val nFloat = n.toFloat()
        val nInt = n.toInt()
        val isSmallInt = nFloat == nInt.toFloat() && kotlin.math.abs(nInt) <= 16
        floatUnaryFast(a) { x -> if (isSmallInt) integerPow(x, nInt) else scalarPow(x, nFloat) }?.let { return it }
        val outData = dataFactory.init<T, V>(a.shape, a.dtype) { idx ->
            val av = a.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            (if (isSmallInt) integerPow(av, nInt) else scalarPow(av, nFloat)) as V
        }
        return newTensor(outData, a.dtype, a)
    }

    /** Repeated-multiply for small integer exponents. Handles n < 0 via reciprocal. */
    private fun integerPow(base: Float, n: Int): Float {
        if (n == 0) return 1f
        if (n < 0) return 1f / integerPow(base, -n)
        var result = 1f
        var b = base
        var e = n
        while (e > 0) {
            if (e and 1 == 1) result *= b
            b *= b
            e = e ushr 1
        }
        return result
    }

    private fun scalarPow(base: Float, exp: Float): Float =
        base.toDouble().pow(exp.toDouble()).toFloat()

    /**
     * Element-wise natural log: `c[i] = ln(a[i])`. Negative or zero
     * inputs follow `kotlin.math.ln` semantics (negative → NaN, zero
     * → -Infinity). Mirror of `stablehlo.log`.
     */
    override fun <T : DType, V> log(tensor: Tensor<T, V>): Tensor<T, V> {
        require(
            tensor.dtype == sk.ainet.lang.types.FP32::class ||
                tensor.dtype == sk.ainet.lang.types.FP16::class ||
                tensor.dtype == sk.ainet.lang.types.BF16::class
        ) { "log supports only FP16/FP32, got ${tensor.dtype}" }
        floatUnaryFast(tensor) { x -> ln(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val v = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            ln(v) as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /** Element-wise base-2 log: `c[i] = log2(a[i])`. */
    override fun <T : DType, V> log2(tensor: Tensor<T, V>): Tensor<T, V> {
        require(
            tensor.dtype == sk.ainet.lang.types.FP32::class ||
                tensor.dtype == sk.ainet.lang.types.FP16::class ||
                tensor.dtype == sk.ainet.lang.types.BF16::class
        ) { "log2 supports only FP16/FP32, got ${tensor.dtype}" }
        floatUnaryFast(tensor) { x -> kmLog2(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val v = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            kmLog2(v) as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /** Element-wise base-10 log: `c[i] = log10(a[i])`. */
    override fun <T : DType, V> log10(tensor: Tensor<T, V>): Tensor<T, V> {
        require(
            tensor.dtype == sk.ainet.lang.types.FP32::class ||
                tensor.dtype == sk.ainet.lang.types.FP16::class ||
                tensor.dtype == sk.ainet.lang.types.BF16::class
        ) { "log10 supports only FP16/FP32, got ${tensor.dtype}" }
        floatUnaryFast(tensor) { x -> kmLog10(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val v = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            kmLog10(v) as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    // ---- TinyFoA ops: abs, sign, clamp, lt, ge ----

    @TensorOp()
    override fun <T : DType, V> abs(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.abs(x) }?.let { return it }
        // The smallest Int64 has no positive counterpart and stays what it is, as in `Long` arithmetic.
        longUnaryFast(tensor) { x -> if (x < 0L) -x else x }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    kotlin.math.abs(v) as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    val v = tensor.data.get(*idx) as Int
                    @Suppress("UNCHECKED_CAST")
                    kotlin.math.abs(v) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for abs: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> sign(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> if (x > 0f) 1f else if (x < 0f) -1f else 0f }?.let { return it }
        longUnaryFast(tensor) { x -> if (x > 0L) 1L else if (x < 0L) -1L else 0L }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    (if (v > 0f) 1f else if (v < 0f) -1f else 0f) as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    val v = tensor.data.get(*idx) as Int
                    @Suppress("UNCHECKED_CAST")
                    (if (v > 0) 1 else if (v < 0) -1 else 0) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for sign: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    // floor, ceil, round: the plain loop is the kernel on every tier but Apple. On the JVM HotSpot
    // vectorises it to nearly the speed of a copy (measured on 1M floats: the loop 0.13 ms, a
    // copy 0.10 ms); a Vector API kernel that rounds through an int was 2.5 times slower as an op.
    @TensorOp()
    override fun <T : DType, V> floor(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.floor(x) }?.let { return it }
        longUnaryFast(tensor) { x -> x }?.let { return it }
        return wholeNumbers(tensor) { kotlin.math.floor(it) }
    }

    @TensorOp()
    override fun <T : DType, V> ceil(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.ceil(x) }?.let { return it }
        longUnaryFast(tensor) { x -> x }?.let { return it }
        return wholeNumbers(tensor) { kotlin.math.ceil(it) }
    }

    // A half goes to the even neighbour on every target; roundHalfEven is the fastest form of it there.
    @TensorOp()
    override fun <T : DType, V> round(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> roundHalfEven(x) }?.let { return it }
        longUnaryFast(tensor) { x -> x }?.let { return it }
        return wholeNumbers(tensor) { kotlin.math.round(it) }
    }

    /** Floor, ceiling or rounding, one element at a time, for data the fast path does not read. An integer is whole already. */
    private inline fun <T : DType, V> wholeNumbers(tensor: Tensor<T, V>, crossinline whole: (Double) -> Double): Tensor<T, V> {
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val whole: Any? = when (val v = tensor.data.get(*idx)) {
                is Float -> whole(v.toDouble()).toFloat()
                is Double -> whole(v)
                else -> v
            }
            @Suppress("UNCHECKED_CAST")
            whole as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> clamp(tensor: Tensor<T, V>, minVal: Float, maxVal: Float): Tensor<T, V> {
        require(minVal <= maxVal) { "clamp: minVal ($minVal) must be <= maxVal ($maxVal)" }
        floatUnaryFast(tensor) { x -> x.coerceIn(minVal, maxVal) }?.let { return it }
        if (tensor.dtype == Int64::class) {
            // The bounds are floats: each becomes the integer it holds, toward zero, and an
            // infinite one the end of the Int64 range.
            val lo = minVal.toLong()
            val hi = maxVal.toLong()
            longUnaryFast(tensor) { x -> if (x < lo) lo else if (x > hi) hi else x }?.let { return it }
        }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    v.coerceIn(minVal, maxVal) as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    val v = tensor.data.get(*idx) as Int
                    @Suppress("UNCHECKED_CAST")
                    v.coerceIn(minVal.toInt(), maxVal.toInt()) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for clamp: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> lt(tensor: Tensor<T, V>, value: Float): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> if (x < value) 1f else 0f }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    (if (v < value) 1f else 0f) as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    val v = tensor.data.get(*idx) as Int
                    @Suppress("UNCHECKED_CAST")
                    (if (v < value.toInt()) 1 else 0) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for lt: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> ge(tensor: Tensor<T, V>, value: Float): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> if (x >= value) 1f else 0f }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val v = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    (if (v >= value) 1f else 0f) as V
                }
                sk.ainet.lang.types.Int32::class -> {
                    val v = tensor.data.get(*idx) as Int
                    @Suppress("UNCHECKED_CAST")
                    (if (v >= value.toInt()) 1 else 0) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for ge: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    // ---- comparisons, logic and where on Bool tensors (#1705) ----
    //
    // FP32 and Int32 operands, and Bool ones, are read in place and handed to a kernel one run at
    // a time (see BroadcastRuns): a loop over plain arrays with no index arithmetic in it. The
    // kernels are those of BoolKernels; the `...Run` functions below are the ones a platform
    // with wider instructions replaces. Every other element type takes the reference path at the
    // end of each operation.

    private class ByteWindow(val arr: ByteArray, val off: Int)

    /** The bytes behind [tensor], read in place when they are on the heap and gap-free. */
    private fun boolWindow(tensor: Tensor<Bool, Boolean>): ByteWindow {
        val view = tensor.data.view
        if (view != null && view.isContiguous) {
            val heap = view.storage as? Storage.Heap
            val bytes = heap?.bytes
            if (heap != null && bytes != null) return ByteWindow(bytes, heap.arrayOffset + view.layout.offsetElements.toInt())
        }
        val values = tensor.data.copyToFloatArray()
        return ByteWindow(ByteArray(values.size) { if (values[it] != 0f) 1 else 0 }, 0)
    }

    private fun int32Window(tensor: Tensor<*, *>): IntWindow? =
        if (tensor.dtype == sk.ainet.lang.types.Int32::class) heapIntWindow(tensor.data) else null

    private fun int64Window(tensor: Tensor<*, *>): LongWindow? =
        if (tensor.dtype == Int64::class) heapLongWindow(tensor.data) else null

    private fun boolTensor(shape: Shape, bits: ByteArray): Tensor<Bool, Boolean> =
        DataTensor(dataFactory.wrapByteArray<Bool, Boolean>(shape, Bool::class, bits), Bool::class)

    /** The kernel of a logic operation on two runs. */
    internal open fun logicRun(op: Logic, a: ByteArray, ao: Int, b: ByteArray, bo: Int, out: ByteArray, oo: Int, n: Int) {
        BoolKernels.logic(op, a, ao, b, bo, out, oo, n)
    }

    /** The kernel of `logicalNot`. */
    internal open fun notRun(a: ByteArray, ao: Int, out: ByteArray, oo: Int, n: Int) {
        BoolKernels.not(a, ao, out, oo, n)
    }

    /** The kernel of `where` on floats; a step is 1 for a run and 0 for one value. */
    internal open fun selectFloatRun(
        condition: ByteArray, co: Int,
        a: FloatArray, ao: Int, sa: Int,
        b: FloatArray, bo: Int, sb: Int,
        out: FloatArray, oo: Int, n: Int,
    ) {
        BoolKernels.selectFloats(condition, co, a, ao, sa, b, bo, sb, out, oo, n)
    }

    private fun <T : DType, V> compare(a: Tensor<T, V>, b: Tensor<T, V>, name: String, comparison: Comparison): Tensor<Bool, Boolean> {
        require(a.dtype == b.dtype) {
            "$name: the operands differ in element type, ${a.dtype.simpleName} and ${b.dtype.simpleName}"
        }
        val outShape = broadcastShapes(a.shape, b.shape)
        val bits = ByteArray(outShape.volume)

        val fa = heapFloatWindow(a.data)
        val fb = heapFloatWindow(b.data)
        if (fa != null && fb != null) {
            val runs = BroadcastRuns(outShape, a.shape, b.shape)
            val n = runs.length
            val rowA = runs.step(0) == 1 || n == 1
            val rowB = runs.step(1) == 1 || n == 1
            for (r in 0 until runs.count) {
                val ao = fa.off + runs.start(0, r)
                val bo = fb.off + runs.start(1, r)
                when {
                    rowA && rowB -> BoolKernels.compareFloats(comparison, fa.arr, ao, fb.arr, bo, bits, r * n, n)
                    rowA -> BoolKernels.compareFloatsWithValue(comparison, fa.arr, ao, fb.arr[bo], bits, r * n, n)
                    else -> BoolKernels.compareFloatsWithValue(comparison.mirrored, fb.arr, bo, fa.arr[ao], bits, r * n, n)
                }
            }
            return boolTensor(outShape, bits)
        }

        val ia = int32Window(a)
        val ib = int32Window(b)
        if (ia != null && ib != null) {
            val runs = BroadcastRuns(outShape, a.shape, b.shape)
            val n = runs.length
            val rowA = runs.step(0) == 1 || n == 1
            val rowB = runs.step(1) == 1 || n == 1
            for (r in 0 until runs.count) {
                val ao = ia.off + runs.start(0, r)
                val bo = ib.off + runs.start(1, r)
                when {
                    rowA && rowB -> BoolKernels.compareInts(comparison, ia.arr, ao, ib.arr, bo, bits, r * n, n)
                    rowA -> BoolKernels.compareIntsWithValue(comparison, ia.arr, ao, ib.arr[bo], bits, r * n, n)
                    else -> BoolKernels.compareIntsWithValue(comparison.mirrored, ib.arr, bo, ia.arr[ao], bits, r * n, n)
                }
            }
            return boolTensor(outShape, bits)
        }

        val la = int64Window(a)
        val lb = int64Window(b)
        if (la != null && lb != null) {
            val runs = BroadcastRuns(outShape, a.shape, b.shape)
            val n = runs.length
            val rowA = runs.step(0) == 1 || n == 1
            val rowB = runs.step(1) == 1 || n == 1
            for (r in 0 until runs.count) {
                val ao = la.off + runs.start(0, r)
                val bo = lb.off + runs.start(1, r)
                when {
                    rowA && rowB -> BoolKernels.compareLongs(comparison, la.arr, ao, lb.arr, bo, bits, r * n, n)
                    rowA -> BoolKernels.compareLongsWithValue(comparison, la.arr, ao, lb.arr[bo], bits, r * n, n)
                    else -> BoolKernels.compareLongsWithValue(comparison.mirrored, lb.arr, bo, la.arr[ao], bits, r * n, n)
                }
            }
            return boolTensor(outShape, bits)
        }
        // A double does not hold every 64-bit integer: no path through doubles for Int64.
        require(a.dtype != Int64::class) { "$name: an Int64 operand has to be dense data on the heap" }

        // Reference path. Doubles hold every value the remaining element types store exactly.
        val pa = broadcastPositions(a.shape, outShape)
        val pb = broadcastPositions(b.shape, outShape)
        val x = elementsAsDoubles(a)
        val y = elementsAsDoubles(b)
        for (i in bits.indices) {
            if (comparison.holds(x[pa?.get(i) ?: i], y[pb?.get(i) ?: i])) bits[i] = 1
        }
        return boolTensor(outShape, bits)
    }

    /** The values of [tensor] as doubles, in row-major order, in a new array. */
    private fun elementsAsDoubles(tensor: Tensor<*, *>): DoubleArray {
        val data = tensor.data
        val strides = rowMajorStrides(tensor.shape)
        return DoubleArray(tensor.shape.volume) { elementAsDouble(data.get(*flatIndexToIndices(it, strides))) }
    }

    private fun logic(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>, op: Logic): Tensor<Bool, Boolean> {
        val outShape = broadcastShapes(a.shape, b.shape)
        val bits = ByteArray(outShape.volume)
        val wa = boolWindow(a)
        val wb = boolWindow(b)
        val runs = BroadcastRuns(outShape, a.shape, b.shape)
        val n = runs.length
        val rowA = runs.step(0) == 1 || n == 1
        val rowB = runs.step(1) == 1 || n == 1
        for (r in 0 until runs.count) {
            val ao = wa.off + runs.start(0, r)
            val bo = wb.off + runs.start(1, r)
            when {
                rowA && rowB -> logicRun(op, wa.arr, ao, wb.arr, bo, bits, r * n, n)
                rowA -> BoolKernels.logicWithValue(op, wa.arr, ao, wb.arr[bo] != ZERO_BYTE, bits, r * n, n)
                else -> BoolKernels.logicWithValue(op, wb.arr, bo, wa.arr[ao] != ZERO_BYTE, bits, r * n, n)
            }
        }
        return boolTensor(outShape, bits)
    }

    @TensorOp()
    override fun <T : DType, V> greater(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        compare(a, b, "greater", Comparison.GREATER)

    @TensorOp()
    override fun <T : DType, V> greaterEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        compare(a, b, "greaterEqual", Comparison.GREATER_EQUAL)

    @TensorOp()
    override fun <T : DType, V> less(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        compare(a, b, "less", Comparison.LESS)

    @TensorOp()
    override fun <T : DType, V> lessEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        compare(a, b, "lessEqual", Comparison.LESS_EQUAL)

    @TensorOp()
    override fun <T : DType, V> equal(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        compare(a, b, "equal", Comparison.EQUAL)

    @TensorOp()
    override fun <T : DType, V> notEqual(a: Tensor<T, V>, b: Tensor<T, V>): Tensor<Bool, Boolean> =
        compare(a, b, "notEqual", Comparison.NOT_EQUAL)

    @TensorOp()
    override fun logicalNot(tensor: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> {
        val window = boolWindow(tensor)
        val bits = ByteArray(tensor.shape.volume)
        notRun(window.arr, window.off, bits, 0, bits.size)
        return boolTensor(tensor.shape, bits)
    }

    @TensorOp()
    override fun logicalAnd(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> = logic(a, b, Logic.AND)

    @TensorOp()
    override fun logicalOr(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> = logic(a, b, Logic.OR)

    @TensorOp()
    override fun logicalXor(a: Tensor<Bool, Boolean>, b: Tensor<Bool, Boolean>): Tensor<Bool, Boolean> = logic(a, b, Logic.XOR)

    @TensorOp()
    override fun <T : DType, V> where(condition: Tensor<Bool, Boolean>, a: Tensor<T, V>, b: Tensor<T, V>): Tensor<T, V> {
        require(a.dtype == b.dtype) {
            "where: the two branches differ in element type, ${a.dtype.simpleName} and ${b.dtype.simpleName}"
        }
        val outShape = broadcastShapes(condition.shape, broadcastShapes(a.shape, b.shape))
        val chosen = boolWindow(condition)

        val fa = heapFloatWindow(a.data)
        val fb = heapFloatWindow(b.data)
        if (fa != null && fb != null) {
            val out = FloatArray(outShape.volume)
            val runs = BroadcastRuns(outShape, condition.shape, a.shape, b.shape)
            val n = runs.length
            val sa = runs.step(1)
            val sb = runs.step(2)
            val oneCondition = runs.step(0) == 0 && n > 1
            for (r in 0 until runs.count) {
                val co = chosen.off + runs.start(0, r)
                val ao = fa.off + runs.start(1, r)
                val bo = fb.off + runs.start(2, r)
                val oo = r * n
                if (oneCondition) {
                    // One condition for the whole run: a copy of one branch.
                    val taken = chosen.arr[co] != ZERO_BYTE
                    val from = if (taken) fa.arr else fb.arr
                    val start = if (taken) ao else bo
                    if ((if (taken) sa else sb) == 1) from.copyInto(out, oo, start, start + n) else out.fill(from[start], oo, oo + n)
                } else {
                    selectFloatRun(chosen.arr, co, fa.arr, ao, sa, fb.arr, bo, sb, out, oo, n)
                }
            }
            return floatResult(outShape, a.dtype, out, a, b)
        }

        val ia = int32Window(a)
        val ib = int32Window(b)
        if (ia != null && ib != null) {
            val out = IntArray(outShape.volume)
            val runs = BroadcastRuns(outShape, condition.shape, a.shape, b.shape)
            val n = runs.length
            val sa = runs.step(1)
            val sb = runs.step(2)
            val oneCondition = runs.step(0) == 0 && n > 1
            for (r in 0 until runs.count) {
                val co = chosen.off + runs.start(0, r)
                val ao = ia.off + runs.start(1, r)
                val bo = ib.off + runs.start(2, r)
                val oo = r * n
                if (oneCondition) {
                    val taken = chosen.arr[co] != ZERO_BYTE
                    val from = if (taken) ia.arr else ib.arr
                    val start = if (taken) ao else bo
                    if ((if (taken) sa else sb) == 1) from.copyInto(out, oo, start, start + n) else out.fill(from[start], oo, oo + n)
                } else {
                    BoolKernels.selectInts(chosen.arr, co, ia.arr, ao, sa, ib.arr, bo, sb, out, oo, n)
                }
            }
            @Suppress("UNCHECKED_CAST")
            val outData = dataFactory.wrapIntArray<T, Int>(outShape, a.dtype, out) as TensorData<T, V>
            return newTensor(outData, a.dtype, a, b)
        }

        val la = int64Window(a)
        val lb = int64Window(b)
        if (la != null && lb != null) {
            val out = LongArray(outShape.volume)
            val runs = BroadcastRuns(outShape, condition.shape, a.shape, b.shape)
            val n = runs.length
            val sa = runs.step(1)
            val sb = runs.step(2)
            val oneCondition = runs.step(0) == 0 && n > 1
            for (r in 0 until runs.count) {
                val co = chosen.off + runs.start(0, r)
                val ao = la.off + runs.start(1, r)
                val bo = lb.off + runs.start(2, r)
                val oo = r * n
                if (oneCondition) {
                    val taken = chosen.arr[co] != ZERO_BYTE
                    val from = if (taken) la.arr else lb.arr
                    val start = if (taken) ao else bo
                    if ((if (taken) sa else sb) == 1) from.copyInto(out, oo, start, start + n) else out.fill(from[start], oo, oo + n)
                } else {
                    BoolKernels.selectLongs(chosen.arr, co, la.arr, ao, sa, lb.arr, bo, sb, out, oo, n)
                }
            }
            return longResult(outShape, a.dtype, out, a, b)
        }

        // Reference path, for the element types without a kernel.
        val conditionStrides = rowMajorStrides(condition.shape)
        val outData = dataFactory.init<T, V>(outShape, a.dtype) { idx ->
            val ci = mapIndex(idx, condition.shape)
            var position = 0
            for (i in ci.indices) position += ci[i] * conditionStrides[i]
            if (chosen.arr[chosen.off + position] != ZERO_BYTE) {
                a.data.get(*mapIndex(idx, a.shape))
            } else {
                b.data.get(*mapIndex(idx, b.shape))
            }
        }
        return newTensor(outData, a.dtype, a, b)
    }

    // ---- narrow, pad2d, unfold ----

    @TensorOp()
    override fun <T : DType, V> narrow(tensor: Tensor<T, V>, dim: Int, start: Int, length: Int): Tensor<T, V> {
        val actualDim = if (dim < 0) tensor.shape.rank + dim else dim
        require(actualDim in 0 until tensor.shape.rank) { "narrow dim $dim out of bounds for rank ${tensor.shape.rank}" }
        require(start >= 0 && start + length <= tensor.shape.dimensions[actualDim]) {
            "narrow: start=$start length=$length exceeds dim size ${tensor.shape.dimensions[actualDim]}"
        }
        val resultDims = tensor.shape.dimensions.copyOf()
        resultDims[actualDim] = length
        val outShape = Shape(resultDims)
        floatWindowOf(tensor)?.let { src ->
            // Dense floats: each run of `length` slices along the axis is one block of the source.
            val dims = tensor.shape.dimensions
            var inner = 1
            for (i in actualDim + 1 until dims.size) inner *= dims[i]
            var outer = 1
            for (i in 0 until actualDim) outer *= dims[i]
            val srcRun = dims[actualDim] * inner
            val outRun = length * inner
            val out = FloatArray(outer * outRun)
            if (outRun > 0) {
                val first = src.off + start * inner
                for (o in 0 until outer) {
                    src.arr.copyInto(out, o * outRun, first + o * srcRun, first + o * srcRun + outRun)
                }
            }
            return floatResult(outShape, tensor.dtype, out, tensor)
        }
        int64Window(tensor)?.let { src -> return narrowLongs(tensor, src, actualDim, start, length) }
        int32Window(tensor)?.let { src -> return narrowInts(tensor, src, actualDim, start, length) }
        val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { idx ->
            val srcIdx = idx.copyOf()
            srcIdx[actualDim] = srcIdx[actualDim] + start
            tensor.data.get(*srcIdx)
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /** [length] slices of an Int64 [tensor] along [dim], from [start] on, as block copies out of [src]. */
    private fun <T : DType, V> narrowLongs(tensor: Tensor<T, V>, src: LongWindow, dim: Int, start: Int, length: Int): Tensor<T, V> {
        val dims = tensor.shape.dimensions
        var inner = 1
        for (i in dim + 1 until dims.size) inner *= dims[i]
        var outer = 1
        for (i in 0 until dim) outer *= dims[i]
        val srcRun = dims[dim] * inner
        val outRun = length * inner
        val out = LongArray(outer * outRun)
        if (outRun > 0) {
            val first = src.off + start * inner
            for (o in 0 until outer) src.arr.copyInto(out, o * outRun, first + o * srcRun, first + o * srcRun + outRun)
        }
        val outDims = dims.copyOf()
        outDims[dim] = length
        return longResult(Shape(outDims), tensor.dtype, out, tensor)
    }
    /** [length] slices of an Int32 [tensor] along [dim], from [start] on, as block copies out of [src]. */
    private fun <T : DType, V> narrowInts(tensor: Tensor<T, V>, src: IntWindow, dim: Int, start: Int, length: Int): Tensor<T, V> {
        val dims = tensor.shape.dimensions
        var inner = 1
        for (i in dim + 1 until dims.size) inner *= dims[i]
        var outer = 1
        for (i in 0 until dim) outer *= dims[i]
        val srcRun = dims[dim] * inner
        val outRun = length * inner
        val out = IntArray(outer * outRun)
        if (outRun > 0) {
            val first = src.off + start * inner
            for (o in 0 until outer) src.arr.copyInto(out, o * outRun, first + o * srcRun, first + o * srcRun + outRun)
        }
        val outDims = dims.copyOf()
        outDims[dim] = length
        return intResult(Shape(outDims), tensor.dtype, out, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> pad2d(tensor: Tensor<T, V>, padLeft: Int, padRight: Int, padTop: Int, padBottom: Int): Tensor<T, V> {
        require(tensor.shape.rank == 4) { "pad2d requires 4D tensor [N,C,H,W], got rank ${tensor.shape.rank}" }
        val (n, c, h, w) = tensor.shape.dimensions.toList()
        val newH = h + padTop + padBottom
        val newW = w + padLeft + padRight
        val outShape = Shape(n, c, newH, newW)
        val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { idx ->
            val srcRow = idx[2] - padTop
            val srcCol = idx[3] - padLeft
            if (srcRow in 0 until h && srcCol in 0 until w) {
                tensor.data.get(idx[0], idx[1], srcRow, srcCol)
            } else {
                // Zero padding
                when (tensor.dtype) {
                    sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                        @Suppress("UNCHECKED_CAST") (0f as V)
                    }
                    sk.ainet.lang.types.Int32::class -> {
                        @Suppress("UNCHECKED_CAST") (0 as V)
                    }
                    else -> throw IllegalArgumentException("Unsupported dtype for pad2d: ${tensor.dtype}")
                }
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> unfold(tensor: Tensor<T, V>, dim: Int, size: Int, step: Int): Tensor<T, V> {
        val actualDim = if (dim < 0) tensor.shape.rank + dim else dim
        require(actualDim in 0 until tensor.shape.rank) { "unfold dim $dim out of bounds for rank ${tensor.shape.rank}" }
        val dimSize = tensor.shape.dimensions[actualDim]
        require(size <= dimSize) { "unfold size $size > dim size $dimSize" }
        val numWindows = (dimSize - size) / step + 1
        val resultDims = IntArray(tensor.shape.rank + 1)
        for (i in 0 until tensor.shape.rank) {
            resultDims[i] = if (i == actualDim) numWindows else tensor.shape.dimensions[i]
        }
        resultDims[tensor.shape.rank] = size
        val outShape = Shape(resultDims)
        floatWindowOf(tensor)?.let { src ->
            // Dense floats: walk the source by its strides instead of one index array per element.
            val dims = tensor.shape.dimensions
            var inner = 1
            for (i in actualDim + 1 until dims.size) inner *= dims[i]
            var outer = 1
            for (i in 0 until actualDim) outer *= dims[i]
            val srcRun = dimSize * inner
            val out = FloatArray(outer * numWindows * inner * size)
            val sa = src.arr
            var o = 0
            val windowStride = step * inner
            for (block in 0 until outer) {
                var windowBase = src.off + block * srcRun
                when {
                    // One element per window is a slice with a step: the rest of the axes in one block,
                    size == 1 && inner >= BLOCK_COPY_FROM -> for (w in 0 until numWindows) {
                        sa.copyInto(out, o, windowBase, windowBase + inner)
                        o += inner
                        windowBase += windowStride
                    }
                    // or, on the last axis, every step-th float.
                    size == 1 && inner == 1 -> for (w in 0 until numWindows) {
                        out[o++] = sa[windowBase]
                        windowBase += step
                    }
                    else -> for (w in 0 until numWindows) {
                        for (i in 0 until inner) {
                            var p = windowBase + i
                            for (k in 0 until size) {
                                out[o++] = sa[p]
                                p += inner
                            }
                        }
                        windowBase += windowStride
                    }
                }
            }
            return floatResult(outShape, tensor.dtype, out, tensor)
        }
        // Dense integers: the same walk over the array of the integers.
        int64Window(tensor)?.let { src ->
            val out = unfoldLongs(src.arr, src.off, tensor.shape.dimensions, actualDim, numWindows, size, step)
            return longResult(outShape, tensor.dtype, out, tensor)
        }
        int32Window(tensor)?.let { src ->
            val out = unfoldInts(src.arr, src.off, tensor.shape.dimensions, actualDim, numWindows, size, step)
            return intResult(outShape, tensor.dtype, out, tensor)
        }
        val outData = dataFactory.init<T, V>(outShape, tensor.dtype) { idx ->
            // idx has rank+1 dimensions. Last dimension is the window element index.
            val windowIdx = idx[tensor.shape.rank]
            val srcIdx = IntArray(tensor.shape.rank)
            for (i in 0 until tensor.shape.rank) {
                srcIdx[i] = if (i == actualDim) {
                    idx[i] * step + windowIdx
                } else {
                    idx[i]
                }
            }
            tensor.data.get(*srcIdx)
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <TFrom : DType, TTo : DType, V> convert(
        tensor: Tensor<TFrom, V>,
        targetType: TTo
    ): Tensor<TTo, V> {
        @Suppress("UNCHECKED_CAST")
        val targetClass = targetType::class as KClass<TTo>
        if (tensor.dtype == targetClass) {
            @Suppress("UNCHECKED_CAST")
            return tensor as Tensor<TTo, V>
        }

        @Suppress("UNCHECKED_CAST")
        val outData = when (targetClass) {
            FP32::class -> dataFactory.adoptFloatArray<TTo, Float>(
                tensor.shape,
                targetClass,
                copyTensorValuesAsFloatArray(tensor)
            ) as TensorData<TTo, V>
            // Narrowing to 16 bits must actually ROUND. This previously shared the FP32 branch,
            // so `convert(x, FP16)` only re-tagged the dtype and kept full FP32 precision — the
            // resulting tensor claimed to be FP16 while holding values no FP16 can represent, with
            // no rounding, no overflow-to-Inf past the format's range, and no NaN handling.
            // Storage stays float-backed (matching DenseTensorDataFactory's narrow tags); it is
            // the VALUES that now reflect the target format.
            FP16::class, BF16::class -> {
                val codec = if (targetClass == BF16::class) Bf16Codec else Fp16Codec
                val src = copyTensorValuesAsFloatArray(tensor)
                val rounded = FloatArray(src.size) { codec.decode(codec.encode(src[it])) }
                dataFactory.adoptFloatArray<TTo, Float>(
                    tensor.shape,
                    targetClass,
                    rounded
                ) as TensorData<TTo, V>
            }
            Int32::class -> dataFactory.fromIntArray<TTo, Int>(
                tensor.shape,
                targetClass,
                copyTensorValuesAsIntArray(tensor)
            ) as TensorData<TTo, V>
            // Narrowing to 8 bits keeps the low 8 bits, as narrowing to Int32 keeps the low 32.
            // The storage stays int-backed; without the cut the tensor was tagged Int8 while it
            // held 128 or 300, values no Int8 has.
            Int8::class -> dataFactory.fromIntArray<TTo, Int>(
                tensor.shape,
                targetClass,
                copyTensorValuesAsIntArray(tensor).also { v -> for (i in v.indices) v[i] = v[i].toByte().toInt() }
            ) as TensorData<TTo, V>
            Int64::class -> dataFactory.wrapLongArray<TTo, Long>(
                tensor.shape,
                targetClass,
                copyTensorValuesAsLongArray(tensor)
            ) as TensorData<TTo, V>
            // Any value other than zero is true, NaN included. Not through floats for 64-bit
            // integers: every one of them but zero is true, whatever a float makes of it.
            Bool::class -> if (tensor.dtype == Int64::class) {
                dataFactory.wrapLongArray<TTo, Boolean>(tensor.shape, targetClass, copyTensorValuesAsLongArray(tensor))
            } else {
                dataFactory.fromFloatArray<TTo, Boolean>(tensor.shape, targetClass, copyTensorValuesAsFloatArray(tensor))
            } as TensorData<TTo, V>
            else -> throw IllegalArgumentException(
                "convert supports FP32, FP16, BF16, Int64, Int32, Int8 and Bool targets, got ${targetType.name}"
            )
        }
        return DataTensor(outData, targetClass, GradState(requiresGrad = tensor.requiresGrad))
    }

    @TensorOp()
    override fun <T : DType, V> fakeQuantize(x: Tensor<T, V>, mode: FakeQuantMode): Tensor<T, V> {
        val narrow = when (x.dtype) {
            FP32::class -> null
            FP16::class -> Fp16Codec
            BF16::class -> Bf16Codec
            else -> throw IllegalArgumentException(
                "fakeQuantize supports FP32, FP16 and BF16 tensors, got ${x.dtype.simpleName}"
            )
        }
        val values = copyTensorValuesAsFloatArray(x)
        when (mode) {
            // One absmax scale per vector along the last axis; a scalar is its own vector.
            FakeQuantMode.I8_ABSMAX -> {
                val width = if (x.rank == 0) 1 else x.shape[x.rank - 1]
                if (width > 0) {
                    var offset = 0
                    while (offset < values.size) {
                        I8Absmax.fakeQuantize(values, offset, values, offset, width)
                        offset += width
                    }
                }
            }
        }
        // The grid is computed in FP32; a narrow tensor then holds the nearest value of its format.
        if (narrow != null) for (i in values.indices) values[i] = narrow.decode(narrow.encode(values[i]))
        val outData = dataFactory.adoptFloatArray<T, Float>(x.shape, x.dtype, values)
        @Suppress("UNCHECKED_CAST")
        return newTensor(outData as TensorData<T, V>, x.dtype, x)
    }

    /**
     * The positions `gather` and `indexSelect` read, checked against the [size] of the axis they
     * index. Int64 indices are read as 64-bit integers, so one beyond the range of an `Int` is
     * refused and not wrapped into range. A float index loses its fraction, as before.
     */
    private fun selectionIndices(indices: Tensor<*, *>, size: Int, op: String): IntArray {
        val longs = copyTensorValuesAsLongArray(indices)
        return IntArray(longs.size) { i ->
            val index = longs[i]
            if (index < 0 || index >= size) throw IndexOutOfBoundsException("$op: index $index at $i is outside 0 until $size")
            index.toInt()
        }
    }

    /**
     * `indexSelect` as block copies: for dense FP32 and Int64 heap data, the run of elements
     * behind each selected position along [dim] is copied whole. `null` for any other data.
     */
    private fun <T : DType, V> selectBlocksFast(input: Tensor<T, V>, index: IntArray, dim: Int, outShape: Shape): Tensor<T, V>? {
        val dims = input.shape.dimensions
        var outer = 1
        for (i in 0 until dim) outer *= dims[i]
        var inner = 1
        for (i in dim + 1 until dims.size) inner *= dims[i]
        val size = dims[dim]
        val n = index.size
        val longs = int64Window(input)
        if (longs != null) {
            val out = LongArray(outer * n * inner)
            for (o in 0 until outer) {
                val from = longs.off + o * size * inner
                val to = o * n * inner
                for (j in 0 until n) {
                    val start = from + index[j] * inner
                    val at = to + j * inner
                    if (inner >= BLOCK_COPY_FROM) longs.arr.copyInto(out, at, start, start + inner)
                    else for (k in 0 until inner) out[at + k] = longs.arr[start + k]
                }
            }
            return longResult(outShape, input.dtype, out, input)
        }
        val ints = int32Window(input)
        if (ints != null) {
            val out = IntArray(outer * n * inner)
            for (o in 0 until outer) {
                val from = ints.off + o * size * inner
                val to = o * n * inner
                for (j in 0 until n) {
                    val start = from + index[j] * inner
                    val at = to + j * inner
                    if (inner >= BLOCK_COPY_FROM) ints.arr.copyInto(out, at, start, start + inner)
                    else for (k in 0 until inner) out[at + k] = ints.arr[start + k]
                }
            }
            return intResult(outShape, input.dtype, out, input)
        }
        if (input.dtype != sk.ainet.lang.types.FP32::class) return null
        val floats = heapFloatWindow(input.data) ?: return null
        val out = FloatArray(outer * n * inner)
        for (o in 0 until outer) {
            val from = floats.off + o * size * inner
            val to = o * n * inner
            for (j in 0 until n) {
                val start = from + index[j] * inner
                val at = to + j * inner
                if (inner >= BLOCK_COPY_FROM) floats.arr.copyInto(out, at, start, start + inner)
                else for (k in 0 until inner) out[at + k] = floats.arr[start + k]
            }
        }
        return floatResult(outShape, input.dtype, out, input)
    }

    override fun <T : DType, V> gather(input: Tensor<T, V>, indices: Tensor<DType, *>, dim: Int): Tensor<T, V> {
        require(dim == 0) { "gather: only dim=0 supported currently, got dim=$dim" }
        // Gather rows from input along dimension 0 using indices
        // Input: [vocabSize, embeddingDim], Indices: [L] or [N, L]
        // Output: [L, embeddingDim] or [N, L, embeddingDim]
        val numIndices = indices.volume
        val indexList = selectionIndices(indices, input.shape[0], "gather")

        if (input.rank == 2) {
            val embDim = input.shape[1]
            val outShape = if (indices.rank == 1) {
                Shape(intArrayOf(numIndices, embDim))
            } else {
                // Preserve index shape + embedding dim
                Shape(IntArray(indices.rank) { indices.shape[it] } + intArrayOf(embDim))
            }
            selectBlocksFast(input, indexList, 0, outShape)?.let { return it }
            fun rowOf(outIdx: IntArray): Int {
                // Map multi-dim output index to the flat index into the index list.
                val flatIdx = if (outIdx.size == 2) outIdx[0] else {
                    var flat = 0
                    for (d in 0 until outIdx.size - 1) {
                        flat = flat * (if (d < indices.rank) indices.shape[d] else 1) + outIdx[d]
                    }
                    flat
                }
                return indexList[flatIdx]
            }
            val src = input.data
            val outData = if (src is RowDequantSource) {
                // Packed / oversized table (e.g. a Q-quantised embedding): dequantise only the rows
                // actually touched — never materialise the whole table, never call get() (unsupported on
                // such tensors). Each unique row is dequantised once; logical dtype is FP32.
                val rowCache = HashMap<Int, FloatArray>()
                dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
                    val row = rowOf(outIdx)
                    val col = outIdx[outIdx.size - 1]
                    @Suppress("UNCHECKED_CAST")
                    (rowCache.getOrPut(row) { src.dequantRow(row) }[col] as V)
                }
            } else {
                // A table whose view decodes (any packed format, narrow floats) and that has no
                // row decoder of its own: read the touched rows through the view. Element access
                // on such data returns the stored code, not the value.
                val decoding = if (src.heapFloats == null) src.view?.takeIf { it.decoderOrNull() != null } else null
                if (decoding != null) {
                    val rowCache = HashMap<Int, FloatArray>()
                    dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
                        val row = rowOf(outIdx)
                        val col = outIdx[outIdx.size - 1]
                        @Suppress("UNCHECKED_CAST")
                        (rowCache.getOrPut(row) { decoding.narrow(0, row, 1).toFloatArray() }[col] as V)
                    }
                } else {
                    dataFactory.init<T, V>(outShape, input.dtype) { outIdx ->
                        input.data[rowOf(outIdx), outIdx[outIdx.size - 1]]
                    }
                }
            }
            return newTensor(outData, input.dtype, input)
        }

        // Fallback for higher-rank inputs
        error("gather: unsupported input rank ${input.rank}")
    }

    override fun <T : DType, V> indexSelect(input: Tensor<T, V>, indices: Tensor<DType, *>, dim: Int): Tensor<T, V> {
        require(dim in 0 until input.rank) { "indexSelect: dim=$dim out of range for rank ${input.rank}" }
        val numIndices = indices.volume
        val indexList = selectionIndices(indices, input.shape[dim], "indexSelect")

        val resultDims = input.shape.dimensions.copyOf()
        resultDims[dim] = numIndices
        val resultShape = Shape(resultDims)
        selectBlocksFast(input, indexList, dim, resultShape)?.let { return it }

        val outData = dataFactory.init<T, V>(resultShape, input.dtype) { outIdx ->
            // Replace the dim-th index with the looked-up value from indexList
            val srcIdx = outIdx.copyOf()
            srcIdx[dim] = indexList[outIdx[dim]]
            input.data.get(*srcIdx)
        }
        return newTensor(outData, input.dtype, input)
    }

    /** The indices of an index operation as 64-bit integers; a float tensor is not an index tensor. */
    private fun indexValues(indices: Tensor<*, *>, op: String): LongArray {
        require(indices.dtype == Int64::class || indices.dtype == Int32::class) {
            "$op: the indices are ${indices.dtype.simpleName}, an Int64 or Int32 tensor is needed"
        }
        return copyTensorValuesAsLongArray(indices)
    }

    /**
     * The elements of [input] at [offsets] of its row-major data, as a tensor of [shape]: one
     * loop over the array of the element type for dense FP32, Int64, Int32 and Bool data,
     * element access for any other.
     */
    private fun <T : DType, V> elementsAt(input: Tensor<T, V>, offsets: IntArray, shape: Shape): Tensor<T, V> {
        val n = offsets.size
        int64Window(input)?.let { w ->
            val out = LongArray(n)
            for (i in 0 until n) out[i] = w.arr[w.off + offsets[i]]
            return longResult(shape, input.dtype, out)
        }
        int32Window(input)?.let { w ->
            val out = IntArray(n)
            for (i in 0 until n) out[i] = w.arr[w.off + offsets[i]]
            @Suppress("UNCHECKED_CAST")
            return newTensor(dataFactory.wrapIntArray<T, Int>(shape, input.dtype, out) as TensorData<T, V>, input.dtype)
        }
        if (input.dtype == FP32::class) heapFloatWindow(input.data)?.let { w ->
            val out = FloatArray(n)
            for (i in 0 until n) out[i] = w.arr[w.off + offsets[i]]
            return floatResult(shape, input.dtype, out)
        }
        if (input.dtype == Bool::class) {
            @Suppress("UNCHECKED_CAST")
            val w = boolWindow(input as Tensor<Bool, Boolean>)
            val out = ByteArray(n)
            for (i in 0 until n) out[i] = w.arr[w.off + offsets[i]]
            @Suppress("UNCHECKED_CAST")
            return boolTensor(shape, out) as Tensor<T, V>
        }
        val inStrides = rowMajorStrides(input.shape)
        val outStrides = rowMajorStrides(shape)
        val outData = dataFactory.init<T, V>(shape, input.dtype) { outIdx ->
            var flat = 0
            for (d in outIdx.indices) flat += outIdx[d] * outStrides[d]
            input.data.get(*flatIndexToIndices(offsets[flat], inStrides))
        }
        return newTensor(outData, input.dtype)
    }

    @TensorOp()
    override fun <T : DType, V> gatherElements(input: Tensor<T, V>, indices: Tensor<DType, *>, dim: Int): Tensor<T, V> {
        val rank = input.rank
        require(rank >= 1) { "gatherElements: the input has no axis" }
        val nd = if (dim < 0) dim + rank else dim
        require(nd in 0 until rank) { "gatherElements: dim $dim is outside a tensor of rank $rank" }
        require(indices.rank == rank) {
            "gatherElements: the indices have rank ${indices.rank}, the input has rank $rank"
        }
        val inDims = input.shape.dimensions
        val indexDims = indices.shape.dimensions
        for (d in 0 until rank) {
            require(d == nd || indexDims[d] <= inDims[d]) {
                "gatherElements: the indices have ${indexDims[d]} elements on axis $d, the input has ${inDims[d]}"
            }
        }
        val offsets = IndexKernels.elementOffsets(inDims, indexDims, nd, indexValues(indices, "gatherElements"))
        return elementsAt(input, offsets, indices.shape)
    }

    @TensorOp()
    override fun <T : DType, V> gatherNd(input: Tensor<T, V>, indices: Tensor<DType, *>, batchDims: Int): Tensor<T, V> {
        val inDims = input.shape.dimensions
        val indexDims = indices.shape.dimensions
        require(indexDims.isNotEmpty()) { "gatherNd: the indices have no axis of index rows" }
        require(batchDims >= 0 && batchDims < indexDims.size && batchDims <= inDims.size) {
            "gatherNd: batchDims $batchDims does not fit an input of rank ${inDims.size} and indices of rank ${indexDims.size}"
        }
        for (d in 0 until batchDims) {
            require(inDims[d] == indexDims[d]) {
                "gatherNd: batch axis $d has ${inDims[d]} elements in the input and ${indexDims[d]} in the indices"
            }
        }
        val rowLength = indexDims.last()
        require(rowLength >= 1 && batchDims + rowLength <= inDims.size) {
            "gatherNd: an index row of $rowLength positions does not fit the ${inDims.size - batchDims} axes it can index"
        }
        val starts = IndexKernels.sliceStarts(inDims, batchDims, rowLength, indexValues(indices, "gatherNd"))
        var inner = 1
        for (d in batchDims + rowLength until inDims.size) inner *= inDims[d]
        val outDims = IntArray(indexDims.size - 1 + inDims.size - batchDims - rowLength)
        indexDims.copyInto(outDims, 0, 0, indexDims.size - 1)
        inDims.copyInto(outDims, indexDims.size - 1, batchDims + rowLength, inDims.size)
        val outShape = Shape(outDims)
        if (inner == 1) return elementsAt(input, starts, outShape)

        val rows = starts.size
        int64Window(input)?.let { w ->
            val out = LongArray(rows * inner)
            for (r in 0 until rows) {
                val from = w.off + starts[r]
                if (inner >= BLOCK_COPY_FROM) w.arr.copyInto(out, r * inner, from, from + inner)
                else for (i in 0 until inner) out[r * inner + i] = w.arr[from + i]
            }
            return longResult(outShape, input.dtype, out)
        }
        int32Window(input)?.let { w ->
            val out = IntArray(rows * inner)
            for (r in 0 until rows) {
                val from = w.off + starts[r]
                if (inner >= BLOCK_COPY_FROM) w.arr.copyInto(out, r * inner, from, from + inner)
                else for (i in 0 until inner) out[r * inner + i] = w.arr[from + i]
            }
            return intResult(outShape, input.dtype, out)
        }
        if (input.dtype == FP32::class) heapFloatWindow(input.data)?.let { w ->
            val out = FloatArray(rows * inner)
            for (r in 0 until rows) {
                val from = w.off + starts[r]
                if (inner >= BLOCK_COPY_FROM) w.arr.copyInto(out, r * inner, from, from + inner)
                else for (i in 0 until inner) out[r * inner + i] = w.arr[from + i]
            }
            return floatResult(outShape, input.dtype, out)
        }
        // Any other data: the offset of every element, then one element at a time.
        val offsets = IntArray(rows * inner) { starts[it / inner] + it % inner }
        return elementsAt(input, offsets, outShape)
    }

    @TensorOp()
    override fun <T : DType, V> scatterNd(
        input: Tensor<T, V>,
        indices: Tensor<DType, *>,
        updates: Tensor<T, V>,
        reduction: sk.ainet.lang.tensor.ops.ScatterReduction,
    ): Tensor<T, V> {
        val inDims = input.shape.dimensions
        val indexDims = indices.shape.dimensions
        require(indexDims.isNotEmpty()) { "scatterNd: the indices have no axis of index rows" }
        val rowLength = indexDims.last()
        require(rowLength >= 1 && rowLength <= inDims.size) {
            "scatterNd: an index row of $rowLength positions does not fit an input of rank ${inDims.size}"
        }
        val expected = indexDims.copyOfRange(0, indexDims.size - 1) + inDims.copyOfRange(rowLength, inDims.size)
        require(updates.shape.dimensions.contentEquals(expected)) {
            "scatterNd: the updates have shape ${updates.shape.dimensions.toList()}, " +
                "${expected.toList()} is needed for indices ${indexDims.toList()} into ${inDims.toList()}"
        }
        val starts = IndexKernels.sliceStarts(inDims, 0, rowLength, indexValues(indices, "scatterNd"), "scatterNd")
        var inner = 1
        for (d in rowLength until inDims.size) inner *= inDims[d]
        val size = input.shape.volume
        val mode = reduction.ordinal
        when (input.dtype) {
            Int64::class -> {
                val out = int64Window(input)?.let { it.arr.copyOfRange(it.off, it.off + size) }
                    ?: copyTensorValuesAsLongArray(input)
                val w = int64Window(updates)
                if (w != null) IndexKernels.scatterLongs(out, starts, inner, w.arr, w.off, mode)
                else IndexKernels.scatterLongs(out, starts, inner, copyTensorValuesAsLongArray(updates), 0, mode)
                return longResult(input.shape, input.dtype, out)
            }
            Int32::class -> {
                val out = int32Window(input)?.let { it.arr.copyOfRange(it.off, it.off + size) }
                    ?: copyTensorValuesAsLongArray(input).let { v -> IntArray(v.size) { v[it].toInt() } }
                val w = int32Window(updates)
                if (w != null) IndexKernels.scatterInts(out, starts, inner, w.arr, w.off, mode)
                else {
                    val v = copyTensorValuesAsLongArray(updates)
                    IndexKernels.scatterInts(out, starts, inner, IntArray(v.size) { v[it].toInt() }, 0, mode)
                }
                @Suppress("UNCHECKED_CAST")
                return newTensor(
                    dataFactory.wrapIntArray<T, Int>(input.shape, input.dtype, out) as TensorData<T, V>, input.dtype,
                )
            }
            FP32::class -> {
                val out = heapFloatWindow(input.data)?.let { it.arr.copyOfRange(it.off, it.off + size) }
                    ?: input.data.copyToFloatArray()
                val w = heapFloatWindow(updates.data)
                if (w != null) IndexKernels.scatterFloats(out, starts, inner, w.arr, w.off, mode)
                else IndexKernels.scatterFloats(out, starts, inner, updates.data.copyToFloatArray(), 0, mode)
                return floatResult(input.shape, input.dtype, out)
            }
            else -> throw IllegalArgumentException(
                "scatterNd: the input is ${input.dtype.simpleName}, an FP32, Int64 or Int32 tensor is needed"
            )
        }
    }

    @TensorOp()
    override fun <T : DType, V> nonMaxSuppression(
        boxes: Tensor<T, V>,
        scores: Tensor<T, V>,
        maxOutputBoxesPerClass: Int,
        iouThreshold: Float,
        scoreThreshold: Float,
        centerPointBox: Boolean,
    ): Tensor<Int64, Long> {
        val boxDims = boxes.shape.dimensions
        val scoreDims = scores.shape.dimensions
        require(boxDims.size == 3 && boxDims[2] == 4) {
            "nonMaxSuppression: the boxes have shape ${boxDims.toList()}, [batches, boxes, 4] is needed"
        }
        require(scoreDims.size == 3 && scoreDims[0] == boxDims[0] && scoreDims[2] == boxDims[1]) {
            "nonMaxSuppression: the scores have shape ${scoreDims.toList()}, " +
                "[${boxDims[0]}, classes, ${boxDims[1]}] is needed for boxes ${boxDims.toList()}"
        }
        require(maxOutputBoxesPerClass >= 0) { "nonMaxSuppression: maxOutputBoxesPerClass is $maxOutputBoxesPerClass" }
        require(iouThreshold in 0f..1f) { "nonMaxSuppression: iouThreshold is $iouThreshold, outside 0 to 1" }
        val batches = boxDims[0]
        val count = boxDims[1]
        val classes = scoreDims[1]
        val limit = minOf(maxOutputBoxesPerClass, count)
        if (limit == 0 || batches == 0 || classes == 0) {
            return longResult<Int64, Long>(Shape(0, 3), Int64::class, LongArray(0))
        }
        val rawBoxes = heapFloatWindow(boxes.data)
        val boxArr = rawBoxes?.arr ?: boxes.data.copyToFloatArray()
        val boxOff = rawBoxes?.off ?: 0
        val rawScores = heapFloatWindow(scores.data)
        val scoreArr = rawScores?.arr ?: scores.data.copyToFloatArray()
        val scoreOff = rawScores?.off ?: 0

        var rows = LongArray(minOf(batches * classes * limit, 1024) * 3)
        var n = 0
        val kept = IntArray(limit)
        val keptBoxes = FloatArray(limit * 5)
        for (b in 0 until batches) {
            val box = IndexKernels.corners(boxArr, boxOff + b * count * 4, count, centerPointBox)
            for (c in 0 until classes) {
                val order = IndexKernels.byScore(scoreArr, scoreOff + (b * classes + c) * count, count, scoreThreshold)
                val found = IndexKernels.suppress(box, order, iouThreshold, kept, keptBoxes)
                if ((n + found) * 3 > rows.size) rows = rows.copyOf(maxOf(rows.size * 2, (n + found) * 3))
                for (j in 0 until found) {
                    rows[n * 3] = b.toLong()
                    rows[n * 3 + 1] = c.toLong()
                    rows[n * 3 + 2] = kept[j].toLong()
                    n++
                }
            }
        }
        return longResult<Int64, Long>(Shape(n, 3), Int64::class, rows.copyOf(n * 3))
    }

    @TensorOp()
    override fun <T : DType, V> roiAlign(
        input: Tensor<T, V>,
        rois: Tensor<T, V>,
        batchIndices: Tensor<DType, *>,
        outputHeight: Int,
        outputWidth: Int,
        samplingRatio: Int,
        spatialScale: Float,
        aligned: Boolean,
        mode: sk.ainet.lang.tensor.ops.RoiAlignMode,
    ): Tensor<T, V> {
        val dims = input.shape.dimensions
        require(dims.size == 4) {
            "roiAlign: the input has shape ${dims.toList()}, [pictures, channels, height, width] is needed"
        }
        val roiDims = rois.shape.dimensions
        require(roiDims.size == 2 && roiDims[1] == 4) {
            "roiAlign: the regions have shape ${roiDims.toList()}, [regions, 4] is needed"
        }
        require(batchIndices.shape.dimensions.contentEquals(intArrayOf(roiDims[0]))) {
            "roiAlign: the batch indices have shape ${batchIndices.shape.dimensions.toList()}, [${roiDims[0]}] is needed"
        }
        require(outputHeight >= 1 && outputWidth >= 1) { "roiAlign: the output is $outputHeight by $outputWidth" }
        require(samplingRatio >= 0) { "roiAlign: samplingRatio is $samplingRatio" }
        val pictures = indexValues(batchIndices, "roiAlign").let { values ->
            IntArray(values.size) { i ->
                val picture = values[i]
                if (picture < 0 || picture >= dims[0]) {
                    throw IndexOutOfBoundsException("roiAlign: batch index $picture at $i is outside 0 until ${dims[0]}")
                }
                picture.toInt()
            }
        }
        val map = heapFloatWindow(input.data)
        val regions = heapFloatWindow(rois.data)
        val out = RoiAlignKernel.run(
            map?.arr ?: input.data.copyToFloatArray(), map?.off ?: 0, dims[1], dims[2], dims[3],
            regions?.arr ?: rois.data.copyToFloatArray(), regions?.off ?: 0, pictures,
            outputHeight, outputWidth, samplingRatio, spatialScale, aligned,
            mode == sk.ainet.lang.tensor.ops.RoiAlignMode.MAX,
        )
        return floatResult(Shape(roiDims[0], dims[1], outputHeight, outputWidth), input.dtype, out)
    }

    @TensorOp()
    override fun <T : DType, V> topK(tensor: Tensor<T, V>, k: Int, dim: Int, largest: Boolean): sk.ainet.lang.tensor.ops.TopK<T, V> {
        val rank = tensor.rank
        require(rank >= 1) { "topK: the input has no axis" }
        val nd = if (dim < 0) dim + rank else dim
        require(nd in 0 until rank) { "topK: dim $dim is outside a tensor of rank $rank" }
        val dims = tensor.shape.dimensions
        val n = dims[nd]
        require(k in 0..n) { "topK: k = $k, the axis has $n elements" }
        var inner = 1
        for (d in nd + 1 until rank) inner *= dims[d]
        var outer = 1
        for (d in 0 until nd) outer *= dims[d]
        val outDims = dims.copyOf()
        outDims[nd] = k
        val outShape = Shape(outDims)
        val positions = LongArray(outer * k * inner)
        val kept = IntArray(k)

        // One lane after the other: the n elements `inner` apart that share every other position.
        // `better` puts the lower position first between equal values, in both directions.
        val longs = int64Window(tensor)
        val ints = if (longs == null) int32Window(tensor) else null
        val floats = if (longs == null && ints == null) {
            if (tensor.dtype == FP32::class) heapFloatWindow(tensor.data) else null
        } else null
        // Any other data is compared as floats, read once.
        val values = if (longs == null && ints == null && floats == null) tensor.data.copyToFloatArray() else null
        for (o in 0 until outer) {
            for (s in 0 until inner) {
                val lane = o * n * inner + s
                // Each call is a function of its own: one that holds all three loops is too
                // large for the JIT compiler and runs interpreted.
                when {
                    longs != null -> IndexKernels.topLongs(longs.arr, longs.off + lane, inner, n, k, kept, largest)
                    ints != null -> IndexKernels.topInts(ints.arr, ints.off + lane, inner, n, k, kept, largest)
                    floats != null -> IndexKernels.topFloats(floats.arr, floats.off + lane, inner, n, k, kept, largest)
                    else -> IndexKernels.topFloats(values!!, lane, inner, n, k, kept, largest)
                }
                val to = o * k * inner + s
                for (j in 0 until k) positions[to + j * inner] = kept[j].toLong()
            }
        }
        val indices = longResult<Int64, Long>(outShape, Int64::class, positions)
        // The values are the elements at those positions.
        val offsets = IndexKernels.elementOffsets(dims, outDims, nd, positions)
        return sk.ainet.lang.tensor.ops.TopK(elementsAt(tensor, offsets, outShape), indices)
    }

    override fun <T : DType, V> exp(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.exp(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val x = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            kotlin.math.exp(x) as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    override fun <T : DType, V> expm1(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.expm1(x.toDouble()).toFloat() }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val x = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            kotlin.math.expm1(x.toDouble()).toFloat() as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> log1p(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.ln1p(x.toDouble()).toFloat() }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val x = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            kotlin.math.ln1p(x.toDouble()).toFloat() as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    /** The same values in a new tensor; the backward pass gives it no gradient. */
    @TensorOp()
    override fun <T : DType, V> stopGradient(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> x }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx -> tensor.data.get(*idx) }
        return newTensor(outData, tensor.dtype, tensor)
    }

    override fun <T : DType, V> sin(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.sin(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val x = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            kotlin.math.sin(x) as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    override fun <T : DType, V> cos(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.cos(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            val x = tensor.data.get(*idx) as Float
            @Suppress("UNCHECKED_CAST")
            kotlin.math.cos(x) as V
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    @TensorOp()
    override fun <T : DType, V> tanh(tensor: Tensor<T, V>): Tensor<T, V> {
        floatUnaryFast(tensor) { x -> kotlin.math.tanh(x) }?.let { return it }
        val outData = dataFactory.init<T, V>(tensor.shape, tensor.dtype) { idx ->
            when (tensor.dtype) {
                sk.ainet.lang.types.FP32::class, sk.ainet.lang.types.FP16::class, sk.ainet.lang.types.BF16::class -> {
                    val x = tensor.data.get(*idx) as Float
                    @Suppress("UNCHECKED_CAST")
                    kotlin.math.tanh(x) as V
                }
                else -> throw IllegalArgumentException("Unsupported dtype for tanh: ${tensor.dtype}")
            }
        }
        return newTensor(outData, tensor.dtype, tensor)
    }

    override fun <T : DType, V> scaledDotProductAttention(
        query: Tensor<T, V>,
        key: Tensor<T, V>,
        value: Tensor<T, V>,
        mask: Tensor<T, V>?,
        scale: Float,
        causal: Boolean,
        keyLengths: Tensor<DType, *>?,
        window: Int,
        rightContext: Int
    ): Tensor<T, V> {
        requireSdpaOperands(query, key, value, window, rightContext)
        attentionByProvider(query, key, value, mask, scale, causal, keyLengths, window, rightContext)?.let { return it }

        val batch = query.shape[0]
        val heads = query.shape[1]
        val seqQ = query.shape[2]
        val headDim = query.shape[3]
        val seqKV = key.shape[2]

        // #1343: key padding and the window band are rules over positions, resolved per query row
        // through AttentionMask.keyRange. Scores outside the row's range are never computed and
        // get AttentionMask.MASKED, which is bit-identical to adding the dense -1e30 mask on the
        // attended keys (the masked exp underflows to exactly 0 either way) and keeps a fully
        // masked row finite. `causal` folds into the range on this path. Without lengths or a
        // window the kernel below runs unchanged. Causal with more queries than keys (#1577) also
        // takes this path: its leading query rows sit before the first key and attend to nothing,
        // which the plain causal loop below cannot express.
        val lengths: IntArray? = sdpaKeyLengths(keyLengths, batch, seqKV)
        val structured = lengths != null || window > 0 || (causal && seqQ > seqKV)
        // Grouped-query attention (SKEEP-005 phase 2): K/V are read in place through the
        // head-group index instead of being tiled to Q's head count upstream. Same loop
        // order and arithmetic as before, so nKVHeads == nHeads stays bit-identical.
        val kvHeads = key.shape[1]
        val nRep = heads / kvHeads

        // The signature default `scale = 0f` means "use the standard
        // 1/sqrt(headDim)"; applying 0 literally would flatten every softmax to
        // a uniform distribution. Resolve it here.
        val effectiveScale = if (scale == 0f) (1.0 / kotlin.math.sqrt(headDim.toDouble())).toFloat() else scale

        val qBuf = query.data.copyToFloatArray()
        val kBuf = key.data.copyToFloatArray()
        val vBuf = value.data.copyToFloatArray()
        // Hoisted out of the per-head loop: the mask is read-only for the whole call.
        val maskBuf = mask?.data?.copyToFloatArray()
        // Dense mask broadcast, trailing-aligned like the StableHLO lowering: [b | 1, H | nKV | 1, Sq | 1, Sk | 1].
        // (The former `i % size` read batch row 0 for every batch, so a [batch, 1, Sq, Sk] mask with batch > 1
        // was silently wrong; shapes that worked — [1, 1, Sq, Sk], [1, 1, 1, Sk], [Sq, Sk] — index identically here.)
        val maskDims = sdpaMaskDims(mask, batch, heads, key.shape[1], seqQ, seqKV)

        val outBuf = FloatArray(batch * heads * seqQ * headDim)

        // SKEEP-005: every (batch, head) pair is independent — private scores scratch, disjoint
        // output rows — so the pairs are the schedule's units. The per-pair arithmetic and its
        // order are exactly the sequential loop's, which keeps a scheduled run bit-identical.
        // Tiny calls (decode steps on a handful of heads) stay on the caller: a region costs more
        // than it saves below SDPA_PARALLEL_MIN_WORK multiply-adds.
        val units = batch * heads
        val workPerUnit = seqQ.toLong() * seqKV.toLong() * headDim.toLong() * 2L
        val regionSchedule = if (workPerUnit * units < SDPA_PARALLEL_MIN_WORK) sk.ainet.context.schedule.Schedule.Sequential else schedule
        regionSchedule.forRange(units, grain = 1) { unitStart, unitEnd ->
            // Per-task scratch: a plain heap array, never the context's scratch pool or step slab
            // (both single-threaded). Every entry is overwritten by the QK^T pass, so one array
            // serves every unit of this task.
            val scores = FloatArray(seqQ * seqKV)
            for (unit in unitStart until unitEnd) {
                val b = unit / heads
                val h = unit % heads
                val kvH = h / nRep
                if (structured) {
                    // Scores only inside the row's attended key range; the rest is MASKED.
                    val length = lengths?.get(b) ?: seqKV
                    for (qi in 0 until seqQ) {
                        val range = sk.ainet.lang.tensor.ops.AttentionMask.keyRange(qi, seqQ, seqKV, causal, window, rightContext, length)
                        val row = qi * seqKV
                        scores.fill(sk.ainet.lang.tensor.ops.AttentionMask.MASKED, row, row + seqKV)
                        val qOff = ((b * heads + h) * seqQ + qi) * headDim
                        for (ki in range) {
                            var dot = 0f
                            val kOff = ((b * kvHeads + kvH) * seqKV + ki) * headDim
                            for (d in 0 until headDim) {
                                dot += qBuf[qOff + d] * kBuf[kOff + d]
                            }
                            scores[row + ki] = dot * effectiveScale
                        }
                    }
                } else {
                    // Compute attention scores: Q @ K^T, then scale
                    for (qi in 0 until seqQ) {
                        for (ki in 0 until seqKV) {
                            var dot = 0f
                            val qOff = ((b * heads + h) * seqQ + qi) * headDim
                            val kOff = ((b * kvHeads + kvH) * seqKV + ki) * headDim
                            for (d in 0 until headDim) {
                                dot += qBuf[qOff + d] * kBuf[kOff + d]
                            }
                            scores[qi * seqKV + ki] = dot * effectiveScale
                        }
                    }
                }

                // Apply causal mask (set future positions to -inf); folded into the key range above
                // when the structured path is active.
                if (causal && !structured) {
                    for (qi in 0 until seqQ) {
                        // For single-token inference with KV cache: qi indexes from the
                        // query's perspective. The valid range of ki is [0, seqKV).
                        // With cache, seqQ=1 and seqKV=pos+1, so all keys are valid (no masking needed).
                        // Without cache, seqQ=seqKV, and we mask ki > qi.
                        val maxKi = if (seqQ == seqKV) qi else seqKV - seqQ + qi
                        for (ki in maxKi + 1 until seqKV) {
                            scores[qi * seqKV + ki] = Float.NEGATIVE_INFINITY
                        }
                    }
                }

                // Apply external mask if provided (broadcast per maskDims)
                if (maskBuf != null && maskDims != null) {
                    val mb = maskDims[0]; val mh = maskDims[1]; val mq = maskDims[2]; val mk = maskDims[3]
                    val bI = if (mb == 1) 0 else b
                    val hI = when (mh) { 1 -> 0; heads -> h; else -> kvH }
                    val base = (bI * mh + hI) * mq
                    for (qi in 0 until seqQ) {
                        val rowM = (base + (if (mq == 1) 0 else qi)) * mk
                        val row = qi * seqKV
                        if (mk == 1) {
                            val mv = maskBuf[rowM]
                            for (ki in 0 until seqKV) scores[row + ki] += mv
                        } else {
                            for (ki in 0 until seqKV) scores[row + ki] += maskBuf[rowM + ki]
                        }
                    }
                }

                // Softmax over the key dimension for each query position
                for (qi in 0 until seqQ) {
                    val off = qi * seqKV
                    var maxVal = Float.NEGATIVE_INFINITY
                    for (ki in 0 until seqKV) {
                        if (scores[off + ki] > maxVal) maxVal = scores[off + ki]
                    }
                    var sumExp = 0f
                    for (ki in 0 until seqKV) {
                        val e = kotlin.math.exp(scores[off + ki] - maxVal)
                        scores[off + ki] = e
                        sumExp += e
                    }
                    if (sumExp > 0f) {
                        for (ki in 0 until seqKV) {
                            scores[off + ki] /= sumExp
                        }
                    }
                }

                // Compute output: scores @ V
                for (qi in 0 until seqQ) {
                    val outOff = ((b * heads + h) * seqQ + qi) * headDim
                    for (d in 0 until headDim) {
                        var sum = 0f
                        for (ki in 0 until seqKV) {
                            val vOff = ((b * kvHeads + kvH) * seqKV + ki) * headDim
                            sum += scores[qi * seqKV + ki] * vBuf[vOff + d]
                        }
                        outBuf[outOff + d] = sum
                    }
                }
            }
        }

        val shape = Shape(batch, heads, seqQ, headDim)
        @Suppress("UNCHECKED_CAST")
        val data = dataFactory.adoptFloatArray<T, Float>(shape, query.dtype, outBuf) as sk.ainet.lang.tensor.data.TensorData<T, V>
        return newTensor(data, query.dtype, query, key, value)
    }

    // ── scaledDotProductAttention contract, shared with the fused-kernel overrides ─────────────────

    /** The operand and argument contract of [scaledDotProductAttention]; a platform override that hands the op to a fused kernel checks the same. */
    protected fun requireSdpaOperands(query: Tensor<*, *>, key: Tensor<*, *>, value: Tensor<*, *>, window: Int, rightContext: Int) {
        // Expected shapes: [batch, heads, seqQ, headDim] for Q, [batch, heads, seqKV, headDim] for K/V
        require(query.rank == 4) { "SDPA: expected rank-4 query, got rank ${query.rank}" }
        require(key.rank == 4) { "SDPA: expected rank-4 key, got rank ${key.rank}" }
        require(value.rank == 4) { "SDPA: expected rank-4 value, got rank ${value.rank}" }
        require(query.shape[0] == key.shape[0] && query.shape[0] == value.shape[0]) {
            "SDPA: batch mismatch — Q=${query.shape[0]} K=${key.shape[0]} V=${value.shape[0]}"
        }
        require(key.shape[1] == value.shape[1]) {
            "SDPA: K/V head count mismatch — K=${key.shape[1]} V=${value.shape[1]}"
        }
        require(key.shape[1] > 0 && query.shape[1] % key.shape[1] == 0) {
            "SDPA: Q heads (${query.shape[1]}) must be a multiple of K/V heads (${key.shape[1]}) — " +
                "grouped-query attention maps query head h onto K/V head h / (nHeads / nKVHeads)."
        }
        require(query.shape[3] == key.shape[3]) {
            "SDPA: Q head_dim (${query.shape[3]}) does not match K head_dim (${key.shape[3]})"
        }
        require(query.shape[3] == value.shape[3]) {
            "SDPA: Q head_dim (${query.shape[3]}) does not match V head_dim (${value.shape[3]})"
        }
        require(key.shape[2] == value.shape[2]) {
            "SDPA: K seqKV (${key.shape[2]}) does not match V seqKV (${value.shape[2]})"
        }
        sk.ainet.lang.tensor.ops.AttentionMask.validate(window, rightContext)
    }

    /** The per-batch key-padding lengths of [scaledDotProductAttention] as ints, validated against [batch] and [seqKV]; `null` for none. */
    protected fun sdpaKeyLengths(keyLengths: Tensor<DType, *>?, batch: Int, seqKV: Int): IntArray? {
        return keyLengths?.let { kl ->
            require(kl.rank == 1 && kl.shape[0] == batch) { "SDPA: keyLengths must be [batch=$batch], got ${kl.shape}" }
            val raw = kl.data.copyToFloatArray()
            IntArray(batch) { b ->
                val len = raw[b].toInt()
                require(len in 0..seqKV) { "SDPA: keyLengths[$b] = $len is outside 0..$seqKV" }
                len
            }
        }
    }

    /**
     * The dense additive mask's broadcast dims `[batch | 1, heads | kvHeads | 1, seqQ | 1, seqKV | 1]`,
     * trailing-aligned like the StableHLO lowering and validated against the operand shapes; `null` for no mask.
     */
    protected fun sdpaMaskDims(mask: Tensor<*, *>?, batch: Int, heads: Int, kvHeads: Int, seqQ: Int, seqKV: Int): IntArray? {
        return mask?.let { m ->
            require(m.rank in 1..4) { "SDPA: mask must have rank 1..4, got ${m.rank}" }
            val d = IntArray(4) { 1 }
            for (i in 0 until m.rank) d[4 - m.rank + i] = m.shape[i]
            require(d[0] == 1 || d[0] == batch) { "SDPA: mask batch (${d[0]}) must be 1 or $batch" }
            require(d[1] == 1 || d[1] == heads || d[1] == kvHeads) { "SDPA: mask heads (${d[1]}) must be 1, $kvHeads or $heads" }
            require(d[2] == 1 || d[2] == seqQ) { "SDPA: mask seqQ (${d[2]}) must be 1 or $seqQ" }
            require(d[3] == 1 || d[3] == seqKV) { "SDPA: mask seqKV (${d[3]}) must be 1 or $seqKV" }
            d
        }
    }

}

public class DefaultCpuOps(
    dataFactory: TensorDataFactory,
    schedule: sk.ainet.context.schedule.Schedule,
) : DefaultCpuOpsBase(dataFactory, schedule) {
    public constructor(dataFactory: TensorDataFactory) : this(dataFactory, sk.ainet.context.schedule.Schedule.Sequential)

    override fun withSchedule(schedule: sk.ainet.context.schedule.Schedule): TensorOps =
        if (schedule === this.schedule) this else DefaultCpuOps(dataFactory, schedule)
}

/**
 * `out[i, j] = Σ_p a[i, p] · w[j, p]` over row-major `a` (`m × k`) and `w` (`n × k`), 4 × 4 tiles with
 * one sequential accumulator per output (SKEEP-007 §T0.2). Pure common code: the scalar baseline on
 * every target, and the reference the browser SIMD pack is checked against.
 */
internal fun denseRowDotTiled(
    a: FloatArray, aOff: Int,
    w: FloatArray, wOff: Int,
    out: FloatArray,
    m: Int, n: Int, k: Int,
) {
    var i = 0
    while (i + 4 <= m) {
        val a0 = aOff + i * k; val a1 = a0 + k; val a2 = a1 + k; val a3 = a2 + k
        val o0 = i * n; val o1 = o0 + n; val o2 = o1 + n; val o3 = o2 + n
        var j = 0
        while (j + 4 <= n) {
            val w0 = wOff + j * k; val w1 = w0 + k; val w2 = w1 + k; val w3 = w2 + k
            var s00 = 0f; var s01 = 0f; var s02 = 0f; var s03 = 0f
            var s10 = 0f; var s11 = 0f; var s12 = 0f; var s13 = 0f
            var s20 = 0f; var s21 = 0f; var s22 = 0f; var s23 = 0f
            var s30 = 0f; var s31 = 0f; var s32 = 0f; var s33 = 0f
            for (p in 0 until k) {
                val b0 = w[w0 + p]; val b1 = w[w1 + p]; val b2 = w[w2 + p]; val b3 = w[w3 + p]
                val x0 = a[a0 + p]
                s00 += x0 * b0; s01 += x0 * b1; s02 += x0 * b2; s03 += x0 * b3
                val x1 = a[a1 + p]
                s10 += x1 * b0; s11 += x1 * b1; s12 += x1 * b2; s13 += x1 * b3
                val x2 = a[a2 + p]
                s20 += x2 * b0; s21 += x2 * b1; s22 += x2 * b2; s23 += x2 * b3
                val x3 = a[a3 + p]
                s30 += x3 * b0; s31 += x3 * b1; s32 += x3 * b2; s33 += x3 * b3
            }
            out[o0 + j] = s00; out[o0 + j + 1] = s01; out[o0 + j + 2] = s02; out[o0 + j + 3] = s03
            out[o1 + j] = s10; out[o1 + j + 1] = s11; out[o1 + j + 2] = s12; out[o1 + j + 3] = s13
            out[o2 + j] = s20; out[o2 + j + 1] = s21; out[o2 + j + 2] = s22; out[o2 + j + 3] = s23
            out[o3 + j] = s30; out[o3 + j + 1] = s31; out[o3 + j + 2] = s32; out[o3 + j + 3] = s33
            j += 4
        }
        while (j < n) {
            val wj = wOff + j * k
            var s0 = 0f; var s1 = 0f; var s2 = 0f; var s3 = 0f
            for (p in 0 until k) {
                val b = w[wj + p]
                s0 += a[a0 + p] * b; s1 += a[a1 + p] * b; s2 += a[a2 + p] * b; s3 += a[a3 + p] * b
            }
            out[o0 + j] = s0; out[o1 + j] = s1; out[o2 + j] = s2; out[o3 + j] = s3
            j++
        }
        i += 4
    }
    while (i < m) {
        val ai = aOff + i * k
        val oi = i * n
        var j = 0
        while (j + 4 <= n) {
            val w0 = wOff + j * k; val w1 = w0 + k; val w2 = w1 + k; val w3 = w2 + k
            var s0 = 0f; var s1 = 0f; var s2 = 0f; var s3 = 0f
            for (p in 0 until k) {
                val x = a[ai + p]
                s0 += x * w[w0 + p]; s1 += x * w[w1 + p]; s2 += x * w[w2 + p]; s3 += x * w[w3 + p]
            }
            out[oi + j] = s0; out[oi + j + 1] = s1; out[oi + j + 2] = s2; out[oi + j + 3] = s3
            j += 4
        }
        while (j < n) {
            val wj = wOff + j * k
            var s = 0f
            for (p in 0 until k) s += a[ai + p] * w[wj + p]
            out[oi + j] = s
            j++
        }
        i++
    }
}

/**
 * Fewest multiply-adds for which a product of several matrices is split over the schedule; below it
 * a region costs more than it saves (SKEEP-005).
 */
private const val BATCHED_PARALLEL_MIN_WORK: Long = 1L shl 18

/** A false `Bool` element. */
private const val ZERO_BYTE: Byte = 0
