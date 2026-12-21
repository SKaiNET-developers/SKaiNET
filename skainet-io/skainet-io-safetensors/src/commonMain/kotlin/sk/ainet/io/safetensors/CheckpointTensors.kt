package sk.ainet.io.safetensors

import kotlinx.io.Sink
import sk.ainet.context.ExecutionContext
import sk.ainet.io.RandomAccessSource
import sk.ainet.lang.memory.Storage
import sk.ainet.lang.memory.TensorView
import sk.ainet.lang.nn.topology.DeclaredParameterData
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.Bf16DenseTensorData
import sk.ainet.lang.tensor.data.Fp16DenseTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64
import sk.ainet.lang.types.Int8
import kotlin.reflect.KClass

/**
 * The element types a checkpoint can hold.
 *
 * A tensor has a dtype, and its elements are stored in some type. The two can differ: a BF16 tensor is usually
 * computed with 32-bit floats, and storing 16 bits of them would change the run. So the file has the elements as they
 * are stored, and the dtype beside them when it is another one.
 *
 * @property fileName the dtype string of SafeTensors
 * @property dtypes the dtypes a tensor stored like this may have
 */
internal enum class StoredType(val fileName: String, val dtype: DType, val dtypes: List<DType>) {
    F32(SafeTensorsDataTypes.F32, FP32, listOf(FP32, FP16, BF16)),
    F16(SafeTensorsDataTypes.F16, FP16, listOf(FP16, FP32)),
    BFLOAT16(SafeTensorsDataTypes.BF16, BF16, listOf(BF16, FP32)),
    I32(SafeTensorsDataTypes.I32, Int32, listOf(Int32)),
    I64(SafeTensorsDataTypes.I64, Int64, listOf(Int64)),
    I8(SafeTensorsDataTypes.I8, Int8, listOf(Int8)),
    ;

    val bytesPerElement: Int get() = dtype.sizeInBytes

    companion object {
        fun ofFile(fileName: String): StoredType? = entries.firstOrNull { it.fileName == fileName }
        fun of(dtype: DType): StoredType? = entries.firstOrNull { it.dtype == dtype }
    }
}

/** A tensor that is ready to be written. */
internal class StoredTensor(val type: StoredType, val dtype: DType, val shape: Shape, val write: (Sink) -> Unit) {
    val sizeInBytes: Long get() = shape.volume.toLong() * type.bytesPerElement
}

/** Either the tensor or the reason it can't be written. */
internal class StoredOrProblem(val tensor: StoredTensor?, val problem: String?)

internal fun Tensor<*, *>.toStored(): StoredOrProblem {
    fun problem(text: String) = StoredOrProblem(null, text)

    val data = data
    val dtype = DType.fromWitnessOrNull(dtype)
    if (data is DeclaredParameterData<*, *>) {
        if (dtype == null) return problem("has no values yet. Run the model once before saving it")
        if (dtype !in StoredType.F32.dtypes) return problem("has dtype ${dtype.name}, which a checkpoint can't hold")
        return StoredOrProblem(StoredTensor(StoredType.F32, dtype, data.shape) { it.writeFloats(FloatArray(data.shape.volume) { data.fill }) }, null)
    }
    if (dtype == null) return problem("has an unknown dtype")
    val view = data.view
    if (view == null) {
        // Data of a kind this module doesn't know. 32-bit floats can be read from all of them without a loss.
        if (dtype != FP32 || data.encoding != null) return problem("is stored in a form a checkpoint can't hold (${dtype.name})")
        return StoredOrProblem(StoredTensor(StoredType.F32, dtype, data.shape) { it.writeFloats(data.copyToFloatArray()) }, null)
    }
    if (!view.format.isDense) return problem("is quantized (${view.format.encoding.name}), which a checkpoint can't hold")
    val type = StoredType.of(view.format.dtype)
    if (type == null || dtype !in type.dtypes) return problem("has dtype ${dtype.name}, which a checkpoint can't hold")
    return StoredOrProblem(StoredTensor(type, dtype, data.shape) { it.writeElements(view, type.bytesPerElement) }, null)
}

private const val CHUNK_BYTES: Int = 64 * 1024

private fun Sink.writeFloats(values: FloatArray) =
    writeElements(TensorView.dense(Storage.Heap.wrap(values), Shape(values.size), FP32), Float.SIZE_BYTES)

/** The elements of [view] in row-major order, little-endian and unchanged. */
private fun Sink.writeElements(view: TensorView, width: Int) {
    val total = view.shape.volume
    val layout = view.layout
    val perChunk = CHUNK_BYTES / width
    val chunk = ByteArray(minOf(total, perChunk) * width)
    val inOrder = layout.isRowMajor
    val index = IntArray(view.shape.rank)
    var done = 0
    while (done < total) {
        val count = minOf(total - done, perChunk)
        if (inOrder) {
            view.storage.copyElements(layout.offsetElements + done, count, width, chunk, 0)
        } else {
            repeat(count) { i ->
                var rest = done + i
                var position = layout.offsetElements
                for (axis in index.indices.reversed()) {
                    position += (rest % view.shape[axis]).toLong() * layout.strides[axis]
                    rest /= view.shape[axis]
                }
                view.storage.copyElements(position, 1, width, chunk, i * width)
            }
        }
        write(chunk, 0, count * width)
        done += count
    }
}

private fun Storage.copyElements(first: Long, count: Int, width: Int, out: ByteArray, outOffset: Int) {
    val heap = this as? Storage.Heap
    val floats = heap?.floats
    val ints = heap?.ints
    val longs = heap?.longs
    if (heap != null && longs != null) {
        val start = heap.arrayOffset + first.toInt()
        for (i in 0 until count) {
            val bits = longs[start + i]
            for (b in 0 until Long.SIZE_BYTES) out[outOffset + i * Long.SIZE_BYTES + b] = (bits shr (8 * b)).toByte()
        }
    } else if (heap != null && (floats != null || ints != null)) {
        val start = heap.arrayOffset + first.toInt()
        for (i in 0 until count) {
            val bits = if (floats != null) floats[start + i].toRawBits() else ints!![start + i]
            for (b in 0 until Int.SIZE_BYTES) out[outOffset + i * Int.SIZE_BYTES + b] = (bits shr (8 * b)).toByte()
        }
    } else {
        copyInto(out, outOffset, first * width, count * width)
    }
}

/** The tensor at [offset] of [source], in the form it was written from. */
internal fun readStored(
    source: RandomAccessSource,
    offset: Long,
    type: StoredType,
    dtype: DType,
    shape: Shape,
    ctx: ExecutionContext,
): Tensor<*, *> {
    @Suppress("UNCHECKED_CAST")
    val witness = dtype.witness as KClass<DType>
    val count = shape.volume
    return when (type) {
        StoredType.F32 -> {
            val values = FloatArray(count)
            source.readInts(offset, count) { i, bits -> values[i] = Float.fromBits(bits) }
            ctx.wrapFloatArray<DType, Float>(shape, witness, values)
        }
        StoredType.I32 -> {
            val values = IntArray(count)
            source.readInts(offset, count) { i, bits -> values[i] = bits }
            ctx.wrapIntArray<DType, Int>(shape, witness, values)
        }
        StoredType.I64 -> {
            // Every bit of each integer, 64 KiB of the file at a time.
            val values = LongArray(count)
            val perChunk = CHUNK_BYTES / Long.SIZE_BYTES
            var done = 0
            while (done < count) {
                val n = minOf(count - done, perChunk)
                val bytes = source.readAt(offset + done.toLong() * Long.SIZE_BYTES, n * Long.SIZE_BYTES)
                for (i in 0 until n) {
                    var bits = 0L
                    for (b in Long.SIZE_BYTES - 1 downTo 0) bits = (bits shl 8) or (bytes[i * Long.SIZE_BYTES + b].toLong() and 0xFF)
                    values[done + i] = bits
                }
                done += n
            }
            ctx.fromLongArray(shape, values)
        }
        StoredType.I8 -> ctx.wrapByteArray<DType, Byte>(shape, witness, source.readAt(offset, count))
        StoredType.F16 -> ctx.narrow(Fp16DenseTensorData(shape, source.readAt(offset, count * type.bytesPerElement)), witness)
        StoredType.BFLOAT16 -> ctx.narrow(Bf16DenseTensorData(shape, source.readAt(offset, count * type.bytesPerElement)), witness)
    }
}

@Suppress("UNCHECKED_CAST")
private fun ExecutionContext.narrow(data: TensorData<*, *>, witness: KClass<DType>): Tensor<*, *> =
    fromData(data as TensorData<DType, Float>, witness)

private inline fun RandomAccessSource.readInts(offset: Long, count: Int, set: (Int, Int) -> Unit) {
    val perChunk = CHUNK_BYTES / Int.SIZE_BYTES
    var done = 0
    while (done < count) {
        val n = minOf(count - done, perChunk)
        val bytes = readAt(offset + done.toLong() * Int.SIZE_BYTES, n * Int.SIZE_BYTES)
        for (i in 0 until n) {
            val at = i * Int.SIZE_BYTES
            set(
                done + i,
                (bytes[at].toInt() and 0xFF) or ((bytes[at + 1].toInt() and 0xFF) shl 8) or
                    ((bytes[at + 2].toInt() and 0xFF) shl 16) or ((bytes[at + 3].toInt() and 0xFF) shl 24),
            )
        }
        done += n
    }
}
