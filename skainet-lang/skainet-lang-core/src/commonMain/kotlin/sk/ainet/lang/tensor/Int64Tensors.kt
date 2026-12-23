package sk.ainet.lang.tensor

import sk.ainet.context.ExecutionContext

import sk.ainet.lang.memory.Storage
import sk.ainet.lang.types.Int64

/**
 * Every element of an [Int64] tensor in row-major order, in a new array. The integers are
 * exact: `data.copyToFloatArray()` rounds one beyond 2^24 to the nearest float.
 */
public fun Tensor<Int64, *>.toLongArray(): LongArray {
    // Dense heap data is copied as a block; anything else is read one element at a time.
    val view = data.view
    val heap = view?.storage as? Storage.Heap
    val longs = heap?.longs
    if (view != null && heap != null && longs != null && view.isContiguous && view.format.isDense) {
        val first = heap.arrayOffset + view.layout.offsetElements.toInt()
        return longs.copyOfRange(first, first + shape.volume)
    }
    val dims = shape.dimensions
    val indices = IntArray(dims.size)
    return LongArray(shape.volume) { flat ->
        var remaining = flat
        for (d in dims.indices.reversed()) {
            indices[d] = remaining % dims[d]
            remaining /= dims[d]
        }
        (data.get(*indices) as Number).toLong()
    }
}
