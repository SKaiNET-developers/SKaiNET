package sk.ainet.exec.harness

import sk.ainet.lang.memory.ModelScope
import sk.ainet.lang.tensor.TensorId

/**
 * The K/V rows a decode harness appends to: dense floats, `[kvHeads, maxSeqLen, headDim]` per
 * layer for keys and for values, allocated in [scope] so the allocation is tracked and traced
 * like a real cache's. The harnesses only write; nothing reads the rows back.
 *
 * A real KV cache belongs to the architecture library. This is the smallest stand-in that makes a
 * harness step pay the same allocation and the same per-token write.
 *
 * @param ring overwrite the oldest position once [maxSeqLen] rows are held, instead of failing
 */
internal class HarnessKvRows(
    private val layers: Int,
    private val kvHeads: Int,
    private val headDim: Int,
    private val maxSeqLen: Int,
    private val scope: ModelScope,
    private val ring: Boolean = false,
) {
    private val elementsPerLayer = kvHeads * maxSeqLen * headDim

    private fun allocate(kind: String, layer: Int): FloatArray {
        val storage = scope.allocateFloats(elementsPerLayer, TensorId(listOf("kv", "layers[$layer]"), kind))
        val array = storage.floats
        return if (array != null && storage.arrayOffset == 0 && array.size == elementsPerLayer) array else FloatArray(elementsPerLayer)
    }

    private val keys: Array<FloatArray> = Array(layers) { allocate("k", it) }
    private val values: Array<FloatArray> = Array(layers) { allocate("v", it) }

    /** Tokens appended so far; advances when the last layer of a token is written. */
    var currentSeqLen: Int = 0
        private set

    /** Writes one token's `[kvHeads * headDim]` key and value rows for [layer]. */
    fun appendToken(layer: Int, key: FloatArray, value: FloatArray) {
        check(ring || currentSeqLen < maxSeqLen) { "KV rows are full: currentSeqLen=$currentSeqLen, maxSeqLen=$maxSeqLen" }
        require(key.size == kvHeads * headDim && value.size == kvHeads * headDim) {
            "expected ${kvHeads * headDim} elements per row, got ${key.size} / ${value.size}"
        }
        val slot = if (ring) currentSeqLen % maxSeqLen else currentSeqLen
        for (h in 0 until kvHeads) {
            val src = h * headDim
            val dst = (h * maxSeqLen + slot) * headDim
            key.copyInto(keys[layer], dst, src, src + headDim)
            value.copyInto(values[layer], dst, src, src + headDim)
        }
        if (layer == layers - 1) currentSeqLen++
    }
}
