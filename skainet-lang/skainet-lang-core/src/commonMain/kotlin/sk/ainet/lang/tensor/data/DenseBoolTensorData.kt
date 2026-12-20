package sk.ainet.lang.tensor.data

import sk.ainet.lang.memory.Storage
import sk.ainet.lang.memory.TensorView
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.Bool

/**
 * The data of a [Bool] tensor: one byte per element in row-major order, 0 for `false` and 1 for
 * `true`. [buffer] is the storage itself, not a copy; a byte other than 0 reads as `true`.
 */
public class DenseBoolTensorData(
    initialShape: Shape,
    public val buffer: ByteArray,
) : TensorData<Bool, Boolean> {

    init {
        require(buffer.size == initialShape.volume) {
            "Data size ${buffer.size} doesn't match shape volume ${initialShape.volume}"
        }
    }

    override val shape: Shape = Shape(initialShape.dimensions.copyOf())
    private val strides: IntArray = this.shape.computeStrides()
    private var cachedView: TensorView? = null

    /** A dense view of [Bool] over [buffer], built once. Two threads may each build one; the views are equal. */
    override val view: TensorView
        get() = cachedView ?: TensorView.dense(Storage.Heap.wrap(buffer), shape, Bool).also { cachedView = it }

    override fun get(vararg indices: Int): Boolean = buffer[flatIndex(indices)] != ZERO

    override fun set(vararg indices: Int, value: Boolean) {
        buffer[flatIndex(indices)] = if (value) ONE else ZERO
    }

    /** Every element in row-major order, 1.0 for `true` and 0.0 for `false`. */
    override fun copyToFloatArray(): FloatArray = FloatArray(buffer.size) { if (buffer[it] != ZERO) 1f else 0f }

    /** Every element in row-major order. */
    public fun copyToBooleanArray(): BooleanArray = BooleanArray(buffer.size) { buffer[it] != ZERO }

    private fun flatIndex(indices: IntArray): Int {
        require(indices.size == shape.rank) { "Expected ${shape.rank} indices, got ${indices.size}" }
        var flat = 0
        for (d in indices.indices) {
            val i = indices[d]
            if (i < 0 || i >= shape[d]) throw IndexOutOfBoundsException("Index $i is out of bounds for axis $d of size ${shape[d]}")
            flat += i * strides[d]
        }
        return flat
    }
}

private const val ZERO: Byte = 0
private const val ONE: Byte = 1
