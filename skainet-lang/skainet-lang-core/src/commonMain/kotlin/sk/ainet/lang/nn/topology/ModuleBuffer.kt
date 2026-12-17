package sk.ainet.lang.nn.topology

import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType

/**
 * A tensor that belongs to a layer but is not trained, such as the running mean of a batch normalization
 * (SKEEP-011). It is not a [ModuleParameter], so no optimizer sees it.
 */
public interface ModuleBuffer<T : DType, V> {
    /** The short name within the layer, for example `running_mean`. */
    public val name: String

    /** The shape of [value], known before there is one. */
    public val shape: Shape

    /**
     * The tensor, or `null` while the layer has not computed one. Setting `null` puts the layer back to that
     * state.
     *
     * @throws IllegalArgumentException when set to a tensor of another shape than [shape]
     */
    public var value: Tensor<T, V>?
}

/** A layer that keeps [ModuleBuffer]s. */
public interface ModuleBuffers<T : DType, V> {
    public val buffers: List<ModuleBuffer<T, V>>
}
