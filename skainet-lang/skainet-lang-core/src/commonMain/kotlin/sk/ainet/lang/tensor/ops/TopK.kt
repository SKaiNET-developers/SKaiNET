package sk.ainet.lang.tensor.ops

import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.Int64

/**
 * The result of [TensorOps.topK]: the selected [values], and for each of them its position
 * along the axis it was selected on. Both tensors have the same shape.
 */
public data class TopK<T : DType, V>(
    val values: Tensor<T, V>,
    val indices: Tensor<Int64, Long>,
)
