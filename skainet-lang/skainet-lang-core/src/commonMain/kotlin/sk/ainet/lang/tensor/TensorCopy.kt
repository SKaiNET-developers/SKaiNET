package sk.ainet.lang.tensor

import sk.ainet.lang.nn.topology.DeclaredParameterData
import sk.ainet.lang.tensor.data.copyUnlessQuantized
import sk.ainet.lang.tensor.operators.OpsBoundTensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.types.DType

/**
 * A new tensor with the values and the dtype of this one, its own gradient state and the given [ops]. Writing
 * into one does not change the other.
 *
 * Quantized data is shared and not copied: an optimizer never changes it, and it can be as large as the rest of
 * the model together.
 */
internal fun <T : DType, V> Tensor<T, V>.snapshot(ops: TensorOps = this.ops): Tensor<T, V> {
    // A parameter that is only declared has no values to copy.
    val copy = if (data is DeclaredParameterData<*, *>) data else data.copyUnlessQuantized(dtype)
    return OpsBoundTensor.fromData(copy, dtype, ops)
}
