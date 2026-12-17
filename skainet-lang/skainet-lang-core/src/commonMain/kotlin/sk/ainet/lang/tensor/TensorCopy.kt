package sk.ainet.lang.tensor

import sk.ainet.lang.nn.topology.DeclaredParameterData
import sk.ainet.lang.tensor.data.Bf16DenseTensorData
import sk.ainet.lang.tensor.data.DenseFloatArrayTensorData
import sk.ainet.lang.tensor.data.DenseIntArrayTensorData
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.FloatArrayTensorData
import sk.ainet.lang.tensor.data.Fp16DenseTensorData
import sk.ainet.lang.tensor.data.IntArrayTensorData
import sk.ainet.lang.tensor.data.NarrowFloatDenseTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.tensor.operators.OpsBoundTensor
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * A new tensor with the values and the dtype of this one, its own gradient state and the given [ops]. Writing
 * into one does not change the other.
 *
 * Quantized data is shared and not copied: an optimizer never changes it, and it can be as large as the rest of
 * the model together.
 */
internal fun <T : DType, V> Tensor<T, V>.snapshot(ops: TensorOps = this.ops): Tensor<T, V> =
    OpsBoundTensor.fromData(copyOf(data, dtype), dtype, ops)

@Suppress("UNCHECKED_CAST")
private fun <T : DType, V> copyOf(data: TensorData<T, V>, dtype: KClass<T>): TensorData<T, V> {
    val encoding = data.encoding
    return when {
        data is DeclaredParameterData<*, *> -> data
        encoding != null && encoding !is TensorEncoding.Dense -> data
        data is FloatArrayTensorData<*> ->
            DenseFloatArrayTensorData<T>(data.shape, data.buffer.copyOf(data.shape.volume)) as TensorData<T, V>
        data is IntArrayTensorData<*> ->
            DenseIntArrayTensorData<T>(data.shape, data.buffer.copyOf(data.shape.volume)) as TensorData<T, V>
        data is Bf16DenseTensorData -> Bf16DenseTensorData(data.shape, data.packedData.copyOf()) as TensorData<T, V>
        data is Fp16DenseTensorData -> Fp16DenseTensorData(data.shape, data.packedData.copyOf()) as TensorData<T, V>
        data is NarrowFloatDenseTensorData ->
            NarrowFloatDenseTensorData(data.shape, data.packedData.copyOf(), data.codec) as TensorData<T, V>
        else -> DenseTensorDataFactory().init(data.shape, dtype) { data.get(*it) }
    }
}
