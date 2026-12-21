package sk.ainet.lang.tensor.data

import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/** The values in a storage of their own, in the same form. Quantized data is returned as it is. */
@Suppress("UNCHECKED_CAST")
internal fun <T : DType, V> TensorData<T, V>.copyUnlessQuantized(dtype: KClass<T>): TensorData<T, V> {
    val data = this
    val encoding = data.encoding
    return when {
        encoding != null && encoding !is TensorEncoding.Dense -> data
        data is FloatArrayTensorData<*> ->
            DenseFloatArrayTensorData<T>(data.shape, data.buffer.copyOf(data.shape.volume)) as TensorData<T, V>
        data is IntArrayTensorData<*> ->
            DenseIntArrayTensorData<T>(data.shape, data.buffer.copyOf(data.shape.volume)) as TensorData<T, V>
        data is LongArrayTensorData<*> ->
            DenseLongArrayTensorData<T>(data.shape, data.buffer.copyOf(data.shape.volume)) as TensorData<T, V>
        data is Bf16DenseTensorData -> Bf16DenseTensorData(data.shape, data.packedData.copyOf()) as TensorData<T, V>
        data is Fp16DenseTensorData -> Fp16DenseTensorData(data.shape, data.packedData.copyOf()) as TensorData<T, V>
        data is NarrowFloatDenseTensorData ->
            NarrowFloatDenseTensorData(data.shape, data.packedData.copyOf(), data.codec) as TensorData<T, V>
        else -> DenseTensorDataFactory().init(data.shape, dtype) { data.get(*it) }
    }
}
