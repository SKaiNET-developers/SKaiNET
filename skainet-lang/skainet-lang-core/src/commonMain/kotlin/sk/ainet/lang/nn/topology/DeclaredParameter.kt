package sk.ainet.lang.nn.topology

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.VoidOpsTensor
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * The data of a parameter that has been declared but not created yet: a shape and the value every element
 * starts with. It reads as that value so a summary or a shape check works, but it has no storage, cannot be
 * written, and the tensor carrying it has no real ops.
 *
 * A layer built without an [ExecutionContext] uses it as the default for a parameter whose initial value is
 * fixed (a normalization layer's scale of ones and shift of zeros). The layer replaces it with a real tensor
 * on its first forward pass ([materializeDeclared]), or a weight loader replaces it by assigning the loaded
 * tensor. An optimizer refuses to step a parameter that is still declared ([requireMaterialized]).
 */
public class DeclaredParameterData<T : DType, V> internal constructor(
    override val shape: Shape,
    public val fill: Float,
) : TensorData<T, V> {
    @Suppress("UNCHECKED_CAST")
    override fun get(vararg indices: Int): V = fill as V

    override fun set(vararg indices: Int, value: V) {
        throw UnsupportedOperationException("a declared parameter has no storage; it becomes a tensor on the layer's first forward pass")
    }
}

/** A declared parameter of [shape] whose elements start at [fill]. */
@Suppress("UNCHECKED_CAST")
internal fun <T : DType, V> declaredParameter(shape: Shape, fill: Float, dtype: KClass<T>?): Tensor<T, V> =
    VoidOpsTensor(DeclaredParameterData<T, V>(shape, fill), (dtype ?: Any::class) as KClass<T>)

/** True while this parameter is only declared: no layer, loader or caller has given it a real tensor. */
public val ModuleParameter<*, *>.isDeclaredOnly: Boolean get() = value.data is DeclaredParameterData<*, *>

/**
 * Replaces every parameter of [params] that is still declared with a real tensor of [dtype] from [ctx], holding
 * the declared starting value. Parameters that already hold a tensor are left alone. Call it at the top of
 * `forward`, before any kernel or op sees the parameters.
 */
internal fun <T : DType, V> materializeDeclared(params: List<ModuleParameter<T, V>>, ctx: ExecutionContext, dtype: KClass<T>) {
    for (p in params) {
        val declared = p.value.data as? DeclaredParameterData<*, *> ?: continue
        p.value = ctx.full(declared.shape, dtype, declared.fill)
    }
}

/** What an optimizer calls before it updates [param]: a declared parameter has nothing to update. */
internal fun requireMaterialized(param: ModuleParameter<*, *>) {
    check(!param.isDeclaredOnly) {
        "Parameter '${param.name}' was never created: it still holds its declared default. " +
            "Run the model's forward pass before the optimizer step, or pass initial tensors to the layer."
    }
}
