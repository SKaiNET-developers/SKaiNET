package sk.ainet.lang.nn

import sk.ainet.lang.nn.dsl.NeuralNetworkDsl
import sk.ainet.lang.nn.dsl.NeuralNetworkDslImpl

import sk.ainet.context.ExecutionContext
import sk.ainet.context.ExecutionStats
import sk.ainet.context.MemoryInfo
import sk.ainet.context.ExecutionObserverRegistry
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.types.DType


/**
 * Creates a context for the DSL with the given configuration.
 *
 * @param T The type of data processed by the modules.
 * @param init The configuration function.
 * @return The configured context.
 */
public fun <T : DType, V> definition(init: DefinitionContext.(DefinitionContext) -> Module<T, V>): Module<T, V> {
    val instance = DefinitionContext()
    return instance.init(instance)
}

/**
 * Extension function to create a network within a NetworkContext.
 * This bridges the context wrapper with the network DSL using the context's tensor factory.
 */
public inline fun <reified T : DType, V> DefinitionContext.network(
    content: NeuralNetworkDsl<T, V>.() -> Unit
): Module<T, V> = NeuralNetworkDslImpl<T, V>(this, T::class)
    .apply(content)
    .create()

/**
 * Extension function to create a network within a NetworkContext.
 * This bridges the context wrapper with the network DSL using the context's tensor factory.
 */
public inline fun <reified T : DType, V> DefinitionContext.network(
    executionContext: ExecutionContext,
    content: NeuralNetworkDsl<T, V>.() -> Unit
): Module<T, V> = NeuralNetworkDslImpl<T, V>(executionContext, T::class)
    .apply(content)
    .create()


/**
 * The context of the DSL that describes a model. It creates tensors and calculates nothing: its
 * operations are void. To run the model, pass a context that calculates, such as the CPU context,
 * to `forward`.
 */
public class DefinitionContext(
    override val phase: sk.ainet.context.Phase = sk.ainet.context.Phase.EVAL
) : ExecutionContext {

    private companion object Companion {
        val voidOps = VoidTensorOps()

        val dataFactory = DenseTensorDataFactory()
    }

    override val ops: TensorOps
        get() = voidOps
    override val tensorDataFactory: TensorDataFactory
        get() = dataFactory
    override val memoryInfo: MemoryInfo
        get() = MemoryInfo.getEmptyInfo()
    override val executionStats: ExecutionStats
        get() = ExecutionStats()
    private val observerRegistry = ExecutionObserverRegistry()
    override val observers: ExecutionObserverRegistry
        get() = observerRegistry

}
