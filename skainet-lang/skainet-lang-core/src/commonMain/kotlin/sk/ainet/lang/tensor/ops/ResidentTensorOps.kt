package sk.ainet.lang.tensor.ops

import sk.ainet.InternalSkainetApi
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.storage.MemoryDomain
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

/**
 * Optional operations of a [TensorOps] implementation that can keep a tensor between forward
 * steps and write into it (SKEEP-015). They are what state that grows step by step is built
 * on: the key and value history of an attention layer, the state of a recurrent layer, the
 * output of an encoder that a decoder reads at every step.
 *
 * A resident tensor belongs to no step scope. `ForwardScope.reset()` does not touch it, and it
 * lives until [release]. It stays in the memory the backend calculates in, which [residentDomain]
 * names, so a backend with memory of its own keeps the state there and nothing is copied to the
 * host and back between steps.
 *
 * Not part of [TensorOps]: an op set that does not implement this interface, such as a recording
 * or a differentiating one, never sees these calls, and a caller keeps its state the functional
 * way (`concat`, then a copy out of the step). A resident tensor carries no gradient.
 */
@InternalSkainetApi
public interface ResidentTensorOps {
    /** The memory resident tensors of this backend live in. */
    public val residentDomain: MemoryDomain

    /**
     * Bytes of [residentDomain] that can still be given to resident tensors, or `null` when the
     * backend cannot tell. A caller sizes its state with it: how much history to reserve, whether
     * to keep the state resident at all. The value is what is free now, so it changes between
     * calls.
     */
    public fun residentBytesAvailable(): Long?

    /**
     * A tensor of [shape] filled with zeros that lives until [release]. Throws
     * [IllegalArgumentException] for a [dtype] the backend does not keep resident; FP32 is always
     * taken.
     */
    public fun <T : DType, V> allocateResident(shape: Shape, dtype: KClass<T>): Tensor<T, V>

    /**
     * Writes [update] into [target] along [dim], from index [start] on, and leaves the rest of
     * [target] as it is. [update] has the shape of [target] except along [dim], and
     * `start + update.shape[dim]` does not exceed `target.shape[dim]`.
     *
     * Returns the tensor that holds the result, and [target] must not be used after the call: a
     * backend that writes in place returns [target] itself, and one whose tensors are immutable
     * returns a new one that took over the storage. The history is not copied in either case.
     * The result is resident like [target]; [update] may belong to the current step.
     *
     * A view cut from [target] before the call, such as a `narrow` of it, must not be used after
     * the call either: take a new view from the returned tensor.
     */
    public fun <T : DType, V> writeSlice(
        target: Tensor<T, V>,
        update: Tensor<T, V>,
        dim: Int,
        start: Int,
    ): Tensor<T, V>

    /**
     * Runs the work [tensors] still depend on, in one pass, so that none of it is left for a
     * later step. A backend that calculates every operation when it is called does nothing here.
     * A backend that defers work needs the call once at the end of every step in which a resident
     * tensor was written: without it the deferred writes of all steps pile up until something is
     * read.
     */
    public fun evaluate(tensors: List<Tensor<*, *>>)

    /** Gives the memory of a resident tensor back. The tensor must not be used after the call. */
    public fun release(tensor: Tensor<*, *>)
}
