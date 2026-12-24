package sk.ainet.lang.memory.plan

import sk.ainet.InternalSkainetApi
/** How long a [RuntimeCost] is held. */
@InternalSkainetApi
public enum class CostScope {
    /** Allocated once and held as long as the model is loaded: a cache, a state buffer. */
    MODEL,

    /** Needed during one forward pass and released after it: activations, scratch buffers. */
    STEP,
}

/**
 * Memory a model needs besides its weights, as one line of a [MemoryPlan].
 *
 * The planner does not know what the bytes are for. [section] and [detail] are the two label
 * columns of the plan table, for example `"kv cache"` and `"fp32 @ ctx 4096"`.
 */
@InternalSkainetApi
public data class RuntimeCost(
    val section: String,
    val detail: String,
    val bytes: Long,
    val scope: CostScope,
) {
    init { require(bytes >= 0) { "bytes must be >= 0" } }
}

/**
 * What a model costs at run time besides its weights, supplied by the library that knows the
 * architecture.
 *
 * The planner prices weights from the checkpoint. It cannot know what else a model allocates:
 * that depends on the architecture and on choices the caller makes, such as the kind of cache.
 * A caller that knows passes a [RuntimeCostModel] in [PlanInput.runtime].
 */
@InternalSkainetApi
public interface RuntimeCostModel {
    /**
     * The costs at context length [ctx]. The planner calls this more than once, for example with
     * half the context to price that suggestion, so the result must depend on [ctx] alone.
     */
    public fun costs(ctx: Int): List<RuntimeCost>

    /**
     * A variant of the same model that needs less memory, for example with a compressed cache, or
     * `null` when there is none. A [PlannerProfile] takes it when the plan is over the profile's
     * threshold, and a plan that does not fit suggests it.
     */
    public fun cheaper(): RuntimeCostAlternative? = null
}

/**
 * A cheaper variant offered by [RuntimeCostModel.cheaper].
 *
 * @property label what the variant is, used in the profile's note (`"TurboQuant 4-bit KV cache"`)
 * @property hint what the user does to get it, used as the suggestion text (`"--kv turboquant"`)
 * @property model the costs of the variant
 */
@InternalSkainetApi
public class RuntimeCostAlternative(
    public val label: String,
    public val hint: String,
    public val model: RuntimeCostModel,
)
