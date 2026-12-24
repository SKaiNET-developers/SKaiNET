package sk.ainet.lang.memory.plan

import sk.ainet.InternalSkainetApi
import sk.ainet.lang.memory.AllocationSpec
import sk.ainet.lang.memory.Format
import sk.ainet.lang.tensor.TensorId

/**
 * One weight tensor as the planner sees it — shape and format only, never bytes (SKEEP-003 §8 item 1,
 * PRD M0-F1). [id] is the [TensorId] the checkpoint's `NameMap` produced, `null` when unmapped.
 */
@InternalSkainetApi
public data class PlanTensor(
    val name: String,
    val id: TensorId?,
    val format: Format,
    val elementCount: Long,
    /** Physical bytes; falls back to the checkpoint's own byte count when the encoding cannot compute it. */
    val bytes: Long,
    /**
     * The form this weight was resolved to take in memory (#1109/#1116), or `null` when nothing has
     * resolved one and the file's own bytes are what will be held.
     */
    val form: WeightForm? = null,
) {
    /**
     * What this weight actually costs in memory once [form] is honoured.
     *
     * [bytes] is what the *file* holds. They differ exactly when the resolved form re-encodes:
     * a Q4_K tensor kept as Q4_K costs its packed bytes, and the same tensor dequantized to FP32
     * costs roughly eight times that. Planning the first number while loading the second is how a
     * dequantization becomes an OOM instead of a line in a table.
     */
    val residentBytes: Long
        get() = when (val request = form?.encoding) {
            null, EncodingRequest.KeepAsStored -> bytes
            is EncodingRequest.DequantizeTo ->
                Format.dense(request.dtype).physicalBytes(elementCount)
                    ?: (request.dtype.sizeInBytes.toLong() * elementCount)
            is EncodingRequest.RequantizeTo ->
                Format(format.dtype, request.encoding).physicalBytes(elementCount) ?: bytes
        }

    /**
     * The allocation this weight needs — resolved, not assumed (#1143). The old form of this
     * property hardcoded mapped/model-lifetime for every weight regardless of what [form] asked,
     * what the profile said, or whether the platform could map at all.
     */
    public fun allocation(
        profile: PlannerProfile,
        platform: StorageCapabilities = StorageCapabilities.current(),
    ): AllocationSpec = AllocationResolver.resolve(this, profile, platform)
}

/**
 * What to plan for: the weights of a model (header only), the context length, and what the model
 * costs besides its weights.
 *
 * The engine prices weights. It knows no architecture, so everything else a model allocates comes
 * from [runtime], supplied by the library that builds the network. Without it the plan is weights
 * and heap headroom.
 */
@InternalSkainetApi
public data class PlanInput(
    val modelName: String,
    val architecture: String,
    val weights: List<PlanTensor>,
    /** The context length [runtime] is asked to price. */
    val ctx: Int,
    /** What the model costs besides its weights, or `null` to plan weights and headroom only. */
    val runtime: RuntimeCostModel? = null,
) {
    init { require(ctx > 0) { "ctx must be > 0" } }

    /**
     * Names the checkpoint's name map could not translate — never dropped (M0-F4). When the plan
     * was built without a name map, this is every weight.
     */
    val unmappedWeights: List<String> get() = weights.filter { it.id == null }.map { it.name }
}

/**
 * Memory budget the plan is checked against (decision #11): an explicit number of bytes, or
 * `available − reserve` for a platform.
 */
@InternalSkainetApi
public data class Budget(val bytes: Long, val description: String) {
    @InternalSkainetApi
    public companion object {
        /** Reserve the OS/app needs on Android and desktop JVMs (decision #11). */
        public const val RESERVE_ANDROID_JVM: Long = 700L * MiB
        /** Reserve on Kotlin/Native targets (decision #11). */
        public const val RESERVE_NATIVE: Long = 300L * MiB
        /** Reserve in a browser tab: the page, the JavaScript heap and the Kotlin/Wasm runtime. */
        public const val RESERVE_BROWSER: Long = 256L * MiB

        public fun of(bytes: Long): Budget = Budget(bytes, "explicit")
        public fun available(availableBytes: Long, reserve: Long = RESERVE_ANDROID_JVM): Budget =
            Budget((availableBytes - reserve).coerceAtLeast(0), "available − reserve (${reserve / MiB} MB)")
    }
}

/**
 * One line of the plan: what, how much, and whether it is resident for the whole session.
 * A [mapped] line is file-backed page cache — resident in RSS but evictable, and **not** charged
 * against the heap [Budget] (#1189: a mapped 1 GB model runs under a 256 MB ART cap).
 */
@InternalSkainetApi
public data class PlanLine(
    val section: String,
    val detail: String,
    val bytes: Long,
    val resident: Boolean,
    val mapped: Boolean = false,
)

/** A concrete way to make a plan fit, with the bytes it saves. */
@InternalSkainetApi
public data class Suggestion(val text: String, val savesBytes: Long)

/**
 * The memory plan of a model at a context length: weights, the costs of [PlanInput.runtime] and
 * heap headroom, totalled against a [Budget]. Pure arithmetic over [PlanInput]; nothing is
 * allocated (PRD M0-F1..F3). Milestone M1's plan-vs-actual check compares it with real allocations.
 */
@InternalSkainetApi
public data class MemoryPlan(
    val input: PlanInput,
    val weightsBytes: Long,
    /**
     * Bytes held as long as the model is loaded, besides the weights: the sum of the
     * [CostScope.MODEL] lines of [PlanInput.runtime], zero without a cost model.
     */
    val modelScopeBytes: Long,
    /**
     * Bytes needed during one forward pass: the sum of the [CostScope.STEP] lines of
     * [PlanInput.runtime], zero without a cost model.
     */
    val stepScopeBytes: Long,
    val headroomBytes: Long,
    val budget: Budget?,
    /**
     * What the weights occupy *in the file*, before any resolved [WeightForm] re-encodes them
     * (#1116). Equal to [weightsBytes] when nothing was resolved, which is every plan built before
     * forms existed — hence the default.
     */
    val weightsAsStoredBytes: Long = weightsBytes,
    /**
     * The part of [weightsBytes] served from file-backed pages (#1189): resident in RSS but
     * evictable and outside the managed heap, so it is charged against device RAM/page cache
     * rather than the [budget]. Zero for a fully heap-staged model — every plan before #1189.
     */
    val weightsMappedBytes: Long = 0L,
    /** The lines [PlanInput.runtime] returned for this plan; empty without a cost model. */
    val runtimeCosts: List<RuntimeCost> = emptyList(),
) {
    /** This plan with the cheaper variant its cost model offers, or `null` when there is none. */
    internal fun cheaperPlan(): Pair<RuntimeCostAlternative, MemoryPlan>? {
        val alternative = input.runtime?.cheaper() ?: return null
        return alternative to MemoryPlans.plan(input.copy(runtime = alternative.model), budget)
    }

    /**
     * Bytes the resolved forms add to the weights — a dequantization's price, made visible before
     * it is paid rather than discovered as an OOM. Zero when the weights are held as stored.
     */
    val formConversionBytes: Long get() = weightsBytes - weightsAsStoredBytes

    /** The part of [weightsBytes] that really lands on the managed heap. */
    val weightsHeapBytes: Long get() = weightsBytes - weightsMappedBytes

    /** The full footprint — heap sections plus mapped pages. What RSS converges to, not what the heap holds. */
    val totalBytes: Long get() = weightsBytes + modelScopeBytes + stepScopeBytes + headroomBytes

    /**
     * What is charged against the [budget]: everything except the mapped weight pages, which the
     * OS pages in and evicts against device RAM (#1189 measured: 1.0 GB mapped, 566 KB heap,
     * decode under a 256 MB cap). Equal to [totalBytes] when nothing is mapped.
     */
    val budgetedBytes: Long get() = totalBytes - weightsMappedBytes
    val residentBytes: Long get() = weightsBytes + modelScopeBytes

    /** `true` when a budget is set and the budget-charged total fits; `null` without a budget. */
    val fits: Boolean? get() = budget?.let { budgetedBytes <= it.bytes }

    val lines: List<PlanLine>
        get() = buildList {
            if (weightsMappedBytes > 0L) {
                add(PlanLine("weights", "mapped, as stored", weightsMappedBytes, resident = true, mapped = true))
                if (weightsHeapBytes > 0L) {
                    add(
                        PlanLine(
                            "weights",
                            if (formConversionBytes == 0L) "heap-staged, packed"
                            else "re-encoded at load (+${MemoryPlans.formatBytes(formConversionBytes)})",
                            weightsHeapBytes,
                            resident = true,
                        ),
                    )
                }
            } else {
                add(
                    PlanLine(
                        "weights",
                        if (formConversionBytes == 0L) "heap-staged, packed"
                        else "re-encoded at load (+${MemoryPlans.formatBytes(formConversionBytes)})",
                        weightsBytes,
                        resident = true,
                    ),
                )
            }
            for (c in runtimeCosts) add(PlanLine(c.section, c.detail, c.bytes, resident = c.scope == CostScope.MODEL))
            add(PlanLine("heap", "headroom", headroomBytes, resident = false))
        }

    /** At least two concrete suggestions with their savings when the plan does not fit (M0-F3). */
    public fun suggestions(): List<Suggestion> {
        val b = budget ?: return emptyList()
        if (budgetedBytes <= b.bytes) return emptyList()
        val out = ArrayList<Suggestion>()
        cheaperPlan()?.let { (alternative, cheaper) ->
            val saved = budgetedBytes - cheaper.budgetedBytes
            if (saved > 0) out += Suggestion(alternative.hint, saved)
        }
        // Half the context helps only if the cost model's lines depend on it.
        val halfCtx = (input.ctx / 2).coerceAtLeast(1)
        if (halfCtx < input.ctx) {
            val saved = budgetedBytes - MemoryPlans.plan(input.copy(ctx = halfCtx), budget).budgetedBytes
            if (saved > 0) out += Suggestion("--ctx $halfCtx", saved)
        }
        if (formConversionBytes > 0) {
            // Worth saying: unlike the context length, this cost was not asked for — it is what
            // the resolver chose because no kernel on the target could feed the stored encoding.
            out += Suggestion(
                "a build with kernels for the stored encoding: loading it as-is instead of re-encoding",
                formConversionBytes,
            )
        }
        val over = budgetedBytes - b.bytes
        out += Suggestion("a smaller model: weights must shrink by ≥ ${MemoryPlans.formatBytes(over)} (e.g. a lower-bit quantization of the same model)", over)
        return out
    }

    /** The PRD §4.3 table. */
    public fun render(): String = buildString {
        append(input.modelName); append(" · "); append(input.architecture)
        append(" · ctx "); append(input.ctx); append('\n')
        for (l in lines) {
            append("  "); append(l.section.padEnd(10)); append(l.detail.padEnd(26)); append(MemoryPlans.formatBytes(l.bytes).padStart(10))
            if (l.mapped) append("   mapped (page cache, evictable — not heap)")
            else if (l.resident) append("   resident")
            append('\n')
        }
        val budgetLabel = if (weightsMappedBytes > 0L) "total heap" else "total"
        append("  "); append(budgetLabel.padEnd(36)); append(MemoryPlans.formatBytes(budgetedBytes).padStart(10))
        val b = budget
        if (b != null) {
            append("   of "); append(MemoryPlans.formatBytes(b.bytes)); append(if (fits == true) "  ✔ fits" else "  ✘ does not fit")
            append('\n')
            if (weightsMappedBytes > 0L) {
                append("  mapped weights (").append(MemoryPlans.formatBytes(weightsMappedBytes))
                append(") page against device RAM, not this budget (#1189)\n")
            }
            val s = suggestions()
            if (s.isNotEmpty()) {
                append("  suggestions: "); append(s.joinToString(" · ") { "${it.text} (−${MemoryPlans.formatBytes(it.savesBytes)})" }); append('\n')
            }
        } else append('\n')
        // With no id at all, no name map was in use, so "not identified" would say nothing.
        val unmapped = input.unmappedWeights
        if (unmapped.isNotEmpty() && unmapped.size < input.weights.size) {
            append("  unmapped tensors (kept, not identified): "); append(unmapped.size); append(" — "); append(unmapped.take(5).joinToString(", ")); if (unmapped.size > 5) append(", …"); append('\n')
        }
    }
}

/** The arithmetic behind [MemoryPlan]. */
@InternalSkainetApi
public object MemoryPlans {

    /** Fixed heap headroom the JVM/ART runtime needs besides tensors (decision #11 profile). */
    public const val HEAP_HEADROOM_BYTES: Long = 64L * MiB

    /**
     * Build the plan:
     * - weights: sum of the packed byte sizes (they are touched every token, so counted resident),
     *   split by [AllocationResolver.servesFromMapping] into heap-charged bytes and mapped bytes,
     *   because a mapped weight pages against device RAM, not the budget (#1189);
     * - the lines [PlanInput.runtime] returns for [PlanInput.ctx], summed by [CostScope];
     * - heap headroom: [HEAP_HEADROOM_BYTES].
     */
    public fun plan(
        input: PlanInput,
        budget: Budget? = null,
        platform: StorageCapabilities = StorageCapabilities.current(),
    ): MemoryPlan {
        val weights = input.weights.sumOf { it.residentBytes }
        val weightsMapped = input.weights
            .filter { AllocationResolver.servesFromMapping(it, platform) }
            .sumOf { it.residentBytes }
        val weightsAsStored = input.weights.sumOf { it.bytes }
        val costs = input.runtime?.costs(input.ctx).orEmpty()
        return MemoryPlan(
            input = input,
            weightsBytes = weights,
            modelScopeBytes = costs.filter { it.scope == CostScope.MODEL }.sumOf { it.bytes },
            stepScopeBytes = costs.filter { it.scope == CostScope.STEP }.sumOf { it.bytes },
            headroomBytes = HEAP_HEADROOM_BYTES,
            budget = budget,
            weightsAsStoredBytes = weightsAsStored,
            weightsMappedBytes = weightsMapped,
            runtimeCosts = costs,
        )
    }

    public fun formatBytes(bytes: Long): String = when {
        bytes >= GiB -> formatOneDecimal(bytes.toDouble() / GiB) + " GB"
        bytes >= MiB -> (bytes / MiB).toString() + " MB"
        bytes >= KiB -> (bytes / KiB).toString() + " KB"
        else -> "$bytes B"
    }

    private fun formatOneDecimal(v: Double): String {
        val tenths = kotlin.math.round(v * 10).toLong()
        return "${tenths / 10}.${tenths % 10}"
    }
}

internal const val KiB: Long = 1024L
internal const val MiB: Long = 1024L * 1024L
internal const val GiB: Long = 1024L * 1024L * 1024L
