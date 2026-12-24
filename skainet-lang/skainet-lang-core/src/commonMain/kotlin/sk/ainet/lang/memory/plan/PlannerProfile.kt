package sk.ainet.lang.memory.plan

import sk.ainet.InternalSkainetApi
import sk.ainet.lang.tensor.storage.MemoryDomain

/**
 * The rules a planner applies for a class of device (SKEEP-003 §8 item 1, decision #11; M2-F6).
 *
 * A 2 GB phone and a workstation do not want the same defaults, and the difference is not a matter
 * of taste: on the phone the reserve is large relative to the budget, weights *must* be mapped, a
 * cheaper variant of the model's run-time state is taken before the model has to shrink, and a
 * dispatcher-inserted dequantization is a bug
 * rather than a slow path. A profile makes those rules explicit and testable instead of leaving
 * them as folklore in whoever configures the loader.
 *
 * @property reserveBytes what the OS and the rest of the app need; the budget is `available − this`
 * @property cheaperVariantAbove take the variant [RuntimeCostModel.cheaper] offers when the plan
 *   needs more than this fraction of the budget (`1.0` disables the rule)
 * @property offHeapThresholdBytes allocations of at least this many bytes belong off the heap
 * @property dequantWarnFraction dispatcher-inserted dequantization above this share of the bytes a
 *   decode step reads is worth a warning — it means a kernel is missing for the format on disk
 * @property strict turn those warnings into failures
 * @property weightsMapped weights are expected to load through `WeightResidency.MAPPED`
 */
@InternalSkainetApi
public data class PlannerProfile(
    val name: String,
    val reserveBytes: Long,
    val cheaperVariantAbove: Double = 1.0,
    val offHeapThresholdBytes: Long = OFF_HEAP_THRESHOLD,
    val dequantWarnFraction: Double = 0.05,
    val strict: Boolean = false,
    val weightsMapped: Boolean = false,
    /**
     * Quantize **dense** sources (FP32/F16/BF16 checkpoints — every SafeTensors file) to this
     * encoding at load, when a kernel on the target can feed it (SKEEP-007 §T2). `null`, the
     * default, keeps dense weights as stored. A browser or phone profile sets `Q8_0` so a Hugging
     * Face checkpoint is held in a quarter of its FP32 bytes and served by the packed kernels.
     */
    val quantizeDenseTo: sk.ainet.lang.tensor.storage.TensorEncoding? = null,
) {
    init {
        require(reserveBytes >= 0) { "reserveBytes must be >= 0" }
        require(cheaperVariantAbove > 0.0) { "cheaperVariantAbove must be > 0" }
        require(offHeapThresholdBytes > 0) { "offHeapThresholdBytes must be > 0" }
    }

    /** The budget this profile derives from [availableBytes]. */
    public fun budget(availableBytes: Long): Budget =
        Budget((availableBytes - reserveBytes).coerceAtLeast(0L), "$name: available − ${MemoryPlans.formatBytes(reserveBytes)}")

    /** Where an allocation of [bytes] belongs — the heap/off-heap threshold (decision #11). */
    public fun domainFor(bytes: Long): MemoryDomain =
        if (bytes >= offHeapThresholdBytes) MemoryDomain.HOST_OFFHEAP else MemoryDomain.HOST_HEAP

    /**
     * Plan [input] under this profile against [availableBytes].
     *
     * If the plan needs more than [cheaperVariantAbove] of the budget and the input's cost model
     * offers a cheaper variant, the plan is made with that variant *before* anything else is
     * suggested. What the variant is, a compressed cache for example, is the cost model's
     * knowledge; the profile only decides when to take it.
     */
    public fun plan(input: PlanInput, availableBytes: Long): ProfiledPlan {
        val budget = budget(availableBytes)
        val base = MemoryPlans.plan(input, budget)
        val notes = ArrayList<String>()
        var plan = base
        // Budget pressure comes from what is charged against the budget: mapped weights page
        // against device RAM, not the heap (#1189), so they must not trigger the switch.
        val share = if (budget.bytes > 0) base.budgetedBytes.toDouble() / budget.bytes else Double.MAX_VALUE
        val cheaper = if (share > cheaperVariantAbove) base.cheaperPlan() else null
        if (cheaper != null && cheaper.second.budgetedBytes < base.budgetedBytes) {
            plan = cheaper.second
            notes += "switched to ${cheaper.first.label}: the plan needed " +
                "${percent(share)} of the budget (over ${percent(cheaperVariantAbove)}), saving " +
                MemoryPlans.formatBytes(base.budgetedBytes - cheaper.second.budgetedBytes)
        }
        if (weightsMapped) notes += "weights are counted resident and mapped — off the managed heap"
        return ProfiledPlan(this, plan, notes)
    }

    /**
     * The verdict on how much the dispatcher had to dequantize during decode, given the share of
     * bytes read that went through an adapter (`GenerationMetrics.adapterShareOfBytesRead`).
     *
     * A packed weight that has to be widened before every matmul means the kernel for its format is
     * missing — the cost is real memory traffic, not a rounding error, which is why this profile
     * can be run [strict] in CI and lenient on a desktop.
     */
    public fun checkDequant(adapterShareOfBytesRead: Double?): DequantVerdict {
        val share = adapterShareOfBytesRead ?: return DequantVerdict(this, 0.0, DequantSeverity.OK, "no bytes read")
        if (share <= dequantWarnFraction) {
            return DequantVerdict(this, share, DequantSeverity.OK, "adapters moved ${percent(share)} of the bytes read")
        }
        val message = "adapters moved ${percent(share)} of the bytes read, over the ${percent(dequantWarnFraction)} " +
            "$name limit — a kernel for the on-disk format is missing and every step pays for it"
        return DequantVerdict(this, share, if (strict) DequantSeverity.ERROR else DequantSeverity.WARN, message)
    }

    /** This profile with [strict] on — what a CI run or an acceptance test uses. */
    public fun strict(): PlannerProfile = copy(name = "$name (strict)", strict = true)

    @InternalSkainetApi
    public companion object {
        /** Off-heap threshold from decision #11: below this, a heap array is cheaper than a mapping. */
        public const val OFF_HEAP_THRESHOLD: Long = 256L * 1024

        /**
         * A 2 GB-class phone: 700 MB reserved for the OS and the app, weights mapped, the cost
         * model's cheaper variant taken once the plan passes 80 % of the budget, and dequantization
         * treated as the defect it is — [strict], so a missing kernel fails rather than quietly
         * costing several times the weight's size. The default on Android.
         *
         * Use `copy(strict = false)` for a build that would rather load slowly than not at all.
         */
        public val MOBILE_2GB: PlannerProfile = PlannerProfile(
            name = "mobile-2gb",
            reserveBytes = Budget.RESERVE_ANDROID_JVM,
            cheaperVariantAbove = 0.80,
            weightsMapped = true,
            // This profile has always *said* dequantization is "the defect it is"; the flag said
            // otherwise. On a 2 GB board a missing kernel is not a slow path to take quietly — it
            // is a weight arriving several times its size on the device least able to hold it, and
            // the honest moment to say so is before the load rather than at the OOM.
            strict = true,
        )

        /**
         * An embedded device with limited memory and compute (#1169): the number the caller passes
         * as available bytes IS the usable RAM — already net of what the OS holds — so
         * [reserveBytes] is deliberately **zero and must stay zero**; adding a reserve here would
         * double-count what the caller already subtracted. Weights are counted mapped, the
         * cost model's cheaper variant is taken past 80 % of the budget, and the profile is not strict: this
         * profile's job is a pre-flight verdict, not a refusal.
         */
        public val EDGE: PlannerProfile = PlannerProfile(
            name = "edge",
            reserveBytes = 0,
            cheaperVariantAbove = 0.80,
            weightsMapped = true,
        )

        /** A desktop or server JVM: the same reserve, no automatic switch to a cheaper variant, heap staging. */
        public val DESKTOP: PlannerProfile = PlannerProfile(
            name = "desktop",
            reserveBytes = Budget.RESERVE_ANDROID_JVM,
        )

        /** Kotlin/Native hosts, which reserve less than a JVM (decision #11). */
        public val NATIVE: PlannerProfile = PlannerProfile(
            name = "native",
            reserveBytes = Budget.RESERVE_NATIVE,
        )

        /**
         * A browser tab (Kotlin/Wasm or Kotlin/JS): what the page, the JavaScript heap and the
         * Kotlin runtime need is reserved ([Budget.RESERVE_BROWSER]), dense checkpoints are
         * quantized to `Q8_0` at load — a Hugging Face FP32 checkpoint is held in a quarter of its
         * bytes and served by the packed SIMD128 kernels — and the cost model's cheaper variant is
         * taken past 80 % of the budget. Weights are never mapped: there is no file to map, a model arrives through
         * a `Blob` or a fetch. Off-heap allocations ([domainFor]) go to the kernel sidecar's linear
         * memory when `WasmSimd.install()` has bound it, else to the heap.
         *
         * The budget comes from [BROWSER_AVAILABLE_BYTES] unless the caller knows better
         * (`navigator.deviceMemory` is coarse and rounds down): wasm32 addresses 4 GB per module
         * and a single array holds 2 GB, so 2 GB is what a tab can count on.
         */
        public val BROWSER: PlannerProfile = PlannerProfile(
            name = "browser",
            reserveBytes = Budget.RESERVE_BROWSER,
            cheaperVariantAbove = 0.80,
            quantizeDenseTo = sk.ainet.lang.tensor.storage.TensorEncoding.Q8_0,
        )

        /** What [BROWSER] plans against when the host reports nothing: 2 GB. */
        public const val BROWSER_AVAILABLE_BYTES: Long = 2L * 1024 * MiB

        /**
         * The profile a device's own numbers call for: [BROWSER] on a web host (Kotlin/JS,
         * Kotlin/Wasm), otherwise mobile below [MOBILE_RAM_CEILING] of RAM.
         */
        public fun forDevice(device: DeviceMemory): PlannerProfile = when {
            isWebHost -> BROWSER
            device.totalRamBytes <= MOBILE_RAM_CEILING -> MOBILE_2GB
            else -> DESKTOP
        }

        /** Devices with at most this much RAM get [MOBILE_2GB]. */
        public const val MOBILE_RAM_CEILING: Long = 3L * 1024 * MiB
    }
}

private fun percent(fraction: Double): String {
    val scaled = (fraction * 1000).toLong()
    return "${scaled / 10}.${scaled % 10}%"
}

/** How bad a dequantization share is under a profile. */
@InternalSkainetApi
public enum class DequantSeverity { OK, WARN, ERROR }

/** The verdict of [PlannerProfile.checkDequant]. */
@InternalSkainetApi
public data class DequantVerdict(
    val profile: PlannerProfile,
    val share: Double,
    val severity: DequantSeverity,
    val message: String,
) {
    /** Throw when this profile is strict and the share is over its limit. */
    public fun requireAcceptable() {
        if (severity == DequantSeverity.ERROR) throw IllegalStateException(message)
    }
}

/** A [MemoryPlan] made under a [PlannerProfile], with what the profile decided along the way. */
@InternalSkainetApi
public data class ProfiledPlan(
    val profile: PlannerProfile,
    val plan: MemoryPlan,
    val notes: List<String>,
) {
    val fits: Boolean? get() = plan.fits

    /**
     * Refuse before anything is allocated (M2-F6): throws when the plan does not fit its budget, or
     * when [device] is given and either of its pools is short.
     */
    public fun requireFits(device: DeviceMemory? = null) {
        if (device != null) {
            val fit = plan.fitOn(device, profile.weightsMapped)
            if (!fit.fits) throw IllegalStateException("does not fit this device under profile '${profile.name}':\n" + fit.render())
            return
        }
        if (plan.fits == false) throw IllegalStateException("does not fit the budget under profile '${profile.name}':\n" + plan.render())
    }

    public fun render(): String = buildString {
        append("profile ").append(profile.name)
        append(" · reserve ").append(MemoryPlans.formatBytes(profile.reserveBytes))
        append(" · off-heap ≥ ").append(MemoryPlans.formatBytes(profile.offHeapThresholdBytes))
        if (profile.cheaperVariantAbove < 1.0) append(" · cheaper variant over ").append(percent(profile.cheaperVariantAbove))
        if (profile.strict) append(" · strict")
        append('\n')
        for (n in notes) append("  note: ").append(n).append('\n')
        append(plan.render())
    }
}
