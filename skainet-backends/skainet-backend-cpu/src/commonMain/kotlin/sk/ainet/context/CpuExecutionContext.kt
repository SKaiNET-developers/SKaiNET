package sk.ainet.context

import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.context.schedule.Schedule
import sk.ainet.exec.tensor.ops.platformDefaultCpuOpsFactory
import sk.ainet.exec.tensor.ops.platformDefaultSchedule

public class CpuExecutionContext @kotlin.jvm.JvmOverloads constructor(
    override val executionStats: ExecutionStats = ExecutionStats(),
    private val _hooks: sk.ainet.lang.nn.hooks.ForwardHooks? = null,
    override val tensorDataFactory: TensorDataFactory = DenseTensorDataFactory(),
) : ExecutionContext {

    /**
     * Always [Phase.EVAL]: a CPU context calculates and records nothing. For training, create a
     * training context from it with `forTraining()` of `skainet-compile-dag`. For layers that only
     * need the training phase, such as dropout, use `withPhase(Phase.TRAIN)` or `train(ctx) { }`.
     */
    override val phase: Phase get() = Phase.EVAL

    /**
     * SKEEP-005: a context whose ops run under [schedule]. This constructor adds the schedule to the
     * parameters of the primary one.
     */
    public constructor(
        executionStats: ExecutionStats = ExecutionStats(),
        hooks: sk.ainet.lang.nn.hooks.ForwardHooks? = null,
        tensorDataFactory: TensorDataFactory = DenseTensorDataFactory(),
        schedule: Schedule,
    ) : this(executionStats, hooks, tensorDataFactory) {
        this.scheduleOrNull = schedule
    }

    private var scheduleOrNull: Schedule? = null

    /** How this context's ops map independent work onto cores; the platform default when not given. */
    override val schedule: Schedule
        get() = scheduleOrNull ?: platformDefaultSchedule().also { scheduleOrNull = it }

    public companion object {
        /**
         * Creates a new CpuExecutionContext with sensible defaults.
         * This is the primary entry point for Java developers.
         *
         * @return A new CpuExecutionContext instance.
         */
        @kotlin.jvm.JvmStatic
        public fun create(): CpuExecutionContext = CpuExecutionContext()

        /**
         * Creates a new CpuExecutionContext whose random numbers follow from [seed]: the same
         * program builds the same initial weights on every run.
         *
         * @param seed The seed of the context's random numbers.
         * @return A new CpuExecutionContext instance.
         */
        @kotlin.jvm.JvmStatic
        @kotlin.jvm.JvmOverloads
        public fun create(seed: Long): CpuExecutionContext = CpuExecutionContext()
            .also { it.random = kotlin.random.Random(seed); it.seed = seed }
    }
    private val observerRegistry = ExecutionObserverRegistry()
    private val _memoryInfo = MemoryInfo(
        totalMemory = 0,
        usedMemory = 0,
        freeMemory = 0,
        usagePercentage = 0.0
    )
    private val opsFactory = platformDefaultCpuOpsFactory()
    // Cached: the getter used to build a fresh ops instance per access, which
    // re-ran the per-instance lazy kernel resolution and allocated on every
    // `ctx.ops` touch in the eager hot loop (#949).
    private val cachedOps: TensorOps by lazy { opsFactory(tensorDataFactory, schedule) }
    override val memoryInfo: MemoryInfo
        get() = _memoryInfo
    override val observers: ExecutionObserverRegistry
        get() = observerRegistry

    override val ops: TensorOps
        get() = cachedOps

    override val hooks: sk.ainet.lang.nn.hooks.ForwardHooks?
        get() = _hooks

    /** A sibling context whose cached ops allocate through [factory] (#1146). */
    override fun withTensorDataFactory(factory: TensorDataFactory): ExecutionContext =
        CpuExecutionContext(executionStats, _hooks, factory, schedule = schedule).also { it.random = random; it.seed = seed }

    /** A sibling context whose cached ops run under [schedule] (SKEEP-005). */
    override fun withSchedule(schedule: Schedule): ExecutionContext =
        if (schedule === this.schedule) this
        else CpuExecutionContext(executionStats, _hooks, tensorDataFactory, schedule = schedule).also { it.random = random; it.seed = seed }

    /** The source of random numbers, such as for the initial weights of a model built on this context. */
    override var random: kotlin.random.Random = kotlin.random.Random.Default
        private set

    /** The seed this context was created with, or `null`. */
    override var seed: Long? = null
        private set

    /** A sibling context whose random numbers follow from [seed]. */
    override fun withSeed(seed: Long): CpuExecutionContext =
        CpuExecutionContext(executionStats, _hooks, tensorDataFactory, schedule = schedule)
            .also { it.random = kotlin.random.Random(seed); it.seed = seed }
}
