package sk.ainet.lang.graph

import sk.ainet.context.ExecutionStats
import sk.ainet.context.ExecutionObserverRegistry
import sk.ainet.context.MemoryInfo
import sk.ainet.context.Phase
import sk.ainet.lang.graph.exec.GraphExecutionContext
import sk.ainet.lang.tensor.ops.KspTensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.trace.CompositeSink
import sk.ainet.lang.trace.NoOpSink
import sk.ainet.lang.trace.OpSink
import sk.ainet.lang.trace.TapeSink
import sk.ainet.lang.nn.hooks.ForwardHooks
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.tape.ExecutionTape
import sk.ainet.tape.TapeStack

public class RecordingExecutionContext(
    override val baseOps: TensorOps = VoidTensorOps(),
    override val phase: Phase = Phase.EVAL,
    override val tensorDataFactory: TensorDataFactory = DenseTensorDataFactory(),
    /**
     * Forward hooks of the caller. The context's own [hooks] wrap them to follow the module
     * call stack (see [PrecisionBoundaryScope]) and call them unchanged.
     */
    hooks: ForwardHooks? = null,
    override val memoryInfo: MemoryInfo = MemoryInfo.getEmptyInfo(),
    override val executionStats: ExecutionStats = ExecutionStats(),
    override val createTapeFactory: (GraphExecutionContext) -> ExecutionTape =
        { _ -> DefaultExecutionTape() },

    /** Optional compute graph used by GraphSink presets. */
    public val computeGraph: ComputeGraph? = null,
    /**
     * Optional base sink configured at construction time. For presets we provide NoOp/Tape/Graph/Composite.
     * Dynamic TapeSink for the current tape (when recording) will be appended automatically.
     */
    private val baseSink: OpSink = NoOpSink,
    ) : GraphExecutionContext {

    private val userHooks: ForwardHooks? = hooks
    private val boundaryScope = PrecisionBoundaryScope(userHooks)

    override val hooks: ForwardHooks get() = boundaryScope

    private val observerRegistry = ExecutionObserverRegistry()

    /**
     * SKEEP-005 phase 2: this context does not build its ops, it wraps [baseOps]. So the schedule
     * is whatever the base ops run under — [sk.ainet.context.schedule.ScheduledOps] answers —
     * and [sk.ainet.context.schedule.Schedule.Sequential] for ops that know no schedule.
     */
    override val schedule: sk.ainet.context.schedule.Schedule
        get() = (baseOps as? sk.ainet.context.schedule.ScheduledOps)?.schedule
            ?: sk.ainet.context.schedule.Schedule.Sequential

    /**
     * A sibling context over `baseOps.withSchedule(schedule)` — fresh tape stack and trace
     * session, same phase, factory, hooks, stats, tape factory, graph and sink — mirroring
     * `CpuExecutionContext.withSchedule`. When the base ops cannot be rescheduled the
     * request is a visible downgrade (the [sk.ainet.context.ExecutionContext] default emits
     * `TraceEvent.ScheduleDowngraded`), never a silent no-op.
     */
    override fun withSchedule(schedule: sk.ainet.context.schedule.Schedule): sk.ainet.context.ExecutionContext {
        if (schedule === this.schedule) return this
        val scheduled = baseOps as? sk.ainet.context.schedule.ScheduledOps ?: return super.withSchedule(schedule)
        return RecordingExecutionContext(
            baseOps = scheduled.withSchedule(schedule),
            phase = phase,
            tensorDataFactory = tensorDataFactory,
            hooks = userHooks,
            memoryInfo = memoryInfo,
            executionStats = executionStats,
            createTapeFactory = createTapeFactory,
            computeGraph = computeGraph,
            baseSink = baseSink,
        ).also { it.random = random; it.seed = seed }
    }

    /** The source of random numbers, such as for the initial weights of a model built on this context. */
    override var random: kotlin.random.Random = kotlin.random.Random.Default
        internal set

    /** The seed this context was created with, or `null`. */
    override var seed: Long? = null
        internal set

    /**
     * A sibling context whose random numbers follow from [seed]: fresh tape stack and trace session,
     * everything else the same. It is a training context like this one.
     */
    override fun withSeed(seed: Long): RecordingExecutionContext = RecordingExecutionContext(
        baseOps = baseOps,
        phase = phase,
        tensorDataFactory = tensorDataFactory,
        hooks = userHooks,
        memoryInfo = memoryInfo,
        executionStats = executionStats,
        createTapeFactory = createTapeFactory,
        computeGraph = computeGraph,
        baseSink = baseSink,
    ).also { it.random = kotlin.random.Random(seed); it.seed = seed }

    private val _tapes = DefaultTapeStack()
    override val tapeStack: TapeStack get() = _tapes

    private var lastTape: ExecutionTape? = null

    override val currentTape: ExecutionTape? get() = _tapes.currentTape

    override fun startRecording() {
        val tape = createTapeFactory(this)
        if (tape is DefaultExecutionTape) {
            tape.session = this.session
        } else if (tape is DefaultGradientTape) {
            tape.session = this.session
        }
        tape.startRecording()
        _tapes.pushTape(tape)
    }

    override fun stopRecording(): ExecutionTape? {
        val tape = _tapes.popTape()
        tape?.stopRecording()
        lastTape = tape
        return tape
    }

    /** Helper for internal use that returns the tape */
    @Deprecated("Use stopRecording() instead as it now returns the tape", ReplaceWith("stopRecording()"))
    public fun stopRecordingAndGet(): ExecutionTape? = stopRecording()

    @Suppress("UNCHECKED_CAST")
    override fun backward(targets: List<sk.ainet.lang.tensor.Tensor<*, *>>, sources: List<sk.ainet.lang.tensor.Tensor<*, *>>) {
        val tape = lastTape
        require(tape is sk.ainet.tape.GradientTape) { "No gradient tape available for backward pass. Ensure you recorded operations first." }
        tape.computeGradients(
            targets as List<sk.ainet.lang.tensor.Tensor<sk.ainet.lang.types.DType, Any?>>,
            sources as List<sk.ainet.lang.tensor.Tensor<sk.ainet.lang.types.DType, Any?>>
        )
    }

    /**
     * Releases the finished step's tape and the session's tensor references (#1527). Without
     * this, every tensor of every step stays reachable and a training loop runs out of memory.
     */
    override fun endStep() {
        lastTape = null
        clearSession()
    }

    override fun collectGarbage() { /* no-op */
    }

    override fun resetExecutionStats() { /* no-op */
    }

    private lateinit var _session: sk.ainet.lang.trace.TraceSession

    private val _ops: KspTensorOps by lazy {
        val dynamicSink = object : OpSink {
            override fun onOpExecuted(trace: sk.ainet.lang.trace.OpTrace) {
                // An op that runs inside a PrecisionBoundary carries the declared dtype (#1495).
                val scoped = boundaryScope.annotate(trace)
                val tape = tapeStack.currentTape
                if (tapeStack.isRecording() && tape != null) {
                    TapeSink(tape).onOpExecuted(scoped)
                }
                baseSink.onOpExecuted(scoped)
            }
        }
        val sharedSession = sk.ainet.lang.trace.TraceSession()
        _session = sharedSession
        KspTensorOps(baseOps, dynamicSink, sharedSession)
    }

    override val ops: KspTensorOps get() = _ops

    public val session: sk.ainet.lang.trace.TraceSession get() {
        _ops // trigger lazy init
        return _session
    }

    /**
     * Clear cached tensor references from the trace session.
     * `trainStep` does this through [endStep]; call it yourself between batches only when you
     * drive `startRecording` / `backward` by hand.
     */
    public fun clearSession() {
        if (::_session.isInitialized) {
            _session.clear()
        }
    }

    override val observers: ExecutionObserverRegistry
        get() = observerRegistry

    /**
     * Records the operations of [block] on a tape of their own and returns that tape with the
     * block's result (the existing graph is kept).
     *
     * Blocks nest: an inner `record` gets its own tape, and when it ends the tape of the block
     * around it is the current one again and goes on recording. The stack of tapes is as deep on
     * the way out as it was on the way in, also when [block] throws. The tape is `null` when
     * [block] ended its recording itself with [stopRecording].
     */
    public inline fun <R> record(block: RecordingExecutionContext.() -> R): Pair<ExecutionTape?, R> {
        // The depth is what tells this block's tape from the one around it. `isRecording` cannot:
        // after an inner block has stopped, it is true again because the outer tape records (#1730).
        val depth = tapeStack.tapes.size
        startRecording()
        try {
            val result = this.block()
            val tape = if (tapeStack.tapes.size > depth) stopRecording() else null
            return tape to result
        } finally {
            while (tapeStack.tapes.size > depth) stopRecording()
        }
    }

    public companion object {
        /**
         * A context for training on top of [base]. The same as the Kotlin `base.forTraining()`, for
         * callers without extension functions, such as Java:
         *
         * ```java
         * ExecutionContext cpu = CpuExecutionContext.create();
         * ExecutionContext ctx = RecordingExecutionContext.forTraining(cpu, 42L);
         * ```
         *
         * @param base the context that calculates.
         * @param seed the seed of the random numbers of the new context; without one it shares
         * the random numbers of [base].
         */
        @kotlin.jvm.JvmStatic
        @kotlin.jvm.JvmOverloads
        public fun forTraining(
            base: sk.ainet.context.ExecutionContext,
            seed: Long? = null,
        ): RecordingExecutionContext = base.forTraining(seed)

        /**
         * A context for export on top of [base]: it builds [graph] from every operation that runs.
         * The same as the Kotlin `base.forExport()`.
         */
        @kotlin.jvm.JvmStatic
        @kotlin.jvm.JvmOverloads
        public fun forExport(
            base: sk.ainet.context.ExecutionContext,
            graph: ComputeGraph = DefaultComputeGraph(),
        ): RecordingExecutionContext = base.forExport(graph)

        /** A recording context on top of [base], in its phase. The same as the Kotlin `base.recording()`. */
        @kotlin.jvm.JvmStatic
        public fun recording(base: sk.ainet.context.ExecutionContext): RecordingExecutionContext = base.recording()

        /**
         * A recording context without a backend: it records the operations with their shapes and
         * types and **calculates nothing**. The tensors it returns have no values. Use it to trace a
         * model for export when no numbers are needed.
         *
         * @param graph a graph to build while recording; `null`, the default, means a tape only.
         */
        @kotlin.jvm.JvmStatic
        @kotlin.jvm.JvmOverloads
        public fun symbolic(graph: ComputeGraph? = null): RecordingExecutionContext = RecordingExecutionContext(
            baseOps = VoidTensorOps(),
            computeGraph = graph,
            baseSink = if (graph != null) sk.ainet.lang.trace.GraphSink(graph) else NoOpSink,
        )

        /**
         * A context for training that computes with the operations of [base]: it is in the training
         * phase and records gradients. Use [base] itself to run the trained model. The same as
         * `base.forkGraphExecutionContext(Phase.TRAIN) { this.seed = seed }`, for callers without
         * Kotlin lambdas, such as Java.
         *
         * @param seed The seed of the context's random numbers, such as for the initial weights of the
         * models built on it. Without one, the context shares the random numbers of [base], so a
         * seeded [base] gives a seeded training context.
         */
        @kotlin.jvm.JvmStatic
        @kotlin.jvm.JvmOverloads
        public fun training(
            base: sk.ainet.context.ExecutionContext,
            seed: Long? = null,
        ): RecordingExecutionContext = base.forkGraphExecutionContext(Phase.TRAIN) { this.seed = seed }

        /** Eager-only: no recording. */
        public fun eager(
            baseOps: TensorOps = VoidTensorOps(),
        ): RecordingExecutionContext = RecordingExecutionContext(
            baseOps = baseOps,
            baseSink = NoOpSink
        )

        /** Tape-only preset: tape is created on startRecording(); traces are appended via TapeSink. */
        public fun tape(
            baseOps: TensorOps = VoidTensorOps(),
            tapeFactory: (GraphExecutionContext) -> ExecutionTape = { _ -> DefaultExecutionTape() }
        ): RecordingExecutionContext = RecordingExecutionContext(
            baseOps = baseOps,
            createTapeFactory = tapeFactory,
            baseSink = NoOpSink // TapeSink is attached dynamically when recording
        )

        /** Graph-only preset: build graph online using GraphSink. */
        public fun graph(
            baseOps: TensorOps = VoidTensorOps(),
            graph: ComputeGraph = DefaultComputeGraph()
        ): RecordingExecutionContext = RecordingExecutionContext(
            baseOps = baseOps,
            computeGraph = graph,
            baseSink = sk.ainet.lang.trace.GraphSink(graph)
        )

        /** Composite preset: graph online; when recording also append to tape. */
        public fun tapeAndGraph(
            baseOps: TensorOps = VoidTensorOps(),
            graph: ComputeGraph = DefaultComputeGraph(),
            tapeFactory: (GraphExecutionContext) -> ExecutionTape = { _ -> DefaultExecutionTape() }
        ): RecordingExecutionContext = RecordingExecutionContext(
            baseOps = baseOps,
            createTapeFactory = tapeFactory,
            computeGraph = graph,
            baseSink = sk.ainet.lang.trace.GraphSink(graph)
        )
    }

}
