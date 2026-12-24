package sk.ainet.context

import sk.ainet.context.schedule.Schedule
import sk.ainet.lang.memory.ForwardScope
import sk.ainet.lang.memory.Scope
import sk.ainet.lang.memory.trace.TraceEvent
import sk.ainet.lang.memory.trace.TraceSink
import sk.ainet.lang.nn.hooks.ForwardHooks
import sk.ainet.lang.nn.topology.ModuleNode
import sk.ainet.lang.tensor.data.DenseTensorDataFactory
import sk.ainet.lang.tensor.data.TensorDataFactory
import sk.ainet.lang.tensor.ops.TensorOps
import sk.ainet.lang.tensor.ops.VoidTensorOps
import sk.ainet.lang.tensor.scratch.ScratchPool
import sk.ainet.lang.tensor.scratch.SizeClassedScratchPool
import sk.ainet.lang.tensor.storage.MemoryTracker
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * A wrapper changes one thing about a context and passes on everything else. Every wrapper of the
 * core is walked here over a base whose members are all told apart from the defaults, so a member
 * a wrapper forgets shows up as a default. A member added to [ExecutionContext] is added to
 * [members] below.
 */
class ContextWrappersTest {

    private class Marked(
        override val schedule: Schedule = MarkedSchedule,
        override val tensorDataFactory: TensorDataFactory = DenseTensorDataFactory(),
        override val seed: Long? = 11L,
        override val random: Random = Random(11),
    ) : ExecutionContext {
        override val ops: TensorOps = VoidTensorOps()
        override val phase: Phase = Phase.TRAIN
        override val isRecording: Boolean = true
        override val hooks: ForwardHooks = object : ForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) {}
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {}
        }
        override val observers: ExecutionObserverRegistry = ExecutionObserverRegistry()
        override val memoryInfo: MemoryInfo = MemoryInfo.getEmptyInfo().copy()
        override val executionStats: ExecutionStats = ExecutionStats()
        override val traceSink: TraceSink = object : TraceSink {
            override fun emit(event: TraceEvent) {}
        }
        override val memoryScope: Scope = ForwardScope(16, traceSink)
        override val scratch: ScratchPool = SizeClassedScratchPool()
        override val memoryTracker: MemoryTracker = MemoryTracker()

        override fun withSchedule(schedule: Schedule): ExecutionContext = Marked(schedule, tensorDataFactory, seed, random)
        override fun withTensorDataFactory(factory: TensorDataFactory): ExecutionContext = Marked(schedule, factory, seed, random)
        override fun withSeed(seed: Long): ExecutionContext = Marked(schedule, tensorDataFactory, seed, Random(seed))
    }

    private object MarkedSchedule : Schedule {
        override val parallelism: Int = 1
        override val name: String = "marked"
        override fun forRange(n: Int, grain: Int, body: (start: Int, end: Int) -> Unit) = body(0, n)
    }

    private object OtherSchedule : Schedule {
        override val parallelism: Int = 1
        override val name: String = "other"
        override fun forRange(n: Int, grain: Int, body: (start: Int, end: Int) -> Unit) = body(0, n)
    }

    /** Every member that is a value, by name. `ops` and `tensorDataFactory` are compared by kind below. */
    private val members: Map<String, (ExecutionContext) -> Any?> = mapOf(
        "phase" to { it.phase },
        "inTraining" to { it.inTraining },
        "isRecording" to { it.isRecording },
        "hooks" to { it.hooks },
        "observers" to { it.observers },
        "memoryInfo" to { it.memoryInfo },
        "executionStats" to { it.executionStats },
        "traceSink" to { it.traceSink },
        "memoryScope" to { it.memoryScope },
        "scratch" to { it.scratch },
        "memoryTracker" to { it.memoryTracker },
        "schedule" to { it.schedule },
        "seed" to { it.seed },
        "random" to { it.random },
    )

    private class Wrapper(
        val name: String,
        /** The members the wrapper is there to change. */
        val own: Set<String>,
        val wrap: (ExecutionContext) -> ExecutionContext,
    )

    private val scope = ForwardScope(16)

    private val wrappers = listOf(
        Wrapper("PhasedExecutionContext", setOf("phase", "inTraining")) { PhasedExecutionContext(it, Phase.EVAL) },
        Wrapper("ScheduledExecutionContext", setOf("schedule")) { ScheduledExecutionContext(it, OtherSchedule) },
        Wrapper("ScopedExecutionContext", setOf("memoryScope")) { ScopedExecutionContext(it, scope) },
        Wrapper("SeededExecutionContext", setOf("seed", "random")) { SeededExecutionContext(it, 42L) },
    )

    @Test
    fun a_wrapper_passes_on_every_member_it_does_not_change() {
        val problems = ArrayList<String>()
        for (wrapper in wrappers) {
            val base = Marked()
            val wrapped = wrapper.wrap(base)
            for ((name, read) in members) {
                if (name in wrapper.own) continue
                if (read(wrapped) != read(base)) problems += "${wrapper.name} does not pass on $name"
            }
            if (wrapped.ops !is VoidTensorOps) problems += "${wrapper.name} does not pass on ops"
        }
        assertTrue(problems.isEmpty(), problems.joinToString("\n"))
    }

    @Test
    fun a_wrapper_changes_what_it_is_there_to_change() {
        val base = Marked()
        assertEquals(Phase.EVAL, PhasedExecutionContext(base, Phase.EVAL).phase)
        assertEquals(false, PhasedExecutionContext(base, Phase.EVAL).inTraining)
        assertSame(OtherSchedule, ScheduledExecutionContext(base, OtherSchedule).schedule)
        assertSame(scope, ScopedExecutionContext(base, scope).memoryScope)
        assertEquals(42L, SeededExecutionContext(base, 42L).seed)
    }

    /** `withSeed`, `withSchedule` and `withTensorDataFactory` rebuild a context. The wrapper's own change survives. */
    @Test
    fun a_rebuilt_wrapper_keeps_what_it_changed() {
        val factory = DenseTensorDataFactory()
        val problems = ArrayList<String>()
        for (wrapper in wrappers) {
            val wrapped = wrapper.wrap(Marked())
            val rebuilt = mapOf(
                "withSeed" to (wrapped.withSeed(7L) to setOf("seed", "random")),
                "withSchedule" to (wrapped.withSchedule(MarkedSchedule) to setOf("schedule")),
                "withTensorDataFactory" to (wrapped.withTensorDataFactory(factory) to emptySet()),
            )
            for ((verb, result) in rebuilt) {
                val (context, changedByVerb) = result
                for (name in wrapper.own - changedByVerb) {
                    val read = members.getValue(name)
                    if (read(context) != read(wrapped)) problems += "${wrapper.name}.$verb loses $name"
                }
            }
        }
        assertTrue(problems.isEmpty(), problems.joinToString("\n"))
    }

    @Test
    fun a_rebuilt_wrapper_has_what_was_asked_for() {
        for (wrapper in wrappers) {
            val wrapped = wrapper.wrap(Marked())
            assertEquals(7L, wrapped.withSeed(7L).seed, "${wrapper.name}.withSeed")
            assertSame<Schedule>(OtherSchedule, wrapped.withSchedule(OtherSchedule).schedule, "${wrapper.name}.withSchedule")
        }
        val factory = DenseTensorDataFactory()
        val phased = PhasedExecutionContext(Marked(), Phase.EVAL).withTensorDataFactory(factory)
        assertSame<TensorDataFactory>(factory, phased.tensorDataFactory, "PhasedExecutionContext.withTensorDataFactory")
    }
}
