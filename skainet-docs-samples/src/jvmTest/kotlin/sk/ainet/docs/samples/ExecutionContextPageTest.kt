package sk.ainet.docs.samples

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.Phase
import sk.ainet.context.PhasedExecutionContext
import sk.ainet.context.TrainingExecutionContext
import sk.ainet.context.eval
import sk.ainet.context.forwardScope
import sk.ainet.context.schedule.Schedule
import sk.ainet.context.train
import sk.ainet.context.withPhase
import sk.ainet.context.withSchedule
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.graph.forExport
import sk.ainet.lang.graph.forTraining
import sk.ainet.lang.graph.recording
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * Keeps `docs/modules/ROOT/pages/explanation/execution-contexts.adoc` and the pages around it in
 * step with the code: the page names every public context type, its figures exist, the pages of the
 * new API do not use the names from before #1808, and the calls the pages show do what the pages say.
 */
class ExecutionContextPageTest {

    private val root = File("..")
    private val docs = File(root, "docs/modules")
    private val pages = File(docs, "ROOT/pages")
    private val images = File(docs, "ROOT/images")
    private val explanation = File(pages, "explanation/execution-contexts.adoc")
    private val chooser = File(pages, "how-to/choose-execution-context.adoc")
    private val migration = File(pages, "how-to/migrate-execution-contexts.adoc")
    private val skeep = File(docs, "skeep/pages/013-execution-context-naming.adoc")

    private val figures = listOf(
        "execution-context-decides",
        "execution-context-types",
        "recording-three-jobs",
        "execution-context-layers",
    )

    /**
     * The names before #1808, read from the "Before 0.70.0" column of the tables of the migration page, so that
     * this file does not hold them. They may appear on the migration page and in the SKEEP only.
     */
    private fun oldNames(): Set<String> {
        val name = Regex("""[A-Za-z]\w*ExecutionContext\w*""")
        return migration.readText().split("|===")
            .filter { it.trimStart().startsWith("| Before 0.70.0 | 0.70.0") }
            .flatMap { table -> table.trim().split(Regex("""\n\s*\n""")).drop(1) }
            .flatMap { row -> name.findAll(row.lines().first()).map { it.value } }
            .toSet()
    }

    /** Every public class or interface of the modules whose name ends in `ExecutionContext`, and `DefinitionContext`. */
    private fun declaredContextTypes(): Set<String> {
        val declaration =
            Regex("""^public\s+(?:[a-z]+\s+)*(?:class|interface)\s+(\w*ExecutionContext|DefinitionContext)\b""")
        return root.walkTopDown()
            .onEnter { it == root || (it.name != "build" && it.name != "node_modules" && !it.name.startsWith(".")) }
            .filter { it.isFile && it.extension == "kt" && "/src/commonMain/" in it.invariantSeparatorsPath }
            .flatMap { file -> file.readLines().mapNotNull { declaration.find(it)?.groupValues?.get(1) } }
            .toSet()
            // The migration page lists one interface as removed. The last step of #1808 deletes it.
            .minus(oldNames())
    }

    @Test
    fun the_page_names_every_public_context_type() {
        assertTrue(explanation.exists(), "missing ${explanation.path}")
        val text = explanation.readText()
        val types = declaredContextTypes()
        assertTrue(
            types.containsAll(listOf("ExecutionContext", "CpuExecutionContext", "RecordingExecutionContext")),
            "the context types were not found in the sources: $types",
        )
        val missing = types.filterNot { Regex("""\b$it\b""").containsMatchIn(text) }
        assertEquals(
            emptyList(), missing,
            "explanation/execution-contexts.adoc does not name these context types; add each to the table " +
                "of types with its responsibility",
        )
    }

    @Test
    fun the_four_figures_exist_and_the_page_shows_them() {
        val text = explanation.readText()
        for (figure in figures) {
            for (theme in listOf("light", "dark")) {
                val name = "$figure-$theme.svg"
                assertTrue(File(images, name).exists(), "missing image $name")
                assertTrue(
                    "image::$name[" in text && "role=only-$theme]" in text.substringAfter("image::$name["),
                    "explanation/execution-contexts.adoc does not include $name with role=only-$theme",
                )
            }
        }
    }

    @Test
    fun the_figure_of_the_types_shows_the_names_of_today() {
        val types = declaredContextTypes()
        val oldNames = oldNames()
        for (theme in listOf("light", "dark")) {
            val svg = File(images, "execution-context-types-$theme.svg").readText()
            assertTrue(types.size >= 10, "the context types were not found in the sources: $types")
            val missing = types.filterNot { ">$it<" in svg }
            assertEquals(emptyList(), missing, "execution-context-types-$theme.svg lacks these types")
            assertFalse(oldNames.any { it in svg }, "execution-context-types-$theme.svg shows a name from before #1808")
        }
    }

    @Test
    fun the_pages_of_the_new_api_do_not_use_the_old_names() {
        val oldNames = oldNames()
        assertTrue(oldNames.size >= 9, "the old names were not read from the migration page: $oldNames")
        for (page in listOf(explanation, chooser)) {
            assertTrue(page.exists(), "missing ${page.path}")
            val text = page.readText()
            val found = oldNames.filter { Regex("""\b${Regex.escape(it)}\b""").containsMatchIn(text) }
            assertEquals(emptyList(), found, "${page.name} uses names from before #1808")
        }
        // The two pages that explain the change name them on purpose.
        for (page in listOf(migration, skeep)) {
            assertTrue(page.exists(), "missing ${page.path}")
            val text = page.readText()
            assertTrue(oldNames.count { it in text } >= 9, "${page.name} does not name what was renamed")
        }
    }

    // What the pages say about the calls. One test for each claim.

    private fun cpu() = CpuExecutionContext()

    private fun model(ctx: ExecutionContext) = sequential<FP32, Float>(ctx) {
        input(4)
        dense(3)
    }

    private fun example(ctx: ExecutionContext) =
        ctx.fromFloatArray<FP32, Float>(Shape(1, 4), FP32::class, floatArrayOf(1f, 2f, 3f, 4f))

    @Test
    fun the_cpu_context_is_in_the_evaluation_phase_and_cannot_train() {
        val cpu = cpu()
        assertEquals(Phase.EVAL, cpu.phase)
        assertFalse(cpu.isRecording)
        assertFalse((cpu as ExecutionContext) is TrainingExecutionContext)
    }

    @Test
    fun forTraining_sets_phase_and_gradients_together() {
        val ctx = cpu().forTraining(seed = 42)
        assertEquals(Phase.TRAIN, ctx.phase)
        assertIs<TrainingExecutionContext>(ctx)
        assertEquals(42L, ctx.seed)
        // Without a seed the new context shares the random numbers of the base context.
        val seeded = cpu().withSeed(7)
        assertEquals(7L, seeded.forTraining().seed)
        // The Java form.
        assertEquals(42L, RecordingExecutionContext.forTraining(cpu(), 42L).seed)
    }

    @Test
    fun forExport_builds_a_graph_while_it_calculates() {
        val cpu = cpu()
        val ctx = cpu.forExport()
        assertEquals(Phase.EVAL, ctx.phase)
        val model = model(ctx)
        val result = model.forward(example(ctx), ctx)
        assertEquals(Shape(1, 3), result.shape)
        assertTrue(assertNotNull(ctx.computeGraph).nodes.isNotEmpty(), "the graph has no nodes")
    }

    @Test
    fun recording_keeps_the_phase_and_lists_the_operations_that_ran() {
        val cpu = cpu()
        val ctx = cpu.recording()
        assertEquals(cpu.phase, ctx.phase)
        val model = model(ctx)
        val x = example(ctx)
        val (tape, _) = ctx.record { model.forward(x, this) }
        assertTrue(assertNotNull(tape).operations.isNotEmpty(), "the tape is empty")
        assertFalse(ctx.isRecording, "isRecording is true only inside record { }")
    }

    @Test
    fun symbolic_records_and_calculates_nothing() {
        val ctx = RecordingExecutionContext.symbolic()
        val model = model(ctx)
        val x = example(ctx)
        val (tape, result) = ctx.record { model.forward(x, this) }
        assertEquals(Shape(1, 3), result.shape)
        assertTrue(assertNotNull(tape).operations.isNotEmpty(), "the tape is empty")
    }

    @Test
    fun a_phase_alone_does_not_make_a_training_context() {
        val cpu = cpu()
        val withDropout = cpu.withPhase(Phase.TRAIN)
        assertTrue(withDropout.inTraining)
        assertIs<PhasedExecutionContext>(withDropout)
        assertFalse(withDropout is TrainingExecutionContext)
        train(cpu) { ctx -> assertTrue(ctx.inTraining); assertFalse(ctx is TrainingExecutionContext) }
        eval(cpu.forTraining()) { ctx -> assertFalse(ctx.inTraining) }
        assertTrue(cpu.withPhase(Phase.EVAL) === cpu, "withPhase returns the context itself when the phase is the same")
    }

    @Test
    fun answers_set_on_the_backend_come_along_into_the_recording_context() {
        val sequential = cpu().withSchedule(Schedule.Sequential)
        assertEquals(Schedule.Sequential.name, sequential.forTraining().schedule.name)
        // The member functions keep the kind of a recording context.
        assertIs<RecordingExecutionContext>(cpu().forTraining().withSeed(1))
        assertIs<TrainingExecutionContext>(cpu().forTraining().withSchedule(Schedule.Sequential))
        // The block forms hand out a wrapper, which is a plain ExecutionContext.
        cpu().forTraining().withSchedule(Schedule.Sequential) { ctx -> assertFalse(ctx is TrainingExecutionContext) }
        cpu().forTraining().forwardScope(slabFloats = 1024) { ctx, _ ->
            assertFalse((ctx as ExecutionContext) is TrainingExecutionContext)
        }
    }
}
