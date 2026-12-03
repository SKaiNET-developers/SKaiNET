package sk.ainet.lang.memory.plan

import sk.ainet.lang.memory.Format
import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** A plan takes its non-weight costs from the caller's [RuntimeCostModel]. */
class RuntimeCostModelTest {
    private val mb = 1024L * 1024L

    private fun weights(megabytes: Long): List<PlanTensor> {
        val f = Format(FP32, TensorEncoding.Dense(4))
        val elements = megabytes * mb / 4
        return listOf(PlanTensor("w", null, f, elements, f.physicalBytes(elements)!!))
    }

    private fun input(runtime: RuntimeCostModel?, ctx: Int = 1024): PlanInput =
        PlanInput("m", "test", weights(100), ctx, runtime)

    private val compressed = CacheAndScratch(cacheBytesPerToken = 1024, scratchBytes = 8 * mb, label = "compressed")
    private val dense = CacheAndScratch(
        cacheBytesPerToken = 8 * 1024,
        scratchBytes = 8 * mb,
        cheaperVariant = RuntimeCostAlternative("compressed cache", "--cache compressed", compressed),
    )

    @Test
    fun thePlanSumsTheCostModelsLinesByScope() {
        val plan = MemoryPlans.plan(input(dense))

        assertEquals(8 * mb, plan.modelScopeBytes)
        assertEquals(8 * mb, plan.stepScopeBytes)
        assertEquals(100 * mb + 8 * mb + 8 * mb + MemoryPlans.HEAP_HEADROOM_BYTES, plan.totalBytes)
        assertEquals(2, plan.runtimeCosts.size)
    }

    @Test
    fun theLinesOfThePlanAreTheCostModelsLines() {
        val lines = MemoryPlans.plan(input(dense)).lines

        assertEquals(listOf("weights", "cache", "scratch", "heap"), lines.map { it.section })
        assertEquals("dense @ ctx 1024", lines[1].detail)
        assertTrue(lines[1].resident, "a model-scope cost is resident")
        assertFalse(lines[2].resident, "a step-scope cost is not")
    }

    @Test
    fun withoutACostModelThePlanIsWeightsAndHeadroom() {
        val plan = MemoryPlans.plan(input(null))

        assertEquals(0L, plan.modelScopeBytes)
        assertEquals(0L, plan.stepScopeBytes)
        assertTrue(plan.runtimeCosts.isEmpty())
        assertNull(plan.cheaperPlan())
    }

    @Test
    fun aPlanThatDoesNotFitSuggestsTheCheaperVariantAndHalfTheContext() {
        val plan = MemoryPlans.plan(input(dense, ctx = 16_384), Budget.of(200 * mb))
        assertEquals(false, plan.fits)

        val suggestions = plan.suggestions()
        val cheaper = suggestions.single { it.text == "--cache compressed" }
        // 16384 tokens at 8 KiB against 1 KiB per token.
        assertEquals(16_384L * 7 * 1024, cheaper.savesBytes)
        val half = suggestions.single { it.text == "--ctx 8192" }
        assertEquals(8192L * 8 * 1024, half.savesBytes)
    }

    @Test
    fun aCostModelWithNothingCheaperSuggestsNoVariant() {
        val plan = MemoryPlans.plan(input(compressed, ctx = 16_384), Budget.of(100 * mb))

        assertEquals(false, plan.fits)
        assertFalse(plan.suggestions().any { it.text.startsWith("--cache") || it.text.startsWith("--kv") })
    }

    @Test
    fun theRenderedPlanHasOnlyTheCostModelsWords() {
        val text = MemoryPlans.plan(input(dense), Budget.of(4096 * mb)).render()

        assertTrue("cache" in text && "dense @ ctx 1024" in text, text)
        assertFalse("kv cache" in text, text)
        assertFalse("layers" in text, text)
    }

    @Test
    fun aProfileTakesTheCheaperVariantOnlyWhenThePlanIsTight() {
        val profile = PlannerProfile(name = "tight", reserveBytes = 0, cheaperVariantAbove = 0.80)
        val tightInput = input(dense, ctx = 16_384)
        val needed = MemoryPlans.plan(tightInput).budgetedBytes

        val roomy = profile.plan(tightInput, availableBytes = needed * 2)
        assertEquals(16_384L * 8 * 1024, roomy.plan.modelScopeBytes)
        assertTrue(roomy.notes.isEmpty(), roomy.notes.toString())

        val tight = profile.plan(tightInput, availableBytes = needed)
        assertEquals(16_384L * 1024, tight.plan.modelScopeBytes)
        assertTrue(tight.notes.single().startsWith("switched to compressed cache"), tight.notes.toString())
    }

    @Test
    fun aProfileKeepsAPlanWhoseCostModelOffersNothingCheaper() {
        val profile = PlannerProfile(name = "tight", reserveBytes = 0, cheaperVariantAbove = 0.80)
        val tightInput = input(compressed, ctx = 16_384)
        val needed = MemoryPlans.plan(tightInput).budgetedBytes

        val planned = profile.plan(tightInput, availableBytes = needed)

        assertEquals(16_384L * 1024, planned.plan.modelScopeBytes)
        assertTrue(planned.notes.isEmpty(), planned.notes.toString())
    }
}
