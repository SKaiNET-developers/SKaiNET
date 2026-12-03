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

    /** A cost model declared in the test: a cache that grows with the context and a fixed scratch buffer. */
    private class CacheAndScratch(
        private val cacheBytesPerToken: Long,
        private val scratchBytes: Long,
        private val label: String = "dense",
        private val cheaperVariant: RuntimeCostAlternative? = null,
    ) : RuntimeCostModel {
        override fun costs(ctx: Int): List<RuntimeCost> = listOf(
            RuntimeCost("cache", "$label @ ctx $ctx", cacheBytesPerToken * ctx, CostScope.MODEL),
            RuntimeCost("scratch", "one pass", scratchBytes, CostScope.STEP),
        )

        override fun cheaper(): RuntimeCostAlternative? = cheaperVariant
    }

    private fun weights(megabytes: Long): List<PlanTensor> {
        val f = Format(FP32, TensorEncoding.Dense(4))
        val elements = megabytes * mb / 4
        return listOf(PlanTensor("w", null, f, elements, f.physicalBytes(elements)!!))
    }

    private fun input(runtime: RuntimeCostModel?, ctx: Int = 1024, geometry: ModelGeometry? = null): PlanInput =
        PlanInput("m", "test", weights(100), geometry, ctx, runtime = runtime)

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
    fun theCostModelWinsOverTheEnginesOwnEstimate() {
        val geometry = ModelGeometry(
            layers = 16, heads = 32, kvHeads = 8, headDim = 64, embeddingLength = 2048, vocabSize = 128_256,
        )
        val plan = MemoryPlans.plan(input(dense, geometry = geometry))

        assertEquals(8 * mb, plan.modelScopeBytes)
        assertFalse(plan.lines.any { it.section == "kv cache" })
    }

    @Test
    fun aCostModelThatRepeatsTheEnginesFormulasGivesTheSameNumbers() {
        val g = ModelGeometry(
            layers = 16, heads = 32, kvHeads = 8, headDim = 64, embeddingLength = 2048,
            feedForwardLength = 8192, vocabSize = 128_256,
        )
        val ctx = 4096
        val chunk = 256
        val same = object : RuntimeCostModel {
            override fun costs(ctx: Int): List<RuntimeCost> = listOf(
                RuntimeCost("kv cache", "fp32", KvCacheMode.FP32.bytes(MemoryPlans.kvElements(g, ctx)), CostScope.MODEL),
                RuntimeCost("forward", "chunk $chunk", MemoryPlans.forwardBytes(g, ctx, chunk), CostScope.STEP),
            )
        }

        val engine = MemoryPlans.plan(PlanInput("m", "test", weights(100), g, ctx, chunk, KvCacheMode.FP32))
        val injected = MemoryPlans.plan(input(same, ctx))

        assertEquals(engine.kvBytes, injected.modelScopeBytes)
        assertEquals(engine.forwardBytes, injected.stepScopeBytes)
        assertEquals(engine.totalBytes, injected.totalBytes)
        assertEquals(engine.budgetedBytes, injected.budgetedBytes)
    }

    @Test
    fun withoutACostModelAndWithoutGeometryThePlanIsWeightsAndHeadroom() {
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
    fun theRenderedPlanDoesNotNameTheEnginesCacheModes() {
        val text = MemoryPlans.plan(input(dense), Budget.of(4096 * mb)).render()

        assertTrue("cache" in text && "dense @ ctx 1024" in text, text)
        assertFalse("TurboQuant" in text, text)
        assertFalse("bf16" in text, text)
    }

    @Test
    fun aProfileTakesTheCheaperVariantOnlyWhenThePlanIsTight() {
        val profile = PlannerProfile(name = "tight", reserveBytes = 0, kvAutoQuantizeAbove = 0.80)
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
        val profile = PlannerProfile(name = "tight", reserveBytes = 0, kvAutoQuantizeAbove = 0.80)
        val tightInput = input(compressed, ctx = 16_384)
        val needed = MemoryPlans.plan(tightInput).budgetedBytes

        val planned = profile.plan(tightInput, availableBytes = needed)

        assertEquals(16_384L * 1024, planned.plan.modelScopeBytes)
        assertTrue(planned.notes.isEmpty(), planned.notes.toString())
    }
}
