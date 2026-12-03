package sk.ainet.lang.memory.plan

import sk.ainet.lang.memory.Format
import sk.ainet.lang.memory.ScopeKind
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.storage.MemoryDomain
import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** SKEEP-003 M0-A4: plan arithmetic, fit check and suggestions — from shapes and encodings only. */
class MemoryPlanTest {

    /** 32 KiB of cache per token (64 MiB at ctx 2048) and a 26 MiB scratch buffer, with a cheaper variant. */
    private val runtime = CacheAndScratch.denseWithCompressedVariant(cacheBytesPerToken = 32L * KiB, scratchBytes = 26L * MiB)

    private fun q4k(name: String, elements: Long): PlanTensor {
        val f = Format(FP32, TensorEncoding.Q4_K)
        return PlanTensor(name, TensorId.parse(name), f, elements, f.physicalBytes(elements)!!)
    }

    private fun llamaWeights(): List<PlanTensor> = buildList {
        add(q4k("model.embed_tokens.weight", 128_256L * 2048))
        for (n in 0 until 16) {
            add(q4k("model.layers[$n].attn.q_proj.weight", 2048L * 2048)); add(q4k("model.layers[$n].attn.k_proj.weight", 512L * 2048))
            add(q4k("model.layers[$n].attn.v_proj.weight", 512L * 2048)); add(q4k("model.layers[$n].attn.o_proj.weight", 2048L * 2048))
            add(q4k("model.layers[$n].mlp.gate_proj.weight", 8192L * 2048)); add(q4k("model.layers[$n].mlp.up_proj.weight", 8192L * 2048))
            add(q4k("model.layers[$n].mlp.down_proj.weight", 2048L * 8192))
        }
    }

    @Test
    fun planTotalsAndResidency() {
        val input = PlanInput("Llama-3.2-1B-Instruct", "llama", llamaWeights(), ctx = 2048, runtime = runtime)
        val plan = MemoryPlans.plan(input, Budget.of(1300L * MiB))
        assertEquals(input.weights.sumOf { it.bytes }, plan.weightsBytes)
        assertTrue(plan.weightsBytes in (600L * MiB)..(900L * MiB), "Q4_K weights ~0.7 GB, was ${plan.weightsBytes / MiB} MB")
        assertEquals(64L * MiB, plan.modelScopeBytes)
        assertEquals(26L * MiB, plan.stepScopeBytes)
        assertEquals(plan.weightsBytes + plan.modelScopeBytes, plan.residentBytes)
        assertEquals(plan.weightsBytes + plan.modelScopeBytes + plan.stepScopeBytes + plan.headroomBytes, plan.totalBytes)
        assertEquals(true, plan.fits)
        assertTrue(plan.suggestions().isEmpty())
        assertEquals(listOf("weights", "cache", "scratch", "heap"), plan.lines.map { it.section })
        assertTrue(plan.lines.first { it.section == "weights" }.resident)
        assertFalse(plan.lines.first { it.section == "scratch" }.resident)
        // a weight's allocation is resolved, not assumed (#1143): mapped only when its form asks
        // for MAPPED and the platform can map — these weights carry no form, so they fall to the
        // profile's heap/off-heap threshold, model-lifetime, read-only
        val a = input.weights.first().allocation(PlannerProfile.DESKTOP, StorageCapabilities.FULL)
        assertEquals(MemoryDomain.HOST_OFFHEAP, a.domain); assertEquals(ScopeKind.MODEL, a.scope); assertFalse(a.mutable)
        val mapped = input.weights.first().copy(form = WeightForm(residency = WeightResidency.MAPPED))
            .allocation(PlannerProfile.MOBILE_2GB, StorageCapabilities.FULL)
        assertEquals(MemoryDomain.MMAP_FILE, mapped.domain)
    }

    @Test
    fun doesNotFitGivesAtLeastTwoSuggestionsWithSavings() {
        val input = PlanInput("Llama-3.2-1B-Instruct", "llama", llamaWeights(), ctx = 2048, runtime = runtime)
        val plan = MemoryPlans.plan(input, Budget.of(500L * MiB))
        assertEquals(false, plan.fits)
        val s = plan.suggestions()
        assertTrue(s.size >= 2, "need ≥ 2 suggestions, got $s")
        // The compressed variant is a quarter of the 64 MiB cache.
        assertTrue(s.any { it.text == "--cache compressed" && it.savesBytes == 48L * MiB }, s.toString())
        assertTrue(s.any { it.text == "--ctx 1024" && it.savesBytes == 32L * MiB }, s.toString())
        assertTrue(s.all { it.savesBytes > 0 })
        val r = plan.render()
        assertTrue(r.contains("✘ does not fit"), r)
        assertTrue(r.contains("suggestions:"), r)
    }

    @Test
    fun budgetFromAvailableMemory() {
        val input = PlanInput("m", "llama", llamaWeights(), ctx = 2048, runtime = runtime)
        val plan = MemoryPlans.plan(input, Budget.available(2L * GiB))
        assertEquals(2L * GiB - Budget.RESERVE_ANDROID_JVM, plan.budget!!.bytes)
        assertTrue(plan.render().contains("dense @ ctx 2048"), plan.render())
    }

    @Test
    fun withoutCostModelOrBudgetThePlanIsWeightsAndHeadroom() {
        val input = PlanInput("tiny", "test", listOf(q4k("w", 1024)), ctx = 512)
        val plan = MemoryPlans.plan(input)
        assertEquals(0L, plan.modelScopeBytes); assertEquals(0L, plan.stepScopeBytes)
        assertNull(plan.fits); assertTrue(plan.suggestions().isEmpty())
        assertEquals(input.weights.single().bytes + MemoryPlans.HEAP_HEADROOM_BYTES, plan.totalBytes)
        assertEquals(listOf("weights", "heap"), plan.lines.map { it.section })
        assertTrue(plan.render().contains("tiny · test · ctx 512"))
    }

    @Test
    fun aPlanWithoutACostModelDoesNotSuggestAShorterContext() {
        val plan = MemoryPlans.plan(PlanInput("tiny", "test", listOf(q4k("w", 1024L * 1024)), ctx = 512), Budget.of(1L * MiB))
        assertEquals(false, plan.fits)
        assertTrue(plan.suggestions().none { it.text.startsWith("--ctx") }, plan.suggestions().toString())
        assertTrue(plan.suggestions().any { it.text.startsWith("a smaller model") })
    }

    @Test
    fun unmappedWeightsAreListedNotDropped() {
        val f = Format(FP32, TensorEncoding.Q8_0)
        val known = PlanTensor("blk.0.attn_q.weight", TensorId.parse("model.layers[0].attn.q_proj.weight"), f, 32, 34)
        val unknown = PlanTensor("blk.0.ffn_gate_exps.weight", null, f, 32, 34)
        val input = PlanInput("m", "test", listOf(known, unknown), 16)
        assertEquals(listOf("blk.0.ffn_gate_exps.weight"), input.unmappedWeights)
        assertTrue(MemoryPlans.plan(input).render().contains("unmapped tensors (kept, not identified): 1"))
    }

    @Test
    fun aPlanBuiltWithoutANameMapReportsNoUnmappedLine() {
        val f = Format(FP32, TensorEncoding.Q8_0)
        val input = PlanInput("m", "test", listOf(PlanTensor("a.weight", null, f, 32, 34), PlanTensor("b.weight", null, f, 32, 34)), 16)
        assertEquals(listOf("a.weight", "b.weight"), input.unmappedWeights)
        assertTrue(!MemoryPlans.plan(input).render().contains("unmapped tensors"))
    }

    @Test
    fun formatBytes() {
        assertEquals("512 B", MemoryPlans.formatBytes(512)); assertEquals("4 KB", MemoryPlans.formatBytes(4096))
        assertEquals("68 MB", MemoryPlans.formatBytes(68L * MiB + 100)); assertEquals("1.3 GB", MemoryPlans.formatBytes(1300L * MiB))
    }
}
