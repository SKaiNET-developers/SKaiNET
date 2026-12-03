
package sk.ainet.apps.plan

import sk.ainet.lang.memory.Format
import sk.ainet.lang.memory.plan.Budget
import sk.ainet.lang.memory.plan.MemoryPlans
import sk.ainet.lang.memory.plan.CostScope
import sk.ainet.lang.memory.plan.RuntimeCost
import sk.ainet.lang.memory.plan.RuntimeCostAlternative
import sk.ainet.lang.memory.plan.RuntimeCostModel
import sk.ainet.lang.memory.plan.PlanInput
import sk.ainet.lang.memory.plan.PlanTensor
import sk.ainet.lang.memory.plan.PlannerProfile
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.storage.TensorEncoding
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class SkainetPlanTest {

    @Test
    fun parsesSizes() {
        assertEquals(1L shl 30, parseBytes("1G")); assertEquals((1.3 * (1L shl 30)).toLong(), parseBytes("1.3G"))
        assertEquals(900L shl 20, parseBytes("900M")); assertEquals(900L shl 20, parseBytes("900MB"))
        assertEquals(64L shl 10, parseBytes("64k")); assertEquals(123456L, parseBytes("123456"))
        assertFailsWith<IllegalArgumentException> { parseBytes("lots") }
    }

    @Test
    fun globMatching() {
        val re = globToRegex("model.layers[3].*")
        assertTrue(re.matches("model.layers[3].attn.q_proj.weight"))
        assertTrue(!re.matches("model.layers[13].attn.q_proj.weight"))
        assertTrue(globToRegex("*.weight").matches("model.norm.weight"))
        assertTrue(globToRegex("model.layers[?].attn.*").matches("model.layers[7].attn.k_proj.bias"))
    }

    @Test
    fun listRendersIdFormatShapeAndSourceName() {
        val f = Format(FP32, TensorEncoding.Q4_K)
        val w = PlanTensor("blk.3.attn_q.weight", TensorId.parse("model.layers[3].attn.q_proj.weight"), f, 2048L * 2048, f.physicalBytes(2048L * 2048)!!)
        val other = PlanTensor("blk.4.attn_q.weight", TensorId.parse("model.layers[4].attn.q_proj.weight"), f, 2048L * 2048, f.physicalBytes(2048L * 2048)!!)
        val plan = MemoryPlans.plan(PlanInput("m", "llama", listOf(w, other), 2048), Budget.of(1300L shl 20))
        val out = renderList(plan, "model.layers[3].*")
        assertTrue(out.contains("tensors matching 'model.layers[3].*': 1"), out)
        assertTrue(out.contains("model.layers[3].attn.q_proj.weight"), out)
        assertTrue(out.contains("Float32/Q4_K"), out)
        assertTrue(out.contains("← blk.3.attn_q.weight"), out)
        assertTrue(!out.contains("layers[4]"), out)
    }

    @Test
    fun profileFlagSelectsTheDeviceRules() {
        assertEquals(PlannerProfile.MOBILE_2GB, profileFor("mobile"))
        assertEquals(PlannerProfile.DESKTOP, profileFor("desktop"))
        assertEquals(PlannerProfile.NATIVE, profileFor("native"))
        assertEquals(PlannerProfile.BROWSER, profileFor("browser"))
        assertEquals(null, profileFor("none"), "no profile means the plan's own defaults, as before")
    }

    @Test
    fun theProfiledPlanPrintsItsRulesAboveTheTable() {
        // #1039: a plan printed months later has to say which rules produced it.
        val f = Format(FP32, TensorEncoding.Q4_K)
        val w = PlanTensor("blk.0.attn_q.weight", null, f, 600L * (1 shl 20) / 144 * 256, 600L shl 20)
        // A cost model as an architecture library would pass it: a cache with a cheaper variant.
        fun cache(bytesPerToken: Long, cheaper: RuntimeCostAlternative? = null) = object : RuntimeCostModel {
            override fun costs(ctx: Int) = listOf(RuntimeCost("cache", "ctx $ctx", bytesPerToken * ctx, CostScope.MODEL))
            override fun cheaper() = cheaper
        }
        val runtime = cache(64L * 1024, RuntimeCostAlternative("compressed cache", "--cache compressed", cache(16L * 1024)))
        val input = PlanInput("m", "llama", listOf(w), ctx = 8192, runtime = runtime)

        val mobile = PlannerProfile.MOBILE_2GB.plan(input, availableBytes = 2048L shl 20).render()
        assertTrue(mobile.startsWith("profile mobile-2gb"), mobile)
        assertTrue(mobile.contains("cheaper variant over 80.0%"), mobile)
        assertTrue(mobile.contains("note: switched to compressed cache"), "a tight mobile plan takes the cheaper variant:\n$mobile")

        val desktop = PlannerProfile.DESKTOP.plan(input, availableBytes = 2048L shl 20).render()
        assertTrue(desktop.startsWith("profile desktop"), desktop)
        assertTrue(!desktop.contains("switched"), "the desktop profile keeps today's behaviour:\n$desktop")
    }
}
