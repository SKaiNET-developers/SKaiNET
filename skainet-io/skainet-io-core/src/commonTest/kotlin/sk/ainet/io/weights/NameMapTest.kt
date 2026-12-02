package sk.ainet.io.weights

import sk.ainet.lang.tensor.TensorId
import sk.ainet.model.NameMap
import sk.ainet.model.RoleTableNameMap
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/**
 * [RoleTableNameMap] on tables declared here: every name maps to a distinct TensorId and back,
 * two formats meet in the same canonical id, unknown names are reported and never dropped
 * (SKEEP-003 M0-F4). The tables of real model families, and the check that every tensor of a
 * reference checkpoint maps, live with the families in the architecture library.
 */
class NameMapTest {

    private val topLevelGguf = mapOf("token_embd" to "model.embed_tokens", "output_norm" to "model.norm", "output" to "model.lm_head")
    private val topLevelHf = mapOf("model.embed_tokens" to "model.embed_tokens", "model.norm" to "model.norm", "lm_head" to "model.lm_head")
    private val ggufRoles = mapOf("attn_q" to "attn.q_proj", "attn_output" to "attn.o_proj", "attn_norm" to "attn_norm", "ffn_gate" to "mlp.gate_proj")
    private val hfRoles = mapOf("self_attn.q_proj" to "attn.q_proj", "self_attn.o_proj" to "attn.o_proj", "input_layernorm" to "attn_norm", "mlp.gate_proj" to "mlp.gate_proj")

    private val gguf: NameMap = RoleTableNameMap("fixture", "gguf", "blk.{N}.", topLevelGguf, ggufRoles)
    private val hf: NameMap = RoleTableNameMap("fixture", "safetensors", "model.layers.{N}.", topLevelHf, hfRoles)

    private fun ggufNames(): List<String> = buildList {
        add("token_embd.weight"); add("output_norm.weight"); add("output.weight")
        for (n in 0 until 12) {
            for (r in ggufRoles.keys) add("blk.$n.$r.weight")
            add("blk.$n.attn_q.bias")
        }
    }

    @Test
    fun everyNameMapsToADistinctIdAndBack() {
        val names = ggufNames()
        assertEquals(emptyList(), gguf.unmapped(names))
        val ids = gguf.toTensorIds(names)
        assertEquals(names.size, ids.values.filterNotNull().toSet().size, "ids must be distinct")
        for (n in names) assertEquals(n, gguf.toCheckpointName(ids[n]!!), "round trip of $n")
    }

    @Test
    fun canonicalIdsDoNotDependOnTheFormat() {
        assertEquals("model.layers[3].attn.q_proj.weight", gguf.toTensorId("blk.3.attn_q.weight")!!.canonical)
        assertEquals("model.layers[3].attn.q_proj.bias", gguf.toTensorId("blk.3.attn_q.bias")!!.canonical)
        assertEquals("model.embed_tokens.weight", gguf.toTensorId("token_embd.weight")!!.canonical)
        assertEquals("model.lm_head.weight", gguf.toTensorId("output.weight")!!.canonical)
        // the same id resolves to the other format's spelling through the other map
        val id = gguf.toTensorId("blk.3.attn_q.weight")!!
        assertEquals("model.layers.3.self_attn.q_proj.weight", hf.toCheckpointName(id))
        assertEquals(id, hf.toTensorId("model.layers.3.self_attn.q_proj.weight"))
        assertEquals("lm_head.weight", hf.toCheckpointName(TensorId.parse("model.lm_head.weight")))
    }

    @Test
    fun unknownNamesAreReportedNotDropped() {
        val names = listOf("token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate_exps.weight", "some.unknown", "blk.x.attn_q.weight", "blk.0.attn_q.scale")
        assertEquals(listOf("blk.0.ffn_gate_exps.weight", "some.unknown", "blk.x.attn_q.weight", "blk.0.attn_q.scale"), gguf.unmapped(names))
        assertEquals(6, gguf.toTensorIds(names).size)
        assertNull(gguf.toTensorIds(names)["some.unknown"])
        // ids this map has no tensor for
        assertNull(gguf.toCheckpointName(TensorId.parse("model.layers[0].attn.q_proj.weight#step=1")))
        assertNull(gguf.toCheckpointName(TensorId.parse("model.layers[0].mystery.weight")))
        assertNull(gguf.toCheckpointName(TensorId.parse("model.layers[a].attn.q_proj.weight")))
    }

    @Test
    fun legacyResolverAdapter() {
        val r = gguf.asWeightNameResolver()
        assertEquals("blk.3.attn_q.weight", r.resolve("model/layers[3]/attn", "q_proj.weight"))
        assertEquals("blk.3.attn_norm.weight", r.resolve("model/layers[3]", "attn_norm.weight"))
        assertEquals("token_embd.weight", r.resolve("model", "embed_tokens.weight"))
        assertNull(r.resolve("model/layers[3]/attn", "nope.weight"))
    }
}
