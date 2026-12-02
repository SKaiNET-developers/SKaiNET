package sk.ainet.io.gguf

import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.model.ModelFamilyDescriptor
import sk.ainet.model.ModelFamilyRegistry
import sk.ainet.model.ModelFormat
import sk.ainet.model.NameMap
import sk.ainet.model.RoleTableNameMap
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * The reader side of name mapping on real files: `nameMap(registry)` finds the map of the file's
 * architecture and `tensorIds(map)` translates every tensor with zero unmapped names.
 *
 * The engine ships no families, so the registry and its role table are declared here as a
 * fixture; the tables of real families are owned and tested by the architecture library.
 * Fixture-gated like the tokenizer fixture tests: looks for the reference GGUFs in
 * `-Dskainet.test.fixturesDir` (default `build/test-fixtures` of skainet-io-core, where
 * `downloadQwenTokenizerFixtures` puts `Qwen2.5-0.5B-Instruct-Q8_0.gguf`) and prints `[skip]`
 * when a file is absent.
 */
class GgufNameMapFixtureTest {

    private val fixturesDir: File = File(
        System.getProperty("skainet.test.fixturesDir") ?: "../skainet-io-core/build/test-fixtures",
    )

    /** The per-layer roles llama.cpp's converter emits for the reference decoder checkpoints. */
    private val fixtureMap: NameMap = RoleTableNameMap(
        family = "fixture", format = "gguf", layerPrefix = "blk.{N}.",
        topLevel = mapOf("token_embd" to "model.embed_tokens", "output_norm" to "model.norm", "output" to "model.lm_head", "rope_freqs" to "model.rope_freqs"),
        layerRoles = mapOf(
            "attn_q" to "attn.q_proj", "attn_k" to "attn.k_proj", "attn_v" to "attn.v_proj", "attn_output" to "attn.o_proj",
            "attn_q_norm" to "attn.q_norm", "attn_k_norm" to "attn.k_norm",
            "attn_norm" to "attn_norm", "ffn_norm" to "ffn_norm",
            "post_attention_norm" to "post_attention_norm", "post_ffw_norm" to "post_ffw_norm",
            "ffn_gate" to "mlp.gate_proj", "ffn_up" to "mlp.up_proj", "ffn_down" to "mlp.down_proj",
        ),
    )

    private val registry = ModelFamilyRegistry.of(object : ModelFamilyDescriptor {
        override val family = "fixture"
        override val architectures = setOf("qwen2", "llama", "gemma3")
        override fun nameMap(format: ModelFormat): NameMap? = fixtureMap.takeIf { format == ModelFormat.GGUF }
    })

    private fun check(fileName: String, expectedArchitecture: String) {
        val f = File(fixturesDir, fileName)
        if (!f.isFile) { println("[skip] $fileName not present in $fixturesDir"); return }
        JvmRandomAccessSource.open(f).use { src ->
            val reader = StreamingGGUFReader.open(src)
            assertEquals(expectedArchitecture, reader.fields["general.architecture"])
            assertNull(reader.nameMap(ModelFamilyRegistry.empty), "the engine knows no family on its own")
            val map = assertNotNull(reader.nameMap(registry), "name map for $expectedArchitecture")
            val names = reader.tensors.map { it.name }
            assertEquals(emptyList(), map.unmapped(names), "$fileName: unmapped tensor names")
            val ids = reader.tensorIds(map)
            assertEquals(names.size, ids.values.filterNotNull().toSet().size, "$fileName: distinct ids")
            assertTrue(reader.tensorIds(null).values.all { it == null })
            assertTrue(names.isNotEmpty())
            println("[ok] $fileName: ${names.size} tensors → TensorIds (${map.family}/${map.format})")
        }
    }

    @Test fun qwen25_05b() = check("Qwen2.5-0.5B-Instruct-Q8_0.gguf", "qwen2")
    @Test fun llama32_1b() = check("Llama-3.2-1B-Instruct-Q4_K_M.gguf", "llama")
    @Test fun gemma3_1b() = check("gemma-3-1b-it-Q4_K_M.gguf", "gemma3")
}
