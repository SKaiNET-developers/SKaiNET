package sk.ainet.model

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * The registry mechanism, exercised with families declared here. The engine ships none: which
 * models exist is knowledge of the architecture library that runs them.
 */
class ModelFamilyRegistryTest {

    private fun gguf(arch: String) = InMemoryCheckpointView(ModelFormat.GGUF, mapOf("general.architecture" to arch))
    private fun hf(modelType: String) = InMemoryCheckpointView(ModelFormat.SAFETENSORS, mapOf("model_type" to modelType))

    private val alphaGguf: NameMap = RoleTableNameMap("alpha", "gguf", "blk.{N}.", mapOf("embd" to "model.embed"), mapOf("w" to "proj"))
    private val alphaHf: NameMap = RoleTableNameMap("alpha", "safetensors", "layers.{N}.", mapOf("embed" to "model.embed"), mapOf("weight_a" to "proj"))

    private val alpha = object : ModelFamilyDescriptor {
        override val family = "alpha"
        override val architectures = setOf("alpha", "alpha2", "alpha-mini")
        override fun nameMap(format: ModelFormat): NameMap? = when (format) {
            ModelFormat.GGUF -> alphaGguf
            ModelFormat.SAFETENSORS -> alphaHf
            ModelFormat.ONNX -> null
        }
    }
    private val beta = object : ModelFamilyDescriptor {
        override val family = "beta"
        override val architectures = setOf("beta")
    }
    private val registry = ModelFamilyRegistry.of(alpha, beta)

    @Test
    fun `gguf architecture resolves to the family and variant`() {
        val id = registry.identify(gguf("alpha2"))
        assertEquals(ModelIdentity(ModelFormat.GGUF, "alpha2", "alpha", "alpha2"), id)
        assertEquals("alpha/alpha2", id.label)
    }

    @Test
    fun `architecture equal to the family has no variant`() {
        val id = registry.identify(gguf("alpha"))
        assertEquals("alpha", id.family)
        assertNull(id.variant)
    }

    @Test
    fun `hugging face model_type is matched case-insensitively`() {
        val id = registry.identify(hf("Alpha2"))
        assertEquals("alpha", id.family)
        assertEquals("alpha2", id.variant)
        assertSame(alphaHf, registry.nameMapFor(id))
    }

    @Test
    fun `the name map follows the family and the format`() {
        assertSame(alphaGguf, registry.nameMapFor(registry.identify(gguf("alpha-mini"))))
        assertSame(alphaHf, registry.nameMapFor(registry.identify(hf("alpha"))))
        assertNull(registry.nameMapFor(registry.identify(InMemoryCheckpointView(ModelFormat.ONNX, mapOf("architecture" to "alpha")))))
        assertNull(registry.nameMapFor(registry.identify(gguf("beta"))), "a family may have no name map")
    }

    @Test
    fun `unknown architecture falls back to itself as family with no descriptor`() {
        val id = registry.identify(gguf("whisper"))
        assertEquals("whisper", id.family)
        assertNull(id.variant)
        assertNull(registry.descriptorFor(id))
        assertNull(registry.nameMapFor(id))
    }

    @Test
    fun `the empty registry knows no family`() {
        val empty = ModelFamilyRegistry.empty
        assertTrue(empty.families.isEmpty())
        val id = empty.identify(gguf("Alpha2"))
        assertEquals(ModelIdentity(ModelFormat.GGUF, "Alpha2", "alpha2", null), id)
        assertNull(empty.descriptorFor(id))
        assertNull(empty.nameMapFor(id))
    }

    @Test
    fun `missing architecture identifies as unknown`() {
        val id = registry.identify(InMemoryCheckpointView(ModelFormat.ONNX))
        assertEquals(ModelFamilyRegistry.UNKNOWN_ARCHITECTURE, id.architecture)
    }

    @Test
    fun `plus composes immutably and later descriptors win per family`() {
        val whisper = object : ModelFamilyDescriptor {
            override val family = "whisper"
            override val architectures = setOf("whisper")
        }
        val composed = registry + whisper
        assertNotNull(composed.descriptorFor(composed.identify(gguf("whisper"))))
        assertNull(registry.descriptorForFamily("whisper"), "the original registry must be untouched")

        val alpha2 = object : ModelFamilyDescriptor {
            override val family = "alpha"
            override val architectures = setOf("alpha", "my-alpha")
        }
        val replaced = composed + alpha2
        assertSame(alpha2, replaced.descriptorForArchitecture("my-alpha"))
        assertEquals(composed.families.size, replaced.families.size)
        assertEquals(listOf("alpha", "beta"), (ModelFamilyRegistry.empty + listOf(alpha, beta)).families)
    }

    @Test
    fun `two families claiming one architecture is rejected`() {
        val a = object : ModelFamilyDescriptor { override val family = "a"; override val architectures = setOf("x") }
        val b = object : ModelFamilyDescriptor { override val family = "b"; override val architectures = setOf("X") }
        assertFailsWith<IllegalArgumentException> { ModelFamilyRegistry.of(a, b) }
    }
}
