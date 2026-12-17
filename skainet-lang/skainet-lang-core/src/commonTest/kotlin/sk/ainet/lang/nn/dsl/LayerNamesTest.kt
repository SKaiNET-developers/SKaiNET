package sk.ainet.lang.nn.dsl

import sk.ainet.lang.nn.DefaultNeuralNetworkExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.assignTensorIds
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** Every layer built with the DSL has its own path, and a repeated name is an error (#1673). */
class LayerNamesTest {

    private val ctx = DefaultNeuralNetworkExecutionContext()

    private fun net(content: NeuralNetworkDsl<FP32, Float>.() -> Unit): Module<FP32, Float> =
        sequential<FP32, Float>(ctx) { content() }

    private fun weights(model: Module<FP32, Float>): List<String> =
        model.assignTensorIds("model").tensors.keys.map { it.canonical }.filter { it.endsWith(".weight") }

    private fun refused(content: NeuralNetworkDsl<FP32, Float>.() -> Unit): String =
        assertFailsWith<IllegalArgumentException> { net(content) }.message.orEmpty()

    @Test
    fun unnamed_nested_blocks_are_named_after_their_position() {
        val model = net {
            input(2)
            sequential { dense(2) }
            sequential { dense(2) }
        }
        assertEquals("MLP", model.name)
        assertEquals(listOf("model.sequential-1.linear-0.weight", "model.sequential-2.linear-0.weight"), weights(model))
        assertEquals(4, model.assignTensorIds("model").tensors.size)
    }

    @Test
    fun the_rule_is_the_same_in_a_nested_block_and_in_a_stage() {
        val model = net {
            input(2)
            sequential { sequential { dense(2) }; sequential { dense(2) } }
            stage("encoder") { sequential { dense(2) }; sequential { dense(2) } }
            stage("half", FP16) { sequential { dense(2) }; dense(2) }
        }
        assertEquals(
            listOf(
                "model.sequential-1.sequential-0.linear-0.weight",
                "model.sequential-1.sequential-1.linear-0.weight",
                "model.encoder.sequential-0.linear-0.weight",
                "model.encoder.sequential-1.linear-0.weight",
                "model.half.half.sequential-0.linear-0.weight",
                "model.half.half.linear-1.weight",
            ),
            weights(model),
        )
    }

    @Test
    fun a_repeated_name_is_refused_with_every_repetition() {
        val message = refused {
            input(2)
            dense(2, "a")
            dense(2, "b")
            dense(2, "a")
            dense(2, "b")
        }
        assertTrue("'a' is used at positions 1, 3" in message, message)
        assertTrue("'b' is used at positions 2, 4" in message, message)
    }

    @Test
    fun a_repeated_name_is_refused_in_every_kind_of_block() {
        assertTrue("block 'sequential-1'" in refused { input(2); sequential { dense(2, "a"); dense(2, "a") } })
        assertTrue("block 'encoder'" in refused { input(2); stage("encoder") { dense(2, "a"); dense(2, "a") } })
        assertTrue("block 'half'" in refused { input(2); stage("half", FP16) { dense(2, "a"); dense(2, "a") } })
        assertTrue("'s'" in refused { input(2); stage("s") { dense(2) }; stage("s") { dense(2) } })
        assertTrue("'r'" in refused { input(2); activation("r") { it }; activation("r") { it } })
    }

    @Test
    fun an_id_that_equals_a_default_name_is_refused() {
        assertTrue("'linear-2'" in refused { input(2); dense(2, "linear-2"); dense(2) })
    }

    @Test
    fun the_same_name_in_different_blocks_is_fine() {
        val model = net {
            input(2)
            stage("a") { dense(2, "fc") }
            stage("b") { dense(2, "fc") }
        }
        assertEquals(listOf("model.a.fc.weight", "model.b.fc.weight"), weights(model))
    }
}
