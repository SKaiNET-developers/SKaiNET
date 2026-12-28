package sk.ainet.lang.nn.dsl

import sk.ainet.lang.nn.DefinitionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.assignTensorIds
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertFalse

/** A `randn` or `uniform` written in a `weights { }` or `bias { }` block follows the seed (#1843). */
class ExplicitInitializerSeedTest {

    private fun values(model: Module<FP32, Float>): Map<String, FloatArray> =
        model.assignTensorIds("model").tensors.entries.associate { (id, tensor) ->
            id.canonical to tensor.data.copyToFloatArray()
        }

    private fun mlp(seed: Long) = sequential<FP32, Float>(DefinitionContext(), seed) {
        input(8)
        dense(16) { weights { randn(std = 0.1f) }; bias { uniform(-0.1f, 0.1f) } }
        dense(4) { weights { uniform(-0.5f, 0.5f) }; bias { randn(std = 0.1f) } }
    }

    private fun assertSameValues(first: Map<String, FloatArray>, second: Map<String, FloatArray>) {
        kotlin.test.assertEquals(first.keys, second.keys)
        for ((name, expected) in first) assertContentEquals(expected, second.getValue(name), name)
    }

    @Test
    fun the_seed_of_the_model_decides_explicit_initializers() {
        assertSameValues(values(mlp(seed = 7)), values(mlp(seed = 7)))
        assertFalse(values(mlp(seed = 7)).getValue("model.linear-1.weight")
            .contentEquals(values(mlp(seed = 8)).getValue("model.linear-1.weight")))
    }

    @Test
    fun the_seed_of_the_context_decides_them_when_the_model_has_none() {
        fun model() = sequential<FP32, Float>(DefinitionContext().withSeed(42)) {
            input(8)
            dense(16) { weights { randn(std = 0.1f) }; bias { uniform(-0.1f, 0.1f) } }
        }
        assertSameValues(values(model()), values(model()))
    }

    @Test
    fun weights_and_bias_of_a_layer_do_not_share_their_numbers() {
        val model = sequential<FP32, Float>(DefinitionContext(), seed = 7) {
            input(4)
            dense(4) { weights { uniform() }; bias { uniform() } }
        }
        val tensors = values(model)
        val weights = tensors.getValue("model.linear-1.weight")
        val bias = tensors.getValue("model.linear-1.bias")
        assertFalse(bias.contentEquals(weights.copyOf(bias.size)))
    }

    @Test
    fun a_random_source_that_is_given_still_wins() {
        fun model(random: kotlin.random.Random) = sequential<FP32, Float>(DefinitionContext(), seed = 7) {
            input(8)
            dense(16) { weights { randn(std = 0.1f, random = random) } }
        }
        val a = values(model(kotlin.random.Random(1))).getValue("model.linear-1.weight")
        val b = values(model(kotlin.random.Random(2))).getValue("model.linear-1.weight")
        assertFalse(a.contentEquals(b))
    }
}
