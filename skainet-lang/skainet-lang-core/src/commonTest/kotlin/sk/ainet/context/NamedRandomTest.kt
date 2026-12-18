package sk.ainet.context

import sk.ainet.lang.nn.DefaultNeuralNetworkExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertNull

/** `ctx.random(name)` and the builder's `random(name)`: sources that follow from a seed and a name. */
class NamedRandomTest {

    private val plain = DefaultNeuralNetworkExecutionContext()

    @Test
    fun a_context_knows_its_seed() {
        assertNull(plain.seed)
        assertEquals(42L, plain.withSeed(42).seed)
        assertEquals(42L, train(plain.withSeed(42)) { it.seed })
    }

    @Test
    fun a_name_gives_the_same_numbers_whatever_was_drawn_before() {
        val first = plain.withSeed(42)
        val expected = first.random("dropout.encoder").nextLong()

        val second = plain.withSeed(42)
        second.random.nextLong()
        second.random("other").nextLong()
        assertEquals(expected, second.random("dropout.encoder").nextLong())
        assertEquals(expected, second.random("dropout.encoder").nextLong())
    }

    @Test
    fun names_and_seeds_give_different_numbers() {
        val ctx = plain.withSeed(42)
        assertNotEquals(ctx.random("a").nextLong(), ctx.random("b").nextLong())
        assertNotEquals(ctx.random("a").nextLong(), plain.withSeed(43).random("a").nextLong())
    }

    @Test
    fun a_name_does_not_move_the_random_source_of_a_seeded_context() {
        val a = plain.withSeed(42)
        val b = plain.withSeed(42)
        b.random("a").nextLong()
        assertEquals(a.random.nextLong(), b.random.nextLong())
    }

    @Test
    fun a_context_without_a_seed_gives_other_numbers_on_every_call() {
        assertNotEquals(plain.random("a").nextLong(), plain.random("a").nextLong())
    }

    private fun drawn(seed: Long, extraLayer: Boolean): Pair<Long, Long> {
        var top = 0L
        var nested = 0L
        sequential<FP32, Float>(plain, seed) {
            input(3)
            if (extraLayer) dense(5)
            top = random("embedding").nextLong()
            stage("encoder") { nested = random("embedding").nextLong() }
        }
        return top to nested
    }

    @Test
    fun a_builder_gives_a_layer_name_the_numbers_of_its_path() {
        val (top, nested) = drawn(seed = 42, extraLayer = false)
        assertNotEquals(top, nested)
        assertEquals(top to nested, drawn(seed = 42, extraLayer = true))
        assertNotEquals(top, drawn(seed = 43, extraLayer = false).first)
    }
}
