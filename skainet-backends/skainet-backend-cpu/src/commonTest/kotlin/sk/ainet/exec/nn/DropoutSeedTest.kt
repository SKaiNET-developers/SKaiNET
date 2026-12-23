package sk.ainet.exec.nn

import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.withPhase
import sk.ainet.context.Phase
import sk.ainet.lang.nn.layers.Dropout
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.types.FP32
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertFalse

/** Dropout takes the random numbers of its masks from the context of the forward pass. */
class DropoutSeedTest {


    /** The outputs of [passes] training passes of one new layer on a context with [seed]. */
    private fun masks(seed: Long, name: String = "drop", passes: Int = 2, random: Random = Random.Default): List<FloatArray> {
        val layer = Dropout<FP32, Float>(p = 0.5f, name = name, random = random)
        val ctx = CpuExecutionContext.create(seed = seed).withPhase(Phase.TRAIN)
        val x = ctx.fromFloatArray<FP32, Float>(Shape(64), FP32::class, FloatArray(64) { 1f })
        return List(passes) { layer.forward(x, ctx).data.copyToFloatArray() }
    }

    @Test
    fun a_seeded_context_repeats_the_masks() {
        val first = masks(seed = 42)
        val second = masks(seed = 42)
        assertContentEquals(first[0], second[0])
        assertContentEquals(first[1], second[1])
    }

    @Test
    fun each_pass_gets_another_mask() {
        val run = masks(seed = 42)
        assertFalse(run[0].contentEquals(run[1]))
    }

    @Test
    fun another_seed_or_another_name_gives_other_masks() {
        val reference = masks(seed = 42)[0]
        assertFalse(reference.contentEquals(masks(seed = 43)[0]))
        assertFalse(reference.contentEquals(masks(seed = 42, name = "other")[0]))
    }

    @Test
    fun a_random_source_of_your_own_is_used_as_given() {
        assertContentEquals(masks(seed = 1, random = Random(7))[0], masks(seed = 2, random = Random(7))[0])
    }
}
