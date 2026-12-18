package sk.ainet.lang.nn.dsl

import sk.ainet.lang.nn.DefaultNeuralNetworkExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.assignTensorIds
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.data.LazyFloatArrayTensorData
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int8
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** A layer without a weights block starts with Glorot uniform weights and a zero bias. */
class DefaultWeightsTest {

    private val ctx = DefaultNeuralNetworkExecutionContext()

    private fun values(model: Module<FP32, Float>): Map<String, FloatArray> =
        model.assignTensorIds("model").tensors.entries.associate { (id, tensor) ->
            id.canonical to tensor.data.copyToFloatArray()
        }

    private fun mlp(seed: Long) = sequential<FP32, Float>(ctx, seed) {
        input(3)
        dense(4)
        stage("head") { dense(4) }
        sequential { dense(4) }
    }

    @Test
    fun dense_weights_are_glorot_uniform_and_the_bias_is_zero() {
        val model = sequential<FP32, Float>(ctx, seed = 1) { input(30); dense(50) }
        val tensors = values(model)
        val weights = tensors.getValue("model.linear-1.weight")
        val limit = sqrt(6f / (30 + 50))
        assertEquals(1500, weights.size)
        assertTrue(weights.all { abs(it) <= limit }, "values stay within the Glorot limit")
        assertTrue(weights.max() > 0.9f * limit && weights.min() < -0.9f * limit, "values use the whole range")
        assertTrue(abs(weights.average()) < 0.02, "values are centred on zero")
        assertTrue(tensors.getValue("model.linear-1.bias").all { it == 0f })
    }

    @Test
    fun conv_weights_use_the_kernel_size_for_the_limit() {
        val model = sequential<FP32, Float>(ctx, seed = 1) {
            input(intArrayOf(3, 8, 8))
            conv2d(outChannels = 16, kernelSize = 3 to 3)
        }
        val weights = values(model).entries.single { it.key.endsWith(".weight") }.value
        val limit = sqrt(6f / (3 * 9 + 16 * 9))
        assertTrue(weights.all { abs(it) <= limit })
        assertTrue(weights.max() > 0.9f * limit)
    }

    @Test
    fun gru_weights_are_not_zero() {
        val model = sequential<FP32, Float>(ctx, seed = 1) { input(4); gru(3) }
        val weights = values(model).filterKeys { "weight" in it }
        assertEquals(2, weights.size)
        weights.values.forEach { w -> assertTrue(w.any { it != 0f }) }
        assertFalse(weights.values.first().contentEquals(weights.values.last().copyOf(weights.values.first().size)))
    }

    @Test
    fun the_same_seed_gives_the_same_weights() {
        val first = values(mlp(seed = 42))
        val second = values(mlp(seed = 42))
        assertEquals(first.keys, second.keys)
        first.forEach { (name, v) -> assertContentEquals(v, second.getValue(name), name) }
    }

    @Test
    fun another_seed_or_no_seed_gives_other_weights() {
        val w = "model.linear-1.weight"
        assertFalse(values(mlp(seed = 42)).getValue(w).contentEquals(values(mlp(seed = 43)).getValue(w)))
        val unseeded = { values(sequential<FP32, Float>(ctx) { input(3); dense(4) }).getValue(w) }
        assertFalse(unseeded().contentEquals(unseeded()))
    }

    @Test
    fun a_seeded_context_gives_the_same_models_in_the_same_order() {
        fun twoModels(): List<FloatArray> {
            val seeded = ctx.withSeed(11)
            return List(2) {
                values(sequential<FP32, Float>(seeded) { input(3); dense(4) }).getValue("model.linear-1.weight")
            }
        }
        val (first, second) = twoModels()
        val (firstAgain, secondAgain) = twoModels()
        assertContentEquals(first, firstAgain)
        assertContentEquals(second, secondAgain)
        assertFalse(first.contentEquals(second), "two models on one context differ")
        // A seeded context keeps its seed through a change of schedule, and can be seeded again.
        assertContentEquals(first, values(sequential<FP32, Float>(
            ctx.withSeed(11).withSchedule(sk.ainet.context.schedule.Schedule.Sequential)) { input(3); dense(4) }).getValue("model.linear-1.weight"))
        assertContentEquals(first, values(sequential<FP32, Float>(
            ctx.withSeed(5).withSeed(11)) { input(3); dense(4) }).getValue("model.linear-1.weight"))
        // An explicit model seed does not depend on the context.
        val w = "model.linear-1.weight"
        assertContentEquals(values(mlp(42)).getValue(w), values(
            sequential<FP32, Float>(ctx.withSeed(11), seed = 42) { input(3); dense(4) }).getValue(w))
    }

    @Test
    fun layers_of_one_model_differ_also_inside_nested_blocks() {
        val tensors = values(mlp(seed = 42))
        val head = tensors.getValue("model.head.linear-0.weight")
        val nested = tensors.getValue("model.sequential-3.linear-0.weight")
        assertEquals(head.size, nested.size)
        assertFalse(head.contentEquals(nested))
    }

    @Test
    fun the_order_of_reading_does_not_change_the_weights() {
        val forward = mlp(seed = 7).assignTensorIds("model").tensors.entries.toList()
        val backward = mlp(seed = 7).assignTensorIds("model").tensors.entries.toList().reversed()
        val a = forward.associate { it.key.canonical to it.value.data.copyToFloatArray() }
        val b = backward.associate { it.key.canonical to it.value.data.copyToFloatArray() }
        a.forEach { (name, v) -> assertContentEquals(v, b.getValue(name), name) }
    }

    @Test
    fun a_named_layer_keeps_its_weights_when_layers_are_added_around_it() {
        val small = sequential<FP32, Float>(ctx, seed = 42) {
            input(3)
            stage("encoder") { dense(4, id = "first") }
            dense(2, id = "head")
        }
        val large = sequential<FP32, Float>(ctx, seed = 42) {
            input(3)
            dense(3)
            stage("encoder") { dense(4, id = "first"); dense(4) }
            dense(2, id = "head")
        }
        val a = values(small)
        val b = values(large)
        assertContentEquals(a.getValue("model.encoder.first.weight"), b.getValue("model.encoder.first.weight"))
        assertContentEquals(a.getValue("model.head.weight"), b.getValue("model.head.weight"))
    }

    @Test
    fun the_same_layer_name_in_another_block_gives_other_weights() {
        val model = sequential<FP32, Float>(ctx, seed = 42) {
            input(4)
            dense(4, id = "first")
            stage("a") { dense(4, id = "first") }
            stage("b") { dense(4, id = "first") }
        }
        val weights = values(model).filterKeys { it.endsWith("first.weight") }.values.toList()
        assertEquals(3, weights.size)
        assertFalse(weights[0].contentEquals(weights[1]))
        assertFalse(weights[0].contentEquals(weights[2]))
        assertFalse(weights[1].contentEquals(weights[2]))
    }

    /** Fixed values: every platform must compute the same weights from the same seed. */
    @Test
    fun a_seed_gives_the_same_bits_on_every_platform() {
        val model = sequential<FP32, Float>(ctx, seed = 42) { input(3); dense(2) }
        val weights = values(model).getValue("model.linear-1.weight")
        assertContentEquals(EXPECTED_SEED_42.map { Float.fromBits(it) }.toFloatArray(), weights)
    }

    @Test
    fun explicit_weights_win_and_zeros_are_still_possible() {
        val model = sequential<FP32, Float>(ctx, seed = 1) {
            input(2)
            dense(2) { weights { zeros() } }
            dense(2) { weights { from(1f, 2f, 3f, 4f) } }
        }
        val tensors = values(model)
        assertTrue(tensors.getValue("model.linear-1.weight").all { it == 0f })
        assertContentEquals(floatArrayOf(1f, 2f, 3f, 4f), tensors.getValue("model.linear-2.weight"))
    }

    @Test
    fun weights_are_not_computed_before_they_are_read() {
        var filled = 0
        val data = LazyFloatArrayTensorData<FP32>(Shape(2, 2)) { filled++; it.fill(3f) }
        assertEquals(Shape(2, 2), data.shape)
        assertEquals(0, filled)
        assertEquals(3f, data[1, 1])
        assertContentEquals(floatArrayOf(3f, 3f, 3f, 3f), data.buffer)
        assertEquals(1, filled)
    }

    @Test
    fun integer_layers_keep_zero_weights() {
        val model = sequential<Int8, Byte>(ctx, seed = 1) { input(2); dense(2) }
        val weights = model.assignTensorIds("model").tensors.entries.single { it.key.canonical.endsWith(".weight") }.value
        assertEquals(0, (weights.data[0, 0] as Number).toInt())
        val error = assertFailsWith<IllegalArgumentException> {
            sequential<Int8, Byte>(ctx) { input(2); dense(2) { weights { heNormal() } } }
        }
        assertTrue("floating-point" in error.message.orEmpty())
    }

    // ---- named initializers ----

    private fun dense(rows: Int, cols: Int, seed: Long = 5, init: WeightsScope<FP32, Float>.() -> sk.ainet.lang.tensor.Tensor<FP32, Float>): FloatArray =
        values(sequential<FP32, Float>(ctx, seed) { input(cols); dense(rows) { weights { init() } } })
            .getValue("model.linear-1.weight")

    private fun std(values: FloatArray): Double {
        val mean = values.average()
        return sqrt(values.sumOf { (it - mean) * (it - mean) } / values.size)
    }

    @Test
    fun uniform_initializers_keep_their_limits() {
        val he = dense(40, 60) { heUniform() }
        assertTrue(he.all { abs(it) <= sqrt(6f / 60) } && he.max() > 0.9f * sqrt(6f / 60))
        val lecun = dense(40, 60) { lecunUniform() }
        assertTrue(lecun.all { abs(it) <= sqrt(3f / 60) } && lecun.max() > 0.9f * sqrt(3f / 60))
        val glorot = dense(40, 60) { glorotUniform() }
        assertTrue(glorot.all { abs(it) <= sqrt(6f / 100) } && glorot.max() > 0.9f * sqrt(6f / 100))
    }

    @Test
    fun normal_initializers_have_their_standard_deviation() {
        fun close(expected: Double, actual: Double) =
            assertTrue(abs(actual - expected) < 0.1 * expected, "expected about $expected, got $actual")
        close(sqrt(2.0 / 60), std(dense(40, 60) { heNormal() }))
        close(sqrt(1.0 / 60), std(dense(40, 60) { lecunNormal() }))
        close(sqrt(2.0 / 100), std(dense(40, 60) { glorotNormal() }))
    }

    @Test
    fun named_initializers_follow_the_model_seed() {
        assertContentEquals(dense(4, 6, seed = 9) { heNormal() }, dense(4, 6, seed = 9) { heNormal() })
        assertFalse(dense(4, 6, seed = 9) { heNormal() }.contentEquals(dense(4, 6, seed = 10) { heNormal() }))
    }

    @Test
    fun orthogonal_weights_have_orthonormal_rows_or_columns() {
        fun dot(m: FloatArray, cols: Int, a: Int, b: Int) = (0 until cols).sumOf { (m[a * cols + it] * m[b * cols + it]).toDouble() }
        val wide = dense(3, 5) { orthogonal() }
        for (a in 0 until 3) for (b in 0 until 3) {
            assertTrue(abs(dot(wide, 5, a, b) - if (a == b) 1.0 else 0.0) < 1e-4, "rows $a and $b")
        }
        val tall = dense(5, 3) { orthogonal(gain = 2f) }
        for (a in 0 until 3) for (b in 0 until 3) {
            val d = (0 until 5).sumOf { (tall[it * 3 + a] * tall[it * 3 + b]).toDouble() }
            assertTrue(abs(d - if (a == b) 4.0 else 0.0) < 1e-3, "columns $a and $b")
        }
    }

    @Test
    fun identity_weights_have_ones_on_the_diagonal() {
        assertContentEquals(floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f), dense(2, 3) { identity() })
        val error = assertFailsWith<IllegalArgumentException> {
            sequential<FP32, Float>(ctx) {
                input(intArrayOf(1, 4, 4))
                conv2d(outChannels = 2, kernelSize = 3 to 3) { weights { identity() } }
            }
        }
        assertTrue("2 dimensions" in error.message.orEmpty())
    }

    private companion object {
        // 0.43076405, -1.0828844, -0.24415295, -0.15249258, -0.03413237, 1.0599599
        val EXPECTED_SEED_42 = intArrayOf(
            0x3edc8d1b.toInt(), 0xbf8a9bf5.toInt(), 0xbe7a033b.toInt(), 0xbe1c2704.toInt(), 0xbd0bce62.toInt(), 0x3f87acc4.toInt(),
        )
    }
}
