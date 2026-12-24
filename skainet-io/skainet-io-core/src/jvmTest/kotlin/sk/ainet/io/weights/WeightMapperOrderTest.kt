package sk.ainet.io.weights

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.nn.Linear
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.Sequential
import sk.ainet.lang.nn.topology.parameterIds
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * The order of the tensors in a checkpoint must not decide which parameter gets which tensor
 * (#1729). Two 2x2 layers: `alpha` scales the first coordinate, `beta` swaps the two, so
 * `[1, 3]` becomes `[3, 2]`. With the weights swapped it becomes `[6, 1]`.
 */
class WeightMapperOrderTest {

    private val cpu = CpuExecutionContext()

    private fun matrix(vararg values: Float): Tensor<FP32, Float> =
        cpu.fromFloatArray(Shape(2, 2), FP32::class, values)

    private val scale = floatArrayOf(2f, 0f, 0f, 1f)
    private val swap = floatArrayOf(0f, 1f, 1f, 0f)

    private fun model(first: String = "alpha", second: String = "beta"): Sequential<FP32, Float> =
        Sequential(Linear(2, 2, first, matrix(0f, 0f, 0f, 0f)), Linear(2, 2, second, matrix(0f, 0f, 0f, 0f)))

    private fun weight(name: String, values: FloatArray) = WeightTensor(name, listOf(2, 2), matrix(*values))

    private fun evaluate(model: Module<FP32, Float>): List<Float> {
        val y = model.forward(cpu.fromFloatArray(Shape(1, 2), FP32::class, floatArrayOf(1f, 3f)), cpu)
        return listOf(y.data[0, 0], y.data[0, 1])
    }

    /** Both orders of `tensors`. */
    private fun <T> orders(tensors: List<T>): List<List<T>> = listOf(tensors, tensors.reversed())

    @Test
    fun aTensorNamedLikeItsParameterGoesToItInEitherOrder() {
        for (tensors in orders(listOf(weight("alpha.weight", scale), weight("beta.weight", swap)))) {
            val model = model()
            val result = WeightMapper.applyWeights(model, tensors)
            WeightMapper.validateAllParametersMapped(result)
            assertEquals(listOf(3f, 2f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    @Test
    fun aTensorWhoseNameEndsWithTheParameterNameGoesToItInEitherOrder() {
        for (tensors in orders(listOf(weight("module.alpha.weight", scale), weight("module/beta.weight", swap)))) {
            val model = model()
            WeightMapper.validateAllParametersMapped(WeightMapper.applyWeights(model, tensors))
            assertEquals(listOf(3f, 2f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    @Test
    fun aResolverDecidesInEitherOrder() {
        val resolver = object : WeightNameResolver {
            override fun resolve(modulePath: String, paramName: String): String? =
                mapOf("alpha.weight" to "first", "beta.weight" to "second")[paramName]
        }
        val config = MappingConfig(usePathBasedMatching = false, fallbackToShapeMatching = false, nameResolver = resolver)
        for (tensors in orders(listOf(weight("first", scale), weight("second", swap)))) {
            val model = model()
            WeightMapper.validateAllParametersMapped(WeightMapper.applyWeights(model, tensors, config))
            assertEquals(listOf(3f, 2f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    @Test
    fun aModelPathDecidesInEitherOrder() {
        for (tensors in orders(listOf(weight("model.0.conv.weight", scale), weight("model.1.conv.weight", swap)))) {
            val model = model("model.0", "model.1")
            WeightMapper.validateAllParametersMapped(WeightMapper.applyWeights(model, tensors))
            assertEquals(listOf(3f, 2f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    @Test
    fun aNameIsNotTakenByAnotherParameterOfTheSameShape() {
        // alpha comes first and has no tensor of its name; it must not take the one named for beta.
        for (tensors in orders(listOf(weight("beta.weight", swap), weight("unnamed", scale)))) {
            val model = model()
            WeightMapper.validateAllParametersMapped(WeightMapper.applyWeights(model, tensors))
            assertEquals(listOf(3f, 2f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    @Test
    fun theOnlyTensorOfAShapeGoesToTheOnlyParameterOfThatShape() {
        fun zeros(rows: Int, columns: Int) = cpu.fromFloatArray<FP32, Float>(Shape(rows, columns), FP32::class, FloatArray(rows * columns))
        val wide = WeightTensor("w_17", listOf(3, 2), cpu.fromFloatArray<FP32, Float>(Shape(3, 2), FP32::class, floatArrayOf(1f, 0f, 0f, 1f, 1f, 1f)))
        val narrow = WeightTensor("w_4", listOf(2, 3), cpu.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(0f, 0f, 1f, 1f, 0f, 0f)))
        for (tensors in orders(listOf(wide, narrow))) {
            val model = Sequential(Linear(2, 3, "up", zeros(3, 2)), Linear(3, 2, "down", zeros(2, 3)))
            val result = WeightMapper.applyWeights(model, tensors)
            WeightMapper.validateAllParametersMapped(result)
            // [1, 3] -> [1, 3, 4] -> [4, 1]
            assertEquals(listOf(4f, 1f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    @Test
    fun twoTensorsOfOneShapeWithoutUsableNamesAreReportedAndNothingIsChanged() {
        for (tensors in orders(listOf(weight("w_17", scale), weight("w_4", swap)))) {
            val model = model()
            val before = model.modules.map { (it as Linear<FP32, Float>).params.single().value }

            val result = WeightMapper.applyWeights(model, tensors)

            assertEquals(0, result.mapped)
            assertEquals(2, result.total)
            assertEquals(2, result.ambiguousParams.size)
            for ((line, parameter) in result.ambiguousParams.zip(listOf("alpha.weight", "beta.weight"))) {
                assertTrue(parameter in line && "shape=[2, 2]" in line && "w_17" in line && "w_4" in line, line)
            }
            val after = model.modules.map { (it as Linear<FP32, Float>).params.single().value }
            assertTrue(before.zip(after).all { (a, b) -> a === b }, "a parameter was changed")

            val error = assertFailsWith<IllegalArgumentException> { WeightMapper.validateAllParametersMapped(result) }
            assertTrue("alpha.weight" in error.message!! && "w_17" in error.message!! && "IN_ORDER" in error.message!!, error.message)
        }
    }

    @Test
    fun oneTensorForTwoParametersOfItsShapeIsAmbiguousToo() {
        val model = model()
        val result = WeightMapper.applyWeights(model, listOf(weight("w_17", scale)))
        assertEquals(0, result.mapped)
        assertEquals(2, result.ambiguousParams.size)
        assertFailsWith<IllegalArgumentException> { WeightMapper.validateAllParametersMapped(result) }
        assertEquals(listOf(0f, 0f), evaluate(model))
    }

    @Test
    fun inOrderTakesTheTensorsAsTheyAreListed() {
        val config = MappingConfig(ambiguousShapeMatch = AmbiguousShapeMatch.IN_ORDER)
        val outputs = orders(listOf(weight("w_17", scale), weight("w_4", swap))).map { tensors ->
            val model = model()
            WeightMapper.validateAllParametersMapped(WeightMapper.applyWeights(model, tensors, config))
            evaluate(model)
        }
        // The caller vouches for the order: the reversed list gives the swapped model.
        assertEquals(listOf(listOf(3f, 2f), listOf(6f, 1f)), outputs)
    }

    @Test
    fun aMissingTensorIsStillReportedAsMissing() {
        val model = Sequential(Linear(2, 2, "alpha", matrix(0f, 0f, 0f, 0f)), Linear(2, 3, "gamma", cpu.fromFloatArray(Shape(3, 2), FP32::class, FloatArray(6))))
        val result = WeightMapper.applyWeights(model, listOf(weight("alpha.weight", scale)))
        assertEquals(1, result.mapped)
        assertTrue(result.ambiguousParams.isEmpty())
        assertContentEquals(listOf("FeedForwardNetwork/gamma/gamma.weight shape=[3, 2]"), result.missingParams)
        assertFailsWith<IllegalArgumentException> { WeightMapper.validateAllParametersMapped(result) }
    }

    /** `alpha` and `beta` under one layer `model.0`, as a module path `.../model.0/alpha`. */
    private fun modelUnderOneLayer(): Sequential<FP32, Float> = Sequential(
        Linear(2, 2, "alpha", matrix(0f, 0f, 0f, 0f)),
        Linear(2, 2, "beta", matrix(0f, 0f, 0f, 0f)),
        name = "model.0",
    )

    @Test
    fun twoNamedLayersUnderOneModelPathKeepTheirTensorsInEitherOrder() {
        for (tensors in orders(listOf(weight("model.0.alpha.weight", scale), weight("model.0.beta.weight", swap)))) {
            val model = modelUnderOneLayer()
            WeightMapper.validateAllParametersMapped(WeightMapper.applyWeights(model, tensors))
            assertEquals(listOf(3f, 2f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    @Test
    fun twoTensorsOfOneShapeUnderOneModelPathWithoutUsableNamesAreReported() {
        for (tensors in orders(listOf(weight("model.0.w_17", scale), weight("model.0.w_4", swap)))) {
            val model = modelUnderOneLayer()
            val result = WeightMapper.applyWeights(model, tensors)
            assertEquals(0, result.mapped)
            assertEquals(2, result.ambiguousParams.size, result.ambiguousParams.toString())
            assertFailsWith<IllegalArgumentException> { WeightMapper.validateAllParametersMapped(result) }
            assertEquals(listOf(0f, 0f), evaluate(model))
        }
    }

    @Test
    fun theSameParameterNameUnderTwoModelPathsIsToldApartByThePath() {
        // conv.weight twice: the name alone does not single out a tensor, the layer does.
        for (tensors in orders(listOf(weight("model.0.conv.weight", scale), weight("model.1.conv.weight", swap)))) {
            val model = Sequential(
                Sequential(Linear(2, 2, "conv", matrix(0f, 0f, 0f, 0f)), name = "model.0"),
                Sequential(Linear(2, 2, "conv", matrix(0f, 0f, 0f, 0f)), name = "model.1"),
            )
            WeightMapper.validateAllParametersMapped(WeightMapper.applyWeights(model, tensors))
            assertEquals(listOf(3f, 2f), evaluate(model), "order ${tensors.map { it.name }}")
        }
    }

    private fun <T> permutations(items: List<T>): List<List<T>> =
        if (items.size <= 1) listOf(items)
        else items.indices.flatMap { i -> permutations(items - items[i]).map { listOf(items[i]) + it } }

    /**
     * Whatever the names are, every order of the same tensors must give the same result: the same
     * tensor for every parameter, or the same refusal. Five equal-shaped layers, two of them under
     * one `model.*` layer and one under another.
     */
    @Test
    fun noOrderOfTheTensorsChangesTheResult() {
        fun layer(name: String) = Linear<FP32, Float>(2, 2, name, matrix(0f, 0f, 0f, 0f))
        fun build() = Sequential(
            Sequential(layer("alpha"), layer("beta"), name = "model.0"),
            Sequential(layer("conv"), name = "model.1"),
            layer("gamma"),
            layer("delta"),
        )
        fun parameters(module: Module<FP32, Float>): List<sk.ainet.lang.nn.topology.ModuleParameter<FP32, Float>> =
            ((module as? Linear<FP32, Float>)?.params ?: emptyList()) + module.modules.flatMap { parameters(it) }

        val nameSets = listOf(
            listOf("model.0.alpha.weight", "model.0.beta.weight", "model.1.conv.weight", "gamma.weight", "delta.weight"),
            listOf("model.0.alpha.weight", "model.0.beta.weight", "model.1.conv.weight", "w_1", "w_2"),
            listOf("model.0.w_1", "model.0.w_2", "model.1.conv.weight", "gamma.weight", "delta.weight"),
            listOf("model.0.alpha.weight", "model.0.w_2", "model.1.w_3", "net.gamma.weight", "w_5"),
            listOf("w_1", "w_2", "w_3", "w_4", "w_5"),
            listOf("alpha.weight", "beta.weight", "conv.weight", "gamma.weight", "delta.weight"),
            listOf("model.0.alpha.weight", "model.1.conv.weight", "gamma.weight"),
            listOf("model.0.alpha.weight", "model.0.beta.weight", "model.0.extra.weight", "model.1.conv.weight", "x.gamma.weight"),
        )
        for (names in nameSets) {
            val tensors = names.map { weight(it, scale) }
            val outcomes = permutations(tensors).map { order ->
                val model = build()
                val result = WeightMapper.applyWeights(model, order)
                val assigned = parameters(model).map { p -> tensors.firstOrNull { it.tensor === p.value }?.name }
                Triple(result.mapped, result.ambiguousParams.size, assigned)
            }.toSet()
            assertEquals(1, outcomes.size, "names $names give different results in different orders: $outcomes")
        }
    }

    @Test
    fun tensorsNamedByTheTensorIdsOfTheModelGoToTheirParametersInEveryOrder() {
        fun layer(name: String) = Linear<FP32, Float>(2, 2, name, matrix(0f, 0f, 0f, 0f))
        fun build() = Sequential(Sequential(layer("a"), layer("b"), name = "encoder"), Sequential(layer("a"), layer("b"), name = "decoder"), name = "net")
        val ids = build().parameterIds().map { it.first.canonical }
        assertEquals(listOf("net.encoder.a.weight", "net.encoder.b.weight", "net.decoder.a.weight", "net.decoder.b.weight"), ids)

        // with the root, without it, and behind a prefix of the file's own
        for (naming in listOf<(String) -> String>({ it }, { it.removePrefix("net.") }, { "module.$it" }, { it.replace('.', '/') })) {
            val tensors = ids.map { weight(naming(it), scale) }
            for (order in permutations(tensors)) {
                val model = build()
                val result = WeightMapper.applyWeights(model, order)
                WeightMapper.validateAllParametersMapped(result)
                val assigned = model.parameterIds().map { (_, p) -> tensors.first { it.tensor === p.value }.name }
                assertEquals(tensors.map { it.name }, assigned)
            }
        }
    }

    @Test
    fun theTensorNamedExactlyLikeThePathWinsOverOneThatOnlyEndsWithIt() {
        for (tensors in orders(listOf(weight("alpha.weight", scale), weight("other.alpha.weight", swap), weight("beta.weight", swap)))) {
            val model = model()
            val result = WeightMapper.applyWeights(model, tensors)
            WeightMapper.validateAllParametersMapped(result)
            assertEquals(listOf(3f, 2f), evaluate(model))
            assertEquals(listOf("other.alpha.weight shape=[2, 2]"), result.unusedTensors)
        }
    }

    @Test
    fun aLayerUsedTwiceIsOneParameter() {
        val shared = Linear<FP32, Float>(2, 2, "shared", matrix(0f, 0f, 0f, 0f))
        val model = Sequential(shared, shared)
        val result = WeightMapper.applyWeights(model, listOf(weight("shared.weight", scale)))
        assertEquals(1, result.total)
        WeightMapper.validateAllParametersMapped(result)
        assertEquals(listOf(4f, 3f), evaluate(model))
    }
}
