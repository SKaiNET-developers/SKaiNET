package sk.ainet.lang.nn.dsl

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.data.LazyFloatArrayTensorData
import sk.ainet.lang.tensor.data.TensorData
import sk.ainet.lang.types.BF16
import sk.ainet.lang.types.DType
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.reflect.KClass

// Initial weights of a layer.
//
// A layer that sets no weights gets Glorot uniform weights and a zero bias. The values are computed
// on first read (see LazyFloatArrayTensorData), so a model that loads its weights from a file pays
// nothing for them.
//
// A model takes its seed from sequential(ctx, seed) or, without one, from the random source of its
// context (ExecutionContext.random, seeded by withSeed). Every layer derives its own seed from the
// model seed and its path in the model, such as "encoder.linear-0", as in the ids of its tensors. The values of a layer therefore
// depend on the model seed and on where the layer sits, never on which layer is built or read first.
// A layer keeps its values when other layers are added or removed, as long as its path stays the
// same: a default name carries the position of the layer in its block, a name you give does not.

/**
 * The seeds of one model. [seed] gives the seed of the model and is asked once, when the first layer
 * is built: a model with an explicit seed returns it, any other model draws one from its context.
 */
internal class ParameterSeeds(seed: () -> Long) {
    private val root: Long by lazy(LazyThreadSafetyMode.NONE, seed)

    /** The seed of the layer at [path], the names from the model down to the layer joined by ".". */
    fun of(path: String): Long = mixSeed(root, hashPath(path))
}

/** FNV-1a over the UTF-16 units of [path]; the same on every platform, unlike `String.hashCode`. */
internal fun hashPath(path: String): Long {
    var h = -0x340d631b7bdddcdbL
    for (c in path) {
        h = (h xor c.code.toLong()) * 0x100000001b3L
    }
    return h
}

/** SplitMix64 over [seed] and [index]: nearby inputs give unrelated seeds. */
internal fun mixSeed(seed: Long, index: Long): Long {
    var z = seed + (index + 1) * -0x61c8864680b583ebL
    z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L
    z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L
    return z xor (z ushr 31)
}

/** Number of inputs and outputs of one unit, for weights in shape `[out, in, kernel...]`. */
internal class Fans(val fanIn: Int, val fanOut: Int)

internal fun fansOf(shape: Shape): Fans {
    val d = shape.dimensions
    return when (d.size) {
        0 -> Fans(1, 1)
        1 -> Fans(d[0], d[0])
        else -> {
            var field = 1
            for (i in 2 until d.size) field *= d[i]
            Fans(fanIn = d[1] * field, fanOut = d[0] * field)
        }
    }
}

private fun isFloatArrayBacked(dtype: KClass<*>): Boolean =
    dtype == FP32::class || dtype == FP16::class || dtype == BF16::class

/** A tensor whose values [fill] computes on first read, or `null` for a dtype without float storage. */
internal fun <T : DType, V> lazyFloats(
    executionContext: ExecutionContext,
    shape: Shape,
    dtype: KClass<T>,
    fill: (FloatArray) -> Unit,
): Tensor<T, V>? {
    if (!isFloatArrayBacked(dtype)) return null
    @Suppress("UNCHECKED_CAST")
    val data = LazyFloatArrayTensorData<T>(shape, fill) as TensorData<T, V>
    return executionContext.fromData(data, dtype)
}

/**
 * The weights of a layer that sets none: Glorot uniform for float dtypes. Other dtypes keep the zero
 * placeholder, because a random start has no meaning for quantized or integer weights.
 */
internal fun <T : DType, V> defaultWeights(
    executionContext: ExecutionContext,
    shape: Shape,
    dtype: KClass<T>,
    seed: Long,
): Tensor<T, V> {
    val fans = fansOf(shape)
    val limit = sqrt(6.0 / (fans.fanIn + fans.fanOut))
    return lazyFloats(executionContext, shape, dtype) { fillUniform(it, limit, Random(seed)) }
        ?: executionContext.placeholder(shape, dtype)
}

// The values are computed in Double and rounded once, so every platform gets the same floats
// (Kotlin/JS would otherwise keep intermediate Float results at double precision).

private fun fillUniform(values: FloatArray, limit: Double, random: Random) {
    for (i in values.indices) {
        values[i] = ((random.nextBits(24) / 16777216.0 * 2.0 - 1.0) * limit).toFloat()
    }
}

private fun fillNormal(values: FloatArray, std: Double, random: Random) {
    var i = 0
    while (i < values.size) {
        // Box-Muller: two uniform values give two normal values.
        val radius = sqrt(-2.0 * ln(1.0 - random.nextDouble()))
        val angle = 2.0 * PI * random.nextDouble()
        values[i++] = (radius * cos(angle) * std).toFloat()
        if (i < values.size) values[i++] = (radius * sin(angle) * std).toFloat()
    }
}

/**
 * Fills [values], a `rows x cols` matrix in row order, with orthonormal rows (or columns, when there
 * are more rows than columns), scaled by [gain].
 */
private fun fillOrthogonal(values: FloatArray, rows: Int, cols: Int, gain: Double, random: Random) {
    val count = minOf(rows, cols)   // number of orthonormal vectors
    val length = maxOf(rows, cols)  // length of each
    val normal = FloatArray(count * length).also { fillNormal(it, 1.0, random) }
    val vectors = Array(count) { v -> DoubleArray(length) { normal[v * length + it].toDouble() } }
    for (v in 0 until count) {
        val current = vectors[v]
        // Remove the part that lies along the earlier vectors. Twice, to keep rounding errors small.
        repeat(2) {
            for (earlier in 0 until v) {
                val other = vectors[earlier]
                var dot = 0.0
                for (k in 0 until length) dot += current[k] * other[k]
                for (k in 0 until length) current[k] -= dot * other[k]
            }
        }
        var norm = 0.0
        for (k in 0 until length) norm += current[k] * current[k]
        norm = sqrt(norm)
        for (k in 0 until length) current[k] /= norm
    }
    for (r in 0 until rows) {
        for (c in 0 until cols) {
            val value = if (rows <= cols) vectors[r][c] else vectors[c][r]
            values[r * cols + c] = (value * gain).toFloat()
        }
    }
}

/** The random source of a `weights { }` block: seeded by the model when the layer is built by the DSL. */
internal fun WeightsScope<*, *>.scopeRandom(): Random =
    (this as? WeightsScopeImpl<*, *>)?.random ?: executionContext.random

private fun <T : DType, V> WeightsScope<T, V>.lazyWeights(name: String, fill: (FloatArray) -> Unit): Tensor<T, V> =
    requireNotNull(lazyFloats(executionContext, shape, dtype, fill)) {
        "$name needs a floating-point dtype, but the layer has ${dtype.simpleName}"
    }

/**
 * Glorot (Xavier) uniform weights: uniform in `±sqrt(6 / (fanIn + fanOut))`. The default of every
 * layer; a good start for tanh, sigmoid and linear outputs.
 *
 * `fanIn` and `fanOut` come from the shape of the weights. With a seed on the model
 * (`sequential(ctx, seed = 42)`) or on its context (`ctx.withSeed(42)`), the values are the same on
 * every run.
 */
public fun <T : DType, V> WeightsScope<T, V>.glorotUniform(random: Random = scopeRandom()): Tensor<T, V> {
    val fans = fansOf(shape)
    val limit = sqrt(6.0 / (fans.fanIn + fans.fanOut))
    return lazyWeights("glorotUniform") { fillUniform(it, limit, random) }
}

/** Glorot (Xavier) normal weights: normal with standard deviation `sqrt(2 / (fanIn + fanOut))`. */
public fun <T : DType, V> WeightsScope<T, V>.glorotNormal(random: Random = scopeRandom()): Tensor<T, V> {
    val fans = fansOf(shape)
    val std = sqrt(2.0 / (fans.fanIn + fans.fanOut))
    return lazyWeights("glorotNormal") { fillNormal(it, std, random) }
}

/** He (Kaiming) uniform weights: uniform in `±sqrt(6 / fanIn)`. A good start before ReLU. */
public fun <T : DType, V> WeightsScope<T, V>.heUniform(random: Random = scopeRandom()): Tensor<T, V> {
    val limit = sqrt(6.0 / fansOf(shape).fanIn)
    return lazyWeights("heUniform") { fillUniform(it, limit, random) }
}

/** He (Kaiming) normal weights: normal with standard deviation `sqrt(2 / fanIn)`. A good start before ReLU. */
public fun <T : DType, V> WeightsScope<T, V>.heNormal(random: Random = scopeRandom()): Tensor<T, V> {
    val std = sqrt(2.0 / fansOf(shape).fanIn)
    return lazyWeights("heNormal") { fillNormal(it, std, random) }
}

/** LeCun uniform weights: uniform in `±sqrt(3 / fanIn)`. A good start before SELU. */
public fun <T : DType, V> WeightsScope<T, V>.lecunUniform(random: Random = scopeRandom()): Tensor<T, V> {
    val limit = sqrt(3.0 / fansOf(shape).fanIn)
    return lazyWeights("lecunUniform") { fillUniform(it, limit, random) }
}

/** LeCun normal weights: normal with standard deviation `sqrt(1 / fanIn)`. A good start before SELU. */
public fun <T : DType, V> WeightsScope<T, V>.lecunNormal(random: Random = scopeRandom()): Tensor<T, V> {
    val std = sqrt(1.0 / fansOf(shape).fanIn)
    return lazyWeights("lecunNormal") { fillNormal(it, std, random) }
}

/**
 * Orthogonal weights, scaled by [gain]. The weights are read as a matrix with one row per output;
 * its rows are orthonormal, or its columns when there are more outputs than inputs per output.
 */
public fun <T : DType, V> WeightsScope<T, V>.orthogonal(
    gain: Float = 1f,
    random: Random = scopeRandom(),
): Tensor<T, V> {
    require(shape.rank >= 2) { "orthogonal needs weights with at least 2 dimensions, but the shape is $shape" }
    val rows = shape.dimensions[0]
    val cols = shape.volume / rows
    return lazyWeights("orthogonal") { fillOrthogonal(it, rows, cols, gain.toDouble(), random) }
}

/**
 * Identity weights, scaled by [gain]: 1 where output and input index are equal, 0 elsewhere. For
 * layers with 2-dimensional weights, such as `dense`.
 */
public fun <T : DType, V> WeightsScope<T, V>.identity(gain: Float = 1f): Tensor<T, V> {
    require(shape.rank == 2) { "identity needs weights with 2 dimensions, but the shape is $shape" }
    val rows = shape.dimensions[0]
    val cols = shape.dimensions[1]
    return lazyWeights("identity") { values ->
        for (i in 0 until minOf(rows, cols)) values[i * cols + i] = gain
    }
}
