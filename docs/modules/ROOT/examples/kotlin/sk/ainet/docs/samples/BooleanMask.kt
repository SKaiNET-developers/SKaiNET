package sk.ainet.docs.samples

import sk.ainet.context.ExecutionContext

import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.compile.hlo.StableHloConverterFactory
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.and
import sk.ainet.lang.tensor.equal
import sk.ainet.lang.tensor.greater
import sk.ainet.lang.tensor.greaterEqual
import sk.ainet.lang.tensor.less
import sk.ainet.lang.tensor.lessEqual
import sk.ainet.lang.tensor.not
import sk.ainet.lang.tensor.notEqual
import sk.ainet.lang.tensor.toBooleanArray
import sk.ainet.lang.tensor.where
import sk.ainet.lang.types.Bool
import sk.ainet.lang.types.FP32

/**
 * `Bool` tensors: a mask written by hand, casts to and from numbers, comparisons, logic and
 * `where`, and one masking function run eagerly and compiled to StableHLO. Used by the explanation page "Booleans, masks and comparisons"; `SamplesTest` runs it.
 */
object BooleanMask {

    /** A mask over four positions: the last one is padding. */
    // tag::create[]
    fun padding(ctx: CpuExecutionContext): Tensor<Bool, Boolean> =
        ctx.fromBooleanArray(Shape(4), booleanArrayOf(true, true, true, false))
    // end::create[]

    /** Numbers to booleans: everything except zero is true. */
    // tag::to-bool[]
    fun fromNumbers(ctx: CpuExecutionContext): BooleanArray {
        val x = ctx.fromFloatArray<FP32, Float>(
            Shape(5), FP32::class, floatArrayOf(0f, -0f, 0.5f, Float.NaN, Float.NEGATIVE_INFINITY),
        )

        // [false, false, true, true, true]
        return ctx.ops.convert(x, Bool).toBooleanArray()
    }
    // end::to-bool[]

    /** Booleans to numbers: true is 1, false is 0. */
    // tag::to-float[]
    fun asNumbers(ctx: CpuExecutionContext): FloatArray {
        val mask = padding(ctx)

        // [1.0, 1.0, 1.0, 0.0]
        return ctx.ops.convert(mask, FP32).data.copyToFloatArray()
    }
    // end::to-float[]

    /** The positions of the negative values. */
    // tag::compare[]
    fun negatives(ctx: CpuExecutionContext): BooleanArray {
        val x = ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, floatArrayOf(1.5f, -2f, 0f, -0.1f))

        val lessThanZero = ctx.ops.lt(x, 0f) // 1.0 where x < 0, in the type of x
        // [false, true, false, true]
        return ctx.ops.convert(lessThanZero, Bool).toBooleanArray()
    }
    // end::compare[]

    /** The six comparisons of two tensors return a Bool tensor; the operands broadcast. */
    // tag::comparisons[]
    fun comparisons(ctx: CpuExecutionContext): Map<String, BooleanArray> {
        context(ctx) {
            val x = ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, floatArrayOf(1.5f, -2f, 0f, Float.NaN))
            val zero = ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, floatArrayOf(0f))

            return mapOf(
                "greater" to (x greater zero).toBooleanArray(),           // [true, false, false, false]
                "greaterEqual" to (x greaterEqual zero).toBooleanArray(), // [true, false, true, false]
                "less" to (x less zero).toBooleanArray(),                 // [false, true, false, false]
                "lessEqual" to (x lessEqual zero).toBooleanArray(),       // [false, true, true, false]
                "equal" to (x equal zero).toBooleanArray(),               // [false, false, true, false]
                "notEqual" to (x notEqual zero).toBooleanArray(),         // [true, true, false, true]
            )
        }
    }
    // end::comparisons[]

    /** The values from 0 to 1, both ends included, and the ones outside. */
    // tag::logic[]
    fun insideUnitRange(ctx: CpuExecutionContext): Pair<BooleanArray, BooleanArray> {
        context(ctx) {
            val x = ctx.fromFloatArray<FP32, Float>(Shape(5), FP32::class, floatArrayOf(-0.5f, 0f, 0.25f, 1f, 3f))
            val zero = ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, floatArrayOf(0f))
            val one = ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, floatArrayOf(1f))

            val inside = (x greaterEqual zero) and (x lessEqual one) // [false, true, true, true, false]
            val outside = !inside                                    // [true, false, false, false, true]
            return inside.toBooleanArray() to outside.toBooleanArray()
        }
    }
    // end::logic[]

    /** Keeps the positive scores and fills the rest with minus infinity, as before a softmax. */
    // tag::where[]
    context(ctx: ExecutionContext)
    fun maskScores(scores: Tensor<FP32, Float>, zero: Tensor<FP32, Float>, minusInfinity: Tensor<FP32, Float>): Tensor<FP32, Float> {
        val keep = scores greater zero           // Bool, in the shape of scores
        return keep.where(scores, minusInfinity) // a copy of one or the other; nothing is multiplied
    }
    // end::where[]

    /** [maskScores] computed eagerly on the CPU backend. */
    // tag::eager[]
    fun maskScoresEagerly(ctx: CpuExecutionContext): FloatArray {
        context(ctx) {
            val scores = ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, floatArrayOf(0.5f, -1f, 2f, 0f))
            val zero = ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, floatArrayOf(0f))
            val minusInfinity = ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, floatArrayOf(Float.NEGATIVE_INFINITY))

            // [0.5, -Infinity, 2.0, -Infinity]
            return maskScores(scores, zero, minusInfinity).data.copyToFloatArray()
        }
    }
    // end::eager[]

    /** [maskScores] recorded on a tape and compiled to a StableHLO module. */
    // tag::stablehlo[]
    fun maskScoresAsStableHlo(): String {
        val ctx = RecordingExecutionContext.symbolic() // records shapes and types, computes nothing
        val scores = ctx.fromFloatArray<FP32, Float>(Shape(4), FP32::class, FloatArray(4))
        val zero = ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, FloatArray(1))
        val minusInfinity = ctx.fromFloatArray<FP32, Float>(Shape(1), FP32::class, FloatArray(1))
        val inputs = listOf(scores, zero, minusInfinity).map { ctx.session.refOf(it).id }.toSet()

        val (tape, _) = ctx.record { maskScores(scores, zero, minusInfinity) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = inputs)
        return StableHloConverterFactory.createBasic().convert(graph, "mask_scores").content
    }
    // end::stablehlo[]
}
