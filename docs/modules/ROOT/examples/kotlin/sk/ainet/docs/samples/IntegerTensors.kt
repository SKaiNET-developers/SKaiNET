package sk.ainet.docs.samples

import sk.ainet.context.ExecutionContext

import sk.ainet.compile.hlo.StableHloConverterFactory
import sk.ainet.context.CpuExecutionContext
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.toLongArray
import sk.ainet.lang.types.FP32
import sk.ainet.lang.types.Int32
import sk.ainet.lang.types.Int64

/**
 * Integer tensors: where a float stops being exact, how `Int64` and `Int32` wrap and divide, the
 * conversions, and one index computation run eagerly and compiled to StableHLO. Used by the
 * explanation page "Integer tensors"; `SamplesTest` runs it.
 */
object IntegerTensors {

    /** The same three numbers as floats and as 64-bit integers. */
    // tag::exact[]
    fun floatsAndIntegers(ctx: CpuExecutionContext): Pair<FloatArray, LongArray> {
        val asFloats = ctx.fromFloatArray<FP32, Float>(
            Shape(3), FP32::class, floatArrayOf(16_777_216f, 16_777_217f, 20_000_001f),
        )
        val asIntegers = ctx.fromLongArray(Shape(3), longArrayOf(16_777_216L, 16_777_217L, 20_000_001L))

        // [1.6777216E7, 1.6777216E7, 2.0E7] and [16777216, 16777217, 20000001]
        return asFloats.data.copyToFloatArray() to asIntegers.toLongArray()
    }
    // end::exact[]

    /** A sum past the end of the range wraps around, in 64 bits and in 32. */
    // tag::wrap[]
    fun pastTheEnd(ctx: CpuExecutionContext): Pair<Long, Int> {
        val largest = ctx.fromLongArray(Shape(1), longArrayOf(Long.MAX_VALUE))
        val one = ctx.fromLongArray(Shape(1), longArrayOf(1L))
        val wrapped = ctx.ops.add(largest, one).toLongArray()[0] // -9223372036854775808

        val largest32 = ctx.fromIntArray<Int32, Int>(Shape(1), Int32::class, intArrayOf(Int.MAX_VALUE))
        val one32 = ctx.fromIntArray<Int32, Int>(Shape(1), Int32::class, intArrayOf(1))
        val wrapped32 = ctx.ops.add(largest32, one32).data[0] // -2147483648

        return wrapped to wrapped32
    }
    // end::wrap[]

    /** Division cuts toward zero, and by zero it gives zero. */
    // tag::divide[]
    fun quotients(ctx: CpuExecutionContext): LongArray {
        val a = ctx.fromLongArray(Shape(4), longArrayOf(7L, -7L, 7L, 7L))
        val b = ctx.fromLongArray(Shape(4), longArrayOf(2L, 2L, -2L, 0L))

        // [3, -3, -3, 0]
        return ctx.ops.divide(a, b).toLongArray()
    }
    // end::divide[]

    /** Floats to integers and 64 bits to 32. */
    // tag::convert[]
    fun conversions(ctx: CpuExecutionContext): Pair<LongArray, List<Int>> {
        val floats = ctx.fromFloatArray<FP32, Float>(
            Shape(5), FP32::class, floatArrayOf(2.9f, -2.9f, 1e30f, Float.NaN, Float.NEGATIVE_INFINITY),
        )
        // The fraction is dropped, a value outside the range becomes its nearest end, NaN is 0:
        // [2, -2, 9223372036854775807, 0, -9223372036854775808]
        @Suppress("UNCHECKED_CAST")
        val longs = (ctx.ops.convert(floats, Int64) as Tensor<Int64, *>).toLongArray()

        val wide = ctx.fromLongArray(Shape(3), longArrayOf(7L, 2_147_483_648L, 4_294_967_297L))
        // The low 32 bits are kept: [7, -2147483648, 1]
        @Suppress("UNCHECKED_CAST")
        val narrow = ctx.ops.convert(wide, Int32) as Tensor<Int32, Int>
        return longs to List(3) { narrow.data[it] }
    }
    // end::convert[]

    /** The position of the cell (row, column) in a table that is stored row after row. */
    // tag::flat-index[]
    context(ctx: ExecutionContext)
    fun flatIndex(
        rows: Tensor<Int64, Long>,
        columns: Tensor<Int64, Long>,
        width: Tensor<Int64, Long>,
    ): Tensor<Int64, Long> {
        val startOfRow = ctx.ops.multiply(rows, width) // width has one element and is broadcast
        return ctx.ops.add(startOfRow, columns)
    }
    // end::flat-index[]

    /** [flatIndex] computed eagerly on the CPU backend. */
    // tag::eager[]
    fun flatIndexEagerly(ctx: CpuExecutionContext): LongArray {
        context(ctx) {
            val rows = ctx.fromLongArray(Shape(3), longArrayOf(0L, 4_000L, 1_000_000_000L))
            val columns = ctx.fromLongArray(Shape(3), longArrayOf(7L, 1L, 3L))
            val width = ctx.fromLongArray(Shape(1), longArrayOf(5_000L))

            // [7, 20000001, 5000000000003]
            return flatIndex(rows, columns, width).toLongArray()
        }
    }
    // end::eager[]

    /** [flatIndex] recorded on a tape and compiled to a StableHLO module. */
    // tag::stablehlo[]
    fun flatIndexAsStableHlo(): String {
        val ctx = RecordingExecutionContext.symbolic() // records shapes and types, computes nothing
        val rows = ctx.fromLongArray(Shape(3), LongArray(3))
        val columns = ctx.fromLongArray(Shape(3), LongArray(3))
        val width = ctx.fromLongArray(Shape(1), LongArray(1))
        val inputs = listOf(rows, columns, width).map { ctx.session.refOf(it).id }.toSet()

        val (tape, _) = ctx.record { flatIndex(rows, columns, width) }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = inputs)
        return StableHloConverterFactory.createBasic().convert(graph, "flat_index").content
    }
    // end::stablehlo[]
}
