package sk.ainet.docs.samples

import sk.ainet.compile.hlo.StableHloConverterFactory
import sk.ainet.context.CpuExecutionContext
import sk.ainet.context.data
import sk.ainet.lang.graph.RecordingExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.times
import sk.ainet.lang.types.FP32

/**
 * Broadcasting: six rows multiplied by one factor each, the shape rule, the strides and the
 * walk over the rows written out in plain Kotlin, and the same multiplication compiled to
 * StableHLO. Used by the explanation page "How broadcasting works"; `SamplesTest` runs it.
 */
object Broadcasting {

    /** Two groups of three factors scale the same three rows of four values. */
    // tag::multiply[]
    fun multiplyRows(ctx: CpuExecutionContext): Tensor<FP32, Float> = data<FP32, Float>(ctx) {
        // A: two groups of three factors, one per row.
        val factors = tensor {
            shape(2, 3, 1) { from(2f, 3f, 4f, 5f, 6f, 7f) }
        }

        // B: three rows of four values, shared by both groups.
        val sharedRows = tensor {
            shape(1, 3, 4) {
                from(
                    1f, 2f, 3f, 4f,
                    2f, 4f, 6f, 8f,
                    1f, 3f, 5f, 7f,
                )
            }
        }

        context(ctx) { factors * sharedRows } // [2, 3, 1] * [1, 3, 4] -> [2, 3, 4]
    }
    // end::multiply[]

    /** Shapes that do not fit: the message of the error. */
    // tag::mismatch[]
    fun mismatch(ctx: CpuExecutionContext): String? = try {
        data<FP32, Float>(ctx) {
            val a = tensor { shape(2, 3) { from(1f, 2f, 3f, 4f, 5f, 6f) } }
            val b = tensor { shape(4) { from(1f, 2f, 3f, 4f) } }
            context(ctx) { a * b } // 3 against 4: neither is 1
        }
        null
    } catch (e: IllegalArgumentException) {
        e.message // Shapes [2, 3] and [4] cannot be broadcasted
    }
    // end::mismatch[]

    /**
     * The shape of the result, as `DefaultCpuOps.broadcastShapes` computes it. Written out here
     * to be read; the library does not call this copy.
     */
    // tag::shape-rule[]
    fun broadcastShape(a: IntArray, b: IntArray): IntArray {
        val rank = maxOf(a.size, b.size)
        return IntArray(rank) { i ->
            // Aligned at the right: a dimension a shape does not have counts as 1.
            val x = a.getOrElse(i - (rank - a.size)) { 1 }
            val y = b.getOrElse(i - (rank - b.size)) { 1 }
            require(x == y || x == 1 || y == 1) {
                "Shapes ${a.contentToString()} and ${b.contentToString()} cannot be broadcasted"
            }
            if (x == 1) y else x
        }
    }
    // end::shape-rule[]

    /**
     * How far an operand of shape [dims] moves in its own storage when an index of the result
     * [outDims] grows by one, as `DefaultCpuOps.broadcastStrides` computes it.
     */
    // tag::strides[]
    fun broadcastStrides(dims: IntArray, outDims: IntArray): IntArray {
        val rank = outDims.size
        val lead = rank - dims.size
        val strides = IntArray(rank)
        var step = 1
        for (i in rank - 1 downTo 0) {
            val d = if (i >= lead) dims[i - lead] else 1
            // A dimension the operand broadcasts over does not move it.
            strides[i] = if (d == 1 && outDims[i] != 1) 0 else step
            step *= d
        }
        return strides
    }
    // end::strides[]

    /**
     * Where each row of the result starts in the two operands: the walk of
     * `DefaultCpuOps.floatBinaryFast` without the arithmetic. One pair of offsets per row.
     */
    // tag::walk[]
    fun rowOffsets(aDims: IntArray, bDims: IntArray): List<Pair<Int, Int>> {
        val outDims = broadcastShape(aDims, bDims)
        val rank = outDims.size
        val aStride = broadcastStrides(aDims, outDims)
        val bStride = broadcastStrides(bDims, outDims)
        val rows = outDims.dropLast(1).fold(1) { n, d -> n * d }

        val offsets = ArrayList<Pair<Int, Int>>(rows)
        val index = IntArray(rank) // allocated once, for the whole call
        var aOff = 0
        var bOff = 0
        repeat(rows) {
            offsets += aOff to bOff // the inner loop over the last dimension runs here

            var d = rank - 2
            while (d >= 0) {
                index[d]++
                aOff += aStride[d]
                bOff += bStride[d]
                if (index[d] < outDims[d]) break
                aOff -= aStride[d] * outDims[d] // this dimension is done: back to its start
                bOff -= bStride[d] * outDims[d]
                index[d] = 0
                d-- // and carry into the dimension to the left
            }
        }
        return offsets
    }
    // end::walk[]

    /** The multiplication of [multiplyRows] recorded on a tape and compiled to a StableHLO module. */
    // tag::stablehlo[]
    fun multiplyRowsAsStableHlo(): String {
        val ctx = RecordingExecutionContext.symbolic() // records shapes and types, computes nothing
        val factors = ctx.fromFloatArray<FP32, Float>(Shape(2, 3, 1), FP32::class, FloatArray(6))
        val sharedRows = ctx.fromFloatArray<FP32, Float>(Shape(1, 3, 4), FP32::class, FloatArray(12))
        val inputs = listOf(factors, sharedRows).map { ctx.session.refOf(it).id }.toSet()

        val (tape, _) = ctx.record { context(ctx) { factors * sharedRows } }
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = inputs)
        return StableHloConverterFactory.createBasic().convert(graph, "multiply_rows").content
    }
    // end::stablehlo[]
}
