package sk.ainet.lang.dag

import sk.ainet.lang.tensor.ops.GenericOperation
import sk.ainet.lang.types.Int64

// Builders the generator of the graph DSL has no form for: an operation with two outputs, and
// one whose result has no shape before the graph runs.

/** The two values a [topK] node gives. */
public data class TopKValues(
    /** The `k` largest (or smallest) elements along the axis, sorted. */
    public val values: GraphValue<*>,
    /** Their positions along the axis. */
    public val indices: GraphValue<Int64>,
)

/**
 * DSL extension for [sk.ainet.lang.tensor.ops.TensorOps.topK]: one node with two outputs, the
 * [k] largest elements of [tensor] along [dim] (the smallest with `largest = false`) and their
 * `Int64` positions.
 */
@DagDsl
public fun DagBuilder.topK(
    tensor: GraphValue<*>,
    k: Int,
    dim: Int = -1,
    largest: Boolean = true,
    id: String = "",
): TopKValues {
    val outputs = op(GenericOperation("topK", mapOf("k" to k, "dim" to dim, "largest" to largest)), listOf(tensor), id)
    @Suppress("UNCHECKED_CAST")
    return TopKValues(outputs[0], outputs[1] as GraphValue<Int64>)
}

/**
 * DSL extension for [sk.ainet.lang.tensor.ops.TensorOps.nonMaxSuppression]: the rows
 * `[batch, class, box]` of the boxes that are kept, as an `Int64` value.
 *
 * How many rows there are depends on the boxes and scores, so the value has no shape
 * (`spec.shape` is `null`) until the graph runs. The graph executor runs such a graph; it
 * cannot be exported to StableHLO, where every tensor has a static shape.
 */
@DagDsl
public fun DagBuilder.nonMaxSuppression(
    boxes: GraphValue<*>,
    scores: GraphValue<*>,
    maxOutputBoxesPerClass: Int,
    iouThreshold: Float = 0f,
    scoreThreshold: Float = Float.NEGATIVE_INFINITY,
    centerPointBox: Boolean = false,
    id: String = "",
): GraphValue<Int64> {
    val parameters = mapOf(
        "maxOutputBoxesPerClass" to maxOutputBoxesPerClass, "iouThreshold" to iouThreshold,
        "scoreThreshold" to scoreThreshold, "centerPointBox" to centerPointBox,
    )
    @Suppress("UNCHECKED_CAST")
    return op(GenericOperation("nonMaxSuppression", parameters), listOf(boxes, scores), id).single() as GraphValue<Int64>
}
