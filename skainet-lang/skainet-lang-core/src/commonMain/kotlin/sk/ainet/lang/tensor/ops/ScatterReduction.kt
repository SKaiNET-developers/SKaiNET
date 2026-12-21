package sk.ainet.lang.tensor.ops

/** What [TensorOps.scatterNd] does with an update and the element it is written to. */
public enum class ScatterReduction {
    /** The update takes the place of the element. */
    NONE,

    /** The update is added to the element. */
    ADD,

    /** The element is multiplied by the update. */
    MULTIPLY,

    /** The larger of the two stays. */
    MAX,

    /** The smaller of the two stays. */
    MIN,
}
