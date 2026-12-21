package sk.ainet.lang.tensor.ops

/** How [TensorOps.roiAlign] turns the sampled points of a cell into one value. */
public enum class RoiAlignMode {
    /** The mean of the interpolated points. */
    AVERAGE,

    /** The largest weighted neighbour of any point. */
    MAX,
}
