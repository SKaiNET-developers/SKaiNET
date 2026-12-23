package sk.ainet.backend.api.kernel

/**
 * Dense FP32 convolution in one call: conv1d, conv2d and conv3d through one kernel over three
 * spatial dimensions (depth, height, width). A convolution of lower rank sets the leading
 * dimensions to the identity: size 1, kernel 1, stride 1, padding 0, dilation 1, output 1.
 *
 * The layouts are those of the ops layer: input `[n, cIn, d, h, w]`, weight
 * `[cOut, cIn / groups, kD, kH, kW]`, bias `[cOut]` or `null`, output `[n, cOut, outD, outH, outW]`.
 *
 * A provider returns one from [KernelProvider.convFp32]; the ops layer keeps its own loop where
 * none is registered.
 */
public interface Fp32ConvKernel {
    /**
     * Writes the convolution of [input] with [weight] into [out], from [outOffset].
     *
     * [geometry] holds [GEOMETRY_INTS] values in this order: `n, cIn, cOut, groups`, the input size
     * `inD, inH, inW`, the kernel `kD, kH, kW`, the stride `sD, sH, sW`, the padding `pD, pH, pW`,
     * the dilation `dD, dH, dW` and the output size `outD, outH, outW`, where
     * `out = (in + 2·p − d·(k − 1) − 1) / s + 1` as the caller computed it. The caller has checked
     * that the values are consistent and that the arrays are long enough.
     */
    public fun conv(
        input: FloatArray, inputOffset: Int,
        weight: FloatArray, weightOffset: Int,
        bias: FloatArray?,
        out: FloatArray, outOffset: Int,
        geometry: IntArray,
    )

    public companion object {
        /** The number of values in the geometry of [conv]. */
        public const val GEOMETRY_INTS: Int = 22
    }
}
