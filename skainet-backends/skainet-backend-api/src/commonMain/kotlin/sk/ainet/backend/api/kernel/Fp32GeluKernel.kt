package sk.ainet.backend.api.kernel

/**
 * GELU over dense FP32 in one call, element by element: the tanh approximation
 * `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))` or the exact form `0.5·x·(1 + erf(x/√2))`.
 *
 * The formulas are those of the ops layer. A kernel may take `tanh` and `erf` from the math
 * library of its platform, so a result can differ from the ops layer's loop in the last bits;
 * the exact form of the ops layer uses an approximation of `erf` with an error below 1.5e-7,
 * which a library `erf` does not have.
 *
 * A provider returns one from [KernelProvider.geluFp32]; the ops layer keeps its own loop where
 * none is registered.
 */
public interface Fp32GeluKernel {
    /**
     * Writes GELU of [count] floats of [input], from [inputOffset], into [out], from [outOffset].
     * [exact] chooses the form with `erf`. The caller has checked that the arrays are long enough.
     */
    public fun gelu(
        input: FloatArray, inputOffset: Int,
        out: FloatArray, outOffset: Int,
        count: Int,
        exact: Boolean,
    )
}
