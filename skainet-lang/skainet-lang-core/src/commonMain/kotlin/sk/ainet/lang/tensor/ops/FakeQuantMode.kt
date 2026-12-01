package sk.ainet.lang.tensor.ops

/**
 * The quantization grid [TensorOps.fakeQuantize] snaps a float tensor onto.
 */
public enum class FakeQuantMode {
    /**
     * Signed 8-bit codes with one absmax scale per vector along the last axis:
     * `scale = max|x| / 127`, `code = round(x / scale)` clamped to `[-127, 127]`, result
     * `code * scale`. A vector of zeros stays zero. These are the int8 activations the ternary
     * kernels consume ([sk.ainet.lang.memory.I8Absmax]).
     */
    I8_ABSMAX,
}
