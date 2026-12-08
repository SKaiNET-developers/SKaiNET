package sk.ainet.index.turbovec

/**
 * Rounds a value to 32-bit float precision.
 *
 * A no-op where `Float` is a real 32-bit float (JVM, Native, Wasm). On Kotlin/JS a `Float` is a
 * JavaScript number, a 64-bit float: arithmetic on it is not rounded to 32 bits until the
 * result is stored in a `FloatArray`. The encode path must round after every operation to
 * match the reference, so every intermediate that is not stored in a `FloatArray` goes through
 * this function. Two operations without a rounding between them is the bug to look for when a
 * hash differs on JS only.
 *
 * The same holds for literals: Kotlin/JS writes a `Float` literal as its shortest decimal, and
 * that decimal is read as a 64-bit number. `1e-6f` and `100000008.0f` are therefore not the
 * 32-bit values they are elsewhere until they pass through this function. Literals that are
 * exact in few digits (`0.5f`, `1e8f`) are safe.
 */
internal fun f32(x: Float): Float = Float.fromBits(x.toRawBits())
