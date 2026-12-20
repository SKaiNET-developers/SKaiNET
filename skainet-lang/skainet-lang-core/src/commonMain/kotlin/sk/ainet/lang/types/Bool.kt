package sk.ainet.lang.types

import kotlin.reflect.KClass

/**
 * Boolean element type: every element is `true` or `false`.
 *
 * It is the type of a mask and of the result of a comparison. One element takes one byte, 0 for
 * `false` and 1 for `true`: the layout of SafeTensors, ONNX raw data and NumPy. [sizeInBits] is
 * that storage width, not the one bit of information an element carries.
 *
 * Arithmetic is not defined on `Bool`; cast to a numeric type first. Promotion with another type
 * gives the other type, `true` counting as 1, as in NumPy and PyTorch.
 */
public object Bool : DType {
    override val witness: KClass<Bool> get() = Bool::class
    override val isSigned: Boolean get() = false
    override val sizeInBits: Int = 8
    override val name: String = "Bool"

    override fun isCompatible(other: DType): Boolean = true

    override fun promoteTo(other: DType): DType = other
}
