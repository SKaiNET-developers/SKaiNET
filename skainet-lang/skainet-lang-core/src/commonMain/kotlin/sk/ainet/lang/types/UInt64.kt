package sk.ainet.lang.types

import kotlin.reflect.KClass

/**
 * 64-bit unsigned integer type.
 */
public object UInt64 : DType {
    override val witness: KClass<UInt64> get() = UInt64::class
    override val isSigned: Boolean get() = false
    override val sizeInBits: Int = 64
    override val name: String = "UInt64"

    override fun isCompatible(other: DType): Boolean {
        return when (other) {
            is Bool -> true
            Ternary, Int4, Int8, Int16, Int32 -> true
            Int64 -> false  // UInt64 range exceeds Int64
            UInt8, UInt16, UInt32, UInt64 -> true
            FP16, BF16, FP32, FP64 -> true
        }
    }

    override fun promoteTo(other: DType): DType {
        return when (other) {
            is Bool -> UInt64 // true counts as 1
            Ternary, Int4, Int8, Int16, Int32 -> UInt64
            Int64 -> UInt64               // Best approximation
            UInt8, UInt16, UInt32 -> UInt64
            UInt64 -> UInt64
            FP16, BF16, FP32 -> FP64
            FP64 -> FP64
        }
    }
}
