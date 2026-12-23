package sk.ainet.compile.hlo

import sk.ainet.lang.tensor.Dim
import sk.ainet.lang.tensor.ops.TensorSpec

/**
 * Handles type system mapping between SKaiNET and MLIR types.
 * 
 * This class provides conversion utilities for mapping SKaiNET data types
 * and tensor specifications to their corresponding MLIR representations.
 */
public class TypeMapper {
    
    /**
     * Map SKaiNET data type string to MLIR element type.
     *
     * An unset dtype (`""`, `"unknown"`: what the DSL records when no type is
     * given) maps to `f32`. Any other name without an MLIR element type, such as
     * `Ternary`, throws: mapping it to `f32` would emit a module whose types
     * silently disagree with the data. Quantized weights reach the emitter as
     * dense tensors with a storage encoding, not as these dtypes.
     *
     * @throws IllegalArgumentException for a dtype with no MLIR element type
     */
    public fun mapDType(dtype: String): String = when (dtype.uppercase()) {
        "FP32", "F32", "FLOAT32" -> "f32"
        "FP64", "F64", "FLOAT64" -> "f64"
        "I32", "INT32" -> "i32"
        "I64", "INT64" -> "i64"
        "I4", "INT4" -> "i4"
        "I8", "INT8" -> "i8"
        "I16", "INT16" -> "i16"
        "UI8", "UINT8" -> "ui8"
        "UI16", "UINT16" -> "ui16"
        "UI32", "UINT32" -> "ui32"
        "UI64", "UINT64" -> "ui64"
        "BF16", "BFLOAT16" -> "bf16"
        "FP16", "F16", "FLOAT16" -> "f16"
        "BOOL", "BOOLEAN" -> "i1"
        "", "UNKNOWN" -> "f32"
        else -> throw IllegalArgumentException(
            "dtype '$dtype' has no MLIR element type; dequantize it to a float type or carry it as a storage encoding"
        )
    }
    
    /** Whether [mlirElementType] is a float type (`f16`, `bf16`, `f32`, `f64`). */
    public fun isFloatElement(mlirElementType: String): Boolean =
        mlirElementType.startsWith("f") || mlirElementType.startsWith("bf")

    /**
     * [value] as the literal of a `dense<...>` constant of [mlirElementType]. For a float type
     * it is the decimal of the value. For an integer type it is an integer, since `dense<3.0>`
     * is not a valid constant of `i64`: an integer [value] is written as it is, every bit of a
     * `Long` included; a float loses its fraction toward zero and is held inside the range of
     * the type, so an infinite bound becomes the end of that range.
     */
    public fun splatLiteral(value: Number, mlirElementType: String): String {
        if (isFloatElement(mlirElementType)) return value.toDouble().toString()
        if (value is Long || value is Int || value is Short || value is Byte) return value.toLong().toString()
        val (low, high) = when (mlirElementType) {
            "i32" -> Int.MIN_VALUE.toLong() to Int.MAX_VALUE.toLong()
            "i16" -> Short.MIN_VALUE.toLong() to Short.MAX_VALUE.toLong()
            "i8" -> Byte.MIN_VALUE.toLong() to Byte.MAX_VALUE.toLong()
            "i4" -> -8L to 7L
            "i1" -> 0L to 1L
            "ui8" -> 0L to 255L
            "ui16" -> 0L to 65_535L
            "ui32" -> 0L to 4_294_967_295L
            "ui64" -> 0L to Long.MAX_VALUE
            else -> Long.MIN_VALUE to Long.MAX_VALUE
        }
        return value.toDouble().toLong().coerceIn(low, high).toString()
    }

    /**
     * The literal no value of [mlirElementType] is below: the identity of `stablehlo.maximum`.
     * [negInfBits] for a float type, the smallest integer for an integer type.
     */
    public fun lowestLiteral(mlirElementType: String): String = when {
        isFloatElement(mlirElementType) -> negInfBits(mlirElementType)
        mlirElementType == "i64" -> Long.MIN_VALUE.toString()
        mlirElementType == "i32" -> Int.MIN_VALUE.toString()
        mlirElementType == "i16" -> Short.MIN_VALUE.toString()
        mlirElementType == "i8" -> Byte.MIN_VALUE.toString()
        mlirElementType == "i4" -> "-8"
        else -> "0" // the unsigned types and i1
    }

    /**
     * A literal above every value of the element type: +inf for a float, the largest integer
     * for a signed integer type. The identity of `stablehlo.minimum`.
     */
    public fun highestLiteral(mlirElementType: String): String = when {
        // +inf is -inf without its sign bit: the first hex digit F becomes 7.
        isFloatElement(mlirElementType) -> negInfBits(mlirElementType).replaceFirst("0xF", "0x7")
        mlirElementType == "i64" -> Long.MAX_VALUE.toString()
        mlirElementType == "i32" -> Int.MAX_VALUE.toString()
        mlirElementType == "i16" -> Short.MAX_VALUE.toString()
        mlirElementType == "i8" -> Byte.MAX_VALUE.toString()
        mlirElementType == "i4" -> "7"
        mlirElementType == "i1" -> "1"
        else -> error("highestLiteral: no largest value is known for $mlirElementType")
    }

    /**
     * Bit-pattern literal for -inf in the given MLIR float element type. The
     * width MUST match the type — a 32-bit `0xFF800000` in a `bf16` constant is
     * "out of range" to iree-compile. Used as the identity for `stablehlo.maximum`
     * (softmax / attention max-reduce).
     */
    public fun negInfBits(mlirElementType: String): String = when (mlirElementType) {
        "f64" -> "0xFFF0000000000000"
        "f16" -> "0xFC00"
        "bf16" -> "0xFF80"
        else -> "0xFF800000" // f32 and fallback
    }

    /**
     * Map a TensorSpec to MLIR tensor type string
     */
    public fun mapTensorType(spec: TensorSpec): String {
        val elementType = mapDType(spec.dtype)
        val shapeStr = formatShape(spec.shape)
        // Rank-0 (scalar) is `tensor<elem>`, not `tensor<xelem>` — no leading `x`.
        return if (shapeStr.isEmpty()) "tensor<$elementType>" else "tensor<${shapeStr}x${elementType}>"
    }
    
    /**
     * Map function signature with inputs and outputs
     */
    public fun mapFunctionSignature(inputs: List<TensorSpec>, outputs: List<TensorSpec>): String {
        val inputTypes = inputs.mapIndexed { idx, spec ->
            "%arg$idx: ${mapTensorType(spec)}"
        }.joinToString(", ")
        
        val outputTypes = if (outputs.isEmpty()) {
            "()"
        } else {
            outputs.joinToString(", ") { mapTensorType(it) }
            "(" + outputs.joinToString(", ") { mapTensorType(it) } + ")"
        }
        
        return "($inputTypes) -> $outputTypes"
    }
    
    /**
     * Infer broadcast type for two tensor specs
     */
    public fun inferBroadcastType(left: TensorSpec, right: TensorSpec): TensorSpec {
        // Simple broadcast inference - take the larger shape
        val leftShape = left.shape ?: emptyList()
        val rightShape = right.shape ?: emptyList()
        
        val resultShape = if (leftShape.size >= rightShape.size) leftShape else rightShape
        
        // Use the "higher precision" dtype (simple heuristic)
        val resultDtype = when {
            left.dtype.contains("64") || right.dtype.contains("64") -> 
                if (left.dtype.contains("64")) left.dtype else right.dtype
            left.dtype.contains("32") || right.dtype.contains("32") -> 
                if (left.dtype.contains("32")) left.dtype else right.dtype
            else -> left.dtype
        }
        
        return TensorSpec(
            name = "${left.name}_${right.name}_broadcast",
            shape = resultShape,
            dtype = resultDtype
        )
    }
    
    /**
     * Check if two types are compatible for operations
     */
    public fun areTypesCompatible(left: TensorSpec, right: TensorSpec): Boolean {
        // For now, just check if dtypes are the same
        // More sophisticated compatibility checking can be added later
        return mapDType(left.dtype) == mapDType(right.dtype)
    }
    
    /**
     * Get the MLIR type for a scalar constant of the given dtype
     */
    public fun getScalarType(dtype: String): String {
        return mapDType(dtype)
    }
    
    /**
     * Format tensor shape for MLIR. A negative extent renders as `?` (a dynamic dimension — see
     * [DYNAMIC_DIM]); a `null` shape is a fully-dynamic tensor (`?`).
     */
    public fun formatShape(shape: List<Int>?): String {
        return when {
            shape == null -> "?"
            shape.isEmpty() -> ""
            else -> shape.joinToString("x") { Dim.render(it) }
        }
    }

    /**
     * Create a tensor type string with explicit shape. Renders negative extents as `?` (dynamic).
     */
    public fun createTensorType(shape: List<Int>, dtype: String): String {
        val elementType = mapDType(dtype)
        if (shape.isEmpty()) return "tensor<$elementType>" // rank-0 scalar
        return "tensor<${formatShape(shape)}x${elementType}>"
    }

    public companion object {
        /**
         * Sentinel extent meaning "dynamic dimension" (`?`) in a [TensorSpec] shape. Threaded from the trace
         * (e.g. a KV-cache seq dim) so the emitter renders `?` and picks dynamic-shape-safe op forms, instead
         * of the legacy post-emit text substitution. Aliases the canonical [Dim.DYNAMIC] (a reserved sentinel
         * distinct from reshape's `-1` = infer), so tracer and emitter agree on one value.
         */
        public const val DYNAMIC_DIM: Int = Dim.DYNAMIC
    }
    
    /**
     * Create a dynamic tensor type (with unknown dimensions)
     */
    public fun createDynamicTensorType(rank: Int, dtype: String): String {
        val elementType = mapDType(dtype)
        val shapeStr = (1..rank).joinToString("x") { "?" }
        return "tensor<${shapeStr}x${elementType}>"
    }
}