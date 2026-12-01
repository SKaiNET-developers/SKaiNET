package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.lowering.HloDecomposition
import sk.ainet.compile.hlo.lowering.LoweringSpec

/**
 * The `fakeQuantize` lowering (#1505): the decomposition inline, or composite
 * `skainet.fake_quantize` (version 1, attribute `mode`) when the target keeps it fused.
 *
 * `I8_ABSMAX`, one scale per vector along the last axis, in the operation order of
 * `I8Absmax.fakeQuantize` so the exported module and the CPU backend round the same way:
 *
 * ```
 * amax    = reduce(abs(x)) applies stablehlo.maximum across the last axis
 * scale   = amax / 127
 * inverse = 1 / scale
 * code    = clamp(-127, floor(x * inverse + 0.5), 127)
 * result  = select(amax == 0, 0, code * scale)
 * ```
 *
 * `floor(v + 0.5)` rounds ties toward positive infinity, as Kotlin's `roundToInt()` does;
 * `stablehlo.round_nearest_even` would not. A vector of zeros has scale 0, and the `select`
 * replaces the NaN that `0 * (1 / 0)` produces with the zeros the CPU backend returns.
 */
public object FakeQuantizeLowering {

    /** The only mode so far; the value the tracer records for `FakeQuantMode.I8_ABSMAX`. */
    public const val I8_ABSMAX: String = "I8_ABSMAX"

    public val spec: LoweringSpec = LoweringSpec(
        op = "fakequantize",
        compositeName = "skainet.fake_quantize",
        attributes = listOf("mode"),
        version = 1,
        decomposition = HloDecomposition.unary { e, x, type, params ->
            emit(e, x, type, params["mode"]?.toString() ?: I8_ABSMAX)
        },
    )

    /**
     * Emit the decomposition for [x] of static float tensor type [type] (`tensor<2x4xf32>`,
     * `tensor<f32>`); the caller has checked the mode, the element type and that the shape is static.
     */
    public fun emit(e: HloEmitter, x: String, type: String, mode: String): String {
        require(mode == I8_ABSMAX) { "fakeQuantize: unsupported mode '$mode'" }
        val parts = type.removePrefix("tensor<").removeSuffix(">").split('x')
        val element = parts.last()
        val dims = parts.dropLast(1)
        val maskType = "tensor<${(dims + "i1").joinToString("x")}>"

        val absValue = e.newValue()
        e.op("$absValue = stablehlo.abs $x : $type")

        // The absmax of each vector, broadcast back to the full shape. A scalar is its own vector.
        val amax = if (dims.isEmpty()) absValue else {
            val reducedType = "tensor<${(dims.dropLast(1) + element).joinToString("x")}>"
            val init = e.newValue()
            val reduced = e.newValue()
            val broadcast = e.newValue()
            e.op("$init = stablehlo.constant dense<0.0> : tensor<$element>")
            e.op(
                "$reduced = stablehlo.reduce($absValue init: $init) " +
                    "applies stablehlo.maximum across dimensions = [${dims.size - 1}] : " +
                    "($type, tensor<$element>) -> $reducedType"
            )
            e.op(
                "$broadcast = stablehlo.broadcast_in_dim $reduced, " +
                    "dims = [${(0 until dims.size - 1).joinToString(", ")}] : ($reducedType) -> $type"
            )
            broadcast
        }

        val range = e.newValue()
        val scale = e.newValue()
        val one = e.newValue()
        val inverse = e.newValue()
        val scaled = e.newValue()
        val half = e.newValue()
        val shifted = e.newValue()
        val rounded = e.newValue()
        val low = e.newValue()
        val high = e.newValue()
        val code = e.newValue()
        val decoded = e.newValue()
        val zero = e.newValue()
        val isZero = e.newValue()
        val result = e.newValue()

        e.op("$range = stablehlo.constant dense<127.0> : $type")
        e.op("$scale = stablehlo.divide $amax, $range : $type")
        e.op("$one = stablehlo.constant dense<1.0> : $type")
        e.op("$inverse = stablehlo.divide $one, $scale : $type")
        e.op("$scaled = stablehlo.multiply $x, $inverse : $type")
        e.op("$half = stablehlo.constant dense<0.5> : $type")
        e.op("$shifted = stablehlo.add $scaled, $half : $type")
        e.op("$rounded = stablehlo.floor $shifted : $type")
        e.op("$low = stablehlo.constant dense<-127.0> : $type")
        e.op("$high = stablehlo.constant dense<127.0> : $type")
        e.op("$code = stablehlo.clamp $low, $rounded, $high : $type")
        e.op("$decoded = stablehlo.multiply $code, $scale : $type")
        e.op("$zero = stablehlo.constant dense<0.0> : $type")
        e.op("$isZero = stablehlo.compare EQ, $amax, $zero : ($type, $type) -> $maskType")
        e.op("$result = stablehlo.select $isZero, $zero, $decoded : $maskType, $type")
        return result
    }
}
