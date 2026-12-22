package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode

/**
 * `cumSum`, the running sum along an axis, as one `stablehlo.reduce_window` with
 * `stablehlo.add`: a window of the length of the axis, with that length less one of padding in
 * front, so the window of element `i` covers the elements `0..i` and zeros before them.
 *
 * Written in the generic region form, which is the one IREE parses (#675).
 */
public class CumSumConverter : StableHloOperationConverter {

    override val supportedOperations: Set<String> = setOf("cumSum", "cumsum")

    override fun convert(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        if (operands.size != 1) {
            return ConversionResult.Failure(
                "cumSum requires exactly 1 operand, got ${operands.size}",
                "Unsupported cumSum arity for node ${node.id}"
            )
        }
        val inputSpec = node.inputs.firstOrNull()
            ?: return ConversionResult.Failure("cumSum: missing input spec", "node ${node.id}")
        val shape = inputSpec.shape
            ?: return ConversionResult.Failure("cumSum: static input shape required", "node ${node.id}")
        val rank = shape.size
        val dim = (node.operation.parameters["dim"] as? Number)?.toInt()
            ?: return ConversionResult.Failure("cumSum: missing dim", "node ${node.id}")
        val axis = if (dim < 0) dim + rank else dim
        if (axis !in 0 until rank) {
            return ConversionResult.Failure("cumSum: dim $dim out of range for rank $rank", "node ${node.id}")
        }

        val typeMapper = context.getTypeMapper()
        val elem = typeMapper.mapDType(inputSpec.dtype)
        val tensorType = typeMapper.mapTensorType(inputSpec)
        val length = shape[axis]
        val ops = mutableListOf<String>()
        fun emit(op: String) { ops += op; context.emitOperation(op) }

        val init = context.nextTempValue()
        val zero = if (typeMapper.isFloatElement(elem)) "0.0" else typeMapper.splatLiteral(0, elem)
        emit("$init = stablehlo.constant dense<$zero> : tensor<$elem>")

        val result = context.nextTempValue()
        val t = result.removePrefix("%")
        fun perAxis(onAxis: String, elsewhere: String) = (0 until rank).joinToString(", ") { if (it == axis) onAxis else elsewhere }
        emit(
            "$result = \"stablehlo.reduce_window\"(${operands[0]}, $init) ({ " +
                "^bb0(%lhs_$t: tensor<$elem>, %rhs_$t: tensor<$elem>): " +
                "%out_$t = stablehlo.add %lhs_$t, %rhs_$t : tensor<$elem> " +
                "stablehlo.return %out_$t : tensor<$elem> " +
                "}) {window_dimensions = array<i64: ${perAxis(length.toString(), "1")}>, " +
                "window_strides = array<i64: ${perAxis("1", "1")}>, " +
                "base_dilations = array<i64: ${perAxis("1", "1")}>, " +
                "window_dilations = array<i64: ${perAxis("1", "1")}>, " +
                "padding = dense<[${perAxis("[${length - 1}, 0]", "[0, 0]")}]> : tensor<${rank}x2xi64>} : " +
                "($tensorType, tensor<$elem>) -> $tensorType"
        )
        return ConversionResult.Success(outputValueName = result, emittedOperations = ops)
    }
}
