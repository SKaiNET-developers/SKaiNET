package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tensor.ops.TensorSpec

/**
 * Converter for the operations on `Bool` tensors (#1705): the six comparisons, the four logic
 * operations and `where`.
 *
 * A `Bool` tensor is `i1` in StableHLO, so each operation maps to one primitive:
 * `stablehlo.compare`, `stablehlo.not` / `and` / `or` / `xor` and `stablehlo.select`. The
 * primitives take operands of one shape, so an operand that broadcasts is first widened with
 * `stablehlo.broadcast_in_dim` to the shape of the result.
 *
 * The scalar comparisons `lt` and `ge`, which return a numeric mask, stay with
 * [MathOperationsConverter].
 */
public class BooleanOperationsConverter : StableHloOperationConverter {

    private val comparisons: Map<String, String> = mapOf(
        "greater" to "GT",
        "greaterEqual" to "GE",
        "less" to "LT",
        "lessEqual" to "LE",
        "equal" to "EQ",
        "notEqual" to "NE",
    )

    private val logic: Map<String, String> = mapOf(
        "logicalAnd" to "stablehlo.and",
        "logicalOr" to "stablehlo.or",
        "logicalXor" to "stablehlo.xor",
    )

    override val supportedOperations: Set<String> = comparisons.keys + logic.keys + setOf("logicalNot", "where")

    override fun convert(
        node: GraphNode,
        operands: List<String>,
        context: ConversionContext
    ): ConversionResult {
        val name = node.operation.name
        val arity = when (name) {
            "logicalNot" -> 1
            "where" -> 3
            else -> 2
        }
        if (operands.size != arity || node.inputs.size != arity) {
            return ConversionResult.Failure(
                "$name requires exactly $arity operands, got ${operands.size}",
                "Unsupported $name arity for node ${node.id}"
            )
        }
        val output = node.outputs.firstOrNull()
            ?: return ConversionResult.Failure("$name: missing output spec", "node ${node.id}")
        val shape = output.shape
        val emitted = mutableListOf<String>()
        fun emit(operation: String) {
            context.emitOperation(operation)
            emitted += operation
        }
        // Every operand in the shape of the result, with its own element type.
        val specs = node.inputs.map { TensorSpec(name = it.name, shape = shape, dtype = it.dtype) }
        val values = operands.mapIndexed { i, operand -> broadcast(operand, node.inputs[i], specs[i], context, ::emit) }
        val types = specs.map { context.getTypeMapper().mapTensorType(it) }
        val maskType = context.getTypeMapper().mapTensorType(TensorSpec(name = output.name, shape = shape, dtype = "Bool"))

        val result = context.nextTempValue()
        when (name) {
            in comparisons ->
                emit("$result = stablehlo.compare ${comparisons.getValue(name)}, ${values[0]}, ${values[1]} : (${types[0]}, ${types[1]}) -> $maskType")
            in logic ->
                emit("$result = ${logic.getValue(name)} ${values[0]}, ${values[1]} : $maskType")
            "logicalNot" ->
                emit("$result = stablehlo.not ${values[0]} : $maskType")
            else ->
                emit("$result = stablehlo.select ${values[0]}, ${values[1]}, ${values[2]} : $maskType, ${types[1]}")
        }
        return ConversionResult.Success(outputValueName = result, emittedOperations = emitted)
    }

    /** [operand] widened from [source] to the shape of [target]; itself when the shapes agree. */
    private fun broadcast(
        operand: String,
        source: TensorSpec,
        target: TensorSpec,
        context: ConversionContext,
        emit: (String) -> Unit,
    ): String {
        val from = source.shape
        val to = target.shape
        if (from == null || to == null || from == to) return operand
        val typeMapper = context.getTypeMapper()
        val widened = context.nextTempValue()
        // Trailing-aligned, as NumPy broadcasts: source axis i is result axis (rank difference + i).
        val dims = (to.size - from.size until to.size).joinToString(", ")
        emit(
            "$widened = stablehlo.broadcast_in_dim $operand, dims = [$dims] : " +
                "(${typeMapper.mapTensorType(source)}) -> ${typeMapper.mapTensorType(target)}"
        )
        return widened
    }
}
