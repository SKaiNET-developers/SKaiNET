package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tensor.ops.TensorSpec

/**
 * The index operations of detection models (#1751): `gatherNd`, `gatherElements`, `scatterNd`
 * and `topK`. Every form here was compiled with `iree-compile` 3.11 and run; the results are
 * those of the CPU backend.
 *
 * - `gatherNd` is one `stablehlo.gather` whose index vectors are the index rows; with batch axes
 *   the rows first get the position on each batch axis in front, from an `iota`.
 * - `gatherElements` is a `stablehlo.gather` of single elements: the positions along the axis
 *   are joined with an `iota` of every other axis to full index vectors.
 * - `scatterNd` is one `stablehlo.scatter`; its reduction is the update computation.
 * - `topK` is `chlo.top_k`, which works on the last axis and gives the largest elements: another
 *   axis is moved to the end and back, and the smallest are the largest of the reversed order
 *   (the negation of floats, the complement of integers).
 *
 * `roiAlign` is exported by [RoiAlignConverter]. Not exported: `nonMaxSuppression`,
 * whose result has no static shape.
 */
public class IndexOperationsConverter : StableHloOperationConverter {

    override val supportedOperations: Set<String> = setOf("gatherNd", "gatherElements", "scatterNd", "topK")

    override fun convert(node: GraphNode, operands: List<String>, context: ConversionContext): ConversionResult =
        when (node.operation.name) {
            "gatherNd" -> gatherNd(node, operands, context)
            "gatherElements" -> gatherElements(node, operands, context)
            "scatterNd" -> scatterNd(node, operands, context)
            "topK" -> topK(node, operands, context)
            else -> ConversionResult.Unsupported(node.operation.name, "Operation not supported by IndexOperationsConverter")
        }

    private fun shapeOf(spec: TensorSpec?, what: String, node: GraphNode): List<Int>? =
        spec?.shape?.takeIf { dims -> dims.all { it >= 0 } }
            ?: null.also { _ -> lastProblem = "${node.operation.name} needs a static shape for $what (node ${node.id})" }

    private var lastProblem: String = ""

    private fun failure(node: GraphNode): ConversionResult =
        ConversionResult.Failure(lastProblem, "Unsupported ${node.operation.name} for node ${node.id}")

    private fun type(context: ConversionContext, spec: TensorSpec, shape: List<Int> = spec.shape ?: emptyList()): String =
        context.getTypeMapper().mapTensorType(spec.copy(shape = shape))

    private fun emit(context: ConversionContext, emitted: MutableList<String>, line: String) {
        context.emitOperation(line)
        emitted += line
    }

    private fun gatherNd(node: GraphNode, operands: List<String>, context: ConversionContext): ConversionResult {
        val data = shapeOf(node.inputs.getOrNull(0), "the data", node) ?: return failure(node)
        val index = shapeOf(node.inputs.getOrNull(1), "the indices", node) ?: return failure(node)
        val out = node.outputs.firstOrNull() ?: return ConversionResult.Failure("gatherNd has no output spec", null)
        val batch = (node.operation.parameters["batchDims"] as? Number)?.toInt() ?: 0
        if (index.isEmpty() || batch < 0 || batch >= index.size || batch + index.last() > data.size) {
            return ConversionResult.Failure(
                "gatherNd: index rows of ${index.lastOrNull()} positions and $batch batch axes do not fit rank ${data.size}", null,
            )
        }
        val emitted = mutableListOf<String>()
        // A batch axis is one more index column: the position of the row on that axis.
        var rows = operands[1]
        var rowsType = type(context, node.inputs[1])
        if (batch > 0) {
            val spec = node.inputs[1]
            val lead = index.dropLast(1)
            val flat = type(context, spec, lead)
            val column = type(context, spec, lead + 1)
            val columns = (0 until batch).map { axis ->
                val iota = context.nextTempValue().also { emit(context, emitted, "$it = stablehlo.iota dim = $axis : $flat") }
                context.nextTempValue().also { emit(context, emitted, "$it = stablehlo.reshape $iota : ($flat) -> $column") }
            }
            val joinedType = type(context, spec, lead + (batch + index.last()))
            val joined = context.nextTempValue()
            emit(
                context, emitted,
                "$joined = stablehlo.concatenate ${(columns + rows).joinToString(", ")}, dim = ${index.size - 1} : " +
                    "(${(columns.map { column } + rowsType).joinToString(", ")}) -> $joinedType",
            )
            rows = joined
            rowsType = joinedType
        }
        val k = batch + index.last()
        val leading = (0 until k).joinToString(", ")
        val offsetDims = (0 until data.size - k).joinToString(", ") { (index.size - 1 + it).toString() }
        val sliceSizes = data.mapIndexed { i, d -> if (i < k) 1 else d }.joinToString(", ")
        val result = context.nextTempValue()
        emit(
            context, emitted,
            "$result = \"stablehlo.gather\"(${operands[0]}, $rows) <{dimension_numbers = #stablehlo.gather<" +
                "offset_dims = [$offsetDims], collapsed_slice_dims = [$leading], start_index_map = [$leading], " +
                "index_vector_dim = ${index.size - 1}>, slice_sizes = array<i64: $sliceSizes>, indices_are_sorted = false}> " +
                ": (${type(context, node.inputs[0])}, $rowsType) -> ${type(context, out)}",
        )
        return ConversionResult.Success(result, emitted)
    }

    /**
     * Index vectors `[shape..., rank]` for single elements: column [dim] holds [positions], every
     * other column the position of the element on that axis.
     */
    private fun elementIndices(
        context: ConversionContext, emitted: MutableList<String>, positions: String, spec: TensorSpec,
        shape: List<Int>, dim: Int,
    ): Pair<String, String> {
        val rank = shape.size
        val flat = type(context, spec, shape)
        val column = type(context, spec, shape + 1)
        val columns = (0 until rank).map { axis ->
            val source = if (axis == dim) {
                positions
            } else {
                context.nextTempValue().also { emit(context, emitted, "$it = stablehlo.iota dim = $axis : $flat") }
            }
            context.nextTempValue().also { emit(context, emitted, "$it = stablehlo.reshape $source : ($flat) -> $column") }
        }
        val vectors = type(context, spec, shape + rank)
        if (rank == 1) return columns[0] to vectors
        val joined = context.nextTempValue()
        emit(
            context, emitted,
            "$joined = stablehlo.concatenate ${columns.joinToString(", ")}, dim = $rank : (${columns.joinToString(", ") { column }}) -> $vectors",
        )
        return joined to vectors
    }

    private fun gatherElements(node: GraphNode, operands: List<String>, context: ConversionContext): ConversionResult {
        val data = shapeOf(node.inputs.getOrNull(0), "the data", node) ?: return failure(node)
        val index = shapeOf(node.inputs.getOrNull(1), "the indices", node) ?: return failure(node)
        val out = node.outputs.firstOrNull() ?: return ConversionResult.Failure("gatherElements has no output spec", null)
        val rank = data.size
        if (rank == 0 || index.size != rank) {
            return ConversionResult.Failure("gatherElements: indices of rank ${index.size} for data of rank $rank", null)
        }
        val dim = ((node.operation.parameters["dim"] as? Number)?.toInt() ?: 0).let { if (it < 0) it + rank else it }
        val emitted = mutableListOf<String>()
        val (vectors, vectorsType) = elementIndices(context, emitted, operands[1], node.inputs[1], index, dim)
        val all = (0 until rank).joinToString(", ")
        val result = context.nextTempValue()
        emit(
            context, emitted,
            "$result = \"stablehlo.gather\"(${operands[0]}, $vectors) <{dimension_numbers = #stablehlo.gather<" +
                "offset_dims = [], collapsed_slice_dims = [$all], start_index_map = [$all], index_vector_dim = $rank>, " +
                "slice_sizes = array<i64: ${data.joinToString(", ") { "1" }}>, indices_are_sorted = false}> " +
                ": (${type(context, node.inputs[0])}, $vectorsType) -> ${type(context, out)}",
        )
        return ConversionResult.Success(result, emitted)
    }

    private fun scatterNd(node: GraphNode, operands: List<String>, context: ConversionContext): ConversionResult {
        val data = shapeOf(node.inputs.getOrNull(0), "the data", node) ?: return failure(node)
        val index = shapeOf(node.inputs.getOrNull(1), "the indices", node) ?: return failure(node)
        shapeOf(node.inputs.getOrNull(2), "the updates", node) ?: return failure(node)
        val out = node.outputs.firstOrNull() ?: return ConversionResult.Failure("scatterNd has no output spec", null)
        if (index.isEmpty() || index.last() > data.size) {
            return ConversionResult.Failure("scatterNd: index rows of ${index.lastOrNull()} positions do not fit rank ${data.size}", null)
        }
        // A recorded or imported node names the reduction; one built with `dag { }` holds the enum.
        val combine = when (node.operation.parameters["reduction"]?.toString() ?: "NONE") {
            "NONE" -> null
            "ADD" -> "stablehlo.add"
            "MULTIPLY" -> "stablehlo.multiply"
            "MAX" -> "stablehlo.maximum"
            "MIN" -> "stablehlo.minimum"
            else -> return ConversionResult.Failure("scatterNd: unknown reduction ${node.operation.parameters["reduction"]}", null)
        }
        val k = index.last()
        val leading = (0 until k).joinToString(", ")
        val windowDims = (0 until data.size - k).joinToString(", ") { (index.size - 1 + it).toString() }
        val scalar = type(context, node.inputs[0], emptyList())
        val old = context.nextTempValue()
        val update = context.nextTempValue()
        val body = if (combine == null) {
            "stablehlo.return $update : $scalar"
        } else {
            val combined = context.nextTempValue()
            "$combined = $combine $old, $update : $scalar stablehlo.return $combined : $scalar"
        }
        val emitted = mutableListOf<String>()
        val result = context.nextTempValue()
        emit(
            context, emitted,
            "$result = \"stablehlo.scatter\"(${operands[0]}, ${operands[1]}, ${operands[2]}) <{scatter_dimension_numbers = " +
                "#stablehlo.scatter<update_window_dims = [$windowDims], inserted_window_dims = [$leading], " +
                "scatter_dims_to_operand_dims = [$leading], index_vector_dim = ${index.size - 1}>, " +
                // The region on the line of its operation, as the exporter's validator reads it.
                "indices_are_sorted = false, unique_indices = false}> ({ ^bb0($old: $scalar, $update: $scalar): $body }) : (${type(context, node.inputs[0])}, ${type(context, node.inputs[1])}, ${type(context, node.inputs[2])}) " +
                "-> ${type(context, out)}",
        )
        return ConversionResult.Success(result, emitted)
    }

    private fun topK(node: GraphNode, operands: List<String>, context: ConversionContext): ConversionResult {
        val spec = node.inputs.getOrNull(0)
        val data = shapeOf(spec, "the data", node) ?: return failure(node)
        val k = (node.operation.parameters["k"] as? Number)?.toInt()
            ?: return ConversionResult.Failure("topK has no k", null)
        val rank = data.size
        if (rank == 0) return ConversionResult.Failure("topK of a scalar", null)
        val dim = ((node.operation.parameters["dim"] as? Number)?.toInt() ?: -1).let { if (it < 0) it + rank else it }
        val largest = node.operation.parameters["largest"] as? Boolean ?: true
        val valueSpec = spec!!
        val indexSpec = node.outputs.getOrNull(1) ?: valueSpec.copy(dtype = "Int64")
        val isFloat = type(context, valueSpec, emptyList()).let { "xf" in it || "<f" in it || "bf16" in it }
        val emitted = mutableListOf<String>()

        // The axis at the end: swap it with the last one, and back afterwards.
        val swap = (0 until rank).map { if (it == dim) rank - 1 else if (it == rank - 1) dim else it }
        val moved = swap.map { data[it] }
        fun transpose(value: String, s: TensorSpec, from: List<Int>, to: List<Int>): String {
            if (dim == rank - 1) return value
            return context.nextTempValue().also {
                emit(
                    context, emitted,
                    "$it = stablehlo.transpose $value, dims = [${swap.joinToString(", ")}] : (${type(context, s, from)}) -> ${type(context, s, to)}",
                )
            }
        }
        // The reversed order for the smallest: -x for floats, ~x for integers (no overflow).
        fun reverse(value: String, shape: List<Int>): String {
            if (largest) return value
            val op = if (isFloat) "stablehlo.negate" else "stablehlo.not"
            return context.nextTempValue().also { emit(context, emitted, "$it = $op $value : ${type(context, valueSpec, shape)}") }
        }

        val input = reverse(transpose(operands[0], valueSpec, data, moved), moved)
        val top = moved.dropLast(1) + k
        val values = context.nextTempValue()
        val positions = context.nextTempValue()
        val i32 = indexSpec.copy(dtype = "Int32")
        emit(
            context, emitted,
            "$values, $positions = chlo.top_k($input, k = $k) : ${type(context, valueSpec, moved)} -> " +
                "(${type(context, valueSpec, top)}, ${type(context, i32, top)})",
        )
        val out = data.mapIndexed { i, d -> if (i == dim) k else d }
        val resultValues = transpose(reverse(values, top), valueSpec, top, out)
        val wide = context.nextTempValue()
        emit(context, emitted, "$wide = stablehlo.convert $positions : (${type(context, i32, top)}) -> ${type(context, indexSpec, top)}")
        val resultPositions = transpose(wide, indexSpec, top, out)
        context.setValueName(node.id, 0, resultValues)
        context.setValueName(node.id, 1, resultPositions)
        return ConversionResult.Success(resultValues, emitted)
    }
}
