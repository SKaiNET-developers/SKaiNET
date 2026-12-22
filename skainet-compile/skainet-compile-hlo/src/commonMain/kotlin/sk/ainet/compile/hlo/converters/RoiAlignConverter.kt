package sk.ainet.compile.hlo.converters

import sk.ainet.compile.hlo.ConversionContext
import sk.ainet.compile.hlo.ConversionResult
import sk.ainet.compile.hlo.StableHloOperationConverter
import sk.ainet.lang.graph.GraphNode
import sk.ainet.lang.tensor.ops.TensorSpec

/**
 * `roiAlign` in the mode average with a fixed number of sample points (#1751).
 *
 * The mean of the bilinear samples of a cell separates into the two axes: the weight of the
 * pixel `(h, w)` in the cell `(p, q)` of a region is `Ay[p, h] * Ax[q, w]`, where `Ay` holds,
 * for every row of cells, the summed weights of its sample rows on the rows of the map, and
 * `Ax` the same for the columns. Both are computed from the regions in the graph, and the
 * result is two `stablehlo.dot_general`: no element is gathered. The picture of a region is
 * a one-hot factor of `Ay`, so the first product also selects the picture.
 *
 * Not exported: the mode max, which does not separate (it is the largest weighted neighbour of
 * any point), and `samplingRatio = 0`, where the number of points depends on the size of the
 * region and so on the data.
 *
 * The form was compiled with `iree-compile` 3.11 and run; the results are those of a NumPy
 * port of the CPU kernel, for regions inside the map, past its edges and outside it.
 */
public class RoiAlignConverter : StableHloOperationConverter {

    override val supportedOperations: Set<String> = setOf("roiAlign")

    override fun convert(node: GraphNode, operands: List<String>, context: ConversionContext): ConversionResult {
        if (node.operation.name != "roiAlign") {
            return ConversionResult.Unsupported(node.operation.name, "Operation not supported by RoiAlignConverter")
        }
        val parameters = node.operation.parameters
        if (parameters["mode"]?.toString() == "MAX") {
            return ConversionResult.Unsupported("roiAlign", "roiAlign in the mode max is not exported: it does not separate into the two axes")
        }
        val samples = (parameters["samplingRatio"] as? Number)?.toInt() ?: 0
        if (samples <= 0) {
            return ConversionResult.Unsupported(
                "roiAlign", "roiAlign with samplingRatio = 0 is not exported: the number of sample points depends on the regions",
            )
        }
        val mapSpec = node.inputs.getOrNull(0)
        val roiSpec = node.inputs.getOrNull(1)
        val pictureSpec = node.inputs.getOrNull(2)
        val out = node.outputs.firstOrNull()
        val map = mapSpec?.shape
        val rois = roiSpec?.shape
        if (mapSpec == null || roiSpec == null || pictureSpec == null || out == null || map == null || rois == null ||
            map.size != 4 || rois.size != 2 || (map + rois).any { it <= 0 }
        ) {
            return ConversionResult.Failure("roiAlign needs static shapes [pictures, channels, height, width] and [regions, 4]", null)
        }
        val outH = (parameters["outputHeight"] as? Number)?.toInt() ?: 1
        val outW = (parameters["outputWidth"] as? Number)?.toInt() ?: 1
        val scale = (parameters["spatialScale"] as? Number)?.toFloat() ?: 1f
        val aligned = parameters["aligned"] as? Boolean ?: true

        val e = Emitter(context, roiSpec)
        val (pictures, channels, height, width) = map
        val regions = rois[0]
        val ay = e.axis(operands[1], regions, first = 1, cells = outH, samples, length = height, scale, aligned)
        val ax = e.axis(operands[1], regions, first = 0, cells = outW, samples, length = width, scale, aligned)

        // The picture of a region as a factor: [regions, pictures], 1 at its picture.
        val pictureType = e.type(pictureSpec, listOf(regions, pictures))
        val numbers = e.op("stablehlo.iota dim = 1 : $pictureType")
        val own = e.op(
            "stablehlo.broadcast_in_dim ${operands[2]}, dims = [0] : (${e.type(pictureSpec, listOf(regions))}) -> $pictureType",
        )
        val isOwn = e.op("stablehlo.compare EQ, $numbers, $own : ($pictureType, $pictureType) -> ${e.mask(listOf(regions, pictures))}")
        val picked = e.select(isOwn, e.splat(1f, listOf(regions, pictures)), e.splat(0f, listOf(regions, pictures)), listOf(regions, pictures))

        val full = listOf(outH, regions, pictures, height)
        val rowsOfPicture = e.binary(
            "multiply",
            e.broadcast(ay, listOf(outH, regions, height), "0, 1, 3", full),
            e.broadcast(picked, listOf(regions, pictures), "1, 2", full),
            full,
        )
        // Rows first, which also selects the picture; then the columns, region by region.
        val rowsDone = listOf(outH, regions, channels, width)
        val overRows = e.op(
            "stablehlo.dot_general $rowsOfPicture, ${operands[0]}, contracting_dims = [2, 3] x [0, 2] : " +
                "(${e.floats(full)}, ${e.type(mapSpec, map)}) -> ${e.type(mapSpec, rowsDone)}",
        )
        val both = listOf(regions, outH, channels, outW)
        val overColumns = e.op(
            "stablehlo.dot_general $overRows, $ax, batching_dims = [1] x [1], contracting_dims = [3] x [2] : " +
                "(${e.type(mapSpec, rowsDone)}, ${e.floats(listOf(outW, regions, width))}) -> ${e.type(mapSpec, both)}",
        )
        val result = e.op(
            "stablehlo.transpose $overColumns, dims = [0, 2, 1, 3] : (${e.type(mapSpec, both)}) -> ${e.type(out, out.shape ?: emptyList())}",
        )
        return ConversionResult.Success(result, e.emitted)
    }

    /** Writes operations of the region's float type and keeps what it wrote. */
    private class Emitter(private val context: ConversionContext, private val floatSpec: TensorSpec) {
        val emitted = mutableListOf<String>()

        fun type(spec: TensorSpec, shape: List<Int>): String = context.getTypeMapper().mapTensorType(spec.copy(shape = shape))
        fun floats(shape: List<Int>): String = type(floatSpec, shape)
        fun mask(shape: List<Int>): String = "tensor<${shape.joinToString("x")}xi1>"

        fun op(text: String): String {
            val name = context.nextTempValue()
            val line = "$name = $text"
            context.emitOperation(line)
            emitted += line
            return name
        }

        fun splat(value: Float, shape: List<Int>): String = op("stablehlo.constant dense<${literal(value)}> : ${floats(shape)}")
        fun binary(name: String, a: String, b: String, shape: List<Int>): String = op("stablehlo.$name $a, $b : ${floats(shape)}")
        fun broadcast(value: String, from: List<Int>, dims: String, to: List<Int>): String =
            op("stablehlo.broadcast_in_dim $value, dims = [$dims] : (${floats(from)}) -> ${floats(to)}")
        fun compare(how: String, a: String, b: String, shape: List<Int>): String =
            op("stablehlo.compare $how, $a, $b : (${floats(shape)}, ${floats(shape)}) -> ${mask(shape)}")
        fun select(mask: String, a: String, b: String, shape: List<Int>): String =
            op("stablehlo.select $mask, $a, $b : ${mask(shape)}, ${floats(shape)}")

        /**
         * `[cells, regions, length]`: the weight of every pixel of one axis in every cell of a
         * region, the mean over the [samples] points of the cell. [first] is the column of the
         * region's start on this axis (its end is two further).
         */
        fun axis(
            rois: String, regions: Int, first: Int, cells: Int, samples: Int, length: Int, scale: Float, aligned: Boolean,
        ): String {
            val column = listOf(regions, 1)
            val points = cells * samples
            val grid = listOf(regions, points)
            fun edge(at: Int): String {
                val raw = op("stablehlo.slice $rois [0:$regions, $at:${at + 1}] : (${floats(listOf(regions, 4))}) -> ${floats(column)}")
                val scaled = binary("multiply", raw, splat(scale, column), column)
                return if (aligned) binary("subtract", scaled, splat(0.5f, column), column) else scaled
            }
            val start = edge(first)
            var size = binary("subtract", edge(first + 2), start, column)
            // The older form: a region is at least one pixel wide and high.
            if (!aligned) size = binary("maximum", size, splat(1f, column), column)
            val bin = binary("divide", size, splat(cells.toFloat(), column), column)
            // The points of a cell, in cells: cell + (point + 0.5) / samples.
            val steps = (0 until points).joinToString(", ") { literal(it / samples + (it % samples + 0.5f) / samples) }
            val offsets = op("stablehlo.constant dense<[[$steps]]> : ${floats(listOf(1, points))}")
            val raw = binary(
                "add",
                broadcast(start, column, "0, 1", grid),
                binary("multiply", broadcast(offsets, listOf(1, points), "0, 1", grid), broadcast(bin, column, "0, 1", grid), grid),
                grid,
            )
            // More than a pixel outside the map: the point counts as 0.
            val inside = op(
                "stablehlo.and ${compare("GE", raw, splat(-1f, grid), grid)}, ${compare("LE", raw, splat(length.toFloat(), grid), grid)} : ${mask(grid)}",
            )
            val last = splat((length - 1).toFloat(), grid)
            val clamped = binary("maximum", raw, splat(0f, grid), grid)
            val low = binary("minimum", op("stablehlo.floor $clamped : ${floats(grid)}"), last, grid)
            val high = binary("minimum", binary("add", low, splat(1f, grid), grid), last, grid)
            // At the last pixel and beyond the point sits on it: the weight of `high` is 0.
            val position = binary("minimum", clamped, last, grid)
            val toHigh = binary("subtract", position, low, grid)
            val toLow = binary("subtract", splat(1f, grid), toHigh, grid)
            val zero = splat(0f, grid)
            val wide = listOf(regions, points, length)
            val pixel = op("stablehlo.iota dim = 2 : ${floats(wide)}")
            fun onPixel(index: String, weight: String): String {
                val kept = select(inside, weight, zero, grid)
                val here = compare("EQ", pixel, broadcast(index, grid, "0, 1", wide), wide)
                return select(here, broadcast(kept, grid, "0, 1", wide), splat(0f, wide), wide)
            }
            val weights = binary("add", onPixel(low, toLow), onPixel(high, toHigh), wide)
            // The mean over the points of a cell: [cells, points] times [regions, points, length].
            val share = (0 until cells).joinToString(", ") { cell ->
                "[" + (0 until points).joinToString(", ") { if (it / samples == cell) literal(1f / samples) else "0.0" } + "]"
            }
            val pool = op("stablehlo.constant dense<[$share]> : ${floats(listOf(cells, points))}")
            return op(
                "stablehlo.dot_general $pool, $weights, contracting_dims = [1] x [1] : " +
                    "(${floats(listOf(cells, points))}, ${floats(wide)}) -> ${floats(listOf(cells, regions, length))}",
            )
        }

        private fun literal(value: Float): String {
            val text = value.toString()
            return if ('.' in text || 'E' in text || 'e' in text) text else "$text.0"
        }
    }
}
