package sk.ainet.lang.tensor

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.round

/**
 * How [pretty] and `toString()` print a tensor. The defaults are those of NumPy and PyTorch.
 *
 * @property precision digits after the decimal point for floating-point values.
 * @property threshold a tensor with more elements than this is shortened to its edges.
 * @property edgeItems rows, columns and so on kept at each end of a shortened dimension.
 * @property lineWidth characters per line before a row wraps.
 * @property header when `true`, the first line names the type and shape.
 */
public data class TensorPrintOptions(
    val precision: Int = 4,
    val threshold: Int = 1000,
    val edgeItems: Int = 3,
    val lineWidth: Int = 100,
    val header: Boolean = true,
) {
    init {
        require(precision in 0..12) { "precision must be 0..12, was $precision" }
        require(edgeItems >= 1) { "edgeItems must be at least 1, was $edgeItems" }
    }

    public companion object {
        /** What `toString()` of a tensor uses. Set it once to change every print, as `np.set_printoptions` does. */
        public var default: TensorPrintOptions = TensorPrintOptions()
    }
}

/**
 * This tensor as readable text: type and shape, then the values in aligned columns. A large tensor
 * shows its edges only, so a weight of millions of values prints in a few lines and reads only those.
 *
 * ```
 * Tensor<FP32>(2 x 3)
 * [[ 1.5000, -2.0000,  3.2500],
 *  [ 0.0000,  0.1235, 10.0000]]
 * ```
 *
 * `toString()` of a tensor is `pretty()` with [TensorPrintOptions.default], so `println(tensor)` and
 * the debugger show the same.
 */
public fun Tensor<*, *>.pretty(options: TensorPrintOptions = TensorPrintOptions.default): String {
    val dims = shape.dimensions
    val header = buildString {
        append("Tensor<").append(dtype.simpleName ?: "?").append(">(")
        append(if (dims.isEmpty()) "scalar" else dims.joinToString(" x "))
        append(")")
        id?.let { append(" ").append(it.canonical) }
        if (gradState.requiresGrad) append(" requiresGrad")
    }
    if (dims.any { it < 0 }) return header
    val body = try {
        TensorBody(this, dims, options).render()
    } catch (e: Exception) {
        "<values not readable: ${e::class.simpleName}>"
    }
    return if (options.header) "$header\n$body" else body
}

internal val FLOATING_TYPES: Set<String> = setOf("FP16", "BF16", "FP32", "FP64")

/** The indices of one dimension that are printed; `-1` stands for the gap. */
private fun shownIndices(size: Int, shorten: Boolean, edge: Int): IntArray =
    if (!shorten || size <= 2 * edge) IntArray(size) { it }
    else IntArray(2 * edge + 1) { if (it < edge) it else if (it == edge) -1 else size - (2 * edge - it) - 1 }

private class TensorBody(private val tensor: Tensor<*, *>, private val dims: IntArray, private val options: TensorPrintOptions) {
    private val shorten: Boolean = dims.fold(1L) { acc, d -> acc * d } > options.threshold
    private val shown: Array<IntArray> = Array(dims.size) { shownIndices(dims[it], shorten, options.edgeItems) }
    private val cells = HashMap<Long, String>()
    private var width = 0

    private fun key(index: IntArray): Long {
        var k = 0L
        for (d in index.indices) k = k * dims[d] + index[d]
        return k
    }

    private fun forEachShown(dim: Int, index: IntArray, action: (IntArray) -> Unit) {
        if (dim == dims.size) { action(index); return }
        for (i in shown[dim]) {
            if (i < 0) continue
            index[dim] = i
            forEachShown(dim + 1, index, action)
        }
    }

    fun render(): String {
        if (dims.any { it == 0 }) return "[]"
        val values = ArrayList<Pair<Long, Any?>>()
        forEachShown(0, IntArray(dims.size)) { values += key(it) to tensor.data.get(*it) }
        // By the type of the tensor, not of the value: in JS an Int is a Float too.
        val floating = tensor.dtype.simpleName in FLOATING_TYPES && values.all { it.second is Number }
        val format = if (floating) FloatFormat.of(values.map { (it.second as Number).toDouble() }, options.precision) else null
        for ((k, v) in values) {
            cells[k] = if (format != null) format.text((v as Number).toDouble()) else v.toString()
        }
        width = cells.values.maxOf { it.length }
        if (dims.isEmpty()) return cells.getValue(0L)
        val out = StringBuilder()
        write(0, IntArray(dims.size), out)
        return out.toString()
    }

    private fun write(dim: Int, index: IntArray, out: StringBuilder) {
        out.append('[')
        val last = dim == dims.size - 1
        var column = dim + 1
        shown[dim].forEachIndexed { n, i ->
            if (n > 0) {
                out.append(',')
                if (last) {
                    val next = if (i < 0) 3 else width
                    if (column + 1 + next > options.lineWidth) {
                        out.append('\n').append(" ".repeat(dim + 1)); column = dim + 1
                    } else {
                        out.append(' '); column += 2
                    }
                } else {
                    out.append("\n".repeat(dims.size - dim - 1)).append(" ".repeat(dim + 1))
                }
            }
            if (i < 0) {
                out.append("..."); column += 3
            } else {
                index[dim] = i
                if (last) {
                    out.append(cells.getValue(key(index)).padStart(width)); column += width
                } else {
                    write(dim + 1, index, out)
                }
            }
        }
        out.append(']')
    }
}

/** [values] as text, in the one format a tensor would print them in. */
internal fun formatFloats(values: List<Double>, precision: Int): List<String> {
    // All decimals are kept: these are single numbers in a line of text, not a column.
    val format = FloatFormat.of(values, precision).withAllDecimals()
    return values.map { format.text(it) }
}

/** One number format for all printed values of a tensor, chosen as NumPy chooses it. */
private class FloatFormat(private val scientific: Boolean, private val decimals: Int, private val precision: Int) {

    fun withAllDecimals(): FloatFormat = FloatFormat(scientific, precision, precision)

    fun text(v: Double): String = when {
        v.isNaN() -> "nan"
        v.isInfinite() -> if (v > 0) "inf" else "-inf"
        scientific -> scientificText(v, precision)
        else -> fixedText(v, precision).let { full ->
            // Every value keeps as many decimals as the one that needs most; the rest is padded with spaces.
            val dot = full.indexOf('.')
            if (dot < 0) full else full.substring(0, dot + 1 + decimals).padEnd(dot + 1 + decimals)
        }
    }

    companion object {
        fun of(values: List<Double>, precision: Int): FloatFormat {
            val finite = values.filter { it.isFinite() }.map { abs(it) }
            val nonZero = finite.filter { it != 0.0 }
            val max = finite.maxOrNull() ?: 0.0
            val min = nonZero.minOrNull() ?: 0.0
            val scientific = nonZero.isNotEmpty() && (max >= 1e8 || min < 1e-4 || max / min > 1e5)
            if (scientific) return FloatFormat(true, precision, precision)
            val decimals = values.filter { it.isFinite() }.maxOfOrNull { v ->
                fixedText(v, precision).substringAfter('.', "").trimEnd('0').length
            } ?: 0
            return FloatFormat(false, decimals, precision)
        }

        /** [v] with exactly [precision] digits after the point, without the platform's number formatting. */
        fun fixedText(v: Double, precision: Int): String {
            val scale = 10.0.pow(precision)
            val scaled = round(abs(v) * scale)
            val whole = floor(scaled / scale)
            val fraction = (scaled - whole * scale).toLong().toString().padStart(precision, '0')
            val sign = if (v < 0 && scaled != 0.0) "-" else ""
            return "$sign${whole.toLong()}.${if (precision == 0) "" else fraction}"
        }

        fun scientificText(v: Double, precision: Int): String {
            if (v == 0.0) return "0." + "0".repeat(precision) + "e+00"
            var exponent = floor(log10(abs(v))).toInt()
            var mantissa = abs(v) / 10.0.pow(exponent)
            val scale = 10.0.pow(precision)
            mantissa = round(mantissa * scale) / scale
            if (mantissa >= 10.0) { mantissa /= 10.0; exponent += 1 }
            val text = fixedText(mantissa, precision)
            val sign = if (v < 0) "-" else ""
            val expSign = if (exponent < 0) "-" else "+"
            return "$sign${text}e$expSign${abs(exponent).toString().padStart(2, '0')}"
        }
    }
}
