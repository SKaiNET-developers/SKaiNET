package sk.ainet.lang.nn.reflection

import sk.ainet.lang.nn.topology.ModuleNode

/**
 * How [summary] prints a model.
 *
 * @property fold when `true`, layers that follow each other and are built alike print once, as `18 x Block(...)`.
 * @property maxDepth layers below this depth are not printed; their parameters still count. `null` prints all.
 * @property parameters when `true`, every line ends with the parameters below it.
 */
public data class SummaryOptions(
    val fold: Boolean = true,
    val maxDepth: Int? = null,
    val parameters: Boolean = true,
)

/**
 * This model as a tree: every layer with its name, type and settings, the parameters below it, and the totals.
 * It reads the model as it is built; no input and no forward pass are needed.
 *
 * ```
 * Sequential(
 *   (linear-1): Linear(in=4, out=8, bias=true)  40
 *   (blocks): Sequential(
 *     (linear-0 .. linear-2): 3 x Linear(in=8, out=8, bias=true)  72 each
 *   )  216
 *   (linear-4): Linear(in=8, out=2, bias=true)  18
 * )
 * Parameters: 274 (trainable 274)
 * ```
 *
 * A layer says what to print in the parentheses with [ModuleNode.attributes]. For the output shape of every
 * layer use `describe(input, ctx, dtype)`, which runs the model once.
 */
public fun ModuleNode.summary(options: SummaryOptions = SummaryOptions()): String {
    val out = StringBuilder()
    write(this, label = null, repeat = 1, depth = 0, options, out)
    val all = distinctParameters(this)
    val total = all.sumOf { it.value.shape.volume.toLong() }
    val trainable = all.filter { it.requiresGrad }.sumOf { it.value.shape.volume.toLong() }
    out.append("Parameters: ").append(grouped(total)).append(" (trainable ").append(grouped(trainable)).append(")")
    return out.toString()
}

/** Type, name and settings on one line. `toString()` of a module. */
internal fun oneLine(node: ModuleNode): String = buildString {
    append(typeName(node)).append("(name=").append(node.name)
    for ((k, v) in node.attributes) append(", ").append(k).append("=").append(text(v))
    if (node.children.isNotEmpty()) {
        append(", layers=").append(node.children.size)
        append(", parameters=").append(grouped(distinctParameters(node).sumOf { it.value.shape.volume.toLong() }))
    }
    append(")")
}

private fun typeName(node: ModuleNode): String = node::class.simpleName ?: "Module"

private fun text(value: Any?): String = when (value) {
    is Pair<*, *> -> "(${text(value.first)}, ${text(value.second)})"
    is Triple<*, *, *> -> "(${text(value.first)}, ${text(value.second)}, ${text(value.third)})"
    is Collection<*> -> value.joinToString(", ", "[", "]") { text(it) }
    is IntArray -> value.joinToString(", ", "[", "]")
    is Float -> value.toString()
    else -> value.toString()
}

private fun head(node: ModuleNode): String =
    typeName(node) + "(" + node.attributes.entries.joinToString(", ") { "${it.key}=${text(it.value)}" }

/** What a layer looks like without its names: layers with the same signature fold into one line. */
private fun signature(node: ModuleNode): String = buildString {
    append(head(node))
    append(node.params.joinToString(",", "{", "}") { it.value.shape.dimensions.joinToString("x") })
    for (child in node.children) append("|").append(signature(child))
    append(")")
}

private fun distinctParameters(node: ModuleNode): List<sk.ainet.lang.nn.topology.ModuleParameter<*, *>> {
    val seen = ArrayList<sk.ainet.lang.nn.topology.ModuleParameter<*, *>>()
    fun visit(n: ModuleNode) {
        // A tensor shared by two layers, such as a tied output head, counts once.
        for (p in n.params) if (seen.none { it.value === p.value }) seen += p
        n.children.forEach(::visit)
    }
    visit(node)
    return seen
}

private fun write(node: ModuleNode, label: String?, repeat: Int, depth: Int, options: SummaryOptions, out: StringBuilder) {
    val indent = "  ".repeat(depth)
    out.append(indent)
    if (label != null) out.append("(").append(label).append("): ")
    if (repeat > 1) out.append(repeat).append(" x ")
    out.append(head(node))
    val count = distinctParameters(node).sumOf { it.value.shape.volume.toLong() }
    val tail = if (options.parameters && depth > 0 && count > 0) {
        "  " + grouped(count) + if (repeat > 1) " each" else ""
    } else ""
    val children = node.children
    val cut = options.maxDepth != null && depth >= options.maxDepth
    if (children.isEmpty() || cut) {
        if (children.isNotEmpty()) out.append(if (node.attributes.isEmpty()) "..." else ", ...")
        out.append(")").append(tail).append('\n')
        return
    }
    out.append(if (node.attributes.isEmpty()) "" else ",").append('\n')
    var i = 0
    while (i < children.size) {
        var j = i + 1
        if (options.fold) {
            val sig = signature(children[i])
            while (j < children.size && signature(children[j]) == sig) j++
        }
        val first = children[i]
        val childLabel = if (j - i > 1) "${first.name} .. ${children[j - 1].name}" else first.name
        write(first, childLabel, j - i, depth + 1, options, out)
        i = j
    }
    out.append(indent).append(")").append(tail).append('\n')
}

/** 1234567 as `1,234,567`. */
private fun grouped(n: Long): String {
    val digits = n.toString()
    val out = StringBuilder()
    for ((k, c) in digits.withIndex()) {
        if (k > 0 && (digits.length - k) % 3 == 0) out.append(',')
        out.append(c)
    }
    return out.toString()
}
