package sk.ainet.lang.nn.topology

/**
 * One layer found by [select].
 *
 * @property path where the layer is in the model that was searched: the names from the model down, joined by `/`,
 *   without the name of the model itself. It is what [bindPaths] with `base = ""` gives the layer.
 * @property module the layer
 */
public class SelectedLayer(public val path: String, public val module: ModuleNode) {
    override fun toString(): String = "SelectedLayer($path)"
}

/**
 * Finds layers by role and by name (SKEEP-012).
 *
 * | Selector | Finds |
 * |---|---|
 * | `.norm` | every layer with the role `norm` |
 * | `block.0/fc` | the layer at this path; `/` separates levels |
 * | `.block .norm` | layers with the role `norm` anywhere inside a layer with the role `block` |
 * | `.block fc` | the layer named `fc` directly inside each block |
 * | `.block[0]`, `.block[0..3]` | the first one, the first four |
 *
 * The rules:
 *
 * 1. Steps are separated by a space. Each step searches inside the results of the one before; the first step
 *    searches inside this node. A step never finds the node it searches in.
 * 2. A step that starts with a dot is a role and is found at any depth. Any other step is a path and starts
 *    directly below.
 * 3. An index counts from 0 within each result of the step before: `.block .norm[0]` is the first norm of every
 *    block. A range includes its end. An index past the end finds nothing.
 * 4. Results come in the order of the model, and each layer once.
 *
 * A name can't be selected if it contains a space or `/`, or ends in an index such as `[0]`.
 *
 * @throws IllegalArgumentException if the selector is not well-formed, or if nothing is found; the message names
 *   the step that failed, and for a role that no layer has it lists the roles of the model
 * @see selectOrEmpty
 */
public fun ModuleNode.select(selector: String): List<SelectedLayer> = Selector.parse(selector).run(this, failIfEmpty = true)

/**
 * As [select], but an empty list when nothing is found.
 *
 * @throws IllegalArgumentException if the selector is not well-formed
 */
public fun ModuleNode.selectOrEmpty(selector: String): List<SelectedLayer> =
    Selector.parse(selector).run(this, failIfEmpty = false)

/** True if [role] can be written in a selector: ASCII letters, digits and `_`, not starting with a digit. */
internal fun isRoleName(role: String): Boolean =
    role.isNotEmpty() && !role[0].isAsciiDigit() && role.all { it.isAsciiLetter() || it.isAsciiDigit() || it == '_' }

/** Checks the roles a model definition gives a layer. */
internal fun requireRoleNames(roles: Set<String>, layer: String) {
    val wrong = roles.filterNot(::isRoleName)
    require(wrong.isEmpty()) {
        "Roles of '$layer' that can't be used in a selector: ${wrong.joinToString { "'$it'" }}. " +
            "A role is written in ASCII letters, digits and '_', and doesn't start with a digit."
    }
}

private fun Char.isAsciiDigit(): Boolean = this in '0'..'9'
private fun Char.isAsciiLetter(): Boolean = this in 'a'..'z' || this in 'A'..'Z'

private class Step(val text: String, val role: String?, val path: List<String>, val first: Int, val last: Int)

private class Selector(private val text: String, private val steps: List<Step>) {

    fun run(root: ModuleNode, failIfEmpty: Boolean): List<SelectedLayer> {
        var current = listOf(SelectedLayer("", root))
        for ((position, step) in steps.withIndex()) {
            val next = ArrayList<SelectedLayer>()
            for (context in current) {
                val found = if (step.role != null) withRole(context, step.role) else listOfNotNull(atPath(context, step.path))
                for (i in step.first..minOf(step.last, found.size - 1)) next += found[i]
            }
            if (next.isEmpty()) {
                if (failIfEmpty) throw IllegalArgumentException(nothingFound(root, position, current))
                return emptyList()
            }
            current = if (current.size == 1) next else inModelOrder(root, next)
        }
        return current
    }

    private fun withRole(context: SelectedLayer, role: String): List<SelectedLayer> {
        val out = ArrayList<SelectedLayer>()
        walk(context) { if (role in it.module.roles) out += it }
        return out
    }

    private fun atPath(context: SelectedLayer, path: List<String>): SelectedLayer? {
        var node = context.module
        for (segment in path) node = node.children.firstOrNull { segmentOf(it) == segment } ?: return null
        return SelectedLayer(join(context.path, path.joinToString("/")), node)
    }

    /** Several steps before can reach one layer, and their results are not in one order: each layer once, as the model has them. */
    private fun inModelOrder(root: ModuleNode, found: List<SelectedLayer>): List<SelectedLayer> {
        val out = ArrayList<SelectedLayer>()
        walk(SelectedLayer("", root)) { layer ->
            if (found.any { it.module === layer.module } && out.none { it.module === layer.module }) out += layer
        }
        return out
    }

    private fun nothingFound(root: ModuleNode, position: Int, searched: List<SelectedLayer>): String {
        val step = steps[position]
        val before = steps.take(position).joinToString(" ") { it.text }
        val where = if (position == 0) "" else " inside '$before'"
        val index = if (step.first == 0 && step.last == Int.MAX_VALUE) null else step.text.substring(step.text.lastIndexOf('['))
        val reason = when {
            step.role != null -> {
                val all = ArrayList<SelectedLayer>().also { walk(SelectedLayer("", root)) { l -> it += l } }
                val inside = searched.sumOf { withRole(it, step.role).size }
                when {
                    all.none { step.role in it.module.roles } ->
                        "no layer has the role '${step.role}'.\nRoles in this model: " +
                            all.flatMap { it.module.roles }.distinct().sorted().joinToString().ifEmpty { "none" }
                    inside == 0 -> "no layer$where has the role '${step.role}'."
                    else -> "the index $index is past the last layer with the role '${step.role}'$where."
                }
            }
            index != null && searched.any { atPath(it, step.path) != null } ->
                "a path names one layer, so the only index it can have is [0]."
            else -> {
                val names = searched.flatMap { it.module.children }.map(::segmentOf).distinct()
                "no layer is at the path '${step.path.joinToString("/")}'$where.\nLayers directly there: " +
                    names.take(MAX_NAMES).joinToString().ifEmpty { "none" } + if (names.size > MAX_NAMES) ", ..." else ""
            }
        }
        return "Nothing matches '$text': $reason"
    }

    companion object {
        private const val MAX_NAMES = 20

        fun parse(text: String): Selector {
            val parts = text.split(' ').filter { it.isNotEmpty() }
            require(parts.isNotEmpty()) { "A selector can't be empty." }
            return Selector(text, parts.map { step(text, it) })
        }

        private fun step(selector: String, text: String): Step {
            fun fail(why: String): Nothing = throw IllegalArgumentException("Selector '$selector', step '$text': $why")
            var body = text
            var first = 0
            var last = Int.MAX_VALUE
            if (text.endsWith("]")) {
                val open = text.lastIndexOf('[')
                if (open < 0) fail("']' without '['.")
                body = text.substring(0, open)
                val index = text.substring(open + 1, text.length - 1)
                val ends = index.split("..")
                val numbers = ends.map { it.toIntOrNull() }
                if (ends.size > 2 || numbers.any { it == null || it < 0 } || ends.any { !it.all { c -> c.isAsciiDigit() } }) {
                    fail("an index is a number such as [0], or a range such as [0..3].")
                }
                first = numbers[0]!!
                last = numbers[numbers.size - 1]!!
                if (last < first) fail("the range ends before it starts.")
            }
            if (body.startsWith(".")) {
                val role = body.substring(1)
                if (!isRoleName(role)) {
                    fail(
                        "'$role' is no role. A role is written in ASCII letters, digits and '_', and doesn't start with " +
                            "a digit. A name that starts with a dot can't be selected."
                    )
                }
                return Step(text, role, emptyList(), first, last)
            }
            if (body.isEmpty()) fail("an index needs a role or a path before it.")
            val path = body.split('/')
            if (path.any { it.isEmpty() }) fail("a path has a name between every '/', and none at its start or end.")
            return Step(text, null, path, first, last)
        }

        private fun segmentOf(node: ModuleNode): String = node.name.ifEmpty { node.id }

        private fun join(parent: String, child: String): String = if (parent.isEmpty()) child else "$parent/$child"

        /** Every layer below [from], in the order of the model, with its path. Not [from] itself. */
        private fun walk(from: SelectedLayer, visit: (SelectedLayer) -> Unit) {
            for (child in from.module.children) {
                val layer = SelectedLayer(join(from.path, segmentOf(child)), child)
                visit(layer)
                walk(layer, visit)
            }
        }
    }
}
