package sk.ainet.lang.nn.topology

import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.tensor.TensorIdBearer

/**
 * Result of [assignTensorIds]: every parameter tensor of the tree keyed by its [TensorId], and the
 * ids whose tensor could not carry the id (not a [TensorIdBearer]) — they are still in [tensors].
 */
public data class TensorIdAssignment(
    val tensors: Map<TensorId, Tensor<*, *>>,
    val notCarried: List<TensorId>,
) {
    public operator fun get(id: TensorId): Tensor<*, *>? = tensors[id]
    public operator fun get(canonical: String): Tensor<*, *>? = tensors[TensorId.parse(canonical)]
}

/**
 * Assign a [TensorId] to every parameter tensor in this module tree, derived from the module
 * structure: the id's module path is the chain of module names from [root] down (the same segments
 * [bindPaths] uses, so `id.legacyPath()` equals the node's `path`), and its parameter is the
 * parameter's short name (`weight` for a parameter registered as `"<module>.weight"`).
 *
 * Idempotent — running it twice yields the same ids — and free of side effects on tensors that
 * cannot carry an id (reported in [TensorIdAssignment.notCarried]). No runtime code path changes:
 * an id is metadata on the parameter tensor.
 *
 * Two different parameters with the same id are an error that names the id, and then no id is assigned. A layer
 * that is used twice is one layer and no error.
 *
 * ```
 * val ids = model.assignTensorIds("model")
 * ids["model.layers.blk.0.attn.weight"]   // the tensor
 * ```
 *
 * @throws IllegalArgumentException if two different parameters have the same id
 */
public fun ModuleNode.assignTensorIds(root: String = name): TensorIdAssignment {
    val tensors = LinkedHashMap<TensorId, Tensor<*, *>>()
    val repeated = LinkedHashSet<TensorId>()
    for ((id, p) in parameterIds(root)) {
        val earlier = tensors.put(id, p.value)
        if (earlier != null && earlier !== p.value) repeated += id
    }
    require(repeated.isEmpty()) {
        "Several parameters have the same id: ${repeated.joinToString { it.canonical }}. " +
            "Give the layers they belong to different names."
    }
    val notCarried = ArrayList<TensorId>()
    for ((id, t) in tensors) if (t is TensorIdBearer) t.id = id else notCarried += id
    return TensorIdAssignment(tensors, notCarried)
}

/**
 * The [TensorId] of every parameter in this module tree, in the order the tree is walked, as
 * [assignTensorIds] derives it. Nothing is assigned and nothing is checked: a layer that is used
 * twice is listed twice, and two different parameters can have the same id.
 */
public fun ModuleNode.parameterIds(root: String = name): List<Pair<TensorId, ModuleParameter<*, *>>> {
    val out = ArrayList<Pair<TensorId, ModuleParameter<*, *>>>()
    fun visit(node: ModuleNode, segments: List<String>) {
        for (p in node.params) out += TensorId(segments, parameterShortName(node, p.name)) to p
        for (child in node.children) {
            val seg = child.name.ifEmpty { child.id }
            visit(child, if (seg.isEmpty()) segments else segments + seg)
        }
    }
    visit(this, if (root.isEmpty()) emptyList() else listOf(root))
    return out
}

/** `"<moduleName>.weight"` → `weight`; a name without the module prefix is returned unchanged. */
internal fun parameterShortName(node: ModuleNode, parameterName: String): String {
    val prefix = node.name + "."
    return when {
        node.name.isNotEmpty() && parameterName.startsWith(prefix) && parameterName.length > prefix.length ->
            parameterName.substring(prefix.length)
        else -> parameterName
    }
}
