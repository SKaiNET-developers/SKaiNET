package sk.ainet.lang.nn.topology

import sk.ainet.lang.tensor.TensorId

/**
 * The parameters and buffers of a model with their ids, in the order of the tree. The ids follow the rule of
 * [assignTensorIds]; unlike there, two tensors with the same id are an error and nothing is written to a tensor.
 *
 * A layer that the model uses in several places is listed once, under its first id.
 */
internal class ModelTensors private constructor(
    val parameters: Map<TensorId, ModuleParameter<*, *>>,
    val buffers: Map<TensorId, ModuleBuffer<*, *>>,
) {
    // By name first, because a ModuleParameter compares by value and two of them can hold the same tensor.
    private val byName: Map<String, List<Pair<ModuleParameter<*, *>, TensorId>>> =
        parameters.entries.map { (id, parameter) -> parameter to id }.groupBy { (parameter, _) -> parameter.name }

    /** The id of [parameter], which must be this very object. */
    fun idOf(parameter: ModuleParameter<*, *>): TensorId {
        val entry = byName[parameter.name].orEmpty().firstOrNull { (candidate, _) -> candidate === parameter }
        return requireNotNull(entry) { "the optimizer has a parameter '${parameter.name}' that is not in the model" }.second
    }

    companion object {
        /** @throws IllegalArgumentException if two different tensors have the same id, naming each such id */
        fun of(model: ModuleNode, root: String): ModelTensors {
            val parameters = LinkedHashMap<TensorId, ModuleParameter<*, *>>()
            val buffers = LinkedHashMap<TensorId, ModuleBuffer<*, *>>()
            val repeated = LinkedHashSet<TensorId>()
            val visited = HashMap<String, MutableList<ModuleNode>>()

            fun visit(node: ModuleNode, segments: List<String>) {
                val sameName = visited.getOrPut(node.name) { ArrayList() }
                if (sameName.any { it === node }) return
                sameName += node
                for (parameter in node.params) {
                    val id = TensorId(segments, parameterShortName(node, parameter.name))
                    val known = parameters[id]
                    if (known == null && id !in buffers) parameters[id] = parameter else if (known !== parameter) repeated += id
                }
                if (node is ModuleBuffers<*, *>) {
                    for (buffer in node.buffers) {
                        val id = TensorId(segments, buffer.name)
                        if (id in parameters || id in buffers) repeated += id else buffers[id] = buffer
                    }
                }
                for (child in node.children) {
                    val segment = child.name.ifEmpty { child.id }
                    visit(child, if (segment.isEmpty()) segments else segments + segment)
                }
            }
            visit(model, listOf(root))
            require(repeated.isEmpty()) {
                "Several tensors of the model have the same id: ${repeated.joinToString()}. " +
                    "Give the layers or blocks they belong to different names."
            }
            return ModelTensors(parameters, buffers)
        }
    }
}
