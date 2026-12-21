package sk.ainet.io.weights

import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.nn.topology.ModuleParameters
import sk.ainet.lang.nn.topology.parameterIds
import sk.ainet.lang.tensor.TensorId
import sk.ainet.lang.types.DType

/**
 * What the shape fallback does when shape and role do not single out one tensor for a parameter.
 */
public enum class AmbiguousShapeMatch {
    /**
     * Change no parameter and report the parameters and their candidates
     * ([WeightMapper.MappingResult.ambiguousParams]). Which tensor a parameter gets must not
     * depend on the order of the list.
     */
    REJECT,

    /**
     * Give each parameter the first tensor of its shape and role that is still free, in the order
     * of the list. For a file whose tensors have no usable names and are known to be in the order
     * of the module's parameters. A file in another order loads without an error and computes
     * with the wrong weights.
     */
    IN_ORDER,
}

/**
 * Configuration for weight mapping behavior.
 *
 * @property usePathBasedMatching Whether to match by name: the parameter's path in the module tree (its
 *                        `TensorId`), and a `model.*` segment of the DSL module path
 * @property fallbackToShapeMatching Whether a parameter no name matched may take the tensor of its shape and role
 * @property debug Whether to print debug information during mapping
 * @property nameResolver Optional resolver that translates module paths/param names to tensor names.
 *                        When provided, this takes priority over the default name matching.
 * @property ambiguousShapeMatch What the shape fallback does when several tensors or several parameters share a
 *                        shape and role
 */
public data class MappingConfig(
    val usePathBasedMatching: Boolean = true,
    val fallbackToShapeMatching: Boolean = true,
    val debug: Boolean = false,
    val nameResolver: WeightNameResolver? = null,
    val ambiguousShapeMatch: AmbiguousShapeMatch = AmbiguousShapeMatch.REJECT,
)

/**
 * Unified weight mapping utility for applying loaded weights to SKaiNET modules.
 *
 * This object provides format-agnostic weight mapping logic that can be used
 * by any model loader (ONNX, GGUF, SafeTensors, etc.). It supports:
 *
 * - Name matching: an explicit resolver, the parameter's path in the module tree (its `TensorId`), `model.*`
 *   layer paths
 * - Shape-based fallback for a parameter no name matched, when its shape singles out one tensor
 * - Debug mode for troubleshooting mapping issues
 *
 * Which tensor a parameter gets does not depend on the order of the tensors, unless
 * [AmbiguousShapeMatch.IN_ORDER] asks for that.
 *
 * Example usage:
 * ```kotlin
 * val tensors: List<WeightTensor<FP32, Float>> = loader.loadWeights(modelFile)
 * val result = WeightMapper.applyWeights(module, tensors)
 * WeightMapper.validateAllParametersMapped(result)
 * ```
 */
public object WeightMapper {

    /**
     * Result of mapping weights to module parameters.
     *
     * @property mapped Number of parameters that were successfully mapped
     * @property total Total number of parameters in the module
     * @property missingParams List of parameters that could not be mapped (with shapes)
     * @property unusedTensors List of tensors that were not used (with shapes)
     * @property ambiguousParams Parameters whose shape and role fit more than one tensor, or whose only
     *                        candidate fits another parameter as well, each with its candidates. When this is
     *                        not empty no parameter was changed and [mapped] is 0.
     */
    public data class MappingResult(
        val mapped: Int,
        val total: Int,
        val missingParams: List<String>,
        val unusedTensors: List<String>,
        val ambiguousParams: List<String> = emptyList(),
    )

    /**
     * Internal holder for parameter with its module path.
     */
    private data class ParamWithPath(
        val param: ModuleParameter<*, *>,
        val modulePath: String,
        val id: TensorId,
    )

    /**
     * Apply weights to a module using name-based matching with shape-based fallback.
     *
     * Every parameter is first matched by name, in this order:
     * 1. the tensor [MappingConfig.nameResolver] names for it;
     * 2. the tensor named after the parameter's path in the module tree, its [TensorId]
     *    (`model.head.score.weight`). A file may leave out leading segments (`score.weight`) or put its own
     *    in front (`module.model.head.score.weight`); the longest part of the path that a name ends with
     *    decides, and only when it singles out one tensor for the parameter and one parameter for the tensor;
     * 3. a tensor of its shape and role under the `model.*` layer of its DSL module path
     *    (e.g. "_m0_cv1" -> ".m.0.cv1"), when the layer holds one such parameter and one such tensor.
     *
     * Only then does a parameter without a tensor take one by shape and role, and only if that is the one
     * free tensor of this shape and role and no other parameter is waiting for it.
     *
     * Where a layer or a shape leaves a choice between tensors or between parameters and no name decides,
     * the parameter is ambiguous: nothing is applied, and the result lists it
     * ([MappingResult.ambiguousParams]). [AmbiguousShapeMatch.IN_ORDER] takes the tensors in the order of
     * the list instead.
     *
     * The whole mapping is decided before a parameter is changed.
     *
     * @param module The SKaiNET module to apply weights to
     * @param tensors The loaded weight tensors
     * @param config Configuration for mapping behavior
     * @return Mapping result with statistics
     */
    public fun <T : DType, V> applyWeights(
        module: Module<T, V>,
        tensors: List<WeightTensor<T, V>>,
        config: MappingConfig = MappingConfig()
    ): MappingResult {
        val paramsWithPath = collectParamsWithPath(module)

        // Filter out constant tensors (those with "/" in name or empty dims)
        val modelTensors = tensors.filter {
            !it.name.startsWith("/") && it.shape.isNotEmpty() && it.shape.all { d -> d > 0 }
        }

        if (config.debug) {
            println("\n=== Weight Tensors ===")
            modelTensors.take(30).forEach { println("  ${it.name}: ${it.shape}") }
            println("\n=== DSL Parameters with Paths ===")
            paramsWithPath.take(30).forEach {
                println("  ${it.modulePath} -> ${it.param.name}: ${it.param.value.shape.dimensions.toList()}")
            }
        }

        val shapes = paramsWithPath.map { it.param.value.shape.dimensions.toList() }
        val isBias = paramsWithPath.map { it.param is ModuleParameter.BiasParameter }
        val chosen = arrayOfNulls<WeightTensor<T, V>>(paramsWithPath.size)
        val matchedBy = arrayOfNulls<String>(paramsWithPath.size)
        val used = mutableSetOf<String>()

        fun take(index: Int, tensor: WeightTensor<T, V>, by: String) {
            chosen[index] = tensor
            matchedBy[index] = by
            used += tensor.name
        }
        fun describe(index: Int): String =
            "${paramsWithPath[index].modulePath}/${paramsWithPath[index].param.name} shape=${shapes[index]}"
        fun fitsByShape(index: Int, tensor: WeightTensor<T, V>): Boolean =
            tensor.name !in used && tensor.isBias == isBias[index] && shapesCompatible(shapes[index], tensor.shape)

        // Names first, for every parameter, so that no parameter takes by shape a tensor that is
        // named for another one.

        // Strategy 1: the explicit name resolver (for LLM and custom mappings)
        config.nameResolver?.let { resolver ->
            paramsWithPath.forEachIndexed { i, pwp ->
                val resolvedName = resolver.resolve(pwp.modulePath, pwp.param.name) ?: return@forEachIndexed
                modelTensors.firstOrNull { it.name !in used && it.name == resolvedName }?.let { take(i, it, "resolver") }
            }
        }

        val ambiguous = mutableListOf<String>()
        val ambiguousParams = mutableSetOf<Int>()
        fun reportAmbiguous(params: List<Int>, candidates: List<WeightTensor<T, V>>) {
            params.forEach { i ->
                ambiguousParams += i
                ambiguous += "${describe(i)}: candidates ${candidates.joinToString { it.name }}"
            }
        }
        if (config.usePathBasedMatching) {
            // Strategy 2: the parameter's path in the module tree, its TensorId. Unique in a model
            // whose layers have unique names, so it cannot depend on the order of the tensors.
            matchByPath(paramsWithPath, modelTensors, { i, tensor -> fitsByShape(i, tensor) }, { chosen[it] == null }) {
                i, tensor -> take(i, tensor, "path")
            }

            // Strategy 3: the layer name from the DSL module path (ONNX-style), for a file that names
            // the inside of a layer in its own way (`model.0.conv.weight` for `model.0/Conv2d-0`).
            // The layer says where the tensor belongs, not which one of several it is.
            val layers = paramsWithPath.map { extractLayerNameFromPath(it.modulePath) }
            paramsWithPath.indices
                .filter { chosen[it] == null && layers[it] != null }
                .groupBy { Triple(layers[it], isBias[it], shapes[it]) }
                .values.forEach { group ->
                    val layerName = layers[group.first()]
                    fun candidates() =
                        modelTensors.filter { fitsByShape(group.first(), it) && matchesLayerName(it.name, layerName) }
                    val free = candidates()
                    when {
                        free.isEmpty() -> Unit
                        group.size == 1 && free.size == 1 -> take(group.single(), free.single(), "layer")
                        config.ambiguousShapeMatch == AmbiguousShapeMatch.IN_ORDER ->
                            group.forEach { i -> candidates().firstOrNull()?.let { take(i, it, "layer") } }
                        else -> reportAmbiguous(group, free)
                    }
                }
        }

        // Strategy 4: shape and role, for the parameters no name matched
        if (config.fallbackToShapeMatching) {
            val waiting = paramsWithPath.indices.filter { chosen[it] == null && it !in ambiguousParams }
            when (config.ambiguousShapeMatch) {
                AmbiguousShapeMatch.IN_ORDER -> waiting.forEach { i ->
                    modelTensors.firstOrNull { fitsByShape(i, it) }?.let { take(i, it, "shape") }
                }
                AmbiguousShapeMatch.REJECT -> waiting.groupBy { isBias[it] to shapes[it] }.values.forEach { group ->
                    val candidates = modelTensors.filter { fitsByShape(group.first(), it) }
                    when {
                        candidates.isEmpty() -> Unit
                        group.size == 1 && candidates.size == 1 -> take(group.single(), candidates.single(), "shape")
                        else -> reportAmbiguous(group, candidates)
                    }
                }
            }
        }

        val missing = paramsWithPath.indices.filter { chosen[it] == null }.map { describe(it) }

        if (ambiguous.isNotEmpty()) {
            if (config.debug) {
                println("\n=== Ambiguous, nothing applied ===")
                ambiguous.forEach { println("  $it") }
            }
            return MappingResult(
                mapped = 0,
                total = paramsWithPath.size,
                missingParams = missing,
                unusedTensors = tensors.map { "${it.name} shape=${it.shape}" },
                ambiguousParams = ambiguous,
            )
        }

        paramsWithPath.forEachIndexed { i, pwp ->
            val tensor = chosen[i] ?: return@forEachIndexed
            @Suppress("UNCHECKED_CAST")
            (pwp.param as ModuleParameter<T, V>).value = tensor.tensor
        }

        if (config.debug) {
            println("\n=== Full Mapping ===")
            paramsWithPath.forEachIndexed { i, pwp ->
                chosen[i]?.let { println("  ${pwp.modulePath}/${pwp.param.name} <- ${it.name} (${matchedBy[i]})") }
            }
        }

        val unused = tensors.filter { it.name !in used }.map { "${it.name} shape=${it.shape}" }
        return MappingResult(
            mapped = chosen.count { it != null },
            total = paramsWithPath.size,
            missingParams = missing,
            unusedTensors = unused
        )
    }

    /**
     * Validate that all module parameters were mapped from weight tensors.
     * Throws IllegalArgumentException if mapping is incomplete or was ambiguous.
     *
     * @param mapping The mapping result to validate
     * @param skipped List of tensors that were skipped during loading (for error message)
     */
    public fun validateAllParametersMapped(mapping: MappingResult, skipped: List<String> = emptyList()) {
        require(mapping.ambiguousParams.isEmpty()) {
            buildString {
                appendLine("${mapping.ambiguousParams.size} of ${mapping.total} parameters fit more than one weight tensor by shape, and no name tells them apart; no parameter was changed.")
                appendList("Ambiguous params", mapping.ambiguousParams)
                appendList("Skipped tensors", skipped)
                appendLine("Name the tensors like the parameters, pass a WeightNameResolver, or, if the tensors are known to be in the order of the parameters, set MappingConfig.ambiguousShapeMatch to IN_ORDER.")
            }.trim()
        }
        require(mapping.mapped == mapping.total) {
            buildString {
                appendLine("Only mapped ${mapping.mapped}/${mapping.total} parameters from weight tensors; aborting to avoid inconsistent weights.")
                appendList("Missing params", mapping.missingParams)
                appendList("Unused tensors", mapping.unusedTensors)
                appendList("Skipped tensors", skipped)
                appendLine("Note: Loaded weights are treated as source-of-truth. If shapes or counts differ from the DSL model, update the DSL module definition to match the model file.")
            }.trim()
        }
    }

    // ========== Name Normalization Utilities ==========

    /**
     * Extract the most specific "model.X.Y.Z" pattern from a DSL module path.
     * E.g., "Net/model.22.cv2.0/model.22.cv2.0.0/Conv2d-0" -> "model.22.cv2.0.0"
     *
     * @param path The full DSL module path
     * @return The extracted layer name in normalized format, or null if not found
     */
    public fun extractLayerNameFromPath(path: String): String? {
        val parts = path.split("/")
        // Find the most specific part that looks like "model.N...."
        val modelPart = parts.lastOrNull { it.startsWith("model.") } ?: return null
        // Convert DSL naming to standard format
        return normalizeToOnnxFormat(modelPart)
    }

    /**
     * Normalize a DSL layer name to ONNX-style naming format.
     * DSL uses underscores in some places while ONNX uses dots.
     *
     * Examples:
     *   "model.18_m0_cv1" -> "model.18.m.0.cv1"
     *   "model.18_cv1" -> "model.18.cv1"
     *   "model.22.cv2.0.0" -> "model.22.cv2.0.0" (unchanged)
     *
     * @param name The DSL layer name
     * @return The normalized name
     */
    public fun normalizeToOnnxFormat(name: String): String {
        var result = name
        // Handle "_mN" -> ".m.N" pattern (bottleneck index)
        result = result.replace(Regex("_m(\\d+)")) { match ->
            ".m.${match.groupValues[1]}"
        }
        // Handle remaining underscores as dots
        result = result.replace("_", ".")
        return result
    }

    /**
     * Check if a weight tensor name matches a DSL layer name.
     * E.g., "model.22.cv2.0.0.conv.weight" matches DSL: "model.22.cv2.0.0"
     *
     * @param tensorName The name of the weight tensor
     * @param layerName The normalized DSL layer name
     * @return True if the tensor belongs to the layer
     */
    public fun matchesLayerName(tensorName: String, layerName: String?): Boolean {
        if (layerName == null) return false
        return tensorName.startsWith("$layerName.") || tensorName.startsWith("$layerName/")
    }

    // ========== Private Helpers ==========

    private fun <T : DType, V> collectParamsWithPath(module: Module<T, V>): List<ParamWithPath> {
        val ids = module.parameterIds()
        var next = 0
        val out = mutableListOf<ParamWithPath>()
        fun walk(m: Module<*, *>, path: String) {
            val currentPath = if (path.isEmpty()) m.name else "$path/${m.name}"
            // parameterIds walks the same tree in the same order
            m.params.forEach { param ->
                val id = ids[next++].first
                // a layer that is used twice is one layer, with one set of parameters
                if (out.none { it.param === param }) out += ParamWithPath(param, currentPath, id)
            }
            m.modules.forEach { child ->
                walk(child, currentPath)
            }
        }
        walk(module, "")
        return out
    }

    /**
     * Give each parameter the tensor that is named after its path.
     *
     * A parameter's keys are its path with 0, 1, 2, ... leading segments left out:
     * `model.head.score.weight`, `head.score.weight`, `score.weight`, `weight`. A tensor matches a key when
     * its name is the key or ends with `.` and the key (`/` in a name counts as `.`). For a parameter the
     * tensors matching its longest matched key are its candidates, the ones named exactly so before the
     * others; for a tensor the parameters with the longest key it matches are its candidates. A pair is
     * taken when each is the other's only candidate, and this is repeated while it finds a pair. Nothing
     * here depends on an order.
     */
    private fun <T : DType, V> matchByPath(
        params: List<ParamWithPath>,
        tensors: List<WeightTensor<T, V>>,
        fits: (Int, WeightTensor<T, V>) -> Boolean,
        isWaiting: (Int) -> Boolean,
        take: (Int, WeightTensor<T, V>) -> Unit,
    ) {
        val keys: List<List<String>> = params.map { pwp ->
            val segments = pwp.id.modulePath + pwp.id.parameter
            segments.indices.map { segments.drop(it).joinToString(".") }
        }
        val paramsByKey = HashMap<String, MutableList<Int>>()
        keys.forEachIndexed { i, own -> own.forEach { paramsByKey.getOrPut(it) { mutableListOf() } += i } }

        // every tensor under its name and under what follows each dot of it, longest first
        val names = tensors.map { it.name.replace('/', '.') }
        val endings: List<List<String>> = names.map { name ->
            listOf(name) + name.indices.filter { name[it] == '.' }.map { name.substring(it + 1) }
        }
        val tensorsByEnding = HashMap<String, MutableList<Int>>()
        endings.forEachIndexed { t, own -> own.forEach { tensorsByEnding.getOrPut(it) { mutableListOf() } += t } }

        fun tensorFor(i: Int): Int? {
            for (key in keys[i]) {
                val matching = tensorsByEnding[key]?.filter { fits(i, tensors[it]) } ?: continue
                if (matching.isEmpty()) continue
                return (matching.filter { names[it] == key }.ifEmpty { matching }).singleOrNull()
            }
            return null
        }
        fun paramFor(t: Int): Int? {
            for (ending in endings[t]) {
                val matching = paramsByKey[ending]?.filter { isWaiting(it) && fits(it, tensors[t]) } ?: continue
                if (matching.isNotEmpty()) return matching.singleOrNull()
            }
            return null
        }

        do {
            val pairs = params.indices.filter(isWaiting).mapNotNull { i ->
                tensorFor(i)?.takeIf { paramFor(it) == i }?.let { i to it }
            }
            pairs.forEach { (i, t) -> take(i, tensors[t]) }
        } while (pairs.isNotEmpty())
    }

    private fun shapesCompatible(paramShape: List<Int>, tensorShape: List<Int>): Boolean {
        if (paramShape.size != tensorShape.size) return false
        return paramShape.zip(tensorShape).all { (a, b) -> a == b }
    }

    private fun StringBuilder.appendList(label: String, items: List<String>, limit: Int = 10) {
        if (items.isEmpty()) return
        appendLine("$label (${items.size}, showing up to $limit):")
        items.take(limit).forEach { append(" - ").appendLine(it) }
        if (items.size > limit) {
            appendLine(" - ... and ${items.size - limit} more")
        }
    }
}
