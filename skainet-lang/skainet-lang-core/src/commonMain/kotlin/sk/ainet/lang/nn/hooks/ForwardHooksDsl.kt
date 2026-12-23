package sk.ainet.lang.nn.hooks

import sk.ainet.lang.nn.topology.ModuleNode
import sk.ainet.lang.nn.topology.SelectedLayer
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.DType
import kotlin.reflect.KClass

@DslMarker
public annotation class ForwardHooksDsl

/**
 * One finished forward pass of one module, as a rule of [forwardHooks] sees it.
 *
 * @property module the module that ran
 * @property input what the module was called with; not typed, because a module may take another dtype than it returns
 * @property output what the module passes on so far: its own output, or the replacement of an earlier rule
 */
public class ForwardCall<T : DType, V>(
    public val module: ModuleNode,
    public val input: Any,
    public val output: Tensor<T, V>,
) {
    /** The module's path if [sk.ainet.lang.nn.topology.bindPaths] was called on the model, else its name. */
    public val path: String get() = module.path ?: module.name
}

/**
 * Rules of [forwardHooks]. A rule names modules by [ForwardCall.path], exactly or with a [Regex] that
 * must match the whole path, and sees only outputs that are tensors of dtype `T`.
 */
@ForwardHooksDsl
public interface ForwardHooksBuilder<T : DType, V> {
    /** Calls [action] with what the module at [path] passes on, after every [replace] rule. */
    public fun observe(path: String, action: (ForwardCall<T, V>) -> Unit)

    /** Calls [action] with what every module matching [paths] passes on, after every [replace] rule. */
    public fun observe(paths: Regex, action: (ForwardCall<T, V>) -> Unit)

    /** Passes on what [with] returns in place of the output of the module at [path]. */
    public fun replace(path: String, with: (ForwardCall<T, V>) -> Tensor<T, V>)

    /** Passes on what [with] returns in place of the output of every module matching [paths]. */
    public fun replace(paths: Regex, with: (ForwardCall<T, V>) -> Tensor<T, V>)

    /**
     * Calls [action] with what each of [layers] passes on, after every [replace] rule. The layers are those a
     * [sk.ainet.lang.nn.topology.select] found; they are recognized as objects, so the model needs no bound paths.
     */
    public fun observe(layers: List<SelectedLayer>, action: (ForwardCall<T, V>) -> Unit)

    /** Passes on what [with] returns in place of the output of each of [layers]. */
    public fun replace(layers: List<SelectedLayer>, with: (ForwardCall<T, V>) -> Tensor<T, V>)
}

/**
 * Builds forward hooks from typed rules, in the style of the network DSL:
 *
 * ```kotlin
 * bindPaths(model, base = "")
 * val hooks = forwardHooks<FP32, Float> {
 *     observe(Regex("blk\\.\\d+")) { call -> residual[call.path] = call.output }
 *     replace("blk.10/ffn") { call -> zerosLike(call.output) }   // ablate one layer
 * }
 * ```
 *
 * Give the result to an execution context as its `hooks`. The model is not changed.
 *
 * `replace` rules run in the order they are written, and each sees the replacement of the one before
 * it. `observe` rules run after them. A module whose output is not a tensor of dtype [T] is left to
 * the other rules of a mixed-dtype network: no rule here sees it.
 */
public inline fun <reified T : DType, V> forwardHooks(
    noinline rules: ForwardHooksBuilder<T, V>.() -> Unit
): InterveningForwardHooks = buildForwardHooks(T::class, rules)

@PublishedApi
internal fun <T : DType, V> buildForwardHooks(
    dtype: KClass<T>,
    rules: ForwardHooksBuilder<T, V>.() -> Unit
): InterveningForwardHooks = TypedForwardHooks<T, V>(dtype).apply(rules)

private class TypedForwardHooks<T : DType, V>(private val dtype: KClass<T>) :
    ForwardHooksBuilder<T, V>, InterveningForwardHooks {

    private class Rule<F>(val matches: (ModuleNode, String) -> Boolean, val body: F)

    private fun among(layers: List<SelectedLayer>): (ModuleNode, String) -> Boolean {
        val modules = layers.map { it.module }.toTypedArray()
        return { module, _ -> modules.any { it === module } }
    }

    override fun observe(layers: List<SelectedLayer>, action: (ForwardCall<T, V>) -> Unit) {
        observers += Rule(among(layers), action)
    }

    override fun replace(layers: List<SelectedLayer>, with: (ForwardCall<T, V>) -> Tensor<T, V>) {
        replacers += Rule(among(layers), with)
    }

    private val observers = ArrayList<Rule<(ForwardCall<T, V>) -> Unit>>()
    private val replacers = ArrayList<Rule<(ForwardCall<T, V>) -> Tensor<T, V>>>()

    override fun observe(path: String, action: (ForwardCall<T, V>) -> Unit) {
        observers += Rule({ _, p -> p == path }, action)
    }

    override fun observe(paths: Regex, action: (ForwardCall<T, V>) -> Unit) {
        observers += Rule({ _, p -> paths.matches(p) }, action)
    }

    override fun replace(path: String, with: (ForwardCall<T, V>) -> Tensor<T, V>) {
        replacers += Rule({ _, p -> p == path }, with)
    }

    override fun replace(paths: Regex, with: (ForwardCall<T, V>) -> Tensor<T, V>) {
        replacers += Rule({ _, p -> paths.matches(p) }, with)
    }

    /** [output] as a tensor of this DSL's dtype, or null if it is something else. */
    @Suppress("UNCHECKED_CAST")
    private fun typed(output: Any): Tensor<T, V>? =
        if (output is Tensor<*, *> && output.dtype == dtype) output as Tensor<T, V> else null

    override fun onForwardBegin(module: ModuleNode, input: Any) {}

    override fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any {
        if (replacers.isEmpty()) return output
        var current = typed(output) ?: return output
        val path = module.path ?: module.name
        for (rule in replacers) {
            if (rule.matches(module, path)) current = rule.body(ForwardCall(module, input, current))
        }
        return current
    }

    override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {
        if (observers.isEmpty()) return
        val tensor = typed(output) ?: return
        val path = module.path ?: module.name
        for (rule in observers) {
            if (rule.matches(module, path)) rule.body(ForwardCall(module, input, tensor))
        }
    }
}
