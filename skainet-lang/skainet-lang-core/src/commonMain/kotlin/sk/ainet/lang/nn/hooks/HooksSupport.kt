package sk.ainet.lang.nn.hooks

import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.topology.ModuleNode
import sk.ainet.lang.tensor.Tensor

/**
 * Utility to safely dispatch forward hooks if a context with hooks is provided.
 *
 * With [InterveningForwardHooks], the value returned is the one their `replaceOutput` returned.
 */
public inline fun <I, O> withForwardHooks(
    ctx: ExecutionContext,
    module: ModuleNode,
    input: I,
    forward: context(ExecutionContext) () -> O
): O {
    val hooks = ctx.hooks ?: return context(ctx) { forward() }
    hooks.onForwardBegin(module, input as Any)
    val computed = context(ctx) { forward() }
    if (hooks !is InterveningForwardHooks) {
        hooks.onForwardEnd(module, input as Any, computed as Any)
        return computed
    }
    val out = replacedOutput(hooks, module, input as Any, computed as Any)
    hooks.onForwardEnd(module, input as Any, out)
    @Suppress("UNCHECKED_CAST")
    return out as O
}

/**
 * Asks [hooks] for a replacement of [output] and checks that it can stand in for it: a tensor is
 * replaced only by a tensor of the same shape, any other output only by a value of the same class.
 */
@PublishedApi
internal fun replacedOutput(hooks: InterveningForwardHooks, module: ModuleNode, input: Any, output: Any): Any {
    val replacement = hooks.replaceOutput(module, input, output)
    if (replacement === output) return output
    val where = module.path ?: module.name
    if (output is Tensor<*, *>) {
        require(replacement is Tensor<*, *>) {
            "replaceOutput for '$where' returned ${replacement::class.simpleName}, but the module's output is a tensor"
        }
        require(replacement.shape == output.shape) {
            "replaceOutput for '$where' returned shape ${replacement.shape}, but the module's output has shape ${output.shape}"
        }
    } else {
        require(output::class.isInstance(replacement)) {
            "replaceOutput for '$where' returned ${replacement::class.simpleName}, but the module's output is ${output::class.simpleName}"
        }
    }
    return replacement
}
