package sk.ainet.lang.nn.hooks

import sk.ainet.lang.nn.topology.ModuleNode

/**
 * Forward pass hooks, owned by the [sk.ainet.context.ExecutionContext] and not by the model.
 *
 * Every module reports here when its forward pass begins and ends. Implementations can record
 * activations, diagnostics, timings, or build a tape. Hooks that also change what a module passes
 * on implement [InterveningForwardHooks]. A context without hooks (`hooks == null`) pays nothing.
 */
public interface ForwardHooks {
    public fun onForwardBegin(module: ModuleNode, input: Any)

    /** [output] is what the module passes on: its own output, or the replacement of [InterveningForwardHooks]. */
    public fun onForwardEnd(module: ModuleNode, input: Any, output: Any)
}

/**
 * Forward hooks that can intervene: the rest of the network sees what [replaceOutput] returns in
 * place of the module's own output. This is the place for activation patching, ablation and
 * steering. The model is not changed; the same model runs unpatched in any other context.
 *
 * For one module the order is: [onForwardBegin], the module's forward pass, [replaceOutput],
 * [onForwardEnd].
 */
public interface InterveningForwardHooks : ForwardHooks {
    /**
     * Called with the [output] the module computed; what it returns is passed on in its place.
     * Return [output] itself to leave this module alone. Match the module by its name, or by its
     * path once [sk.ainet.lang.nn.topology.bindPaths] has been called on the model.
     *
     * A replacement of a tensor must be a tensor of the same shape, or the forward pass fails at
     * this module.
     */
    public fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any
}
