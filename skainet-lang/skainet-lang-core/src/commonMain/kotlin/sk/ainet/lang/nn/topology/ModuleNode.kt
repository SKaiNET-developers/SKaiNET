package sk.ainet.lang.nn.topology

import sk.ainet.lang.nn.Module

/**
 * A generic, dtype-agnostic node interface for traversing module hierarchies.
 * This allows programmatic traversal, parameter collection, and introspection
 * without depending on the input/output dtype generics of Module.
 */
public interface ModuleNode {
    /** A stable identifier for the node. Not required to be globally unique. */
    public val id: String

    /** Human-readable name of the node, typically the module's name. */
    public val name: String

    /** Optional path annotation for nicer logs, e.g., "model.encoder.layer1". */
    public var path: String?

    /** Child nodes in the hierarchy. */
    public val children: List<ModuleNode>

    /** Parameters owned by this node (weights, biases, etc.). */
    public val params: List<ModuleParameter<*, *>>

    /**
     * What this layer is, such as `norm`, for [select]. Empty if nobody said.
     *
     * A layer class gives the roles it always has; a model definition gives the others, with `stage(id, roles)`.
     * A role is written in ASCII letters, digits and `_`, and doesn't start with a digit. Roles are not used for
     * loading weights.
     */
    public val roles: Set<String> get() = emptySet()

    /**
     * What sets this layer apart from another of its type, in the order a summary prints it: `in=640, out=1024,
     * bias=false` for a linear layer. Empty for a container and for a layer without settings.
     *
     * A layer class overrides it next to the properties it names. `summary()` and `toString()` print it.
     */
    public val attributes: Map<String, Any?> get() = emptyMap()
}

/** The role of every normalization layer of this library. */
public const val ROLE_NORM: String = "norm"

/**
 * Default ModuleNode implementation adapter for legacy Module<T,V> types.
 * This provides a lightweight bridge to the traversal API without changing
 * the existing Module APIs beyond implementing ModuleNode.
 */
public abstract class ModuleNodeAdapter : ModuleNode {
    override var path: String? = null
}
