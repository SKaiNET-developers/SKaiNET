package sk.ainet.lang.nn.optim

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId

/**
 * What an optimizer has to remember between two steps, as data (SKEEP-011). Together with the parameters it
 * lets a run continue as if it had not stopped.
 *
 * The settings of an optimizer that never change during a run (`beta1`, weight decay) are not part of it: they
 * come from the code that builds the optimizer.
 *
 * @property type the update rule, for example `"adam"`. State of one type cannot be restored into another.
 * @property values numbers of the optimizer as a whole: the learning rate `"lr"` and, for the rules that
 *   count steps, `"step"`
 * @property slots the tensors kept per parameter, by the parameter's id and then by name (`"m"`, `"v"`). A
 *   parameter that has not been updated yet has none and is left out.
 */
public class OptimizerState(
    public val type: String,
    public val values: Map<String, Double>,
    public val slots: Map<TensorId, Map<String, Tensor<*, *>>>,
)

/**
 * An [Optimizer] whose state can be read and put back. All optimizers of SKaiNET implement it. It is an interface
 * of its own so that an optimizer written elsewhere keeps compiling without it.
 *
 * An optimizer knows its parameters but not their place in the model, so the caller supplies their ids. Two
 * registered parameters must not have the same id.
 */
public interface StatefulOptimizer : Optimizer {
    /**
     * The state after the last [step]. The tensors are the optimizer's own and are not copied; a later step
     * replaces them in the optimizer and does not write into them.
     *
     * @throws IllegalArgumentException if [idOf] gives two registered parameters the same id
     */
    public fun exportState(idOf: (ModuleParameter<*, *>) -> TensorId): OptimizerState

    /**
     * Replaces the whole state with [state], learning rate included. A registered parameter that [state] has no
     * tensors for starts without any, as in a new optimizer. The parameters' values are not touched.
     *
     * @throws IllegalArgumentException if [state] does not fit this optimizer and its parameters. The message
     *   lists every problem, and the optimizer is unchanged.
     */
    public fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId)
}
