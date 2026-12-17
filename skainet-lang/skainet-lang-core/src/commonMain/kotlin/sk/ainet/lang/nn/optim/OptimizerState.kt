package sk.ainet.lang.nn.optim

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.TensorId

/**
 * What an optimizer has to remember between two steps, as data (SKEEP-011). Together with the parameters it
 * lets a run continue as if it had not stopped.
 *
 * The settings that never change during a run (`beta1`, weight decay) come from the code that builds the
 * optimizer. They are recorded here only so that a difference can be reported when the state is restored.
 *
 * @property type the update rule, for example `"adam"`. State of one type cannot be restored into another.
 * @property values numbers of the optimizer as a whole: the learning rate `"lr"` and, for the rules that
 *   count steps, `"step"`
 * @property slots the tensors kept per parameter, by the parameter's id and then by name (`"m"`, `"v"`). A
 *   parameter that has not been updated yet has none and is left out.
 * @property settings the settings the state was made with, by the name of the constructor parameter. A flag is
 *   `1.0` or `0.0`.
 */
public class OptimizerState(
    public val type: String,
    public val values: Map<String, Double>,
    public val slots: Map<TensorId, Map<String, Tensor<*, *>>>,
    public val settings: Map<String, Double> = emptyMap(),
)

/**
 * A setting that was different when the restored state was saved. The run goes on with [current].
 *
 * @property saved the value in the state, or `null` if the state does not have this setting
 * @property current the value in the optimizer, or `null` if the optimizer does not have this setting
 */
public data class ChangedSetting(val name: String, val saved: Double?, val current: Double?) {
    override fun toString(): String = "$name: saved with $saved, now $current"
}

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
     * A tensor must have the shape and the dtype of its parameter; nothing is converted. Settings such as `beta1`
     * are not restored: the ones of this optimizer stay.
     *
     * @return the settings that differ from the ones [state] was saved with, empty when none does
     * @throws IllegalArgumentException if [state] does not fit this optimizer and its parameters. The message
     *   lists every problem, and the optimizer is unchanged.
     */
    public fun restoreState(state: OptimizerState, idOf: (ModuleParameter<*, *>) -> TensorId): List<ChangedSetting>
}
