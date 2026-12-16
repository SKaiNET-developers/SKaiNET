package sk.ainet.lang.nn.optim

import sk.ainet.lang.nn.topology.ModuleParameter
import sk.ainet.lang.tensor.TensorId

/** One tensor an optimizer keeps per parameter: its name in an [OptimizerState] and how to reach it. */
internal class StateSlot(val name: String, val get: () -> AnyTensor?, val set: (AnyTensor?) -> Unit)

/**
 * A parameter and the tensors its optimizer keeps for it. The update rules set all of them in the same step, so
 * either every slot has a tensor or none has.
 */
internal class ParameterSlots(val param: ModuleParameter<*, *>, val slots: List<StateSlot>)

internal const val LEARNING_RATE: String = "lr"
internal const val STEP_COUNT: String = "step"

internal fun exportOptimizerState(
    type: String,
    values: Map<String, Double>,
    parameters: List<ParameterSlots>,
    idOf: (ModuleParameter<*, *>) -> TensorId,
): OptimizerState {
    val ids = parameters.map { idOf(it.param) }
    val problems = duplicateIds(ids)
    require(problems.isEmpty()) { describe("Cannot export the state of optimizer '$type'", problems) }
    val slots = LinkedHashMap<TensorId, Map<String, AnyTensor>>()
    parameters.forEachIndexed { index, parameter ->
        val tensors = LinkedHashMap<String, AnyTensor>()
        for (slot in parameter.slots) slot.get()?.let { tensors[slot.name] = it }
        if (tensors.isNotEmpty()) slots[ids[index]] = tensors
    }
    return OptimizerState(type, values, slots)
}

/**
 * Checks [state] against [type], the names in [valueNames] and [parameters], and only then writes the tensors.
 * The caller writes the values afterwards.
 */
internal fun restoreOptimizerState(
    state: OptimizerState,
    type: String,
    valueNames: Set<String>,
    parameters: List<ParameterSlots>,
    idOf: (ModuleParameter<*, *>) -> TensorId,
) {
    val ids = parameters.map { idOf(it.param) }
    val problems = ArrayList<String>()
    if (state.type != type) {
        // Every other difference would only follow from this one.
        problems += "the state is of type '${state.type}'"
    } else {
        problems += duplicateIds(ids)
        (valueNames - state.values.keys).forEach { problems += "value '$it' is missing" }
        (state.values.keys - valueNames).forEach { problems += "value '$it' is unknown" }
        state.values[STEP_COUNT]?.let {
            if (it < 0.0 || it != it.toInt().toDouble()) problems += "value '$STEP_COUNT' is not a step count: $it"
        }
        (state.slots.keys - ids.toSet()).forEach { problems += "$it is not a parameter of this optimizer" }
        parameters.forEachIndexed { index, parameter ->
            val id = ids[index]
            val saved = state.slots[id]
            if (!saved.isNullOrEmpty()) problems += slotProblems(id, parameter, saved)
        }
    }
    require(problems.isEmpty()) { describe("Cannot restore the state of optimizer '$type'", problems) }

    parameters.forEachIndexed { index, parameter ->
        val saved = state.slots[ids[index]].orEmpty()
        @Suppress("UNCHECKED_CAST")
        for (slot in parameter.slots) slot.set(saved[slot.name] as AnyTensor?)
    }
}

private fun slotProblems(
    id: TensorId,
    parameter: ParameterSlots,
    saved: Map<String, sk.ainet.lang.tensor.Tensor<*, *>>,
): List<String> {
    val problems = ArrayList<String>()
    val names = parameter.slots.map { it.name }
    (names - saved.keys).forEach { problems += "$id has no '$it'" }
    (saved.keys - names.toSet()).forEach { problems += "$id has '$it', which this optimizer does not keep" }
    val expected = parameter.param.value.shape
    for ((name, tensor) in saved) {
        if (name in names && tensor.shape != expected) {
            problems += "'$name' of $id has shape ${tensor.shape}, the parameter has $expected"
        }
    }
    return problems
}

private fun duplicateIds(ids: List<TensorId>): List<String> =
    ids.groupingBy { it }.eachCount().filterValues { it > 1 }.map { (id, count) -> "$count parameters have the id $id" }

private fun describe(what: String, problems: List<String>): String =
    problems.joinToString(separator = "\n", prefix = "$what:\n") { "- $it" }
