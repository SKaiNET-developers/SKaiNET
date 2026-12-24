package sk.ainet.lang.nn.hooks

import sk.ainet.context.DataOnlyExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.Sequential
import sk.ainet.lang.nn.topology.bindPaths
import sk.ainet.lang.nn.topology.select
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class ForwardHooksDslTest {

    private class Add(override val name: String, private val amount: Float) : Module<FP32, Float>() {
        override val modules: List<Module<FP32, Float>> = emptyList()
        override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> {
            val values = input.data.copyToFloatArray()
            return ctx.fromFloatArray(input.shape, FP32::class, FloatArray(values.size) { values[it] + amount })
        }
    }

    /** net = first(a +1, b +10), second(a +100), with paths bound: first/a, first/b, second/a. */
    private fun net(): Module<FP32, Float> =
        Sequential<FP32, Float>(Sequential(Add("a", 1f), Add("b", 10f), name = "first"), Sequential(Add("a", 100f), name = "second"), name = "net")
            .also { bindPaths(it, base = "") }

    private val factory = DataOnlyExecutionContext()

    private fun vector(vararg values: Float): Tensor<FP32, Float> = factory.fromFloatArray(Shape(values.size), FP32::class, values)

    private fun run(hooks: ForwardHooks?, vararg input: Float): FloatArray {
        val ctx = DataOnlyExecutionContext(_hooks = hooks)
        return net().forward(vector(*input), ctx).data.copyToFloatArray()
    }

    @Test
    fun without_rules_nothing_changes() {
        assertContentEquals(floatArrayOf(112f), run(null, 1f))
        assertContentEquals(floatArrayOf(112f), run(forwardHooks<FP32, Float> { }, 1f))
    }

    @Test
    fun replace_by_exact_path_is_typed_and_reaches_only_that_module() {
        val hooks = forwardHooks<FP32, Float> {
            replace("first/a") { call -> vector(0f) }     // a module named "a" exists twice; only this one is hit
        }
        assertContentEquals(floatArrayOf(110f), run(hooks, 1f))
    }

    @Test
    fun replace_by_regex_must_match_the_whole_path() {
        val all = forwardHooks<FP32, Float> { replace(Regex(".*/a")) { vector(0f) } }
        val part = forwardHooks<FP32, Float> { replace(Regex("a")) { vector(0f) } }

        assertContentEquals(floatArrayOf(0f), run(all, 1f))
        assertContentEquals(floatArrayOf(112f), run(part, 1f))
    }

    @Test
    fun replace_rules_chain_in_order_and_observe_sees_the_result() {
        val seen = LinkedHashMap<String, Float>()
        val hooks = forwardHooks<FP32, Float> {
            observe(Regex("first/.")) { call -> seen[call.path] = call.output.data.copyToFloatArray()[0] }
            replace("first/b") { call -> vector(call.output.data.copyToFloatArray()[0] * 2) }   // 12 -> 24
            replace("first/b") { call -> vector(call.output.data.copyToFloatArray()[0] + 1) }   // 24 -> 25
        }

        assertContentEquals(floatArrayOf(125f), run(hooks, 1f))
        assertEquals(mapOf("first/a" to 2f, "first/b" to 25f), seen)
    }

    @Test
    fun the_call_carries_the_module_and_its_input() {
        var inputAtB = Float.NaN
        val hooks = forwardHooks<FP32, Float> {
            observe("first/b") { call ->
                assertEquals("b", call.module.name)
                @Suppress("UNCHECKED_CAST")
                inputAtB = (call.input as Tensor<FP32, Float>).data.copyToFloatArray()[0]
            }
        }
        run(hooks, 1f)
        assertEquals(2f, inputAtB)
    }

    @Test
    fun rules_of_another_dtype_do_not_see_the_tensors() {
        var calls = 0
        val hooks = forwardHooks<FP16, Float> {
            observe(Regex(".*")) { calls++ }
            replace(Regex(".*")) { call -> calls++; call.output }
        }
        assertContentEquals(floatArrayOf(112f), run(hooks, 1f))
        assertEquals(0, calls)
    }

    @Test
    fun a_replacement_of_another_shape_is_refused_at_the_module() {
        val hooks = forwardHooks<FP32, Float> { replace("first/b") { vector(0f, 0f) } }
        val error = assertFailsWith<IllegalArgumentException> { run(hooks, 1f) }
        assertEquals(true, "first/b" in error.message.orEmpty(), error.message)
    }

    @Test
    fun without_bound_paths_a_rule_matches_the_module_name() {
        val model = Sequential<FP32, Float>(Add("a", 1f), Add("b", 10f), name = "net")
        val ctx = DataOnlyExecutionContext(_hooks = forwardHooks<FP32, Float> { replace("a") { vector(0f) } })
        assertContentEquals(floatArrayOf(10f), model.forward(vector(1f), ctx).data.copyToFloatArray())
    }

    /** The same net as [net], without bound paths. */
    private fun unbound(): Module<FP32, Float> =
        Sequential<FP32, Float>(Sequential(Add("a", 1f), Add("b", 10f), name = "first"), Sequential(Add("a", 100f), name = "second"), name = "net")

    @Test
    fun a_selection_is_observed_and_replaced_without_bound_paths() {
        val model = unbound()
        val seen = ArrayList<Float>()
        val hooks = forwardHooks<FP32, Float> {
            replace(model.select("first/a")) { vector(0f) }       // "a" exists twice; only the selected one is hit
            observe(model.select("first/a") + model.select("second")) { call -> seen += call.output.data.copyToFloatArray()[0] }
        }
        val out = model.forward(vector(1f), DataOnlyExecutionContext(_hooks = hooks)).data.copyToFloatArray()

        assertContentEquals(floatArrayOf(110f), out)
        assertEquals(listOf(0f, 110f), seen)
    }

    @Test
    fun a_selection_of_one_model_matches_no_layer_of_another() {
        val hooks = forwardHooks<FP32, Float> { replace(unbound().select("first/a")) { vector(0f) } }
        val out = unbound().forward(vector(1f), DataOnlyExecutionContext(_hooks = hooks)).data.copyToFloatArray()
        assertContentEquals(floatArrayOf(112f), out)
    }
}
