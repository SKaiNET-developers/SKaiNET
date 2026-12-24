package sk.ainet.lang.nn.hooks

import sk.ainet.context.DataOnlyExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.topology.Sequential
import sk.ainet.lang.nn.topology.ModuleNode
import sk.ainet.lang.nn.topology.bindPaths
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class ForwardHooksTest {

    /** Adds [amount] to every element. */
    private class Add(override val name: String, private val amount: Float) : Module<FP32, Float>() {
        override val modules: List<Module<FP32, Float>> = emptyList()
        override fun onForward(input: Tensor<FP32, Float>, ctx: ExecutionContext): Tensor<FP32, Float> =
            ctx.fromFloatArray(input.shape, FP32::class, FloatArray(input.shape.volume) { input.data.copyToFloatArray()[it] + amount })
    }

    private fun net() = Sequential<FP32, Float>(Add("a", 1f), Add("b", 10f), Add("c", 100f), name = "net")

    private fun ExecutionContext.vector(vararg values: Float): Tensor<FP32, Float> =
        fromFloatArray(Shape(values.size), FP32::class, values)

    private fun Tensor<FP32, Float>.floats(): FloatArray = data.copyToFloatArray()

    @Test
    fun hooks_that_only_observe_leave_the_output_as_it_is() {
        val seen = ArrayList<String>()
        val hooks = object : ForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) { seen += "begin ${module.name}" }
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) { seen += "end ${module.name}" }
        }
        val plain = DataOnlyExecutionContext()
        val hooked = DataOnlyExecutionContext(_hooks = hooks)

        val expected = net().forward(plain.vector(1f, 2f), plain).floats()
        val actual = net().forward(hooked.vector(1f, 2f), hooked).floats()

        assertContentEquals(floatArrayOf(112f, 113f), expected)
        assertContentEquals(expected, actual)
        assertEquals(listOf("begin net", "begin a", "end a", "begin b", "end b", "begin c", "end c", "end net"), seen)
    }

    @Test
    fun a_replaced_output_is_what_the_rest_of_the_network_sees() {
        val ends = LinkedHashMap<String, FloatArray>()
        lateinit var ctx: ExecutionContext
        val hooks = object : InterveningForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) {}
            @Suppress("UNCHECKED_CAST")
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {
                ends[module.name] = (output as Tensor<FP32, Float>).floats()
            }
            // Ablate "b": pass on zeros in place of what it computed.
            override fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any =
                if (module.name == "b") ctx.vector(0f, 0f) else output
        }
        ctx = DataOnlyExecutionContext(_hooks = hooks)

        val out = net().forward(ctx.vector(1f, 2f), ctx).floats()

        assertContentEquals(floatArrayOf(100f, 100f), out)
        assertContentEquals(floatArrayOf(2f, 3f), ends.getValue("a"))
        assertContentEquals(floatArrayOf(0f, 0f), ends.getValue("b"), "onForwardEnd gets the replacement")
        assertContentEquals(floatArrayOf(100f, 100f), ends.getValue("c"))
    }

    @Test
    fun the_same_model_runs_untouched_in_a_context_without_hooks() {
        val model = net()
        lateinit var hooked: ExecutionContext
        hooked = DataOnlyExecutionContext(_hooks = object : InterveningForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) {}
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {}
            override fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any =
                if (module.name == "a") hooked.vector(0f) else output
        })
        val plain = DataOnlyExecutionContext()

        assertContentEquals(floatArrayOf(110f), model.forward(hooked.vector(5f), hooked).floats())
        assertContentEquals(floatArrayOf(116f), model.forward(plain.vector(5f), plain).floats())
    }

    @Test
    fun a_module_is_matched_by_its_bound_path() {
        val model = Sequential<FP32, Float>(Sequential(Add("a", 1f), name = "first"), Sequential(Add("a", 1f), name = "second"), name = "net")
        bindPaths(model, base = "")
        lateinit var ctx: ExecutionContext
        ctx = DataOnlyExecutionContext(_hooks = object : InterveningForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) {}
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {}
            override fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any =
                if (module.path == "second/a") ctx.vector(50f) else output
        })

        assertContentEquals(floatArrayOf(50f), model.forward(ctx.vector(0f), ctx).floats())
    }

    @Test
    fun a_replacement_of_another_shape_is_refused_at_the_module() {
        lateinit var ctx: ExecutionContext
        ctx = DataOnlyExecutionContext(_hooks = object : InterveningForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) {}
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {}
            override fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any =
                if (module.name == "b") ctx.vector(0f, 0f, 0f) else output
        })

        val error = assertFailsWith<IllegalArgumentException> { net().forward(ctx.vector(1f, 2f), ctx) }
        assertTrue("'b'" in error.message.orEmpty(), error.message)
    }

    @Test
    fun a_replacement_that_is_not_a_tensor_is_refused() {
        val ctx = DataOnlyExecutionContext(_hooks = object : InterveningForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) {}
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {}
            override fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any = "not a tensor"
        })

        assertFailsWith<IllegalArgumentException> { net().forward(ctx.vector(1f), ctx) }
    }

    @Test
    fun hooks_that_return_the_computed_output_change_nothing() {
        val ctx = DataOnlyExecutionContext(_hooks = object : InterveningForwardHooks {
            override fun onForwardBegin(module: ModuleNode, input: Any) {}
            override fun onForwardEnd(module: ModuleNode, input: Any, output: Any) {}
            override fun replaceOutput(module: ModuleNode, input: Any, output: Any): Any = output
        })

        assertContentEquals(floatArrayOf(112f), net().forward(ctx.vector(1f), ctx).floats())
    }
}
