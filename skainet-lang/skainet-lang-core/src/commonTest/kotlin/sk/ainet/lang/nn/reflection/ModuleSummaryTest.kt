package sk.ainet.lang.nn.reflection

import sk.ainet.context.DataOnlyExecutionContext
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.tensor.relu
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals

class ModuleSummaryTest {
    private val ctx = DataOnlyExecutionContext()

    private fun model() = sequential<FP32, Float>(ctx) {
        input(4)
        dense(8); activation { it.relu() }
        stage("blocks") { dense(8); dense(8); dense(8) }
        dense(2)
    }

    @Test
    fun the_summary_is_the_tree_of_layers_with_their_settings_and_parameters() {
        assertEquals(
            """
            Sequential(
              (Input-0): Input()
              (linear-1): Linear(in=4, out=8, bias=true)  40
              (activation-2): Activation()
              (blocks): Sequential(
                (linear-0 .. linear-2): 3 x Linear(in=8, out=8, bias=true)  72 each
              )  216
              (linear-4): Linear(in=8, out=2, bias=true)  18
            )
            Parameters: 274 (trainable 274)
            """.trimIndent(),
            model().summary(),
        )
    }

    @Test
    fun without_folding_every_layer_has_its_line() {
        val text = model().summary(SummaryOptions(fold = false))
        assertEquals(3, text.lines().count { "Linear(in=8, out=8" in it }, text)
    }

    @Test
    fun a_depth_limit_hides_the_layers_below_and_keeps_their_parameters() {
        val text = model().summary(SummaryOptions(maxDepth = 1))
        assertEquals(true, "(blocks): Sequential(...)  216" in text, text)
        assertEquals(true, text.endsWith("Parameters: 274 (trainable 274)"), text)
    }

    @Test
    fun a_module_prints_on_one_line() {
        val model = model()
        assertEquals("Sequential(name=MLP, layers=5, parameters=274)", model.toString())
        assertEquals("Linear(name=linear-1, in=4, out=8, bias=true)", model.children[1].toString())
    }
}
