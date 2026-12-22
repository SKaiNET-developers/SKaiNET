package sk.ainet.lang.nn.topology

import sk.ainet.lang.nn.Module
import sk.ainet.lang.nn.dsl.sequential
import sk.ainet.lang.nn.normalization.BatchNormalization
import sk.ainet.lang.nn.normalization.GroupNormalization
import sk.ainet.lang.nn.normalization.LayerNormalization
import sk.ainet.lang.types.FP16
import sk.ainet.lang.types.FP32
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue

class SelectionTest {

    /** Three blocks of a dense layer and a norm, a head, and one more norm outside every block. */
    private fun model(): Module<FP32, Float> = sequential<FP32, Float> {
        input(4)
        for (i in 0 until 3) {
            stage("block.$i", roles = setOf("block")) {
                dense(4, id = "fc")
                layerNorm(intArrayOf(4), id = "norm")
            }
        }
        layerNorm(intArrayOf(4), id = "final_norm")
        stage("head", roles = setOf("head", "out_1")) { dense(2, id = "fc") }
    }

    private fun paths(selector: String, model: ModuleNode = model()): List<String> = model.select(selector).map { it.path }

    private fun refused(selector: String, model: ModuleNode = model()): String =
        assertFailsWith<IllegalArgumentException> { model.select(selector) }.message!!

    // The rows of the selector table.

    @Test
    fun a_role_finds_every_layer_that_has_it() {
        assertEquals(listOf("block.0/norm", "block.1/norm", "block.2/norm", "final_norm"), paths(".norm"))
        assertEquals(listOf("block.0", "block.1", "block.2"), paths(".block"))
    }

    @Test
    fun a_path_finds_the_layer_there_also_when_names_have_dots() {
        assertEquals(listOf("block.0/fc"), paths("block.0/fc"))
        assertEquals(listOf("final_norm"), paths("final_norm"))
    }

    @Test
    fun a_role_inside_a_role() {
        assertEquals(listOf("block.0/norm", "block.1/norm", "block.2/norm"), paths(".block .norm"))
    }

    @Test
    fun a_name_directly_inside_a_role() {
        assertEquals(listOf("block.0/fc", "block.1/fc", "block.2/fc"), paths(".block fc"))
        assertEquals(listOf("head/fc"), paths(".head fc"))
    }

    @Test
    fun an_index_and_a_range_which_includes_its_end() {
        assertEquals(listOf("block.0"), paths(".block[0]"))
        assertEquals(listOf("block.2"), paths(".block[2]"))
        assertEquals(listOf("block.0", "block.1"), paths(".block[0..1]"))
        assertEquals(listOf("block.1", "block.2"), paths(".block[1..7]"))
        assertEquals(listOf("block.1/fc"), paths("block.1/fc[0]"))
    }

    // The four rules.

    @Test
    fun each_step_searches_inside_the_results_of_the_one_before() {
        assertEquals(listOf("block.1/norm"), paths(".block[1] .norm"))
        assertEquals(listOf("block.1/norm"), paths("  .block[1]   .norm "))
        assertEquals(listOf("block.1/norm"), paths("block.1 .norm"))
    }

    @Test
    fun a_role_is_found_at_any_depth_and_a_path_only_directly_below() {
        val nested = sequential<FP32, Float> {
            input(4)
            stage("outer", roles = setOf("block")) {
                stage("inner") { layerNorm(intArrayOf(4), id = "norm") }
                dense(4, id = "fc")
            }
        }
        assertEquals(listOf("outer/inner/norm"), paths(".block .norm", nested))
        assertEquals("Nothing matches '.block norm': no layer is at the path 'norm' inside '.block'.\n" +
            "Layers directly there: inner, fc", refused(".block norm", nested))
        assertEquals(listOf("outer/inner/norm"), paths(".block inner/norm", nested))
    }

    @Test
    fun a_step_does_not_find_the_layer_it_searches_in() {
        val nested = sequential<FP32, Float> {
            input(4)
            stage("a", roles = setOf("block")) { stage("b", roles = setOf("block")) { dense(4, id = "fc") } }
        }
        assertEquals(listOf("a", "a/b"), paths(".block", nested))
        assertEquals(listOf("a/b"), paths(".block .block", nested))
        assertEquals(listOf("a/b"), nested.select("a").single().module.select(".block").map { it.path }.map { "a/$it" })
    }

    @Test
    fun an_index_counts_within_each_result_of_the_step_before() {
        val twoNorms = sequential<FP32, Float> {
            input(4)
            for (i in 0 until 2) {
                stage("block.$i", roles = setOf("block")) {
                    layerNorm(intArrayOf(4), id = "pre")
                    dense(4, id = "fc")
                    layerNorm(intArrayOf(4), id = "post")
                }
            }
        }
        assertEquals(listOf("block.0/pre", "block.1/pre"), paths(".block .norm[0]", twoNorms))
        assertEquals(listOf("block.0/post", "block.1/post"), paths(".block .norm[1]", twoNorms))
        assertEquals(listOf("block.0/pre"), paths(".norm[0]", twoNorms))
    }

    @Test
    fun results_come_in_the_order_of_the_model_and_each_layer_once() {
        val nested = sequential<FP32, Float> {
            input(4)
            stage("a", roles = setOf("block")) {
                stage("b", roles = setOf("block")) { layerNorm(intArrayOf(4), id = "n1") }
                layerNorm(intArrayOf(4), id = "n2")
            }
            stage("c", roles = setOf("block")) { layerNorm(intArrayOf(4), id = "n3") }
        }
        // n1 is inside both a and b.
        assertEquals(listOf("a/b/n1", "a/n2", "c/n3"), paths(".block .norm", nested))
        // The first norm of a is n1, of b is n1, of c is n3.
        assertEquals(listOf("a/b/n1", "c/n3"), paths(".block .norm[0]", nested))
    }

    // Errors.

    @Test
    fun an_unknown_role_is_an_error_that_lists_the_roles_of_the_model() {
        assertEquals(
            "Nothing matches '.block .nrm': no layer has the role 'nrm'.\nRoles in this model: block, head, norm, out_1",
            refused(".block .nrm"),
        )
        val plain = sequential<FP32, Float> { input(2); dense(2, id = "fc") }
        assertEquals("Nothing matches '.norm': no layer has the role 'norm'.\nRoles in this model: none", refused(".norm", plain))
    }

    @Test
    fun the_error_names_the_step_that_failed() {
        assertEquals("Nothing matches '.head .norm': no layer inside '.head' has the role 'norm'.", refused(".head .norm"))
        assertEquals(
            "Nothing matches '.block[3] .norm': the index [3] is past the last layer with the role 'block'.",
            refused(".block[3] .norm"),
        )
        assertEquals(
            "Nothing matches '.block[0] .norm[1]': the index [1] is past the last layer with the role 'norm' inside '.block[0]'.",
            refused(".block[0] .norm[1]"),
        )
        assertEquals(
            "Nothing matches 'block.0/fc[1]': a path names one layer, so the only index it can have is [0].",
            refused("block.0/fc[1]"),
        )
        assertTrue(refused("block.9/fc").startsWith("Nothing matches 'block.9/fc': no layer is at the path 'block.9/fc'.\nLayers directly there: "))
    }

    @Test
    fun a_selector_that_is_not_well_formed_is_an_error_that_names_the_step() {
        for (wrong in listOf(".block[", ".block]", ".block[a]", ".block[-1]", ".block[1..]", ".block[2..1]", ".block[0..1..2]",
            ".block[+1]", ".", ".9lives", ".bl-ock", "..block", "[0]", "a//b", "/a", "a/", ".block .[0]")) {
            val message = assertFailsWith<IllegalArgumentException>(wrong) { model().selectOrEmpty(wrong) }.message!!
            assertTrue(message.startsWith("Selector '$wrong', step '"), "$wrong: $message")
        }
        assertEquals("A selector can't be empty.", refused(""))
        assertEquals("A selector can't be empty.", refused("   "))
    }

    @Test
    fun selectOrEmpty_gives_an_empty_list_when_nothing_is_found() {
        assertEquals(emptyList(), model().selectOrEmpty(".nrm"))
        assertEquals(emptyList(), model().selectOrEmpty(".head .norm"))
        assertEquals(listOf("head"), model().selectOrEmpty(".head").map { it.path })
    }

    // Roles.

    @Test
    fun the_normalization_layers_have_the_role_norm_and_nothing_else_has() {
        val model = sequential<FP32, Float> {
            input(4)
            dense(4, id = "fc")
            layerNorm(intArrayOf(4), id = "ln")
            batchNorm(4, id = "bn")
            groupNorm(2, 4, id = "gn")
            stage("s") { dense(4, id = "fc") }
        }
        val found = model.select(".norm")
        assertEquals(listOf("ln", "bn", "gn"), found.map { it.path })
        assertTrue(found[0].module is LayerNormalization<*, *>)
        assertTrue(found[1].module is BatchNormalization<*, *>)
        assertTrue(found[2].module is GroupNormalization<*, *>)
        assertEquals(setOf(ROLE_NORM), found[0].module.roles)
    }

    @Test
    fun a_stage_has_the_roles_it_was_given_and_a_stage_without_has_none() {
        val model = model()
        assertEquals(setOf("head", "out_1"), model.select("head").single().module.roles)
        assertEquals(listOf("head"), paths(".out_1"))
        val plain = sequential<FP32, Float> { input(2); stage("s") { dense(2, id = "fc") } }
        assertEquals(emptySet(), plain.select("s").single().module.roles)
    }

    @Test
    fun a_stage_in_another_dtype_has_its_roles() {
        val model = sequential<FP32, Float> {
            input(4)
            stage("half", FP16, roles = setOf("block")) { dense(4, id = "fc") }
        }
        assertEquals(listOf("half"), paths(".block", model))
        assertEquals(listOf("half/half/fc"), paths(".block half/fc", model))
    }

    @Test
    fun a_role_that_can_not_be_written_in_a_selector_is_refused_when_the_model_is_built() {
        for (wrong in listOf("", "9lives", "bl-ock", "a b", ".block", "blöck")) {
            val message = assertFailsWith<IllegalArgumentException>(wrong) {
                sequential<FP32, Float> { input(2); stage("s", roles = setOf(wrong)) { dense(2) } }
            }.message!!
            assertTrue("Roles of 's' that can't be used in a selector: '$wrong'" in message, message)
        }
    }

    // What stays as it was.

    private class Bare(override val id: String, override val children: List<ModuleNode> = emptyList()) : ModuleNode {
        override val name: String get() = id
        override var path: String? = null
        override val params: List<ModuleParameter<*, *>> get() = emptyList()
    }

    @Test
    fun a_node_that_knows_nothing_of_roles_has_none_and_is_found_by_path() {
        val leaf = Bare("leaf")
        val root = Bare("root", listOf(Bare("mid", listOf(leaf))))
        assertEquals(emptySet(), leaf.roles)
        assertSame(leaf, root.select("mid/leaf").single().module)
        assertEquals(emptyList(), root.selectOrEmpty(".norm"))
    }

    @Test
    fun the_path_of_a_result_is_the_path_bindPaths_gives_and_select_does_not_set_it() {
        val model = model()
        val found = model.select(".block .norm")
        assertTrue(found.all { it.module.path == null })
        bindPaths(model, base = "")
        assertEquals(found.map { it.module.path }, found.map { it.path })
    }

    @Test
    fun roles_do_not_change_the_ids_of_the_parameters() {
        fun build(withRoles: Boolean) = sequential<FP32, Float>(seed = 7) {
            input(4)
            if (withRoles) stage("b", roles = setOf("block")) { dense(4, id = "fc") } else stage("b") { dense(4, id = "fc") }
        }
        assertEquals(build(false).parameterIds().map { it.first.canonical }, build(true).parameterIds().map { it.first.canonical })
    }
}
