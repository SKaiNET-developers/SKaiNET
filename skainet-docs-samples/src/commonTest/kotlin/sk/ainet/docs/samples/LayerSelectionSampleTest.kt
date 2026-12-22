package sk.ainet.docs.samples

import kotlin.test.Test
import kotlin.test.assertEquals

/** The sample of the how-to page "Find layers in a model", and the outputs the page shows. */
class LayerSelectionSampleTest {

    @Test
    fun the_selectors_of_the_page_find_what_the_page_says() {
        val (allNorms, oneLayer, normsInBlocks, firstBlockNorm, headLayer) = LayerSelection.selections()
        assertEquals(listOf("block.0/norm", "block.1/norm", "block.2/norm"), allNorms)
        assertEquals(listOf("block.1/fc"), oneLayer)
        assertEquals(allNorms, normsInBlocks)
        assertEquals(listOf("block.0/norm"), firstBlockNorm)
        assertEquals(listOf("head/fc"), headLayer)
    }

    @Test
    fun the_result_is_a_list_for_kotlin() {
        assertEquals(2 * (8 * 8 + 8), LayerSelection.kotlinDoesTheRest())
    }

    @Test
    fun nothing_found_is_the_error_of_the_page() {
        val (message, none) = LayerSelection.nothingFound()
        assertEquals("Nothing matches '.block .nrm': no layer has the role 'nrm'.\nRoles in this model: block, head, norm", message)
        assertEquals(0, none)
    }

    @Test
    fun a_hook_sees_the_selected_layers() {
        assertEquals(List(3) { "norm Shape: Dimensions = [1 x 8], Size (Volume) = 8" }, LayerSelection.observed())
    }
}
