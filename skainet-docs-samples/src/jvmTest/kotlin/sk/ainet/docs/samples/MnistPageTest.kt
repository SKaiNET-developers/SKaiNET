package sk.ainet.docs.samples

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The page "Train MNIST in five minutes" promises a whole program. These tests hold the page to it: every part of
 * the sample is on the page once and in an order that compiles, and the build file names what the code needs.
 */
class MnistPageTest {

    private val root: File = generateSequence(File("").absoluteFile) { it.parentFile }
        .first { File(it, "docs/antora.yml").isFile }
    private val page = File(root, "docs/modules/ROOT/pages/tutorials/mnist-five-minutes.adoc").readText()
    private val sample = File(root, "docs/modules/ROOT/examples/kotlin/sk/ainet/docs/samples/MnistFiveMinutes.kt").readText()

    @Test
    fun the_page_includes_every_part_of_the_sample_once_and_in_order() {
        val onPage = Regex("""MnistFiveMinutes\.kt\[tag=([a-z]+)""").findAll(page).map { it.groupValues[1] }.toList()
        val inSample = Regex("""// tag::([a-z]+)\[]""").findAll(sample).map { it.groupValues[1] }.toList()

        assertEquals(inSample, onPage, "the page must show the parts of the sample in the order of the file")
    }

    @Test
    fun the_build_file_names_a_module_for_every_import() {
        val modules = mapOf(
            "sk.ainet.data.mnist" to "skainet-data-simple",
            "sk.ainet.lang.graph" to "skainet-compile-dag",
            "sk.ainet.lang.nn" to "skainet-lang-core",
            "sk.ainet.context.DirectCpuExecutionContext" to "skainet-backend-cpu",
        )
        for ((prefix, module) in modules) {
            assertTrue(sample.contains("import $prefix"), "the sample no longer imports $prefix")
            assertTrue(page.contains("\"sk.ainet.core:$module\""), "the build file on the page lacks $module")
        }
        // MNISTDataset extends a class of this module, and skainet-data-simple does not pass it on.
        assertTrue(page.contains("\"sk.ainet.core:skainet-data-api\""))
        assertTrue(page.contains("skainet-bom:{skainet_version}"), "the version must come from the docs attribute")
    }

    @Test
    fun the_stated_length_of_the_program_is_right() {
        val stated = Regex("""the whole program, (\d+) lines""").find(page)!!.groupValues[1].toInt()
        val parts = Regex("""// tag::([a-z]+)\[]\n(.*?)\n\s*// end::\1\[]""", RegexOption.DOT_MATCHES_ALL)
            .findAll(sample).map { it.groupValues[1] to it.groupValues[2].lines().size }.toMap()
        // Parts in one block are separated by one empty line, and so are the blocks.
        val lines = parts.values.sum() + (parts.size - 1)
        assertEquals(lines, stated)
    }
}
