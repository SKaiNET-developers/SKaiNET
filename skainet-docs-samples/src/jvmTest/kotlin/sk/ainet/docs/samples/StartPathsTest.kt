package sk.ainet.docs.samples

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Keeps the two entry points for a newcomer in step: the "Start in 5 minutes" table of `README.md` and of the docs
 * homepage `docs/modules/ROOT/pages/index.adoc`, and the version in their dependency snippets.
 */
class StartPathsTest {

    private val readme = File("../README.md")
    private val docs = File("../docs")
    private val pages = File(docs, "modules/ROOT/pages")
    private val homepage = File(pages, "index.adoc")

    /** The table rows between the start tags, each as its cells. The first row is the header. */
    private fun rows(file: File, begin: String, end: String): List<List<String>> {
        val text = file.readText()
        assertTrue(begin in text && end in text, "${file.name} needs the start tags")
        return text.substringAfter(begin).substringBefore(end).lines()
            .filter { it.startsWith("| ") }
            .map { line -> line.trim().trim('|').split(" | ").map { it.trim() } }
            .drop(1)
    }

    private fun readmeRows() = rows(readme, "<!-- tag::start[] -->", "<!-- end::start[] -->")

    private fun homepageRows() = rows(homepage, "// tag::start[]", "// end::start[]")

    @Test
    fun readme_and_homepage_offer_the_same_goals() {
        val inReadme = readmeRows().map { it.first() }
        val onHomepage = homepageRows().map { it.first() }
        assertTrue(onHomepage.size >= 5, "the homepage table was not read: $onHomepage")
        assertEquals(
            onHomepage, inReadme,
            "the 'Start in 5 minutes' tables of README.md and docs/modules/ROOT/pages/index.adoc differ; " +
                "change both",
        )
    }

    @Test
    fun readme_and_homepage_send_each_goal_to_the_same_place() {
        val site = "https://skainet-developers.github.io/SKaiNET/skainet/"
        readmeRows().zip(homepageRows()).forEach { (inReadme, onHomepage) ->
            val goal = onHomepage.first()
            val target = onHomepage[1].substringBefore('[')
            val expected = if (target.startsWith("xref:")) {
                site + target.removePrefix("xref:").replace(".adoc", ".html")
            } else {
                target
            }
            assertTrue("($expected)" in inReadme[1], "README.md does not send '$goal' to $expected")
        }
    }

    @Test
    fun every_page_of_the_homepage_table_exists() {
        homepageRows().map { it[1] }.filter { it.startsWith("xref:") }.forEach { cell ->
            val page = cell.removePrefix("xref:").substringBefore('[').substringBefore('#')
            assertTrue(File(pages, page).exists(), "the homepage links to a missing page: $page")
        }
    }

    @Test
    fun readme_shows_the_version_of_the_docs() {
        val docsVersion = Regex("""skainet_version:\s*(\S+)""").find(File(docs, "antora.yml").readText())
            ?.groupValues?.get(1)
        assertTrue(docsVersion != null, "docs/antora.yml has no skainet_version")
        val inReadme = Regex("""skainet-bom:([0-9][^"]*)"""").findAll(readme.readText()).map { it.groupValues[1] }
            .toSet()
        assertEquals(setOf(docsVersion), inReadme, "README.md and docs/antora.yml name different versions")
    }
}
