package sk.ainet.docs.samples

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Keeps the StableHLO module shown on `docs/modules/ROOT/pages/explanation/booleans.adoc` in
 * step with what [BooleanMask.maskScoresAsStableHlo] emits.
 */
class BooleansPageTest {

    @Test
    fun the_page_shows_the_module_the_sample_emits() {
        val page = File("../docs/modules/ROOT/pages/explanation/booleans.adoc")
        assertTrue(page.exists(), "missing ${page.absolutePath}")
        val text = page.readText()
        val begin = "// tag::stablehlo-module[]\n[source,mlir]\n----\n"
        val end = "----\n// end::stablehlo-module[]"
        assertTrue(begin in text && end in text, "the page needs the stablehlo-module tag around a source block")
        val onPage = text.substringAfter(begin).substringBefore(end)

        assertEquals(
            BooleanMask.maskScoresAsStableHlo().trimEnd() + "\n", onPage,
            "explanation/booleans.adoc differs from the emitted module; replace the listing between the " +
                "stablehlo-module tags with the expected text",
        )
    }
}
