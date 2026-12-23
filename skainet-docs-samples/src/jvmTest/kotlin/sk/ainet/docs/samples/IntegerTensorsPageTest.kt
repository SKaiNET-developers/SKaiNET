package sk.ainet.docs.samples

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Keeps the StableHLO module shown on `docs/modules/ROOT/pages/explanation/integer-tensors.adoc` in
 * step with what [IntegerTensors.flatIndexAsStableHlo] emits.
 */
class IntegerTensorsPageTest {

    @Test
    fun the_page_shows_the_module_the_sample_emits() {
        val page = File("../docs/modules/ROOT/pages/explanation/integer-tensors.adoc")
        assertTrue(page.exists(), "missing ${page.absolutePath}")
        val text = page.readText()
        val begin = "// tag::stablehlo-module[]\n[source,mlir]\n----\n"
        val end = "----\n// end::stablehlo-module[]"
        assertTrue(begin in text && end in text, "the page needs the stablehlo-module tag around a source block")
        val onPage = text.substringAfter(begin).substringBefore(end)

        assertEquals(
            IntegerTensors.flatIndexAsStableHlo().trimEnd() + "\n", onPage,
            "explanation/integer-tensors.adoc differs from the emitted module; replace the listing between the " +
                "stablehlo-module tags with the expected text",
        )
    }
}
