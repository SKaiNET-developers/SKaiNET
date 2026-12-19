package sk.ainet.docs.samples

import sk.ainet.compile.hlo.TypeMapper
import sk.ainet.io.model.DTypeMapping
import sk.ainet.lang.types.DType
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Keeps the reference page `docs/modules/ROOT/pages/reference/element-types.adoc` in step with
 * `DType.entries`, the StableHLO type mapper and the format-neutral `DataType` mapping.
 */
class ElementTypesPageTest {

    private fun stableHlo(dtype: DType): String =
        runCatching { "`${TypeMapper().mapDType(dtype.name)}`" }.getOrDefault("none")

    @Test
    fun the_reference_page_holds_every_element_type() {
        val page = File("../docs/modules/ROOT/pages/reference/element-types.adoc")
        assertTrue(page.exists(), "missing ${page.absolutePath}")
        val text = page.readText()
        val begin = "// tag::types[]\n"
        val end = "// end::types[]"
        assertTrue(begin in text && end in text, "the page needs the types tag")
        val onPage = text.substringAfter(begin).substringBefore(end)

        val expected = buildString {
            append("[cols=\"2,2,1,1,1,2\",options=\"header\"]\n|===\n")
            append("| Type | Name | Bits | Signed | StableHLO | In a file\n")
            DType.entries.forEach {
                append("\n| `${it::class.simpleName}`\n| `${it.name}`\n| ${it.sizeInBits}\n")
                append("| ${if (it.isSigned) "yes" else "no"}\n| ${stableHlo(it)}\n")
                append("| `${DTypeMapping.fromSkainetDType(it).name}`\n")
            }
            append("|===\n")
        }
        assertEquals(
            expected, onPage,
            "reference/element-types.adoc differs from DType.entries; replace the block between the types tags " +
                "with the expected text",
        )
        assertTrue("${DType.entries.size} element types" in text, "the page states the number of element types")
    }
}
