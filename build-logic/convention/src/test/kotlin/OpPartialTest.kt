import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class OpPartialTest {

    private val partialsDir = File(checkNotNull(System.getProperty("skainet.partialsDir")) {
        "the test task sets skainet.partialsDir"
    })

    @Test
    fun everyPartialInTheRepoIsWellFormedAndHasTheMandatoryTags() {
        val files = File(partialsDir, "ops").walkTopDown().filter { it.extension == "adoc" }.toList()
        assertTrue(files.size >= 8, "expected the operator partials under $partialsDir, found ${files.size}")
        val faults = files.flatMap { file ->
            val partial = OpPartial.parse(file)
            val name = file.relativeTo(partialsDir).invariantSeparatorsPath
            partial.problems.map { "$name: $it" } +
                partial.missingMandatoryTags.map { "$name: tag '$it' is missing or empty" }
        }
        assertEquals(emptyList(), faults)
    }

    // The SPDX lines in the two tests below are test input, not the licence of this file.
    // REUSE-IgnoreStart
    @Test
    fun readsHeaderTagsAndReferenceKeys() {
        val partial = OpPartial.parse(
            """
            // SPDX-License-Identifier: CC-BY-4.0 AND Apache-2.0
            // SPDX-FileCopyrightText: 2027 SKaiNET contributors
            // documented-by: @someone

            // tag::math[]
            stem:[y = x]
            // end::math[]

            // tag::numerics[]
            // to be written
            // end::numerics[]

            // tag::references[]
            include::partial${'$'}refs/hendrycks2016gelu.adoc[]
            include::partial${'$'}refs/goodfellow2016dl.adoc[]
            include::partial${'$'}refs/hendrycks2016gelu.adoc[]
            // end::references[]
            """.trimIndent(),
        )
        assertEquals(emptyList(), partial.problems)
        assertEquals("CC-BY-4.0 AND Apache-2.0", partial.spdxLicense)
        assertEquals("2027 SKaiNET contributors", partial.spdxCopyright)
        assertEquals("@someone", partial.documentedBy)
        assertEquals("stem:[y = x]\n", partial.tags["math"])
        assertEquals(listOf("math", "numerics", "references"), partial.tags.keys.toList())
        assertEquals(listOf("math", "references"), partial.filledTags)
        assertFalse(partial.hasContent("numerics"), "a region of comments only counts as empty")
        assertEquals(listOf("intuition", "examples"), partial.missingMandatoryTags)
        assertEquals(listOf("hendrycks2016gelu", "goodfellow2016dl"), partial.referenceKeys)
    }

    @Test
    fun aPartialWithoutHeaderHasNullHeaderFields() {
        val partial = OpPartial.parse("// tag::math[]\nx\n// end::math[]\n// documented-by: late\n")
        assertNull(partial.spdxLicense)
        assertNull(partial.spdxCopyright)
        assertNull(partial.documentedBy, "header lines count only before the first tag")
    }
    // REUSE-IgnoreEnd

    @Test
    fun aCommentInsideASourceBlockDoesNotMakeTheRegionEmpty() {
        val partial = OpPartial.parse("// tag::examples[]\n----\n// a Kotlin comment\nval x = 1\n----\n// end::examples[]\n")
        assertTrue(partial.hasContent("examples"))
    }

    @Test
    fun reportsBrokenTagStructure() {
        assertEquals(
            listOf("tag 'math' has no end line"),
            OpPartial.parse("// tag::math[]\nx\n").problems,
        )
        assertEquals(
            listOf("line 1: tag 'math' ends but is not open"),
            OpPartial.parse("// end::math[]\n").problems,
        )
        assertEquals(
            listOf("line 4: tag 'math' opens a second time"),
            OpPartial.parse("// tag::math[]\nx\n// end::math[]\n// tag::math[]\n// end::math[]\n").problems.take(1),
        )
        assertEquals(
            listOf("line 3: tag 'a' ends before 'b' does"),
            OpPartial.parse("// tag::a[]\n// tag::b[]\n// end::a[]\n// end::b[]\n").problems,
        )
    }

    @Test
    fun nestedRegionsBothGetTheInnerLines() {
        val partial = OpPartial.parse("// tag::a[]\none\n// tag::b[]\ntwo\n// end::b[]\n// end::a[]\n")
        assertEquals(emptyList(), partial.problems)
        assertEquals("one\ntwo\n", partial.tags["a"])
        assertEquals("two\n", partial.tags["b"])
    }

    @Test
    fun theBadgeNeedsCompleteProseAndTheAnnotationOnTopOfIt() {
        val complete = OpPartial.parse(OpPartial.MANDATORY_TAGS.joinToString("\n") { "// tag::$it[]\ntext\n// end::$it[]" })
        val withoutMath = OpPartial.parse("// tag::math[]\n// end::math[]\n// tag::intuition[]\ntext\n// end::intuition[]\n")
        assertTrue(complete.isComplete)
        assertFalse(withoutMath.isComplete)

        assertEquals(DarcState.NONE, darcState(validated = false, partial = null))
        assertEquals(DarcState.NONE, darcState(validated = true, partial = null))
        assertEquals(DarcState.NONE, darcState(validated = false, partial = withoutMath))
        assertEquals(DarcState.NONE, darcState(validated = true, partial = withoutMath))
        assertEquals(DarcState.PROSE, darcState(validated = false, partial = complete))
        assertEquals(DarcState.VALIDATED, darcState(validated = true, partial = complete))
        assertEquals(listOf("✅", "⚠", "✖"), DarcState.entries.map { it.symbol })
    }

    @Test
    fun thePageShowsEveryKnownRegionOnce() {
        assertEquals(OpPartial.SECTION_TAGS, PROSE_BEFORE_NOTES + PROSE_AFTER_NOTES)
    }
}
