import java.io.File

/**
 * What the generator needs to know about one hand-written operator partial
 * (`docs/modules/ROOT/partials/ops/<group>/<name>.adoc`), read once.
 *
 * A partial is a list of tagged regions. The generated page includes each
 * region under its own heading, so the generator has to know which regions
 * exist: Antora warns on an include of a tag the file lacks, `optional` or not.
 */
// The SPDX tag names below are what the parser looks for, not the licence of this file;
// `reuse lint` must not read them as one.
// REUSE-IgnoreStart
internal data class OpPartial(
    /** Region name to its body, in file order. The tag lines are not part of a body. */
    val tags: Map<String, String>,
    /** Value of the `// documented-by:` header line, or null. */
    val documentedBy: String?,
    /** Value of the `// SPDX-License-Identifier:` header line, or null. */
    val spdxLicense: String?,
    /** Value of the `// SPDX-FileCopyrightText:` header line, or null. */
    val spdxCopyright: String?,
    /** Keys of the `partial$refs/<key>.adoc` includes, in file order, without repeats. */
    val referenceKeys: List<String>,
    /** Faults in the tag structure, each with its line number. Empty for a well-formed file. */
    val problems: List<String>,
) {
    /** True when the region exists and holds more than blank lines and line comments. */
    fun hasContent(tag: String): Boolean = tags[tag]?.lineSequence()?.any(::isContentLine) == true

    /** The regions of [SECTION_TAGS] that have content, in page order. */
    val filledTags: List<String> get() = SECTION_TAGS.filter(::hasContent)

    /** The regions of [MANDATORY_TAGS] that are absent or have no content. */
    val missingMandatoryTags: List<String> get() = MANDATORY_TAGS.filterNot(::hasContent)

    /** True when every region of [MANDATORY_TAGS] has content. */
    val isComplete: Boolean get() = missingMandatoryTags.isEmpty()

    companion object {
        /** A partial without content in each of these gets no prose badge. */
        val MANDATORY_TAGS: List<String> = listOf("math", "intuition", "examples", "references")

        /** Every region the generated page knows, in the order the page shows them. */
        val SECTION_TAGS: List<String> = listOf(
            "math", "intuition", "shapes", "numerics", "examples", "plot", "references", "attribution",
        )

        private val TAG_LINE = Regex("""^//\s*(tag|end)::([A-Za-z0-9_-]+)\[]\s*$""")
        private val HEADER_LINE = Regex("""^//\s*(SPDX-License-Identifier|SPDX-FileCopyrightText|documented-by):\s*(.*\S)\s*$""")
        private val REFERENCE_INCLUDE = Regex("""partial\${'$'}refs/([A-Za-z0-9_.-]+)\.adoc""")

        private fun isContentLine(line: String): Boolean {
            val trimmed = line.trim()
            // `////` opens a comment block in AsciiDoc; only `//` is a line comment.
            return trimmed.isNotEmpty() && !(trimmed.startsWith("//") && !trimmed.startsWith("///"))
        }

        fun parse(file: File): OpPartial = parse(file.readText())

        fun parse(text: String): OpPartial {
            val bodies = LinkedHashMap<String, StringBuilder>()
            val open = ArrayDeque<String>()
            val problems = mutableListOf<String>()
            val header = mutableMapOf<String, String>()
            var beforeFirstTag = true

            text.lineSequence().forEachIndexed { index, line ->
                val lineNumber = index + 1
                val tagLine = TAG_LINE.matchEntire(line)
                if (tagLine == null) {
                    if (beforeFirstTag) {
                        HEADER_LINE.matchEntire(line)?.let { header.putIfAbsent(it.groupValues[1], it.groupValues[2]) }
                    }
                    open.forEach { bodies.getValue(it).appendLine(line) }
                    return@forEachIndexed
                }
                beforeFirstTag = false
                val (kind, name) = tagLine.destructured
                if (kind == "tag") {
                    when {
                        name in open -> problems += "line $lineNumber: tag '$name' opens inside itself"
                        name in bodies -> problems += "line $lineNumber: tag '$name' opens a second time"
                        else -> {
                            bodies[name] = StringBuilder()
                            open.addLast(name)
                        }
                    }
                } else {
                    when {
                        open.lastOrNull() == name -> open.removeLast()
                        name in open -> {
                            problems += "line $lineNumber: tag '$name' ends before '${open.last()}' does"
                            open.remove(name)
                        }
                        else -> problems += "line $lineNumber: tag '$name' ends but is not open"
                    }
                }
            }
            open.forEach { problems += "tag '$it' has no end line" }

            return OpPartial(
                tags = bodies.mapValues { it.value.toString() },
                documentedBy = header["documented-by"],
                spdxLicense = header["SPDX-License-Identifier"],
                spdxCopyright = header["SPDX-FileCopyrightText"],
                referenceKeys = REFERENCE_INCLUDE.findAll(text).map { it.groupValues[1] }.distinct().toList(),
                problems = problems,
            )
        }
    }
}
// REUSE-IgnoreEnd

/** Documentation state of one operator, layer, loss, optimizer or metric. */
internal enum class DarcState(val symbol: String) {
    /** Complete prose, and a reviewer signed it off with `@DarcValidated`. */
    VALIDATED("✅"),

    /** Complete prose that no reviewer has signed off. */
    PROSE("⚠"),

    /** No partial, or one without content in a mandatory region. */
    NONE("✖"),
}

/**
 * The state for a declaration whose `@DarcValidated` presence is [validated] and whose
 * partial is [partial]. The annotation counts only on complete prose: a signature on a
 * partial that has since lost a mandatory region is [DarcState.NONE].
 */
internal fun darcState(validated: Boolean, partial: OpPartial?): DarcState = when {
    partial == null || !partial.isComplete -> DarcState.NONE
    validated -> DarcState.VALIDATED
    else -> DarcState.PROSE
}

/**
 * The `partials/` directory of the Antora module that [outputDir] is a `pages/` subdirectory
 * of, or null when [outputDir] is not inside an Antora module.
 */
internal fun partialsRootFor(outputDir: File): File? {
    val path = outputDir.absolutePath.replace(File.separatorChar, '/')
    val idx = path.indexOf("/pages/")
    if (idx < 0) return null
    return File(File(path.substring(0, idx)), "partials")
}

/** The regions the generated page shows before the generated notes, in order. */
internal val PROSE_BEFORE_NOTES: List<String> = listOf("math", "intuition", "shapes", "numerics", "examples", "plot")

/** The regions the generated page shows after the generated notes, in order. */
internal val PROSE_AFTER_NOTES: List<String> = listOf("references", "attribution")
