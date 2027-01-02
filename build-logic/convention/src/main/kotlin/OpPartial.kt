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
