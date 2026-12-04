package sk.ainet.test.groundtruth

/**
 * The `op.*` values of one case, read by name. It remembers which names were read, so that
 * [requireAllUsed] can report the rest: a fixture that sets an option SKaiNET ignores would
 * otherwise pass by luck.
 *
 * @param label names the case in a message, e.g. `"Metric 'f1'"`
 */
internal class CaseParams(private val label: String, private val values: Map<String, Any>) {
    private val used = mutableSetOf<String>()

    fun int(name: String): Int? = read(name)?.let {
        (it as? Number)?.toInt() ?: fail(name, it, "an int")
    }

    fun float(name: String): Float? = read(name)?.let {
        (it as? Number)?.toFloat() ?: fail(name, it, "a float")
    }

    /**
     * A number as the double the reference was called with. The file holds a 32-bit float, so
     * `0.1` arrives as `0.1f`; its shortest decimal form is the literal the fixture was written
     * from, and that is what is parsed.
     */
    fun double(name: String): Double? = read(name)?.let {
        when (it) {
            is Float -> it.toString().toDouble()
            is Number -> it.toDouble()
            else -> fail(name, it, "a number")
        }
    }

    /** An option written as `0` or `1`. */
    fun flag(name: String): Boolean? = read(name)?.let {
        when ((it as? Number)?.toInt()) {
            0 -> false
            1 -> true
            else -> fail(name, it, "0 or 1")
        }
    }

    fun string(name: String): String? = read(name)?.let {
        it as? String ?: fail(name, it, "a string")
    }

    fun requireAllUsed() {
        val unknown = values.keys - used
        require(unknown.isEmpty()) {
            "$label: unknown parameter(s) ${unknown.sorted().map { "op.$it" }}"
        }
    }

    fun error(message: String): Nothing = throw IllegalArgumentException("$label: $message")

    private fun read(name: String): Any? {
        used += name
        return values[name]
    }

    private fun fail(name: String, value: Any, expected: String): Nothing =
        error("op.$name must be $expected, found '$value'")
}
