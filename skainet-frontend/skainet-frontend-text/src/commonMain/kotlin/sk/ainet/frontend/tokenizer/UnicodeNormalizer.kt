package sk.ainet.frontend.tokenizer

/**
 * Unicode normalisation (UAX #15) in plain Kotlin, for the targets whose platform has none:
 * Kotlin/Native and Wasm/WASI. The four forms, from the tables in [UnicodeNormalizationData].
 *
 * Decomposition replaces every code point by its full decomposition (canonical for NFD and NFC,
 * compatibility for NFKD and NFKC; Hangul by rule) and puts combining marks into canonical order.
 * Composition then joins a starter with the marks that follow it, where no mark of the same or a
 * higher class stands between.
 */
internal object UnicodeNormalizer {

    fun normalize(text: String, form: NormalizationForm): String {
        // ASCII is unchanged in every form, and is most of what a tokenizer sees.
        var ascii = true
        for (ch in text) if (ch.code >= 0x80) { ascii = false; break }
        if (ascii) return text

        val compatibility = form == NormalizationForm.NFKC || form == NormalizationForm.NFKD
        val points = decompose(text, compatibility)
        reorder(points)
        val compose = form == NormalizationForm.NFC || form == NormalizationForm.NFKC
        val size = if (compose) compose(points) else points.size

        val out = StringBuilder(size + 8)
        for (i in 0 until size) appendCodePoint(out, points.data[i])
        val result = out.toString()
        return if (result == text) text else result
    }

    /** A growable list of code points. */
    private class Points(capacity: Int) {
        var data = IntArray(capacity)
        var size = 0
        fun add(value: Int) {
            if (size == data.size) data = data.copyOf(maxOf(16, size * 2))
            data[size++] = value
        }
    }

    private fun decompose(text: String, compatibility: Boolean): Points {
        val out = Points(text.length + 16)
        var i = 0
        while (i < text.length) {
            val high = text[i]
            var cp = high.code
            if (high.isHighSurrogate() && i + 1 < text.length && text[i + 1].isLowSurrogate()) {
                cp = 0x10000 + ((high.code - 0xD800) shl 10) + (text[i + 1].code - 0xDC00)
                i++
            }
            i++
            when {
                cp < 0x80 -> out.add(cp)
                cp in HANGUL_BASE until HANGUL_BASE + HANGUL_COUNT -> {
                    val index = cp - HANGUL_BASE
                    out.add(L_BASE + index / N_COUNT)
                    out.add(V_BASE + (index % N_COUNT) / T_COUNT)
                    val t = index % T_COUNT
                    if (t != 0) out.add(T_BASE + t)
                }
                else -> {
                    val mapped = (if (compatibility) Tables.compatibility[cp] else null) ?: Tables.canonical[cp]
                    if (mapped == null) out.add(cp) else for (m in mapped) out.add(m)
                }
            }
        }
        return out
    }

    /** Canonical ordering: a stable sort, by combining class, of every run of marks with a class above 0. */
    private fun reorder(points: Points) {
        val data = points.data
        var i = 1
        while (i < points.size) {
            val cc = combiningClass(data[i])
            if (cc != 0) {
                // Insertion sort: runs are short, and it is stable.
                var j = i
                val value = data[i]
                while (j > 0) {
                    val before = combiningClass(data[j - 1])
                    if (before <= cc) break // 0 is a starter and stops the run
                    data[j] = data[j - 1]
                    j--
                }
                data[j] = value
            }
            i++
        }
    }

    /** Composes in place and returns the new size. */
    private fun compose(points: Points): Int {
        if (points.size == 0) return 0
        val data = points.data
        var starterPos = 0
        var starter = data[0]
        var lastClass = combiningClass(starter)
        if (lastClass != 0) lastClass = 256 // a text that begins with a mark has no starter to compose with
        var size = 1
        for (i in 1 until points.size) {
            val cp = data[i]
            val cc = combiningClass(cp)
            val composite = if (lastClass < cc || lastClass == 0) composite(starter, cp) else -1
            if (composite != -1) {
                data[starterPos] = composite
                starter = composite
            } else {
                if (cc == 0) {
                    starterPos = size
                    starter = cp
                }
                lastClass = cc
                data[size++] = cp
            }
        }
        return size
    }

    private fun composite(first: Int, second: Int): Int {
        if (first in L_BASE until L_BASE + L_COUNT && second in V_BASE until V_BASE + V_COUNT) {
            return HANGUL_BASE + ((first - L_BASE) * V_COUNT + (second - V_BASE)) * T_COUNT
        }
        if (first in HANGUL_BASE until HANGUL_BASE + HANGUL_COUNT && (first - HANGUL_BASE) % T_COUNT == 0 &&
            second in T_BASE + 1 until T_BASE + T_COUNT
        ) {
            return first + (second - T_BASE)
        }
        return Tables.composition[(first.toLong() shl 32) or second.toLong()] ?: -1
    }

    private fun combiningClass(cp: Int): Int = if (cp < 0x300) 0 else Tables.combiningClass[cp] ?: 0

    private fun appendCodePoint(out: StringBuilder, cp: Int) {
        if (cp < 0x10000) {
            out.append(cp.toChar())
        } else {
            val v = cp - 0x10000
            out.append((0xD800 + (v shr 10)).toChar())
            out.append((0xDC00 + (v and 0x3FF)).toChar())
        }
    }

    /** The tables of [UnicodeNormalizationData], parsed when the first non-ASCII text arrives. */
    private object Tables {
        val canonical: Map<Int, IntArray> = mapping(UnicodeNormalizationData.CANONICAL)
        val compatibility: Map<Int, IntArray> = mapping(UnicodeNormalizationData.COMPATIBILITY)

        val combiningClass: Map<Int, Int> = HashMap<Int, Int>().also { map ->
            entries(UnicodeNormalizationData.COMBINING_CLASS) { entry ->
                val range = entry.substringBefore('=')
                val value = entry.substringAfter('=').toInt()
                val first = range.substringBefore('-').toInt(16)
                val last = range.substringAfter('-').toInt(16)
                for (cp in first..last) map[cp] = value
            }
        }

        val composition: Map<Long, Int> = HashMap<Long, Int>().also { map ->
            entries(UnicodeNormalizationData.COMPOSITION) { entry ->
                val parts = entry.split(' ')
                map[(parts[0].toLong(16) shl 32) or parts[1].toLong(16)] = parts[2].toInt(16)
            }
        }

        private fun mapping(chunks: List<String>): Map<Int, IntArray> = HashMap<Int, IntArray>().also { map ->
            entries(chunks) { entry ->
                val target = entry.substringAfter('=').split(' ')
                map[entry.substringBefore('=').toInt(16)] = IntArray(target.size) { target[it].toInt(16) }
            }
        }

        private inline fun entries(chunks: List<String>, block: (String) -> Unit) {
            for (chunk in chunks) for (entry in chunk.split(';')) if (entry.isNotEmpty()) block(entry)
        }
    }

    private const val HANGUL_BASE = 0xAC00
    private const val L_BASE = 0x1100
    private const val V_BASE = 0x1161
    private const val T_BASE = 0x11A7
    private const val L_COUNT = 19
    private const val V_COUNT = 21
    private const val T_COUNT = 28
    private const val N_COUNT = V_COUNT * T_COUNT
    private const val HANGUL_COUNT = L_COUNT * N_COUNT
}
