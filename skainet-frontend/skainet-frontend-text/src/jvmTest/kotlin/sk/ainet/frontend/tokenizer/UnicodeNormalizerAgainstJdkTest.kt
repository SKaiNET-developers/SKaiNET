package sk.ainet.frontend.tokenizer

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * [UnicodeNormalizer], which Kotlin/Native and Wasm/WASI use, against `java.text.Normalizer`:
 * every code point the JDK knows, alone and after a starter, and random sequences of the
 * characters that make normalisation hard (marks of several classes, Hangul jamo, composites).
 *
 * The tables are Unicode 16.0. A JDK with an older Unicode does not decompose what was added
 * since, so code points that are unassigned for the JDK are left out.
 */
class UnicodeNormalizerAgainstJdkTest {

    private fun jdk(text: String, form: NormalizationForm): String =
        java.text.Normalizer.normalize(text, java.text.Normalizer.Form.valueOf(form.name))

    private fun known(cp: Int): Boolean =
        Character.getType(cp) != Character.UNASSIGNED.toInt() && cp !in 0xD800..0xDFFF

    private fun describe(text: String): String = text.codePoints().toArray().joinToString(" ") { it.toString(16) }

    @Test
    fun every_code_point_alone_and_after_a_starter() {
        var compared = 0
        for (cp in 0..0x10FFFF) {
            if (!known(cp)) continue
            val alone = String(Character.toChars(cp))
            for (text in listOf(alone, "a$alone", "$alone\u0301\u0323")) {
                for (form in NormalizationForm.entries) {
                    val expected = jdk(text, form)
                    val actual = UnicodeNormalizer.normalize(text, form)
                    if (expected != actual) assertEquals(describe(expected), describe(actual), "$form of ${describe(text)}")
                    compared++
                }
            }
        }
        assertTrue(compared > 1_000_000, "compared $compared")
    }

    @Test
    fun random_sequences_of_marks_jamo_and_composites() {
        val random = Random(1661)
        val pool = ArrayList<Int>()
        for (cp in 0..0x10FFFF) {
            if (!known(cp)) continue
            val s = String(Character.toChars(cp))
            val combining = Character.getType(cp) == Character.NON_SPACING_MARK.toInt() || Character.getType(cp) == Character.COMBINING_SPACING_MARK.toInt()
            if (combining || jdk(s, NormalizationForm.NFKD) != s || cp in 0x1100..0x11FF) pool.add(cp)
        }
        assertTrue(pool.size > 5000)
        val plain = "aeiouAEIOUcnsyz dD\u00e9\u00fc\u1100\u1161\u11a8\uac00\u0915\u0f71".codePoints().toArray()
        repeat(200_000) {
            val sb = StringBuilder()
            repeat(random.nextInt(1, 9)) {
                sb.appendCodePoint(if (random.nextInt(4) == 0) plain[random.nextInt(plain.size)] else pool[random.nextInt(pool.size)])
            }
            val text = sb.toString()
            for (form in NormalizationForm.entries) {
                val expected = jdk(text, form)
                val actual = UnicodeNormalizer.normalize(text, form)
                if (expected != actual) assertEquals(describe(expected), describe(actual), "$form of ${describe(text)}")
            }
        }
    }

    @Test
    fun a_lone_surrogate_is_kept() {
        val text = "a\uD83D b\uDC00\u00e9"
        for (form in NormalizationForm.entries) assertEquals(jdk(text, form), UnicodeNormalizer.normalize(text, form))
    }
}
