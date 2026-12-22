package sk.ainet.frontend.tokenizer

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * The four forms on every target (#1661). The expected strings are those of `java.text.Normalizer`
 * and Python `unicodedata`; on Kotlin/Native and Wasm/WASI they come from the tables of this module,
 * which the JVM test `UnicodeNormalizerAgainstJdkTest` compares with the JDK for every code point.
 */
class UnicodeNormalizationTest {

    private fun n(text: String, form: NormalizationForm) = UnicodeNormalization.normalize(text, form)

    @Test
    fun every_target_implements_the_forms() = assertTrue(UnicodeNormalization.isExact)

    @Test
    fun nfd_splits_a_letter_from_its_marks_and_nfc_joins_them() {
        assertEquals("u\u0308", n("\u00fc", NormalizationForm.NFD))
        assertEquals("\u00fc", n("u\u0308", NormalizationForm.NFC))
        assertEquals("Gru\u0308\u00dfe aus Mu\u0308nchen!", n("Gr\u00fc\u00dfe aus M\u00fcnchen!", NormalizationForm.NFD))
        // Two marks on one letter: U+1EC7 is e + dot below + circumflex.
        assertEquals("e\u0323\u0302", n("\u1ec7", NormalizationForm.NFD))
        assertEquals("\u1ec7", n("e\u0302\u0323", NormalizationForm.NFC), "marks are put in canonical order first")
    }

    @Test
    fun marks_are_put_in_canonical_order() {
        // Acute (class 230) before dot below (class 220) is the wrong order.
        assertEquals("a\u0323\u0301", n("a\u0301\u0323", NormalizationForm.NFD))
        // Marks of the same class keep their order.
        assertEquals("a\u0301\u0300", n("a\u0301\u0300", NormalizationForm.NFD))
        assertEquals("\u00e1\u0300", n("a\u0301\u0300", NormalizationForm.NFC))
    }

    @Test
    fun a_mark_of_the_same_class_in_between_blocks_composition() {
        // a + grave + acute: the grave composes, the acute is blocked by it and stays.
        assertEquals("\u00e0\u0301", n("a\u0300\u0301", NormalizationForm.NFC))
    }

    @Test
    fun compatibility_forms_replace_ligatures_and_width_variants() {
        assertEquals("fi", n("\ufb01", NormalizationForm.NFKC))
        assertEquals("fi", n("\ufb01", NormalizationForm.NFKD))
        assertEquals("\ufb01", n("\ufb01", NormalizationForm.NFC), "the canonical forms keep the ligature")
        assertEquals("ABC123", n("\uff21\uff22\uff23\uff11\uff12\uff13", NormalizationForm.NFKC))
        assertEquals("1/2", n("\u00bd", NormalizationForm.NFKC).replace('\u2044', '/'))
        assertEquals(" ", n("\u00a0", NormalizationForm.NFKC))
    }

    @Test
    fun hangul_syllables_are_decomposed_and_composed_by_rule() {
        assertEquals("\u1112\u1161\u11ab", n("\ud55c", NormalizationForm.NFD))
        assertEquals("\ud55c", n("\u1112\u1161\u11ab", NormalizationForm.NFC))
        assertEquals("\uac00", n("\u1100\u1161", NormalizationForm.NFC))
    }

    @Test
    fun characters_outside_the_basic_plane_are_handled_as_one_code_point() {
        // U+1D15E MUSICAL SYMBOL HALF NOTE decomposes to U+1D157 U+1D165 and is excluded from composition.
        assertEquals("\ud834\udd57\ud834\udd65", n("\ud834\udd5e", NormalizationForm.NFD))
        assertEquals("\ud834\udd57\ud834\udd65", n("\ud834\udd5e", NormalizationForm.NFC))
        val emoji = "\ud83d\ude00 ok"
        assertEquals(emoji, n(emoji, NormalizationForm.NFKC))
    }

    @Test
    fun text_that_is_already_normal_comes_back_unchanged() {
        val ascii = "plain ASCII text"
        for (form in NormalizationForm.entries) assertEquals(ascii, n(ascii, form))
        assertEquals("\u65e5\u672c\u8a9e", n("\u65e5\u672c\u8a9e", NormalizationForm.NFKC))
        assertEquals("", n("", NormalizationForm.NFD))
    }

    @Test
    fun bert_accent_stripping_works_on_precomposed_text() {
        val bert = Normalizer.Bert(stripAccents = null, lowercase = true)
        assertEquals("cafe", bert.apply("Caf\u00e9"))
        assertEquals("gru\u00dfe aus munchen!", bert.apply("Gr\u00fc\u00dfe aus M\u00fcnchen!"))
        assertEquals("cafe", Normalizer.stripAccents("caf\u00e9"))
    }
}
