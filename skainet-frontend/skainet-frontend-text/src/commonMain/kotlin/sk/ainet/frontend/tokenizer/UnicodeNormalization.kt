package sk.ainet.frontend.tokenizer

/** Unicode normalisation forms a `tokenizer.json` normalizer can request. */
public enum class NormalizationForm { NFC, NFD, NFKC, NFKD }

/**
 * Unicode normalisation.
 *
 * JVM and Android use `java.text.Normalizer`; JS and Wasm/JS use `String.prototype.normalize`.
 * Kotlin/Native and Wasm/WASI have no normalisation in their platform library and use tables of
 * Unicode 16.0 that ship with this module, so every target implements the four forms.
 *
 * The Unicode version is the platform's where the platform normalises. For text in characters
 * that are older than all of them, which is nearly all text, the targets agree.
 */
public expect object UnicodeNormalization {
    /** `true` when this target implements the forms. It is `true` on every target; kept for callers that ask. */
    public val isExact: Boolean

    public fun normalize(text: String, form: NormalizationForm): String
}
