package sk.ainet.frontend.tokenizer

/** No normalisation in the platform library of this target: the tables and rules of [UnicodeNormalizer]. */
public actual object UnicodeNormalization {
    public actual val isExact: Boolean = true

    public actual fun normalize(text: String, form: NormalizationForm): String = UnicodeNormalizer.normalize(text, form)
}
