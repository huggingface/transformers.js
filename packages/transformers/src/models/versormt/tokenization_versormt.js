import { PreTrainedTokenizer } from '../../tokenization_utils.js';
import { Tensor } from '../../utils/tensor.js';

/**
 * The VersorMTTokenizer class is used to tokenize text for VersorMT models.
 *
 * VersorMT has no language tokens. Instead, the translation direction is
 * passed to the model as the indices of the source and target languages.
 */
export class VersorMTTokenizer extends PreTrainedTokenizer {
    constructor(tokenizerJSON, tokenizerConfig) {
        super(tokenizerJSON, tokenizerConfig);

        this.language_codes = tokenizerConfig.languages;
    }

    /**
     * Helper function to build translation inputs for a `VersorMTTokenizer`.
     * @param {string|string[]} raw_inputs The text to tokenize.
     * @param {Object} tokenizer_options Options to be sent to the tokenizer
     * @param {Object} generate_kwargs Generation options.
     * @returns {Object} Object to be passed to the model.
     */
    _build_translation_inputs(raw_inputs, tokenizer_options, generate_kwargs) {
        const { src_lang, tgt_lang } = generate_kwargs;
        const languages = [src_lang, tgt_lang].map((x) => this.language_codes.indexOf(x));
        if (languages.includes(-1) || src_lang === tgt_lang) {
            throw new Error(
                `\`src_lang\` ("${src_lang}") and \`tgt_lang\` ("${tgt_lang}") must be two different languages from: {${this.language_codes.join(', ')}}`,
            );
        }

        // Allow translations of any length the model supports (excluding the decoder start token).
        const max_new_tokens = this.model_max_length - 1;
        generate_kwargs.max_new_tokens = Math.min(generate_kwargs.max_new_tokens ?? max_new_tokens, max_new_tokens);

        return {
            ...this._call(raw_inputs, tokenizer_options),
            languages: new Tensor('int64', languages.map(BigInt), [2]),
        };
    }
}
