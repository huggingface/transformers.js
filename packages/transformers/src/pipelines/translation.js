/**
 * @module pipelines
 */

import { Text2TextGenerationPipeline } from './text2text-generation.js';
import { Tensor } from '../utils/tensor.js';

/**
 * @typedef {import('./_base.js').TextPipelineConstructorArgs} TextPipelineConstructorArgs
 * @typedef {import('./_base.js').Disposable} Disposable
 */

/**
 * @typedef {Object} TranslationSingle
 * @property {string} translation_text The translated text.
 * @typedef {TranslationSingle[]} TranslationOutput
 *
 * @callback TranslationPipelineCallback Translate the text(s) given as inputs.
 * @param {string|string[]} texts Texts to be translated.
 * @param {import('./text2text-generation.js').Text2TextGenerationConfig & {src_lang?: string, tgt_lang?: string}} [options] Tokenizer options (`padding`, `truncation`), language codes, and generation options.
 * @returns {Promise<TranslationOutput>}
 *
 * @typedef {TextPipelineConstructorArgs & TranslationPipelineCallback & Disposable} TranslationPipelineType
 */

/**
 * Translates text from one language to another.
 *
 * **Example:** Greedy translation with `onnx-community/versorMT-EU10-ONNX`.
 *
 * Use two different language codes from `de`, `el`, `en`, `es`, `fr`, `it`, `nl`, `pl`, `pt`, `ro`.
 * Each passage is translated independently. `truncation` controls source truncation;
 * `max_new_tokens` overrides `max_length` (which includes BOS), up to 512 tokens total.
 * `no_repeat_ngram_size` defaults to 3; use 0 to allow repetitions. Only greedy decoding is supported.
 * Tested with `fp32`, `q4` and `q4f16` on Node CPU and in Chrome using WASM and WebGPU.
 *
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 * const translate = await pipeline('translation', 'onnx-community/versorMT-EU10-ONNX', { dtype: 'q4f16' });
 * try {
 *   await translate('Where is the train station?', { src_lang: 'en', tgt_lang: 'pl' });
 *   // [{ translation_text: 'Gdzie jest stacja kolejowa?' }]
 * } finally {
 *   await translate.dispose();
 * }
 * ```
 *
 * **Example:** Multilingual translation with `Xenova/nllb-200-distilled-600M`.
 *
 * See the [FLORES-200 language list](https://github.com/facebookresearch/flores/blob/main/flores200/README.md#languages-in-flores-200)
 * for the available languages and their corresponding codes.
 *
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const translator = await pipeline('translation', 'Xenova/nllb-200-distilled-600M');
 * const output = await translator('जीवन एक चॉकलेट बॉक्स की तरह है।', {
 *   src_lang: 'hin_Deva', // Hindi
 *   tgt_lang: 'fra_Latn', // French
 * });
 * // [{ translation_text: 'La vie est comme une boîte à chocolat.' }]
 * ```
 *
 * **Example:** Multilingual translation with `Xenova/m2m100_418M`.
 *
 * See the [M2M100 language list](https://huggingface.co/facebook/m2m100_418M#languages-covered)
 * for the available languages and their corresponding codes.
 *
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const translator = await pipeline('translation', 'Xenova/m2m100_418M');
 * const output = await translator('生活就像一盒巧克力。', {
 *   src_lang: 'zh', // Chinese
 *   tgt_lang: 'en', // English
 * });
 * // [{ translation_text: 'Life is like a box of chocolate.' }]
 * ```
 *
 * **Example:** Multilingual translation with `Xenova/mbart-large-50-many-to-many-mmt`.
 *
 * See the [mBART-50 language list](https://huggingface.co/facebook/mbart-large-50-many-to-many-mmt#languages-covered)
 * for the available languages and their corresponding codes.
 *
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const translator = await pipeline('translation', 'Xenova/mbart-large-50-many-to-many-mmt');
 * const output = await translator('संयुक्त राष्ट्र के प्रमुख का कहना है कि सीरिया में कोई सैन्य समाधान नहीं है', {
 *   src_lang: 'hi_IN', // Hindi
 *   tgt_lang: 'fr_XX', // French
 * });
 * // [{ translation_text: "Le chef de la mission de l 'ONU a déclaré qu 'il n' y a pas de solution militaire en Syria." }]
 * ```
 */
export class TranslationPipeline
    extends /** @type {new (options: TextPipelineConstructorArgs) => TranslationPipelineType & { _call(texts: string|string[], options: object): Promise<TranslationOutput> }} */ (
        /** @type {any} */ (Text2TextGenerationPipeline)
    )
{
    /** @type {'translation_text'} */
    _key = 'translation_text';

    /** @type {TranslationPipelineCallback} */
    async _call(texts, options = {}) {
        if (this.model.config.model_type !== 'versormt') return super._call(texts, options);
        const config = /** @type {import('../models/versormt/modeling_versormt.js').VersorMTConfig} */ (
            this.model.config
        );

        const { src_lang, tgt_lang, truncation = true, padding = false, ...generation } = options;
        const indices = [src_lang, tgt_lang].map((lang) => config.languages.indexOf(lang));
        if (indices.includes(-1) || src_lang === tgt_lang) {
            throw new Error(`VersorMT requires distinct src_lang and tgt_lang from: ${config.languages.join(', ')}.`);
        }
        if (padding) throw new Error('VersorMT requires unpadded inputs.');
        const model =
            /** @type {import('../models/versormt/modeling_versormt.js').VersorMTForConditionalGeneration} */ (
                this.model
            );
        // Empty passages skip generate(), but their options must still be valid.
        model._prepareTranslationOptions(generation);
        const languages = new Tensor('int64', BigInt64Array.from(indices, BigInt), [2]);
        const results = [];
        try {
            for (const text of Array.isArray(texts) ? texts : [texts]) {
                let ids = this.tokenizer.encode(text, { add_special_tokens: false });
                if (ids.length > config.max_length) {
                    if (!truncation) throw new Error(`VersorMT source exceeds ${config.max_length} tokens.`);
                    ids = ids.slice(0, config.max_length);
                }
                let translation_text = '';
                if (ids.length) {
                    const input_ids = new Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]);
                    let output;
                    try {
                        output = await model.generate({ ...generation, input_ids, languages });
                        [translation_text] = this.tokenizer.batch_decode(output, {
                            skip_special_tokens: true,
                            clean_up_tokenization_spaces: false,
                        });
                    } finally {
                        output?.dispose();
                        input_ids.dispose();
                    }
                }
                results.push({ translation_text });
            }
        } finally {
            languages.dispose();
        }
        return results;
    }
}
