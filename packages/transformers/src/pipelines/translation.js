/**
 * @module pipelines
 */

import { Text2TextGenerationPipeline } from './text2text-generation.js';
import { translateVersorMT } from '../models/versormt/translation.js';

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
 * **Example:** VersorMT greedy translation between two of `de`, `el`, `en`, `es`, `fr`, `it`, `nl`, `pl`, `pt`, `ro`.
 * `max_new_tokens` overrides `max_length` (512 tokens including BOS). Set `no_repeat_ngram_size` to 0 to disable trigram blocking.
 *
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 * const translate = await pipeline('translation', 'onnx-community/versorMT-EU10-ONNX', { dtype: 'q4f16' });
 * await translate('Where is the train station?', { src_lang: 'en', tgt_lang: 'pl' });
 * // [{ translation_text: 'Gdzie jest stacja kolejowa?' }]
 * await translate.dispose();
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
        return translateVersorMT(this.model, this.tokenizer, texts, options);
    }
}
