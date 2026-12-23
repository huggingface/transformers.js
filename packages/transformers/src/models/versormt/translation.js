import { Tensor } from '../../utils/tensor.js';

/**
 * @param {import('./modeling_versormt.js').VersorMTConfig} config
 * @param {import('./modeling_versormt.js').VersorMTGenerationOptions} options
 */
export function prepareTranslationOptions(config, options) {
    const { num_beams = 1, num_return_sequences = 1, do_sample, ...generation } = options;
    const { max_new_tokens, max_length, no_repeat_ngram_size, ...other } = generation;
    if (num_beams !== 1 || num_return_sequences !== 1 || do_sample || Object.keys(other).length) {
        throw new Error('VersorMT supports only greedy decoding with length and n-gram options.');
    }
    const limit = max_new_tokens ?? max_length ?? config.max_length;
    const ngramSize = no_repeat_ngram_size ?? config.decoding.no_repeat_ngram;
    const length = max_new_tokens == null ? limit : limit + 1; // Include BOS.
    if (!Number.isSafeInteger(limit) || length < 1) throw new Error('Invalid VersorMT generation length.');
    if (!Number.isSafeInteger(ngramSize) || ngramSize < 0) throw new Error('Invalid VersorMT no_repeat_ngram_size.');
    return { length: Math.min(config.max_length, length), ngramSize };
}

export async function translateVersorMT(model, tokenizer, texts, options) {
    const { config } = model;
    const { src_lang, tgt_lang, truncation = true, padding = false, ...generation } = options;
    const indices = [src_lang, tgt_lang].map((lang) => config.languages.indexOf(lang));
    if (indices.includes(-1) || src_lang === tgt_lang) {
        throw new Error(`VersorMT requires distinct src_lang and tgt_lang from: ${config.languages.join(', ')}.`);
    }
    if (padding) throw new Error('VersorMT requires unpadded inputs.');
    // Empty passages skip generate(), but their options must still be valid.
    prepareTranslationOptions(config, generation);
    const languages = new Tensor('int64', indices.map(BigInt), [2]);
    const results = [];
    try {
        for (const text of Array.isArray(texts) ? texts : [texts]) {
            const { input_ids: ids } = tokenizer(text, {
                add_special_tokens: false,
                padding: false,
                truncation,
                max_length: config.max_length,
                return_tensor: false,
            });
            if (ids.length > config.max_length) throw new Error(`VersorMT source exceeds ${config.max_length} tokens.`);
            if (!ids.length) {
                results.push({ translation_text: '' });
                continue;
            }
            const input_ids = new Tensor('int64', ids.map(BigInt), [1, ids.length]);
            let output;
            try {
                output = await model.generate({ ...generation, input_ids, languages });
                const [translation_text] = tokenizer.batch_decode(output, {
                    skip_special_tokens: true,
                    clean_up_tokenization_spaces: false,
                });
                results.push({ translation_text });
            } finally {
                output?.dispose();
                input_ids.dispose();
            }
        }
    } finally {
        languages.dispose();
    }
    return results;
}
