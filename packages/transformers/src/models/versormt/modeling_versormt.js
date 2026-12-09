import { PreTrainedModel } from '../modeling_utils.js';
import { sessionRun } from '../session.js';
import { NoRepeatNGramLogitsProcessor } from '../../generation/logits_process.js';
import { Tensor } from '../../utils/tensor.js';
import { max } from '../../utils/maths.js';

/**
 * @typedef {{languages: string[], max_length: number, decoder_layers: number, heads: number,
 * d_model: number, special_tokens: {bos: number, eos: number, unk: number},
 * decoding: {no_repeat_ngram: number}} & import('../../configs.js').PretrainedConfig} VersorMTConfig
 * @typedef {{max_new_tokens?: number, max_length?: number, no_repeat_ngram_size?: number,
 * num_beams?: number, num_return_sequences?: number, do_sample?: boolean}} VersorMTGenerationOptions
 */

function integerOption(name, value, minimum) {
    if (!Number.isSafeInteger(value) || value < minimum) {
        throw new Error(`VersorMT requires ${name} to be an integer >= ${minimum}.`);
    }
    return value;
}

/** Greedy translation with a language-conditioned encoder and a single stacked decoder cache. */
export class VersorMTForConditionalGeneration extends PreTrainedModel {
    /**
     * VersorMT exposes translation through `generate`, not a single forward pass.
     * @param {object} _inputs Model inputs.
     * @returns {Promise<never>}
     */
    async forward(_inputs) {
        throw new Error('VersorMT does not support a standalone forward pass. Use generate({ input_ids, languages }).');
    }

    /**
     * @param {{input_ids: Tensor, languages: Tensor} & VersorMTGenerationOptions} options
     * One unpadded source sequence and its source/target language indices.
     * @returns {Promise<Tensor>} Generated IDs, beginning with BOS.
     */
    async generate({ input_ids, languages, ...options }) {
        return this._generateTranslation(input_ids, languages, this._prepareTranslationOptions(options));
    }

    /** @param {VersorMTGenerationOptions} options */
    _prepareTranslationOptions({
        max_new_tokens,
        max_length,
        no_repeat_ngram_size,
        num_beams = 1,
        num_return_sequences = 1,
        do_sample = false,
        ...other
    }) {
        if (num_beams !== 1 || num_return_sequences !== 1 || do_sample) {
            throw new Error(
                'VersorMT supports greedy decoding only (num_beams=1, num_return_sequences=1, do_sample=false).',
            );
        }
        if (Object.keys(other).length) {
            throw new Error(`Unsupported VersorMT generation options: ${Object.keys(other).join(', ')}`);
        }
        const config = /** @type {VersorMTConfig} */ (this.config);
        const length = Math.min(
            config.max_length,
            max_new_tokens == null
                ? integerOption('max_length', max_length ?? config.max_length, 1)
                : 1 + integerOption('max_new_tokens', max_new_tokens, 0),
        );
        const n = integerOption('no_repeat_ngram_size', no_repeat_ngram_size ?? config.decoding.no_repeat_ngram, 0);
        return { length, processor: n ? new NoRepeatNGramLogitsProcessor(n) : null };
    }

    /**
     * @param {Tensor} input_ids Unpadded source IDs.
     * @param {Tensor} languages Source and target indices.
     * @param {{length: number, processor: NoRepeatNGramLogitsProcessor|null}} options Validated decoding options.
     */
    async _generateTranslation(input_ids, languages, { length, processor }) {
        const {
            max_length: capacity,
            decoder_layers,
            heads,
            d_model,
            special_tokens,
            languages: supportedLanguages,
        } = /** @type {VersorMTConfig} */ (this.config);
        if (
            input_ids?.type !== 'int64' ||
            input_ids.dims.length !== 2 ||
            input_ids.dims[0] !== 1 ||
            input_ids.dims[1] < 1 ||
            input_ids.dims[1] > capacity
        ) {
            throw new Error(`VersorMT requires input_ids of shape [1, 1…${capacity}].`);
        }
        if (
            languages?.type !== 'int64' ||
            languages.dims.length !== 1 ||
            languages.dims[0] !== 2 ||
            languages.data[0] === languages.data[1] ||
            Array.from(languages.data, Number).some((i) => i < 0 || i >= supportedLanguages.length)
        ) {
            throw new Error('VersorMT requires two distinct language indices.');
        }
        const { encoder, decoder } = this.sessions;
        if (encoder.config.dtype !== decoder.config.dtype) {
            throw new Error('VersorMT encoder and decoder must use the same dtype.');
        }
        const cacheType = encoder.config.dtype === 'q4f16' ? 'float16' : 'float32';
        for (const { name, type } of [...decoder.inputMetadata, ...decoder.outputMetadata]) {
            if (['memory', 'past', 'present'].includes(name) && type !== cacheType) {
                throw new Error(`VersorMT decoder ${name} must be ${cacheType}, got ${type}.`);
            }
        }
        const history = [BigInt(special_tokens.bos)];
        if (length === 1) return new Tensor('int64', BigInt64Array.from(history), [1, 1]);
        const { memory } = await sessionRun(encoder, { input_ids, languages });
        let past;
        const token = new Tensor('int64', BigInt64Array.from(history), [1, 1]);
        try {
            if (memory.type !== cacheType) {
                throw new Error(`Unexpected VersorMT memory type: ${memory.type}`);
            }
            past = new Tensor(memory.type, memory.type === 'float16' ? new Uint16Array(0) : new Float32Array(0), [
                2 * decoder_layers,
                1,
                heads,
                0,
                d_model / heads,
            ]);
            while (history.length < length) {
                const { logits, present } = await sessionRun(decoder, { token, memory, past });
                past.dispose();
                past = present;
                let scores;
                try {
                    scores = logits.to('float32');
                    scores.data[special_tokens.unk] = -Infinity;
                    for (const id of processor?.calcBannedNgramTokens(history) ?? []) scores.data[id] = -Infinity;
                    const [score, next] = max(scores.data);
                    if (score === -Infinity) throw new Error('No valid VersorMT continuation.');
                    history.push(BigInt(next));
                    if (next === special_tokens.eos) break;
                    token.data[0] = BigInt(next);
                } finally {
                    if (scores !== logits) scores?.dispose();
                    logits.dispose();
                }
            }
        } finally {
            past?.dispose();
            token.dispose();
            memory.dispose();
        }
        return new Tensor('int64', BigInt64Array.from(history), [1, history.length]);
    }
}
