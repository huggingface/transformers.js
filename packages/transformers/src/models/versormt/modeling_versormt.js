import { prepareTranslationOptions } from './translation.js';
import { isONNXProxy } from '../../backends/onnx.js';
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

/** Greedy translation with a language-conditioned encoder and a single stacked decoder cache. */
export class VersorMTForConditionalGeneration extends PreTrainedModel {
    // The session loader pins WebGPU cache outputs only when proxying is disabled.
    #pinnedMemory = this.sessions.encoder.config.device === 'webgpu' && !isONNXProxy();

    async forward() {
        throw new Error('VersorMT does not support a standalone forward pass. Use generate({ input_ids, languages }).');
    }

    /**
     * @param {{input_ids: Tensor, languages: Tensor} & VersorMTGenerationOptions} options
     * One unpadded source sequence and its source/target language indices.
     * @returns {Promise<Tensor>} Generated IDs, beginning with BOS.
     */
    async generate({ input_ids, languages, ...options }) {
        const config = /** @type {VersorMTConfig} */ (this.config);
        const { length, ngramSize } = prepareTranslationOptions(config, options);
        const { max_length, decoder_layers, heads, d_model, special_tokens } = config;
        const dims = input_ids?.dims;
        if (input_ids?.type !== 'int64' || dims.length !== 2 || dims[0] !== 1 || dims[1] < 1 || dims[1] > max_length) {
            throw new Error(`VersorMT requires input_ids of shape [1, 1…${max_length}].`);
        }
        if (
            languages?.type !== 'int64' ||
            languages.dims.length !== 1 ||
            languages.dims[0] !== 2 ||
            languages.data[0] === languages.data[1] ||
            Array.from(languages.data, Number).some((i) => i < 0 || i >= config.languages.length)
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
        if (length === 1) return new Tensor('int64', history, [1, 1]);
        if (this.#pinnedMemory && decoder.config.device !== 'webgpu') {
            throw new Error('VersorMT requires a WebGPU decoder for GPU-pinned encoder memory.');
        }
        // Upstream cache and decoding: https://github.com/software-mansion-labs/versorMT-EU10/blob/eb6c14d96655a7971727e642a0419bd81d57c9ed/versormt/network.py#L62-L128
        // Greedy decoding keeps a single cache and skips upstream beam expansion and reordering.
        const processor = ngramSize ? new NoRepeatNGramLogitsProcessor(ngramSize) : null;
        const { memory } = await sessionRun(encoder, { input_ids, languages });
        let past;
        const token = new Tensor('int64', history, [1, 1]);
        try {
            if (memory.type !== cacheType) {
                throw new Error(`Unexpected VersorMT memory type: ${memory.type}`);
            }
            const empty = cacheType === 'float16' ? new Uint16Array(0) : new Float32Array(0);
            past = new Tensor(cacheType, empty, [2 * decoder_layers, 1, heads, 0, d_model / heads]);
            while (history.length < length) {
                const { logits, present } = await sessionRun(decoder, { token, memory, past });
                past.dispose();
                past = present;
                let scores;
                try {
                    scores = logits.to('float32');
                    scores.data[special_tokens.unk] = -Infinity;
                    processor?.([history], scores);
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
        return new Tensor('int64', history, [1, history.length]);
    }
}
