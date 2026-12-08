import { CohereAsrProcessor } from '../cohere_asr/processing_cohere_asr.js';
import { getModelJSON } from '../../utils/hub.js';
import { PreTrainedTokenizer } from '../../tokenization_utils.js';
import { Tensor } from '../../utils/tensor.js';
import { timeWords } from './alignment.js';

function usesNoSpaces(text, language) {
    if (language != null) return language === 'ja' || language === 'zh';
    const letters = text.match(/\p{L}/gu) ?? [];
    const cjk = letters.filter((c) =>
        /[\p{Script_Extensions=Han}\p{Script_Extensions=Hiragana}\p{Script_Extensions=Katakana}]/u.test(c),
    );
    return 2 * cjk.length > letters.length;
}

// Unicode case folding (Python's `str.casefold`) for every character of the
// alignment vocabulary: the round trip expands "ß" to "ss", and "ς" is the
// only lowercase form that survives it.
function caseFold(text) {
    return text.toLowerCase().toUpperCase().toLowerCase().replaceAll('ς', 'σ');
}

export class CohereAsrV2Processor extends CohereAsrProcessor {
    /** @private @type {() => Promise<PreTrainedTokenizer>} */
    loadAlignmentTokenizer;

    /** @private @type {Promise<PreTrainedTokenizer>} */
    alignmentTokenizer;

    /**
     * @param {string} path Model ID or local directory.
     * @param {import('../../processing_utils.js').PretrainedProcessorOptions} [options] Options shared by both tokenizers.
     */
    static async from_pretrained(path, options = {}) {
        const processor = /** @type {CohereAsrV2Processor} */ (await super.from_pretrained(path, options));
        processor.loadAlignmentTokenizer = async () => {
            const [json, config] = await Promise.all(
                ['tokenizer.json', 'tokenizer_config.json'].map((file) =>
                    getModelJSON(path, `alignment_tokenizer/${file}`, true, options),
                ),
            );
            return new PreTrainedTokenizer(json, config);
        };
        return processor;
    }

    /**
     * @param {string|null} [language] Source language, or null to auto-detect.
     * @param {'verbatim'|'clean'} [transcript_mode] Defaults to the mode in the processor config.
     */
    get_decoder_prompt_ids(language = null, transcript_mode = null) {
        const { prompt_template, prompt_slots } = this.config;
        const values = { language, transcript_mode };
        /** @type {string[]} */
        const tokens = prompt_template.map((token) =>
            token.replace(/\{(\w+)\}/g, (_, name) => {
                const slot = prompt_slots[name];
                const value = values[name] ?? slot.default;
                if (value == null && slot.auto) return slot.auto;
                if (!slot.values.includes(value)) throw new Error(`Unsupported ${name}: ${value}`);
                return value;
            }),
        );
        return this.tokenizer.convert_tokens_to_ids(tokens);
    }

    async _call(audio, { language = null, transcript_mode = null } = {}) {
        const prompt = this.get_decoder_prompt_ids(language, transcript_mode);
        return {
            ...(await this.feature_extractor(audio)),
            decoder_input_ids: new Tensor('int64', BigInt64Array.from(prompt, BigInt), [1, prompt.length]),
        };
    }

    static join_chunks(texts, language = null) {
        const separator = usesNoSpaces(texts.join(''), language) ? '' : ' ';
        return texts
            .map((text) => text.trim())
            .filter(Boolean)
            .join(separator);
    }

    /** Time a transcript using the raw timing heads from one or more encoder calls. */
    async align_word_timestamps(text, rows, language = null, refineBoundaries = true) {
        this.alignmentTokenizer ??= this.loadAlignmentTokenizer().catch((error) => {
            this.alignmentTokenizer = null;
            throw error;
        });
        const tokenizer = await this.alignmentTokenizer;
        const blank = tokenizer.convert_tokens_to_ids('▁');
        const backend = this.tokenizer._tokenizer;
        const normalized = backend.normalizer?.normalize(text) ?? text;
        const pieces = usesNoSpaces(text, language)
            ? this.tokenizer.tokenize(text)
            : normalized.split(/[▁ ]+/u).filter(Boolean);
        const words = pieces
            .map((piece) => backend.decoder.decode([piece]))
            .map((text) => ({
                text,
                labels: tokenizer
                    .encode(caseFold(text.normalize('NFKC')), { add_special_tokens: false })
                    .filter((id) => id !== blank),
            }));
        const { hop_length, sampling_rate } = this.feature_extractor.config;
        return timeWords(words, rows, blank, this.config, hop_length / sampling_rate, refineBoundaries);
    }

    /**
     * Force-align supplied text to a mono waveform without running the decoder.
     * @param {import('./modeling_cohere_asr_v2.js').CohereAsrV2ForConditionalGeneration} model The matching speech model.
     * @param {Float32Array|Float64Array} audio Waveform at the feature extractor's sampling rate.
     * @param {string} text Reference transcript.
     * @param {{language?: string|null, refine_boundaries?: boolean}} [options] Set `refine_boundaries` to false for coarse CTC timings.
     * @returns {Promise<import('./alignment.js').WordAlignment>} Word times in seconds and any alignment errors.
     */
    async align(model, audio, text, { language = null, refine_boundaries = true } = {}) {
        const rows = [];
        try {
            const extractor =
                /** @type {import('../cohere_asr/feature_extraction_cohere_asr.js').CohereAsrFeatureExtractor} */ (
                    this.feature_extractor
                );
            for (const chunk of extractor.split_audio(audio)) {
                if (chunk.length < this.feature_extractor.config.hop_length) continue;
                const inputs = await this.feature_extractor(chunk);
                const { word_timestamp_logits, word_boundary_logits, ...cross } = await model.encode(inputs, true);
                rows.push({ word_timestamp_logits, word_boundary_logits });
                for (const tensor of Object.values(cross)) tensor.dispose();
            }
            return await this.align_word_timestamps(text, rows, language, refine_boundaries);
        } finally {
            for (const row of rows) for (const tensor of Object.values(row)) tensor.dispose();
        }
    }
}
