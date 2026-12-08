import { CohereAsrProcessor } from '../cohere_asr/processing_cohere_asr.js';
import { getModelJSON } from '../../utils/hub.js';
import { PreTrainedTokenizer } from '../../tokenization_utils.js';
import { Tensor } from '../../utils/tensor.js';
import { ScopedProgressCallback } from '../../utils/core.js';
import { compactRow, timeWords } from './alignment.js';

function usesNoSpaces(text, language) {
    if (language != null) return language === 'ja' || language === 'zh';
    const letters = text.match(/\p{L}/gu) ?? [];
    const cjk = letters.filter((c) =>
        /[\p{Script_Extensions=Han}\p{Script_Extensions=Hiragana}\p{Script_Extensions=Katakana}]/u.test(c),
    );
    return 2 * cjk.length > letters.length;
}

export class CohereAsrV2Processor extends CohereAsrProcessor {
    static optional_files = ['alignment_tokenizer/tokenizer.json', 'alignment_tokenizer/tokenizer_config.json'];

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
        // Lazy loads report to the caller, without retaining startup's model buffers or totals.
        if (options.progress_callback instanceof ScopedProgressCallback) {
            options = { ...options, progress_callback: options.progress_callback.callback };
        }
        processor.loadAlignmentTokenizer = async () => {
            const progress_callback = options.progress_callback
                ? new ScopedProgressCallback(options.progress_callback)
                : undefined;
            const [json, config] = await Promise.all(
                this.optional_files.map((file) => getModelJSON(path, file, true, { ...options, progress_callback })),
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
        const { input_features, attention_mask } = await this.feature_extractor(audio);
        const prompt = this.get_decoder_prompt_ids(language, transcript_mode);
        return {
            // The encoder takes one unpadded clip.
            input_features: input_features.slice(null, [0, Number(attention_mask.sum().item())], null),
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

    async _alignment_targets(text, language) {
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
                labels: tokenizer.encode(text, { add_special_tokens: false }).filter((id) => id !== blank),
            }));
        const labels = words.flatMap((word) => word.labels);
        const classes = [...new Set([blank, ...labels])];
        const indices = new Map(classes.map((id, i) => [id, i]));
        return { words, classes, labels: labels.map((id) => indices.get(id)) };
    }

    /**
     * Time a transcript using unpadded timing outputs in chronological chunk order.
     * @param {string} text Transcript to align.
     * @param {{word_timestamp_logits: Tensor, word_boundary_logits: Tensor}[]} rows One row per chunk,
     * with shapes `[1, encoder_frames, alignment_vocab]` and `[1, spectrogram_frames, 2]`.
     * @param {string|null} [language] Transcript language, or null for automatic handling.
     * @param {boolean} [refineBoundaries] Refine coarse CTC times using boundary scores.
     */
    async align_word_timestamps(text, rows, language = null, refineBoundaries = true) {
        const targets = await this._alignment_targets(text, language);
        return this._time_words(
            targets,
            rows.map((row) => compactRow(row, targets.classes)),
            refineBoundaries,
        );
    }

    _time_words(targets, rows, refineBoundaries) {
        const { hop_length, sampling_rate } = this.feature_extractor.config;
        return timeWords(targets, rows, this.config, hop_length / sampling_rate, refineBoundaries);
    }

    /**
     * Force-align supplied text to a mono waveform without running the decoder.
     * Equivalent to calling `model.get_alignment_logits` and then `processor.align_word_timestamps`
     * with the reference text, attention mask and chunk indices in Transformers Python.
     * @param {import('./modeling_cohere_asr_v2.js').CohereAsrV2ForConditionalGeneration} model The matching speech model.
     * @param {Float32Array|Float64Array} audio Waveform at the feature extractor's sampling rate.
     * @param {string} text Reference transcript.
     * @param {{language?: string|null, refine_boundaries?: boolean}} [options] Set `refine_boundaries` to false for coarse CTC timings.
     * @returns {Promise<import('./alignment.js').WordAlignment>} Word times in seconds and any alignment errors.
     */
    async align(model, audio, text, { language = null, refine_boundaries = true } = {}) {
        const extractor =
            /** @type {import('../cohere_asr/feature_extraction_cohere_asr.js').CohereAsrFeatureExtractor} */ (
                this.feature_extractor
            );
        const targets = await this._alignment_targets(text, language);
        if (!targets.labels.length) return { chunks: [] };
        const rows = [];
        for (const chunk of extractor.split_audio(audio)) {
            if (chunk.length < extractor.config.hop_length) continue;
            const encoded = await model.encode(await this(chunk));
            try {
                rows.push(compactRow(encoded, targets.classes));
            } finally {
                for (const tensor of Object.values(encoded)) tensor.dispose();
            }
        }
        return this._time_words(targets, rows, refine_boundaries);
    }
}
