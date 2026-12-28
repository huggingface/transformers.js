import { CohereAsrProcessor } from '../cohere_asr/processing_cohere_asr.js';
import { PreTrainedTokenizer } from '../../tokenization_utils.js';
import { getModelJSON } from '../../utils/hub.js';
import { round } from '../../utils/maths.js';
import { Tensor } from '../../utils/tensor.js';

const WORD_START_TOKEN = '▁';

/**
 * Whether words are written without spaces: Chinese and Japanese or, if the language
 * is unknown, text whose letters are mostly Chinese characters or kana.
 * @param {string} text
 * @param {string|null} language
 */
function has_no_spaces(text, language) {
    if (language !== null) return language === 'ja' || language === 'zh';
    const letters = text.match(/\p{L}/gu) ?? [];
    const cj_letters = text.match(/(?=\p{L})[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}]/gu) ?? [];
    return 2 * cj_letters.length > letters.length;
}

/**
 * Find the most likely CTC alignment of `labels`, like `torchaudio.functional.forced_align`.
 * @param {Tensor} log_probs Log-probabilities of shape `[1, num_frames, vocab_size]`.
 * @param {number[]} labels The labels to align.
 * @param {number} blank_id The CTC blank.
 * @param {number} repeats How many times to repeat each frame.
 * @returns {[number, number][]} The start (inclusive) and end (exclusive) frame of each label.
 */
function forced_align(log_probs, labels, blank_id, repeats) {
    const [, num_frames, vocab_size] = log_probs.dims;
    const data = log_probs.to('float32').data;
    const length = num_frames * repeats;

    // Odd states are the labels, even states are the (optional) blanks around them.
    const num_states = 2 * labels.length + 1;
    const scores = new Float32Array(num_states).fill(-Infinity);
    scores[0] = 0;
    const steps = new Uint8Array(length * num_states);
    for (let t = 0; t < length; ++t) {
        const offset = Math.floor(t / repeats) * vocab_size;
        // Go backwards, since each state depends on the previous frame's scores of the states before it.
        for (let s = num_states - 1; s >= 0; --s) {
            const is_label = s % 2 === 1;
            const id = is_label ? labels[s >> 1] : blank_id;
            let step = s > 0 && scores[s - 1] > scores[s] ? 1 : 0;
            // The blank between two labels can be skipped, unless they are the same.
            if (is_label && s > 1 && id !== labels[(s >> 1) - 1] && scores[s - 2] > scores[s - step]) {
                step = 2;
            }
            scores[s] = scores[s - step] + data[offset + id];
            steps[t * num_states + s] = step;
        }
    }

    /** @type {[number, number][]} */
    const spans = labels.map(() => [0, 0]);
    let state = scores[num_states - 1] > scores[num_states - 2] ? num_states - 1 : num_states - 2;
    for (let t = length - 1; t >= 0; --t) {
        if (state % 2 === 1) {
            const span = spans[state >> 1];
            span[0] = t;
            span[1] ||= t + 1;
        }
        state -= steps[t * num_states + state];
    }
    return spans;
}

/**
 * Place the start and end of every word where the word boundary head scores them highest, keeping
 * the words in order, at least `min_duration` frames long, and within `window` frames of their anchors.
 * @param {Tensor} logits Word-start and word-end logits of shape `[1, num_frames, 2]`.
 * @param {number[]} anchors Alternating word starts and ends, from the CTC alignment.
 * @param {{ window: number, penalty: number, min_duration: number }} options
 * @returns {number[]|null} The new starts and ends, or `null` if they cannot satisfy the constraints.
 */
function place_word_boundaries(logits, anchors, { window, penalty, min_duration }) {
    const num_frames = logits.dims[1];
    const data = logits.to('float32').data;

    // For each boundary, the best score (and its position) among the positions from `low` up to each position.
    /** @type {{ low: number, scores: number[], positions: number[] }[]} */
    const best = [];
    /** Index of the last position that boundary `i` can have if the next one is at `position`. */
    const last_index = (i, position) => {
        const { low, scores } = best[i];
        const gap = i % 2 === 0 ? min_duration : 0; // starts are followed by the end of the same word
        return Math.min(position - gap - low, scores.length - 1);
    };

    for (const [i, anchor] of anchors.entries()) {
        const low = Math.max(0, Math.floor(anchor - window));
        const high = Math.min(num_frames, Math.ceil(anchor + window));
        const scores = [];
        const positions = [];
        for (let position = low; position <= high; ++position) {
            // The last word can end after the last frame, which then gives its score.
            const x = data[2 * Math.min(position, num_frames - 1) + (i % 2)];
            const log_sigmoid = Math.min(x, 0) - Math.log1p(Math.exp(-Math.abs(x)));
            const previous = i === 0 ? 0 : (best[i - 1].scores[last_index(i - 1, position)] ?? -Infinity);
            const score = previous + log_sigmoid - penalty * Math.abs(position - anchor);

            const is_best = scores.length === 0 || score >= scores.at(-1);
            scores.push(is_best ? score : scores.at(-1));
            positions.push(is_best ? position : positions.at(-1));
        }
        if (!(scores.at(-1) > -Infinity)) return null;
        best.push({ low, scores, positions });
    }

    const boundaries = [];
    let position = Infinity;
    for (let i = anchors.length - 1; i >= 0; --i) {
        position = best[i].positions[last_index(i, position)];
        boundaries.unshift(position);
    }
    return boundaries;
}

/**
 * @typedef {Object} WordTimestamps
 * @property {{ text: string, timestamp: [number, number] }[]} chunks Each word with its start and end in seconds.
 * Words without a CTC label, such as punctuation, are left out.
 * @property {string|null} alignment_error Why there are no `chunks`, or why they only have the CTC head's 80 ms resolution.
 */

export class CohereAsrV2Processor extends CohereAsrProcessor {
    /** @type {typeof CohereAsrProcessor.from_pretrained} */
    static async from_pretrained(pretrained_model_name_or_path, options = {}) {
        const [processor, tokenizerJSON, tokenizerConfig] = await Promise.all([
            super.from_pretrained(pretrained_model_name_or_path, options),
            getModelJSON(pretrained_model_name_or_path, 'alignment_tokenizer/tokenizer.json', true, options),
            getModelJSON(pretrained_model_name_or_path, 'alignment_tokenizer/tokenizer_config.json', true, options),
        ]);
        processor.components.alignment_tokenizer = new PreTrainedTokenizer(tokenizerJSON, tokenizerConfig);
        return processor;
    }

    /**
     * The tokenizer of the word timestamp (CTC) head.
     * @returns {PreTrainedTokenizer}
     */
    get alignment_tokenizer() {
        return /** @type {PreTrainedTokenizer} */ (this.components.alignment_tokenizer);
    }

    /**
     * Build the decoder prompt.
     * @param {string|null} [language=null] Language code, or `null` to let the model detect the language.
     * @param {'verbatim'|'clean'|null} [transcript_mode=null] Whether to keep (`'verbatim'`, the default)
     * or remove (`'clean'`) disfluencies such as fillers and repetitions.
     * @returns {number[]} Token IDs for the decoder prompt.
     */
    get_decoder_prompt_ids(language = null, transcript_mode = null) {
        const { prompt_template, prompt_slots } = this.config;
        const options = { language, transcript_mode };
        const tokens = prompt_template.map((token) =>
            token.replace(/\{(\w+)\}/, (_, name) => {
                const slot = prompt_slots[name];
                const value = options[name] ?? slot.default;
                if (value === null) return slot.auto;
                if (!slot.values.includes(value)) {
                    throw new Error(`Unsupported ${name}: "${value}". Expected one of: ${slot.values.join(', ')}.`);
                }
                return value;
            }),
        );
        return /** @type {number[]} */ (this.tokenizer.convert_tokens_to_ids(tokens));
    }

    /**
     * Join chunk texts back together, using the appropriate separator for the language.
     * @param {string[]} texts Decoded texts, one per chunk.
     * @param {string|null} [language=null] Language code, or `null` to infer the separator from the text.
     * @returns {string} The joined text.
     */
    static join_chunks(texts, language = null) {
        return texts
            .map((text) => text.trim())
            .filter(Boolean)
            .join(has_no_spaces(texts.join(''), language) ? '' : ' ');
    }

    /**
     * Prepare the inputs to transcribe audio of up to `max_audio_clip_s` seconds.
     * @param {Float32Array|Float64Array} audio The audio waveform.
     * @param {{ language?: string|null, transcript_mode?: 'verbatim'|'clean'|null }} [options] See `get_decoder_prompt_ids`.
     * @returns {Promise<{ input_features: Tensor, decoder_input_ids: Tensor }>}
     */
    async _call(audio, { language = null, transcript_mode = null } = {}) {
        const { input_features, attention_mask } = await super._call(audio);
        const prompt = this.get_decoder_prompt_ids(language, transcript_mode);
        return {
            // The model has no attention mask, so remove the padding.
            input_features: input_features.slice(null, [0, Number(attention_mask.sum().item())]),
            decoder_input_ids: new Tensor('int64', prompt, [1, prompt.length]),
        };
    }

    /**
     * Split text into the words to time or, for languages written without spaces, into tokens.
     * @param {string} text
     * @param {string|null} language
     * @returns {string[]}
     * @private
     */
    _split_words(text, language) {
        const { normalizer, decoder } = this.tokenizer._tokenizer;
        if (!has_no_spaces(text, language)) {
            const normalized = normalizer?.(text) ?? text.replaceAll(' ', WORD_START_TOKEN);
            return normalized.split(WORD_START_TOKEN);
        }

        const words = [];
        let pending = [];
        for (const token of this.tokenizer.tokenize(text)) {
            pending.push(token);
            const word = decoder(pending);
            // Characters outside the vocabulary are several byte tokens, which only decode together.
            if (word.endsWith('\uFFFD')) continue;
            words.push(word);
            pending = [];
        }
        return words;
    }

    /**
     * Time each word of a transcript by aligning it with the outputs of the model's alignment heads.
     * @param {string} text The transcript, either generated or given.
     * @param {import('./modeling_cohere_asr_v2.js').CohereAsrV2AlignmentLogits} alignment_logits
     * Returned by `model.generate` with `return_alignment_logits: true`.
     * @param {string|null} [language=null] Language code. Chinese and Japanese are timed token by token.
     * @returns {WordTimestamps}
     */
    align_word_timestamps(text, { word_timestamp_logits, word_boundary_logits }, language = null) {
        const blank_id = this.alignment_tokenizer.convert_tokens_to_ids(WORD_START_TOKEN);
        const words = this._split_words(text, language)
            .map((text) => ({
                text,
                labels: this.alignment_tokenizer
                    .encode(text, { add_special_tokens: false })
                    .filter((id) => id !== blank_id),
            }))
            .filter(({ labels }) => labels.length > 0);
        const labels = words.flatMap(({ labels }) => labels);
        if (labels.length === 0) return { chunks: [], alignment_error: null };

        // Each label needs a frame, plus one between repeated labels. For faster speech, split each frame in two.
        const num_frames = word_timestamp_logits.dims[1];
        const min_frames = labels.length + labels.filter((id, i) => id === labels[i - 1]).length;
        const split = num_frames >= min_frames ? 1 : 2;
        if (num_frames * split < min_frames) {
            return { chunks: [], alignment_error: `The audio is too short for ${labels.length} CTC labels.` };
        }

        // Each word spans from its first label's start to its last label's end, in spectrogram frames.
        const frame_size = this.config.subsampling_factor / split;
        const spans = forced_align(word_timestamp_logits, labels, blank_id, split);
        let index = 0;
        const anchors = words.flatMap(({ labels }) => {
            const start = spans[index][0];
            index += labels.length;
            return [start * frame_size, spans[index - 1][1] * frame_size];
        });

        const boundaries = place_word_boundaries(word_boundary_logits, anchors, {
            window: this.config.word_boundary_window_frames,
            penalty: this.config.word_boundary_penalty,
            min_duration: this.config.word_boundary_min_duration_frames,
        });

        const { hop_length, sampling_rate } = this.feature_extractor.config;
        const num_spectrogram_frames = word_boundary_logits.dims[1];
        const to_seconds = (frame) => round((Math.min(frame, num_spectrogram_frames) * hop_length) / sampling_rate, 2);
        const positions = boundaries ?? anchors;
        return {
            chunks: words.map(({ text }, i) => ({
                text,
                timestamp: [to_seconds(positions[2 * i]), to_seconds(positions[2 * i + 1])],
            })),
            alignment_error: boundaries ? null : 'The words are too close together to refine their boundaries.',
        };
    }
}
