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

/** @param {number[]} labels */
function min_ctc_frames(labels) {
    // Each label needs a frame, plus a blank between adjacent repeats.
    return labels.length + labels.filter((id, i) => id === labels[i - 1]).length;
}

/**
 * Find the most likely CTC alignment of `labels`, like `torchaudio.functional.forced_align`.
 * @param {Float32Array} data Log-probabilities in frame order.
 * @param {number} vocab_size Number of classes per frame.
 * @param {number[]} labels The labels to align.
 * @param {number} blank_id The CTC blank.
 * @param {number} repeats How many times to repeat each frame.
 * @returns {[number, number][]} The start (inclusive) and end (exclusive) frame of each label.
 */
function forced_align(data, vocab_size, labels, blank_id, repeats) {
    const length = (data.length / vocab_size) * repeats;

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
 * Speech missing from the transcript can attract the first or last labels of a word.
 * Try the whole word on each side of a gap too wide for boundary refinement to bridge.
 * @param {Float32Array} data
 * @param {number} vocab_size
 * @param {number[]} labels
 * @param {number} blank_id
 * @param {[number, number][]} spans
 * @param {number} window Refinement radius in CTC frames.
 * @returns {[number, number]|null} New anchors, or null if the evidence is ambiguous.
 */
function realign_word(data, vocab_size, labels, blank_id, spans, window) {
    let gap = 0;
    for (let i = 1; i < spans.length; ++i) {
        if (spans[i][0] - spans[i - 1][1] > 2 * window) {
            if (gap) return null;
            gap = i;
        }
    }
    if (!gap) return null;

    const left = spans[gap - 1][1] + Math.floor(window);
    const right = spans[gap][0] - Math.floor(window);
    const required = min_ctc_frames(labels);
    const candidates = [];
    for (const [low, high] of [
        [spans[0][0], left],
        [right, spans.at(-1)[1]],
    ]) {
        if (high - low < required) return null;
        const frames = data.subarray(low * vocab_size, high * vocab_size);
        const path = forced_align(frames, vocab_size, labels, blank_id, 1);
        let score = 0;
        let supported = 0;
        for (const [i, [start, end]] of path.entries()) {
            if (start === end || (i && start - path[i - 1][1] > 2 * window)) return null;
            // Score against blank on the same frames so a longer window has no advantage.
            let beats_blank = false;
            for (let t = start; t < end; ++t) {
                const offset = t * vocab_size;
                const gain = frames[offset + labels[i]] - frames[offset + blank_id];
                score += gain;
                if (gain > 0) beats_blank = true;
            }
            if (beats_blank) ++supported;
        }
        if (!Number.isFinite(score)) return null;
        candidates.push({ start: low + path[0][0], end: low + path.at(-1)[1], score, supported });
    }

    const [early, late] = candidates;
    if (late.start - early.end <= 2 * window || early.score === late.score) return null;
    const [best, other] = early.score > late.score ? [early, late] : [late, early];
    // A real pause can split a name or number. If both paths beat blank, require support for every label.
    if (best.supported <= other.supported || (other.score > 0 && best.supported < labels.length)) return null;
    return [best.start, best.end];
}

/**
 * Place the start and end of every word where the word boundary head scores them highest, keeping
 * the words in order, at least `min_duration` frames long, and within `window` frames of their anchors.
 * @param {Float32Array} data Interleaved word-start and word-end logits.
 * @param {number[]} anchors Alternating word starts and ends, from the CTC alignment.
 * @param {{ window: number, penalty: number, min_duration: number }} options
 * @param {number} [start] Earliest allowed boundary.
 * @param {number} [end] Latest allowed boundary.
 * @returns {number[]|null} The new starts and ends, or `null` if they cannot satisfy the constraints.
 */
function place_word_boundaries(data, anchors, { window, penalty, min_duration }, start = 0, end = data.length / 2) {
    const num_frames = data.length / 2;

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
        const low = Math.max(start, Math.floor(anchor - window));
        const high = Math.min(end, Math.ceil(anchor + window));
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

        // For faster speech, split each frame in two.
        const [, num_frames, vocab_size] = word_timestamp_logits.dims;
        const min_frames = min_ctc_frames(labels);
        const split = num_frames >= min_frames ? 1 : 2;
        if (num_frames * split < min_frames) {
            return { chunks: [], alignment_error: `The audio is too short for ${labels.length} CTC labels.` };
        }

        // Convert the CTC label spans to word boundaries in spectrogram frames.
        const frame_size = this.config.subsampling_factor / split;
        const window = this.config.word_boundary_window_frames;
        const ctc_window = window / frame_size;
        const data = /** @type {Float32Array} */ (word_timestamp_logits.to('float32').data);
        const spans = forced_align(data, vocab_size, labels, blank_id, split);
        const boundary_data = /** @type {Float32Array} */ (word_boundary_logits.to('float32').data);
        const num_spectrogram_frames = word_boundary_logits.dims[1];
        const boundary_peak = (anchor, channel) => {
            const low = Math.max(0, Math.floor(anchor - window));
            const high = Math.min(num_spectrogram_frames - 1, Math.ceil(anchor + window));
            let score = -Infinity;
            for (let i = low; i <= high; ++i) score = Math.max(score, boundary_data[2 * i + channel]);
            return score;
        };
        const corrections = [];
        let label_index = 0;
        const anchors = words.flatMap(({ labels }, i) => {
            const first = label_index;
            label_index += labels.length;
            const start = spans[first][0];
            const end = spans[label_index - 1][1];
            if (split === 1 && window > 0 && labels.length > 1 && end - start > labels.length + 2 * ctc_window) {
                const word_spans = spans.slice(first, label_index);
                const times = realign_word(data, vocab_size, labels, blank_id, word_spans, ctc_window);
                if (times) corrections.push({ index: 2 * i, times: times.map((t) => t * frame_size) });
            }
            return [start * frame_size, end * frame_size];
        });

        const options = {
            window,
            penalty: this.config.word_boundary_penalty,
            min_duration: this.config.word_boundary_min_duration_frames,
        };
        const boundaries = place_word_boundaries(boundary_data, anchors, options);
        if (boundaries) {
            // Refine corrections separately so a neighbor can't expand into the gap.
            for (const { index: i, times } of corrections) {
                const supported = times.every((t, channel) => {
                    const original = anchors[i + channel];
                    return t === original || boundary_peak(t, channel) >= boundary_peak(original, channel);
                });
                if (!supported) continue;
                const refined = place_word_boundaries(boundary_data, times, options, boundaries[i], boundaries[i + 1]);
                if (refined) [boundaries[i], boundaries[i + 1]] = refined;
            }
        }

        const { hop_length, sampling_rate } = this.feature_extractor.config;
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
