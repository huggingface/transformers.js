import { CohereAsrProcessor } from '../cohere_asr/processing_cohere_asr.js';
import { getModelJSON } from '../../utils/hub.js';
import { PreTrainedTokenizer } from '../../tokenization_utils.js';
import { Tensor } from '../../utils/tensor.js';
import { DefaultProgressCallback } from '../../utils/core.js';
import { max } from '../../utils/maths.js';

function usesNoSpaces(text, language) {
    if (language != null) return language === 'ja' || language === 'zh';
    const letters = text.match(/\p{L}/gu) ?? [];
    const cjk = letters.filter((c) =>
        /[\p{Script_Extensions=Han}\p{Script_Extensions=Hiragana}\p{Script_Extensions=Katakana}]/u.test(c),
    );
    return 2 * cjk.length > letters.length;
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
        // Lazy loads report to the caller, without retaining startup's model buffers or totals.
        if (options.progress_callback instanceof DefaultProgressCallback) {
            options = { ...options, progress_callback: options.progress_callback.callback };
        }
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

    // Alignment targets: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L674-L706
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
     * @returns {Promise<WordAlignment>} Word times in seconds and any alignment errors.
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

// Keep just the classes used by this transcript.
function compactRow({ word_timestamp_logits, word_boundary_logits }, classes) {
    const [, count, vocab] = word_timestamp_logits.dims;
    const data = word_timestamp_logits.to('float32').data;
    const frames = Array.from({ length: count }, (_, t) => Float32Array.from(classes, (id) => data[t * vocab + id]));
    // Copy boundary scores too: the caller can release all encoder outputs immediately.
    const boundary = Float32Array.from(word_boundary_logits.to('float32').data);
    return { frames, boundary };
}

function minFrames(labels) {
    return labels.length + labels.filter((id, i) => id === labels[i - 1]).length;
}

// Python uses torchaudio forced_align and merge_tokens; the bounded Viterbi traceback here is local.
// Viterbi over alternating blank/label states. A skip of two states is
// legal only between different labels. Small rectangles store the chosen steps.
// For larger ones, propagate the midpoint ancestor instead. Once the end state
// is known, trace the two smaller rectangles through that exact midpoint.
function alignFrames(frames, labels, blank, openEnd = false) {
    const path = new Int32Array(frames.length);
    trace(0, frames.length, 0, 2 * labels.length, 0, true);
    return path;

    function trace(start, end, low, high, initialScore, chooseEnd) {
        const count = end - start;
        const states = high - low + 1;
        const mid = start + Math.floor(count / 2);
        const small = count === 1 || count * states <= 8192;
        const steps = small ? new Uint8Array(count * states) : null;
        let ancestors = small ? null : new Int32Array(states);
        let midpointScores;
        let previous = new Float32Array(states).fill(-Infinity);
        let current = new Float32Array(states);
        previous[0] = initialScore;
        for (let t = start; t < end; ++t) {
            // Descend so predecessor ancestors have not yet been overwritten.
            for (let s = states - 1; s >= 0; --s) {
                const state = low + s;
                const id = state % 2 ? labels[state >> 1] : blank;
                let step = 0;
                if (s && previous[s - 1] > previous[s]) step = 1;
                if (s > 1 && id !== blank && id !== labels[(state >> 1) - 1] && previous[s - 2] > previous[s - step])
                    step = 2;
                current[s] = previous[s - step] + frames[t][id];
                if (steps) steps[(t - start) * states + s] = step;
                else if (t === mid - 1) ancestors[s] = s;
                else if (t >= mid) ancestors[s] = ancestors[s - step];
            }
            [previous, current] = [current, previous];
            if (!steps && t === mid - 1) midpointScores = previous.slice();
        }
        let s = states - 1;
        if (chooseEnd && openEnd) {
            // A suffix of zero-cost frames can finish from any reachable state.
            // Backtrack directly from the best one instead of materializing that suffix.
            s = 0;
            for (let i = 1; i < states; ++i) if (previous[i] >= previous[s]) s = i;
        } else if (chooseEnd && previous[s - 1] >= previous[s]) {
            // A complete path may end on either the last label or the final blank.
            --s;
        }
        if (steps) {
            for (let t = end - 1; t >= start; --t) {
                const state = low + s;
                path[t] = state % 2 ? labels[state >> 1] : blank;
                s -= steps[(t - start) * states + s];
            }
            return;
        }
        const split = low + ancestors[s];
        const score = midpointScores[ancestors[s]];
        // Release score rows before descending. Only the output path and
        // linear state vectors are needed outside the bounded step tables.
        previous = current = midpointScores = ancestors = null;
        trace(start, mid, low, split, initialScore, false);
        trace(mid, end, split, low + s, score, false);
    }
}

function spansFromPath(path, end, blank) {
    const spans = [];
    for (let i = 0; i < end; ) {
        const start = i++;
        while (i < end && path[i] === path[start]) ++i;
        if (path[start] !== blank) spans.push([start, i]);
    }
    return spans;
}

// Single-row and cross-chunk alignment: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L547-L673
function alignChunks(chunks, labels, blank) {
    if (chunks.length === 1) {
        let frames = chunks[0];
        const required = minFrames(labels);
        const split = frames.length < required ? 2 : 1;
        if (frames.length * split < required) return [];
        if (split === 2) frames = frames.flatMap((frame) => [frame, frame]);
        return spansFromPath(alignFrames(frames, labels, blank), frames.length, blank).map(([s, e]) => [
            s / split,
            e / split,
        ]);
    }
    const spans = [];
    let first = 0;
    let offset = 0;
    // Look ahead two chunks. Commit a cut only between blanks: a label
    // straddling the cut must be aligned again with the following chunk.
    for (let cut = 1; cut <= chunks.length && spans.length < labels.length; ++cut) {
        // Two unsuccessful cuts: solve the remaining suffix once instead of
        // retrying successively larger prefixes. trace bounds its workspace.
        if (cut - first > 2) cut = chunks.length;
        const last = Math.min(cut + 2, chunks.length);
        const frames = chunks.slice(first, last).flat();
        // At most one label per real frame, with an extra blank between repeats.
        let stop = spans.length;
        let required = 0;
        while (stop < labels.length) {
            required += stop > spans.length && labels[stop] === labels[stop - 1] ? 2 : 1;
            if (required > frames.length) break;
            ++stop;
        }
        const targets = labels.slice(spans.length, stop);
        const path = alignFrames(frames, targets, blank, last < chunks.length || stop < labels.length);
        const end = chunks.slice(first, cut).reduce((sum, chunk) => sum + chunk.length, 0);
        if (cut < chunks.length && (path[end - 1] !== blank || path[end] !== blank)) continue;
        for (const [s, e] of spansFromPath(path, end, blank)) spans.push([offset + s, offset + e]);
        offset += end;
        first = cut;
    }
    return spans;
}

// Boundary-head refinement: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L47-L106
// Choose all boundaries jointly: ends must follow starts by at least the
// configured duration, and the following word cannot start before that end.
function refine(anchors, boundary, config) {
    const window = config.word_boundary_window_frames;
    const length = boundary.length / 2;
    let previous;
    let previousLow;
    const back = [];
    for (const [i, anchor] of anchors.entries()) {
        const low = Math.max(0, Math.floor(anchor - window));
        const high = Math.min(length, Math.ceil(anchor + window));
        const scores = new Float64Array(high - low + 1);
        const parents = new Int32Array(scores.length);
        const gap = i % 2 ? config.word_boundary_min_duration_frames : 0;
        let best = previous ? -Infinity : 0;
        let parent = -1;
        let candidate = previousLow;
        for (let p = low; p <= high; ++p) {
            while (previous && candidate <= p - gap && candidate < previousLow + previous.length) {
                const score = previous[candidate - previousLow];
                if (score >= best) {
                    best = score;
                    parent = candidate;
                }
                ++candidate;
            }
            const x = boundary[2 * Math.min(p, length - 1) + (i % 2)];
            const logSigmoid = Math.min(x, 0) - Math.log1p(Math.exp(-Math.abs(x)));
            scores[p - low] = best + logSigmoid - config.word_boundary_penalty * Math.abs(p - anchor);
            parents[p - low] = parent;
        }
        if (scores.every((x) => x === -Infinity)) return null;
        previous = scores;
        previousLow = low;
        back.push({ low, parents });
    }
    let position = previousLow + max(previous)[1];
    const result = [];
    for (let i = back.length - 1; i >= 0; --i) {
        result[i] = position;
        position = back[i].parents[position - back[i].low];
    }
    return result;
}

/**
 * @typedef {{ chunks: {text: string, timestamp: [number, number]}[], unaligned_words?: {text: string, index: number}[], alignment_error?: string }} WordAlignment
 */

// Word times and CTC fallback: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L706-L759
/** @returns {WordAlignment} */
function timeWords({ words, labels }, rows, config, secondsPerFrame, refineBoundaries) {
    const timedWords = [];
    if (!labels.length) return { chunks: [] };
    const spans = alignChunks(
        rows.map((row) => row.frames),
        labels,
        0,
    );
    // Spectrogram spans: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L674-L706
    const starts = [];
    const ends = [];
    let length = 0;
    const stride = config.subsampling_factor;
    for (const row of rows) {
        const end = length + row.boundary.length / 2;
        for (let t = 0; t < row.frames.length; ++t) {
            starts.push(length + t * stride);
            ends.push(Math.min(end, length + (t + 1) * stride));
        }
        length = end;
    }
    const anchors = [];
    const unaligned = [];
    let index = 0;
    for (const { text, labels } of words) {
        if (!labels.length) continue;
        const first = spans[index];
        index += labels.length;
        const last = spans[index - 1];
        if (!last) {
            unaligned.push({ text, index: timedWords.length + unaligned.length });
            continue;
        }
        const [s] = first;
        const e = last[1];
        anchors.push(
            Math.min(ends[Math.floor(s)], starts[Math.floor(s)] + (s % 1) * stride),
            Math.min(ends[Math.ceil(e) - 1], starts[Math.ceil(e) - 1] + (e % 1 || 1) * stride),
        );
        timedWords.push(text);
    }
    let positions = anchors;
    const errors = [];
    if (unaligned.length) errors.push(`Could not align ${unaligned.length} words to the audio.`);
    if (refineBoundaries && anchors.length) {
        const boundary = new Float32Array(length * 2);
        let offset = 0;
        for (const row of rows) {
            const data = row.boundary;
            boundary.set(data, offset);
            offset += data.length;
        }
        const refined = refine(anchors, boundary, config);
        if (refined) positions = refined;
        else errors.push('Infeasible word boundary placement; using CTC times.');
    }
    /** @type {WordAlignment['chunks']} */
    const chunks = timedWords.map((text, i) => ({
        text,
        timestamp: [positions[2 * i] * secondsPerFrame, positions[2 * i + 1] * secondsPerFrame],
    }));
    return {
        chunks,
        ...(unaligned.length && { unaligned_words: unaligned }),
        ...(errors.length && { alignment_error: errors.join(' ') }),
    };
}
