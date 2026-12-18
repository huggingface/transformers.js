import { CohereAsrProcessor } from '../cohere_asr/processing_cohere_asr.js';
import { getModelJSON } from '../../utils/hub.js';
import { PreTrainedTokenizer } from '../../tokenization_utils.js';
import { Tensor } from '../../utils/tensor.js';
import { DefaultProgressCallback, pick } from '../../utils/core.js';
import { max } from '../../utils/maths.js';

// Compact timing rows always store the CTC blank at column 0.
const BLANK = 0;

function usesNoSpaces(text, language) {
    if (language != null) return language === 'ja' || language === 'zh';
    const letters = text.match(/\p{L}/gu) ?? [];
    const cjk = letters.filter((c) =>
        /[\p{Script_Extensions=Han}\p{Script_Extensions=Hiragana}\p{Script_Extensions=Katakana}]/u.test(c),
    );
    return 2 * cjk.length > letters.length;
}

export class CohereAsrV2Processor extends CohereAsrProcessor {
    /** @private @type {{ path: string, options: import('../../utils/hub.js').PretrainedOptions } | null} */
    _alignment_source = null;

    /** @private @type {Promise<PreTrainedTokenizer> | null} */
    _alignment_promise = null;

    /**
     * The alignment tokenizer used for word-level timestamping, once loaded.
     * @returns {PreTrainedTokenizer|undefined}
     */
    get alignment_tokenizer() {
        return this.components.alignment_tokenizer;
    }

    /**
     * @param {string} pretrained_model_name_or_path Model ID or local directory.
     * @param {import('../../processing_utils.js').PretrainedProcessorOptions} [options] Options shared by both tokenizers.
     */
    static async from_pretrained(pretrained_model_name_or_path, options = {}) {
        const processor = /** @type {CohereAsrV2Processor} */ (
            await super.from_pretrained(pretrained_model_name_or_path, options)
        );
        // Lazy loads report to the caller without retaining startup's model buffers, session options, or totals.
        const progress_callback =
            options.progress_callback instanceof DefaultProgressCallback
                ? options.progress_callback.callback
                : options.progress_callback;
        processor._alignment_source = {
            path: pretrained_model_name_or_path,
            options: {
                ...pick(options, ['cache_dir', 'local_files_only', 'revision', 'env']),
                ...(progress_callback && { progress_callback }),
            },
        };
        return processor;
    }

    /**
     * Resolve `components.alignment_tokenizer`, deferring `alignment_tokenizer/` loads until word timing is requested
     * so plain transcription works without timing assets.
     * @private
     * @returns {Promise<PreTrainedTokenizer>}
     */
    async _get_alignment_tokenizer() {
        if (this.components.alignment_tokenizer) {
            return this.components.alignment_tokenizer;
        }
        if (!this._alignment_source) {
            throw new Error('CohereAsrV2Processor requires an alignment_tokenizer component for word timing.');
        }
        const { path, options } = this._alignment_source;
        this._alignment_promise ??= Promise.all(
            ['tokenizer.json', 'tokenizer_config.json'].map((file) =>
                getModelJSON(path, `alignment_tokenizer/${file}`, true, options),
            ),
        )
            .then(([json, config]) => {
                const tokenizer = new PreTrainedTokenizer(json, config);
                this.components.alignment_tokenizer = tokenizer;
                this._alignment_source = null;
                return tokenizer;
            })
            .finally(() => {
                this._alignment_promise = null;
            });
        return this._alignment_promise;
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

    /**
     * Join chunk texts back together, using the appropriate separator for the language.
     * @param {string[]} texts Decoded texts, one per chunk.
     * @param {string|null} [language=null] Language code, or null to infer from script.
     * @returns {string} The joined text.
     */
    static join_chunks(texts, language = null) {
        const separator = usesNoSpaces(texts.join(''), language) ? '' : ' ';
        return texts
            .map((text) => text.trim())
            .filter(Boolean)
            .join(separator);
    }

    /**
     * Word splitting: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L774-L798
     * @private
     */
    _split_words(text, language) {
        const backend = this.tokenizer._tokenizer;
        const pieces = usesNoSpaces(text, language)
            ? this.tokenizer.tokenize(text)
            : (backend.normalizer?.normalize(text) ?? text).split(/[▁ ]+/u).filter(Boolean);
        return pieces.map((piece) => backend.decoder.decode([piece]));
    }

    /**
     * Alignment targets: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L690-L810
     * @private
     */
    async _alignment_targets(text, language) {
        const alignmentTokenizer = await this._get_alignment_tokenizer();
        const blank = alignmentTokenizer.convert_tokens_to_ids(this.config.word_start_token ?? '▁');
        const words = this._split_words(text, language).map((word) => ({
            text: word,
            labels: alignmentTokenizer.encode(word, { add_special_tokens: false }).filter((id) => id !== blank),
        }));
        const rawLabels = words.flatMap((word) => word.labels);
        const classes = [...new Set([blank, ...rawLabels])];
        const indices = new Map(classes.map((id, i) => [id, i]));
        return { words, classes, labels: rawLabels.map((id) => indices.get(id)) };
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
        if (!targets.labels.length) return { chunks: [] };
        return this._time_words(
            targets,
            rows.map((row) => compactRow(row, targets.classes)),
            refineBoundaries,
        );
    }

    /** @private */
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

// Keep just the classes used by this transcript so full-vocabulary tensors can be freed immediately.
function compactRow({ word_timestamp_logits, word_boundary_logits }, classes) {
    const [, count, vocab] = word_timestamp_logits.dims;
    const data = word_timestamp_logits.to('float32').data;
    const frames = Array.from({ length: count }, (_, t) => Float32Array.from(classes, (id) => data[t * vocab + id]));
    const boundary = Float32Array.from(word_boundary_logits.to('float32').data);
    return { frames, boundary };
}

function minFrames(labels) {
    return labels.length + labels.filter((id, i) => id === labels[i - 1]).length;
}

// Python delegates CTC forced alignment to C++ `torchaudio.functional.forced_align`
// and `merge_tokens`. In JS we run Viterbi over alternating blank/label states
// (skipping two states is legal only between distinct labels) with Hirschberg
// midpoint splitting so step tables stay bounded (<= 8 KiB) on long recordings.
function alignFrames(frames, labels, openEnd = false) {
    const stateLabel = (state) => (state % 2 ? labels[state >> 1] : BLANK);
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
                const id = stateLabel(state);
                let step = 0;
                if (s && previous[s - 1] > previous[s]) step = 1;
                if (s > 1 && id !== BLANK && id !== labels[(state >> 1) - 1] && previous[s - 2] > previous[s - step]) {
                    step = 2;
                }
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
            // Equivalent to Python's trailing zero-cost frames: finish in the highest-scoring reachable state.
            s = 0;
            for (let i = 1; i < states; ++i) if (previous[i] >= previous[s]) s = i;
        } else if (chooseEnd && previous[s - 1] >= previous[s]) {
            // A complete path may end on either the last label or the final blank.
            --s;
        }
        if (steps) {
            for (let t = end - 1; t >= start; --t) {
                path[t] = stateLabel(low + s);
                s -= steps[(t - start) * states + s];
            }
            return;
        }
        const split = low + ancestors[s];
        const score = midpointScores[ancestors[s]];
        // Release score rows before descending into the two sub-rectangles.
        previous = current = midpointScores = ancestors = null;
        trace(start, mid, low, split, initialScore, false);
        trace(mid, end, split, low + s, score, false);
    }
}

function spansFromPath(path, end) {
    const spans = [];
    for (let i = 0; i < end; ) {
        const start = i++;
        while (i < end && path[i] === path[start]) ++i;
        if (path[start] !== BLANK) spans.push([start, i]);
    }
    return spans;
}

// Cross-chunk label alignment: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L612-L672
function alignAcrossChunks(chunks, labels) {
    const spans = [];
    let first = 0;
    let offset = 0;
    // Look ahead two chunks. Commit a cut only between blanks: a label
    // straddling the cut must be aligned again with the following chunk.
    for (let cut = 1; cut <= chunks.length && spans.length < labels.length; ++cut) {
        // Two unsuccessful cuts: solve the remaining suffix once instead of
        // retrying successively larger prefixes. alignFrames bounds its workspace.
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
        const path = alignFrames(frames, targets, last < chunks.length || stop < labels.length);
        const end = chunks.slice(first, cut).reduce((sum, chunk) => sum + chunk.length, 0);
        if (cut < chunks.length && (path[end - 1] !== BLANK || path[end] !== BLANK)) continue;
        for (const [s, e] of spansFromPath(path, end)) spans.push([offset + s, offset + e]);
        offset += end;
        first = cut;
    }
    return spans;
}

// Single-chunk and cross-chunk CTC alignment mapped directly onto spectrogram frames:
// https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L547-L689
function alignLabels(rows, labels, stride) {
    if (!rows.length) return [];
    if (rows.length === 1) {
        const [{ frames: rawFrames, boundary }] = rows;
        const chunkEnd = boundary.length / 2;
        const required = minFrames(labels);
        const split = rawFrames.length < required ? 2 : 1;
        if (rawFrames.length * split < required) return [];
        const frames = split === 2 ? rawFrames.flatMap((frame) => [frame, frame]) : rawFrames;
        const step = stride / split;
        return spansFromPath(alignFrames(frames, labels), frames.length).map(([s, e]) => [
            Math.min(chunkEnd, s * step),
            Math.min(chunkEnd, e * step),
        ]);
    }

    const ctcSpans = alignAcrossChunks(
        rows.map((row) => row.frames),
        labels,
    );
    const starts = [];
    const ends = [];
    let offset = 0;
    for (const row of rows) {
        const chunkEnd = offset + row.boundary.length / 2;
        for (let t = 0; t < row.frames.length; ++t) {
            starts.push(Math.min(chunkEnd, offset + t * stride));
            ends.push(Math.min(chunkEnd, offset + (t + 1) * stride));
        }
        offset = chunkEnd;
    }
    return ctcSpans.map(([s, e]) => [starts[s], ends[e - 1]]);
}

function concatBoundaries(rows) {
    if (rows.length === 1) return rows[0].boundary;
    const merged = new Float32Array(rows.reduce((sum, row) => sum + row.boundary.length, 0));
    let offset = 0;
    for (const { boundary } of rows) {
        merged.set(boundary, offset);
        offset += boundary.length;
    }
    return merged;
}

function logSigmoid(x) {
    return Math.min(x, 0) - Math.log1p(Math.exp(-Math.abs(x)));
}

// Boundary-head refinement: https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L47-L106
// Choose all boundaries jointly: ends must follow starts by at least the
// configured duration, and the following word cannot start before that end.
function refine(anchors, boundary, config) {
    const {
        word_boundary_window_frames: window,
        word_boundary_min_duration_frames: minDuration,
        word_boundary_penalty: penalty,
    } = config;
    const length = boundary.length / 2;
    let previous;
    let previousLow;
    const back = [];
    for (const [i, anchor] of anchors.entries()) {
        const isEnd = i % 2;
        const low = Math.max(0, Math.floor(anchor - window));
        const high = Math.min(length, Math.ceil(anchor + window));
        const scores = new Float64Array(high - low + 1);
        const parents = new Int32Array(scores.length);
        const gap = isEnd ? minDuration : 0;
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
            const logit = boundary[2 * Math.min(p, length - 1) + isEnd];
            scores[p - low] = best + logSigmoid(logit) - penalty * Math.abs(p - anchor);
            parents[p - low] = parent;
        }
        if (scores.every((x) => x === -Infinity)) return null;
        previous = scores;
        previousLow = low;
        back.push({ low, parents });
    }
    let position = previousLow + max(previous)[1];
    const result = new Array(back.length);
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
    if (!labels.length) return { chunks: [] };
    const spans = alignLabels(rows, labels, config.subsampling_factor);

    const timedWords = [];
    const anchors = [];
    const unaligned = [];
    let index = 0;
    for (const { text, labels: wordLabels } of words) {
        if (!wordLabels.length) continue;
        const first = spans[index];
        const last = spans[index + wordLabels.length - 1];
        index += wordLabels.length;
        if (!last) {
            unaligned.push({ text, index: timedWords.length + unaligned.length });
            continue;
        }
        anchors.push(first[0], last[1]);
        timedWords.push(text);
    }

    let positions = anchors;
    const errors = [];
    if (unaligned.length) errors.push(`Could not align ${unaligned.length} words to the audio.`);
    if (refineBoundaries && anchors.length) {
        const refined = refine(anchors, concatBoundaries(rows), config);
        if (refined) positions = refined;
        else errors.push('Infeasible word boundary placement; using CTC times.');
    }

    return {
        chunks: timedWords.map((text, i) => ({
            text,
            timestamp: [positions[2 * i] * secondsPerFrame, positions[2 * i + 1] * secondsPerFrame],
        })),
        ...(unaligned.length && { unaligned_words: unaligned }),
        ...(errors.length && { alignment_error: errors.join(' ') }),
    };
}
