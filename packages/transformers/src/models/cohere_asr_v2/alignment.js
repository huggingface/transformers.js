// Keep just the classes used by this transcript. Normalization matters when a
// multi-chunk window is extended with free frames (all log probabilities zero).
function compactFrames(logits, classes) {
    const [, count, vocab] = logits.dims;
    const data = logits.to('float32').data;
    const frames = [];
    for (let t = 0; t < count; ++t) {
        const row = data.subarray(t * vocab, (t + 1) * vocab);
        const max = row.reduce((a, b) => Math.max(a, b), -Infinity);
        let sum = 0;
        for (const x of row) sum += Math.exp(x - max);
        const normalizer = max + Math.log(sum);
        frames.push(Float32Array.from(classes, (id) => row[id] - normalizer));
    }
    return frames;
}

function minFrames(labels) {
    return labels.length + labels.filter((id, i) => id === labels[i - 1]).length;
}

// Viterbi over alternating blank/label states. A skip of two states is
// legal only between different labels; store the chosen step for backtracking.
function alignFrames(frames, labels, blank, freeFrames = 0) {
    const states = 2 * labels.length + 1;
    const count = frames.length + freeFrames;
    const steps = new Uint8Array(count * states);
    let previous = new Float32Array(states).fill(-Infinity);
    let current = new Float32Array(states);
    previous[0] = 0;
    for (let t = 0; t < count; ++t) {
        for (let s = 0; s < states; ++s) {
            const id = s % 2 ? labels[s >> 1] : blank;
            let step = 0;
            if (s && previous[s - 1] > previous[s]) step = 1;
            if (s > 1 && id !== blank && id !== labels[(s >> 1) - 1] && previous[s - 2] > previous[s - step]) step = 2;
            current[s] = previous[s - step] + (frames[t]?.[id] ?? 0);
            steps[t * states + s] = step;
        }
        [previous, current] = [current, previous];
    }
    let s = previous[states - 1] > previous[states - 2] ? states - 1 : states - 2;
    const path = new Int32Array(count);
    for (let t = count - 1; t >= 0; --t) {
        path[t] = s % 2 ? labels[s >> 1] : blank;
        s -= steps[t * states + s];
    }
    return path;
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
        const last = Math.min(cut + 2, chunks.length);
        const frames = chunks.slice(first, last).flat();
        const targets = labels.slice(spans.length, last === chunks.length ? undefined : spans.length + frames.length);
        const required = minFrames(targets);
        const free = last < chunks.length || frames.length < required ? required : 0;
        const path = alignFrames(frames, targets, blank, free);
        const end = chunks.slice(first, cut).reduce((sum, chunk) => sum + chunk.length, 0);
        if (cut < chunks.length && (path[end - 1] !== blank || path[end] !== blank)) continue;
        for (const [s, e] of spansFromPath(path, end, blank)) spans.push([offset + s, offset + e]);
        offset += end;
        first = cut;
    }
    return spans;
}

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
    let position = previousLow + previous.indexOf(Math.max(...previous));
    const result = [];
    for (let i = back.length - 1; i >= 0; --i) {
        result[i] = position;
        position = back[i].parents[position - back[i].low];
    }
    return result;
}

/**
 * @typedef {{ chunks: {text: string, timestamp: [number, number]}[], unaligned?: {text: string, index: number}[], error?: string }} WordAlignment
 */

/** @returns {WordAlignment} */
export function timeWords(words, rows, blank, config, secondsPerFrame, refineBoundaries) {
    const labels = words.flatMap((word) => word.labels);
    const timedWords = [];
    if (!labels.length) return { chunks: [] };
    const classes = [...new Set([blank, ...labels])];
    const indices = new Map(classes.map((id, i) => [id, i]));
    const frames = rows.map((row) => compactFrames(row.word_timestamp_logits, classes));
    const spans = alignChunks(
        frames,
        labels.map((id) => indices.get(id)),
        0,
    );
    const starts = [];
    const ends = [];
    let length = 0;
    const stride = config.subsampling_factor;
    for (const [i, row] of rows.entries()) {
        const end = length + row.word_boundary_logits.dims[1];
        for (let t = 0; t < frames[i].length; ++t) {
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
            const data = row.word_boundary_logits.to('float32').data;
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
    return { chunks, ...(unaligned.length && { unaligned }), ...(errors.length && { error: errors.join(' ') }) };
}
