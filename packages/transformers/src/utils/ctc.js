/**
 * Greedy CTC decode. Consecutive repeats are merged, the blank is dropped,
 * and the remaining ids are decoded. The tokenizer itself also merges
 * consecutive identical ids, so a doubled letter that survived the blank
 * is decoded in separate runs.
 * @param {{ pad_token_id?: number|bigint|null, decode: (ids: *, args?: object) => string }} tokenizer
 * @param {Array<number|bigint>} ids Argmax token ids, one per frame.
 * @param {object} [decode_args] Arguments forwarded to `tokenizer.decode`.
 * @returns {string} Decoded text. All-blank input returns an empty string.
 */
export function decodeCtc(tokenizer, ids, decode_args = {}) {
    const collapsed = [];
    for (const id of ids) {
        if (collapsed.length === 0 || collapsed[collapsed.length - 1] != id) {
            collapsed.push(id);
        }
    }
    const blankId = tokenizer.pad_token_id;
    const kept = blankId == null ? collapsed : collapsed.filter((id) => id != blankId);
    if (kept.length === 0) {
        return '';
    }

    let text = '';
    let run = [kept[0]];
    for (let i = 1; i < kept.length; ++i) {
        if (kept[i] == kept[i - 1]) {
            text += tokenizer.decode(run, decode_args);
            run = [kept[i]];
        } else {
            run.push(kept[i]);
        }
    }
    text += tokenizer.decode(run, decode_args);
    return text;
}
