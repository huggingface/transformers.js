/**
 * Collapse consecutive CTC repeats. Blanks stay in the sequence so a blank
 * between two copies of the same id still keeps those copies apart.
 * @param {Array<number|bigint>} ids Argmax token ids, one per frame.
 * @returns {Array<number|bigint>} Ids with consecutive repeats removed.
 */
function collapseCtcRepeats(ids) {
    const collapsed = [];
    for (const id of ids) {
        if (collapsed.length === 0 || collapsed[collapsed.length - 1] != id) {
            collapsed.push(id);
        }
    }
    return collapsed;
}

/**
 * Whether this tokenizer's decoder already performs CTC grouping and blank removal.
 * Wav2Vec2-style CTC decoders must see the blank; Metaspace CTC tokenizers do not.
 * @param {{ _tokenizerJSON?: { decoder?: { type?: string } | null } }} tokenizer
 * @returns {boolean}
 */
function tokenizerHasCtcDecoder(tokenizer) {
    return tokenizer._tokenizerJSON?.decoder?.type === 'CTC';
}

/**
 * Remove non-pad special token strings after CTC decoding. Pad is already gone,
 * and stripping it earlier would merge letters that a blank kept apart.
 * @param {{ pad_token?: string|null, all_special_tokens?: string[] }} tokenizer
 * @param {string} text
 * @returns {string}
 */
function stripNonPadSpecialTokens(tokenizer, text) {
    const pad = tokenizer.pad_token;
    for (const token of tokenizer.all_special_tokens ?? []) {
        if (token && token !== pad) {
            text = text.split(token).join('');
        }
    }
    return text;
}

/**
 * Greedy CTC decode for one utterance.
 *
 * Consecutive repeats are grouped while blanks are still present, then the
 * remaining ids are decoded once. Tokenizers with a CTC decoder keep the blank
 * through that decode so the decoder can group before dropping pad. Other CTC
 * tokenizers drop the blank after grouping and decode the rest in a single call
 * so word pieces such as `▁the` keep their boundaries.
 *
 * `skip_special_tokens` is left off for CTC-decoder tokenizers: that flag would
 * strip pad before grouping and merge letters such as the two Ls in `FELLOW`.
 * Other special tokens are removed from the decoded string afterwards.
 *
 * @param {{
 *   pad_token?: string|null,
 *   pad_token_id?: number|bigint|null,
 *   all_special_tokens?: string[],
 *   decode: (ids: *, args?: object) => string,
 *   _tokenizerJSON?: { decoder?: { type?: string } | null },
 * }} tokenizer
 * @param {Array<number|bigint>} ids Argmax token ids, one per frame.
 * @param {{ skip_special_tokens?: boolean } & object} [decode_args] Arguments forwarded to `tokenizer.decode`.
 * @returns {string} Decoded text. All-blank input returns an empty string.
 */
export function decodeCtc(tokenizer, ids, decode_args = {}) {
    if (ids.length === 0) {
        return '';
    }

    const collapsed = collapseCtcRepeats(ids);

    if (tokenizerHasCtcDecoder(tokenizer)) {
        const text = tokenizer.decode(collapsed, { ...decode_args, skip_special_tokens: false });
        return decode_args.skip_special_tokens ? stripNonPadSpecialTokens(tokenizer, text) : text;
    }

    const blankId = tokenizer.pad_token_id;
    const kept = blankId == null ? collapsed : collapsed.filter((id) => id != blankId);
    if (kept.length === 0) {
        return '';
    }
    return tokenizer.decode(kept, decode_args);
}
