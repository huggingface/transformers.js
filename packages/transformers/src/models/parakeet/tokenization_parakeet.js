import { PreTrainedTokenizer } from '../../tokenization_utils.js';

export class ParakeetTokenizer extends PreTrainedTokenizer {
    /**
     * Decodes CTC predictions: groups repeated tokens, then removes the blank token (which is the pad token).
     * @type {PreTrainedTokenizer['decode_single']}
     */
    decode_single(token_ids, decode_args) {
        const ids = token_ids.map(Number).filter((id, i, arr) => id !== arr[i - 1] && id !== this.pad_token_id);

        // All tokens are blank (e.g., silence)
        if (ids.length === 0) return '';

        return super.decode_single(ids, decode_args);
    }
}
