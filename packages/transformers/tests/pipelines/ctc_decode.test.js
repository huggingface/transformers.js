import { decodeCtc } from '../../src/utils/ctc.js';

const BLANK = 0;

/** Tokenizer stand-in: merges consecutive identical ids and turns 4 into a space. */
const tokenizer = {
    pad_token_id: BLANK,
    decode(ids) {
        const merged = [];
        for (const id of ids) {
            if (merged.length === 0 || merged[merged.length - 1] !== id) {
                merged.push(id);
            }
        }
        return merged.map((id) => (id === 4 ? ' ' : String.fromCharCode(64 + id))).join('');
    },
};

describe('decodeCtc', () => {
    it('keeps a repeated letter when a blank separates the copies', () => {
        // F E L blank L O W. Dropping the blank first lets the tokenizer merge the two Ls.
        const ids = [6, 5, 12, BLANK, 12, 15, 23];
        expect(decodeCtc(tokenizer, ids)).toBe('FELLOW');
    });

    it('returns an empty string when every frame is blank', () => {
        expect(decodeCtc(tokenizer, [BLANK, BLANK, BLANK])).toBe('');
    });

    it('keeps a word delimiter as a space', () => {
        expect(decodeCtc(tokenizer, [8, 9, 4, 20, 8, 5, 18, 5])).toBe('HI THERE');
    });
});
