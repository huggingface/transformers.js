import { AutoTokenizer } from "../../src/models/auto/tokenization_auto.js";
import { decodeCtc } from "../../src/utils/ctc.js";
import { init, MAX_TOKENIZER_LOAD_TIME } from "../init.js";

init();

describe("decodeCtc", () => {
  describe("Xenova/wav2vec2-base-960h", () => {
    /** @type {import("../../src/tokenization_utils.js").PreTrainedTokenizer} */
    let tokenizer;

    beforeAll(async () => {
      tokenizer = await AutoTokenizer.from_pretrained("Xenova/wav2vec2-base-960h");
    }, MAX_TOKENIZER_LOAD_TIME);

    it("keeps a repeated letter when a blank separates the copies", () => {
      // F E L <pad> L O W. skip_special_tokens would drop pad before CTC grouping.
      const ids = [20, 5, 15, 0, 15, 8, 18];
      expect(decodeCtc(tokenizer, ids, { skip_special_tokens: true })).toBe("FELLOW");
    });

    it("returns an empty string when every frame is blank", () => {
      expect(decodeCtc(tokenizer, [0, 0, 0], { skip_special_tokens: true })).toBe("");
    });

    it("keeps the word boundary in A | <pad> | B", () => {
      // Python Wav2Vec2CTCTokenizer with skip_special_tokens=False returns "A  B".
      expect(decodeCtc(tokenizer, [7, 4, 0, 4, 24], { skip_special_tokens: true })).toBe("A  B");
    });

    it("drops a nonblank special token after CTC grouping", () => {
      // Pad stays until the CTC decoder groups; <unk> is removed from the decoded string.
      expect(decodeCtc(tokenizer, [20, 5, 3, 15, 15, 8, 18], { skip_special_tokens: true })).toBe("FELOW");
    });

    it("keeps a nonblank special token when skip_special_tokens is false", () => {
      expect(decodeCtc(tokenizer, [20, 5, 3, 15, 15, 8, 18], { skip_special_tokens: false })).toBe("FE<unk>LOW");
    });
  });

  describe("onnx-community/parakeet-ctc-0.6b-ONNX", () => {
    /** @type {import("../../src/tokenization_utils.js").PreTrainedTokenizer} */
    let tokenizer;

    beforeAll(async () => {
      tokenizer = await AutoTokenizer.from_pretrained("onnx-community/parakeet-ctc-0.6b-ONNX");
    }, MAX_TOKENIZER_LOAD_TIME);

    it("keeps the word boundary in ▁the <pad> ▁the", () => {
      expect(decodeCtc(tokenizer, [5, 1024, 5], { skip_special_tokens: true })).toBe("the the");
    });

    it("merges consecutive frames of the same token", () => {
      expect(decodeCtc(tokenizer, [5, 5, 5], { skip_special_tokens: true })).toBe("the");
    });

    it("returns an empty string when every frame is blank", () => {
      expect(decodeCtc(tokenizer, [1024, 1024, 1024], { skip_special_tokens: true })).toBe("");
    });

    it("drops a nonblank special token after grouping on the Metaspace path", () => {
      expect(decodeCtc(tokenizer, [5, 0, 5], { skip_special_tokens: true })).toBe("the the");
    });
  });
});
