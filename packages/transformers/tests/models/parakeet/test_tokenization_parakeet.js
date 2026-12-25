import { AutoTokenizer, ParakeetTokenizer } from "../../../src/transformers.js";
import { MAX_TEST_EXECUTION_TIME, MAX_TOKENIZER_LOAD_TIME } from "../../init.js";

export const TOKENIZER_CLASS = ParakeetTokenizer;
export const TEST_CONFIG = {};

export const CUSTOM_TESTS = () => {
  describe("CTC decoding", () => {
    /** @type {ParakeetTokenizer} */
    let tokenizer;
    beforeAll(async () => {
      tokenizer = await AutoTokenizer.from_pretrained("ibm-granite/granite-speech-5.0-470m-turboctc");
    }, MAX_TOKENIZER_LOAD_TIME);

    // Token 0 is the blank (pad) token, 13418 is "▁H", 3502 is "ello", and 1 is "<|nospeech|>"
    it.each([
      ["groups repeated tokens", [0, 13418, 13418, 0, 3502, 3502, 3502, 0, 0], {}, "Hello"],
      ["keeps repeated tokens separated by a blank", [13418, 0, 13418], {}, "H H"],
      ["keeps other special tokens", [0, 1, 1, 13418, 13418, 0], {}, "<|nospeech|> H"],
      ["skips other special tokens", [0, 1, 1, 13418, 13418, 0], { skip_special_tokens: true }, "H"],
      ["only blank tokens", [0, 0, 0], {}, ""],
      ["bigint tokens", [0n, 13418n, 13418n, 0n, 3502n], {}, "Hello"],
    ])(
      "%s",
      (_, ids, options, expected) => {
        expect(tokenizer.decode(ids, options)).toBe(expected);
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });
};
