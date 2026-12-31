/*
 * Test the encoder-side `attention_mask` default assignment in `encoder_forward`
 * (fix for https://github.com/huggingface/transformers.js/issues/1667).
 *
 * Pure unit tests: `sessionRun` is mocked, so no model is loaded and no network
 * call is made. When the encoder session expects an `attention_mask` input and
 * none was passed (e.g. a user following the old documentation example passes
 * only `input_ids` to `.generate()`), a default all-ones mask is assigned; when
 * neither `input_ids` nor `attention_mask` is present, the error matches the
 * existing paired-missing-input error style.
 */

import { jest } from "@jest/globals";

jest.unstable_mockModule("../../src/models/session.js", () => ({
  constructSessions: () => ({}),
  sessionRun: async (session, feeds) => feeds,
}));

// Import AFTER the mock registration so the mocked module is used everywhere.
const { encoder_forward } = await import("../../src/models/modeling_utils.js");
const { Tensor } = await import("../../src/utils/tensor.js");

const make_input_ids = () => new Tensor("int64", BigInt64Array.from([101n, 1045n, 2293n, 19081n, 999n, 102n]), [1, 6]);

describe("encoder_forward attention_mask default", () => {
  test("assigns an all-ones attention_mask when the session expects it and none was passed", async () => {
    const session = { inputNames: ["input_ids", "attention_mask"] };
    const self = { sessions: { model: session } };
    const input_ids = make_input_ids();

    const feeds = await encoder_forward(self, { input_ids });

    expect(feeds.attention_mask).toBeDefined();
    expect(feeds.attention_mask.dims).toEqual([1, 6]);
    expect(Array.from(feeds.attention_mask.data)).toEqual(Array.from({ length: 6 }, () => 1n));
    expect(feeds.input_ids).toBe(input_ids);
  });

  test("preserves an explicitly-passed attention_mask", async () => {
    const session = { inputNames: ["input_ids", "attention_mask"] };
    const self = { sessions: { model: session } };
    const input_ids = make_input_ids();
    const attention_mask = new Tensor("int64", BigInt64Array.from([1n, 1n, 0n, 0n, 0n, 0n]), [1, 6]);

    const feeds = await encoder_forward(self, { input_ids, attention_mask });

    expect(feeds.attention_mask).toBe(attention_mask);
  });

  test("throws the paired-missing error when neither input_ids nor attention_mask is present", async () => {
    const session = { inputNames: ["input_ids", "attention_mask"] };
    const self = { sessions: { model: session } };

    await expect(encoder_forward(self, {})).rejects.toThrow("Both `input_ids` and `attention_mask` are missing in the model inputs.");
  });

  test("leaves feeds untouched when the session does not expect an attention_mask", async () => {
    const session = { inputNames: ["input_ids"] };
    const self = { sessions: { model: session } };
    const input_ids = make_input_ids();

    const feeds = await encoder_forward(self, { input_ids });

    expect(feeds.attention_mask).toBeUndefined();
    expect(feeds.input_ids).toBe(input_ids);
  });
});
