import { VersorMTTokenizer, VersorMTForConditionalGeneration, Tensor } from "../../../src/transformers.js";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  describe("VersorMTForConditionalGeneration", () => {
    const model_id = "onnx-internal-testing/tiny-random-VersorMTForConditionalGeneration";
    const languages = new Tensor("int64", [2n, 7n], [2]); // English to Polish

    /** @type {VersorMTForConditionalGeneration} */
    let model;
    /** @type {VersorMTTokenizer} */
    let tokenizer;
    beforeAll(async () => {
      model = await VersorMTForConditionalGeneration.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      tokenizer = await VersorMTTokenizer.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "batch_size=1",
      async () => {
        const inputs = tokenizer("hello");
        const outputs = await model.generate({ ...inputs, languages });
        expect(outputs.tolist()).toEqual([[1n, 908n, 908n, 908n, 967n, 908n, 908n, 805n, 908n, 908n, 2n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "batch_size>1",
      async () => {
        const inputs = tokenizer(["hello", "hello world"], { padding: true });
        const outputs = await model.generate({ ...inputs, languages });
        expect(outputs.tolist()).toEqual([
          [1n, 908n, 908n, 908n, 967n, 908n, 908n, 805n, 908n, 908n, 2n],
          [1n, 109n, 254n, 254n, 70n, 662n, 254n, 2n, 0n, 0n, 0n],
        ]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "stops at the maximum length of the model",
      async () => {
        const options = { src_lang: "en", tgt_lang: "de", max_new_tokens: 100 };
        const inputs = tokenizer._build_translation_inputs("hello", {}, options);
        const outputs = await model.generate({ ...inputs, ...options });
        expect(outputs.dims).toEqual([1, 32]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
