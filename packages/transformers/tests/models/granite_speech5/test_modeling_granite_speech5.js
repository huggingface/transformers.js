import { AutoProcessor, GraniteSpeech5ForCTC, Tensor } from "../../../src/transformers.js";

import { load_cached_audio } from "../../asset_cache.js";
import { MAX_MODEL_DISPOSE_TIME, MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  describe("GraniteSpeech5ForCTC", () => {
    const model_id = "raidwaleed/tiny-random-GraniteSpeech5ForCTC";

    /** @type {GraniteSpeech5ForCTC} */
    let model;
    let processor;
    beforeAll(async () => {
      model = await GraniteSpeech5ForCTC.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      processor = await AutoProcessor.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "batch_size=1",
      async () => {
        const audio = await load_cached_audio("mlk");
        const { logits } = await model(await processor(audio));

        expect(logits.dims).toEqual([1, 162, 1024]);
        expect(logits.mean().item()).toBeCloseTo(0.002872077, 4);
        expect(logits.data[0]).toBeCloseTo(-0.05877879, 4);
        expect(logits.data.at(-1)).toBeCloseTo(-0.017666407, 4);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "batch_size>1",
      async () => {
        const audio = await load_cached_audio("mlk");
        const long = await processor(audio);
        const short = await processor(audio.slice(0, 16000));

        // Right-pad the short input to the length of the long one
        const input_features = new Tensor("float32", new Float32Array(2 * 650 * 320), [2, 650, 320]);
        input_features.data.set(long.input_features.data);
        input_features.data.set(short.input_features.data, 650 * 320);
        const attention_mask = new Tensor("int64", new BigInt64Array(2 * 650).fill(1n, 0, 650 + 50), [2, 650]);

        const { logits } = await model({ input_features, attention_mask });

        expect(logits.dims).toEqual([2, 162, 1024]);
        expect(logits[0].mean().item()).toBeCloseTo(0.002872077, 4);

        const short_logits = logits[1].slice([0, 12]); // 12 = floor(50 / 4) valid frames
        expect(short_logits.mean().item()).toBeCloseTo(0.002955587, 4);
        expect(short_logits.data[0]).toBeCloseTo(-0.0588581, 4);
        expect(short_logits.data.at(-1)).toBeCloseTo(0.0023567905, 4);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
