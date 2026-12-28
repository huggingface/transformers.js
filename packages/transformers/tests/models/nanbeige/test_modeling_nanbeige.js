import { AutoModelForCausalLM, LlamaTokenizer, PretrainedConfig } from "../../../src/transformers.js";
import { getCacheNames } from "../../../src/configs.js";
import { addPastKeyValues } from "../../../src/models/modeling_utils.js";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  describe("Nanbeige caches", () => {
    const base_config = {
      model_type: "nanbeige",
      num_hidden_layers: 2,
      hidden_size: 16,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      head_dim: 4,
    };

    it.each([
      [{ num_loops: 3 }, 6],
      [{ num_hidden_layers: 1, num_loops: 1, loop_loss_weights: [0.5] }, 2],
      [{ num_loops: 3, loop_loss_weights: [] }, 6],
      [{}, 2],
    ])("normalizes config and initializes KV cache for %j", async (overrides, num_kv_layers) => {
      const config = new PretrainedConfig({ ...base_config, ...overrides });
      expect(config.normalized_config).toMatchObject({ num_layers: config.num_hidden_layers, num_heads: 2, dim_kv: 4, hidden_size: 16 });

      const expectedPast = Array.from({ length: num_kv_layers }, (_, i) => [`past_key_values.${i}.key`, `past_key_values.${i}.value`]).flat();
      const expectedPresent = Array.from({ length: num_kv_layers }, (_, i) => [`present.${i}.key`, `present.${i}.value`]).flat();
      expect([...getCacheNames(config)]).toEqual(expectedPast);
      expect([...getCacheNames(config, { prefix: "present" })]).toEqual(expectedPresent);

      const inputMetadata = expectedPast.map((name) => ({ name, type: "float16", shape: ["batch_size", 2, "past_sequence_length", 4] }));
      const feeds = { attention_mask: { dims: [2, 3] } };
      const cache = addPastKeyValues({ config, sessions: { model: { inputMetadata } } }, feeds, null);
      try {
        expect(feeds["past_key_values.0.key"].dims).toEqual([2, 2, 0, 4]);
        expect(feeds[`past_key_values.${num_kv_layers - 1}.value`].dims).toEqual([2, 2, 0, 4]);
        expect(feeds[`past_key_values.${num_kv_layers - 1}.value`].type).toBe("float16");
      } finally {
        await cache.dispose();
      }
    });
  });

  describe("NanbeigeForCausalLM", () => {
    const model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM";
    let llama_model;
    let model;
    /** @type {LlamaTokenizer} */
    let tokenizer;
    beforeAll(async () => {
      llama_model = await AutoModelForCausalLM.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      model = await AutoModelForCausalLM.from_pretrained(model_id, {
        ...DEFAULT_MODEL_OPTIONS,
        config: {
          ...llama_model.config,
          model_type: "nanbeige",
          num_hidden_layers: 1,
          num_loops: 2,
        },
      });
      tokenizer = await LlamaTokenizer.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "batch_size=1",
      async () => {
        expect(model.config.model_type).toBe("nanbeige");
        const inputs = tokenizer("hello");
        const expected = await llama_model.generate({
          ...inputs,
          max_length: 10,
          do_sample: false,
        });
        const { sequences, past_key_values } = await model.generate({
          ...inputs,
          max_length: 10,
          do_sample: false,
          return_dict_in_generate: true,
        });
        try {
          expect(sequences.tolist()).toEqual(expected.tolist());
          expect(past_key_values.get_seq_length()).toBe(9);
          expect(Object.keys(past_key_values).sort()).toEqual(["past_key_values.0.key", "past_key_values.0.value", "past_key_values.1.key", "past_key_values.1.value"]);
        } finally {
          await past_key_values?.dispose();
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await llama_model?.dispose();
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
