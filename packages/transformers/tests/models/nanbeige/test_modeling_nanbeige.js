import { AutoModelForCausalLM, PretrainedConfig } from "../../../src/transformers.js";
import { getCacheNames } from "../../../src/configs.js";
import { addPastKeyValues } from "../../../src/models/modeling_utils.js";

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

    it("normalizes config and expands KV cache across loops", () => {
      const config = new PretrainedConfig({ ...base_config, num_loops: 3 });
      expect(config.normalized_config).toMatchObject({ num_layers: 2, num_heads: 2, dim_kv: 4, hidden_size: 16 });

      const expectedPast = Array.from({ length: 6 }, (_, i) => [`past_key_values.${i}.key`, `past_key_values.${i}.value`]).flat();
      const expectedPresent = Array.from({ length: 6 }, (_, i) => [`present.${i}.key`, `present.${i}.value`]).flat();
      expect([...getCacheNames(config)]).toEqual(expectedPast);
      expect([...getCacheNames(config, { prefix: "present" })]).toEqual(expectedPresent);

      const inputMetadata = expectedPast.map((name) => ({ name, type: "float16", shape: ["batch_size", 2, "past_sequence_length", 4] }));
      const feeds = { attention_mask: { dims: [2, 3] } };
      const cache = addPastKeyValues({ config, sessions: { model: { inputMetadata } } }, feeds, null);
      expect(feeds["past_key_values.0.key"].dims).toEqual([2, 2, 0, 4]);
      expect(feeds["past_key_values.5.value"].dims).toEqual([2, 2, 0, 4]);
      expect(feeds["past_key_values.5.value"].type).toBe("float16");
      cache.dispose();

      expect([...getCacheNames(new PretrainedConfig(base_config))]).toEqual(["past_key_values.0.key", "past_key_values.0.value", "past_key_values.1.key", "past_key_values.1.value"]);
      expect(AutoModelForCausalLM.supports("nanbeige")).toBe(true);
    });
  });
};
