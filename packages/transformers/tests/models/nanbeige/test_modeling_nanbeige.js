import { jest } from "@jest/globals";
import { AutoModel, AutoModelForCausalLM, PretrainedConfig, Tensor } from "../../../src/transformers.js";
import { getCacheNames } from "../../../src/configs.js";
import { addPastKeyValues, getPastKeyValues, MODEL_TYPES } from "../../../src/models/modeling_utils.js";
import { resolve_model_type } from "../../../src/utils/model_registry/resolve_model_type.js";

export default () => {
  describe("Nanbeige", () => {
    const base_config = {
      model_type: "nanbeige",
      architectures: ["NanbeigeForCausalLM"],
      num_hidden_layers: 2,
      hidden_size: 16,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      head_dim: 4,
    };

    it("normalizes config and expands KV cache names across loops", async () => {
      const raw = { ...base_config, num_loops: 3, loop_loss_weights: [] };
      const config = new PretrainedConfig(raw);
      expect(config.normalized_config).toMatchObject({
        num_layers: 2,
        num_heads: 2,
        num_attention_heads: 4,
        dim_kv: 4,
        hidden_size: 16,
      });

      const expectedPast = Array.from({ length: 6 }, (_, i) => [`past_key_values.${i}.key`, `past_key_values.${i}.value`]).flat();
      const expectedPresent = Array.from({ length: 6 }, (_, i) => [`present.${i}.key`, `present.${i}.value`]).flat();
      expect([...getCacheNames(config)]).toEqual(expectedPast);
      expect([...getCacheNames(raw)]).toEqual(expectedPast);
      expect([...getCacheNames(config, { prefix: "present" })]).toEqual(expectedPresent);

      // Should match an equivalent unrolled Llama config with num_hidden_layers * num_loops layers
      const llamaConfig = new PretrainedConfig({ ...base_config, model_type: "llama", num_hidden_layers: 6 });
      expect([...getCacheNames(config)]).toEqual([...getCacheNames(llamaConfig)]);
      expect([...getCacheNames(config, { prefix: "present" })]).toEqual([...getCacheNames(llamaConfig, { prefix: "present" })]);

      const inputMetadata = expectedPast.map((name) => ({ name, type: "float16", shape: ["batch_size", 2, "past_sequence_length", 4] }));
      const feeds = { attention_mask: { dims: [2, 3] } };
      const cache = addPastKeyValues({ config, sessions: { model: { inputMetadata } } }, feeds, null);
      expect(Object.keys(cache)).toEqual(expectedPast);
      expect(feeds["past_key_values.0.key"].dims).toEqual([2, 2, 0, 4]);
      expect(feeds["past_key_values.5.value"].dims).toEqual([2, 2, 0, 4]);
      expect(feeds["past_key_values.5.value"].type).toBe("float16");
      expect(cache.get_seq_length()).toBe(0);

      // Round-trip present.* outputs into DynamicCache and reuse on the next decode step
      const decoderOutputs = Object.fromEntries(expectedPresent.map((name) => [name, new Tensor("float16", new Uint16Array(2 * 2 * 3 * 4), [2, 2, 3, 4])]));
      const updated = getPastKeyValues(decoderOutputs, cache);
      expect(updated).toBe(cache);
      expect(cache.get_seq_length()).toBe(3);

      const nextFeeds = { attention_mask: { dims: [2, 4] } };
      addPastKeyValues({ config, sessions: { model: { inputMetadata } } }, nextFeeds, cache);
      expect(nextFeeds["past_key_values.5.value"].dims).toEqual([2, 2, 3, 4]);
      await cache.dispose();

      // Verify normalized_config.num_heads resolves symbolic "batch_size x num_heads" cache dims
      const symbolicMetadata = expectedPast.map((name) => ({ name, type: "float16", shape: ["batch_size x num_heads", "past_sequence_length", 4] }));
      const symbolicFeeds = { attention_mask: { dims: [2, 3] } };
      const symbolicCache = addPastKeyValues({ config, sessions: { model: { inputMetadata: symbolicMetadata } } }, symbolicFeeds, null);
      expect(symbolicFeeds["past_key_values.5.value"].dims).toEqual([4, 0, 4]);
      await symbolicCache.dispose();
    });

    it("handles default, invalid, and loop_loss_weights loop counts", () => {
      const twoLayers = ["past_key_values.0.key", "past_key_values.0.value", "past_key_values.1.key", "past_key_values.1.value"];
      const fourLayers = [...twoLayers, "past_key_values.2.key", "past_key_values.2.value", "past_key_values.3.key", "past_key_values.3.value"];

      for (const extra of [{}, { num_loops: 0 }, { num_loops: -2 }, { num_loops: null }, { num_loops: Number.NaN }, { num_loops: Number.POSITIVE_INFINITY }, { num_loops: 1.5 }, { loop_loss_weights: "0.5" }]) {
        expect([...getCacheNames(new PretrainedConfig({ ...base_config, ...extra }))]).toEqual(twoLayers);
      }

      const withWeights = new PretrainedConfig({ ...base_config, num_loops: 1, loop_loss_weights: [0.5] });
      expect([...getCacheNames(withWeights)]).toEqual(fourLayers);
    });

    it("registers nanbeige as a decoder-only Llama-compatible model", () => {
      const baseMapping = AutoModel.MODEL_CLASS_MAPPINGS.find((m) => m.has("nanbeige"));
      expect(baseMapping?.get("nanbeige")).toBe("LlamaModel");
      expect(AutoModelForCausalLM.supports("nanbeige")).toBe(true);
      expect(AutoModelForCausalLM.MODEL_CLASS_MAPPINGS[0].get("nanbeige")).toBe("LlamaForCausalLM");

      const warnSpy = jest.spyOn(console, "warn").mockImplementation(() => {});
      try {
        expect(resolve_model_type(new PretrainedConfig(base_config))).toBe(MODEL_TYPES.DecoderOnly);
        expect(resolve_model_type(new PretrainedConfig({ ...base_config, architectures: undefined }))).toBe(MODEL_TYPES.DecoderOnly);
        expect(warnSpy).not.toHaveBeenCalled();
      } finally {
        warnSpy.mockRestore();
      }
    });
  });
};
