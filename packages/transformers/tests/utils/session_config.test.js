import { MODEL_TYPES, MODEL_SESSION_CONFIG, getSessionsConfig } from "../../src/models/session_config.js";
import { getCacheNames } from "../../src/configs.js";

describe("MODEL_SESSION_CONFIG", () => {
  it("keeps VersorMT and Gradium sessions distinct", () => {
    expect(getSessionsConfig(MODEL_TYPES.GradiumPhononTTS, {}).sessions).toEqual({ model: "model", mimi_decoder: "mimi_decoder" });
    const { sessions, cache_sessions } = getSessionsConfig(MODEL_TYPES.VersorMT, {});
    expect(sessions).toEqual({ encoder: "encoder", decoder: "decoder" });
    expect(cache_sessions).toEqual({ encoder: true, decoder: true });
  });

  it.each([["encoder", [], ["memory"]], ["decoder", ["past"], ["present"]]])("resolves VersorMT %s cache names", (session_name, inputs, outputs) => {
    const config = { model_type: "versormt" };
    expect(getCacheNames(config, { session_name })).toEqual(new Set(inputs));
    expect(getCacheNames(config, { session_name, prefix: "present" })).toEqual(new Set(outputs));
  });

  it("should pin the KV cache of the ImageAudioTextToText decoder (regression: missing cache_sessions)", () => {
    const { cache_sessions } = getSessionsConfig(MODEL_TYPES.ImageAudioTextToText, {});
    expect(cache_sessions?.decoder_model_merged).toBe(true);
  });

  it("should declare cache_sessions for every generating model type", () => {
    // Every model type that loads a generation config runs an autoregressive decode loop,
    // so at least one of its sessions must have its KV-cache outputs marked as cacheable
    // (used on WebGPU to keep `present.*` outputs on-GPU via preferredOutputLocation).
    const missing = [];
    for (const [name, type] of Object.entries(MODEL_TYPES)) {
      const typeConfig = MODEL_SESSION_CONFIG[type];
      if (!typeConfig?.optional_configs?.generation_config) continue;
      const hasCacheSession = Object.values(typeConfig.cache_sessions ?? {}).some(Boolean);
      if (!hasCacheSession) missing.push(name);
    }
    expect(missing).toEqual([]);
  });
});
