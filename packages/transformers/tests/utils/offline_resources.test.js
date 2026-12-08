import { jest } from "@jest/globals";
import { PreTrainedTokenizer } from "../../src/tokenization_utils.js";
import { TextGenerationPipeline } from "../../src/pipelines/text-generation.js";
import { Pipeline, prepareAudios } from "../../src/pipelines/_base.js";
import { Tensor } from "../../src/utils/tensor.js";
import { env } from "../../src/env.js";
import { ModelFileNotFoundError } from "../../src/utils/hub/utils.js";
import { ModelRegistry } from "../../src/utils/model_registry/ModelRegistry.js";
import { AssetLoadingContext } from "../../src/utils/hub/AssetLoadingContext.js";
import { PretrainedConfig } from "../../src/configs.js";
import { pipeline } from "../../src/pipelines.js";
import { SUPPORTED_TASKS } from "../../src/pipelines/index.js";
import { mkdtemp, mkdir, readFile, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

function localTokenizer(response_template, prefix = "<assistant>") {
  const vocab = Object.fromEntries(Array.from({ length: 128 }, (_, i) => [String.fromCharCode(i), i]));
  return new PreTrainedTokenizer(
    {
      model: { type: "BPE", vocab, merges: [] },
      pre_tokenizer: { type: "Split", pattern: { String: "" }, behavior: "Isolated", invert: false },
      decoder: { type: "Fuse" },
      post_processor: null,
      normalizer: null,
      added_tokens: [],
    },
    {
      clean_up_tokenization_spaces: true,
      pad_token: "\u0000",
      chat_template: "{% for message in messages %}{{ message.role }}:{{ message.content }}{% endfor %}" + prefix,
      response_template,
    },
  );
}

const argumentsTemplate = { start_anchor: "<assistant>", fields: { tool_calls: { open: "<tool>", close: "</tool>", content: "json" } } };
const output = '<tool>{"arguments":"hello ."}</tool>';

function pipeFor(tokenizer, suffix) {
  return new TextGenerationPipeline({
    task: "text-generation",
    tokenizer,
    model: {
      _prepare_generation_config: () => ({ eos_token_id: [] }),
      generate: async ({ input_ids }) => {
        const rows = input_ids.tolist().map((row) => [...row, ...tokenizer.encode(suffix).map(BigInt)]);
        return new Tensor("int64", BigInt64Array.from(rows.flat()), [rows.length, rows[0].length]);
      },
    },
  });
}

describe("local parsed decoding", () => {
  it("warns once and discards an invalid configured response template", () => {
    const response_template = { start_anchor: "<assistant>", fields: { content: { open_pattern: "\\p{L}+", content: "text" } } };
    const warn = jest.spyOn(console, "warn").mockImplementation(() => {});
    try {
      const tokenizer = localTokenizer(response_template);
      expect(tokenizer.response_template).toBeNull();
      expect(warn).toHaveBeenCalledTimes(1);
      expect(warn.mock.calls[0].join(" ")).toMatch(/response parsing is disabled.*open_pattern.*bad escape/);
      expect(() => tokenizer.parse_response("hi", { prefix: "<assistant>", response_template })).toThrow("bad escape");
      expect(() => tokenizer.get_response_parser({ prefix: "<assistant>", response_template })).toThrow("bad escape");
    } finally {
      warn.mockRestore();
    }
  });

  it("keeps a valid configured response template unchanged and does not warn", () => {
    const warn = jest.spyOn(console, "warn").mockImplementation(() => {});
    try {
      expect(localTokenizer(argumentsTemplate).response_template).toBe(argumentsTemplate);
      expect(warn).not.toHaveBeenCalled();
    } finally {
      warn.mockRestore();
    }
  });

  it("keeps structured strings lossless for text, IDs, meaningful prefixes and bigint batches", () => {
    const tokenizer = localTokenizer(argumentsTemplate);
    expect(tokenizer.decode(tokenizer.encode("hello ."))).toBe("hello.");
    const expected = { tool_calls: { arguments: "hello ." } };
    expect(tokenizer.parse_response(output, { prefix: "<assistant>" })).toEqual(expected);
    expect(tokenizer.parse_response(tokenizer.encode(output), { prefix: tokenizer.encode("<assistant>") })).toEqual(expected);
    const prefix = '<assistant><tool>{"arguments":"hello .';
    expect(tokenizer.parse_response(tokenizer.encode('"}</tool>'), { prefix: tokenizer.encode(prefix) })).toEqual(expected);
    expect(tokenizer.parse_response([tokenizer.encode(output).map(BigInt)], { prefix: [tokenizer.encode("<assistant>").map(BigInt)] })).toEqual([expected]);
  });

  it("uses lossless parsed pipeline decoding, including prefix text", async () => {
    const tokenizer = localTokenizer(argumentsTemplate, '<assistant><tool>{"arguments":"hello .');
    const pipe = pipeFor(tokenizer, '"}</tool>');
    const result = await pipe([{ role: "user", content: "test" }]);
    expect(result[0].generated_text.at(-1)).toEqual({ role: "assistant", content: "", tool_calls: { arguments: "hello ." } });
  });

  it.each([undefined, "custom"])("returns reusable batched histories and preserves explicit role %j", async (role) => {
    const template = { ...(role === undefined ? {} : { defaults: { role } }), start_anchor: "<assistant>", fields: { content: { open: "<final>", close: "</final>" } } };
    const pipe = pipeFor(localTokenizer(template), "<final>hello</final>");
    const batch = [[{ role: "user", content: "a" }], [{ role: "user", content: "b" }]];
    const result = await pipe(batch);
    for (const row of result) {
      expect(row[0].generated_text.at(-1)).toEqual({ role: role ?? "assistant", content: "hello" });
      await expect(pipe(row[0].generated_text)).resolves.toBeDefined();
    }
  });

  it("keeps ordinary unparsed pipeline cleanup", async () => {
    const pipe = pipeFor(localTokenizer(undefined), "hello .");
    expect(await pipe("prompt", { return_full_text: false })).toEqual([{ generated_text: "hello." }]);
  });
});

describe("audio fail-fast capability", () => {
  const original = globalThis.AudioContext;
  afterEach(() => {
    if (original === undefined) delete globalThis.AudioContext;
    else globalThis.AudioContext = original;
  });
  it.each(["https://example.test/audio.wav", "not a valid URL"])("does not fetch or buffer without AudioContext: %s", async (url) => {
    delete globalThis.AudioContext;
    const arrayBuffer = jest.fn();
    const fetch = jest.fn(async () => ({ arrayBuffer }));
    const pipe = new Pipeline({ task: "test", model: null, env: { fetch } });
    await expect(prepareAudios(pipe, url, 16000)).rejects.toThrow("AudioContext");
    expect(fetch).not.toHaveBeenCalled();
    expect(arrayBuffer).not.toHaveBeenCalled();
  });
  it("accepts typed arrays without AudioContext", async () => {
    delete globalThis.AudioContext;
    const pipe = new Pipeline({ task: "test", model: null });
    for (const input of [new Float32Array([1]), new Float64Array([1])]) {
      expect(await prepareAudios(pipe, input, 16000)).toEqual([new Float32Array(input)]);
    }
  });
  it("uses the scoped fetch when decoding is supported", async () => {
    globalThis.AudioContext = class {
      async decodeAudioData() {
        return { getChannelData: () => new Float32Array([0.5]), numberOfChannels: 1 };
      }
      async close() {}
    };
    const fetch = jest.fn(async () => new Response(new Uint8Array([1, 2])));
    const pipe = new Pipeline({ task: "test", model: null, env: { fetch } });
    expect(await prepareAudios(pipe, "https://example.test/audio.wav", 16000)).toEqual([new Float32Array([0.5])]);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});

describe("required offline tokenizers", () => {
  it("distinguishes cached Cohere transcription files from word-alignment assets", async () => {
    const model = "offline/cohere-asr-v2";
    const options = { dtype: "fp32", local_files_only: true, revision: "test-revision" };
    const entries = new Map();
    const cache = {
      match: async (key) => (entries.has(key) ? new Response(entries.get(key)) : undefined),
      put: jest.fn(async (key, response) => entries.set(key, await response.arrayBuffer())),
      delete: async (key) => entries.delete(key),
    };
    const saved = { useCustomCache: env.useCustomCache, customCache: env.customCache };
    Object.assign(env, { useCustomCache: true, customCache: cache });
    try {
      const context = new AssetLoadingContext(options);
      const key = (file) => context.resolve(model, file, cache).proposedCacheKey;
      const cacheFixture = async (file) => entries.set(key(file), await readFile(new URL(`../fixtures/cohere_asr_v2/${file}`, import.meta.url)));
      const required = ["config.json", "generation_config.json", "onnx/encoder_model.onnx", "onnx/decoder_model_merged.onnx", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"];
      for (const file of required.filter((file) => file !== "tokenizer_config.json")) await cacheFixture(file);
      expect(await ModelRegistry.get_tokenizer_files(model, options)).toEqual(["tokenizer.json", "tokenizer_config.json"]);
      for (const local_files_only of [true, false]) {
        await expect(ModelRegistry.get_model_files(model, { ...options, local_files_only, env: { allowLocalModels: false, allowRemoteModels: false } })).rejects.toThrow(/Invalid configuration/);
      }
      const alignment = ["alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"];
      await cacheFixture("processor_config.json");
      for (const file of alignment) await cacheFixture(file);
      for (const include_optional_files of [true, false]) {
        const partial = await ModelRegistry.is_pipeline_cached_files("asr", model, { ...options, include_optional_files });
        expect(partial.allCached).toBe(false);
        expect(partial.files.filter((f) => !f.cached)).toEqual([{ file: "tokenizer_config.json", cached: false }]);
      }
      await expect(pipeline("asr", model, options)).rejects.toBeInstanceOf(ModelFileNotFoundError);
      await cacheFixture("tokenizer_config.json");
      for (const file of ["processor_config.json", ...alignment]) entries.delete(key(file));
      const status = () => ModelRegistry.is_pipeline_cached_files("asr", model, options);
      expect((await status()).files.filter((f) => !f.cached).map((f) => f.file)).toEqual(["processor_config.json", ...alignment]);
      await cacheFixture("processor_config.json");
      expect(await ModelRegistry.is_pipeline_cached("asr", model, { ...options, include_optional_files: false })).toBe(true);
      expect(await ModelRegistry.is_pipeline_cached("asr", model, options)).toBe(false);
      for (const file of alignment) await cacheFixture(file);
      expect((await status()).allCached).toBe(true);

      const preprocessor = "preprocessor_config.json";
      const progress_callback = jest.fn();
      await ModelRegistry.get_processor_files(model, { ...options, progress_callback });
      expect(progress_callback).not.toHaveBeenCalled();
      const manifest = entries.get(key(preprocessor));
      entries.delete(key(preprocessor));
      expect((await status()).files.filter((f) => !f.cached)).toEqual([{ file: preprocessor, cached: false }]);
      const fetch = jest.fn(async () => new Response(manifest));
      const online = { ...options, local_files_only: false, env: { fetch } };
      expect((await ModelRegistry.is_pipeline_cached_files("asr", model, online)).allCached).toBe(false);
      expect(fetch).not.toHaveBeenCalled();
      // Standalone discovery may read the remote manifest, but never stores it.
      await ModelRegistry.get_processor_files(model, { ...online, progress_callback });
      expect(fetch).toHaveBeenCalled();
      expect(cache.put).not.toHaveBeenCalled();
      expect(progress_callback).not.toHaveBeenCalled();

      entries.set(key(preprocessor), "malformed JSON");
      await expect(ModelRegistry.get_processor_files(model, options)).rejects.toThrow(SyntaxError);
      entries.set(key(preprocessor), manifest);
      expect((await status()).allCached).toBe(true);
      await ModelRegistry.clear_pipeline_cache("asr", model, options);
      expect(entries.size).toBe(0);
      const cleared = await status();
      expect(cleared.allCached).toBe(false);
      expect(cleared.files.every((f) => !f.cached)).toBe(true);
    } finally {
      Object.assign(env, saved);
    }
  });

  it.each([
    ["model", "{"],
    ["pipeline", "{"],
    ["model", "null"],
    ["pipeline", "null"],
  ])("clears the offline %s cache when the processor manifest contains %j", async (scope, manifest) => {
    const model = `offline/corrupt-vit-${scope}`;
    const options = { local_files_only: true, dtype: "fp32" };
    const entries = new Map();
    const cache = { match: async (key) => (entries.has(key) ? new Response(entries.get(key)) : undefined), put: jest.fn(), delete: async (key) => entries.delete(key) };
    const saved = { useCustomCache: env.useCustomCache, customCache: env.customCache };
    Object.assign(env, { useCustomCache: true, customCache: cache });
    try {
      const context = new AssetLoadingContext(options);
      for (const [file, value] of [
        ["config.json", '{"model_type":"vit"}'],
        ["preprocessor_config.json", manifest],
        ["onnx/model.onnx", "graph"],
      ]) {
        entries.set(context.resolve(model, file, cache).proposedCacheKey, value);
      }
      expect(await ModelRegistry.get_tokenizer_files(model, options)).toEqual([]);
      await expect(ModelRegistry.get_files(model, options)).rejects.toThrow(SyntaxError);
      const result = scope === "model" ? await ModelRegistry.clear_cache(model, options) : await ModelRegistry.clear_pipeline_cache("image-classification", model, options);
      expect(result.filesDeleted).toBe(3);
      expect(entries.size).toBe(0);
      expect(cache.put).not.toHaveBeenCalled();
    } finally {
      Object.assign(env, saved);
    }
  });

  it("rejects a null model config after one read-only fetch", async () => {
    const fetch = jest.fn(async () => new Response("null"));
    const cache = { match: async () => undefined, put: jest.fn() };
    const saved = { useCustomCache: env.useCustomCache, customCache: env.customCache };
    Object.assign(env, { useCustomCache: true, customCache: cache });
    try {
      await expect(ModelRegistry.get_model_files("test/null-config", { env: { allowLocalModels: false, allowRemoteModels: true, fetch } })).rejects.toThrow(/config\.json.*expected a JSON object/);
      expect(fetch).toHaveBeenCalledTimes(1);
      expect(cache.put).not.toHaveBeenCalled();
    } finally {
      Object.assign(env, saved);
    }
  });

  it("attaches the image processor after an offline cache repair", async () => {
    const model = "offline/repaired-vit";
    const options = { local_files_only: true, dtype: "fp32" };
    const entries = new Map();
    const cache = { match: async (key) => (entries.has(key) ? new Response(entries.get(key)) : undefined), put: async () => {} };
    const saved = { useCustomCache: env.useCustomCache, customCache: env.customCache };
    Object.assign(env, { useCustomCache: true, customCache: cache });
    let pipe;
    try {
      const context = new AssetLoadingContext(options);
      const key = (file) => context.resolve(model, file, cache).proposedCacheKey;
      entries.set(key("config.json"), JSON.stringify({ model_type: "vit" }));
      entries.set(key("onnx/model.onnx"), await readFile(new URL("../fixtures/cohere_asr_v2/onnx/encoder_model.onnx", import.meta.url)));
      const file = "preprocessor_config.json";
      expect((await ModelRegistry.get_file_metadata(model, file, options)).exists).toBe(false);
      entries.set(key(file), JSON.stringify({ image_processor_type: "ViTImageProcessor" }));
      pipe = await pipeline("image-classification", model, options);
      expect(pipe.processor.image_processor.constructor.name).toBe("ViTImageProcessor");
    } finally {
      await pipe?.dispose();
      Object.assign(env, saved);
    }
  });

  it("rejects a tokenizer-less text pipeline before loading its model", async () => {
    const modelLoad = jest.spyOn(SUPPORTED_TASKS["text-generation"].model, "from_pretrained").mockResolvedValue({});
    try {
      await expect(
        pipeline("text-generation", "offline/missing-text", {
          config: new PretrainedConfig({ model_type: "gpt2" }),
          dtype: "fp32",
          env: { allowRemoteModels: false },
        }),
      ).rejects.toBeInstanceOf(ModelFileNotFoundError);
      expect(modelLoad).not.toHaveBeenCalled();
    } finally {
      modelLoad.mockRestore();
    }
  });
  it("loads cached metadata and tokenizer data with remote access disabled", async () => {
    const saved = { useCustomCache: env.useCustomCache, customCache: env.customCache };
    const fixture = localTokenizer(argumentsTemplate);
    const entries = new Map();
    const cache = { match: async (key) => (entries.has(key) ? new Response(entries.get(key)) : undefined), put: async () => {} };
    const options = { env: { allowRemoteModels: false, allowLocalModels: true } };
    const context = new AssetLoadingContext(options);
    for (const [name, value] of [
      ["tokenizer_config.json", fixture.config],
      ["tokenizer.json", fixture._tokenizerJSON],
    ]) {
      entries.set(context.resolve("offline/cached", name, cache).proposedCacheKey, JSON.stringify(value));
    }
    Object.assign(env, { useCustomCache: true, customCache: cache });
    try {
      const loaded = await PreTrainedTokenizer.from_pretrained("offline/cached", options);
      expect(loaded.decode(loaded.encode("hello ."))).toBe("hello.");
    } finally {
      Object.assign(env, saved);
    }
  });
  it.each(["global", "session", "local_files_only"])("reports missing files and loads cached/local files in %s mode", async (mode) => {
    const directory = await mkdtemp(join(tmpdir(), "offline-tokenizer-"));
    const original = env.allowRemoteModels;
    const fetch = jest.fn(() => {
      throw new Error("Unexpected network access");
    });
    const options = { env: { fetch } };
    if (mode === "global") env.allowRemoteModels = false;
    if (mode === "session") options.env.allowRemoteModels = false;
    if (mode === "local_files_only") options.local_files_only = true;
    try {
      await expect(PreTrainedTokenizer.from_pretrained(directory, options)).rejects.toBeInstanceOf(ModelFileNotFoundError);
      await expect(
        pipeline("text-generation", directory, {
          ...options,
          config: new PretrainedConfig({ model_type: "gpt2" }),
          dtype: "fp32",
        }),
      ).rejects.toBeInstanceOf(ModelFileNotFoundError);
      // Discovery remains legitimately empty for tasks which do not require a tokenizer.
      expect(await ModelRegistry.get_tokenizer_files(directory, options)).toEqual([]);
      const visionFiles = await ModelRegistry.get_pipeline_files("image-classification", directory, {
        ...options,
        config: new PretrainedConfig({ model_type: "vit" }),
        dtype: "fp32",
      });
      expect(visionFiles).toContain("onnx/model.onnx");
      expect(visionFiles).not.toContain("tokenizer.json");
      const fixture = localTokenizer(argumentsTemplate);
      const present = join(directory, "present");
      await mkdir(present);
      await writeFile(join(present, "tokenizer.json"), JSON.stringify(fixture._tokenizerJSON));
      await writeFile(join(present, "tokenizer_config.json"), JSON.stringify(fixture.config));
      const loaded = await PreTrainedTokenizer.from_pretrained(present, options);
      expect(loaded.decode(loaded.encode("hello ."))).toBe("hello.");
      expect(fetch).not.toHaveBeenCalled();
    } finally {
      env.allowRemoteModels = original;
      await rm(directory, { recursive: true, force: true });
    }
  });
});
