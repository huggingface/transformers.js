import { pipeline, AutomaticSpeechRecognitionPipeline, CohereAsrV2Processor, PreTrainedTokenizer, Tensor } from "../../src/transformers.js";
import { load_cached_audio } from "../asset_cache.js";
import { getModelFile } from "../../src/utils/hub.js";
import { cp, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { jest } from "@jest/globals";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../init.js";

const PIPELINE_ID = "automatic-speech-recognition";

export default () => {
  describe("Automatic Speech Recognition", () => {
    describe("Cohere Transcribe 2", () => {
      // The fixture emits `word` until the incoming self-cache has seven positions, then EOS.
      const model = "nico-martin/tiny-cohere-ast-v2-test";
      let pipe;
      beforeAll(async () => {
        pipe = await pipeline(PIPELINE_ID, model, DEFAULT_MODEL_OPTIONS);
      }, MAX_MODEL_LOAD_TIME);
      afterAll(() => pipe?.dispose());

      it(
        "transcribes offline without alignment assets and retries word timing once they are restored",
        async () => {
          const root = await mkdtemp(join(tmpdir(), "cohere-offline-"));
          const source = join(root, "source");
          const directory = join(root, "offline");
          const alignment = join(source, "alignment_tokenizer");
          const audio = new Float32Array(4000);
          let offline;
          try {
            const files = ["config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json", "onnx/encoder_model.onnx", "onnx/decoder_model_merged.onnx"];
            for (const file of files) {
              const destination = join(source, file);
              await mkdir(dirname(destination), { recursive: true });
              await writeFile(destination, await getModelFile(model, file));
            }
            await cp(source, directory, { recursive: true, filter: (path) => path !== alignment });
            offline = await pipeline(PIPELINE_ID, directory, { dtype: "fp32", local_files_only: true });
            expect(offline.processor.alignment_tokenizer).toBeUndefined();
            expect(await offline(audio)).toEqual({ text: "word word" });
            await expect(offline(audio, { return_timestamps: "word" })).rejects.toThrow(/alignment_tokenizer/);
            expect(offline.processor.alignment_tokenizer).toBeUndefined();
            await cp(alignment, join(directory, "alignment_tokenizer"), { recursive: true });
            const result = await offline(audio, { return_timestamps: "word" });
            expect(result.chunks.map((word) => word.text)).toEqual(["word", "word"]);
            expect(offline.processor.alignment_tokenizer).toBeInstanceOf(PreTrainedTokenizer);
            expect(offline.processor.alignment_tokenizer).toBe(offline.processor.components.alignment_tokenizer);
          } finally {
            await offline?.dispose();
            await rm(root, { recursive: true, force: true });
          }
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it("shares one lazy alignment_tokenizer load across concurrent calls and reuses a supplied component", async () => {
        const cache_dir = await mkdtemp(join(tmpdir(), "cohere-lazy-cache-"));
        const assets = new Map(await Promise.all(["preprocessor_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"].map(async (file) => [file, await getModelFile(model, file)])));
        const requested = [];
        const customEnv = {
          allowLocalModels: false,
          allowRemoteModels: true,
          fetch: async (url) => {
            const match = /\/resolve\/main\/(.+)$/.exec(String(url));
            const file = match?.[1];
            requested.push(file);
            const body = assets.get(file);
            return body ? new Response(body, { status: 200, headers: { "Content-Type": "application/json" } }) : new Response(null, { status: 404 });
          },
        };
        try {
          const processor = await CohereAsrV2Processor.from_pretrained("test/cohere-v2", { cache_dir, env: customEnv });
          expect(processor.alignment_tokenizer).toBeUndefined();
          expect(requested.filter((file) => file?.startsWith("alignment_tokenizer/"))).toEqual([]);

          // 1 CTC frame (6 spectrogram frames) with 2 distinct labels exercises the single-chunk split=2 path.
          const singleFrameRow = {
            word_timestamp_logits: new Tensor("float32", Float32Array.of(-10, 5, -10, 5), [1, 1, 4]),
            word_boundary_logits: new Tensor("float32", new Float32Array(6 * 2), [1, 6, 2]),
          };
          requested.length = 0;
          const [spaced, noSpace] = await Promise.all([processor.align_word_timestamps("word Straße", [singleFrameRow], "de", false), processor.align_word_timestamps("word", [singleFrameRow], "ja", false)]);
          expect(requested.sort()).toEqual(["alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"]);
          expect(processor.alignment_tokenizer).toBeInstanceOf(PreTrainedTokenizer);
          expect(spaced.chunks).toBeCloseToNested([
            { text: "word", timestamp: [0, 0.04] },
            { text: "Straße", timestamp: [0.04, 0.06] },
          ]);
          expect(noSpace.chunks).toBeCloseToNested([{ text: "word", timestamp: [0, 0.06] }]);

          requested.length = 0;
          const firstTokenizer = processor.alignment_tokenizer;
          await processor.align_word_timestamps("word", [singleFrameRow], "en", false);
          expect(processor.alignment_tokenizer).toBe(firstTokenizer);
          expect(requested).toEqual([]);

          const injected = new CohereAsrV2Processor(processor.config, {
            feature_extractor: processor.feature_extractor,
            tokenizer: processor.tokenizer,
            alignment_tokenizer: firstTokenizer,
          });
          expect(injected.alignment_tokenizer).toBe(firstTokenizer);
          expect(await injected.align_word_timestamps("word", [singleFrameRow], "en", false)).toEqual(noSpace);
          expect(requested).toEqual([]);

          const missing = new CohereAsrV2Processor(processor.config, {
            feature_extractor: processor.feature_extractor,
            tokenizer: processor.tokenizer,
          });
          await expect(missing.align_word_timestamps("word", [singleFrameRow], "en", false)).rejects.toThrow(/alignment_tokenizer/);
        } finally {
          await rm(cache_dir, { recursive: true, force: true });
        }
      });

      it("resolves the prompt slots without tokenizing the template", () => {
        const processor = pipe.processor;
        expect(processor.get_decoder_prompt_ids("en")).toEqual([13764, 7, 4, 5, 221, 62]);
        expect(processor.get_decoder_prompt_ids()).toEqual([13764, 7, 4, 5, 221, 21]);
        expect(processor.get_decoder_prompt_ids("de", "clean")).toEqual([13764, 7, 4, 5, 222, 76]);
        expect(() => processor.get_decoder_prompt_ids("invalid")).toThrow(/language/);
        expect(() => processor.get_decoder_prompt_ids(null, "invalid")).toThrow(/transcript_mode/);
        expect(processor.constructor.join_chunks(["漢字", "かな"], null)).toBe("漢字かな");
        expect(processor.constructor.join_chunks(["one", "two"], null)).toBe("one two");
      });

      it.each([2560, 2721])("trims padding and projects the cross-cache once (%i samples)", async (samples) => {
        const inputs = await pipe.processor(new Float32Array(samples));
        const frames = Math.floor(samples / 160);
        const states = Math.ceil(frames / 8);
        expect(inputs.input_features.type).toBe("float32");
        expect(inputs.input_features.dims).toEqual([1, frames, 128]);
        const encoded = await pipe.model.encode(inputs);
        expect(encoded.last_hidden_state.dims).toEqual([1, states, 4]);
        expect(encoded.word_boundary_logits.dims).toEqual([1, frames, 2]);
        const direct = await pipe.model(inputs);
        expect(direct["present.0.decoder.key"].dims[2]).toBe(6);
        expect(direct["present.0.encoder.key"].dims[2]).toBe(states);
        const forward = jest.spyOn(pipe.model, "forward");
        try {
          const output = await pipe.model.generate({ ...inputs, encoder_outputs: encoded.last_hidden_state });
          expect(output.tolist()[0].slice(6)).toEqual([1n, 1n, 3n]);
          const steps = await Promise.all(forward.mock.results.map(({ value }) => value));
          expect(steps.map((step) => step["present.0.decoder.key"].dims[2])).toEqual([6, 7, 8]);
          expect(steps.map((step) => step["present.0.encoder.key"].dims[2])).toEqual([states, states, states]);
        } finally {
          forward.mockRestore();
        }
      });

      it("releases unused GPU encoder outputs on intermediate and final steps without releasing the returned cache", async () => {
        const inputs = await pipe.processor(new Float32Array(2560));
        const encoded = await pipe.model.encode(inputs);
        const run = pipe.model.forward.bind(pipe.model);
        const keys = [];
        let retainedValue;
        const forward = jest.spyOn(pipe.model, "forward").mockImplementation(async (...args) => {
          const outputs = await run(...args);
          const key = outputs["present.0.encoder.key"];
          // Keep the fixture runnable on CPU while exercising GPU ownership in generation.
          jest.spyOn(key, "location", "get").mockReturnValue("gpu-buffer");
          keys.push(jest.spyOn(key.ort_tensor, "dispose"));
          retainedValue ??= outputs["present.0.encoder.value"];
          const alias = new Tensor(retainedValue.ort_tensor);
          jest.spyOn(alias, "location", "get").mockReturnValue("gpu-buffer");
          outputs["present.0.encoder.value"] = alias;
          return outputs;
        });
        try {
          const { past_key_values } = await pipe.model.generate({ ...inputs, encoder_outputs: encoded.last_hidden_state, return_dict_in_generate: true });
          expect(keys.map((dispose) => dispose.mock.calls.length)).toEqual([0, 1, 1]);
          expect(past_key_values["past_key_values.0.encoder.value"].data).toBe(retainedValue.data);
          await past_key_values.dispose();
          expect(keys.map((dispose) => dispose.mock.calls.length)).toEqual([1, 1, 1]);
        } finally {
          forward.mockRestore();
        }
      });

      it("runs one encoder per nonempty chunk and keeps concurrent requests independent", async () => {
        const encode = jest.spyOn(pipe.model.sessions.model, "run");
        const config = pipe.processor.feature_extractor.config;
        const { max_audio_clip_s, overlap_chunk_second } = config;
        config.max_audio_clip_s = 4001 / 16000;
        config.overlap_chunk_second = 2 / 16000;
        try {
          const audio = new Float32Array(8000);
          expect(pipe.processor.feature_extractor.split_audio(audio).map((c) => c.length)).toEqual([4000, 4000]);
          const options = { return_timestamps: "word" };
          const [timed, batch] = await Promise.all([pipe(audio, options), pipe([audio, new Float32Array(4160)], options)]);
          expect(encode).toHaveBeenCalledTimes(6);
          expect(batch[0]).toEqual(timed);
          expect(timed.text).toBe("word word word word");
          expect(timed.chunks.map((c) => c.timestamp)).toBeCloseToNested([
            [0, 0.08],
            [0.16, 0.25],
            [0.25, 0.33],
            [0.41, 0.5],
          ]);
          expect(batch[1].chunks).toEqual(timed.chunks.slice(0, 2));
          expect(batch[1].unaligned_words).toEqual([
            { text: "word", index: 2 },
            { text: "word", index: 3 },
          ]);
          await expect(pipe(new Float32Array(4000), { return_timestamps: true })).rejects.toThrow(/'word'/);
        } finally {
          Object.assign(config, { max_audio_clip_s, overlap_chunk_second });
          encode.mockRestore();
        }
      });

      it("aligns supplied text without decoding, and reports words that cannot fit", async () => {
        const forward = jest.spyOn(pipe.model, "forward");
        try {
          const align = (samples, text) => pipe.processor.align(pipe.model, new Float32Array(samples), text);
          const result = await align(16000, "Straße word");
          expect(result.chunks.map((c) => c.text)).toEqual(["Straße", "word"]);
          expect((await align(160, "word word")).unaligned_words).toEqual([
            { text: "word", index: 0 },
            { text: "word", index: 1 },
          ]);
          expect(forward).not.toHaveBeenCalled();
        } finally {
          forward.mockRestore();
        }
      });

      it("rejects unsupported ASR controls before encoding, including nested generation options", async () => {
        const encode = jest.spyOn(pipe.model.sessions.model, "run");
        try {
          for (const options of [{ chunk_length_s: 5 }, { stride_length_s: 1 }, { force_full_sequences: true }, { task: "translate" }, { num_frames: 10 }, { num_return_sequences: 2 }, { return_dict_in_generate: true }, { return_timestamps: "word", generation_config: { return_dict_in_generate: true } }]) {
            await expect(pipe(new Float32Array(1600), options)).rejects.toThrow(/Cohere Transcribe 2/);
          }
          expect(encode).not.toHaveBeenCalled();
          for (const return_timestamps of [false, "word"]) {
            for (const generation of [{ guidance_scale: 2 }, { generation_config: { guidance_scale: 2 } }]) {
              await expect(pipe(new Float32Array(4000), { return_timestamps, ...generation })).rejects.toThrow(/guidance_scale/);
            }
          }
          for (const options of [{ num_beams: 2 }, { generation_config: { num_beams: 2 } }]) {
            await expect(pipe(new Float32Array(4000), { return_timestamps: "word", ...options })).rejects.toThrow(/num_beams: 1/);
          }
          expect(encode).not.toHaveBeenCalled();
          const timed = await pipe(new Float32Array(4000), { return_timestamps: "word", generation_config: { num_beams: 2, guidance_scale: 2 }, num_beams: 1, guidance_scale: 1 });
          expect(timed.chunks.map((chunk) => chunk.text)).toEqual(["word", "word"]);
        } finally {
          encode.mockRestore();
        }
      });

      it("reports the unreachable suffix of a long reference and frees each chunk before encoding the next", async () => {
        const split = jest.spyOn(pipe.processor.feature_extractor, "split_audio").mockReturnValue([new Float32Array(1280), new Float32Array(1280)]);
        let releases = [];
        const encode = jest.spyOn(pipe.model, "encode").mockImplementation(async () => {
          for (const release of releases) expect(release).toHaveBeenCalledTimes(1);
          const outputs = {
            last_hidden_state: new Tensor("float32", new Float32Array(4), [1, 1, 4]),
            word_timestamp_logits: new Tensor("float32", Float32Array.of(-10, 0, -10, -10), [1, 1, 4]),
            word_boundary_logits: new Tensor("float32", new Float32Array(16), [1, 8, 2]),
          };
          releases = Object.values(outputs).map((t) => jest.spyOn(t, "dispose"));
          return outputs;
        });
        try {
          const result = await pipe.processor.align(pipe.model, new Float32Array(2560), "word ".repeat(10000));
          expect(result.chunks.map((w) => w.text)).toEqual(["word"]);
          expect(result.unaligned_words).toHaveLength(9999);
          expect(result.unaligned_words.at(-1)).toEqual({ text: "word", index: 9999 });
          expect(result.alignment_error).toMatch(/9999/);
          expect(encode).toHaveBeenCalledTimes(2);
          for (const release of releases) expect(release).toHaveBeenCalledTimes(1);
        } finally {
          encode.mockRestore();
          split.mockRestore();
        }
      });

      it.each([8, 32])("bounds traceback across %i dense chunks without a blank cut", async (count) => {
        const words = Array.from({ length: count * 16 }, (_, i) => (i % 2 ? "Straße" : "word"));
        const logits = Float32Array.from({ length: 16 * 4 }, (_, i) => (i % 4 === (Math.floor(i / 4) % 2 ? 3 : 1) ? 0 : -20));
        const rows = Array.from({ length: count }, () => ({
          word_timestamp_logits: new Tensor("float32", logits, [1, 16, 4]),
          word_boundary_logits: new Tensor("float32", new Float32Array(128 * 2), [1, 128, 2]),
        }));
        const TypedArray = globalThis.Uint8Array;
        let largest = 0;
        globalThis.Uint8Array = new Proxy(TypedArray, {
          construct(target, args) {
            largest = Math.max(largest, args[0]);
            return Reflect.construct(target, args);
          },
        });
        try {
          const result = await pipe.processor.align_word_timestamps(words.join(" "), rows, "de", false);
          expect(result.chunks).toEqual(words.map((text, i) => ({ text, timestamp: [i * 0.08, (i + 1) * 0.08] })));
          expect(largest).toBeLessThanOrEqual(8192);
        } finally {
          globalThis.Uint8Array = TypedArray;
        }
      });

      it("keeps coarse timestamps when refined boundaries cannot fit", async () => {
        const result = await pipe.processor.align(pipe.model, new Float32Array(160), "word");
        expect(result.chunks).toEqual([{ text: "word", timestamp: [0, 0.01] }]);
        expect(result.alignment_error).toMatch(/CTC/);
        expect(result.unaligned_words).toBeUndefined();
      });

      it("aligns folded labels across a chunk boundary and drops punctuation-only blanks", async () => {
        // High log probabilities spell [blank, strasse] [strasse, blank, word]. The
        // first chunk's last CTC frame is only two spectrogram frames long.
        const row = (ids, frames) => ({
          word_timestamp_logits: new Tensor("float32", Float32Array.from(ids.flatMap((id) => [0, 1, 2, 3].map((i) => (i === id ? 10 : 0) - Math.log(Math.exp(10) + 3)))), [1, ids.length, 4]),
          word_boundary_logits: new Tensor("float32", new Float32Array(frames * 2), [1, frames, 2]),
        });
        const rows = [row([2, 3], 10), row([3, 2, 1], 24)];
        const result = await pipe.processor.align_word_timestamps("Straße ... word", rows, "de", false);
        expect(result.chunks).toBeCloseToNested([
          { text: "Straße", timestamp: [0.08, 0.18] },
          { text: "word", timestamp: [0.26, 0.34] },
        ]);
        expect(await pipe.processor.align_word_timestamps("...", [])).toEqual({ chunks: [] });
      });
    });
    describe("whisper (tiny-random)", () => {
      const model_id = "Xenova/tiny-random-WhisperForConditionalGeneration";
      const SAMPLING_RATE = 16000;
      const audios = [new Float32Array(SAMPLING_RATE).fill(0), Float32Array.from({ length: SAMPLING_RATE }, (_, i) => i / 16000)];
      const long_audios = [new Float32Array(SAMPLING_RATE * 60).fill(0), Float32Array.from({ length: SAMPLING_RATE * 60 }, (_, i) => (i % 1000) / 1000)];

      const max_new_tokens = 5;
      /** @type {AutomaticSpeechRecognitionPipeline} */
      let pipe;
      beforeAll(async () => {
        pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
      }, MAX_MODEL_LOAD_TIME);

      it("should be an instance of AutomaticSpeechRecognitionPipeline", () => {
        expect(pipe).toBeInstanceOf(AutomaticSpeechRecognitionPipeline);
      });

      describe("batch_size=1", () => {
        it(
          "default",
          async () => {
            const output = await pipe(audios[0], { max_new_tokens });
            const target = { text: "นะคะนะคะURURUR" };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "transcribe w/ return_timestamps=true",
          async () => {
            const output = await pipe(audios[0], { return_timestamps: true, max_new_tokens });
            const target = {
              text: "�를 ис",
              chunks: [{ timestamp: [28.96, null], text: "�를 ис" }],
            };
            expect(output).toBeCloseToNested(target, 5);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "transcribe w/ language",
          async () => {
            const output = await pipe(audios[0], { language: "french", task: "transcribe", max_new_tokens });
            const target = { text: "นะคะนะคะURURUR" };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "translate",
          async () => {
            const output = await pipe(audios[0], { language: "french", task: "translate", max_new_tokens });
            const target = { text: "นะคะนะคะURURUR" };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "audio > 30 seconds",
          async () => {
            const output = await pipe(long_audios[0], { chunk_length_s: 30, stride_length_s: 5, max_new_tokens });
            const target = { text: "นะคะนะคะURURUR" };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
      });

      afterAll(async () => {
        await pipe?.dispose();
      }, MAX_MODEL_DISPOSE_TIME);
    });

    describe("whisper", () => {
      const model_id = "onnx-community/whisper-tiny_timestamped";

      /** @type {AutomaticSpeechRecognitionPipeline} */
      let pipe;
      /** @type {Float64Array} */
      let audio;
      beforeAll(async () => {
        pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
        audio = await load_cached_audio("mlk");
      }, 2 * MAX_MODEL_LOAD_TIME);

      it("should be an instance of AutomaticSpeechRecognitionPipeline", () => {
        expect(pipe).toBeInstanceOf(AutomaticSpeechRecognitionPipeline);
      });

      describe("batch_size=1", () => {
        it(
          "default",
          async () => {
            const output = await pipe(audio, { language: "en", task: "transcribe" });
            const target = {
              text: " I have a dream. Good one day. This nation will rise up. Live out the true meaning of its dream.",
            };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "transcribe w/ return_timestamps=true",
          async () => {
            const output = await pipe(audio, { return_timestamps: true, language: "en", task: "transcribe" });
            const target = {
              text: " I have a dream. Good one day. This nation will rise up. Live out the true meaning of its dream.",
              chunks: [
                { timestamp: [0, 2.74], text: " I have a dream." },
                { timestamp: [2.74, 5.34], text: " Good one day." },
                { timestamp: [5.34, 9.24], text: " This nation will rise up." },
                { timestamp: [9.24, 12.58], text: " Live out the true meaning of its dream." },
              ],
            };
            expect(output).toBeCloseToNested(target, 1);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "transcribe w/ return_timestamps='word'",
          async () => {
            const output = await pipe(audio, { return_timestamps: "word", language: "en", task: "transcribe" });
            const target = {
              text: " I have a dream. Good one day. This nation will rise up. Live out the true meaning of its dream.",
              chunks: [
                { text: " I", timestamp: [1.36, 1.68] },
                { text: " have", timestamp: [1.68, 1.94] },
                { text: " a", timestamp: [1.94, 2.52] },
                { text: " dream.", timestamp: [2.52, 2.74] },
                { text: " Good", timestamp: [3.98, 4.18] },
                { text: " one", timestamp: [4.18, 4.78] },
                { text: " day.", timestamp: [4.78, 4.84] },
                { text: " This", timestamp: [6.56, 7.2] },
                { text: " nation", timestamp: [7.2, 7.84] },
                { text: " will", timestamp: [7.84, 8.3] },
                { text: " rise", timestamp: [8.3, 9.24] },
                { text: " up.", timestamp: [9.84, 9.86] },
                { text: " Live", timestamp: [10.56, 10.98] },
                { text: " out", timestamp: [10.98, 11.02] },
                { text: " the", timestamp: [11.02, 11.3] },
                { text: " true", timestamp: [11.3, 11.58] },
                { text: " meaning", timestamp: [11.58, 11.86] },
                { text: " of", timestamp: [11.86, 12.06] },
                { text: " its", timestamp: [12.06, 12.56] },
                { text: " dream.", timestamp: [12.56, 12.58] },
              ],
            };
            expect(output).toBeCloseToNested(target, 1);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "translate",
          async () => {
            const output = await pipe(audio, { language: "french", task: "translate" });
            const target = {
              text: " I have a dream. Good one day. This nation will rise up. Live out the true meaning of its dream.",
            };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
      });

      afterAll(async () => {
        await pipe?.dispose();
      }, MAX_MODEL_DISPOSE_TIME);
    });

    describe("whisper (en-only)", () => {
      const model_id = "onnx-community/whisper-tiny.en_timestamped";

      /** @type {AutomaticSpeechRecognitionPipeline} */
      let pipe;
      /** @type {Float64Array} */
      let audio;
      beforeAll(async () => {
        pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
        audio = await load_cached_audio("mlk");
      }, 2 * MAX_MODEL_LOAD_TIME);

      it("should be an instance of AutomaticSpeechRecognitionPipeline", () => {
        expect(pipe).toBeInstanceOf(AutomaticSpeechRecognitionPipeline);
      });

      describe("batch_size=1", () => {
        it(
          "default",
          async () => {
            const output = await pipe(audio);
            const target = {
              text: " I have a dream that one day this nation will rise up live out the true meaning of its creed",
            };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "transcribe w/ return_timestamps=true",
          async () => {
            const output = await pipe(audio, { return_timestamps: true });
            const target = {
              text: " I have a dream that one day this nation will rise up and live out the true meaning of its creed.",
              chunks: [
                {
                  timestamp: [0, 11.14],
                  text: " I have a dream that one day this nation will rise up and live out the true",
                },
                { timestamp: [11.14, 14.18], text: " meaning of its creed." },
              ],
            };
            expect(output).toBeCloseToNested(target, 1);
          },
          MAX_TEST_EXECUTION_TIME,
        );
        it(
          "transcribe w/ return_timestamps='word'",
          async () => {
            const output = await pipe(audio, { return_timestamps: "word" });
            const target = {
              text: " I have a dream that one day this nation will rise up and live out the true meaning of its creed.",
              chunks: [
                { text: " I", timestamp: [1.4, 1.7] },
                { text: " have", timestamp: [1.7, 1.88] },
                { text: " a", timestamp: [1.88, 2.4] },
                { text: " dream", timestamp: [2.4, 3.92] },
                { text: " that", timestamp: [3.92, 4.22] },
                { text: " one", timestamp: [4.22, 5.12] },
                { text: " day", timestamp: [5.12, 6.66] },
                { text: " this", timestamp: [6.66, 7.34] },
                { text: " nation", timestamp: [7.34, 7.86] },
                { text: " will", timestamp: [7.86, 8.34] },
                { text: " rise", timestamp: [8.34, 9.9] },
                { text: " up", timestamp: [9.9, 10.3] },
                { text: " and", timestamp: [10.3, 10.6] },
                { text: " live", timestamp: [10.6, 10.86] },
                { text: " out", timestamp: [10.86, 11.04] },
                { text: " the", timestamp: [11.04, 11.14] },
                { text: " true", timestamp: [11.34, 11.38] },
                { text: " meaning", timestamp: [11.62, 11.78] },
                { text: " of", timestamp: [11.78, 12.12] },
                { text: " its", timestamp: [12.12, 12.64] },
                { text: " creed.", timestamp: [12.64, 13.6] },
              ],
            };
            expect(output).toBeCloseToNested(target, 1);
          },
          MAX_TEST_EXECUTION_TIME,
        );
      });

      afterAll(async () => {
        await pipe?.dispose();
      }, MAX_MODEL_DISPOSE_TIME);
    });

    describe("whisper (base)", () => {
      const model_id = "onnx-community/whisper-base_timestamped";

      /** @type {AutomaticSpeechRecognitionPipeline} */
      let pipe;
      /** @type {Float64Array} */
      let audio;
      beforeAll(async () => {
        pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
        audio = await load_cached_audio("whisper_1");
      }, 3 * MAX_MODEL_LOAD_TIME);

      it("should be an instance of AutomaticSpeechRecognitionPipeline", () => {
        expect(pipe).toBeInstanceOf(AutomaticSpeechRecognitionPipeline);
      });

      it(
        "transcribe w/ return_timestamps=true",
        async () => {
          const output = await pipe(audio, {
            return_timestamps: true,
            chunk_length_s: 30,
            stride_length_s: 5,
            language: "en",
          });
          // Python output for reference:
          // const target = {
          //   text: " everyday style. True classic delivers premium essentials built for real life. Grab yours at Target, Costco, or head to TrueClassic.com slash P4P. Get hooked up today. Now before we go, just want to give a big shout out to the CEO and founder Ryan brother for coming on our show and just showing some love. Now let's get back to the episode. I mean, like I said, we're going through that. We're losing stars. And then we kind of...",
          //   chunks: [
          //     { timestamp: [0.0, 4.8], text: " everyday style. True classic delivers premium essentials built for real life." },
          //     { timestamp: [5.36, 14.0], text: " Grab yours at Target, Costco, or head to TrueClassic.com slash P4P. Get hooked up today." },
          //     { timestamp: [14.0, 18.56], text: " Now before we go, just want to give a big shout out to the CEO and founder Ryan" },
          //     { timestamp: [18.56, 23.6], text: " brother for coming on our show and just showing some love. Now let's get back to the episode." },
          //     { timestamp: [24.24, 23.6], text: "" },
          //     { timestamp: [27.02, 29.18], text: " I mean, like I said, we're going through that. We're losing stars." },
          //     { timestamp: [29.18, 30.54], text: " And then we kind of..." },
          //   ],
          // };

          const target = {
            text: " everyday style. True classic delivers premium essentials built for real life. Grab yours at Target, Costco, or head to TrueClassic.com slash P4P. Get hooked up today. Now before we go, just want to give a big shout out to the CEO and founder Ryan brother for coming on our show and just showing some love. Now let's get back to the episode. I mean, like I said, we're going through that. We're losing stars. And then we kind of...",
            chunks: [
              { timestamp: [0, 4.8], text: " everyday style. True classic delivers premium essentials built for real life." },
              { timestamp: [5.36, 14], text: " Grab yours at Target, Costco, or head to TrueClassic.com slash P4P. Get hooked up today." },
              { timestamp: [14, 18.56], text: " Now before we go, just want to give a big shout out to the CEO and founder Ryan" },
              { timestamp: [18.56, 23.6], text: " brother for coming on our show and just showing some love. Now let's get back to the episode." },
              { timestamp: [23.6, 27.02], text: " I mean, like I said, we're going through that." },
              { timestamp: [27.02, 29.18], text: " We're losing stars." },
              { timestamp: [29.18, 30], text: " And then we kind of..." },
            ],
          };

          expect(output).toBeCloseToNested(target, 1);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "transcribe w/ return_timestamps='word'",
        async () => {
          // Regression test: word-level timestamps must include content from all seek
          // passes, not just the first. Without the seek loop for return_token_timestamps,
          // the text was truncated after "the episode." (~23.6s), missing the final ~7s.
          const output = await pipe(audio, {
            return_timestamps: "word",
            chunk_length_s: 30,
            stride_length_s: 5,
            language: "en",
          });

          const target = {
            text: " everyday style. True classic delivers premium essentials built for real life. Grab yours at Target, Costco, or head to TrueClassic.com slash P4P. Get hooked up today. Now before we go, just want to give a big shout out to the CEO and founder Ryan brother for coming on our show and just showing some love. Now let's get back to the episode. I mean, like I said, we're going through that. We're losing stars. And then we kind of...",
            chunks: [
              { text: " everyday", timestamp: [0.42, 0.82] },
              { text: " style.", timestamp: [0.82, 1.3] },
              { text: " True", timestamp: [1.56, 1.9] },
              { text: " classic", timestamp: [1.9, 2.5] },
              { text: " delivers", timestamp: [2.5, 3.02] },
              { text: " premium", timestamp: [3.02, 3.54] },
              { text: " essentials", timestamp: [3.54, 3.84] },
              { text: " built", timestamp: [3.84, 4.08] },
              { text: " for", timestamp: [4.08, 4.4] },
              { text: " real", timestamp: [4.4, 4.8] },
              { text: " life.", timestamp: [4.92, 5.46] },
              { text: " Grab", timestamp: [5.64, 6.04] },
              { text: " yours", timestamp: [6.04, 6.36] },
              { text: " at", timestamp: [6.36, 6.84] },
              { text: " Target,", timestamp: [6.84, 7.2] },
              { text: " Costco,", timestamp: [7.7, 8.28] },
              { text: " or", timestamp: [8.3, 8.5] },
              { text: " head", timestamp: [8.5, 8.7] },
              { text: " to", timestamp: [8.7, 8.92] },
              { text: " TrueClassic", timestamp: [8.92, 9.68] },
              { text: ".com", timestamp: [9.68, 10.78] },
              { text: " slash", timestamp: [10.78, 11.3] },
              { text: " P4P.", timestamp: [11.3, 12.86] },
              { text: " Get", timestamp: [13.06, 13.3] },
              { text: " hooked", timestamp: [13.3, 13.52] },
              { text: " up", timestamp: [13.52, 13.92] },
              { text: " today.", timestamp: [13.92, 14] },
              { text: " Now", timestamp: [14.24, 14.46] },
              { text: " before", timestamp: [14.46, 14.62] },
              { text: " we", timestamp: [14.62, 14.82] },
              { text: " go,", timestamp: [14.82, 15.06] },
              { text: " just", timestamp: [15.24, 15.42] },
              { text: " want", timestamp: [15.42, 15.48] },
              { text: " to", timestamp: [15.48, 15.56] },
              { text: " give", timestamp: [15.56, 15.68] },
              { text: " a", timestamp: [15.68, 15.86] },
              { text: " big", timestamp: [15.86, 16.1] },
              { text: " shout", timestamp: [16.1, 16.28] },
              { text: " out", timestamp: [16.28, 16.74] },
              { text: " to", timestamp: [16.74, 16.9] },
              { text: " the", timestamp: [16.9, 17.52] },
              { text: " CEO", timestamp: [17.52, 17.86] },
              { text: " and", timestamp: [17.86, 18.3] },
              { text: " founder", timestamp: [18.3, 18.56] },
              { text: " Ryan", timestamp: [18.6, 18.72] },
              { text: " brother", timestamp: [18.86, 19.06] },
              { text: " for", timestamp: [19.06, 19.2] },
              { text: " coming", timestamp: [19.2, 19.36] },
              { text: " on", timestamp: [19.36, 19.5] },
              { text: " our", timestamp: [19.5, 19.74] },
              { text: " show", timestamp: [19.74, 20.4] },
              { text: " and", timestamp: [20.4, 20.6] },
              { text: " just", timestamp: [20.6, 20.86] },
              { text: " showing", timestamp: [20.86, 21.08] },
              { text: " some", timestamp: [21.08, 21.26] },
              { text: " love.", timestamp: [21.26, 21.48] },
              { text: " Now", timestamp: [21.6, 22.3] },
              { text: " let's", timestamp: [22.3, 22.46] },
              { text: " get", timestamp: [22.46, 22.68] },
              { text: " back", timestamp: [22.68, 23.06] },
              { text: " to", timestamp: [23.06, 23.2] },
              { text: " the", timestamp: [23.2, 23.56] },
              { text: " episode.", timestamp: [23.56, 23.6] },
              { text: " I", timestamp: [24.42, 24.6] },
              { text: " mean,", timestamp: [24.6, 25.1] },
              { text: " like", timestamp: [25.42, 25.54] },
              { text: " I", timestamp: [25.54, 25.68] },
              { text: " said,", timestamp: [25.68, 25.9] },
              { text: " we're", timestamp: [25.9, 26.34] },
              { text: " going", timestamp: [26.34, 26.58] },
              { text: " through", timestamp: [26.58, 26.84] },
              { text: " that.", timestamp: [26.84, 27] },
              { text: " We're", timestamp: [27.24, 27.54] },
              { text: " losing", timestamp: [27.54, 28.04] },
              { text: " stars.", timestamp: [28.04, 28.96] },
              { text: " And", timestamp: [29.3, 29.38] },
              { text: " then", timestamp: [29.38, 29.58] },
              { text: " we", timestamp: [29.58, 29.84] },
              { text: " kind", timestamp: [29.84, 29.98] },
              { text: " of", timestamp: [29.98, 29.98] },
              { text: "...", timestamp: [29.98, 29.98] },
            ],
          };
          expect(output).toBeCloseToNested(target, 1);
        },
        // Word-level timestamp inference can exceed 60 seconds on shared CI runners.
        2 * MAX_TEST_EXECUTION_TIME,
      );
    });

    describe("wav2vec2", () => {
      const model_id = "Xenova/tiny-random-Wav2Vec2ForCTC-ONNX";
      const SAMPLING_RATE = 16000;
      const audios = [new Float32Array(SAMPLING_RATE).fill(0), Float32Array.from({ length: SAMPLING_RATE }, (_, i) => i / 16000)];
      const long_audios = [new Float32Array(SAMPLING_RATE * 60).fill(0), Float32Array.from({ length: SAMPLING_RATE * 60 }, (_, i) => (i % 1000) / 1000)];

      const max_new_tokens = 5;
      /** @type {AutomaticSpeechRecognitionPipeline} */
      let pipe;
      beforeAll(async () => {
        pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
      }, MAX_MODEL_LOAD_TIME);

      it("should be an instance of AutomaticSpeechRecognitionPipeline", () => {
        expect(pipe).toBeInstanceOf(AutomaticSpeechRecognitionPipeline);
      });

      describe("batch_size=1", () => {
        it(
          "default",
          async () => {
            const output = await pipe(audios[0], { max_new_tokens });
            const target = { text: "K" };
            expect(output).toEqual(target);
          },
          MAX_TEST_EXECUTION_TIME,
        );
      });

      afterAll(async () => {
        await pipe?.dispose();
      }, MAX_MODEL_DISPOSE_TIME);
    });

    describe("moonshine", () => {
      it("decodes generated tokens with the pipeline tokenizer", async () => {
        const sampling_rate = 16000;
        const generated_tokens = [[1n, 2n, 3n]];
        let decode_args;

        const processor = Object.assign(async (audio) => ({ input_values: audio }), {
          feature_extractor: { config: { sampling_rate } },
        });
        const tokenizer = {
          batch_decode(outputs, options) {
            decode_args = { outputs, options };
            return ["decoded transcript"];
          },
        };
        const model = {
          config: { model_type: "moonshine" },
          async generate() {
            return generated_tokens;
          },
        };
        const pipe = new AutomaticSpeechRecognitionPipeline({
          task: PIPELINE_ID,
          model,
          tokenizer,
          processor,
        });

        const output = await pipe(new Float32Array(sampling_rate));

        expect(output).toEqual({ text: "decoded transcript" });
        expect(decode_args).toEqual({
          outputs: generated_tokens,
          options: { skip_special_tokens: true },
        });
      });
    });
  });
};
