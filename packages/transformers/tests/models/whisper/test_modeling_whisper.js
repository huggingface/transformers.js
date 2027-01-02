import { jest } from "@jest/globals";

import { WhisperTokenizer, WhisperForConditionalGeneration, PreTrainedModel, Tensor, full } from "../../../src/transformers.js";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  describe("WhisperForConditionalGeneration", () => {
    const model_id = "Xenova/tiny-random-WhisperForConditionalGeneration";

    /** @type {WhisperForConditionalGeneration} */
    let model;
    /** @type {WhisperTokenizer} */
    let tokenizer;
    beforeAll(async () => {
      model = await WhisperForConditionalGeneration.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      tokenizer = await WhisperTokenizer.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    describe("prefix tokens", () => {
      const input_features = full([1, 80, 3000], 0.0);

      describe("English-only", () => {
        it(
          "default",
          async () => {
            const outputs = await model.generate({
              input_features,
              is_multilingual: false,
              max_new_tokens: 1,
            });

            expect(outputs.tolist()).toEqual([[/* Prefix */ 50258n, 50363n, /* Generated */ 45084n]]);
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it(
          "return_timestamps=true",
          async () => {
            const outputs = await model.generate({
              input_features,
              is_multilingual: false,
              max_new_tokens: 1,
              return_timestamps: true,
            });

            expect(outputs.tolist()).toEqual([[/* Prefix */ 50258n, /* Generated */ 51682n]]);
          },
          MAX_TEST_EXECUTION_TIME,
        );
      });

      describe("multilingual", () => {
        it(
          "language unset; task unset",
          async () => {
            // language defaults to 'en'
            // task defaults to 'transcribe'

            const outputs = await model.generate({
              input_features,
              max_new_tokens: 1,
            });

            expect(outputs.tolist()).toEqual([[/* Prefix */ 50258n, 50259n, 50359n, 50363n, /* Generated */ 45084n]]);
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it(
          "language set; task unset",
          async () => {
            // task defaults to 'transcribe'
            const outputs = await model.generate({
              input_features,
              max_new_tokens: 1,
              language: "af",
            });

            expect(outputs.tolist()).toEqual([[/* Prefix */ 50258n, 50327n, 50359n, 50363n, /* Generated */ 45084n]]);
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it(
          "language set; task set",
          async () => {
            const outputs = await model.generate({
              input_features,
              max_new_tokens: 1,
              language: "zh",
              task: "translate",
            });

            expect(outputs.tolist()).toEqual([[/* Prefix */ 50258n, 50260n, 50358n, 50363n, /* Generated */ 45084n]]);
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it(
          "return_timestamps=true",
          async () => {
            const outputs = await model.generate({
              input_features,
              max_new_tokens: 1,
              language: "en",
              task: "transcribe",
              return_timestamps: true,
            });

            expect(outputs.tolist()).toEqual([[/* Prefix */ 50258n, 50259n, 50359n, /* Generated */ 51812n]]);
          },
          MAX_TEST_EXECUTION_TIME,
        );
      });
    });

    describe("decoder_start_ids", () => {
      const input_features = full([1, 80, 3000], 0.0);

      it(
        "broadcast inputs",
        async () => {
          const { decoder_start_token_id, lang_to_id, task_to_id, no_timestamps_token_id } = model.generation_config;

          const outputs = await model.generate({
            input_features, // batch size 1
            max_new_tokens: 1,
            decoder_input_ids: [
              // batch size 2
              // <|startoftranscript|> <|lang_id|> <|task|> [<|notimestamps|>]
              [decoder_start_token_id, lang_to_id["<|en|>"], task_to_id["translate"], no_timestamps_token_id],
              [decoder_start_token_id, lang_to_id["<|fr|>"], task_to_id["transcribe"], no_timestamps_token_id],
            ],
          });
          expect(outputs.tolist()).toEqual([
            [/* Prefix */ 50258n, 50259n, 50358n, 50363n, /* Generated */ 45084n],
            [/* Prefix */ 50258n, 50265n, 50359n, 50363n, /* Generated */ 45084n],
          ]);
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    describe("token timestamps at the generation callers", () => {
      // Replaces the decoder pass (the `super.generate` that Whisper's `generate` calls) for one test.
      const with_scripted_decoder = async (script, run) => {
        const parent = Object.getPrototypeOf(WhisperForConditionalGeneration.prototype);
        let calls = 0;
        parent.generate = async (args) => script(args, ++calls);
        try {
          await run();
        } finally {
          delete parent.generate;
        }
        return calls;
      };
      const ids = (tokens) =>
        new Tensor(
          "int64",
          BigInt64Array.from(tokens, (t) => BigInt(t)),
          [1, tokens.length],
        );

      // The encoder halves the mel frames, but never to 0. With six, the units can't be confused.
      it.each([
        [1, 1],
        [6, 3],
      ])(
        "the non-seek caller aligns %i mel frame(s) as %i encoder frame(s)",
        async (mel_frames, encoder_frames) => {
          const { decoder_layers } = model.config;
          const frames = 1500;
          const aligned_frames = [];
          model._extract_token_timestamps = function (...args) {
            aligned_frames.push(args[2]); // num_frames
            return WhisperForConditionalGeneration.prototype._extract_token_timestamps.apply(this, args);
          };
          let outputs;
          await with_scripted_decoder(
            ({ decoder_input_ids }) => {
              const tokens = [...decoder_input_ids.map(Number), 400, 401, 402];
              // Every row's attention peaks late in the padded segment.
              const rows = tokens.length - 1;
              const data = new Float32Array(rows * frames);
              for (let r = 0; r < rows; ++r) data.fill(1, r * frames + 1000 + r * 50, r * frames + 1050 + r * 50);
              const layer = new Tensor("float32", data, [1, 1, rows, frames]);
              return { sequences: ids(tokens), cross_attentions: [Array.from({ length: decoder_layers }, () => layer)] };
            },
            async () => {
              try {
                outputs = await model.generate({
                  inputs: full([1, 80, 3000], 0.0),
                  num_frames: mel_frames,
                  return_token_timestamps: true,
                  alignment_heads: [[0, 0]],
                  max_new_tokens: 3,
                });
              } finally {
                delete model._extract_token_timestamps;
              }
            },
          );
          expect(aligned_frames).toEqual([encoder_frames]);
          // Finite, and no later than the last frame of the audio
          const last_frame_time = Math.fround((encoder_frames - 1) * 0.02);
          const timestamps = outputs.token_timestamps.tolist()[0];
          expect(timestamps.every((t) => t >= 0 && t <= last_frame_time)).toBe(true);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "the seek loop stops at the end of the audio",
        async () => {
          const { no_timestamps_token_id, eos_token_id } = model.generation_config;
          const timestamp_begin = no_timestamps_token_id + 1;
          const eos = Array.isArray(eos_token_id) ? eos_token_id[0] : eos_token_id;
          // 4 mel frames of audio in 8 frames of features. The decoder ends a segment at <|0.04|>,
          // which is mel frame 4, so the next pass would start in the padding.
          const calls = await with_scripted_decoder(
            ({ decoder_input_ids }) => ids([...decoder_input_ids.map(Number), timestamp_begin, 400, timestamp_begin + 2, timestamp_begin + 2, eos]),
            () =>
              model.generate({
                inputs: full([1, 80, 8], 0.0),
                num_frames: 4,
                return_timestamps: true,
              }),
          );
          expect(calls).toBe(1);
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Whisper token timestamps from a fixed attention", () => {
    // One layer, one alignment head and (unless a test says otherwise) no median filter: what the time
    // warping sees is the attention below.
    // Rows: <|startoftranscript|> <|en|> <|transcribe|> A B C, which predict the tokens one later:
    // the third row predicts the first word, A. Each row is given as [first frame, end frame, weight] spans.
    const extract = (rows, num_frames, total_frames = 150, median_filter_width = 1) => {
      const data = new Float32Array(rows.length * total_frames);
      rows.forEach((spans, r) => {
        for (const [from, to, weight] of spans) data.fill(weight, r * total_frames + from, r * total_frames + to);
      });
      const outputs = {
        cross_attentions: [[new Tensor("float32", data, [1, 1, rows.length, total_frames])]],
        sequences: new Tensor("int64", new BigInt64Array(rows.length + 1), [1, rows.length + 1]),
      };
      const stub = { config: { decoder_layers: 1, median_filter_width } };
      const timestamps = WhisperForConditionalGeneration.prototype._extract_token_timestamps.call(stub, outputs, [[0, 0]], num_frames, 0.02, 3);
      return Array.from(timestamps.data);
    };
    const prompt = [[[0, 150, 0.01]], [[0, 150, 0.01]]];

    it("a word after a pause starts at its peak, not in the pause", () => {
      // 1 s of silence (frames 0-49), where the row for A attends weakly, then A at 1.0 s, B at 1.4 s, C at 1.8 s.
      // Where A's run starts is frame 0; its strongest stretch starts at frame 50.
      const rows = [
        ...prompt,
        [
          [0, 50, 0.3],
          [50, 70, 1],
        ],
        [[70, 90, 1]],
        [[90, 110, 1]],
        [[110, 150, 1]],
      ];
      const [sot, lang, task, a, b, c, eot] = extract(rows, 150);
      expect([sot, lang, task]).toEqual([0, 0, 0]);
      expect(a).toBeCloseTo(0.9, 5); // 0.2 s before the middle of the strongest 11 frames
      expect(b).toBeCloseTo(1.4, 5);
      expect(c).toBeCloseTo(1.8, 5);
      expect(eot).toBeCloseTo(2.2, 5);
    });

    it("ignores a peak in the padding", () => {
      // The audio ends at frame 100 (2.0 s); after it, the last row has its strongest stretch in the padding.
      const rows = [
        ...prompt,
        [[0, 20, 1]],
        [[20, 50, 1]],
        [[50, 80, 1]],
        [
          [80, 100, 0.5],
          [120, 140, 1],
        ],
      ];
      expect(extract(rows, 150).at(-1)).toBeCloseTo(2.3, 5); // the padding, when it's included
      expect(extract(rows, 100).at(-1)).toBeCloseTo(1.6, 5); // the audio alone
    });

    it("aligns a single frame of audio instead of the whole padded segment", () => {
      const rows = [
        ...prompt,
        [[0, 20, 1]],
        [[20, 50, 1]],
        [[50, 80, 1]],
        [
          [80, 100, 0.5],
          [120, 140, 1],
        ],
      ];
      expect(extract(rows, 1)).toEqual([0, 0, 0, 0, 0, 0, 0]);
      expect(() => extract(rows, 0)).toThrow("`num_frames` must be at least 1");
    });

    it("doesn't median-filter rows too short for it", () => {
      // Three frames of audio, one word per frame. A width of 7 reflects 3 frames at each edge, so it needs
      // at least 4: shorter rows are left as they are, as in Python, rather than filtered into NaN.
      const rows = [...prompt, [[0, 1, 1]], [[1, 2, 1]], [[2, 3, 1]], [[3, 150, 1]]];
      const timestamps = extract(rows, 3, 150, 7);
      expect(timestamps).toEqual(extract(rows, 3, 150, 1));
      expect(timestamps.slice(3).map((t) => Math.round(t * 100) / 100)).toEqual([0, 0.02, 0.04, 0.04]);
    });
  });

  describe("WhisperForConditionalGeneration KV cache disposal", () => {
    // <|startoftranscript|> <|en|> <|transcribe|>; each seek pass then generates two text tokens and <|endoftext|>
    const init_tokens = [50258, 50259, 50359];
    const eos_token_id = 50257;

    // Helper function to create a model with no weights: `super.generate` and the
    // DTW step are stubbed, so only the seek loop itself runs
    function createModel() {
      const model = Object.create(WhisperForConditionalGeneration.prototype);
      model.config = { max_source_positions: 1500 };
      model.configs = { generation_config: { eos_token_id, no_timestamps_token_id: 50363, alignment_heads: [[0, 0]] } };
      model._extract_token_timestamps = (outputs) => new Tensor("float32", new Float32Array(outputs.sequences.dims[1]), outputs.sequences.dims);
      return model;
    }

    // Helper function to stub `super.generate`, returning a new KV cache for every seek pass.
    // A supplied cache is updated in place and handed back as the same object, so mirror that here.
    // `createDispose` makes each new cache's `dispose`, given the cache's index.
    function mockSuperGenerate(generated = [100n, 200n], createDispose = () => jest.fn(async () => {})) {
      const caches = [];
      jest.spyOn(PreTrainedModel.prototype, "generate").mockImplementation(async (params) => {
        const tokens = [...init_tokens.map(BigInt), ...generated, BigInt(eos_token_id)];
        const sequences = new Tensor("int64", tokens, [1, tokens.length]);
        if (!params.generation_config.return_dict_in_generate) return sequences;
        const past_key_values = params.past_key_values ?? { dispose: createDispose(caches.length) };
        caches.push(past_key_values);
        return { sequences, past_key_values };
      });
      return caches;
    }

    // Two 30-second segments of silence: 2 x 3000 mel frames
    const inputs = full([1, 80, 6000], 0.0);

    afterEach(() => {
      jest.restoreAllMocks();
    });

    it(
      "disposes the KV cache of every seek pass with token timestamps",
      async () => {
        // The first pass's disposal stays pending until released, so the second pass must wait for it
        let release;
        const released = new Promise((resolve) => (release = resolve));
        const caches = mockSuperGenerate(undefined, (index) => (index === 0 ? jest.fn(() => released) : jest.fn(async () => {})));
        const model = createModel();

        const generation = model.generate({ inputs, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true });
        for (let i = 0; i < 100 && caches[0]?.dispose.mock.calls.length !== 1; ++i) {
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        await new Promise((resolve) => setTimeout(resolve, 10));
        expect(caches[0].dispose).toHaveBeenCalledTimes(1);
        expect(PreTrainedModel.prototype.generate).toHaveBeenCalledTimes(1);

        release();
        const output = await generation;

        expect(PreTrainedModel.prototype.generate).toHaveBeenCalledTimes(2);
        expect(output.sequences.dims).toEqual([1, init_tokens.length + 5]);
        expect(caches).toHaveLength(2);
        for (const cache of caches) {
          expect(cache.dispose).toHaveBeenCalledTimes(1);
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "disposes the KV cache of a seek pass when token timestamp extraction fails",
      async () => {
        const caches = mockSuperGenerate();
        const model = createModel();
        model._extract_token_timestamps = () => {
          throw new Error("DTW failed");
        };

        await expect(model.generate({ inputs, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true })).rejects.toThrow("DTW failed");

        expect(caches).toHaveLength(1);
        expect(caches[0].dispose).toHaveBeenCalledTimes(1);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "disposes the KV cache of a seek pass that generates no tokens",
      async () => {
        const caches = mockSuperGenerate([]);
        const model = createModel();

        await model.generate({ inputs, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true });

        expect(caches).toHaveLength(1);
        expect(caches[0].dispose).toHaveBeenCalledTimes(1);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "does not dispose a caller-supplied KV cache",
      async () => {
        const caches = mockSuperGenerate();
        const supplied_past_key_values = { dispose: jest.fn(async () => {}) };
        const model = createModel();

        await model.generate({ inputs, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true, past_key_values: supplied_past_key_values });

        expect(caches).toEqual([supplied_past_key_values, supplied_past_key_values]);
        expect(supplied_past_key_values.dispose).not.toHaveBeenCalled();
      },
      MAX_TEST_EXECUTION_TIME,
    );

    describe("without the seek loop (max_new_tokens set)", () => {
      // One 30-second segment; `max_new_tokens` makes `generate` skip the seek loop
      const segment = full([1, 80, 3000], 0.0);

      it(
        "disposes and drops a KV cache the caller didn't request",
        async () => {
          const caches = mockSuperGenerate();
          const model = createModel();

          const output = await model.generate({ inputs: segment, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true, max_new_tokens: 4 });

          expect(output.token_timestamps).toBeDefined();
          expect(output.past_key_values).toBeUndefined();
          expect(caches).toHaveLength(1);
          expect(caches[0].dispose).toHaveBeenCalledTimes(1);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "disposes a KV cache the caller didn't request when token timestamp extraction fails",
        async () => {
          const caches = mockSuperGenerate();
          const model = createModel();
          model._extract_token_timestamps = () => {
            throw new Error("DTW failed");
          };

          await expect(model.generate({ inputs: segment, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true, max_new_tokens: 4 })).rejects.toThrow("DTW failed");

          expect(caches).toHaveLength(1);
          expect(caches[0].dispose).toHaveBeenCalledTimes(1);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it.each([
        ["as an argument", { return_dict_in_generate: true }],
        ["in generation_config", { generation_config: { return_dict_in_generate: true } }],
      ])(
        "returns the KV cache when the caller requests return_dict_in_generate %s",
        async (_, request) => {
          const caches = mockSuperGenerate();
          const model = createModel();

          const output = await model.generate({ inputs: segment, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true, max_new_tokens: 4, ...request });

          expect(caches).toHaveLength(1);
          expect(output.past_key_values).toBe(caches[0]);
          expect(caches[0].dispose).not.toHaveBeenCalled();
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "does not dispose a caller-supplied KV cache",
        async () => {
          mockSuperGenerate();
          const supplied_past_key_values = { dispose: jest.fn(async () => {}) };
          const model = createModel();

          const output = await model.generate({ inputs: segment, decoder_input_ids: init_tokens, return_timestamps: true, return_token_timestamps: true, max_new_tokens: 4, past_key_values: supplied_past_key_values });

          expect(output.past_key_values).toBe(supplied_past_key_values);
          expect(supplied_past_key_values.dispose).not.toHaveBeenCalled();
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    it(
      "works when each seek pass returns only the sequences",
      async () => {
        const caches = mockSuperGenerate();
        const model = createModel();

        const output = await model.generate({ inputs, decoder_input_ids: init_tokens, return_timestamps: true });

        expect(output.dims).toEqual([1, init_tokens.length + 5]);
        expect(caches).toHaveLength(0);
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });
};
