import { WhisperTokenizer, WhisperForConditionalGeneration, Tensor, full } from "../../../src/transformers.js";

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

    describe("token timestamps from a fixed attention", () => {
      // One layer, one alignment head, no median filter: what the time warping sees is the attention below.
      // Rows: <|startoftranscript|> <|en|> <|transcribe|> A B C, which predict the tokens one later:
      // the third row predicts the first word, A. Each row is given as [first frame, end frame, weight] spans.
      const extract = (rows, num_frames, total_frames = 150) => {
        const data = new Float32Array(rows.length * total_frames);
        rows.forEach((spans, r) => {
          for (const [from, to, weight] of spans) data.fill(weight, r * total_frames + from, r * total_frames + to);
        });
        const outputs = {
          cross_attentions: [[new Tensor("float32", data, [1, 1, rows.length, total_frames])]],
          sequences: new Tensor("int64", new BigInt64Array(rows.length + 1), [1, rows.length + 1]),
        };
        const stub = { config: { decoder_layers: 1, median_filter_width: 1 } };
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
    });

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
