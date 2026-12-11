import { jest } from "@jest/globals";

import { VoxtralRealtimeForConditionalGeneration, VoxtralRealtimeProcessor, Tensor, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList } from "../../../src/transformers.js";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  describe("VoxtralRealtimeForConditionalGeneration", () => {
    const model_id = "onnx-internal-testing/tiny-random-VoxtralRealtimeForConditionalGeneration";

    /** @type {VoxtralRealtimeForConditionalGeneration} */
    let model;
    /** @type {VoxtralRealtimeProcessor} */
    let processor;

    beforeAll(async () => {
      model = await VoxtralRealtimeForConditionalGeneration.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      processor = await VoxtralRealtimeProcessor.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    // Helper: a list holding one item (the lists' constructor takes no items)
    function listOf(list, item) {
      list.push(item);
      return list;
    }

    // Helper: generate a 1-second 440Hz sine wave
    function syntheticAudio() {
      const audio = new Float32Array(16000);
      for (let i = 0; i < audio.length; ++i) {
        audio[i] = Math.sin((2 * Math.PI * 440 * i) / 16000) * 0.5;
      }
      return audio;
    }

    // Helper: build input_features generator using the processor's __call__ API
    async function* buildInputFeaturesGenerator(audio) {
      const { hop_length, n_fft } = processor.feature_extractor.config;
      const win_half = Math.floor(n_fft / 2);

      // First chunk
      const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
      yield first_chunk.input_features;

      // Subsequent chunks
      let mel_frame_idx = processor.num_mel_frames_first_audio_chunk;
      let start_idx = mel_frame_idx * hop_length - win_half;

      while (start_idx + processor.num_samples_per_audio_chunk < audio.length) {
        const end_idx = start_idx + processor.num_samples_per_audio_chunk;
        const chunk = await processor(audio.slice(start_idx, end_idx), { is_streaming: true, is_first_audio_chunk: false });
        yield chunk.input_features;

        mel_frame_idx += processor.audio_length_per_tok;
        start_idx = mel_frame_idx * hop_length - win_half;
      }
    }

    it(
      "streaming generation",
      async () => {
        const audio = syntheticAudio();

        // Get input_ids from first chunk call
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });

        const outputs = await model.generate({
          input_ids: first_chunk.input_ids,
          input_features: buildInputFeaturesGenerator(audio),
          max_new_tokens: 10,
        });

        expect(outputs.tolist()).toEqual([
          [
            /* Input (39 tokens: BOS + 38 STREAMING_PAD) */
            1n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            32n,
            /* Generated */
            28478n,
            28478n,
            28478n,
            28478n,
            28478n,
            28478n,
            /* No token for the step after: the audio ran out */
          ],
        ]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "streaming generation with delayed chunks",
      async () => {
        const audio = syntheticAudio();

        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });

        // Simulate receiving chunks with 100ms delays
        async function* delayedChunks() {
          for await (const chunk of buildInputFeaturesGenerator(audio)) {
            await new Promise((r) => setTimeout(r, 100));
            yield chunk;
          }
        }

        const outputs = await model.generate({
          input_ids: first_chunk.input_ids,
          input_features: delayedChunks(),
          max_new_tokens: 10,
        });

        // Same output as without delays — generation is deterministic
        expect(outputs.tolist()).toEqual([[1n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 32n, 28478n, 28478n, 28478n, 28478n, 28478n, 28478n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "stops on the last step that had audio, without a token for the next one",
      async () => {
        const audio = syntheticAudio();
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
        const decoder_run = jest.spyOn(model.sessions["decoder_model_merged"], "run");
        try {
          const outputs = await model.generate({
            input_ids: first_chunk.input_ids,
            input_features: buildInputFeaturesGenerator(audio),
            max_new_tokens: 100,
          });

          // 1 s of audio is 44 audio tokens. The prefill consumes 39 of them and samples the first token,
          // the next five consume one each, and the step after that has no audio left: generation stops
          // there, without decoding it and without a token for it.
          const generated = outputs.tolist()[0].slice(first_chunk.input_ids.dims[1]);
          expect(generated).toHaveLength(6);
          expect(generated.every((id) => id === 28478n)).toBe(true);
          expect(decoder_run).toHaveBeenCalledTimes(generated.length);
        } finally {
          decoder_run.mockRestore();
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "keeps the audio-only step away from processors, the stopping criterion and the streamer",
      async () => {
        const audio = syntheticAudio();
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
        const prompt_len = first_chunk.input_ids.dims[1];

        async function run(generation_config) {
          const processor_calls = [];
          const criterion_ids = [];
          const decoding = new (class extends LogitsProcessor {
            _call(input_ids, logits) {
              // A copy: the loop appends to these arrays in place.
              processor_calls.push(input_ids.map((ids) => [...ids]));
              return logits;
            }
          })();
          const criterion = new (class extends StoppingCriteria {
            _call(input_ids) {
              criterion_ids.push(input_ids.map((ids) => [...ids]));
              return input_ids.map(() => false);
            }
          })();

          const streamed = [];
          let ends = 0;
          let put_after_end = false;
          const streamer = {
            put: (ids) => {
              if (ends) put_after_end = true;
              streamed.push(...ids[0]);
            },
            end: () => {
              ++ends;
            },
          };

          const decoder_run = jest.spyOn(model.sessions["decoder_model_merged"], "run");
          let outputs;
          let decoder_calls;
          try {
            outputs = await model.generate({
              input_ids: first_chunk.input_ids,
              input_features: buildInputFeaturesGenerator(audio),
              max_new_tokens: 100,
              generation_config,
              logits_processor: listOf(new LogitsProcessorList(), decoding),
              stopping_criteria: listOf(new StoppingCriteriaList(), criterion),
              streamer,
            });
            decoder_calls = decoder_run.mock.calls.length;
          } finally {
            decoder_run.mockRestore();
          }
          return {
            sequence: outputs.tolist()[0],
            generated: outputs.tolist()[0].slice(prompt_len),
            decoder_calls,
            processor_calls,
            criterion_ids,
            streamed,
            ends,
            put_after_end,
          };
        }

        // The same contract with EOS stopping configured, disabled, and naming no token.
        for (const generation_config of [undefined, { eos_token_id: null }, { eos_token_id: [] }]) {
          const result = await run(generation_config);
          const { generated } = result;

          // No processor call and no criterion call for the step whose audio ran out: these
          // counts are the decoder's. A processor runs before sampling, so the last one sees
          // the result without its final token; a criterion runs after, so it sees the result.
          expect(result.processor_calls).toHaveLength(result.decoder_calls);
          expect(result.criterion_ids).toHaveLength(result.decoder_calls);
          expect(result.processor_calls.at(-1)).toEqual([result.sequence.slice(0, -1)]);
          expect(result.criterion_ids.at(-1)).toEqual([result.sequence]);

          // The streamer gets the prompt and then exactly the returned tokens, and is closed once.
          expect(result.streamed).toEqual([...first_chunk.input_ids.tolist()[0], ...generated]);
          expect(result.ends).toBe(1);
          expect(result.put_after_end).toBe(false);
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "does not add a token for an eos_token_id this call names",
      async () => {
        const audio = syntheticAudio();
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
        const prompt_len = first_chunk.input_ids.dims[1];

        async function run(extra) {
          const outputs = await model.generate({
            input_ids: first_chunk.input_ids,
            input_features: buildInputFeaturesGenerator(audio),
            max_new_tokens: 100,
            ...extra,
          });
          return outputs.tolist()[0].slice(prompt_len);
        }

        // A named end-of-sequence token cannot be reported for a step the decoder never ran:
        // the audio ends the same way whichever token this call would have ended on.
        const plain = await run({});
        expect(await run({ eos_token_id: 3 })).toEqual(plain);
        expect(await run({ generation_config: { eos_token_id: 4 } })).toEqual(plain);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "does not decode an audio-less step to satisfy min_new_tokens",
      async () => {
        const audio = syntheticAudio();
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });

        async function run(extra) {
          const outputs = await model.generate({
            input_ids: first_chunk.input_ids,
            input_features: buildInputFeaturesGenerator(audio),
            max_new_tokens: 100,
            min_new_tokens: 20,
            ...extra,
          });
          return outputs.tolist()[0].slice(first_chunk.input_ids.dims[1]);
        }

        // Past the six tokens this audio yields the minimum cannot be met, and the audio
        // ending stops generation anyway. Sampling reads the same stop: it is not a token.
        expect(await run({})).toHaveLength(6);
        expect(await run({ do_sample: true, temperature: 0.8 })).toHaveLength(6);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "generates when max_new_tokens comes first",
      async () => {
        const audio = syntheticAudio();
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });

        // A call that stops on `max_new_tokens` with audio to spare never reaches the
        // step whose audio ran out.
        const outputs = await model.generate({
          input_ids: first_chunk.input_ids,
          input_features: buildInputFeaturesGenerator(audio),
          max_new_tokens: 1,
          generation_config: { eos_token_id: null },
        });

        const generated = outputs.tolist()[0].slice(first_chunk.input_ids.dims[1]);
        expect(generated).toHaveLength(1);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "return_dict_in_generate keeps the same sequence, and the cache is released",
      async () => {
        const audio = syntheticAudio();
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
        const prompt_len = first_chunk.input_ids.dims[1];

        const generated = (
          await model.generate({
            input_ids: first_chunk.input_ids,
            input_features: buildInputFeaturesGenerator(audio),
            max_new_tokens: 100,
          })
        )
          .tolist()[0]
          .slice(prompt_len);

        const dict = await model.generate({
          input_ids: first_chunk.input_ids,
          input_features: buildInputFeaturesGenerator(audio),
          max_new_tokens: 100,
          return_dict_in_generate: true,
        });
        try {
          expect(dict.sequences.tolist()[0].slice(prompt_len)).toEqual(generated);
          // The last generated token is never fed back, so the cache covers
          // every position except that one: prompt + generated - 1.
          expect(dict.past_key_values.get_seq_length()).toBe(prompt_len + generated.length - 1);
        } finally {
          await dict.past_key_values?.dispose();
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "returns the prompt alone when the audio is empty",
      async () => {
        const audio = syntheticAudio();
        const first_chunk = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
        const prompt = first_chunk.input_ids.tolist()[0];

        async function* noMoreChunks() {
          // The first read already finds the stream exhausted.
          yield* [];
        }

        const streamed = [];
        let ends = 0;
        const outputs = await model.generate({
          input_ids: first_chunk.input_ids,
          input_features: noMoreChunks(),
          max_new_tokens: 100,
          streamer: {
            put: (ids) => {
              streamed.push(...ids[0]);
            },
            end: () => {
              ++ends;
            },
          },
        });

        // There is no audio for even the prompt's positions: nothing is decoded, the
        // result is the prompt, and the streamer receives it and is closed once.
        expect(outputs.tolist()).toEqual([prompt]);
        expect(streamed).toEqual(prompt);
        expect(ends).toBe(1);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "forward without generate (no encoder state)",
      async () => {
        const input_ids = new Tensor("int64", [1n, 32n, 32n], [1, 3]);
        const attention_mask = new Tensor("int64", [1n, 1n, 1n], [1, 3]);

        const outputs = await model.forward({ input_ids, attention_mask, past_key_values: null });
        expect(outputs.logits.dims).toEqual([1, 3, expect.any(Number)]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
