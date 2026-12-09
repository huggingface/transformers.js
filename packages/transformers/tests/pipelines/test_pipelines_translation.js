import { pipeline, TranslationPipeline, VersorMTForConditionalGeneration, ModelRegistry, Tensor } from "../../src/transformers.js";
import { fileURLToPath } from "node:url";
import { jest } from "@jest/globals";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../init.js";

const PIPELINE_ID = "translation";

export default () => {
  describe("VersorMT translation", () => {
    // The tiny decoder always ranks UNK > word > EOS > BOS, and appends one FP16 cache position.
    const fixture = fileURLToPath(new URL("../fixtures/versormt", import.meta.url));
    const pair = { src_lang: "en", tgt_lang: "pl" };
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, fixture, { local_files_only: true });
    });
    afterEach(() => jest.restoreAllMocks());
    afterAll(() => pipe?.dispose());

    it("runs each nonempty passage separately, feeding back the same memory and growing FP16 cache", async () => {
      expect(pipe.model).toBeInstanceOf(VersorMTForConditionalGeneration);
      const { encoder, decoder } = pipe.model.sessions;
      const encode = encoder.run.bind(encoder);
      const sources = [];
      jest.spyOn(encoder, "run").mockImplementation((feeds) => {
        sources.push([feeds.input_ids.dims[1], Array.from(feeds.languages.data, Number)]);
        return encode(feeds);
      });
      const decode = decoder.run.bind(decoder);
      const lengths = [];
      let memory;
      jest.spyOn(decoder, "run").mockImplementation((feeds) => {
        const length = feeds.past.dims[3];
        if (length === 0) memory = feeds.memory;
        expect(feeds.memory).toBe(memory);
        expect(feeds.past.type).toBe("float16");
        lengths.push(length);
        return decode(feeds);
      });
      expect(await pipe([], pair)).toEqual([]);
      expect(await pipe(["word", "", "word ".repeat(513)], pair)).toEqual([{ translation_text: "word word word" }, { translation_text: "" }, { translation_text: "word word word" }]);
      expect(await pipe("word", { src_lang: "pl", tgt_lang: "en", max_length: 2 })).toEqual([{ translation_text: "word" }]);
      expect(sources).toEqual([
        [1, [2, 7]],
        [512, [2, 7]],
        [1, [7, 2]],
      ]);
      expect(lengths).toEqual([0, 1, 2, 3, 0, 1, 2, 3, 0]);
    });

    it("honors output length precedence and the n-gram override", async () => {
      expect(await pipe("word", { ...pair, max_length: 1, max_new_tokens: 4, no_repeat_ngram_size: 0 })).toEqual([{ translation_text: "word word word word" }]);
      expect(await pipe("word", { ...pair, max_length: 1 })).toEqual([{ translation_text: "" }]);
      const [capped] = await pipe("word", { ...pair, max_new_tokens: 600, no_repeat_ngram_size: 0 });
      expect(capped.translation_text.split(" ")).toHaveLength(511); // BOS counts toward the 512-token limit.
    });

    it.each([{}, { src_lang: "en" }, { ...pair, tgt_lang: "xx" }, { ...pair, src_lang: "pl" }])("rejects invalid languages %o", async (options) => {
      await expect(pipe("word", options)).rejects.toThrow(/src_lang and tgt_lang/);
    });
    it.each([{ num_beams: 4 }, { do_sample: true }, { num_return_sequences: 2 }, { forced_bos_token_id: 1 }])("rejects unsupported generation %o", async (options) => {
      await expect(pipe("word", { ...pair, ...options })).rejects.toThrow(/VersorMT/);
    });
    it("rejects source overflow when truncation is disabled", async () => {
      await expect(pipe("word ".repeat(513), { ...pair, truncation: false })).rejects.toThrow(/exceeds 512/);
    });

    it("releases decoder state after an error and preserves caller-owned inputs for retry", async () => {
      const input_ids = new Tensor("int64", [3n], [1, 1]);
      const languages = new Tensor("int64", [2n, 7n], [2]);
      const run = jest.spyOn(pipe.model.sessions.decoder, "run").mockRejectedValueOnce(new Error("decoder failed"));
      try {
        await expect(pipe.model.generate({ input_ids, languages })).rejects.toThrow("decoder failed");
        const [{ memory, past, token }] = run.mock.calls[0];
        for (const tensor of [memory, past, token]) expect(() => tensor.data).toThrow();
        const output = await pipe.model.generate({ input_ids, languages, max_new_tokens: 1 });
        expect(output.tolist()).toEqual([[1n, 3n]]);
        output.dispose();
      } finally {
        input_ids.dispose();
        languages.dispose();
      }
    });

    it("releases the loaded graph if its companion fails to load", async () => {
      const release = jest.spyOn(Object.getPrototypeOf(pipe.model.sessions.decoder), "release");
      // The fixture only ships q4f16; the decoder loads while the fp32 encoder is missing.
      await expect(VersorMTForConditionalGeneration.from_pretrained(fixture, { local_files_only: true, dtype: { encoder: "fp32", decoder: "q4f16" } })).rejects.toThrow();
      expect(release).toHaveBeenCalledTimes(1);
    });

    it.each(["fp32", "q4", "q4f16"])("discovers the conversion's %s graph pair and sidecars", async (dtype) => {
      const config = {
        ...pipe.model.config,
        "transformers.js_config": {
          use_external_data_format: {
            "encoder_q4.onnx": 1,
            "decoder_q4.onnx": 1,
            "encoder_q4f16.onnx": 1,
            "decoder_q4f16.onnx": 1,
          },
        },
      };
      const graphs = ["encoder", "decoder"].flatMap((name) => (dtype === "fp32" ? [`onnx/${name}.onnx`] : [`onnx/${name}_${dtype}.onnx`, `onnx/${name}_${dtype}.onnx_data`]));
      expect(await ModelRegistry.get_model_files(fixture, { config, dtype })).toEqual(["config.json", ...graphs]);
    });
  });

  const localModel = process.env.VERSORMT_MODEL_PATH;
  (localModel ? describe : describe.skip)("VersorMT full-weight translation", () => {
    it.each(["fp32", "q4", "q4f16"])(
      "matches the greedy references with %s",
      async (dtype) => {
        const translate = await pipeline(PIPELINE_ID, localModel, { dtype, local_files_only: true });
        try {
          for (const [text, src_lang, tgt_lang, translation_text] of [
            ["Where is the train station?", "en", "pl", "Gdzie jest stacja kolejowa?"],
            ["Guten Morgen!", "de", "en", "Good morning!"],
            ["Καλημέρα!", "el", "fr", "Bonjour !"],
          ]) {
            expect(await translate(text, { src_lang, tgt_lang })).toEqual([{ translation_text }]);
          }
        } finally {
          await translate.dispose();
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );
  });

  describe("Translation", () => {
    const model_id = "Xenova/tiny-random-M2M100ForConditionalGeneration";

    /** @type {TranslationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
    }, MAX_MODEL_LOAD_TIME);

    it("should be an instance of TranslationPipeline", () => {
      expect(pipe).toBeInstanceOf(TranslationPipeline);
    });

    describe("batch_size=1", () => {
      it(
        "default",
        async () => {
          const text = "जीवन एक चॉकलेट बॉक्स की तरह है।";
          const output = await pipe(text, {
            src_lang: "hi",
            tgt_lang: "fr",
            max_new_tokens: 5,
          });
          const target = [{ translation_text: "Slovenska төсли төсли төсли" }];
          expect(output).toEqual(target);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "tokenizer options",
        async () => {
          const build_spy = jest.spyOn(pipe.tokenizer, "_build_translation_inputs");
          const generate_spy = jest.spyOn(pipe.model, "generate");

          const text = "जीवन एक चॉकलेट बॉक्स की तरह है।";
          const output = await pipe(text, {
            src_lang: "hi",
            tgt_lang: "fr",
            max_new_tokens: 5,
            truncation: false,
          });
          expect(output).toEqual([{ translation_text: "Slovenska төсли төсли төсли" }]);

          const [, tokenizer_options, generate_kwargs] = build_spy.mock.calls.at(-1);
          expect(tokenizer_options).toEqual({ padding: true, truncation: false });
          expect(generate_kwargs).toMatchObject({ src_lang: "hi", tgt_lang: "fr" });
          expect(generate_kwargs).not.toHaveProperty("truncation");

          const [model_kwargs] = generate_spy.mock.calls.at(-1);
          expect(model_kwargs).not.toHaveProperty("truncation");
          expect(model_kwargs.forced_bos_token_id).toBe(pipe.tokenizer.convert_tokens_to_ids("__fr__"));

          build_spy.mockRestore();
          generate_spy.mockRestore();
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Translation (Marian model, target language codes)", () => {
    const model_id = "Xenova/opus-mt-en-ROMANCE";

    /** @type {TranslationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, model_id, { dtype: "q8" });
    }, MAX_MODEL_LOAD_TIME);

    it("should be an instance of TranslationPipeline", () => {
      expect(pipe).toBeInstanceOf(TranslationPipeline);
    });

    describe("batch_size=1", () => {
      it(
        "translates into the language given by the language code",
        async () => {
          const text = "Hello, how are you?";
          expect(await pipe(`>>fr<< ${text}`)).toEqual([{ translation_text: "Bonjour, comment allez-vous?" }]);
          expect(await pipe(`>>es<< ${text}`)).toEqual([{ translation_text: "Hola, ¿cómo estás?" }]);
          expect(await pipe(`>>it<< ${text}`)).toEqual([{ translation_text: "Ciao, come stai?" }]);
          expect(await pipe(`>>pt<< ${text}`)).toEqual([{ translation_text: "Olá, como está?" }]);
        },
        MAX_TEST_EXECUTION_TIME,
      );
    });

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
