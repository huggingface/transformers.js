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

    it("directs callable and forward users to generate", async () => {
      await expect(pipe.model({})).rejects.toThrow(/Use generate/);
      await expect(pipe.model.forward({})).rejects.toThrow(/Use generate/);
    });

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
      for (const input of ["word", "", []]) {
        await expect(pipe(input, { ...pair, ...options })).rejects.toThrow(/VersorMT/);
      }
    });
    it("rejects source overflow when truncation is disabled", async () => {
      await expect(pipe("word ".repeat(513), { ...pair, truncation: false })).rejects.toThrow(/exceeds 512/);
    });

    it.each([{ max_new_tokens: 0, max_length: 9 }, { max_length: 1 }])("returns BOS without running either graph for %o", async (options) => {
      const encode = jest.spyOn(pipe.model.sessions.encoder, "run");
      const decode = jest.spyOn(pipe.model.sessions.decoder, "run");
      const input_ids = new Tensor("int64", [3n], [1, 1]);
      const languages = new Tensor("int64", [2n, 7n], [2]);
      try {
        const output = await pipe.model.generate({ input_ids, languages, ...options });
        expect(output.tolist()).toEqual([[1n]]);
        output.dispose();
        expect(encode).not.toHaveBeenCalled();
        expect(decode).not.toHaveBeenCalled();
      } finally {
        input_ids.dispose();
        languages.dispose();
      }
    });

    it.each(["EOS", "no valid token"])("releases the final cache and logits on %s", async (ending) => {
      const decoder = pipe.model.sessions.decoder;
      const run = decoder.run.bind(decoder);
      let outputs;
      const spy = jest.spyOn(decoder, "run").mockImplementationOnce(async (feeds) => {
        outputs = await run(feeds);
        const scores = outputs.logits.data;
        scores.fill(scores instanceof Uint16Array ? 0xfc00 : -Infinity);
        if (ending === "EOS") scores[2] = 0;
        return outputs;
      });
      if (ending === "EOS") {
        expect(await pipe("word", pair)).toEqual([{ translation_text: "" }]);
      } else {
        await expect(pipe("word", pair)).rejects.toThrow(/No valid VersorMT continuation/);
      }
      expect(spy).toHaveBeenCalledTimes(1);
      for (const tensor of [...Object.values(outputs), ...Object.values(spy.mock.calls[0][0])]) expect(() => tensor.data).toThrow();
    });

    it("keeps simultaneous requests' cache lengths and stopping conditions independent", async () => {
      const decoder = pipe.model.sessions.decoder;
      const run = decoder.run.bind(decoder);
      const lengths = new Map();
      jest.spyOn(decoder, "run").mockImplementation((feeds) => {
        if (!lengths.has(feeds.memory)) lengths.set(feeds.memory, []);
        lengths.get(feeds.memory).push(feeds.past.dims[3]);
        return run(feeds);
      });
      expect(await Promise.all([pipe("word", { ...pair, max_new_tokens: 1 }), pipe("word word", { src_lang: "pl", tgt_lang: "en" })])).toEqual([[{ translation_text: "word" }], [{ translation_text: "word word word" }]]);
      expect([...lengths.values()]).toEqual(expect.arrayContaining([[0], [0, 1, 2, 3]]));
      expect(lengths.size).toBe(2);
    });

    it("releases decoder state after an error and preserves caller-owned inputs for retry", async () => {
      const input_ids = new Tensor("int64", [3n], [1, 1]);
      const languages = new Tensor("int64", [2n, 7n], [2]);
      const decoder = pipe.model.sessions.decoder;
      const firstStep = decoder.run.bind(decoder);
      const run = jest.spyOn(decoder, "run").mockImplementationOnce(firstStep).mockRejectedValueOnce(new Error("decoder failed"));
      try {
        await expect(pipe.model.generate({ input_ids, languages })).rejects.toThrow("decoder failed");
        expect(run).toHaveBeenCalledTimes(2);
        for (const [feeds] of run.mock.calls) {
          for (const tensor of Object.values(feeds)) expect(() => tensor.data).toThrow();
        }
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

    it("preserves the missing encoder error if releasing the decoder throws synchronously", async () => {
      const prototype = Object.getPrototypeOf(pipe.model.sessions.decoder);
      const originalRelease = prototype.release;
      const release = jest.spyOn(prototype, "release").mockImplementationOnce(() => {
        throw new Error("release failed");
      });
      try {
        await expect(VersorMTForConditionalGeneration.from_pretrained(fixture, { local_files_only: true, dtype: { encoder: "fp32", decoder: "q4f16" } })).rejects.toThrow(/encoder\.onnx/);
        expect(release).toHaveBeenCalledTimes(1);
      } finally {
        for (const session of release.mock.contexts) await originalRelease.call(session);
      }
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

  it(
    "translates English to Polish with the published VersorMT model",
    async () => {
      const translate = await pipeline(PIPELINE_ID, "onnx-community/versorMT-EU10-ONNX", { dtype: "q4f16" });
      try {
        expect(await translate("Where is the train station?", { src_lang: "en", tgt_lang: "pl" })).toEqual([{ translation_text: "Gdzie jest stacja kolejowa?" }]);
      } finally {
        await translate.dispose();
      }
    },
    MAX_TEST_EXECUTION_TIME,
  );

  const localModel = process.env.VERSORMT_MODEL_PATH;
  (localModel ? describe : describe.skip)("VersorMT full-weight translation", () => {
    it.each(["fp32", "q4", "q4f16"])(
      "matches the greedy references with %s",
      async (dtype) => {
        const translate = await pipeline(PIPELINE_ID, localModel, { dtype, local_files_only: true });
        const batchDecode = translate.tokenizer.batch_decode.bind(translate.tokenizer);
        let ids;
        const decode = jest.spyOn(translate.tokenizer, "batch_decode").mockImplementation((output, options) => {
          ids = Array.from(output.data, Number);
          return batchDecode(output, options);
        });
        try {
          for (const [text, src_lang, tgt_lang, translation_text, expectedIds] of [
            ["Where is the train station?", "en", "pl", "Gdzie jest stacja kolejowa?", [1, 62532, 203, 71860, 81168, 103, 2]],
            ["Guten Morgen!", "de", "en", "Good morning!", [1, 8564, 16376, 239, 2]],
            ["Καλημέρα!", "el", "fr", "Bonjour !", [1, 62695, 1238, 2]],
            ["We left home early this morning because we wanted to catch the first train to the city.", "en", "fr", "Nous sommes partis de chez nous tôt ce matin parce que nous voulions attraper le premier train pour la ville.", [1, 1863, 7101, 37048, 5, 3412, 612, 27806, 162, 19162, 7184, 19, 612, 7394, 31716, 6, 266, 25167, 64, 37, 1401, 6140, 157, 10, 1963, 4, 2]],
          ]) {
            const references = [{ translation_text, ids: expectedIds }];
            if (dtype === "q4f16" && tgt_lang === "fr" && src_lang === "en") {
              // Same weights, Linux arm64 ORT CPU: raw greedy decoding chooses "prendre" instead of "attraper".
              references.push({
                translation_text: "Nous sommes partis de chez nous tôt ce matin parce que nous voulions prendre le premier train pour la ville.",
                ids: [1, 1863, 7101, 37048, 5, 3412, 612, 27806, 162, 19162, 7184, 19, 612, 7394, 31716, 6, 4225, 37, 1401, 6140, 157, 10, 1963, 4, 2],
              });
            }
            const [result] = await translate(text, { src_lang, tgt_lang });
            expect(references).toContainEqual({ ...result, ids });
          }
        } finally {
          decode.mockRestore();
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
