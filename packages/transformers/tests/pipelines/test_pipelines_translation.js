import { env, pipeline, TranslationPipeline, VersorMTForConditionalGeneration, Tensor } from "../../src/transformers.js";
import { jest } from "@jest/globals";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../init.js";

const PIPELINE_ID = "translation";

export default () => {
  describe("VersorMT translation", () => {
    // The tiny decoder always ranks UNK > word > EOS > BOS, and appends one FP16 cache position.
    const fixture = "nico-martin/tiny-random-versormt";
    const pair = { src_lang: "en", tgt_lang: "pl" };
    const disposed = (...tensors) => {
      for (const tensor of tensors) expect(() => tensor.data).toThrow();
    };
    let pipe, encoder, decoder;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, fixture);
      ({ encoder, decoder } = pipe.model.sessions);
    }, MAX_MODEL_LOAD_TIME);
    afterEach(() => jest.restoreAllMocks());
    afterAll(() => pipe?.dispose());

    it.each([true, false])("allows WebGPU to WASM only with CPU-backed memory (proxy=%s)", async (proxy) => {
      jest.replaceProperty(env.backends.onnx.wasm, "proxy", proxy);
      jest.replaceProperty(encoder.config, "device", "webgpu");
      jest.replaceProperty(decoder.config, "device", "wasm");
      const model = new VersorMTForConditionalGeneration(pipe.model.config, { encoder, decoder });
      const translate = new TranslationPipeline({ model, tokenizer: pipe.tokenizer, task: PIPELINE_ID });
      const run = jest.spyOn(encoder, "run");
      if (proxy) expect(await translate("word", pair)).toEqual([{ translation_text: "word word word" }]);
      else {
        await expect(translate("word", pair)).rejects.toThrow(/GPU-pinned/);
        expect(run).not.toHaveBeenCalled();
      }
    });

    it("uses the model's generate override for each nonempty passage", async () => {
      const generate = jest.spyOn(pipe.model, "generate").mockImplementation(async ({ input_ids }) => input_ids.clone());
      const generation = { max_new_tokens: 5, max_length: 1, no_repeat_ngram_size: 0 };
      expect(await pipe(["word", "", "word word"], { ...pair, ...generation })).toEqual([{ translation_text: "word" }, { translation_text: "" }, { translation_text: "word word" }]);
      expect(generate).toHaveBeenCalledTimes(2);
      expect(generate.mock.calls[0][0].languages).toBe(generate.mock.calls[1][0].languages);
      for (const [{ input_ids, languages, ...options }] of generate.mock.calls) {
        expect(options).toEqual(generation);
        disposed(input_ids, languages);
      }
    });

    it("releases inputs and generated IDs if decoding fails", async () => {
      const generate = jest.spyOn(pipe.model, "generate");
      jest.spyOn(pipe.tokenizer, "batch_decode").mockImplementationOnce(() => { throw new Error("decode failed"); });
      await expect(pipe("word", pair)).rejects.toThrow("decode failed");
      const { input_ids, languages } = generate.mock.calls[0][0];
      disposed(input_ids, languages, await generate.mock.results[0].value);
    });

    it("reuses memory and grows independent caches for concurrent passages", async () => {
      const generate = jest.spyOn(pipe.model, "generate");
      const run = decoder.run.bind(decoder);
      const lengths = new Map();
      jest.spyOn(decoder, "run").mockImplementation((feeds) => {
        if (!lengths.has(feeds.memory)) lengths.set(feeds.memory, []);
        lengths.get(feeds.memory).push(feeds.past.dims[3]);
        return run(feeds);
      });
      const long = "word ".repeat(513);
      const results = await Promise.all([pipe(long, { ...pair, max_length: 2 }), pipe("word", pair)]);
      expect(results).toEqual([[{ translation_text: "word" }], [{ translation_text: "word word word" }]]);
      expect(generate.mock.calls[0][0].input_ids.dims).toEqual([1, 512]);
      expect([...lengths.values()]).toEqual(expect.arrayContaining([[0], [0, 1, 2, 3]]));
      expect(lengths.size).toBe(2);
      await expect(pipe(long, { ...pair, truncation: false })).rejects.toThrow(/exceeds 512/);
    });

    it("counts BOS toward the cap and honors max_new_tokens and disabled trigram blocking", async () => {
      const [result] = await pipe("word", { ...pair, max_length: 1, max_new_tokens: 600, no_repeat_ngram_size: 0 });
      expect(result.translation_text.split(" ")).toHaveLength(511);
    });

    it.each([["word"], [""], [[]]])("validates options even for empty inputs: %j", async (text) => {
      const invalid = [
        { src_lang: undefined }, { tgt_lang: "xx" }, { tgt_lang: "en" }, { padding: true },
        { num_beams: 4 }, { do_sample: true }, { num_return_sequences: 2 }, { forced_bos_token_id: 1 },
        { max_length: 0 }, { max_new_tokens: -1 }, { no_repeat_ngram_size: 1.5 },
      ];
      for (const options of invalid) await expect(pipe(text, { ...pair, ...options })).rejects.toThrow(/VersorMT/);
    });

    it("skips both graphs for empty inputs and zero budgets", async () => {
      const encode = jest.spyOn(encoder, "run");
      const decode = jest.spyOn(decoder, "run");
      expect(await pipe([], pair)).toEqual([]);
      expect(await pipe("word", { ...pair, max_length: 1 })).toEqual([{ translation_text: "" }]);
      expect(await pipe("word", { ...pair, max_new_tokens: 0 })).toEqual([{ translation_text: "" }]);
      expect(encode).not.toHaveBeenCalled();
      expect(decode).not.toHaveBeenCalled();
    });

    it.each(["EOS", "no valid token"])("releases the final cache and logits on %s", async (ending) => {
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
      disposed(...Object.values(outputs), ...Object.values(spy.mock.calls[0][0]));
    });

    it("releases decoder state after an error and preserves caller-owned inputs for retry", async () => {
      const input_ids = new Tensor("int64", [3n], [1, 1]);
      const languages = new Tensor("int64", [2n, 7n], [2]);
      const firstStep = decoder.run.bind(decoder);
      const run = jest.spyOn(decoder, "run").mockImplementationOnce(firstStep).mockRejectedValueOnce(new Error("decoder failed"));
      try {
        const bos = await pipe.model.generate({ input_ids, languages, max_new_tokens: 0 });
        expect(bos.tolist()).toEqual([[1n]]);
        bos.dispose();
        await expect(pipe.model.generate({ input_ids, languages })).rejects.toThrow("decoder failed");
        expect(run).toHaveBeenCalledTimes(2);
        for (const [feeds] of run.mock.calls) disposed(...Object.values(feeds));
        const output = await pipe.model.generate({ input_ids, languages, max_new_tokens: 1 });
        expect(output.tolist()).toEqual([[1n, 3n]]);
        output.dispose();
      } finally {
        input_ids.dispose();
        languages.dispose();
      }
    });
  });

  describe.each(["fp32", "q4", "q4f16"])("VersorMT full-weight translation (%s)", (dtype) => {
    let translate;
    beforeAll(async () => {
      translate = await pipeline(PIPELINE_ID, "onnx-community/versorMT-EU10-ONNX", { dtype });
    }, 120_000); // Each graph pair downloads up to 275 MiB on cold CI runners.
    afterEach(() => jest.restoreAllMocks());
    afterAll(() => translate?.dispose());

    it("matches the greedy references", async () => {
      const batchDecode = translate.tokenizer.batch_decode.bind(translate.tokenizer);
      let ids;
      jest.spyOn(translate.tokenizer, "batch_decode").mockImplementation((output, options) => {
        ids = Array.from(output.data, Number);
        return batchDecode(output, options);
      });
      const pair = { src_lang: "en", tgt_lang: "pl" };
      const texts = ["Where is the train station?", "", "Good morning!"];
      const singles = (await Promise.all(texts.map((text) => translate(text, pair)))).flat();
      expect(singles[0]).not.toEqual(singles[2]);
      expect(await translate(texts, pair)).toEqual(singles);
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
    }, MAX_TEST_EXECUTION_TIME);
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
