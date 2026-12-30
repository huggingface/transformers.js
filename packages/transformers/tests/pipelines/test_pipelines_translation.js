import { pipeline, TranslationPipeline, VersorMTTokenizer } from "../../src/transformers.js";
import { jest } from "@jest/globals";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../init.js";

const PIPELINE_ID = "translation";

export default () => {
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

  describe("Translation (VersorMT)", () => {
    const tokenizer = new VersorMTTokenizer(
      {
        added_tokens: [],
        normalizer: null,
        pre_tokenizer: { type: "Whitespace" },
        model: { type: "WordLevel", vocab: { "<unk>": 0, hello: 1, world: 2 }, unk_token: "<unk>" },
        post_processor: null,
        decoder: null,
      },
      { languages: ["de", "en", "pl"], unk_token: "<unk>", pad_token: "<unk>", model_max_length: 8 },
    );
    const generate = jest.fn(async ({ input_ids }) => input_ids);
    const pipe = new TranslationPipeline({ task: PIPELINE_ID, tokenizer, model: { config: {}, generate } });
    const languages = { src_lang: "en", tgt_lang: "pl" };

    it("passes the source and target languages to the model", async () => {
      expect(await pipe(["hello world", "hello"], languages)).toHaveLength(2);

      const [model_kwargs] = generate.mock.calls.at(-1);
      expect(model_kwargs.languages.tolist()).toEqual([1n, 2n]);
      expect(model_kwargs.input_ids.tolist()).toEqual([
        [1n, 2n],
        [1n, 0n],
      ]);
      expect(model_kwargs.attention_mask.tolist()).toEqual([
        [1n, 1n],
        [1n, 0n],
      ]);
    });

    it("generates up to the maximum length", async () => {
      await pipe("hello", languages);
      expect(generate.mock.calls.at(-1)[0].max_new_tokens).toBe(7);
      await pipe("hello", { ...languages, max_new_tokens: 100 });
      expect(generate.mock.calls.at(-1)[0].max_new_tokens).toBe(7);
      await pipe("hello", { ...languages, max_new_tokens: 5 });
      expect(generate.mock.calls.at(-1)[0].max_new_tokens).toBe(5);
    });

    it("translates empty texts to empty texts", async () => {
      const calls = generate.mock.calls.length;
      expect(await pipe(["", " "], languages)).toEqual([{ translation_text: "" }, { translation_text: "" }]);
      expect(generate).toHaveBeenCalledTimes(calls);
    });

    it("throws for invalid languages", async () => {
      const message = "must be two different languages";
      await expect(pipe("hello")).rejects.toThrow(message);
      await expect(pipe("hello", { src_lang: "en", tgt_lang: "xx" })).rejects.toThrow(message);
      await expect(pipe("hello", { src_lang: "en", tgt_lang: "en" })).rejects.toThrow(message);
    });
  });
};
