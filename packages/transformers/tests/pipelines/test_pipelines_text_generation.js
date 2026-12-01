import { pipeline, TextGenerationPipeline, DynamicCache, Tensor } from "../../src/transformers.js";
import { jest } from "@jest/globals";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../init.js";

const PIPELINE_ID = "text-generation";

export default () => {
  describe("Text Generation", () => {
    const model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM";

    /** @type {TextGenerationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
    }, MAX_MODEL_LOAD_TIME);

    it("should be an instance of TextGenerationPipeline", () => {
      expect(pipe).toBeInstanceOf(TextGenerationPipeline);
    });

    describe("batch_size=1", () => {
      const text_input = "hello";
      const generated_text_target = "erdingsdelete mely";
      const text_target = [{ generated_text: text_input + generated_text_target }];
      const new_text_target = [{ generated_text: generated_text_target }];

      const chat_input = [
        { role: "system", content: "a" },
        { role: "user", content: "b" },
      ];
      const chat_target = [
        {
          generated_text: [
            { role: "system", content: "a" },
            { role: "user", content: "b" },
            { role: "assistant", content: " Southern abund Load" },
          ],
        },
      ];

      it(
        "text input (single)",
        async () => {
          const output = await pipe(text_input, { max_new_tokens: 3 });
          expect(output).toEqual(text_target);
        },
        MAX_TEST_EXECUTION_TIME,
      );
      it(
        "text input (list)",
        async () => {
          const output = await pipe([text_input], { max_new_tokens: 3 });
          expect(output).toEqual([text_target]);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "text input (single) - return_full_text=false",
        async () => {
          const output = await pipe(text_input, { max_new_tokens: 3, return_full_text: false });
          expect(output).toEqual(new_text_target);
        },
        MAX_TEST_EXECUTION_TIME,
      );
      it(
        "text input (list) - return_full_text=false",
        async () => {
          const output = await pipe([text_input], { max_new_tokens: 3, return_full_text: false });
          expect(output).toEqual([new_text_target]);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "chat input (single)",
        async () => {
          const output = await pipe(chat_input, { max_new_tokens: 3 });
          expect(output).toEqual(chat_target);
        },
        MAX_TEST_EXECUTION_TIME,
      );
      it(
        "chat input (list)",
        async () => {
          const output = await pipe([chat_input], { max_new_tokens: 3 });
          expect(output).toEqual([chat_target]);
        },
        MAX_TEST_EXECUTION_TIME,
      );

      it(
        "chat input forwards top-level tools",
        async () => {
          const tools = [
            {
              name: "get_weather",
              description: "Get the weather in a city",
              parameter_definitions: {
                location: {
                  description: "City and country",
                  type: "str",
                  required: true,
                },
              },
            },
          ];

          const spy = jest.spyOn(pipe.tokenizer, "apply_chat_template");
          await pipe(chat_input, {
            max_new_tokens: 3,
            do_sample: false,
            tools,
          });

          const [, options] = spy.mock.calls.at(-1);
          expect(options.tools).toEqual(tools);
          expect(options.add_generation_prompt).toBe(true);
          spy.mockRestore();
        },
        MAX_TEST_EXECUTION_TIME,
      );

      describe("response templates", () => {
        // This model's chat prompt ends with "[/INST]" (Llama 2 style)
        const template = (fields) => ({ defaults: { role: "assistant" }, start_anchor: "[/INST]", fields });
        const ids = (text) => pipe.tokenizer.encode(text, { add_special_tokens: false });
        /** @type {number} */
        let eos;
        beforeAll(() => {
          eos = [pipe.model.generation_config.eos_token_id].flat()[0];
        });

        /** Run `fn` with tokenizer attributes (e.g. `response_template`) temporarily overridden. */
        const with_tokenizer = async (overrides, fn) => {
          const original = Object.fromEntries(Object.keys(overrides).map((key) => [key, pipe.tokenizer[key]]));
          Object.assign(pipe.tokenizer, overrides);
          try {
            return await fn();
          } finally {
            Object.assign(pipe.tokenizer, original);
          }
        };
        /** Make `generate` return each prompt followed by the given token ids, one suffix per row. */
        const mock_generate = (...suffixes) =>
          jest.spyOn(pipe.model, "generate").mockImplementation(async ({ input_ids }) => {
            const rows = input_ids.tolist().map((row, i) => [...row, ...suffixes[i].map(BigInt)]);
            return new Tensor("int64", BigInt64Array.from(rows.flat()), [rows.length, rows[0].length]);
          });
        afterEach(() => jest.restoreAllMocks());

        it(
          "plain text input is never parsed",
          async () => {
            const parse = jest.spyOn(pipe.tokenizer, "parse_response");
            await with_tokenizer({ response_template: template({ content: {} }) }, async () => {
              expect(await pipe(text_input, { max_new_tokens: 3, return_full_text: false })).toEqual(new_text_target);
            });
            expect(parse).not.toHaveBeenCalled();
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it(
          "chat input is parsed with the response template, using the prompt as prefix",
          async () => {
            // When the chat template pre-writes the start of the assistant message (here, an
            // opening <think> block), the pipeline must pass the prompt to `parse_response` as
            // `prefix` so that generated text is correctly routed into the prefilled region.
            const chat_template = "{% for message in messages %}" + "{{ '<|im_start|>' + message['role'] + '\n' + (message['content'] | default('')) + '<|im_end|>' + '\n' }}" + "{% endfor %}" + "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n' }}{% endif %}";
            const response_template = {
              defaults: { role: "assistant" },
              start_anchor: "<|im_start|>assistant\n",
              fields: {
                reasoning_content: { open: "<think>", close: "</think>", content: "text" },
                content: { close: "<|im_end|>", content: "text" },
              },
            };
            const tools = [{ type: "function", function: { name: "set_alarm", parameters: { type: "object", properties: { hour: { type: "integer" } } } } }];
            const parse = jest.spyOn(pipe.tokenizer, "parse_response");
            await with_tokenizer({ chat_template, response_template }, async () => {
              const output = await pipe(chat_input, { max_new_tokens: 3, tools });
              const message = output[0].generated_text.at(-1);
              // The tiny model never emits </think>, so everything it generates stays inside the
              // reasoning region opened by the chat template in the prompt.
              expect(message.role).toBe("assistant");
              // `content` is always set, so the message can be passed back in as history.
              expect(message.content).toBe("");
              expect(message.reasoning_content.length).toBeGreaterThan(0);
              expect(parse.mock.calls.at(-1)[1].tools).toBe(tools);

              // Parsed assistant messages without content remain valid chat history.
              await expect(pipe(output[0].generated_text, { max_new_tokens: 1, tools })).resolves.toBeDefined();
            });
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it.each(["decoder", "list"])(
          "cuts each batched chat row after its first EOS token, using EOS from the %s model config",
          async (location) => {
            // In a batch, rows that finish early keep generating; that run-on text must not reach the parser.
            const { config, configs } = pipe.model;
            const generation_config = configs.generation_config;
            mock_generate([...ids("Paris"), eos, ...ids("Rome")], [...ids("Paris"), ...ids("Rome"), eos]);
            try {
              // A list must honour every id, not just the first
              pipe.model.config = { ...config, eos_token_id: location === "list" ? [eos + 1, eos] : undefined };
              if (location === "decoder") pipe.model.config.decoder = { eos_token_id: eos };
              configs.generation_config = null;
              const response_template = template({ content: { close: pipe.tokenizer.decode([eos]) } });
              const output = await with_tokenizer({ response_template }, () => pipe([chat_input, chat_input], { max_new_tokens: 8 }));
              expect(output.map((o) => o[0].generated_text.at(-1).content)).toEqual(["Paris", "Paris Rome"]);
            } finally {
              pipe.model.config = config;
              configs.generation_config = generation_config;
            }
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it(
          "chat output the template can't parse is returned as plain content, cut after the first EOS token",
          async () => {
            // Plain text is never valid JSON
            const warn = jest.spyOn(console, "warn").mockImplementation(() => {});
            await with_tokenizer({ response_template: template({ tool_calls: { content: "json" } }) }, async () => {
              // Without a template, chat output is returned as decoded text
              expect(await pipe(chat_input, { max_new_tokens: 3 })).toEqual(chat_target);
              mock_generate([...ids("Paris"), eos, ...ids("Rome")]);
              expect((await pipe(chat_input, { max_new_tokens: 8 }))[0].generated_text.at(-1).content).toBe(" Paris");
            });
            expect(warn).toHaveBeenCalledTimes(2);
            expect(String(warn.mock.calls[0][0])).toContain("Could not parse the generated message");
          },
          MAX_TEST_EXECUTION_TIME,
        );

        it(
          "a response template that can't be loaded is reported once and ignored",
          async () => {
            const original = pipe.tokenizer;
            const response_template = template({ reasoning_content: { open_pattern: "(unclosed", close: "</think>" }, content: {} });
            const warn = jest.spyOn(console, "warn").mockImplementation(() => {});
            try {
              pipe.tokenizer = new original.constructor(original._tokenizerJSON, { ...original.config, response_template });
              expect(pipe.tokenizer.response_template).toBeNull();
              expect(warn).toHaveBeenCalledTimes(1);
              expect(String(warn.mock.calls[0][0])).toContain("response_template is invalid");
              expect(String(warn.mock.calls[0][0])).toContain("open_pattern");

              const parse = jest.spyOn(pipe.tokenizer, "parse_response");
              expect(await pipe(chat_input, { max_new_tokens: 3 })).toEqual(chat_target);
              expect(parse).not.toHaveBeenCalled();
              expect(warn).toHaveBeenCalledTimes(1);
            } finally {
              pipe.tokenizer = original;
            }
          },
          MAX_TEST_EXECUTION_TIME,
        );
      });
    });

    // TODO: Fix batch_size>1
    // describe('batch_size>1', () => {
    //     it('default', async () => {
    //         const output = await pipe(['hello', 'hello world']);
    //         const target = [
    //            [{generated_text: 'helloerdingsAndroid Load'}],
    //            [{generated_text: 'hello world zerosMillнал'}],
    //         ];
    //         expect(output).toEqual(target);
    //     }, MAX_TEST_EXECUTION_TIME);
    // });

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Text Generation (Qwen3_5 VL model, text-only)", () => {
    const model_id = "onnx-internal-testing/tiny-random-Qwen3_5ForConditionalGeneration";

    /** @type {TextGenerationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
    }, MAX_MODEL_LOAD_TIME);

    it("should be an instance of TextGenerationPipeline", () => {
      expect(pipe).toBeInstanceOf(TextGenerationPipeline);
    });

    it("should load only embed_tokens and decoder_model_merged when the model is a image-text-to-text model", async () => {
      const sessions = pipe.model.sessions;
      expect(sessions).toHaveProperty("embed_tokens");
      expect(sessions).toHaveProperty("decoder_model_merged");
      expect(sessions).not.toHaveProperty("vision_encoder");
    });

    it(
      "text input (single)",
      async () => {
        const output = await pipe("hello", { max_new_tokens: 3, return_full_text: false, do_sample: false });
        expect(output).toEqual([{ generated_text: "\u0e1e\u0e22\u0e32\u0e1a\u0e32\u0e25Composition directives" }]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Text Generation (Gemma3 model, text-only)", () => {
    const model_id = "onnx-internal-testing/tiny-random-Gemma3ForConditionalGeneration";

    /** @type {TextGenerationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
    }, MAX_MODEL_LOAD_TIME);

    it("should be an instance of TextGenerationPipeline", () => {
      expect(pipe).toBeInstanceOf(TextGenerationPipeline);
    });

    it("should load only embed_tokens and decoder_model_merged when the model is a image-text-to-text model", async () => {
      const sessions = pipe.model.sessions;
      expect(sessions).toHaveProperty("embed_tokens");
      expect(sessions).toHaveProperty("decoder_model_merged");
      expect(sessions).not.toHaveProperty("vision_encoder");
    });

    it(
      "text input (single)",
      async () => {
        const output = await pipe("hello", { max_new_tokens: 3, return_full_text: false, do_sample: false });
        expect(output).toEqual([{ generated_text: "hellohellohello" }]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "chat input (single)",
      async () => {
        const output = await pipe([{ role: "user", content: "hello" }], { max_new_tokens: 3, do_sample: false });
        expect(output).toEqual([
          {
            generated_text: [
              { role: "user", content: "hello" },
              { role: "assistant", content: "\n\n\n" },
            ],
          },
        ]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Text Generation (LFM2 model, DynamicCache PKV)", () => {
    const model_id = "onnx-internal-testing/tiny-random-Lfm2ForCausalLM";

    /** @type {TextGenerationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
    }, MAX_MODEL_LOAD_TIME);

    it("should be an instance of TextGenerationPipeline", () => {
      expect(pipe).toBeInstanceOf(TextGenerationPipeline);
    });

    it(
      "multi-turn with past_key_values matches without",
      async () => {
        const generate_kwargs = { max_new_tokens: 8, do_sample: false };
        const past_key_values = new DynamicCache();

        const messages = [{ role: "user", content: "What is the capital of France?" }];

        // Turn 1
        {
          const with_pkv = await pipe(messages, { ...generate_kwargs, past_key_values });
          const without_pkv = await pipe(messages, generate_kwargs);
          expect(with_pkv[0].generated_text.at(-1).content).toEqual(without_pkv[0].generated_text.at(-1).content);
          expect(past_key_values.get_seq_length()).toBeGreaterThan(0);
          messages.push(with_pkv[0].generated_text.at(-1));
        }

        // Turn 2
        {
          messages.push({ role: "user", content: "What about Germany?" });
          const with_pkv = await pipe(messages, { ...generate_kwargs, past_key_values });
          const without_pkv = await pipe(messages, generate_kwargs);
          expect(with_pkv[0].generated_text.at(-1).content).toEqual(without_pkv[0].generated_text.at(-1).content);
          messages.push(with_pkv[0].generated_text.at(-1));
        }

        // Turn 3
        {
          messages.push({ role: "user", content: "And Spain?" });
          const with_pkv = await pipe(messages, { ...generate_kwargs, past_key_values });
          const without_pkv = await pipe(messages, generate_kwargs);
          expect(with_pkv[0].generated_text.at(-1).content).toEqual(without_pkv[0].generated_text.at(-1).content);
        }

        await past_key_values.dispose();
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Text Generation (Gemma3n model, text-only)", () => {
    const model_id = "onnx-internal-testing/tiny-random-Gemma3nForConditionalGeneration";

    /** @type {TextGenerationPipeline} */
    let pipe;
    beforeAll(async () => {
      pipe = await pipeline(PIPELINE_ID, model_id, DEFAULT_MODEL_OPTIONS);
    }, MAX_MODEL_LOAD_TIME);

    it("should be an instance of TextGenerationPipeline", () => {
      expect(pipe).toBeInstanceOf(TextGenerationPipeline);
    });

    it("should load only embed_tokens and decoder_model_merged when the model is a image-text-to-text model", async () => {
      const sessions = pipe.model.sessions;
      expect(sessions).toHaveProperty("embed_tokens");
      expect(sessions).toHaveProperty("decoder_model_merged");
      expect(sessions).not.toHaveProperty("vision_encoder");
    });

    it(
      "text input (single)",
      async () => {
        const output = await pipe("hello", { max_new_tokens: 3, return_full_text: false, do_sample: false });
        expect(output).toEqual([{ generated_text: "<unused1821>\u0443\u0440\u0430corporate" }]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await pipe?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
