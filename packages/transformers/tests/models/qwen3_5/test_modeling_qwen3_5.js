import { Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLM, AutoProcessor, AutoTokenizer, RawImage } from "../../../src/transformers.js";
import { jest } from "@jest/globals";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  const CONVERSATION = [
    {
      role: "user",
      content: [{ type: "text", text: "Hello" }],
    },
  ];

  const CONVERSATION_WITH_IMAGE = [
    {
      role: "user",
      content: [{ type: "image" }, { type: "text", text: "Describe this image." }],
    },
  ];

  // Empty white image
  const dims = [224, 224, 3];
  const image = new RawImage(new Uint8ClampedArray(dims[0] * dims[1] * dims[2]).fill(255), ...dims);

  describe("Qwen3_5ForConditionalGeneration", () => {
    const model_id = "onnx-internal-testing/tiny-random-Qwen3_5ForConditionalGeneration";

    /** @type {Qwen3_5ForConditionalGeneration} */
    let model;
    /** @type {AutoProcessor} */
    let processor;
    beforeAll(async () => {
      model = await Qwen3_5ForConditionalGeneration.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      processor = await AutoProcessor.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "forward",
      async () => {
        const text = processor.apply_chat_template(CONVERSATION_WITH_IMAGE, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text, image);
        const { logits } = await model(inputs);
        expect(logits.dims).toEqual([1, 80, 248320]);
        expect(logits.mean().item()).toBeCloseTo(0.000018217360775452107, 5);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "text-only (batch_size=1)",
      async () => {
        const text = processor.apply_chat_template(CONVERSATION, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text);
        const generate_ids = await model.generate({
          ...inputs,
          max_new_tokens: 10,
          do_sample: false,
        });

        const new_tokens = generate_ids.slice(null, [inputs.input_ids.dims.at(-1), null]);
        expect(new_tokens.tolist()).toEqual([[122378n, 3582n, 191765n, 184900n, 126547n, 72561n, 42265n, 194621n, 184900n, 132161n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "text + image (batch_size=1)",
      async () => {
        const text = processor.apply_chat_template(CONVERSATION_WITH_IMAGE, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text, image);
        const generate_ids = await model.generate({
          ...inputs,
          max_new_tokens: 10,
          do_sample: false,
        });

        const new_tokens = generate_ids.slice(null, [inputs.input_ids.dims.at(-1), null]);
        expect(new_tokens.tolist()).toEqual([[151971n, 151971n, 83307n, 106852n, 196734n, 72561n, 42265n, 83307n, 151971n, 83307n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    // TODO: Enable when "Updating cos_cache and sin_cache in RotaryEmbedding" is supported on CPU Execution Provider.
    // Currently only works on WebGPU.
    it.skip(
      "generate w/ past_key_values",
      async () => {
        const conversation = [
          {
            role: "user",
            content: [{ type: "image" }, { type: "text", text: "What animal is this? Respond in one word." }],
          },
        ];

        const text = processor.apply_chat_template(conversation, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text, image);

        const { sequences, past_key_values } = await model.generate({
          ...inputs,
          max_new_tokens: 8,
          return_dict_in_generate: true,
          do_sample: false,
        });

        const first_response = processor.batch_decode(sequences.slice(null, [inputs.input_ids.dims.at(-1), null]), { skip_special_tokens: true })[0];

        const continued_conversation = [
          ...conversation,
          {
            role: "assistant",
            content: [{ type: "text", text: first_response }],
          },
          {
            role: "user",
            content: [{ type: "text", text: "What color is this animal?" }],
          },
        ];

        const continued_text = processor.apply_chat_template(continued_conversation, {
          add_generation_prompt: true,
        });

        const no_pkv_inputs = await processor(continued_text, image);
        const no_pkv_outputs = await model.generate({
          ...no_pkv_inputs,
          max_new_tokens: 8,
          do_sample: false,
        });

        const pkv_inputs = await processor(continued_text);
        const pkv_outputs = await model.generate({
          ...pkv_inputs,
          image_grid_thw: inputs.image_grid_thw,
          past_key_values,
          max_new_tokens: 8,
          do_sample: false,
        });

        const no_pkv_new_tokens = no_pkv_outputs.slice(null, [no_pkv_inputs.input_ids.dims.at(-1), null]);
        const pkv_new_tokens = pkv_outputs.slice(null, [pkv_inputs.input_ids.dims.at(-1), null]);

        expect(no_pkv_new_tokens.dims).toEqual([1, 8]);
        expect(pkv_new_tokens.dims).toEqual([1, 8]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Qwen3_5ForCausalLM", () => {
    const model_id = "onnx-internal-testing/tiny-random-Qwen3_5ForConditionalGeneration";

    /** @type {Qwen3_5ForCausalLM} */
    let model;
    /** @type {AutoTokenizer} */
    let tokenizer;
    beforeAll(async () => {
      model = await Qwen3_5ForCausalLM.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      tokenizer = await AutoTokenizer.from_pretrained(model_id);
      tokenizer.padding_side = "left";
    }, MAX_MODEL_LOAD_TIME);

    it(
      "batch_size=1",
      async () => {
        const inputs = tokenizer("hello");
        const outputs = await model.generate({
          ...inputs,
          max_length: 10,
          do_sample: false,
        });
        expect(outputs.tolist()).toEqual([[14556n, 156450n, 73097n, 185118n, 163181n, 184900n, 194621n, 84592n, 162558n, 183046n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "generate w/ text-only prefix past_key_values",
      async () => {
        const inputs = tokenizer("hello world, how are you?");

        // Cache a prefix of the prompt (e.g., a system prompt shared by many requests)
        const prefix_length = 3;
        const { past_key_values } = await model.generate({
          input_ids: inputs.input_ids.slice(null, [0, prefix_length]),
          attention_mask: inputs.attention_mask.slice(null, [0, prefix_length]),
          max_new_tokens: 1,
          do_sample: false,
          return_dict_in_generate: true,
        });
        expect(past_key_values.get_seq_length()).toEqual(prefix_length);
        expect(inputs.input_ids.dims[1] - prefix_length).toBeGreaterThanOrEqual(2); // uncached tokens

        // Run w/o PKV
        const generated_ids = await model.generate({ ...inputs, max_new_tokens: 5, do_sample: false });

        // Run w/ PKV (only the uncached part of the prompt is processed)
        const generated_ids_pkv = await model.generate({ ...inputs, past_key_values, max_new_tokens: 5, do_sample: false });

        expect(generated_ids_pkv.tolist()).toEqual(generated_ids.tolist());
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "batch_size>1 keeps left padding in cached steps",
      async () => {
        const inputs = tokenizer(["hello", "hello world, how are you?"], { padding: true });
        const padding = inputs.attention_mask.tolist()[0].filter((x) => x === 0n).length;
        expect(padding).toBeGreaterThan(0);

        const session = model.sessions["decoder_model_merged"] ?? model.sessions["model"];
        const run = jest.spyOn(session, "run");
        try {
          await model.generate({ ...inputs, max_new_tokens: 3, do_sample: false });

          // Attention masks the decoder received for cached one-token steps
          const masks = run.mock.calls
            .map(([feeds]) => feeds)
            .filter((feeds) => feeds.inputs_embeds.dims[1] === 1)
            .map((feeds) => feeds.attention_mask);
          expect(masks).toHaveLength(2);
          for (const mask of masks) {
            const row = Array.from(mask.data.slice(0, mask.dims[1]));
            expect(row.slice(0, padding)).toEqual(new Array(padding).fill(0n));
          }
        } finally {
          run.mockRestore();
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
