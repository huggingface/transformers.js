import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AutoProcessor, RawImage, Sam3Processor, Tensor } from "../../../src/transformers.js";

export default () => {
  it("prepares image and text pairs and returns the matching instance masks", async () => {
    const files = {
      "preprocessor_config.json": {
        processor_class: "Sam3Processor",
        image_processor_type: "Sam3ImageProcessor",
        do_resize: false,
        do_normalize: true,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
      },
      "tokenizer_config.json": { tokenizer_class: "CLIPTokenizer", model_max_length: 32, pad_token: "[PAD]" },
      "tokenizer.json": {
        model: { type: "WordLevel", vocab: { "[PAD]": 0, "[UNK]": 1, cat: 2, dragon: 3 }, unk_token: "[UNK]" },
        pre_tokenizer: { type: "Whitespace" },
        decoder: null,
        post_processor: null,
        normalizer: null,
        added_tokens: [],
      },
    };
    const directory = await mkdtemp(join(tmpdir(), "transformers-sam3-"));
    let processor;
    try {
      await Promise.all(Object.entries(files).map(([name, value]) => writeFile(join(directory, name), JSON.stringify(value))));
      processor = await AutoProcessor.from_pretrained(directory, { local_files_only: true });
    } finally {
      await rm(directory, { recursive: true, force: true });
    }

    const image = new RawImage(new Uint8ClampedArray(18).fill(255), 3, 2, 3);
    const { pixel_values, input_ids, attention_mask, original_sizes } = await processor([image, image], ["cat", "dragon"]);
    expect(pixel_values.dims).toEqual([2, 3, 2, 3]);
    expect(Array.from(pixel_values.data)).toEqual(Array(36).fill(1));
    expect(input_ids.tolist()).toEqual([
      [2n, ...Array(31).fill(0n)],
      [3n, ...Array(31).fill(0n)],
    ]);
    expect(attention_mask.tolist()).toEqual(Array(2).fill([1n, ...Array(31).fill(0n)]));
    expect(original_sizes).toEqual([
      [2, 3],
      [2, 3],
    ]);

    const outputs = {
      pred_logits: new Tensor("float32", [4, 2, 0, 4, 2, 0], [2, 3]),
      pred_boxes: new Tensor("float32", [0, 0.5, 1, 1, 0.5, 0, 1, 0.5, ...Array(16).fill(0)], [2, 3, 4]),
      pred_masks: new Tensor("float32", [4, -1, -1, 4, ...Array(8).fill(4)], [2, 3, 1, 2]),
    };
    const presence_logits = new Tensor("float32", [2, -8], [2, 1]);
    const options = {
      threshold: 0.5,
      mask_threshold: 0.7,
      target_sizes: original_sizes,
    };
    const [matches, noMatches] = processor.post_process_instance_segmentation({ ...outputs, presence_logits }, options);
    expect(matches.scores).toHaveLength(2);
    expect(matches.scores[0]).toBeCloseTo(0.8649549, 6);
    expect(matches.scores[1]).toBeCloseTo(0.7758035, 6);
    expect(matches.boxes).toEqual([
      [0, 1, 3, 2],
      [1.5, 0, 3, 1],
    ]);
    expect(matches.masks.map((mask) => [mask.dims, mask.type, Array.from(mask.data)])).toEqual([
      [[2, 3], "bool", [1, 0, 0, 1, 0, 0]],
      [[2, 3], "bool", [0, 0, 1, 0, 0, 1]],
    ]);
    expect(noMatches).toEqual({ scores: [], boxes: [], masks: [] });

    const [first, second] = processor.post_process_instance_segmentation(outputs, options);
    expect(first.scores).toBeCloseToNested([0.98201376, 0.8807971], 6);
    expect(second.scores).toEqual(first.scores);
    expect(second.masks).toHaveLength(2);
  });

  describe("post_process_instance_segmentation", () => {
    const processor = new Sam3Processor({}, {}, null);
    const outputs = {
      pred_logits: new Tensor("float32", [4, -4], [2, 1]),
      pred_boxes: new Tensor("float32", [0, 0.5, 1, 1, 0, 0, 1, 1], [2, 1, 4]),
      pred_masks: new Tensor("float32", [4, -4, 4, -4], [2, 1, 1, 2]),
      presence_logits: new Tensor("float32", [4, 4], [2, 1]),
    };

    it.each([
      ["an array-like object", { 0: [2, 3], 1: [2, 3], length: 2 }],
      ["a different batch length", [[2, 3]]],
    ])("rejects target_sizes with %s", (_, target_sizes) => {
      const run = () => processor.post_process_instance_segmentation(outputs, { target_sizes });
      expect(run).toThrow("target_sizes must be null or an array with one [height, width] pair per image");
    });

    it.each([
      ["a null pair", [[2, 3], null]],
      ["an undefined pair", [[2, 3], undefined]],
      ["a missing pair", Array(2).fill([2, 3], 0, 1)],
      ["an empty pair", [[2, 3], []]],
      [
        "an oversized pair",
        [
          [2, 3],
          [2, 3, 4],
        ],
      ],
      ["a missing width", [[2, 3], Array(2).fill(2, 0, 1)]],
      [
        "a zero height",
        [
          [2, 3],
          [0, 3],
        ],
      ],
      [
        "a fractional width",
        [
          [2, 3],
          [2, 1.5],
        ],
      ],
    ])("rejects %s even for an image with no matches", (_, target_sizes) => {
      const run = () => processor.post_process_instance_segmentation(outputs, { target_sizes });
      expect(run).toThrow("target_sizes[1] must be a [height, width] pair of positive integers");
    });

    it.each(["pred_logits", "pred_boxes", "pred_masks", "presence_logits"])("rejects float16 %s", (name) => {
      const { size, dims } = outputs[name];
      const float16 = new Tensor("float16", new Uint16Array(size).fill(0x4400), dims);
      expect(() => processor.post_process_instance_segmentation({ ...outputs, [name]: float16 })).toThrow(`${name} must be a float32 tensor`);
    });

    it.each([undefined, null])("keeps model-resolution masks when target_sizes is %s", (target_sizes) => {
      const semantic_seg = new Tensor("float16", new Uint16Array(2), [2, 1, 1, 1]);
      const [matches, noMatches] = processor.post_process_instance_segmentation({ ...outputs, presence_logits: null, semantic_seg }, { target_sizes });
      expect(matches.scores).toBeCloseToNested([0.98201376], 6);
      expect(matches.boxes).toEqual([[0, 0.5, 1, 1]]);
      expect(matches.masks.map((mask) => mask.tolist())).toEqual([[[1, 0]]]);
      expect(noMatches).toEqual({ scores: [], boxes: [], masks: [] });
    });
  });
};
