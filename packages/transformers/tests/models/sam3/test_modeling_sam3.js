import { jest } from "@jest/globals";
import { AutoModel, AutoProcessor, RawImage } from "../../../src/transformers.js";
import { DEFAULT_MODEL_OPTIONS, MAX_MODEL_DISPOSE_TIME, MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME } from "../../init.js";

function expectSamePredictions(actual, expected) {
  for (const [name, tensor] of Object.entries(expected)) {
    expect(actual[name].dims).toEqual(tensor.dims);
    expect(actual[name].tolist()).toBeCloseToNested(tensor.tolist(), 6);
  }
}

export default () => {
  describe("Sam3Model", () => {
    let model, processor;

    beforeAll(async () => {
      const id = "ai-babai/tiny-random-Sam3Model-ONNX";
      [model, processor] = await Promise.all([AutoModel.from_pretrained(id, DEFAULT_MODEL_OPTIONS), AutoProcessor.from_pretrained(id, DEFAULT_MODEL_OPTIONS)]);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "segments a text prompt and reuses vision and text features across calls",
      async () => {
        const image = new RawImage(
          Uint8Array.from({ length: 28 * 28 * 3 }, (_, i) => i % 256),
          28,
          28,
          3,
        );
        const cat = await processor(image, "cat");
        const outputs = await model(cat);
        expect(outputs.pred_masks.dims).toEqual([1, 3, 16, 16]);
        expect(outputs.pred_boxes.tolist()[0][0]).toBeCloseToNested([0.24331945, 0.24509701, 0.75141078, 0.74604762], 5);
        const [result] = processor.post_process_instance_segmentation(outputs, { threshold: 0.25, target_sizes: cat.original_sizes });
        expect(result.scores).toBeCloseToNested([0.25023007, 0.2505978], 5);
        expect(result.masks.map((mask) => mask.dims)).toEqual([
          [28, 28],
          [28, 28],
        ]);

        const vision_features = await model.get_image_features(cat);
        const truck = await processor(image, "truck");
        const freshTruck = await model(truck);
        expect(freshTruck.pred_logits.tolist()).not.toEqual(outputs.pred_logits.tolist());
        expectSamePredictions(await model({ vision_features, input_ids: truck.input_ids, attention_mask: truck.attention_mask }), freshTruck);

        const invertedImage = new RawImage(
          Uint8Array.from(image.data, (pixel) => 255 - pixel),
          image.width,
          image.height,
          image.channels,
        );
        const newCat = await processor(invertedImage, "cat");
        const freshCat = await model(newCat);
        const text_features = await model.get_text_features(cat);
        expect(freshCat.pred_masks.tolist()).not.toEqual(outputs.pred_masks.tolist());
        expectSamePredictions(await model({ pixel_values: newCat.pixel_values, text_features, attention_mask: cat.attention_mask }), freshCat);
        expectSamePredictions(await model({ vision_features, text_features, attention_mask: cat.attention_mask }), outputs);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it("keeps the end token when truncating prompts in a batch", async () => {
      const image = new RawImage(new Uint8Array(28 * 28 * 3), 28, 28, 3);
      const { input_ids, attention_mask } = await processor([image, image, image], ["cat", "cat ".repeat(30), "truck ".repeat(31)]);

      // The tiny tokenizer uses 1 for BOS and 2 for both EOS and padding.
      expect(input_ids.tolist()).toEqual([
        [1n, 3n, ...Array(30).fill(2n)],
        [1n, ...Array(30).fill(3n), 2n],
        [1n, ...Array(30).fill(4n), 2n],
      ]);
      expect(attention_mask.tolist()).toEqual([[1n, 1n, 1n, ...Array(29).fill(0n)], Array(32).fill(1n), Array(32).fill(1n)]);
    });

    describe("input validation", () => {
      let pixel_values, input_ids, attention_mask, vision_features, text_features;

      beforeAll(async () => {
        const image = new RawImage(new Uint8Array(28 * 28 * 3), 28, 28, 3);
        ({ pixel_values, input_ids, attention_mask } = await processor(image, "cat"));
        [vision_features, text_features] = await Promise.all([model.get_image_features({ pixel_values }), model.get_text_features({ input_ids, attention_mask })]);
      }, MAX_TEST_EXECUTION_TIME);

      afterEach(() => {
        jest.restoreAllMocks();
      });

      it.each([
        ["both image inputs", () => ({ pixel_values, vision_features, input_ids }), "pixel_values or vision_features"],
        ["neither image input", () => ({ input_ids }), "pixel_values or vision_features"],
        ["both text inputs", () => ({ pixel_values, input_ids, text_features }), "input_ids or text_features"],
        ["neither text input", () => ({ pixel_values }), "input_ids or text_features"],
      ])("rejects %s before running either encoder", async (_, inputs, pair) => {
        const imageEncoder = jest.spyOn(model, "get_image_features");
        const textEncoder = jest.spyOn(model, "get_text_features");

        await expect(model({ ...inputs(), attention_mask })).rejects.toThrow(`You must specify exactly one of ${pair}`);
        expect(imageEncoder).not.toHaveBeenCalled();
        expect(textEncoder).not.toHaveBeenCalled();
      });
    });

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
