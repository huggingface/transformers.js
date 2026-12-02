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
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
