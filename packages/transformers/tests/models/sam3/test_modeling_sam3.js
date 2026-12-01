import { AutoModel, AutoProcessor, RawImage } from "../../../src/transformers.js";
import { DEFAULT_MODEL_OPTIONS, MAX_MODEL_DISPOSE_TIME, MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME } from "../../init.js";

export default () => {
  describe("Sam3Model", () => {
    let model, processor;

    beforeAll(async () => {
      const id = "ai-babai/tiny-random-Sam3Model-ONNX";
      const options = { ...DEFAULT_MODEL_OPTIONS, revision: "34b56a0394de6141cebe11f17544414864ae02f1" };
      [model, processor] = await Promise.all([AutoModel.from_pretrained(id, options), AutoProcessor.from_pretrained(id, options)]);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "segments a text prompt and reuses the image for a second concept",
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
        const { input_ids, attention_mask } = await processor(image, "truck");
        const truck = await model({ vision_features, input_ids, attention_mask });
        expect(truck.pred_logits.tolist()).toBeCloseToNested([[0.00420117, -0.00659173, 0.00421838]], 5);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
