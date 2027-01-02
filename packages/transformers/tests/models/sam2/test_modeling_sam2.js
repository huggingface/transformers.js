import { Sam2Processor, Sam2Model } from "../../../src/transformers.js";
import { load_cached_image } from "../../asset_cache.js";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  describe("Sam2Model", () => {
    const model_id = "onnx-community/sam2.1-hiera-tiny-ONNX";

    /** @type {Sam2Model} */
    let model;
    /** @type {Sam2Processor} */
    let processor;
    beforeAll(async () => {
      model = await Sam2Model.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      processor = await Sam2Processor.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "w/ input_boxes (single and multiple)",
      async () => {
        const raw_image = await load_cached_image("corgi");
        const boxes = [
          [50, 50, 300, 300],
          [250, 100, 600, 450],
        ];

        for (const n of [1, 2]) {
          const inputs = await processor(raw_image, { input_boxes: [boxes.slice(0, n)] });
          const { pred_masks, iou_scores } = await model(inputs);

          expect(pred_masks.dims).toEqual([1, n, 3, 256, 256]);
          expect(iou_scores.dims).toEqual([1, n, 3]);
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
