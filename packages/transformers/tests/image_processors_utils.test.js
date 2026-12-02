import { Tensor } from "../src/transformers.js";
import { post_process_semantic_segmentation } from "../src/image_processors_utils.js";

describe("Image processor utilities", () => {
  describe("post_process_semantic_segmentation", () => {
    // [batch_size=1, num_labels=3, height=2, width=2]
    const LOGITS = [0, 0, 0, 0, 1, -1, 2, -2, 3, -3, 1, -1];
    const make_outputs = () => ({ logits: new Tensor("float32", Float32Array.from(LOGITS), [1, 3, 2, 2]) });

    it("should return the label with the largest logit for each pixel", () => {
      const [{ segmentation, labels }] = post_process_semantic_segmentation(make_outputs());
      expect(segmentation.dims).toEqual([2, 2]);
      expect(segmentation.tolist()).toEqual([
        [2, 0],
        [1, 0],
      ]);
      expect(labels).toEqual([0, 1, 2]);
    });

    it("should resize the logits to the target size before taking the largest", () => {
      // [batch_size=1, num_labels=2, height=1, width=2]
      const outputs = { logits: new Tensor("float32", Float32Array.from([0, 0, 5, -1]), [1, 2, 1, 2]) };

      // Interpolating the logits moves the boundary between the two labels:
      // resizing the labels ([1, 0]) after taking the largest would give [1, 1, 0, 0] instead.
      const [{ segmentation, labels }] = post_process_semantic_segmentation(outputs, [[1, 4]]);
      expect(segmentation.dims).toEqual([1, 4]);
      expect(segmentation.tolist()).toEqual([[1, 1, 1, 0]]);
      expect(labels).toEqual([0, 1]);
    });

    it("should not modify the logits when no target size is given", () => {
      const outputs = make_outputs();

      const first = post_process_semantic_segmentation(outputs)[0];
      expect(Array.from(outputs.logits.data)).toEqual(LOGITS);

      // Post-processing the same outputs again must give the same result
      const second = post_process_semantic_segmentation(outputs)[0];
      expect(second.segmentation.tolist()).toEqual(first.segmentation.tolist());
      expect(second.labels).toEqual(first.labels);
    });
  });
});
