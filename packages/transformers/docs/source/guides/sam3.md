# Segment objects from a text prompt with SAM 3

Give SAM 3 an image and one short phrase such as `"cat"` to get a separate mask for every matching object. To search the same image for several concepts, run one prompt per concept.

```javascript
import { AutoProcessor, Sam3Model, load_image } from "@huggingface/transformers";

const modelId = "ai-babai/sam3-text-onnx";
const processor = await AutoProcessor.from_pretrained(modelId);
const model = await Sam3Model.from_pretrained(modelId, { device: "webgpu", dtype: "q4" });

try {
  const image = await load_image(
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/coco_sample.png",
  );
  const inputs = await processor(image, "cat");
  const outputs = await model(inputs);
  const [result] = processor.post_process_instance_segmentation(outputs, {
    threshold: 0.5,
    mask_threshold: 0.5,
    target_sizes: inputs.original_sizes,
  });
  console.log(result);
} finally {
  await model.dispose();
}
```

Each detection has a confidence score, an `[x_min, y_min, x_max, y_max]` box in original-image pixels, and a boolean `[height, width]` mask. When there are no matches, `scores`, `boxes`, and `masks` are empty arrays.

To reuse the vision encoder output for different text prompts, pass the result of `model.get_image_features(inputs)` as `vision_features` along with the new prompt's `input_ids` and `attention_mask`. To reuse a prompt on a different image, pass the result of `model.get_text_features(inputs)` as `text_features` together with its `attention_mask` and the new image's `pixel_values`.
