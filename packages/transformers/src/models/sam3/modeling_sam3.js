import { PreTrainedModel } from '../modeling_utils.js';
import { sessionRun } from '../session.js';
import { pick } from '../../utils/core.js';

/**
 * @typedef {import('../../utils/tensor.js').Tensor} Tensor
 * @typedef {Object} Sam3ImageSegmentationOutput
 * @property {Tensor} pred_masks Mask logits of shape `[batch_size, num_queries, height, width]`.
 * @property {Tensor} pred_boxes Normalized boxes in xyxy format, of shape `[batch_size, num_queries, 4]`.
 * @property {Tensor} pred_logits Object logits of shape `[batch_size, num_queries]`.
 * @property {Tensor|null} [presence_logits] Concept presence logits of shape `[batch_size, 1]`, when available.
 * @property {Tensor} semantic_seg Semantic mask logits of shape `[batch_size, 1, height, width]`.
 */

export class Sam3PreTrainedModel extends PreTrainedModel {}

/**
 * SAM 3 image detector for segmenting all instances that match a text prompt.
 */
export class Sam3Model extends Sam3PreTrainedModel {
    /**
     * Encode an image for reuse with multiple text prompts.
     * The caller owns the returned features and should dispose of any GPU tensors when finished.
     * @param {Object} inputs
     * @param {Tensor} inputs.pixel_values Preprocessed images from `Sam3Processor`.
     * @returns {Promise<Record<string, Tensor>>} Multi-scale vision features.
     */
    async get_image_features({ pixel_values }) {
        return await sessionRun(this.sessions.vision_encoder, { pixel_values });
    }

    /**
     * Encode a text prompt for reuse with multiple images.
     * The caller owns the returned tensor and should dispose of it if it resides on the GPU.
     * Keep the attention mask to use with these features.
     * @param {Object} inputs
     * @param {Tensor} inputs.input_ids Token IDs from `Sam3Processor`.
     * @param {Tensor} inputs.attention_mask Attention mask from `Sam3Processor`.
     * @returns {Promise<Tensor>} Text features for the prompt.
     */
    async get_text_features({ input_ids, attention_mask }) {
        const { text_features } = await sessionRun(this.sessions.text_encoder, { input_ids, attention_mask });
        return text_features;
    }

    /**
     * Predict masks, boxes and scores for each image and text pair.
     * Pass exactly one of `pixel_values` or `vision_features`, and exactly one of `input_ids` or `text_features`.
     * Features computed inside this call are released after inference if they reside on the GPU.
     * Features supplied by the caller can be reused across calls.
     * @param {Object} inputs
     * @param {Tensor} [inputs.pixel_values] Preprocessed images from `Sam3Processor`.
     * @param {Tensor} [inputs.input_ids] Token IDs from `Sam3Processor`.
     * @param {Tensor} inputs.attention_mask Attention mask for the text prompt. If using cached text features, pass
     * the same attention mask used to compute them.
     * @param {Record<string, Tensor>} [inputs.vision_features] Cached features from `get_image_features`.
     * @param {Tensor} [inputs.text_features] Cached features from `get_text_features`.
     * @returns {Promise<Sam3ImageSegmentationOutput>} Raw detector outputs.
     */
    async forward({ pixel_values, input_ids, attention_mask, vision_features, text_features }) {
        if ((pixel_values == null) === (vision_features == null)) {
            throw new Error('You must specify exactly one of pixel_values or vision_features');
        }
        if ((input_ids == null) === (text_features == null)) {
            throw new Error('You must specify exactly one of input_ids or text_features');
        }

        const owned_features = [];
        try {
            if (vision_features == null) {
                vision_features = await this.get_image_features({ pixel_values });
                owned_features.push(...Object.values(vision_features));
            }
            if (text_features == null) {
                text_features = await this.get_text_features({ input_ids, attention_mask });
                owned_features.push(text_features);
            }

            const session = this.sessions.prompt_decoder;
            const inputs = pick({ ...vision_features, text_features, attention_mask }, session.inputNames);
            return /** @type {Sam3ImageSegmentationOutput} */ (await sessionRun(session, inputs));
        } finally {
            for (const feature of owned_features) {
                if (feature?.location === 'gpu-buffer') feature.dispose();
            }
        }
    }
}
