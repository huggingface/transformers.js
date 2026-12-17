import { Processor } from '../../processing_utils.js';
import { interpolate } from '../../utils/tensor.js';
import { AutoImageProcessor } from '../auto/image_processing_auto.js';
import { AutoTokenizer } from '../auto/tokenization_auto.js';

/**
 * @typedef {import('../../utils/image.js').RawImage} RawImage
 * @typedef {import('../../utils/tensor.js').Tensor} Tensor
 * @typedef {import('../../image_processors_utils.js').HeightWidth} HeightWidth
 * @typedef {import('./modeling_sam3.js').Sam3ImageSegmentationOutput} Sam3ImageSegmentationOutput
 */

/**
 * @param {HeightWidth[]|null} target_sizes
 * @param {number} batch_size
 */
function validateTargetSizes(target_sizes, batch_size) {
    if (target_sizes === null) return;
    if (!Array.isArray(target_sizes) || target_sizes.length !== batch_size) {
        throw new Error('SAM 3 target_sizes must be null or an array with one [height, width] pair per image.');
    }
    for (const [i, size] of target_sizes.entries()) {
        if (
            !Array.isArray(size) ||
            size.length !== 2 ||
            [size[0], size[1]].some((value) => !Number.isInteger(value) || value <= 0)
        ) {
            throw new Error(`SAM 3 target_sizes[${i}] must be a [height, width] pair of positive integers.`);
        }
    }
}

/** @param {Sam3ImageSegmentationOutput} outputs */
function validateOutputDtypes({ pred_logits, pred_boxes, pred_masks, presence_logits }) {
    const tensors = { pred_logits, pred_boxes, pred_masks, ...(presence_logits != null && { presence_logits }) };
    const unsupported = Object.entries(tensors).find(([, tensor]) => tensor?.type !== 'float32');
    if (unsupported) {
        throw new Error(`SAM 3 ${unsupported[0]} must be a float32 tensor for instance segmentation.`);
    }
}

/**
 * @param {import('../../tokenization_utils.js').PreTrainedTokenizer} tokenizer
 * @param {string|string[]} text
 * @param {number} image_count
 */
function encodePrompts(tokenizer, text, image_count) {
    const prompts = Array.isArray(text) ? text : [text];
    if (image_count === 0 || prompts.length !== image_count || prompts.some((prompt) => !prompt?.trim())) {
        throw new Error('SAM 3 requires one non-empty text prompt per image.');
    }

    // Python pads prompts to 32 tokens. We also truncate longer prompts to fit the exported text encoder.
    // https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/sam3/processing_sam3.py#L152
    const inputs = tokenizer(prompts, { padding: 'max_length', max_length: 32, truncation: true });
    if (tokenizer.eos_token_id == null) return inputs;

    // Truncation happens after CLIP adds EOS. Restore it for full sequences without changing padding.
    const { input_ids, attention_mask } = inputs;
    const length = input_ids.dims[1];
    for (let i = length - 1; i < input_ids.size; i += length) {
        if (attention_mask.data[i]) input_ids.data[i] = BigInt(tokenizer.eos_token_id);
    }
    return inputs;
}

/**
 * Preprocesses image and text pairs for SAM 3 and converts its predictions into instance masks.
 */
export class Sam3Processor extends Processor {
    static tokenizer_class = AutoTokenizer;
    static image_processor_class = AutoImageProcessor;

    /**
     * @param {RawImage|RawImage[]} images One image or a batch of images.
     * @param {string|string[]} text One text prompt per image. The exported text encoder uses a 32-token limit,
     * including special tokens.
     */
    async _call(images, text) {
        const image_count = Array.isArray(images) ? images.length : 1;
        const text_inputs = encodePrompts(this.tokenizer, text, image_count);
        const image_inputs = await this.image_processor(images);
        return { ...text_inputs, ...image_inputs };
    }

    /**
     * Filters predictions by object confidence, weighted by concept presence when available, then binarizes the masks.
     * @param {Sam3ImageSegmentationOutput} outputs Raw detector outputs. The masks, boxes and logits used here
     * must be CPU-readable float32 tensors.
     * @param {Object} [options] Post-processing options.
     * @param {number} [options.threshold=0.3] Minimum instance confidence, exclusive.
     * @param {number} [options.mask_threshold=0.5] Minimum foreground probability, exclusive.
     * @param {HeightWidth[]|null} [options.target_sizes=null] One `[height, width]` pair of positive integers per image.
     * When null or omitted, masks remain at model resolution and boxes use normalized coordinates.
     * @returns {{scores: number[], boxes: number[][], masks: Tensor[]}[]} Results for each image. Each box is xyxy and
     * each mask is a two-dimensional boolean tensor. Images with no matches have empty arrays.
     */
    post_process_instance_segmentation(outputs, { threshold = 0.3, mask_threshold = 0.5, target_sizes = null } = {}) {
        // Masks stay boolean here. Python casts them to torch.long (int64).
        // https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/sam3/image_processing_sam3.py#L887-L937
        const { pred_logits, presence_logits, pred_boxes, pred_masks } = outputs;
        validateOutputDtypes(outputs);
        validateTargetSizes(target_sizes, pred_logits.dims[0]);

        const batch_scores = pred_logits.sigmoid();
        const presence = presence_logits?.sigmoid().data;

        const score_threshold = Math.fround(threshold);
        const foreground_threshold = Math.fround(mask_threshold);
        return Array.from(batch_scores, (batch, i) => {
            const size = target_sizes?.[i];
            const scores = [];
            const boxes = [];
            const masks = [];
            if (presence) batch.mul_(Number(presence[i]));
            for (const [j, score] of batch.data.entries()) {
                if (!(score > score_threshold)) continue;
                scores.push(score);

                const box = pred_boxes[i][j].tolist();
                boxes.push(size ? box.map((coordinate, axis) => Math.fround(coordinate * size[(axis + 1) % 2])) : box);

                let mask = pred_masks[i][j].sigmoid();
                if (size) mask = interpolate(mask, size).squeeze(0);
                masks.push(mask.gt(foreground_threshold));
            }
            return { scores, boxes, masks };
        });
    }
}
