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
 * Preprocesses image and text pairs for SAM 3 and converts its predictions into instance masks.
 */
export class Sam3Processor extends Processor {
    static tokenizer_class = AutoTokenizer;
    static image_processor_class = AutoImageProcessor;

    /**
     * @param {RawImage|RawImage[]} images One image or a batch of images.
     * @param {string|string[]} text One text prompt per image.
     */
    async _call(images, text) {
        const image_count = Array.isArray(images) ? images.length : 1;
        const prompts = Array.isArray(text) ? text : [text];
        if (image_count === 0 || prompts.length !== image_count || prompts.some((prompt) => !prompt?.trim())) {
            throw new Error('SAM 3 requires one non-empty text prompt per image.');
        }
        const text_inputs = this.tokenizer(prompts, { padding: 'max_length', max_length: 32, truncation: true });
        const image_inputs = await this.image_processor(images);
        return { ...text_inputs, ...image_inputs };
    }

    /**
     * Filters predictions by object confidence, weighted by concept presence when available, then binarizes the masks.
     * @param {Sam3ImageSegmentationOutput} outputs Raw detector outputs.
     * @param {Object} [options] Post-processing options.
     * @param {number} [options.threshold=0.3] Minimum instance confidence, exclusive.
     * @param {number} [options.mask_threshold=0.5] Minimum foreground probability, exclusive.
     * @param {HeightWidth[]} [options.target_sizes=null] Target height and width for each image. When omitted, masks
     * remain at model resolution and boxes use normalized coordinates.
     * @returns {{scores: number[], boxes: number[][], masks: Tensor[]}[]} Results for each image. Each box is xyxy and
     * each mask is a two-dimensional boolean tensor. Images with no matches have empty arrays.
     */
    post_process_instance_segmentation(outputs, { threshold = 0.3, mask_threshold = 0.5, target_sizes = null } = {}) {
        const { pred_logits, presence_logits, pred_boxes, pred_masks } = outputs;
        const batch_scores = pred_logits.sigmoid();
        const presence = presence_logits?.sigmoid().data;
        if (target_sizes !== null && target_sizes.length !== batch_scores.dims[0]) {
            throw new Error('Make sure that you pass in as many target sizes as images.');
        }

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
