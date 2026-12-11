import {
    PreTrainedModel,
    cumsum_masked_fill,
    default_merge_input_ids_with_image_features,
    setNumLogitsToKeep,
} from '../modeling_utils.js';
import { sessionRun } from '../session.js';
import { stack, Tensor, ones_like, zeros, cat } from '../../utils/tensor.js';
import { max } from '../../utils/maths.js';

export class Qwen2VLPreTrainedModel extends PreTrainedModel {
    forward_params = [
        // Text inputs
        'input_ids',
        'attention_mask',
        'position_ids',
        'past_key_values',

        // Vision inputs
        'pixel_values',
        'image_grid_thw',
    ];
}
export class Qwen2VLForConditionalGeneration extends Qwen2VLPreTrainedModel {
    _multimodal_generation_config() {
        if (!['qwen2_vl', 'qwen2_vl_text'].includes(this.config.model_type)) return null;
        return {
            modality_input_names: ['pixel_values'],
            modality_output_name: 'image_features',
            batch_axes: { position_ids: 1, rope_deltas: 0 },
        };
    }

    // NOTE: This is used as the base class for all Qwen VL models and their CausalLM variants.
    // CausalLM variants (e.g., Qwen2VLForCausalLM) extend this class but load only
    // embed_tokens + decoder_model_merged (no vision_encoder) via MultimodalLanguageModelOnly type.
    image_grid_thw_name = 'grid_thw';

    /**
     * Compute text-only 3D rope position IDs (all 3 dims get the same 1D positions).
     *
     * `mrope_position_deltas` is `max(position_ids) + 1 - sequence_length`, as in transformers'
     * `get_rope_index`, so that `past_length + delta` is the position of the next token.
     * @param {Tensor} input_ids
     * @param {Tensor} attention_mask
     * @returns {[Tensor, Tensor]} [position_ids, mrope_position_deltas]
     */
    _get_text_only_rope_index(input_ids, attention_mask) {
        if (attention_mask) {
            const { data, dims } = cumsum_masked_fill(attention_mask);

            const position_ids = BigInt64Array.from({ length: 3 * data.length }, (_, i) => data[i % data.length]);
            /** @type {bigint[]} */
            const mrope_position_deltas = Array.from(
                { length: dims[0] },
                (_, i) => max(data.subarray(dims[1] * i, dims[1] * (i + 1)))[0] + 1n - BigInt(dims[1]),
            );

            return [
                new Tensor('int64', position_ids, [3, ...dims]),
                new Tensor('int64', mrope_position_deltas, [mrope_position_deltas.length, 1]),
            ];
        } else {
            const [batch_size, seq_length] = input_ids.dims;
            const position_ids = BigInt64Array.from({ length: 3 * batch_size * seq_length }, (_, i) =>
                BigInt(i % seq_length),
            );

            return [new Tensor('int64', position_ids, [3, ...input_ids.dims]), zeros([batch_size, 1])];
        }
    }

    /**
     * Reorder per-segment position ID lists from [seg1[t,h,w], seg2[t,h,w], ...] into
     * global [all_t, all_h, all_w] order, then write back into the position_ids array
     * respecting attention mask.
     * @param {number[][]} llm_pos_ids_list List of per-segment position arrays, each of length 3*seg_len
     * @param {number[]} attn_mask Attention mask for this batch element
     * @param {number[][][]} position_ids_list [3][batch][seq] output array to write into
     * @param {number} batch_idx Current batch index
     * @returns {number[]} Flat reordered positions of length total_len
     */
    _reorder_and_write_positions(llm_pos_ids_list, attn_mask, position_ids_list, batch_idx) {
        const total_len = llm_pos_ids_list.reduce((acc, x) => acc + x.length, 0);
        const llm_positions = new Array(total_len);
        let index = 0;
        for (let x = 0; x < 3; ++x) {
            for (const val of llm_pos_ids_list) {
                const seg_len = val.length / 3;
                for (let z = x * seg_len; z < (x + 1) * seg_len; ++z) {
                    llm_positions[index++] = val[z];
                }
            }
        }

        let count = 0;
        for (let y = 0; y < attn_mask.length; ++y) {
            if (attn_mask[y] == 1) {
                for (let x = 0; x < 3; ++x) {
                    position_ids_list[x][batch_idx][y] = llm_positions[(x * total_len) / 3 + count];
                }
                ++count;
            }
        }

        return llm_positions;
    }

    /**
     * Build per-batch position ID segments for multimodal rope.
     * Override this in subclasses to change how vision/text segments are identified and positioned.
     * @param {object} params
     * @param {any[]} params.filtered_ids - attention-masked token IDs for this batch element
     * @param {any[][]} params.image_grid_thw_list - all image grid dimensions
     * @param {any[][]} params.video_grid_thw_list - all video grid dimensions
     * @param {number} params.spatial_merge_size
     * @param {{image_index: number, video_index: number}} params.state - mutable counters shared across batches
     * @returns {number[][]} llm_pos_ids_list - segments of [t..., h..., w...] positions
     */
    _get_multimodal_rope_positions({
        filtered_ids,
        image_grid_thw_list,
        video_grid_thw_list,
        spatial_merge_size,
        state,
    }) {
        // @ts-ignore
        const { image_token_id, video_token_id, vision_start_token_id } = this.config;

        const ids = filtered_ids;
        const vision_start_indices = ids.reduce((acc, x, idx) => {
            if (x == vision_start_token_id) acc.push(idx);
            return acc;
        }, []);

        const vision_tokens = vision_start_indices.map((x) => ids[x + 1]);
        const image_nums = vision_tokens.filter((x) => x == image_token_id).length;
        const video_nums = vision_tokens.filter((x) => x == video_token_id).length;

        /** @type {number[][]} */
        const llm_pos_ids_list = [];
        let st = 0;
        let remain_images = image_nums;
        let remain_videos = video_nums;
        for (let j = 0; j < vision_tokens.length; ++j) {
            const next_image_token = ids.findIndex((x, i) => i > st && x == image_token_id);
            const next_video_token = ids.findIndex((x, i) => i > st && x == video_token_id);

            const ed_image = remain_images > 0 && next_image_token !== -1 ? next_image_token : ids.length + 1;
            const ed_video = remain_videos > 0 && next_video_token !== -1 ? next_video_token : ids.length + 1;

            let ed;
            let t, h, w;
            if (ed_image < ed_video) {
                [t, h, w] = image_grid_thw_list[state.image_index];
                ++state.image_index;
                --remain_images;
                ed = ed_image;
            } else {
                [t, h, w] = video_grid_thw_list[state.video_index];
                ++state.video_index;
                --remain_videos;
                ed = ed_video;
            }

            const [llm_grid_t, llm_grid_h, llm_grid_w] = [
                Number(t),
                Math.floor(Number(h) / spatial_merge_size),
                Math.floor(Number(w) / spatial_merge_size),
            ];
            const text_len = ed - st;
            const st_idx = llm_pos_ids_list.length > 0 ? max(llm_pos_ids_list.at(-1))[0] + 1 : 0;

            llm_pos_ids_list.push(Array.from({ length: 3 * text_len }, (_, i) => st_idx + (i % text_len)));

            const offset = text_len + st_idx;
            const grid_size = llm_grid_t * llm_grid_h * llm_grid_w;
            const t_index = Array.from(
                { length: grid_size },
                (_, i) => offset + Math.floor(i / (llm_grid_h * llm_grid_w)),
            );
            const h_index = Array.from(
                { length: grid_size },
                (_, i) => offset + (Math.floor(i / llm_grid_w) % llm_grid_h),
            );
            const w_index = Array.from({ length: grid_size }, (_, i) => offset + (i % llm_grid_w));

            llm_pos_ids_list.push([t_index, h_index, w_index].flat());

            st = ed + grid_size;
        }

        if (st < ids.length) {
            const st_idx = llm_pos_ids_list.length > 0 ? max(llm_pos_ids_list.at(-1))[0] + 1 : 0;
            const text_len = ids.length - st;

            llm_pos_ids_list.push(Array.from({ length: 3 * text_len }, (_, i) => st_idx + (i % text_len)));
        }

        return llm_pos_ids_list;
    }

    /**
     * Calculate the 3D rope index based on image and video's temporal, height and width in LLM.
     *
     * Explanation:
     *     Each embedding sequence contains vision embedding and text embedding or just contains text embedding.
     *
     *     For pure text embedding sequence, the rotary position embedding has no difference with mordern LLMs.
     *     Examples:
     *         input_ids: [T T T T T], here T is for text.
     *         temporal position_ids: [0, 1, 2, 3, 4]
     *         height position_ids: [0, 1, 2, 3, 4]
     *         width position_ids: [0, 1, 2, 3, 4]
     *
     *     For vision and text embedding sequence, we calculate 3D rotary position embedding for vision part
     *     and 1D rotary position embeddin for text part.
     *     Examples:
     *         Assume we have a video input with 3 temporal patches, 2 height patches and 2 width patches.
     *         input_ids: [V V V V V V V V V V V V T T T T T], here V is for vision.
     *         vision temporal position_ids: [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
     *         vision height position_ids: [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
     *         vision width position_ids: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
     *         text temporal position_ids: [3, 4, 5, 6, 7]
     *         text height position_ids: [3, 4, 5, 6, 7]
     *         text width position_ids: [3, 4, 5, 6, 7]
     *         Here we calculate the text start position_ids as the max vision position_ids plus 1.
     *
     * @param {Tensor} input_ids Indices of input sequence tokens in the vocabulary. Tensor of shape `(batch_size, sequence_length)`.
     * @param {Tensor} image_grid_thw (Optional) The temporal, height and width of feature shape of each image in LLM. Tensor of shape `(num_images, 3)`.
     * @param {Tensor} video_grid_thw (Optional) The temporal, height and width of feature shape of each video in LLM. Tensor of shape `(num_videos, 3)`.
     * @param {Tensor} attention_mask (Optional) Mask to avoid performing attention on padding token indices. Tensor of shape `(batch_size, sequence_length)`.
     * @returns {[Tensor, Tensor]} [position_ids, mrope_position_deltas]
     */
    get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask) {
        // @ts-ignore
        const { vision_config } = this.config;
        const spatial_merge_size = vision_config.spatial_merge_size ?? 2;

        if (image_grid_thw || video_grid_thw) {
            const total_input_ids = input_ids.tolist();
            if (!attention_mask) {
                attention_mask = ones_like(input_ids);
            }

            const attention_mask_list = attention_mask.tolist();
            const position_ids_list = Array.from({ length: 3 }, () =>
                Array.from({ length: input_ids.dims[0] }, () => Array.from({ length: input_ids.dims[1] }, () => 0)),
            );

            const image_grid_thw_list = image_grid_thw ? image_grid_thw.tolist() : [];
            const video_grid_thw_list = video_grid_thw ? video_grid_thw.tolist() : [];
            const state = { image_index: 0, video_index: 0 };

            const mrope_position_deltas = [];
            for (let i = 0; i < total_input_ids.length; ++i) {
                const filtered_ids = total_input_ids[i].filter((_, j) => attention_mask_list[i][j] == 1);

                const llm_pos_ids_list = this._get_multimodal_rope_positions({
                    filtered_ids,
                    image_grid_thw_list,
                    video_grid_thw_list,
                    spatial_merge_size,
                    state,
                });

                const llm_positions = this._reorder_and_write_positions(
                    llm_pos_ids_list,
                    attention_mask_list[i],
                    position_ids_list,
                    i,
                );

                mrope_position_deltas.push(max(llm_positions)[0] + 1 - total_input_ids[i].length);
            }

            return [
                new Tensor('int64', position_ids_list.flat(Infinity), [3, input_ids.dims[0], input_ids.dims[1]]),
                new Tensor('int64', mrope_position_deltas, [mrope_position_deltas.length, 1]),
            ];
        } else {
            return this._get_text_only_rope_index(input_ids, attention_mask);
        }
    }

    async encode_image({ pixel_values, image_grid_thw }) {
        // Qwen2VL exports trace a single image grid. Encode each original image
        // once, before beam expansion, preserving flattened patch order.
        if (['qwen2_vl', 'qwen2_vl_text'].includes(this.config.model_type) && image_grid_thw.dims[0] > 1) {
            const features = [];
            let offset = 0;
            try {
                for (let i = 0; i < image_grid_thw.dims[0]; ++i) {
                    const grid = image_grid_thw.slice([i, i + 1]);
                    const length = Number(grid.data[0] * grid.data[1] * grid.data[2]);
                    features.push(
                        (
                            await sessionRun(this.sessions['vision_encoder'], {
                                pixel_values: pixel_values.slice([offset, offset + length]),
                                [this.image_grid_thw_name]: grid,
                            })
                        ).image_features,
                    );
                    offset += length;
                }
                if (offset !== pixel_values.dims[0])
                    throw new Error('Image grids do not match the number of pixel patches.');
                return cat(features, 0);
            } finally {
                for (const feature of features) feature.dispose();
            }
        }
        const features = (
            await sessionRun(this.sessions['vision_encoder'], {
                pixel_values,
                [this.image_grid_thw_name]: image_grid_thw,
            })
        ).image_features;
        return features;
    }

    _merge_input_ids_with_image_features(kwargs) {
        return default_merge_input_ids_with_image_features({
            // @ts-ignore
            image_token_id: this.config.image_token_id,
            ...kwargs,
        });
    }

    prepare_inputs_for_generation(input_ids, model_inputs, generation_config) {
        setNumLogitsToKeep(this, model_inputs, 1n);

        // Full-history image grids and new-query pixel patches have different
        // indexing contracts. Do not silently scatter old image features into a
        // new image chunk; this continuation needs explicit prepared embeddings.
        if (this._multimodal_generation_config() && model_inputs.pixel_values && !model_inputs.inputs_embeds) {
            const pastLength = model_inputs.past_key_values?.get_seq_length() ?? 0;
            // @ts-ignore Model-specific configuration field.
            const imageToken = this.config.image_token_id;
            if (
                pastLength >= model_inputs.input_ids.dims[1] &&
                model_inputs.input_ids.data.some((id) => id == imageToken)
            ) {
                throw new Error(
                    'Qwen2VL cached raw-image prompts require full input_ids history; supply prepared inputs_embeds for query-only image chunks.',
                );
            }
            if (pastLength && pastLength < model_inputs.input_ids.dims[1]) {
                for (const row of model_inputs.input_ids.tolist()) {
                    if (
                        row.slice(0, pastLength).some((id) => id == imageToken) &&
                        row.slice(pastLength).some((id) => id == imageToken)
                    ) {
                        throw new Error(
                            'Qwen2VL cannot append raw images after an image-containing cache; supply prepared inputs_embeds and matching position_ids/rope_deltas.',
                        );
                    }
                }
            }
        }

        // Caller-supplied prefill positions still need the image-dependent offset
        // on subsequent decode steps, after raw image grids have been cleared.
        if (model_inputs.position_ids && !model_inputs.rope_deltas && model_inputs.image_grid_thw) {
            [, model_inputs.rope_deltas] = this.get_rope_index(
                model_inputs.input_ids,
                model_inputs.image_grid_thw,
                null,
                model_inputs.attention_mask,
            );
        }

        // Overwritten -- in specific circumstances we don't want to forward image inputs to the model
        if (!model_inputs.attention_mask || model_inputs.position_ids) {
            return model_inputs;
        }

        const session = this.sessions['decoder_model_merged'] ?? this.sessions['model'];
        if (!session.inputNames.includes('position_ids')) {
            return model_inputs;
        }

        // Calculate position_ids and rope_deltas
        if (!model_inputs.past_key_values) {
            [model_inputs.position_ids, model_inputs.rope_deltas] = this.get_rope_index(
                model_inputs.input_ids,
                model_inputs.image_grid_thw,
                model_inputs.video_grid_thw,
                model_inputs.attention_mask,
            );
        } else {
            // Keep supplied image data until the unprocessed query is sliced.
            // Shared preparation encodes it only if that query has image tokens.

            const past_length = model_inputs.past_key_values.get_seq_length();

            if (past_length < model_inputs.input_ids.dims[1]) {
                // Externally provided `past_key_values` with full input_ids:
                // Compute full position_ids, then slice to only the new (unprocessed) tokens.
                const [full_position_ids, rope_deltas] = this.get_rope_index(
                    model_inputs.input_ids,
                    model_inputs.image_grid_thw,
                    model_inputs.video_grid_thw,
                    model_inputs.attention_mask,
                );
                model_inputs.rope_deltas = rope_deltas;
                model_inputs.position_ids = full_position_ids.slice(null, null, [past_length, null]);
                model_inputs.input_ids = model_inputs.input_ids.slice(null, [past_length, null]);
            } else {
                // Auto-regressive case: single new token.
                // `rope_deltas` may be absent when generation starts from externally provided `past_key_values`.
                // In that case, recompute from current inputs instead of relying on persisted model state.
                if (!model_inputs.rope_deltas) {
                    [, model_inputs.rope_deltas] = this.get_rope_index(
                        model_inputs.input_ids,
                        model_inputs.image_grid_thw,
                        model_inputs.video_grid_thw,
                        model_inputs.attention_mask,
                    );
                }

                const delta = BigInt(past_length);
                const rope_deltas_list = model_inputs.rope_deltas.map((x) => delta + x);
                model_inputs.position_ids = stack([rope_deltas_list, rope_deltas_list, rope_deltas_list], 0);
            }
        }

        return model_inputs;
    }
}

export class Qwen2VLForCausalLM extends Qwen2VLForConditionalGeneration {}
