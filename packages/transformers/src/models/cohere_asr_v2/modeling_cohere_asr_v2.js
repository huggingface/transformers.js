import { CohereAsrForConditionalGeneration } from '../cohere_asr/modeling_cohere_asr.js';
import { encoder_forward } from '../modeling_utils.js';

/**
 * @typedef {Object} CohereAsrV2AlignmentLogits Outputs of the two alignment heads, which run as part of the encoder.
 * @property {import('../../utils/tensor.js').Tensor} word_timestamp_logits Log-probabilities of the word timestamp (CTC) head, of shape `[1, num_frames, vocab_size]`.
 * @property {import('../../utils/tensor.js').Tensor} word_boundary_logits Word-start and word-end logits, of shape `[1, num_spectrogram_frames, 2]`.
 */

export class CohereAsrV2ForConditionalGeneration extends CohereAsrForConditionalGeneration {
    forward_params = ['input_features', 'decoder_input_ids', 'encoder_outputs', 'past_key_values'];

    /**
     * @param {import('../../generation/parameters.js').GenerationFunctionParameters & { return_alignment_logits?: boolean }} options
     * Set `return_alignment_logits` to also return the `alignment_logits` that
     * `CohereAsrV2Processor.align_word_timestamps` turns into word times. The encoder only runs once.
     * @returns {Promise<any>} The generated sequences or, with `return_alignment_logits`, an object which also contains the `alignment_logits`.
     */
    async generate({ return_alignment_logits = false, ...kwargs }) {
        if (!return_alignment_logits) {
            return await super.generate(kwargs);
        }
        const { last_hidden_state, ...alignment_logits } = await encoder_forward(this, kwargs);
        const outputs = await super.generate({
            ...kwargs,
            encoder_outputs: last_hidden_state,
            return_dict_in_generate: true,
        });
        return { ...outputs, alignment_logits };
    }
}
