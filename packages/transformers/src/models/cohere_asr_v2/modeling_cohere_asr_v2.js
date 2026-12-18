import { encoder_forward, PreTrainedModel } from '../modeling_utils.js';

export class CohereAsrV2ForConditionalGeneration extends PreTrainedModel {
    requires_attention_mask = false;
    main_input_name = 'input_features';
    forward_params = ['input_features', 'decoder_input_ids', 'encoder_outputs', 'past_key_values'];

    /**
     * Encode one unpadded chunk. Pass `last_hidden_state` to `generate` as `encoder_outputs`
     * to transcribe it; the other two outputs time its words.
     * @param {{input_features: import('../../utils/tensor.js').Tensor}} inputs Processor features.
     * @returns {Promise<{last_hidden_state: import('../../utils/tensor.js').Tensor, word_timestamp_logits: import('../../utils/tensor.js').Tensor, word_boundary_logits: import('../../utils/tensor.js').Tensor}>}
     */
    async encode(inputs) {
        return await encoder_forward(this, inputs);
    }
}
