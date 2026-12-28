import { PreTrainedModel } from '../modeling_utils.js';

/**
 * VersorMT is an encoder-decoder model which translates directly between any two of its languages.
 * The encoder rotates its inputs and outputs based on `languages`: the indices of the source and target language.
 */
export class VersorMTForConditionalGeneration extends PreTrainedModel {
    forward_params = [
        'input_ids',
        'attention_mask',
        'languages',
        'encoder_outputs',
        'decoder_input_ids',
        'past_key_values',
    ];
}
