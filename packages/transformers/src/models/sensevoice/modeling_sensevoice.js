import { PreTrainedModel } from '../modeling_utils.js';
import { CausalLMOutput } from '../modeling_outputs.js';
import { Tensor } from '../../utils/tensor.js';

export class SenseVoicePreTrainedModel extends PreTrainedModel {}

/**
 * SenseVoice model with a CTC head (non-autoregressive).
 *
 * The output logits start with four prompt frames, which decode to the detected
 * language, emotion, audio event and text normalization tokens
 * (e.g., `<|zh|><|NEUTRAL|><|Speech|><|woitn|>`), followed by the transcription.
 */
export class SenseVoiceModel extends SenseVoicePreTrainedModel {
    /**
     * @param {Object} model_inputs
     * @param {Tensor} model_inputs.input_features Stacked log-Mel features, of shape `[batch_size, sequence_length, feature_size]`.
     * @param {Tensor} model_inputs.attention_mask Mask to avoid attending to padding frames. Mask values selected in `[0, 1]`.
     * @param {Tensor} [model_inputs.language] Language ids of shape `[batch_size]` (see `config.lid_dict`). Defaults to `config.default_language`.
     * @param {Tensor} [model_inputs.textnorm] Text normalization ids of shape `[batch_size]` (see `config.textnorm_dict`). Defaults to `config.default_textnorm`.
     */
    async _call(model_inputs) {
        const batch_size = model_inputs.input_features.dims[0];
        const config = /** @type {any} */ (this.config);
        const make_ids = (/** @type {number} */ id) =>
            new Tensor('int64', new BigInt64Array(batch_size).fill(BigInt(id)), [batch_size]);

        model_inputs = {
            ...model_inputs,
            language: model_inputs.language ?? make_ids(config.lid_dict[config.default_language ?? 'auto']),
            textnorm: model_inputs.textnorm ?? make_ids(config.textnorm_dict[config.default_textnorm ?? 'woitn']),
        };
        return new CausalLMOutput(await super._call(model_inputs));
    }
}
