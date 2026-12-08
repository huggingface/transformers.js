import { decoder_forward, encoder_forward, PreTrainedModel } from '../modeling_utils.js';

function disposeOutputs(outputs) {
    for (const tensor of Object.values(outputs)) tensor.dispose();
}

export class CohereAsrV2ForConditionalGeneration extends PreTrainedModel {
    main_input_name = 'input_features';
    forward_params = [
        'input_features',
        'attention_mask',
        'decoder_input_ids',
        'encoder_outputs',
        'past_key_values',
        '_generation_state',
    ];

    /**
     * Encode one chunk. The caller owns the returned cross-attention tensors and optional timing logits.
     * @param {{input_features: import('../../utils/tensor.js').Tensor, attention_mask?: import('../../utils/tensor.js').Tensor}} inputs Processor features and right-padding mask.
     * @param {boolean} [includeTiming=false] Retain the CTC and word-boundary heads for alignment.
     * @returns {Promise<Record<string, import('../../utils/tensor.js').Tensor>>}
     */
    async encode({ input_features, attention_mask }, includeTiming = false) {
        const [batch, frames] = input_features.dims;
        if (batch !== 1) throw new Error('Cohere Transcribe 2 expects one audio chunk per encoder call.');
        let valid = frames;
        if (attention_mask) {
            if (attention_mask.dims[0] !== batch || attention_mask.dims[1] !== frames) {
                throw new Error('attention_mask must have one entry per mel frame.');
            }
            const end = attention_mask.data.findIndex((value) => !value);
            if (end !== -1) valid = end;
        }
        if (!valid) throw new Error('Cohere Transcribe 2 requires at least one valid mel frame.');
        if (valid < frames) input_features = input_features.slice(null, [0, valid], null);
        const outputs = await encoder_forward(this, { input_features });
        if (!includeTiming) {
            for (const name of ['word_timestamp_logits', 'word_boundary_logits']) {
                outputs[name].dispose();
                delete outputs[name];
            }
        }
        return outputs;
    }

    async forward(inputs) {
        const encoder_outputs = inputs.encoder_outputs ?? (await this.encode(inputs));
        try {
            const session = this.sessions.decoder_model_merged;
            for (const { name, type } of session.inputMetadata) {
                if (name.startsWith('cross_attn.') && encoder_outputs[name]?.type !== type) {
                    throw new Error(
                        `Decoder expects ${name} to be ${type}; use matching encoder and decoder cache dtypes.`,
                    );
                }
            }
            const step = inputs._generation_state;
            if (step) step.past = inputs.past_key_values;
            const outputs = await decoder_forward(
                this,
                {
                    ...encoder_outputs,
                    input_ids: inputs.decoder_input_ids,
                    past_key_values: inputs.past_key_values,
                },
                true,
            );
            if (step) step.outputs = outputs;
            return outputs;
        } finally {
            if (!inputs.encoder_outputs) disposeOutputs(encoder_outputs);
        }
    }

    async _prepare_encoder_decoder_kwargs_for_generation({ model_inputs }) {
        const outputs = await this.encode(model_inputs);
        model_inputs._generation_state.encoded = outputs;
        return { ...model_inputs, encoder_outputs: outputs };
    }

    _prepare_model_inputs(params) {
        const result = super._prepare_model_inputs(params);
        if (!result.inputs_tensor && result.model_inputs.encoder_outputs) {
            // When only cross-attention state is supplied, generation reads the
            // batch size from one of its tensors instead of the mel features.
            const name = 'cross_attn.0.key';
            result.model_input_name = name;
            result.inputs_tensor = result.model_inputs[name] = result.model_inputs.encoder_outputs[name];
        }
        return result;
    }

    async generate(options) {
        // The shared generation loop releases its final cache on success. Keep
        // the current step reachable if sampling, decoding or a streamer throws.
        const step = { encoded: null, past: null, outputs: null };
        try {
            return await super.generate({
                ...options,
                _generation_state: step,
            });
        } catch (error) {
            const owned = new Set([...Object.values(step.outputs ?? {}), ...Object.values(step.past ?? {})]);
            for (const tensor of Object.values(options.past_key_values ?? {})) owned.delete(tensor);
            for (const tensor of owned) if (tensor.location === 'gpu-buffer') tensor.dispose();
            throw error;
        } finally {
            if (step.encoded) disposeOutputs(step.encoded);
        }
    }
}
