import { PreTrainedModel } from '../modeling_utils.js';
import { CausalLMOutput } from '../modeling_outputs.js';

export class GraniteSpeech5PreTrainedModel extends PreTrainedModel {}
export class GraniteSpeech5ForCTC extends GraniteSpeech5PreTrainedModel {
    async _call(model_inputs) {
        return new CausalLMOutput(await super._call(model_inputs));
    }
}
