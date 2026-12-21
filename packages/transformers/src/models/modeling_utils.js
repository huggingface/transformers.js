/**
 * @file Base model class and shared runtime helpers.
 *
 * `PreTrainedModel` owns inference sessions, model configuration, direct forward
 * calls, and token generation. Architecture-specific model classes extend it,
 * while most applications load it through an `AutoModel*` class or a pipeline.
 *
 * @module models
 */

import { Callable } from '../utils/generic.js';
import { constructSessions, sessionRun } from './session.js';
import { AutoConfig, getCacheNames } from '../configs.js';
import {
    Tensor,
    full_like,
    cat,
    zeros_like,
    ones_like,
    ones,
    index_select,
    index_select_async,
} from '../utils/tensor.js';
import { DataTypeMap } from '../utils/dtypes.js';

// These will be populated by registry.js
export let MODEL_MAPPING_NAMES = null;

/**
 * Register task mappings (called by registry.js after defining full mappings)
 * @param {Object} mappings - Object with mapping names as keys
 */
export function registerTaskMappings(mappings) {
    MODEL_MAPPING_NAMES = mappings;
}
import { GITHUB_ISSUE_URL } from '../utils/constants.js';
import { getModelJSON } from '../utils/hub.js';
import { Seq2SeqLMOutput } from './modeling_outputs.js';
import {
    LogitsProcessorList,
    ForcedBOSTokenLogitsProcessor,
    ForcedEOSTokenLogitsProcessor,
    SuppressTokensLogitsProcessor,
    SuppressTokensAtBeginLogitsProcessor,
    NoRepeatNGramLogitsProcessor,
    RepetitionPenaltyLogitsProcessor,
    NoBadWordsLogitsProcessor,
    MinLengthLogitsProcessor,
    MinNewTokensLengthLogitsProcessor,
    TemperatureLogitsWarper,
    ClassifierFreeGuidanceLogitsProcessor,
} from '../generation/logits_process.js';
import { GenerationConfig } from '../generation/configuration_utils.js';
import { EosTokenCriteria, MaxLengthCriteria, StoppingCriteriaList } from '../generation/stopping_criteria.js';
import { LogitsSampler } from '../generation/logits_sampler.js';
import { BeamSearchScorer } from '../generation/beam_search.js';
import { selectBeamCandidates } from '../generation/beam_search_utils.js';
import { DefaultProgressCallback, pick } from '../utils/core.js';
import { log_softmax } from '../utils/maths.js';
import { ModelOutput } from './modeling_outputs.js';
import { logger } from '../utils/logger.js';
import { DynamicCache } from '../cache_utils.js';
import { get_model_files } from '../utils/model_registry/get_model_files.js';
import { get_file_metadata } from '../utils/model_registry/get_file_metadata.js';
import { MODEL_SESSION_CONFIG, MODEL_TYPES } from './session_config.js';

/**
 * Converts an array or Tensor of integers to an int64 Tensor.
 * @param {any[]|Tensor} items The input integers to be converted.
 * @returns {Tensor} The int64 Tensor with the converted values.
 * @throws {Error} If the input array is empty or the input is a batched Tensor and not all sequences have the same length.
 * @private
 */
function toI64Tensor(items) {
    if (items instanceof Tensor) {
        return items;
    }
    // items is an array
    if (items.length === 0) {
        throw Error('items must be non-empty');
    }

    if (Array.isArray(items[0])) {
        // batched
        if (items.some((x) => x.length !== items[0].length)) {
            throw Error(
                "Unable to create tensor, you should probably activate truncation and/or padding with 'padding=True' and/or 'truncation=True' to have batched tensors with the same length.",
            );
        }

        return new Tensor('int64', BigInt64Array.from(items.flat().map((x) => BigInt(x))), [
            items.length,
            items[0].length,
        ]);
    } else {
        //flat
        return new Tensor('int64', BigInt64Array.from(items.map((x) => BigInt(x))), [1, items.length]);
    }
}

/**
 * Creates a boolean tensor with a single value.
 * @param {boolean} value The value of the tensor.
 * @returns {Tensor} The boolean tensor.
 * @private
 */
export function boolTensor(value) {
    return new Tensor('bool', [value], [1]);
}

export { MODEL_TYPES } from './session_config.js';

/**
 * Runtime-only model type configuration (forward functions, generation flags).
 * Session/file configuration lives in `MODEL_SESSION_CONFIG` (session_config.js)
 * and is merged in at lookup time by `resolveTypeConfig` to avoid duplication.
 */
const MODEL_RUNTIME_CONFIG = {
    [MODEL_TYPES.GradiumPhononTTS]: { can_generate: true },
    [MODEL_TYPES.DecoderOnly]: {
        can_generate: true,
        forward: decoder_forward,
        prepare_inputs: decoder_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.DecoderOnlyWithoutHead]: {
        can_generate: false,
        forward: decoder_forward,
        prepare_inputs: decoder_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.Seq2Seq]: {
        can_generate: true,
        forward: seq2seq_forward,
        prepare_inputs: encoder_decoder_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.Vision2Seq]: {
        can_generate: true,
        forward: seq2seq_forward,
        prepare_inputs: encoder_decoder_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.Musicgen]: {
        can_generate: true,
        forward: seq2seq_forward,
    },
    [MODEL_TYPES.EncoderDecoder]: {
        can_generate: false,
        forward: seq2seq_forward,
    },
    [MODEL_TYPES.ImageTextToText]: {
        can_generate: true,
        forward: image_text_to_text_forward,
        prepare_inputs: multimodal_text_to_text_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.AudioTextToText]: {
        can_generate: true,
        forward: audio_text_to_text_forward,
        prepare_inputs: multimodal_text_to_text_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.ImageAudioTextToText]: {
        can_generate: true,
        prepare_inputs: multimodal_text_to_text_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.Phi3V]: {
        can_generate: true,
        prepare_inputs: multimodal_text_to_text_prepare_inputs_for_generation,
    },
    [MODEL_TYPES.MultiModality]: {
        can_generate: true,
    },
    [MODEL_TYPES.AutoEncoder]: {
        can_generate: false,
        forward: auto_encoder_forward,
    },
    [MODEL_TYPES.Chatterbox]: {
        can_generate: true,
        forward: encoder_forward,
    },
    [MODEL_TYPES.VoxtralRealtime]: {
        can_generate: true,
        prepare_inputs: decoder_prepare_inputs_for_generation,
    },
    default: {
        can_generate: false,
        forward: encoder_forward,
    },
};

/**
 * Resolves the model type config for a given class name and config.
 * @param {string} modelName The name of the class being used to load.
 * @param {Object} config The model config.
 * @returns {{ typeConfig: Object, textOnly: boolean, modelType: number|undefined }}
 */
function resolveTypeConfig(modelName, config) {
    let modelType = MODEL_TYPE_MAPPING.get(modelName);
    let textOnly = false;

    // Detect cross-architecture loading: e.g., ForCausalLM class loading a ForConditionalGeneration model.
    // In this case, use the native architecture's type config (for forward/sessions) in text-only mode.
    const nativeArch = config?.architectures?.[0];
    if (
        nativeArch &&
        nativeArch !== modelName &&
        modelName?.endsWith('ForCausalLM') &&
        nativeArch.endsWith('ForConditionalGeneration')
    ) {
        const nativeType = MODEL_TYPE_MAPPING.get(nativeArch);
        if (nativeType !== undefined) {
            modelType = nativeType;
            textOnly = true;
        }
    }

    const runtimeConfig = MODEL_RUNTIME_CONFIG[modelType] ?? MODEL_RUNTIME_CONFIG.default;
    const sessionConfig = MODEL_SESSION_CONFIG[modelType] ?? MODEL_SESSION_CONFIG.default;
    return { typeConfig: { ...runtimeConfig, ...sessionConfig }, textOnly, modelType };
}

export const MODEL_TYPE_MAPPING = new Map();
export const MODEL_NAME_TO_CLASS_MAPPING = new Map();
export const MODEL_CLASS_TO_NAME_MAPPING = new Map();

/**
 * A base class for pretrained models that provides the model configuration and inference sessions.
 */
export class PreTrainedModel extends Callable {
    main_input_name = 'input_ids';
    forward_params = ['input_ids', 'attention_mask'];

    _return_dict_in_generate_keys = null;

    /**
     * Create a model from configuration and inference sessions.
     * @param {import('../configs.js').PretrainedConfig} config The model configuration.
     * @param {Record<string, any>} sessions The inference sessions for the model.
     * @param {Record<string, Object>} configs Additional configuration files (e.g., generation_config.json).
     */
    constructor(config, sessions, configs) {
        super();

        this.config = config;
        this.sessions = sessions;
        this.configs = configs;

        const modelName = MODEL_CLASS_TO_NAME_MAPPING.get(this.constructor);
        const { typeConfig } = resolveTypeConfig(modelName, config);

        this.can_generate = typeConfig.can_generate;
        this._forward = typeConfig.forward;
        this._prepare_inputs_for_generation = typeConfig.prepare_inputs;

        if (this.can_generate) {
            this.forward_params.push('past_key_values');
        }

        /** @type {import('../configs.js').TransformersJSConfig} */
        this.custom_config = this.config['transformers.js_config'] ?? {};
    }

    /**
     * Disposes of all the ONNX sessions that were created during inference.
     * @returns {Promise<void[]>} Resolves after each session has been released.
     * @todo Use https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/FinalizationRegistry
     */
    async dispose() {
        const promises = [];
        for (const session of Object.values(this.sessions)) {
            promises.push(session.release?.());
        }
        return await Promise.all(promises);
    }

    /**
     * Instantiate one of the model classes of the library from a pretrained model.
     *
     * The model class to instantiate is selected based on the `model_type` property of the config object
     * (either passed as an argument or loaded from `pretrained_model_name_or_path` if possible)
     *
     * @param {string} pretrained_model_name_or_path The name or path of the pretrained model. Can be either:
     * - A string, the *model ID* of a pretrained model hosted inside a model repo on huggingface.co.
     *   Valid model IDs can be located at the root level, like `bert-base-uncased`, or namespaced under a
     *   user or organization name, like `dbmdz/bert-base-german-cased`.
     * - A path to a *directory* containing model weights, e.g., `./my_model_directory/`.
     * @param {import('../utils/hub.js').PretrainedModelOptions} options Additional options for loading the model.
     *
     * @returns {Promise<PreTrainedModel>} A model instance with ready inference sessions.
     */
    static async from_pretrained(
        pretrained_model_name_or_path,
        {
            progress_callback = null,
            config = null,
            cache_dir = null,
            local_files_only = false,
            revision = 'main',
            model_file_name = null,
            subfolder = 'onnx',
            device = null,
            dtype = null,
            use_external_data_format = null,
            session_options = {},
            env: sessionEnv = {},
        } = {},
    ) {
        const options = {
            progress_callback,
            config,
            cache_dir,
            local_files_only,
            revision,
            model_file_name,
            subfolder,
            device,
            dtype,
            use_external_data_format,
            session_options,
            env: sessionEnv,
        };

        const modelName = MODEL_CLASS_TO_NAME_MAPPING.get(this);

        config = options.config = await AutoConfig.from_pretrained(pretrained_model_name_or_path, options);

        const { typeConfig, textOnly, modelType } = resolveTypeConfig(modelName, config);

        if (modelType === undefined) {
            const type = modelName ?? config?.model_type;
            if (type !== 'custom') {
                logger.warn(
                    `Model type for '${type}' not found, assuming encoder-only architecture. Please report this at ${GITHUB_ISSUE_URL}.`,
                );
            }
        }

        // If a progress callback is provided AND it hasn't already been wrapped
        // by pipeline() (which does its own aggregation), gather file metadata
        // upfront so we can emit `progress_total` events. This lets consumers
        // render a single overall progress bar when calling from_pretrained() directly.
        if (progress_callback && !(progress_callback instanceof DefaultProgressCallback)) {
            /** @type {import('../utils/core.js').FilesLoadingMap} */
            const files_loading = {};

            try {
                const expected_files = await get_model_files(pretrained_model_name_or_path, options);

                const metadata = await Promise.all(
                    expected_files.map((file) => get_file_metadata(pretrained_model_name_or_path, file, options)),
                );
                metadata.forEach((m, i) => {
                    if (m.exists) {
                        // config.json is fetched by AutoConfig.from_pretrained() above
                        const isAlreadyLoaded = expected_files[i] === 'config.json';
                        files_loading[expected_files[i]] = {
                            loaded: isAlreadyLoaded ? (m.size ?? 0) : 0,
                            total: m.size ?? 0,
                        };
                    }
                });
            } catch (e) {
                // If we fail to get metadata, we can still proceed without total progress.
                // This may happen with local-only models or custom cache setups.
                logger.warn(`Unable to fetch model file metadata for total progress tracking: ${e}`);
            }

            if (Object.keys(files_loading).length > 0) {
                options.progress_callback = new DefaultProgressCallback(progress_callback, files_loading);
            }
        }

        const sessions = typeConfig.sessions(config, options, textOnly);
        const promises = [
            constructSessions(pretrained_model_name_or_path, sessions, options, typeConfig.cache_sessions),
        ];
        if (typeConfig.optional_configs) {
            promises.push(get_optional_configs(pretrained_model_name_or_path, typeConfig.optional_configs, options));
        }
        const info = await Promise.all(promises);

        // @ts-ignore
        return new this(config, ...info);
    }

    /**
     * Runs the model with the provided inputs.
     * @param {Object} model_inputs Object containing input tensors.
     * @returns {Promise<Object>} Object containing output tensors.
     */
    async _call(model_inputs) {
        return await this.forward(model_inputs);
    }

    /**
     * Run the model's forward pass.
     * @param {Object} model_inputs The input data to the model in the format specified in the ONNX model.
     * @returns {Promise<Object>} The output data from the model in the format specified in the ONNX model.
     */
    async forward(model_inputs) {
        return await this._forward(this, model_inputs);
    }

    /**
     * Get the model's generation config, if it exists.
     * @returns {GenerationConfig|null} The model's generation config if it exists, otherwise `null`.
     */
    get generation_config() {
        return this.configs?.generation_config ?? null;
    }

    /**
     * @param {GenerationConfig} generation_config
     * @param {number} input_ids_seq_length The starting sequence length for the input ids.
     * @returns {LogitsProcessorList}
     * @private
     */
    _get_logits_processor(
        generation_config,
        input_ids_seq_length,
        // encoder_input_ids, TODO
        // prefix_allowed_tokens_fn, TODO
        logits_processor = null,
    ) {
        const processors = new LogitsProcessorList();

        // if (generation_config.diversity_penalty !== null && generation_config.diversity_penalty > 0.0) {
        //     processors.push(new HammingDiversityLogitsProcessor(
        //         generation_config.diversity_penalty,
        //         generation_config.num_beams,
        //         generation_config.num_beam_groups
        //     ));
        // }

        // if (generation_config.encoder_repetition_penalty !== null && generation_config.encoder_repetition_penalty !== 1.0) {
        //     processors.push(new EncoderRepetitionPenaltyLogitsProcessor(
        //         generation_config.encoder_repetition_penalty,
        //         encoder_input_ids
        //     ));
        // }

        if (generation_config.repetition_penalty !== null && generation_config.repetition_penalty !== 1.0) {
            processors.push(new RepetitionPenaltyLogitsProcessor(generation_config.repetition_penalty));
        }

        if (generation_config.no_repeat_ngram_size !== null && generation_config.no_repeat_ngram_size > 0) {
            processors.push(new NoRepeatNGramLogitsProcessor(generation_config.no_repeat_ngram_size));
        }

        // if (generation_config.encoder_no_repeat_ngram_size !== null && generation_config.encoder_no_repeat_ngram_size > 0) {
        //     if (this.config.is_encoder_decoder) {
        //         processors.push(new EncoderNoRepeatNGramLogitsProcessor(
        //             generation_config.encoder_no_repeat_ngram_size,
        //             encoder_input_ids
        //         ));
        //     } else {
        //         throw new Error("It's impossible to use `encoder_no_repeat_ngram_size` with decoder-only architecture");
        //     }
        // }

        if (generation_config.bad_words_ids !== null) {
            processors.push(
                new NoBadWordsLogitsProcessor(generation_config.bad_words_ids, generation_config.eos_token_id),
            );
        }

        if (
            generation_config.min_length !== null &&
            generation_config.eos_token_id !== null &&
            generation_config.min_length > 0
        ) {
            processors.push(new MinLengthLogitsProcessor(generation_config.min_length, generation_config.eos_token_id));
        }

        if (
            generation_config.min_new_tokens !== null &&
            generation_config.eos_token_id !== null &&
            generation_config.min_new_tokens > 0
        ) {
            processors.push(
                new MinNewTokensLengthLogitsProcessor(
                    input_ids_seq_length,
                    generation_config.min_new_tokens,
                    generation_config.eos_token_id,
                ),
            );
        }

        // if (prefix_allowed_tokens_fn !== null) {
        //     processors.push(new PrefixConstrainedLogitsProcessor(
        //         prefix_allowed_tokens_fn,
        //         generation_config.num_beams / generation_config.num_beam_groups
        //     ));
        // }

        if (generation_config.forced_bos_token_id !== null) {
            processors.push(new ForcedBOSTokenLogitsProcessor(generation_config.forced_bos_token_id));
        }

        if (generation_config.forced_eos_token_id !== null) {
            processors.push(
                new ForcedEOSTokenLogitsProcessor(generation_config.max_length, generation_config.forced_eos_token_id),
            );
        }

        // if (generation_config.remove_invalid_values === true) {
        //     processors.push(new InfNanRemoveLogitsProcessor());
        // }

        // if (generation_config.exponential_decay_length_penalty !== null) {
        //     processors.push(new ExponentialDecayLengthPenalty(
        //         generation_config.exponential_decay_length_penalty,
        //         generation_config.eos_token_id,
        //         input_ids_seq_length
        //     ));
        // }

        if (generation_config.suppress_tokens !== null) {
            processors.push(new SuppressTokensLogitsProcessor(generation_config.suppress_tokens));
        }

        if (generation_config.begin_suppress_tokens !== null) {
            const begin_index =
                input_ids_seq_length > 1 || generation_config.forced_bos_token_id === null
                    ? input_ids_seq_length
                    : input_ids_seq_length + 1;

            processors.push(
                new SuppressTokensAtBeginLogitsProcessor(generation_config.begin_suppress_tokens, begin_index),
            );
        }

        // DEPRECATED: https://github.com/huggingface/transformers/pull/29485
        // if (generation_config.forced_decoder_ids !== null) {
        //     processors.push(new ForceTokensLogitsProcessor(generation_config.forced_decoder_ids));
        // }

        // 8. prepare batched CFG externally
        if (generation_config.guidance_scale !== null && generation_config.guidance_scale > 1) {
            processors.push(new ClassifierFreeGuidanceLogitsProcessor(generation_config.guidance_scale));
        }

        if (generation_config.temperature === 0 && generation_config.do_sample) {
            logger.warn(
                '`do_sample` changed to false because `temperature: 0` implies greedy sampling (always selecting the most likely token), which is incompatible with `do_sample: true`.',
            );
            generation_config.do_sample = false;
        }

        if (generation_config.do_sample) {
            if (generation_config.temperature !== null && generation_config.temperature !== 1.0) {
                processors.push(new TemperatureLogitsWarper(generation_config.temperature));
            }
            // TODO: Add TopPLogitsWarper and TopKLogitsWarper
            // if (generation_config.top_k !== null && generation_config.top_k !== 0) {
            //     processors.push(new TopKLogitsWarper(generation_config.top_k));
            // }
            // if (generation_config.top_p !== null && generation_config.top_p < 1.0) {
            //     processors.push(new TopPLogitsWarper(generation_config.top_p));
            // }
        }

        if (logits_processor !== null) {
            processors.extend(logits_processor);
        }

        // `LogitNormalization` should always be the last logit processor, when present
        // if (generation_config.renormalize_logits === true) {
        //     processors.push(new LogitNormalization());
        // }

        return processors;
    }

    /**
     * This function merges multiple generation configs together to form a final generation config to be used by the model for text generation.
     * It first creates an empty `GenerationConfig` object, then it applies the model's own `generation_config` property to it. Finally, if a `generation_config` object was passed in the arguments, it overwrites the corresponding properties in the final config with those of the passed config object.
     * @param {GenerationConfig|null} generation_config A `GenerationConfig` object containing generation parameters.
     * @param {Object} kwargs Additional generation parameters to be used in place of those in the `generation_config` object.
     * @returns {GenerationConfig} The final generation config object to be used by the model for text generation.
     */
    _prepare_generation_config(generation_config, kwargs, cls = GenerationConfig) {
        // Create empty generation config (contains defaults)
        // We pass `this.config` so that if `eos_token_id` or `bos_token_id` exist in the model's config, we will use them
        const config = { ...this.config };
        for (const key of ['decoder', 'generator', 'text_config']) {
            // Special case: some models have generation attributes set in the decoder.
            // Use them if still unset in the generation config.
            if (key in config) {
                Object.assign(config, config[key]);
            }
        }

        const gen_config = new cls(config);

        // Apply model's generation config, if it exists
        Object.assign(gen_config, this.generation_config ?? {});

        // Next, use any generation config specified by the user
        // when calling `generate`
        if (generation_config) {
            Object.assign(gen_config, generation_config);
        }

        // Finally, if any kwargs were passed, use them to overwrite
        if (kwargs) {
            Object.assign(gen_config, pick(kwargs, Object.getOwnPropertyNames(gen_config)));
        }

        return gen_config;
    }

    /**
     *
     * @param {GenerationConfig} generation_config
     * @param {import('../generation/stopping_criteria.js').StoppingCriteria|import('../generation/stopping_criteria.js').StoppingCriteria[]|StoppingCriteriaList} [stopping_criteria=null]
     */
    _get_stopping_criteria(generation_config, stopping_criteria = null) {
        const criteria = new StoppingCriteriaList();

        if (generation_config.max_length !== null) {
            criteria.push(
                new MaxLengthCriteria(generation_config.max_length, this.config.max_position_embeddings ?? null),
            );
        }
        // if (generation_config.max_time !== null) {
        //     criteria.push(new MaxTimeCriteria(generation_config.max_time));
        // }
        if (generation_config.eos_token_id !== null) {
            criteria.push(new EosTokenCriteria(generation_config.eos_token_id));
        }

        if (stopping_criteria) {
            criteria.extend(stopping_criteria);
        }
        return criteria;
    }

    /**
     * Confirms that the model class is compatible with generation.
     * If not, raises an exception that points to the right class to use.
     */
    _validate_model_class() {
        if (!this.can_generate) {
            const generate_compatible_mappings = [
                MODEL_MAPPING_NAMES.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
                // MODEL_MAPPING_NAMES.MODEL_FOR_CAUSAL_IMAGE_MODELING_MAPPING, // TODO
                MODEL_MAPPING_NAMES.MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES,
                MODEL_MAPPING_NAMES.MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES,
                MODEL_MAPPING_NAMES.MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES,
            ].filter(Boolean); // Filter out null mappings (in case registry hasn't loaded yet)

            const modelName = MODEL_CLASS_TO_NAME_MAPPING.get(this.constructor);

            const generate_compatible_classes = new Set();
            const modelType = this.config.model_type;
            for (const model_mapping of generate_compatible_mappings) {
                const supported_models = model_mapping?.get(modelType);
                if (supported_models) {
                    generate_compatible_classes.add(supported_models);
                }
            }

            let errorMessage = `The current model class (${modelName}) is not compatible with \`.generate()\`, as it doesn't have a language model head.`;
            if (generate_compatible_classes.size > 0) {
                errorMessage += ` Please use the following class instead: ${[...generate_compatible_classes].join(', ')}`;
            }
            throw Error(errorMessage);
        }
    }

    prepare_inputs_for_generation(...args) {
        if (!this._prepare_inputs_for_generation) {
            throw new Error('prepare_inputs_for_generation is not implemented for this model.');
        }
        return this._prepare_inputs_for_generation(this, ...args);
    }

    /**
     *
     * @param {Object} inputs
     * @param {bigint[][]} inputs.generated_input_ids
     * @param {Object} inputs.outputs
     * @param {Object} inputs.model_inputs
     * @param {boolean} inputs.is_encoder_decoder
     * @returns {Object} The updated model inputs for the next generation iteration.
     */
    _update_model_kwargs_for_generation({ generated_input_ids, outputs, model_inputs, is_encoder_decoder }) {
        // update past_key_values
        model_inputs['past_key_values'] = getPastKeyValues(outputs, model_inputs.past_key_values);

        // update inputs for next run
        model_inputs['input_ids'] = new Tensor('int64', generated_input_ids.flat(), [generated_input_ids.length, 1]);

        if (!is_encoder_decoder) {
            // update attention mask
            model_inputs.attention_mask = cat(
                [model_inputs.attention_mask, ones([model_inputs.attention_mask.dims[0], 1])],
                1,
            );
        } else if ('decoder_attention_mask' in model_inputs) {
            model_inputs.decoder_attention_mask = cat(
                [model_inputs.decoder_attention_mask, ones([model_inputs.decoder_attention_mask.dims[0], 1])],
                1,
            );
        }

        // force recreate position_ids in next iteration
        model_inputs['position_ids'] = null;

        return model_inputs;
    }

    /**
     * This function extracts the model-specific `inputs` for generation.
     * @param {Object} params
     * @param {Tensor} [params.inputs=null]
     * @param {number} [params.bos_token_id=null]
     * @param {Record<string, Tensor|number[]>} [params.model_kwargs]
     * @returns {{inputs_tensor: Tensor, model_inputs: Record<string, Tensor> & {past_key_values?: DynamicCache}, model_input_name: string}} The model-specific inputs for generation.
     */
    _prepare_model_inputs({ inputs, bos_token_id, model_kwargs }) {
        const model_inputs = pick(model_kwargs, this.forward_params);
        const input_name = this.main_input_name;
        if (input_name in model_inputs) {
            if (inputs) {
                throw new Error(
                    '`inputs`: {inputs}` were passed alongside {input_name} which is not allowed. ' +
                        'Make sure to either pass {inputs} or {input_name}=...',
                );
            }
        } else {
            model_inputs[input_name] = inputs;
        }

        const inputs_tensor = model_inputs[input_name];

        return { inputs_tensor, model_inputs, model_input_name: input_name };
    }

    async _prepare_encoder_decoder_kwargs_for_generation({
        inputs_tensor,
        model_inputs,
        model_input_name,
        generation_config,
    }) {
        if (
            this.sessions['model'].inputNames.includes('inputs_embeds') &&
            !model_inputs.inputs_embeds &&
            '_prepare_inputs_embeds' in this
        ) {
            // Encoder expects `inputs_embeds` instead of `input_ids`
            const { input_ids, pixel_values, attention_mask, ...kwargs } = model_inputs;
            // @ts-ignore
            const prepared_inputs = await this._prepare_inputs_embeds(model_inputs);
            model_inputs = {
                ...kwargs,
                ...pick(prepared_inputs, ['inputs_embeds', 'attention_mask']),
            };
        }
        let { last_hidden_state } = await encoder_forward(this, model_inputs);
        const owned = new Set([last_hidden_state]);
        try {
            // Add a null encoder input for classifier-free guidance.
            if (generation_config.guidance_scale !== null && generation_config.guidance_scale > 1) {
                const null_state = full_like(last_hidden_state, 0.0);
                owned.add(null_state);
                last_hidden_state = cat([last_hidden_state, null_state], 0);
                owned.add(last_hidden_state);

                if ('attention_mask' in model_inputs) {
                    const null_mask = zeros_like(model_inputs.attention_mask);
                    owned.add(null_mask);
                    model_inputs.attention_mask = cat([model_inputs.attention_mask, null_mask], 0);
                }
            } else if (model_inputs.decoder_input_ids) {
                // A single encoder input may serve multiple decoder prefixes.
                const decoder_input_ids_batch_size = toI64Tensor(model_inputs.decoder_input_ids).dims[0];
                if (decoder_input_ids_batch_size !== last_hidden_state.dims[0]) {
                    if (last_hidden_state.dims[0] !== 1) {
                        throw new Error(
                            `The encoder outputs have a different batch size (${last_hidden_state.dims[0]}) than the decoder inputs (${decoder_input_ids_batch_size}).`,
                        );
                    }
                    last_hidden_state = cat(
                        Array.from({ length: decoder_input_ids_batch_size }, () => last_hidden_state),
                        0,
                    );
                    owned.add(last_hidden_state);
                }
            }
            model_inputs.encoder_outputs = last_hidden_state;
            // Transfer only the final encoder state to generate's outer cleanup.
            owned.delete(last_hidden_state);
            return model_inputs;
        } finally {
            for (const tensor of owned) tensor.dispose();
        }
    }

    /**
     * Prepares `decoder_input_ids` for generation with encoder-decoder models
     * @param {*} param0
     */
    _prepare_decoder_input_ids_for_generation({
        batch_size,
        model_input_name,
        model_kwargs,
        decoder_start_token_id,
        bos_token_id,
        generation_config,
    }) {
        let { decoder_input_ids, ...model_inputs } = model_kwargs;

        // Prepare input ids if the user has not defined `decoder_input_ids` manually.
        if (!(decoder_input_ids instanceof Tensor)) {
            if (!decoder_input_ids) {
                decoder_start_token_id ??= bos_token_id;

                if (this.config.model_type === 'musicgen') {
                    // Custom logic (TODO: move to Musicgen class)
                    decoder_input_ids = Array.from(
                        {
                            // @ts-expect-error TS2339
                            length: batch_size * this.config.decoder.num_codebooks,
                        },
                        () => [decoder_start_token_id],
                    );
                } else if (Array.isArray(decoder_start_token_id)) {
                    if (decoder_start_token_id.length !== batch_size) {
                        throw new Error(
                            `\`decoder_start_token_id\` expected to have length ${batch_size} but got ${decoder_start_token_id.length}`,
                        );
                    }
                    decoder_input_ids = decoder_start_token_id;
                } else {
                    decoder_input_ids = Array.from(
                        {
                            length: batch_size,
                        },
                        () => [decoder_start_token_id],
                    );
                }
            } else if (!Array.isArray(decoder_input_ids[0])) {
                // Correct batch size
                decoder_input_ids = Array.from(
                    {
                        length: batch_size,
                    },
                    () => decoder_input_ids,
                );
            }
            decoder_input_ids = toI64Tensor(decoder_input_ids);
        }

        model_inputs['decoder_attention_mask'] = ones_like(decoder_input_ids);

        return { input_ids: decoder_input_ids, model_inputs };
    }

    /**
     * Generate token sequences with a language-modeling head.
     * Returned attentions use step/layer/tensor layout with global forward rows.
     * Beam dictionary outputs include `beam_indices` (global parent rows, one column per generated
     * token starting at column zero, including EOS, padded with -1) and `sequence_lengths`
     * (valid lengths including the decoder prefix and EOS). Attention tensors remain caller-owned.
     * @param {import('../generation/parameters.js').GenerationFunctionParameters} options
     * @returns {Promise<ModelOutput|Tensor>} The output of the model, which can contain the generated token ids, attentions, and scores.
     */
    async generate({
        inputs = null,
        generation_config = null,
        logits_processor = null,
        stopping_criteria = null,
        streamer = null,

        // inputs_attention_mask = null,
        ...kwargs
    }) {
        this._validate_model_class();

        // Update generation config with defaults and kwargs
        generation_config = this._prepare_generation_config(generation_config, kwargs);

        // 3. Define model inputs
        let { inputs_tensor, model_inputs, model_input_name } = this._prepare_model_inputs({
            inputs,
            model_kwargs: /** @type {Record<string, Tensor|number[]>} */ (kwargs),
        });

        const is_encoder_decoder = this.config.is_encoder_decoder;
        if (generation_config.num_beams > 1) {
            const modality_inputs = [
                'pixel_values',
                'pixel_values_videos',
                'audio_values',
                'input_features',
                'image_grid_thw',
                'video_grid_thw',
            ];
            if (!is_encoder_decoder && modality_inputs.some((key) => model_inputs[key] != null)) {
                throw new Error('Beam search does not yet support decoder-only multimodal inputs.');
            }
        }

        let owned_encoder_output = null;
        try {
            // 4. Define other model kwargs
            if (!is_encoder_decoder) {
                // decoder-only models should use left-padding for generation
            } else if (!('encoder_outputs' in model_inputs)) {
                // if model is encoder decoder encoder_outputs are created
                // and added to `model_kwargs`
                model_inputs = await this._prepare_encoder_decoder_kwargs_for_generation({
                    inputs_tensor,
                    model_inputs,
                    model_input_name,
                    generation_config,
                });
                owned_encoder_output = model_inputs.encoder_outputs;
            }

            // 5. Prepare `input_ids` which will be used for auto-regressive generation
            // TODO: Update to align with HF transformers' implementation
            let input_ids;
            if (is_encoder_decoder) {
                // Generating from the encoder outputs
                ({ input_ids, model_inputs } = this._prepare_decoder_input_ids_for_generation({
                    batch_size: model_inputs[model_input_name].dims.at(0),
                    model_input_name,
                    model_kwargs: model_inputs,
                    decoder_start_token_id: generation_config.decoder_start_token_id,
                    bos_token_id: generation_config.bos_token_id,
                    generation_config,
                }));
            } else {
                input_ids = model_inputs[model_input_name];
            }

            // 6. Prepare `max_length` depending on other stopping criteria.
            let input_ids_length = input_ids.dims.at(-1);

            if (generation_config.max_new_tokens !== null) {
                generation_config.max_length = input_ids_length + generation_config.max_new_tokens;
            }

            // input_ids_length = model_inputs[model_input_name].dims.at(1);
            // // inputs instanceof Tensor ?  : inputs.length;

            // // decoder-only
            // if (input_ids_length === 0) {
            //     throw Error("Must supply a non-empty array of input token ids.")
            // }

            // let decoder_input_ids =
            // generation_config.decoder_input_ids
            // ?? generation_config.decoder_start_token_id
            // ?? generation_config.bos_token_id
            // ?? generation_config.eos_token_id;

            // Update logits processor
            // 8. prepare distribution pre_processing samplers
            const prepared_logits_processor = this._get_logits_processor(
                generation_config,
                input_ids_length,
                logits_processor,
            );

            // 9. prepare stopping criteria
            const prepared_stopping_criteria = this._get_stopping_criteria(generation_config, stopping_criteria);

            // /** @type {number[]} */
            // let eos_token_ids = generation_config.eos_token_id;
            // if (eos_token_ids !== null && !Array.isArray(eos_token_ids)) {
            //     eos_token_ids = [eos_token_ids];
            // }

            const numInputs = model_inputs[model_input_name].dims.at(0);
            const num_beams = generation_config.num_beams;
            const num_beam_groups = generation_config.num_beam_groups;
            const is_beam_search = num_beams > 1;
            const is_group_beam_search = is_beam_search && num_beam_groups > 1;

            const sequence_lengths = new Array(numInputs).fill(null);
            let beam_history = Array.from({ length: numInputs * num_beams }, () => []);
            const retained_attentions = new Set();
            let returned_attentions = false;
            let beam_scorer = null;
            let beam_scorers = null;
            /** @type {number[]} */
            let beam_scores;

            if (is_beam_search) {
                // Validate beam search configuration
                if (generation_config.num_return_sequences > num_beams) {
                    throw new Error(
                        `num_return_sequences (${generation_config.num_return_sequences}) must be <= num_beams (${num_beams}).`,
                    );
                }
                if (num_beam_groups < 1) {
                    throw new Error(`num_beam_groups must be >= 1, but got ${num_beam_groups}.`);
                }
                if (num_beam_groups > num_beams) {
                    throw new Error(`num_beam_groups (${num_beam_groups}) must be <= num_beams (${num_beams}).`);
                }
                if (num_beams % num_beam_groups !== 0) {
                    throw new Error(
                        `num_beams (${num_beams}) must be divisible by num_beam_groups (${num_beam_groups}).`,
                    );
                }
                if (is_group_beam_search && generation_config.do_sample) {
                    throw new Error(
                        'Diverse beam sampling (num_beam_groups > 1 with do_sample = true) is not yet supported.',
                    );
                }
                if (generation_config.guidance_scale !== null && generation_config.guidance_scale > 1) {
                    throw new Error('Classifier-free guidance (guidance_scale > 1) is not supported with beam search.');
                }
                if (streamer) {
                    throw new Error('Streaming is not supported with beam search.');
                }

                if (is_group_beam_search) {
                    const group_size = num_beams / num_beam_groups;
                    beam_scorers = Array.from(
                        { length: num_beam_groups },
                        () =>
                            new BeamSearchScorer(numInputs, group_size, {
                                length_penalty: generation_config.length_penalty,
                                early_stopping: generation_config.early_stopping,
                                num_return_sequences: group_size,
                                eos_token_id: generation_config.eos_token_id,
                                pad_token_id: generation_config.pad_token_id,
                                decoder_prompt_len: input_ids_length,
                                max_length: generation_config.max_length,
                            }),
                    );
                } else {
                    beam_scorer = new BeamSearchScorer(numInputs, num_beams, {
                        length_penalty: generation_config.length_penalty,
                        early_stopping: generation_config.early_stopping,
                        num_return_sequences: generation_config.num_return_sequences,
                        eos_token_id: generation_config.eos_token_id,
                        pad_token_id: generation_config.pad_token_id,
                        decoder_prompt_len: input_ids_length,
                        max_length: generation_config.max_length,
                    });
                }
            }

            const sampler = LogitsSampler.getSampler(generation_config);

            const scores = new Array(is_beam_search ? numInputs * num_beams : numInputs).fill(0);
            /** @type {bigint[][]} */
            const all_input_ids = input_ids.tolist();

            // Only copies created by this call are owned here; caller inputs survive.
            const expanded_tensors = new Set();
            const caller_cache = model_inputs.past_key_values;
            let outputs;
            try {
                if (is_beam_search) {
                    // Expand all_input_ids: [A, B] -> [A, A, A, B, B, B] for num_beams=3
                    const expanded_ids = [];
                    for (const ids of all_input_ids) {
                        for (let b = 0; b < num_beams; ++b) {
                            expanded_ids.push([...ids]);
                        }
                    }
                    all_input_ids.length = 0;
                    all_input_ids.push(...expanded_ids);

                    // Expand model_inputs tensors by repeating each row num_beams times
                    const expanded_indices = [];
                    for (let i = 0; i < numInputs; ++i) {
                        for (let b = 0; b < num_beams; ++b) {
                            expanded_indices.push(i);
                        }
                    }
                    for (const key of [
                        model_input_name,
                        'attention_mask',
                        'decoder_attention_mask',
                        'encoder_outputs',
                        'position_ids',
                        'inputs_embeds',
                    ]) {
                        const tensor = model_inputs[key];
                        if (tensor instanceof Tensor) {
                            if (tensor.location === 'cpu' || tensor.location === 'cpu-pinned') {
                                model_inputs[key] = index_select(tensor, expanded_indices);
                            } else {
                                model_inputs[key] = await index_select_async(tensor, expanded_indices);
                            }
                            expanded_tensors.add(model_inputs[key]);
                        }
                    }

                    if (model_inputs.past_key_values) {
                        /** @type {Record<string, Tensor>} */
                        const expanded_cache = {};
                        for (const [key, tensor] of Object.entries(model_inputs.past_key_values)) {
                            expanded_cache[key] = await index_select_async(
                                tensor,
                                this._get_cache_indices(key, expanded_indices),
                            );
                            expanded_tensors.add(expanded_cache[key]);
                        }
                        model_inputs.past_key_values = new DynamicCache(expanded_cache);
                    }

                    // Initialize beam_scores: first beam of each input = 0, rest = -1e9
                    beam_scores = new Array(numInputs * num_beams).fill(-1e9);
                    for (let i = 0; i < numInputs; ++i) {
                        const group_size = num_beams / num_beam_groups;
                        for (let g = 0; g < num_beam_groups; ++g) {
                            beam_scores[i * num_beams + g * group_size] = 0;
                        }
                    }
                }

                if (streamer) {
                    streamer.put(all_input_ids);
                }

                ////////////////////////////////////////////////////
                // Generic search which handles 4 generation modes:
                // - GenerationMode.GREEDY_SEARCH
                // - GenerationMode.SAMPLE
                // - GenerationMode.BEAM_SEARCH
                // - GenerationMode.BEAM_SAMPLE
                ////////////////////////////////////////////////////
                let attentions = {};
                let return_dict_items = {};
                while (true) {
                    // prepare model inputs
                    model_inputs = this.prepare_inputs_for_generation(all_input_ids, model_inputs, generation_config);
                    outputs = await this.forward(model_inputs);

                    if (generation_config.return_dict_in_generate) {
                        if (generation_config.output_attentions) {
                            // Get attentions if they are present
                            const token_attentions = getAttentions(outputs);
                            for (const key in token_attentions) {
                                if (!(key in attentions)) {
                                    attentions[key] = [];
                                }
                                attentions[key].push(token_attentions[key]);
                                for (const tensor of token_attentions[key]) retained_attentions.add(tensor);
                            }
                        } else if (this._return_dict_in_generate_keys) {
                            Object.assign(return_dict_items, pick(outputs, this._return_dict_in_generate_keys));
                        }
                    }

                    // Logits are of the form [batch_size, out_seq_length, vocab_size]
                    // In most cases, this will be [batch_size, 1, vocab_size]
                    // So, we select the last token's logits:
                    // (equivalent to `logits = outputs.logits[:, -1, :]`)
                    // The `.to('float32')` is necessary for models with float16 logits,
                    // and is a no-op for float32 logits.
                    // TODO: Support float16 sampling in the sampler directly
                    const logits = outputs.logits.slice(null, -1, null).to('float32');

                    // Beam processors operate on log probabilities. Renormalizing after
                    // suppression would change the relative scores of different beams.
                    if (is_beam_search) {
                        const vocab_size = logits.dims.at(-1);
                        for (let i = 0; i < logits.dims[0]; ++i) {
                            const offset = i * vocab_size;
                            const data = /** @type {Float32Array} */ (logits.data);
                            data.set(log_softmax(data.subarray(offset, offset + vocab_size)), offset);
                        }
                    }
                    const next_tokens_scores = prepared_logits_processor(all_input_ids, logits);

                    /** @type {[bigint][]} */
                    const generated_input_ids = [];

                    if (is_beam_search) {
                        // Beam search: retain enough candidates for active beams and all EOS ids.
                        const vocab_size = next_tokens_scores.dims.at(-1);
                        const total_beams = numInputs * num_beams;
                        const eos_ids = generation_config.eos_token_id;
                        const num_eos = eos_ids === null ? 0 : Array.isArray(eos_ids) ? eos_ids.length : 1;
                        const candidates_per_beam = Math.max(2, 1 + num_eos);

                        /** @type {number[]} */
                        let next_beam_scores;
                        /** @type {bigint[]} */
                        let next_beam_tokens;
                        /** @type {number[]} */
                        let next_beam_indices;

                        if (is_group_beam_search) {
                            const group_size = num_beams / num_beam_groups;
                            next_beam_scores = new Array(total_beams).fill(0);
                            next_beam_tokens = new Array(total_beams).fill(0n);
                            next_beam_indices = new Array(total_beams).fill(0);

                            const diversity_penalty = generation_config.diversity_penalty ?? 0;
                            /** @type {Map<bigint, number>[]} */
                            const prev_group_tokens = Array.from({ length: numInputs }, () => new Map());

                            for (let group_idx = 0; group_idx < num_beam_groups; ++group_idx) {
                                const group_offset = group_idx * group_size;

                                const group_all_input_ids = new Array(numInputs * group_size);
                                const group_beam_scores = new Array(numInputs * group_size);
                                for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                                    for (let beam_idx = 0; beam_idx < group_size; ++beam_idx) {
                                        const global = batch_idx * num_beams + group_offset + beam_idx;
                                        const local = batch_idx * group_size + beam_idx;
                                        group_all_input_ids[local] = all_input_ids[global];
                                        group_beam_scores[local] = beam_scores[global];
                                    }
                                }

                                const group_next_tokens = [];
                                const group_next_indices = [];
                                const group_next_scores = [];

                                for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                                    // Collect candidates across all beams for this batch item
                                    /** @type {{score: number, token: bigint, beam_idx: number}[]} */
                                    const candidates = [];

                                    for (let beam_idx = 0; beam_idx < group_size; ++beam_idx) {
                                        const flat_beam = batch_idx * num_beams + group_offset + beam_idx;
                                        const logits_data = /** @type {Float32Array} */ (
                                            next_tokens_scores[flat_beam].data
                                        );
                                        const log_probs = logits_data;
                                        const beam_score = beam_scores[flat_beam];

                                        candidates.push(
                                            ...selectBeamCandidates(
                                                log_probs,
                                                beam_score,
                                                beam_idx,
                                                candidates_per_beam * group_size,
                                                prev_group_tokens[batch_idx],
                                                diversity_penalty,
                                            ),
                                        );
                                    }

                                    // Rank candidates across the group for this batch item.
                                    candidates.sort((a, b) => b.score - a.score);
                                    const top_candidates = candidates.slice(0, candidates_per_beam * group_size);

                                    for (const c of top_candidates) {
                                        group_next_tokens.push(c.token);
                                        group_next_indices.push(c.beam_idx);
                                        group_next_scores.push(c.score);
                                    }
                                }

                                // Let beam_scorer process: route EOS to hypotheses, select continuing beams
                                const {
                                    next_beam_scores: group_next_beam_scores,
                                    next_beam_tokens: group_next_beam_tokens,
                                    next_beam_indices: group_next_beam_indices,
                                } = beam_scorers[group_idx].process(
                                    group_all_input_ids,
                                    group_beam_scores,
                                    group_next_tokens,
                                    group_next_indices,
                                    group_next_scores,
                                    Array.from(
                                        { length: numInputs * group_size },
                                        (_, i) =>
                                            beam_history[
                                                Math.floor(i / group_size) * num_beams + group_offset + (i % group_size)
                                            ],
                                    ),
                                    Array.from(
                                        { length: numInputs * group_size },
                                        (_, i) =>
                                            Math.floor(i / group_size) * num_beams + group_offset + (i % group_size),
                                    ),
                                );

                                // Map group outputs into global beam arrays
                                for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                                    for (let beam_idx = 0; beam_idx < group_size; ++beam_idx) {
                                        const global = batch_idx * num_beams + group_offset + beam_idx;
                                        const local = batch_idx * group_size + beam_idx;
                                        next_beam_scores[global] = group_next_beam_scores[local];
                                        next_beam_tokens[global] = group_next_beam_tokens[local];
                                        const local_source = group_next_beam_indices[local];
                                        const source_in_batch = local_source - batch_idx * group_size;
                                        next_beam_indices[global] =
                                            batch_idx * num_beams + group_offset + source_in_batch;
                                    }
                                }

                                // Track tokens selected by this group for diversity penalty
                                for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                                    const token_counts = prev_group_tokens[batch_idx];
                                    for (let beam_idx = 0; beam_idx < group_size; ++beam_idx) {
                                        const global = batch_idx * num_beams + group_offset + beam_idx;
                                        const token = next_beam_tokens[global];
                                        token_counts.set(token, (token_counts.get(token) ?? 0) + 1);
                                    }
                                }
                            }
                        } else {
                            const all_next_tokens = [];
                            const all_next_indices = [];
                            const all_next_scores = [];
                            const do_beam_sample = generation_config.do_sample;
                            const top_k = generation_config.top_k;

                            for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                                // Collect candidates across all beams for this batch item
                                /** @type {{score: number, token: bigint, beam_idx: number}[]} */
                                const candidates = [];

                                for (let beam_idx = 0; beam_idx < num_beams; ++beam_idx) {
                                    const flat_beam = batch_idx * num_beams + beam_idx;
                                    const logits_data = /** @type {Float32Array} */ (
                                        next_tokens_scores[flat_beam].data
                                    );
                                    const count = do_beam_sample
                                        ? top_k > 0
                                            ? Math.max(top_k, candidates_per_beam * num_beams)
                                            : vocab_size
                                        : candidates_per_beam * num_beams;
                                    for (const candidate of selectBeamCandidates(
                                        logits_data,
                                        beam_scores[flat_beam],
                                        beam_idx,
                                        count,
                                    )) {
                                        candidates.push(candidate);
                                    }
                                }

                                const count = Math.min(candidates_per_beam * num_beams, candidates.length);
                                let top_candidates;
                                if (do_beam_sample) {
                                    // Sample across the joint beam/token distribution without
                                    // replacement, retaining the original cumulative scores.
                                    top_candidates = [];
                                    for (let i = 0; i < count; ++i) {
                                        const max_score = candidates.reduce(
                                            (best, candidate) => Math.max(best, candidate.score),
                                            -Infinity,
                                        );
                                        const probabilities = Float32Array.from(candidates, (candidate) =>
                                            Math.exp(candidate.score - max_score),
                                        );
                                        const index = sampler.randomSelect(probabilities);
                                        top_candidates.push(candidates.splice(index, 1)[0]);
                                    }
                                    top_candidates.sort((a, b) => b.score - a.score);
                                } else {
                                    candidates.sort((a, b) => b.score - a.score);
                                    top_candidates = candidates.slice(0, count);
                                }

                                for (const c of top_candidates) {
                                    all_next_tokens.push(c.token);
                                    all_next_indices.push(c.beam_idx);
                                    all_next_scores.push(c.score);
                                }
                            }

                            // Let beam_scorer process: route EOS to hypotheses, select continuing beams
                            ({ next_beam_scores, next_beam_tokens, next_beam_indices } = beam_scorer.process(
                                all_input_ids,
                                beam_scores,
                                all_next_tokens,
                                all_next_indices,
                                all_next_scores,
                                beam_history,
                            ));
                        }

                        // Reorder all_input_ids based on beam indices and append new tokens
                        beam_history = next_beam_indices.map((parent) => [...beam_history[parent], parent]);
                        const new_all_input_ids = [];
                        for (let i = 0; i < total_beams; ++i) {
                            new_all_input_ids.push([...all_input_ids[next_beam_indices[i]], next_beam_tokens[i]]);
                            generated_input_ids.push([next_beam_tokens[i]]);
                        }
                        all_input_ids.length = 0;
                        all_input_ids.push(...new_all_input_ids);

                        // Update beam scores
                        for (let i = 0; i < total_beams; ++i) {
                            beam_scores[i] = next_beam_scores[i];
                        }

                        // Reorder KV cache to match beam reordering
                        model_inputs['past_key_values'] = await this._reorder_cache(
                            getPastKeyValues(outputs, model_inputs.past_key_values),
                            next_beam_indices,
                        );
                        // Reordering consumes the old cache, but merged decoders may
                        // also return unused encoder-cache outputs. Release step-local
                        // GPU scratch before the next forward overwrites `outputs`.
                        const active_cache_tensors = new Set(Object.values(model_inputs.past_key_values));
                        for (const tensor of Object.values(outputs)) {
                            if (
                                tensor.location === 'gpu-buffer' &&
                                !active_cache_tensors.has(tensor) &&
                                !retained_attentions.has(tensor)
                            )
                                tensor.dispose();
                        }
                    } else {
                        // Greedy / sample: existing behavior
                        for (let batch_idx = 0; batch_idx < next_tokens_scores.dims.at(0); ++batch_idx) {
                            const logs = next_tokens_scores[batch_idx];

                            const sampledTokens = await sampler(logs);
                            for (const [newTokenId, logProb] of sampledTokens) {
                                const bigint = BigInt(newTokenId);
                                scores[batch_idx] += logProb;
                                all_input_ids[batch_idx].push(bigint);
                                generated_input_ids.push([bigint]);
                                break;
                            }
                        }
                    }

                    if (streamer) {
                        streamer.put(generated_input_ids);
                    }

                    // Check stopping conditions
                    if (is_beam_search) {
                        const done = is_group_beam_search
                            ? beam_scorers.every((scorer) => scorer.is_done)
                            : beam_scorer.is_done;
                        if (done) {
                            break;
                        }
                    }
                    const stop = prepared_stopping_criteria(all_input_ids);
                    if (!is_beam_search)
                        for (let i = 0; i < stop.length; ++i) {
                            if (stop[i] && sequence_lengths[i] === null) sequence_lengths[i] = all_input_ids[i].length;
                        }
                    if (stop.every((x) => x)) {
                        break;
                    }

                    if (is_beam_search) {
                        // For beam search, we already updated past_key_values during reordering.
                        // Now update the remaining model inputs.
                        model_inputs['input_ids'] = new Tensor('int64', generated_input_ids.flat(), [
                            generated_input_ids.length,
                            1,
                        ]);

                        if (!is_encoder_decoder) {
                            model_inputs.attention_mask = cat(
                                [model_inputs.attention_mask, ones([model_inputs.attention_mask.dims[0], 1])],
                                1,
                            );
                        } else if ('decoder_attention_mask' in model_inputs) {
                            model_inputs.decoder_attention_mask = cat(
                                [
                                    model_inputs.decoder_attention_mask,
                                    ones([model_inputs.decoder_attention_mask.dims[0], 1]),
                                ],
                                1,
                            );
                        }

                        // Force recreate position_ids in next iteration
                        model_inputs['position_ids'] = null;
                    } else {
                        model_inputs = this._update_model_kwargs_for_generation({
                            generated_input_ids,
                            outputs,
                            model_inputs,
                            is_encoder_decoder,
                        });
                    }
                }

                if (streamer) {
                    streamer.end();
                }

                let sequences;
                let selected_hypotheses = [];
                if (is_beam_search) {
                    /** @type {bigint[][]} */
                    let best_sequences;
                    if (is_group_beam_search) {
                        const group_size = num_beams / num_beam_groups;
                        /** @type {{tokens: bigint[], score: number}[][]} */
                        const grouped = Array.from({ length: numInputs }, () => []);

                        for (let group_idx = 0; group_idx < num_beam_groups; ++group_idx) {
                            const group_offset = group_idx * group_size;
                            const group_all_input_ids = new Array(numInputs * group_size);
                            const group_beam_scores = new Array(numInputs * group_size);

                            for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                                for (let beam_idx = 0; beam_idx < group_size; ++beam_idx) {
                                    const global = batch_idx * num_beams + group_offset + beam_idx;
                                    const local = batch_idx * group_size + beam_idx;
                                    group_all_input_ids[local] = all_input_ids[global];
                                    group_beam_scores[local] = beam_scores[global];
                                }
                            }

                            const group_results = beam_scorers[group_idx].finalize_with_scores(
                                group_all_input_ids,
                                group_beam_scores,
                                Array.from(
                                    { length: numInputs * group_size },
                                    (_, i) =>
                                        beam_history[
                                            Math.floor(i / group_size) * num_beams + group_offset + (i % group_size)
                                        ],
                                ),
                            );

                            for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                                const offset = batch_idx * group_size;
                                for (let i = 0; i < group_size; ++i) {
                                    grouped[batch_idx].push(group_results[offset + i]);
                                }
                            }
                        }

                        best_sequences = [];
                        for (let batch_idx = 0; batch_idx < numInputs; ++batch_idx) {
                            const sorted = grouped[batch_idx].sort((a, b) => b.score - a.score);
                            for (let i = 0; i < generation_config.num_return_sequences; ++i) {
                                best_sequences.push(sorted[i].tokens);
                                selected_hypotheses.push(sorted[i]);
                            }
                        }
                    } else {
                        // Finalize beam search: select best hypotheses
                        selected_hypotheses = beam_scorer.finalize_with_scores(
                            all_input_ids,
                            beam_scores,
                            beam_history,
                        );
                        best_sequences = selected_hypotheses.map((x) => x.tokens);
                    }

                    // Pad sequences to equal length for tensor creation
                    const max_len = Math.max(...best_sequences.map((s) => s.length));
                    const pad_id = BigInt(generation_config.pad_token_id ?? 0);
                    const padded = best_sequences.map((s) => {
                        const p = [...s];
                        while (p.length < max_len) p.push(pad_id);
                        return p;
                    });
                    sequences = new Tensor('int64', padded.flat(), [padded.length, max_len]);
                } else {
                    // TODO: ensure all_input_ids is padded correctly...
                    sequences = new Tensor('int64', all_input_ids.flat(), [
                        all_input_ids.length,
                        all_input_ids[0].length,
                    ]);
                }

                // Beam search already extracted and reordered the final cache. Do not restore
                // the original output tensors, which may have been disposed during reordering.
                const past_key_values = is_beam_search
                    ? model_inputs.past_key_values
                    : getPastKeyValues(outputs, model_inputs.past_key_values);

                // Dispose output tensors not held by the cache
                const cachedTensors = new Set(Object.values(past_key_values));
                for (const tensor of Object.values(outputs)) {
                    if (
                        tensor.location === 'gpu-buffer' &&
                        !cachedTensors.has(tensor) &&
                        !retained_attentions.has(tensor)
                    ) {
                        tensor.dispose();
                    }
                }

                // Dispose cache tensors if no one needs them
                const keepCacheAlive =
                    !is_beam_search && ('past_key_values' in kwargs || generation_config.return_dict_in_generate);
                if (!keepCacheAlive) {
                    await past_key_values.dispose();
                }

                if (generation_config.return_dict_in_generate) {
                    const past_key_values_for_return = is_beam_search ? null : past_key_values;
                    if (is_beam_search) {
                        const width = sequences.dims[1];
                        // Ancestry starts at column zero (the first generated token),
                        // independent of prefix length. Unused columns are -1.
                        return_dict_items.beam_indices = new Tensor(
                            'int64',
                            selected_hypotheses.flatMap((x) => [
                                ...x.beam_indices.map(BigInt),
                                ...Array(width - x.beam_indices.length).fill(-1n),
                            ]),
                            sequences.dims,
                        );
                        return_dict_items.sequence_lengths = new Tensor(
                            'int64',
                            selected_hypotheses.map((x) => BigInt(x.tokens.length)),
                            [selected_hypotheses.length],
                        );
                    }
                    if (!is_beam_search)
                        return_dict_items.sequence_lengths = new Tensor(
                            'int64',
                            all_input_ids.map((ids, i) => BigInt(sequence_lengths[i] ?? ids.length)),
                            [all_input_ids.length],
                        );
                    returned_attentions = true;
                    return {
                        sequences,
                        past_key_values: past_key_values_for_return,
                        ...attentions,
                        ...return_dict_items,
                    };
                }
                return sequences;
            } finally {
                if (!returned_attentions) for (const tensor of retained_attentions) tensor.dispose();
                if (is_beam_search) {
                    // Also run on forward/processor/reorder failures and partial expansion.
                    const owned = new Set(expanded_tensors);
                    if (model_inputs.past_key_values !== caller_cache) {
                        for (const tensor of Object.values(model_inputs.past_key_values ?? {})) owned.add(tensor);
                    }
                    for (const tensor of Object.values(outputs ?? {})) owned.add(tensor);
                    for (const tensor of owned) {
                        if (
                            !retained_attentions.has(tensor) &&
                            (expanded_tensors.has(tensor) || tensor.location === 'gpu-buffer')
                        )
                            tensor.dispose();
                    }
                    if (model_inputs.past_key_values !== caller_cache) {
                        await model_inputs.past_key_values?.dispose();
                    }
                }
            }
        } finally {
            owned_encoder_output?.dispose();
        }
    }

    /**
     * Helper function to select valid inputs and run through the appropriate encoder (vision, text, audio) based on the input type.
     * @param {string} sessionName
     * @param {Record<string, Tensor>} inputs
     * @param {string} outputName
     * @private
     */
    async _encode_input(sessionName, inputs, outputName) {
        if (!Object.hasOwn(this.sessions, sessionName)) {
            throw new Error(`Model does not have a ${sessionName} session.`);
        }
        const session = this.sessions[sessionName];
        const output = await sessionRun(session, pick(inputs, session.inputNames));
        return output[outputName];
    }

    /**
     * Map batch rows to cache rows, including exports that flatten attention heads.
     * @param {string} key Cache input name.
     * @param {number[]} indices Batch row indices.
     * @returns {number[]} Cache row indices.
     * @private
     */
    _get_cache_indices(key, indices) {
        const session = this.sessions?.decoder_model_merged ?? this.sessions?.model;
        const metadata = session?.inputMetadata.find((meta) => meta.name === key);
        if (metadata?.shape[0] !== 'batch_size x num_heads') return indices;
        const num_heads = this.config.normalized_config.num_heads;
        return indices.flatMap((index) => Array.from({ length: num_heads }, (_, head) => index * num_heads + head));
    }

    /**
     * Reorder the past key values cache to match beam reordering.
     * @param {DynamicCache} past_key_values The past key values cache.
     * @param {number[]} beam_indices Indices indicating which beam each new position came from.
     * @returns {Promise<DynamicCache>} Reordered past key values.
     */
    async _reorder_cache(past_key_values, beam_indices) {
        if (!past_key_values) return past_key_values;
        const reordered = Object.create(null);
        const replaced = new Set();
        try {
            for (const key in past_key_values) {
                const tensor = past_key_values[key];
                if (key.includes('encoder')) {
                    // Encoder PKVs are shared across beams; pass through.
                    reordered[key] = tensor;
                } else {
                    reordered[key] = await index_select_async(tensor, this._get_cache_indices(key, beam_indices));
                    replaced.add(tensor);
                }
            }
        } catch (error) {
            // A failed reorder must not strand copies or consume its source cache.
            for (const [key, tensor] of Object.entries(reordered)) {
                if (tensor !== past_key_values[key] && tensor.location === 'gpu-buffer') tensor.dispose();
            }
            throw error;
        }
        for (const tensor of replaced) {
            tensor.dispose();
        }
        return new DynamicCache(reordered);
    }

    /**
     * Encode image inputs into features for multimodal generation.
     * @param {any} inputs Vision encoder inputs.
     * @returns {Promise<any>} Image features.
     * @internal
     */
    async encode_image(inputs) {
        return this._encode_input('vision_encoder', inputs, 'image_features');
    }

    /**
     * Encode token ids into embeddings for multimodal generation.
     * @param {any} inputs Text encoder inputs.
     * @returns {Promise<any>} Text embeddings.
     * @internal
     */
    async encode_text(inputs) {
        return this._encode_input('embed_tokens', inputs, 'inputs_embeds');
    }

    /**
     * Encode audio inputs into features for multimodal generation.
     * @param {any} inputs Audio encoder inputs.
     * @returns {Promise<any>} Audio features.
     * @internal
     */
    async encode_audio(inputs) {
        return this._encode_input('audio_encoder', inputs, 'audio_features');
    }
}

/**
 * Perform forward pass on the seq2seq model (both encoder and decoder).
 * @param {Object} self The seq2seq model object.
 * @param {Object} model_inputs The input object for the model containing encoder and decoder inputs.
 * @returns {Promise<Seq2SeqLMOutput>} Promise that resolves with the output of the seq2seq model.
 * @private
 */
async function seq2seq_forward(self, model_inputs) {
    let { encoder_outputs, input_ids, decoder_input_ids, decoder_attention_mask, ...other_decoder_inputs } =
        model_inputs;
    // Encode if needed
    if (!encoder_outputs) {
        const encoder_inputs = pick(model_inputs, self.sessions['model'].inputNames);
        // Encoder outputs are not given, so we must compute them.
        encoder_outputs = (await encoder_forward(self, encoder_inputs)).last_hidden_state;
    }

    other_decoder_inputs.input_ids = decoder_input_ids;
    other_decoder_inputs.encoder_hidden_states = encoder_outputs;

    if (self.sessions['decoder_model_merged'].inputNames.includes('encoder_attention_mask')) {
        other_decoder_inputs.encoder_attention_mask = model_inputs.attention_mask;
    }

    // Pass decoder_attention_mask as attention_mask to the decoder session
    if (decoder_attention_mask && !other_decoder_inputs.attention_mask) {
        other_decoder_inputs.attention_mask = decoder_attention_mask;
    }

    return await decoder_forward(self, other_decoder_inputs, true);
}

/**
 * Forward pass of an encoder model.
 * @param {Object} self The encoder model.
 * @param {Object} model_inputs The input data to be used for the forward pass.
 * @returns {Promise<Object>} The model's outputs.
 * @private
 */
export async function encoder_forward(self, model_inputs) {
    const session = self.sessions['model'];
    const encoderFeeds = pick(model_inputs, session.inputNames);

    if (session.inputNames.includes('inputs_embeds') && !encoderFeeds.inputs_embeds) {
        if (!model_inputs.input_ids) {
            throw new Error('Both `input_ids` and `inputs_embeds` are missing in the model inputs.');
        }
        encoderFeeds.inputs_embeds = await self.encode_text({ input_ids: model_inputs.input_ids });
    }
    if (session.inputNames.includes('token_type_ids') && !encoderFeeds.token_type_ids) {
        if (!encoderFeeds.input_ids) {
            throw new Error('Both `input_ids` and `token_type_ids` are missing in the model inputs.');
        }
        // Assign default `token_type_ids` (all zeroes) to the `encoderFeeds` if the model expects it,
        // but they weren't created by the tokenizer.
        encoderFeeds.token_type_ids = zeros_like(encoderFeeds.input_ids);
    }
    if (session.inputNames.includes('pixel_mask') && !encoderFeeds.pixel_mask) {
        if (!encoderFeeds.pixel_values) {
            throw new Error('Both `pixel_values` and `pixel_mask` are missing in the model inputs.');
        }
        // Assign default `pixel_mask` (all ones) to the `encoderFeeds` if the model expects it,
        // but they weren't created by the processor.
        const dims = encoderFeeds.pixel_values.dims;
        encoderFeeds.pixel_mask = ones([dims[0], dims[2], dims[3]]);
    }

    return await sessionRun(session, encoderFeeds);
}

async function auto_encoder_forward(self, model_inputs) {
    const encoded = await self.encode(model_inputs);
    const decoded = await self.decode(encoded);
    return decoded;
}

/**
 * Returns a DynamicCache containing past key values from the given decoder results object.
 * Always updates in-place when pastKeyValues is provided; creates a new DynamicCache otherwise.
 *
 * @param {Object} decoderResults The decoder results object.
 * @param {DynamicCache} pastKeyValues The previous past key values.
 * @returns {DynamicCache} The updated past key values cache.
 */
export function getPastKeyValues(decoderResults, pastKeyValues) {
    /** @type {Record<string, Tensor>} */
    const pkvs = Object.create(null);

    for (const name in decoderResults) {
        if (name.startsWith('present')) {
            const newName = name
                // Hybrid cache architecture
                .replace('present_ssm', 'past_ssm') // Mamba
                .replace('present_conv', 'past_conv') // LFM2
                .replace('present_recurrent', 'past_recurrent') // Qwen3.5
                .replace('present_compressor', 'past_compressor') // Deepseek V4
                .replace('present_indexer', 'past_indexer') // Deepseek V4

                // Standard cache architecture
                .replace('present', 'past_key_values');
            const is_encoder_pkv = name.includes('encoder');
            if (is_encoder_pkv && pastKeyValues) {
                // Optimization introduced by optimum to reuse past key values.
                // So, we just replace the constant outputs (`decoderResults[name]`) with the previous past key values.
                // https://github.com/huggingface/optimum/blob/0bf2c05fb7e1182b52d21b703cfc95fd9e4ea3dc/optimum/onnxruntime/base.py#L677-L704
                pkvs[newName] = pastKeyValues[newName];
            } else {
                pkvs[newName] = decoderResults[name];
            }
        }
    }

    if (pastKeyValues) {
        pastKeyValues.update(pkvs);
        return pastKeyValues;
    }
    return new DynamicCache(pkvs);
}

/**
 * Returns an object containing attentions from the given model output object.
 *
 * @param {Object} model_output The output of the model.
 * @returns {{cross_attentions?: Tensor[]}} An object containing attentions.
 */
function getAttentions(model_output) {
    const attentions = {};

    for (const attnName of ['cross_attentions', 'encoder_attentions', 'decoder_attentions']) {
        for (const name in model_output) {
            if (name.startsWith(attnName)) {
                if (!(attnName in attentions)) {
                    attentions[attnName] = [];
                }
                attentions[attnName].push(model_output[name]);
            }
        }
    }
    return attentions;
}

/**
 * Resolve symbolic dims from ONNX inputMetadata for empty-cache initialization.
 * Each symbolic dim name is looked up in `symbols`; numeric dims pass through.
 * Any unresolved symbolic dim defaults to 0.
 * @param {ReadonlyArray<number|string>} metadataShape
 * @param {Record<string, number>} symbols
 * @returns {number[]}
 */
export function resolveCacheShape(metadataShape, symbols) {
    return metadataShape.map((d) => {
        if (typeof d === 'number') return d;
        return symbols[d] ?? 0;
    });
}

/**
 * Adds past key values to the decoder feeds object. If pastKeyValues is null,
 * creates a new DynamicCache with zero-filled tensors for each cache entry.
 *
 * @param {PreTrainedModel} self The model instance.
 * @param {Record<string, any>} decoderFeeds The decoder feeds object to add past key values to.
 * @param {DynamicCache|null} pastKeyValues The cache containing past key values.
 * @returns {DynamicCache} The past key values cache (existing or newly created).
 */
export function addPastKeyValues(self, decoderFeeds, pastKeyValues) {
    if (pastKeyValues && Object.keys(pastKeyValues).length > 0) {
        Object.assign(decoderFeeds, pastKeyValues);
        return pastKeyValues;
    }

    const session = self.sessions['decoder_model_merged'] ?? self.sessions['model'];
    const batch_size = (decoderFeeds[self.main_input_name] ?? decoderFeeds.attention_mask)?.dims?.[0] ?? 1;

    const names = getCacheNames(self.config);
    const num_heads = self.config?.normalized_config?.num_heads;
    /** @type {Record<string, number>} */
    const symbols = { batch_size };
    if (typeof num_heads === 'number') {
        symbols['batch_size x num_heads'] = batch_size * num_heads;
    }
    /** @type {Record<string, Tensor>} */
    const entries = Object.create(null);
    for (const meta of session.inputMetadata) {
        if (!names.has(meta.name)) continue;
        const shape = resolveCacheShape(meta.shape, symbols);
        const size = shape.reduce((a, b) => a * b, 1);
        const cls = DataTypeMap[meta.type];
        const t = new Tensor(meta.type, new cls(size), shape);
        decoderFeeds[meta.name] = t;
        entries[meta.name] = t;
    }
    if (pastKeyValues) {
        // Populate the (empty) user-provided cache in-place
        pastKeyValues.update(entries);
        return pastKeyValues;
    }
    return new DynamicCache(entries);
}

/**
 * Sets `num_logits_to_keep` on `model_inputs` if the decoder session declares it as an input
 * and it has not already been set.
 *
 * `num_logits_to_keep` specifies how many trailing prompt logits the model computes:
 * - `0n` (or unset) computes logits for the entire sequence — used for prefill/scoring.
 * - `1n` computes only the last token's logits — used during autoregressive generation,
 *   since only the last prompt token's logits are needed to sample the next token. For long
 *   sequences, computing all logits uses a lot of memory, so `1n` significantly reduces the
 *   memory footprint.
 * - Any other positive integer keeps the last `num_logits_to_keep` logits.
 *
 * @param {PreTrainedModel} self The model instance.
 * @param {Record<string, any>} model_inputs The model inputs to mutate.
 * @param {bigint} value The value to set (typically `1n` for generation, `0n` as a fallback).
 * @private
 */
export function setNumLogitsToKeep(self, model_inputs, value) {
    if (model_inputs.num_logits_to_keep) return;
    const session = self.sessions['decoder_model_merged'] ?? self.sessions['model'];
    if (session?.inputNames.includes('num_logits_to_keep')) {
        model_inputs.num_logits_to_keep = new Tensor('int64', [value], []);
    }
}

/**
 * Forward pass of a decoder model.
 * @param {Object} self The decoder model.
 * @param {Object} model_inputs The input data to be used for the forward pass.
 * @returns {Promise<Object>} The logits and past key values.
 * @private
 */
export async function decoder_forward(self, model_inputs, is_encoder_decoder = false) {
    const session = self.sessions[is_encoder_decoder ? 'decoder_model_merged' : 'model'];

    const { past_key_values, ...new_model_inputs } = model_inputs;

    if (session.inputNames.includes('use_cache_branch')) {
        new_model_inputs.use_cache_branch = boolTensor(
            past_key_values != null && Object.keys(past_key_values).length > 0,
        );
    }
    if (
        session.inputNames.includes('position_ids') &&
        new_model_inputs.attention_mask &&
        !new_model_inputs.position_ids
    ) {
        // NOTE: Handle a special case for paligemma/gemma3 models, where positions are 1-indexed
        const start_index = ['paligemma', 'gemma3_text', 'gemma3'].includes(self.config.model_type) ? 1 : 0;
        new_model_inputs.position_ids = create_position_ids(new_model_inputs, past_key_values, start_index);
    }

    // Fallback for non-generation forward calls (e.g. prefill scoring): compute all logits.
    setNumLogitsToKeep(self, new_model_inputs, 0n);

    // Unpack the `past_key_values` object into model inputs
    addPastKeyValues(self, new_model_inputs, past_key_values);

    // Select only the inputs that are needed for the current session
    const fixed = pick(new_model_inputs, session.inputNames);
    return await sessionRun(session, fixed);
}

/**
 * Abstract forward pass function for image-text-to-text or audio-text-to-text models.
 * @param {Object} self The model object.
 * @param {Object} params Additional parameters.
 * @param {Function} [params.encode_function] The function to encode the modality values.
 * @param {Function} [params.merge_function] The function to merge the modality features with the input embeddings.
 * @param {string[]} [params.modality_input_names] The modality input name.
 * @param {string} [params.modality_output_name] The modality output name.
 * @param {Tensor} [params.input_ids=null]
 * @param {Tensor} [params.attention_mask=null]
 * @param {Tensor} [params.position_ids=null]
 * @param {Tensor} [params.inputs_embeds=null]
 * @param {DynamicCache} [params.past_key_values=null]
 * @param {Object} [params.generation_config=null]
 * @param {Object} [params.logits_processor=null]
 * @param {Tensor} [params.num_logits_to_keep=null]
 * @returns {Promise<Tensor>} The model's output tensor
 * @private
 */
async function generic_text_to_text_forward(
    self,
    {
        // Generic parameters:
        encode_function,
        merge_function,
        modality_input_names,
        modality_output_name,

        // Produced by the tokenizer/processor:
        input_ids = null,
        attention_mask = null,

        // Used during generation:
        position_ids = null,
        inputs_embeds = null,
        past_key_values = null,

        // Generic generation parameters
        generation_config = null,
        logits_processor = null,
        num_logits_to_keep = null,

        // Additional parameters
        ...kwargs
    },
) {
    if (!inputs_embeds) {
        // 1. Extract the text embeddings.
        inputs_embeds = await self.encode_text({ input_ids, ...kwargs });

        // 2. Possibly, merge text and modality values
        const modality_values = pick(kwargs, modality_input_names);
        // A modality input set to `null` counts as absent, like `undefined`
        // (e.g., Qwen-VL's `pixel_values` once a cache is in use).
        if (Object.values(modality_values).some((x) => x != null)) {
            if (input_ids.dims[1] !== 1) {
                const modality_features = await encode_function({
                    // Pass the modality values under its expected key.
                    // The caller knows whether this is audio or image.
                    ...modality_values,
                    ...kwargs,
                });
                ({ inputs_embeds, attention_mask } = merge_function({
                    [modality_output_name]: modality_features,
                    inputs_embeds,
                    input_ids,
                    attention_mask,
                }));
            } else if (past_key_values && input_ids.dims[1] === 1) {
                // This branch handles the cache case.
                const target_length = input_ids.dims[1]; // always 1
                const past_length = past_key_values.get_seq_length();

                attention_mask = cat(
                    [
                        ones([input_ids.dims[0], past_length]),
                        attention_mask.slice(null, [attention_mask.dims[1] - target_length, attention_mask.dims[1]]),
                    ],
                    1,
                );
            }
        }
    }

    if (!position_ids) {
        if (
            // Handle special case for qwen vl models
            [
                'qwen2_vl',
                'qwen2_vl_text',
                'qwen2_5_vl',
                'qwen2_5_vl_text',
                'qwen3_vl',
                'qwen3_vl_text',
                'qwen3_vl_moe',
                'qwen3_vl_moe_text',
                'qwen3_5',
                'qwen3_5_text',
                'qwen3_5_moe',
                'qwen3_5_moe_text',
                'glm_ocr',
                'glm_ocr_text',
            ].includes(self.config.model_type)
        ) {
            // @ts-ignore
            const { image_grid_thw, video_grid_thw } = kwargs;
            [position_ids] = self.get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask);
        }
    }

    // 3. Call the decoder forward using the updated inputs.
    const outputs = await decoder_forward(
        self,
        {
            inputs_embeds,
            past_key_values,
            attention_mask,
            position_ids,
            generation_config,
            logits_processor,
            num_logits_to_keep,
        },
        true,
    );
    return outputs;
}

/**
 * Forward pass of an audio-text-to-text model.
 * @param {Object} self The audio-text-to-text model.
 * @param {Object} params The inputs for the audio-text-to-text forward pass.
 * @returns {Promise<Tensor>} The model's output tensor.
 * @private
 */
async function audio_text_to_text_forward(self, params) {
    return await generic_text_to_text_forward(self, {
        ...params,
        modality_input_names: ['audio_values', 'input_features'],
        modality_output_name: 'audio_features',
        encode_function: self.encode_audio.bind(self),
        merge_function: self._merge_input_ids_with_audio_features.bind(self),
    });
}

/**
 * Forward pass of an image-text-to-text model.
 * @param {Object} self The image-text-to-text model.
 * @param {Object} params The inputs for the image-text-to-text forward pass.
 * @returns {Promise<Tensor>} The model's output tensor.
 * @private
 */
async function image_text_to_text_forward(self, params) {
    return await generic_text_to_text_forward(self, {
        ...params,
        modality_input_names: ['pixel_values'],
        modality_output_name: 'image_features',
        encode_function: self.encode_image.bind(self),
        merge_function: self._merge_input_ids_with_image_features.bind(self),
    });
}

/**
 * Helper function to perform the following:
 * ```python
 * x = attention_mask.long().cumsum(-1) - 1
 * x.masked_fill_(attention_mask == 0, 1)
 * ```
 * @param {Tensor} attention_mask
 * @returns {{data: BigInt64Array, dims: number[]}}
 */
export function cumsum_masked_fill(attention_mask, start_index = 0) {
    const [bz, seq_len] = attention_mask.dims;
    const attn_mask_data = attention_mask.data;

    const data = new BigInt64Array(attn_mask_data.length);
    for (let i = 0; i < bz; ++i) {
        const start = i * seq_len;
        let sum = BigInt(start_index);
        for (let j = 0; j < seq_len; ++j) {
            const index = start + j;
            if (attn_mask_data[index] === 0n) {
                data[index] = BigInt(1);
            } else {
                // === 1n
                data[index] = sum;
                sum += attn_mask_data[index];
            }
        }
    }
    return { data, dims: attention_mask.dims };
}

/**
 * If the model supports providing position_ids, we create position_ids on the fly for batch generation,
 * by computing the cumulative sum of the attention mask along the sequence length dimension.
 *
 * Equivalent to:
 * ```python
 * position_ids = attention_mask.long().cumsum(-1) - 1
 * position_ids.masked_fill_(attention_mask == 0, 1)
 * if past_key_values:
 *     position_ids = position_ids[:, -input_ids.shape[1] :]
 * ```
 */
function create_position_ids(model_inputs, past_key_values = null, start_index = 0) {
    const { input_ids, inputs_embeds, attention_mask } = model_inputs;

    const { data, dims } = cumsum_masked_fill(attention_mask, start_index);
    let position_ids = new Tensor('int64', data, dims);
    if (past_key_values) {
        const offset = -(input_ids ?? inputs_embeds).dims.at(1);
        position_ids = position_ids.slice(null, [offset, null]);
    }
    return position_ids;
}

export function decoder_prepare_inputs_for_generation(self, input_ids, model_inputs, generation_config) {
    const past_length = model_inputs.past_key_values ? model_inputs.past_key_values.get_seq_length() : 0;

    setNumLogitsToKeep(self, model_inputs, 1n);

    if (!model_inputs.attention_mask) {
        // If the attention mask is not provided, we attempt to infer based on provided inputs
        let dims;
        for (const key of ['input_ids', 'inputs_embeds', 'position_ids']) {
            if (model_inputs[key]) {
                dims = model_inputs[key].dims;
                break;
            }
        }
        if (!dims) {
            throw new Error('attention_mask is not provided, and unable to infer its shape from model inputs.');
        }
        model_inputs.attention_mask = ones([dims[0], past_length + dims[1]]);
    }

    if (model_inputs.past_key_values) {
        const { input_ids, attention_mask } = model_inputs;

        // Keep only the unprocessed tokens:
        // 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
        // some of the inputs are exclusively passed as part of the cache (e.g. when passing input_embeds as
        // input)
        if (attention_mask && attention_mask.dims[1] > input_ids.dims[1]) {
            // NOTE: not needed since we only pass the generated tokens to the next forward pass
            // const offset = -(attention_mask.dims[1] - past_length);
            // model_inputs.input_ids = input_ids.slice(null, [offset, null]);
        }
        // 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens.
        // We can discard input_ids based on the past_length.
        else if (past_length < input_ids.dims[1]) {
            // NOTE: Required for phi models.
            // See https://github.com/huggingface/transformers/issues/30809#issuecomment-2111918479 for more information.
            model_inputs.input_ids = input_ids.slice(null, [past_length, null]);
        }
        // 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.
        else {
        }
    }

    return model_inputs;
}

export function encoder_decoder_prepare_inputs_for_generation(self, input_ids, model_inputs, generation_config) {
    if (model_inputs.past_key_values) {
        input_ids = input_ids.map((x) => [x.at(-1)]);
    }

    setNumLogitsToKeep(self, model_inputs, 1n);

    return {
        ...model_inputs,
        decoder_input_ids: toI64Tensor(input_ids),
    };
}

function multimodal_text_to_text_prepare_inputs_for_generation(self, ...args) {
    if (self.config.is_encoder_decoder) {
        return encoder_decoder_prepare_inputs_for_generation(self, ...args);
    } else {
        return decoder_prepare_inputs_for_generation(self, ...args);
    }
}

function default_merge_input_ids_with_features({
    modality_token_id,
    inputs_embeds,
    modality_features,
    input_ids,
    attention_mask,
}) {
    const token_positions = input_ids.tolist().map((ids) =>
        ids.reduce((acc, x, idx) => {
            if (x == modality_token_id) acc.push(idx);
            return acc;
        }, []),
    );
    const n_tokens = token_positions.reduce((acc, x) => acc + x.length, 0);
    const n_features = modality_features.dims[0];
    if (n_tokens !== n_features) {
        throw new Error(`Number of tokens and features do not match: tokens: ${n_tokens}, features ${n_features}`);
    }

    // Currently, we require modality features to be in float32 for correct scatter behavior.
    // TODO: In future, detect dtype of embeds and cast modality features to the same dtype before scattering.
    // modality_features = modality_features.to('float32');

    // Equivalent to performing a masked_scatter
    let img = 0;
    for (let i = 0; i < token_positions.length; ++i) {
        const tokens = token_positions[i];
        const embeds = inputs_embeds[i];
        for (let j = 0; j < tokens.length; ++j) {
            embeds[tokens[j]].data.set(modality_features[img++].data);
        }
    }
    return { inputs_embeds, attention_mask };
}

export function default_merge_input_ids_with_image_features({
    image_token_id,
    inputs_embeds,
    image_features,
    input_ids,
    attention_mask,
}) {
    return default_merge_input_ids_with_features({
        modality_token_id: image_token_id,
        inputs_embeds,
        modality_features: image_features,
        input_ids,
        attention_mask,
    });
}

export function default_merge_input_ids_with_audio_features({
    audio_token_id,
    inputs_embeds,
    audio_features,
    input_ids,
    attention_mask,
}) {
    return default_merge_input_ids_with_features({
        modality_token_id: audio_token_id,
        inputs_embeds,
        modality_features: audio_features,
        input_ids,
        attention_mask,
    });
}

/**
 * Helper function to load multiple optional configuration files
 * @param {string} pretrained_model_name_or_path The path to the directory containing the config file.
 * @param {Record<string, string>} names The names of the config files to load.
 * @param {import('../utils/hub.js').PretrainedModelOptions} options Additional options for loading the configs.
 * @returns {Promise<Record<string, any>>} A Promise that resolves to a dictionary of configuration objects.
 * @private
 */
async function get_optional_configs(pretrained_model_name_or_path, names, options) {
    return Object.fromEntries(
        await Promise.all(
            Object.keys(names).map(async (name) => {
                const config = await getModelJSON(pretrained_model_name_or_path, names[name], false, options);
                return [name, config];
            }),
        ),
    );
}
