/**
 * @module pipelines
 */

import { Pipeline, prepareAudios } from './_base.js';

import { Tensor } from '../utils/tensor.js';
import { max, round } from '../utils/maths.js';
import { logger } from '../utils/logger.js';
import { whisper_language_to_code } from '../models/whisper/common_whisper.js';

/**
 * @typedef {import('./_base.js').TextAudioPipelineConstructorArgs} TextAudioPipelineConstructorArgs
 * @typedef {import('./_base.js').Disposable} Disposable
 * @typedef {import('./_base.js').AudioInput} AudioInput
 */

/**
 * @typedef {Object} Chunk
 * @property {[number, number]} timestamp The start and end timestamp of the chunk in seconds.
 * @property {string} text The recognized text.
 */

/**
 * @typedef {Object} AutomaticSpeechRecognitionOutput
 * @property {string} text The recognized text.
 * @property {Chunk[]} [chunks] When using `return_timestamps`, the `chunks` will become a list
 * containing all the various text chunks identified by the model.
 *
 * @typedef {Object} AutomaticSpeechRecognitionSpecificParams Parameters specific to automatic-speech-recognition pipelines.
 * @property {boolean|'word'} [return_timestamps] Whether to return timestamps or not. Default is `false`.
 * For Cohere Transcribe 2.0, both `true` and `'word'` return word-level timestamps.
 * @property {number} [chunk_length_s] The length of audio chunks to process in seconds. Default is 0 (no chunking).
 * @property {number} [stride_length_s] The length of overlap between consecutive audio chunks in seconds. If not provided, defaults to `chunk_length_s / 6`.
 * @property {boolean} [force_full_sequences] Whether to force outputting full sequences or not. Default is `false`.
 * @property {string} [language] The source language. Default is `null`, meaning it should be auto-detected. Use this to potentially improve performance if the source language is known.
 * @property {'verbatim'|'clean'} [transcript_mode] Whether to keep (`'verbatim'`) or remove (`'clean'`) disfluencies such as fillers and repetitions.
 * Only available for Cohere Transcribe 2.0. Default is `'verbatim'`.
 * @property {string} [task] The task to perform. Default is `null`, meaning it should be auto-detected.
 * @property {number} [num_frames] The number of frames in the input audio.
 * @typedef {import('../generation/parameters.js').GenerationFunctionParameters & AutomaticSpeechRecognitionSpecificParams} AutomaticSpeechRecognitionConfig
 *
 * @typedef {TextAudioPipelineConstructorArgs & AutomaticSpeechRecognitionPipelineCallback & Disposable} AutomaticSpeechRecognitionPipelineType
 */

/**
 * @template T
 * @typedef {T extends AudioInput[] ? AutomaticSpeechRecognitionOutput[] : AutomaticSpeechRecognitionOutput} AutomaticSpeechRecognitionPipelineResult
 */

/**
 * @typedef {<T extends AudioInput | AudioInput[]>(audio: T, options?: Partial<AutomaticSpeechRecognitionConfig>) => Promise<AutomaticSpeechRecognitionPipelineResult<T>>} AutomaticSpeechRecognitionPipelineCallback
 */

/**
 * Automatic speech recognition pipeline for transcribing spoken text from audio.
 *
 * **Example:** Transcribe English.
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const transcriber = await pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny.en');
 * const url = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav';
 * const output = await transcriber(url);
 * // { text: " And so my fellow Americans ask not what your country can do for you, ask what you can do for your country." }
 * ```
 *
 * **Example:** Transcribe English with timestamps.
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const transcriber = await pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny.en');
 * const url = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav';
 * const output = await transcriber(url, { return_timestamps: true });
 * // {
 * //   text: " And so my fellow Americans ask not what your country can do for you, ask what you can do for your country.",
 * //   chunks: [
 * //     { timestamp: [0, 8],  text: " And so my fellow Americans ask not what your country can do for you" },
 * //     { timestamp: [8, 11], text: " ask what you can do for your country." }
 * //   ]
 * // }
 * ```
 *
 * **Example:** Transcribe English with word-level timestamps.
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const transcriber = await pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny.en');
 * const url = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav';
 * const output = await transcriber(url, { return_timestamps: 'word' });
 * // {
 * //   "text": " And so my fellow Americans ask not what your country can do for you ask what you can do for your country.",
 * //   "chunks": [
 * //     { "text": " And", "timestamp": [0, 0.78] },
 * //     { "text": " so", "timestamp": [0.78, 1.06] },
 * //     { "text": " my", "timestamp": [1.06, 1.46] },
 * //     ...
 * //     { "text": " for", "timestamp": [9.72, 9.92] },
 * //     { "text": " your", "timestamp": [9.92, 10.22] },
 * //     { "text": " country.", "timestamp": [10.22, 13.5] }
 * //   ]
 * // }
 * ```
 *
 * **Example:** Transcribe French.
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const transcriber = await pipeline('automatic-speech-recognition', 'Xenova/whisper-small');
 * const url = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/french-audio.mp3';
 * const output = await transcriber(url, { language: 'french', task: 'transcribe' });
 * // { text: " J'adore, j'aime, je n'aime pas, je déteste." }
 * ```
 *
 * **Example:** Translate French to English.
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const transcriber = await pipeline('automatic-speech-recognition', 'Xenova/whisper-small');
 * const url = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/french-audio.mp3';
 * const output = await transcriber(url, { language: 'french', task: 'translate' });
 * // { text: " I love, I like, I don't like, I hate." }
 * ```
 *
 * **Example:** Transcribe/translate audio longer than 30 seconds.
 * ```javascript
 * import { pipeline } from '@huggingface/transformers';
 *
 * const transcriber = await pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny.en');
 * const url = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/ted_60.wav';
 * const output = await transcriber(url, { chunk_length_s: 30, stride_length_s: 5 });
 * // { text: " So in college, I was a government major, which means [...] So I'd start off light and I'd bump it up" }
 * ```
 */
export class AutomaticSpeechRecognitionPipeline
    extends /** @type {new (options: TextAudioPipelineConstructorArgs) => AutomaticSpeechRecognitionPipelineType} */ (
        Pipeline
    )
{
    _default_generation_config = {
        // TODO: figure out good defaults for ASR generation parameters
        // max_new_tokens: 256,
        // num_beams: 5,
    };
    async _call(audio, kwargs = {}) {
        kwargs = {
            ...this._default_generation_config,
            ...kwargs,
        };
        switch (this.model.config.model_type) {
            case 'whisper':
            case 'lite-whisper':
                return this._call_whisper(audio, kwargs);
            case 'wav2vec2':
            case 'wav2vec2-bert':
            case 'unispeech':
            case 'unispeech-sat':
            case 'hubert':
            case 'parakeet_ctc':
                return this._call_wav2vec2(audio, kwargs);
            case 'moonshine':
                return this._call_moonshine(audio, kwargs);
            case 'cohere_asr':
                return this._call_cohere_asr(audio, kwargs);
            case 'cohere_asr_v2':
                return this._call_cohere_asr_v2(audio, kwargs);
            case 'sensevoice':
                return this._call_sensevoice(audio, kwargs);
            default:
                throw new Error(
                    `AutomaticSpeechRecognitionPipeline does not support model type '${this.model.config.model_type}'.`,
                );
        }
    }

    async _call_wav2vec2(audio, kwargs) {
        // TODO use kwargs

        if (kwargs.language) {
            logger.warn('`language` parameter is not yet supported for `wav2vec2` models, defaulting to "English".');
        }
        if (kwargs.task) {
            logger.warn('`task` parameter is not yet supported for `wav2vec2` models, defaulting to "transcribe".');
        }

        const single = !Array.isArray(audio);
        const batchedAudio = single ? [audio] : audio;

        const sampling_rate = this.processor.feature_extractor.config.sampling_rate;
        const preparedAudios = await prepareAudios(this, batchedAudio, sampling_rate);

        const toReturn = [];
        for (const aud of preparedAudios) {
            const inputs = await this.processor(aud);
            const output = await this.model(inputs);
            const logits = output.logits[0];

            const predicted_ids = [];
            for (const item of logits) {
                predicted_ids.push(max(item.data)[1]);
            }
            const predicted_sentences = this.tokenizer.decode(predicted_ids, { skip_special_tokens: true }).trim();
            toReturn.push({ text: predicted_sentences });
        }
        return single ? toReturn[0] : toReturn;
    }

    async _call_sensevoice(audio, kwargs) {
        if (kwargs.task && kwargs.task !== 'transcribe') {
            logger.warn('`task` parameter is not supported for `sensevoice` models, defaulting to "transcribe".');
        }

        const config = /** @type {any} */ (this.model.config);
        let language;
        if (kwargs.language) {
            // Accept a code ("yue"), its special token ("<|yue|>") or a language name ("Cantonese").
            const name = kwargs.language.toLowerCase().replace(/^<\|(.+)\|>$/, '$1');
            let code = name;
            if (!(name in config.lid_dict)) {
                if (name === 'cantonese') {
                    // Not in the Whisper language table.
                    code = 'yue';
                } else {
                    try {
                        // Map a language name to its code (e.g., "chinese" -> "zh").
                        code = whisper_language_to_code(name);
                    } catch {}
                }
            }
            const id = config.lid_dict[code];
            if (id === undefined) {
                throw new Error(
                    `Unsupported language "${kwargs.language}". Supported languages: ${Object.keys(config.lid_dict).join(', ')}.`,
                );
            }
            language = new Tensor('int64', BigInt64Array.of(BigInt(id)), [1]);
        }

        const single = !Array.isArray(audio);
        const batchedAudio = single ? [audio] : audio;

        const sampling_rate = this.processor.feature_extractor.config.sampling_rate;
        const preparedAudios = await prepareAudios(this, batchedAudio, sampling_rate);

        const blank_id = config.blank_id ?? 0;
        const toReturn = [];
        for (const aud of preparedAudios) {
            const inputs = await this.processor(aud);
            const output = await this.model({ ...inputs, language });
            const logits = output.logits[0];

            // CTC greedy decoding: collapse repeated ids, then drop blanks.
            const predicted_ids = [];
            let previous = -1;
            for (const item of logits) {
                const id = max(item.data)[1];
                if (id !== previous && id !== blank_id) {
                    predicted_ids.push(id);
                }
                previous = id;
            }
            const text = this.tokenizer.decode(predicted_ids, { skip_special_tokens: true }).trim();
            toReturn.push({ text });
        }
        return single ? toReturn[0] : toReturn;
    }

    async _call_whisper(audio, kwargs) {
        const return_timestamps = kwargs.return_timestamps ?? false;
        const chunk_length_s = kwargs.chunk_length_s ?? 0;
        const force_full_sequences = kwargs.force_full_sequences ?? false;
        let stride_length_s = kwargs.stride_length_s ?? null;

        const generation_config = { ...kwargs };

        if (return_timestamps === 'word') {
            generation_config['return_token_timestamps'] = true;
            generation_config['return_timestamps'] = true;
        }

        const single = !Array.isArray(audio);
        const batchedAudio = single ? [audio] : audio;
        const feature_extractor_config = this.processor.feature_extractor.config;

        // @ts-expect-error TS2339
        const time_precision = feature_extractor_config.chunk_length / this.model.config.max_source_positions;
        const hop_length = feature_extractor_config.hop_length;

        const sampling_rate = feature_extractor_config.sampling_rate;
        const preparedAudios = await prepareAudios(this, batchedAudio, sampling_rate);

        const toReturn = [];
        for (const aud of preparedAudios) {
            /** @type {{stride: number[], input_features: Tensor, is_last: boolean, tokens?: bigint[], token_timestamps?: number[]}[]} */
            let chunks = [];
            if (chunk_length_s > 0) {
                if (stride_length_s === null) {
                    stride_length_s = chunk_length_s / 6;
                } else if (chunk_length_s <= stride_length_s) {
                    throw Error('`chunk_length_s` must be larger than `stride_length_s`.');
                }

                // TODO support different stride_length_s (for left and right)

                const window = sampling_rate * chunk_length_s;
                const stride = sampling_rate * stride_length_s;
                const jump = window - 2 * stride;
                let offset = 0;

                // Create subarrays of audio with overlaps
                while (true) {
                    const offset_end = offset + window;
                    const subarr = aud.subarray(offset, offset_end);
                    const feature = await this.processor(subarr);

                    const is_first = offset === 0;
                    const is_last = offset_end >= aud.length;
                    chunks.push({
                        stride: [subarr.length, is_first ? 0 : stride, is_last ? 0 : stride],
                        input_features: feature.input_features,
                        is_last,
                    });
                    if (is_last) break;
                    offset += jump;
                }
            } else {
                chunks = [
                    {
                        stride: [aud.length, 0, 0],
                        input_features: (await this.processor(aud)).input_features,
                        is_last: true,
                    },
                ];
            }

            // Generate for each set of input features
            for (const chunk of chunks) {
                generation_config.num_frames = Math.floor(chunk.stride[0] / hop_length);

                // NOTE: doing sequentially for now
                const data = await this.model.generate({
                    inputs: chunk.input_features,
                    ...generation_config,
                });

                // TODO: Right now we only get top beam
                if (return_timestamps === 'word') {
                    // @ts-expect-error TS2339
                    const sequences = data.sequences.tolist()[0];
                    // @ts-expect-error TS2339
                    const token_ts = data.token_timestamps.tolist()[0];

                    // Strip decoder_input_ids prefix from sequences and token_timestamps
                    // to match Python's behavior (where generate() returns sequences without the prefix)
                    // @ts-expect-error ts(2339)
                    const timestamp_begin = this.tokenizer.timestamp_begin;
                    const prefixLength = Math.max(
                        sequences.findIndex((/** @type {bigint} */ t) => Number(t) >= timestamp_begin),
                        0,
                    );

                    chunk.tokens = sequences.slice(prefixLength);
                    chunk.token_timestamps = token_ts.slice(prefixLength).map((/** @type {number} */ x) => round(x, 2));
                } else {
                    chunk.tokens = /** @type {Tensor} */ (data)[0].tolist();
                }

                // convert stride to seconds
                chunk.stride = chunk.stride.map((x) => x / sampling_rate);
            }

            // Merge text chunks
            // @ts-ignore
            const [full_text, optional] = this.tokenizer._decode_asr(chunks, {
                time_precision,
                return_timestamps,
                force_full_sequences,
            });

            toReturn.push({ text: full_text, ...optional });
        }
        return single ? toReturn[0] : toReturn;
    }

    async _call_moonshine(audio, kwargs) {
        const single = !Array.isArray(audio);
        const batchedAudio = single ? [audio] : audio;
        const sampling_rate = this.processor.feature_extractor.config.sampling_rate;
        const preparedAudios = await prepareAudios(this, batchedAudio, sampling_rate);
        const toReturn = [];
        for (const aud of preparedAudios) {
            const inputs = await this.processor(aud);

            // According to the [paper](https://huggingface.co/papers/2410.15608):
            // "We use greedy decoding, with a heuristic limit of 6 output tokens
            // per second of audio to avoid repeated output sequences."
            const max_new_tokens = Math.floor(aud.length / sampling_rate) * 6;
            const outputs = await this.model.generate({ max_new_tokens, ...kwargs, ...inputs });

            const text = this.tokenizer.batch_decode(/** @type {Tensor} */ (outputs), { skip_special_tokens: true })[0];
            toReturn.push({ text });
        }
        return single ? toReturn[0] : toReturn;
    }

    async _call_cohere_asr(audio, kwargs) {
        const single = !Array.isArray(audio);
        const batchedAudio = single ? [audio] : audio;

        const feature_extractor = this.processor.feature_extractor;
        const sampling_rate = feature_extractor.config.sampling_rate;
        const preparedAudios = await prepareAudios(this, batchedAudio, sampling_rate);

        const language = kwargs.language ?? 'en';
        // @ts-expect-error TS2339
        const decoder_input_ids = this.processor.get_decoder_prompt_ids(language);

        const toReturn = [];
        for (const aud of preparedAudios) {
            // Split long audio at energy-based boundaries
            // @ts-expect-error TS2339
            const audioChunks = feature_extractor.split_audio(aud);

            const chunk_texts = [];
            for (const chunk of audioChunks) {
                const inputs = await this.processor(chunk);

                const outputs = await this.model.generate({
                    ...inputs,
                    decoder_input_ids,
                    ...kwargs,
                });

                const text = this.tokenizer
                    .decode(/** @type {Tensor} */ (outputs)[0].tolist(), { skip_special_tokens: true })
                    .trim();
                chunk_texts.push(text);
            }

            // @ts-expect-error TS2339
            const full_text = this.processor.constructor.join_chunks(chunk_texts, language);
            toReturn.push({ text: full_text });
        }
        return single ? toReturn[0] : toReturn;
    }

    async _call_cohere_asr_v2(audio, kwargs) {
        const { language = null, transcript_mode = null, return_timestamps = false, ...generate_kwargs } = kwargs;
        if (![false, true, 'word'].includes(return_timestamps)) {
            throw new Error("Cohere ASR v2 only supports word-level timestamps. Use `return_timestamps: 'word'`.");
        }

        const single = !Array.isArray(audio);
        const batchedAudio = single ? [audio] : audio;

        const processor = /** @type {import('../models/processors.js').CohereAsrV2Processor} */ (this.processor);
        const feature_extractor = /** @type {import('../models/feature_extractors.js').CohereAsrFeatureExtractor} */ (
            processor.feature_extractor
        );
        const { sampling_rate, hop_length } = feature_extractor.config;
        const preparedAudios = await prepareAudios(this, batchedAudio, sampling_rate);

        const toReturn = [];
        for (const aud of preparedAudios) {
            const texts = [];
            const chunks = [];
            let offset = 0; // start of the current audio chunk, in seconds
            for (const audio_chunk of feature_extractor.split_audio(aud)) {
                if (audio_chunk.length < hop_length) continue; // shorter than a single frame

                const inputs = await processor(audio_chunk, { language, transcript_mode });
                const { sequences, past_key_values, alignment_logits } = /** @type {any} */ (
                    await this.model.generate({
                        ...inputs,
                        ...generate_kwargs,
                        return_dict_in_generate: true,
                        return_alignment_logits: !!return_timestamps,
                    })
                );
                await past_key_values.dispose();

                const text = processor.decode(sequences[0].tolist(), { skip_special_tokens: true }).trim();
                texts.push(text);

                if (return_timestamps) {
                    const words = processor.align_word_timestamps(text, alignment_logits, language).chunks;
                    for (const { text, timestamp } of words) {
                        chunks.push({ text, timestamp: timestamp.map((time) => round(offset + time, 2)) });
                    }
                    offset += (inputs.input_features.dims[1] * hop_length) / sampling_rate;
                }
            }

            // @ts-expect-error TS2339
            const text = processor.constructor.join_chunks(texts, language);
            toReturn.push({ text, ...(return_timestamps && { chunks }) });
        }
        return single ? toReturn[0] : toReturn;
    }
}
