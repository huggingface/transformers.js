/**
 * @module pipelines
 */

import { Pipeline, prepareAudios } from './_base.js';

import { Tensor } from '../utils/tensor.js';
import { max, round } from '../utils/maths.js';
import { logger } from '../utils/logger.js';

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
 * @property {{text: string, index: number}[]} [unaligned_words] Words that Cohere Transcribe 2 could not time, indexed among words with alignment labels.
 * @property {string} [alignment_error] Explanation of incomplete or coarse-only word timing.
 *
 * @typedef {Object} AutomaticSpeechRecognitionSpecificParams Parameters specific to automatic-speech-recognition pipelines.
 * @property {boolean|'word'} [return_timestamps] Whether to return timestamps or not. Default is `false`.
 * Cohere Transcribe 2 supports `'word'` for word timestamps; it does not support `true`.
 * @property {'verbatim'|'clean'} [transcript_mode] Transcription style for Cohere Transcribe 2. Defaults to `verbatim`.
 * Cohere Transcribe 2 uses energy-based audio splits and returns one transcript per input. Custom chunk/stride settings,
 * Whisper decoding controls and structured generation output are unsupported. Use `model.generate()` for raw generation results.
 * @property {number} [chunk_length_s] The length of audio chunks to process in seconds. Default is 0 (no chunking).
 * @property {number} [stride_length_s] The length of overlap between consecutive audio chunks in seconds. If not provided, defaults to `chunk_length_s / 6`.
 * @property {boolean} [force_full_sequences] Whether to force outputting full sequences or not. Default is `false`.
 * @property {string} [language] The source language. Default is `null`, meaning it should be auto-detected. Use this to potentially improve performance if the source language is known.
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
            case 'cohere_asr_v2':
                return this._call_cohere_asr(audio, kwargs);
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
        const v2 = this.model.config.model_type === 'cohere_asr_v2';
        const {
            transcript_mode,
            return_timestamps,
            language: requestedLanguage,
            chunk_length_s,
            stride_length_s,
            force_full_sequences,
            task,
            num_frames,
            ...generation
        } = kwargs;
        const language = requestedLanguage ?? (v2 ? null : 'en');
        if (v2 && return_timestamps && return_timestamps !== 'word') {
            throw new Error("Cohere Transcribe 2 supports only return_timestamps: 'word'.");
        }
        if (v2) {
            if (chunk_length_s || stride_length_s) {
                throw new Error(
                    'Cohere Transcribe 2 uses energy-based splits; custom chunk_length_s and stride_length_s are unsupported.',
                );
            }
            if (force_full_sequences || num_frames != null || (task != null && task !== 'transcribe')) {
                throw new Error(
                    'Cohere Transcribe 2 supports transcription only, without force_full_sequences or num_frames.',
                );
            }
            const config = this.model._prepare_generation_config(generation.generation_config, generation);
            if (return_timestamps === 'word' && config.num_beams !== 1) {
                throw new Error('Cohere Transcribe 2 word timestamps require num_beams: 1.');
            }
            if (config.guidance_scale > 1) {
                throw new Error('Cohere Transcribe 2 does not support guidance_scale > 1.');
            }
            if (config.num_return_sequences !== 1) {
                throw new Error('Cohere Transcribe 2 supports only num_return_sequences: 1.');
            }
            if (config.return_dict_in_generate) {
                throw new Error(
                    'Cohere Transcribe 2 returns one transcript per input. Use model.generate() for return_dict_in_generate.',
                );
            }
        }
        const timeWords = v2 && return_timestamps === 'word';
        // @ts-expect-error TS2339
        const decoder_input_ids = this.processor.get_decoder_prompt_ids(language, transcript_mode);
        const preparedAudios = await prepareAudios(this, batchedAudio, sampling_rate);

        const toReturn = [];
        for (const aud of preparedAudios) {
            // Split long audio at energy-based boundaries
            // @ts-expect-error TS2339
            const audioChunks = feature_extractor.split_audio(aud);

            const chunk_texts = [];
            const chunks = [];
            const unaligned = [];
            const errors = [];
            let offset = 0;
            for (const chunk of audioChunks) {
                if (v2 && chunk.length < feature_extractor.config.hop_length) continue;
                const inputs = await this.processor(chunk);

                // @ts-expect-error Only Cohere Transcribe 2 exposes the timing heads.
                const encoded = timeWords ? await this.model.encode(inputs) : null;
                try {
                    const outputs = await this.model.generate({
                        ...inputs,
                        decoder_input_ids,
                        ...(v2 ? generation : kwargs),
                        ...(encoded && { encoder_outputs: encoded.last_hidden_state }),
                    });

                    const text = this.tokenizer
                        .decode(/** @type {Tensor} */ (outputs)[0].tolist(), { skip_special_tokens: true })
                        .trim();
                    chunk_texts.push(text);
                    if (encoded) {
                        // @ts-expect-error Only Cohere Transcribe 2 exposes word alignment.
                        const timed = await this.processor.align_word_timestamps(text, [encoded], language);
                        const base = chunks.length + unaligned.length;
                        for (const word of timed.chunks) {
                            chunks.push({ text: word.text, timestamp: word.timestamp.map((s) => s + offset) });
                        }
                        for (const word of timed.unaligned_words ?? [])
                            unaligned.push({ ...word, index: base + word.index });
                        if (timed.alignment_error) errors.push(timed.alignment_error);
                        offset +=
                            (encoded.word_boundary_logits.dims[1] * feature_extractor.config.hop_length) /
                            sampling_rate;
                    }
                } finally {
                    if (encoded) for (const tensor of Object.values(encoded)) tensor.dispose();
                }
            }

            // @ts-expect-error TS2339
            const full_text = this.processor.constructor.join_chunks(chunk_texts, language);
            toReturn.push({
                text: full_text,
                ...(timeWords && { chunks }),
                ...(unaligned.length && { unaligned_words: unaligned }),
                ...(errors.length && { alignment_error: errors.join(' ') }),
            });
        }
        return single ? toReturn[0] : toReturn;
    }
}
