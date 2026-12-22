/**
 * @file Streamers for surfacing generated tokens as they are produced.
 *
 * Pass a `TextStreamer` (or `WhisperTextStreamer` for audio transcription) via
 * the `streamer` argument of `generate()` to receive decoded text as tokens
 * are emitted — useful for chat UIs and incremental transcription.
 *
 * **Example:** Stream generated text to stdout
 * ```javascript
 * import { pipeline, TextStreamer } from '@huggingface/transformers';
 *
 * const generator = await pipeline('text-generation', 'onnx-community/Qwen3-0.6B-ONNX');
 * const streamer = new TextStreamer(generator.tokenizer, {
 *   skip_prompt: true,
 *   callback_function: (text) => process.stdout.write(text),
 * });
 * await generator('Tell me a joke about JavaScript.', { max_new_tokens: 64, streamer });
 * ```
 *
 * @module generation/streamers
 */

import { apis } from '../env.js';

/**
 * Incremental decoding for tokenizers whose decoder has no native `decode_stream` (e.g. Llama 2 and Gemma).
 * Re-decodes only the tokens since the last piece of text, which provide the context for the next one.
 * Clean-up is disabled, since it can alter text which has already been streamed.
 * Adapted from `DecodeStream` in https://github.com/huggingface/tokenizers.
 */
class FallbackDecodeStream {
    /**
     * @param {import('../tokenization_utils.js').PreTrainedTokenizer} tokenizer
     * @param {Object} decode_kwargs
     */
    constructor(tokenizer, decode_kwargs) {
        this.tokenizer = tokenizer;
        this.decode_kwargs = { ...decode_kwargs, clean_up_tokenization_spaces: false };

        /** @type {bigint[]} */
        this.ids = [];
        this.prefix = ''; // Text of `ids` which has already been returned
        this.prefix_index = 0; // Number of `ids` which produced `prefix`
    }

    /** @param {bigint[]} ids */
    step(ids) {
        this.ids = this.ids.concat(ids);
        const text = this.tokenizer.decode(this.ids, this.decode_kwargs);
        // A trailing replacement character means that the last character may still be incomplete.
        if (text.length <= this.prefix.length || text.endsWith('\uFFFD')) return '';

        const delta = text.slice(this.prefix.length);
        this.ids = this.ids.slice(this.prefix_index);
        this.prefix = this.tokenizer.decode(this.ids, this.decode_kwargs);
        this.prefix_index = this.ids.length;
        return delta;
    }

    finish() {
        return this.tokenizer.decode(this.ids, this.decode_kwargs).slice(this.prefix.length);
    }
}

/**
 * Abstract base class for output streamers.
 */
export class BaseStreamer {
    /**
     * Function that is called by `.generate()` to push new tokens
     * @param {bigint[][]} value
     */
    put(value) {
        throw Error('Not implemented');
    }

    /**
     * Function that is called by `.generate()` to signal the end of generation
     */
    end() {
        throw Error('Not implemented');
    }
}

const stdout_write = apis.IS_PROCESS_AVAILABLE ? (x) => process.stdout.write(x) : (x) => console.log(x);

/**
 * Simple text streamer that prints the token(s) to stdout as soon as they are decoded.
 * Characters split across multiple tokens are only printed once complete.
 */
export class TextStreamer extends BaseStreamer {
    /**
     *
     * @param {import('../tokenization_utils.js').PreTrainedTokenizer} tokenizer
     * @param {Object} options
     * @param {boolean} [options.skip_prompt=false] Whether to skip the prompt tokens
     * @param {boolean} [options.skip_special_tokens=true] Whether to skip special tokens when decoding
     * @param {function(string): void} [options.callback_function=null] Function to call when a piece of text is ready to display
     * @param {function(bigint[]): void} [options.token_callback_function=null] Function to call when a new token is generated
     * @param {Object} [options.decode_kwargs={}] Additional keyword arguments to pass to the tokenizer's decode method
     */
    constructor(
        tokenizer,
        {
            skip_prompt = false,
            callback_function = null,
            token_callback_function = null,
            skip_special_tokens = true,
            decode_kwargs = {},
            ...kwargs
        } = {},
    ) {
        super();
        this.tokenizer = tokenizer;
        this.skip_prompt = skip_prompt;
        this.callback_function = callback_function ?? stdout_write;
        this.token_callback_function = token_callback_function;
        this.decode_kwargs = { skip_special_tokens, ...decode_kwargs, ...kwargs };

        // variables used in the streaming process
        /** @type {{ step(ids: bigint[]): string, finish(): string }|null} */
        this.decode_stream = null;
        this.next_tokens_are_prompt = true;
    }

    /**
     * Receives tokens, decodes them, and prints them to stdout as soon as they are decoded.
     * @param {bigint[][]} value
     */
    put(value) {
        if (value.length > 1) {
            throw Error('TextStreamer only supports batch size of 1');
        }

        const is_prompt = this.next_tokens_are_prompt;
        if (is_prompt) {
            this.next_tokens_are_prompt = false;
            if (this.skip_prompt) return;
        }

        const tokens = value[0];
        this.token_callback_function?.(tokens);

        this.decode_stream ??=
            this.tokenizer._tokenizer.decode_stream(this.decode_kwargs) ??
            new FallbackDecodeStream(this.tokenizer, this.decode_kwargs);
        this.on_finalized_text(this.decode_stream.step(tokens), false);
    }

    /**
     * Prints any remaining text, followed by a newline when printing to stdout.
     */
    end() {
        const text = this.decode_stream?.finish() ?? '';
        this.decode_stream = null;
        this.next_tokens_are_prompt = true;
        this.on_finalized_text(text, true);
    }

    /**
     * Prints the new text to stdout. If the stream is ending, also prints a newline.
     * @param {string} text
     * @param {boolean} stream_end
     */
    on_finalized_text(text, stream_end) {
        if (text.length > 0) {
            this.callback_function?.(text);
        }
        if (stream_end && this.callback_function === stdout_write && apis.IS_PROCESS_AVAILABLE) {
            this.callback_function?.('\n');
        }
    }
}

/**
 * Utility class to handle streaming of tokens generated by whisper speech-to-text models.
 * Callback functions are invoked when each of the following events occur:
 *  - A new chunk starts (on_chunk_start)
 *  - A new token is generated (callback_function)
 *  - A chunk ends (on_chunk_end)
 *  - The stream is finalized (on_finalize)
 */
export class WhisperTextStreamer extends TextStreamer {
    /**
     * @param {import('../models/whisper/tokenization_whisper.js').WhisperTokenizer} tokenizer
     * @param {Object} options
     * @param {boolean} [options.skip_prompt=false] Whether to skip the prompt tokens
     * @param {function(string): void} [options.callback_function=null] Function to call when a piece of text is ready to display
     * @param {function(bigint[]): void} [options.token_callback_function=null] Function to call when a new token is generated
     * @param {function(number): void} [options.on_chunk_start=null] Function to call when a new chunk starts
     * @param {function(number): void} [options.on_chunk_end=null] Function to call when a chunk ends
     * @param {function(): void} [options.on_finalize=null] Function to call when the stream is finalized
     * @param {number} [options.time_precision=0.02] Precision of the timestamps
     * @param {boolean} [options.skip_special_tokens=true] Whether to skip special tokens when decoding
     * @param {Object} [options.decode_kwargs={}] Additional keyword arguments to pass to the tokenizer's decode method
     */
    constructor(
        tokenizer,
        {
            skip_prompt = false,
            callback_function = null,
            token_callback_function = null,
            on_chunk_start = null,
            on_chunk_end = null,
            on_finalize = null,
            time_precision = 0.02,
            skip_special_tokens = true,
            decode_kwargs = {},
        } = {},
    ) {
        super(tokenizer, {
            skip_prompt,
            skip_special_tokens,
            callback_function,
            token_callback_function,
            decode_kwargs,
        });
        this.timestamp_begin = tokenizer.timestamp_begin;

        this.on_chunk_start = on_chunk_start;
        this.on_chunk_end = on_chunk_end;
        this.on_finalize = on_finalize;

        this.time_precision = time_precision;

        this.waiting_for_timestamp = false;
    }

    /**
     * @param {bigint[][]} value
     */
    put(value) {
        if (value.length > 1) {
            throw Error('WhisperTextStreamer only supports batch size of 1');
        }
        const tokens = value[0];

        // Check if the token is a timestamp
        if (tokens.length === 1) {
            const offset = Number(tokens[0]) - this.timestamp_begin;
            if (offset >= 0) {
                const time = offset * this.time_precision;
                if (this.waiting_for_timestamp) {
                    this.on_chunk_end?.(time);
                } else {
                    this.on_chunk_start?.(time);
                }
                this.waiting_for_timestamp = !this.waiting_for_timestamp; // Toggle

                // NOTE: Timestamp tokens should not be printed. Although, since they
                // aren't classified as "special tokens", we need to handle them here.
                this.token_callback_function?.(tokens);
                return;
            }
        }
        return super.put(value);
    }

    end() {
        super.end();
        this.on_finalize?.();
    }
}
