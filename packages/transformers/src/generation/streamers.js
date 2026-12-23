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
import { WhisperTokenizer } from '../models/whisper/tokenization_whisper.js';
import { PreTrainedTokenizer } from '../tokenization_utils.js';

// Byte tokens (e.g. "<0xF0>") of tokenizers with a `ByteFallback` decoder.
const BYTE_TOKEN_REGEX = /^<0x[+0-9A-Fa-f][0-9A-Fa-f]>$/;

// id_to_token alone misses unknown-token mapping and config-only special tokens.
// Use the same tokenizers.js lookup as decode() before deciding on byte boundaries.
function effective_token(tokenizer, id, skip_special_tokens) {
    return tokenizer._tokenizer['decode_tokens']([id], skip_special_tokens)[0];
}

// The end of the text, if clean-up may still change it: a space, followed only by characters which can occur before the
// last character of a pattern below (or nothing, if there is no such space).
const UNSETTLED_REGEX = /(?: [ 'nver]*)?$/;

/**
 * Same as `clean_up_tokenization` in tokenizers.js, which is not exported.
 * @param {string} text
 */
const clean_up_tokenization = (text) =>
    text
        .replace(/ ([.?!,])/g, '$1')
        .replace(/ ' /g, "'")
        .replace(/ (n't|'(?:m|s|ve|re))/g, '$1');

/**
 * Incremental version of `tokenizer.decode`, for when tokenizers.js has no native `decode_stream` (e.g. Llama 2 and Gemma)
 * or when it can't be used (e.g. Whisper, which overrides `decode`). The pieces of text always join to the decoded text.
 *
 * Only decodes the tokens since the last piece of text, which provide the context for the next one.
 * Adapted from `DecodeStream` in https://github.com/huggingface/tokenizers.
 */
class FallbackDecodeStream {
    /**
     * @param {PreTrainedTokenizer} tokenizer
     * @param {Object} decode_kwargs
     * @param {boolean} preserve_ids Whether an override can reinterpret IDs before decoding.
     */
    constructor(tokenizer, decode_kwargs, preserve_ids) {
        this.tokenizer = tokenizer;
        this.preserve_ids = preserve_ids;

        // Clean-up can span multiple pieces of text, so it is applied separately.
        this.clean_up =
            decode_kwargs.clean_up_tokenization_spaces ?? tokenizer._tokenizer['clean_up_tokenization_spaces'];
        this.decode_kwargs = { ...decode_kwargs, clean_up_tokenization_spaces: false };

        /** @type {bigint[]} */
        this.context_ids = []; // Tokens which produced the last piece of text
        this.context = ''; // Text of `context_ids`
        /** @type {bigint[]} */
        this.pending_ids = []; // Tokens received since then
        this.unsettled = ''; // Decoded text which clean-up may still change
    }

    /** @param {bigint[]} ids */
    step(ids) {
        // An ignored ID must not interrupt a run of byte tokens.
        let last_token;
        for (const id of ids) {
            const token = effective_token(this.tokenizer, id, this.decode_kwargs.skip_special_tokens);
            // Use effective tokens for byte boundaries, but let overrides see the original IDs.
            if (token != null || this.preserve_ids) this.pending_ids.push(id);
            if (token != null) last_token = token;
        }
        if (last_token == null) return '';

        // Consecutive byte tokens are decoded together, and an invalid one replaces all of them (even those which formed
        // complete characters), so wait for the last one.
        if (BYTE_TOKEN_REGEX.test(last_token)) return '';

        const text = this.decode_pending();
        // A trailing replacement character means that the last character may still be incomplete.
        if (text === '' || text.endsWith('\uFFFD')) return '';

        this.context_ids = this.pending_ids;
        this.context = this.tokenizer.decode(this.context_ids, this.decode_kwargs);
        this.pending_ids = [];
        return this.settle(text);
    }

    finish() {
        const text = this.pending_ids.length > 0 ? this.decode_pending() : '';
        return this.settle(text, true);
    }

    decode_pending() {
        const ids = this.context_ids.concat(this.pending_ids);
        return this.tokenizer.decode(ids, this.decode_kwargs).slice(this.context.length);
    }

    /**
     * Clean up the text (if enabled), and hold back the end of it if later text can still affect it.
     * @param {string} text
     * @param {boolean} [final=false]
     */
    settle(text, final = false) {
        if (!this.clean_up) return text;

        text = this.unsettled + text;
        const end = final ? text.length : text.search(UNSETTLED_REGEX);
        this.unsettled = text.slice(end);
        return clean_up_tokenization(text.slice(0, end));
    }
}

// Once tokens are combined, a subsequent rewrite can change text we've already emitted.
// Keep streaming common byte-fallback sequences with token-local replacements and a leading strip.
function can_stream_sequence(decoders) {
    let combined = false;
    let may_create_bytes = false;
    let leading_strip = 0;
    for (const { type, start = 0, stop, content } of decoders ?? []) {
        if (type === 'Replace' && !combined) {
            // The fallback detects bytes from raw tokens. Replacements that insert whitespace
            // (e.g. Llama's "▁" → " ") cannot turn a non-byte token into "<0xHH>".
            if (!/\s/.test(content)) may_create_bytes = true;
        } else if (type === 'Strip') {
            // Before combination Strip is token-local. Afterwards the rolling context can
            // account for only one leading character, and the trailing edge can still move.
            if (combined) {
                leading_strip += start;
                if (stop || leading_strip > 1) return false;
            }
            may_create_bytes = true;
        } else if (type === 'Fuse' || (type === 'ByteFallback' && !combined && !may_create_bytes)) {
            combined = true;
        } else {
            return false;
        }
    }
    return true;
}

/**
 * @param {PreTrainedTokenizer} tokenizer
 * @param {Object} decode_kwargs
 * @returns {{ step(ids: bigint[]): string, finish(): string }}
 */
function create_decode_stream(tokenizer, decode_kwargs) {
    // The native stream bypasses these methods, so it can only be used if they aren't overridden.
    const { decode, decode_single } = PreTrainedTokenizer.prototype;
    const overridden = tokenizer.decode !== decode || tokenizer.decode_single !== decode_single;
    if (!overridden) {
        const stream = tokenizer._tokenizer.decode_stream(decode_kwargs);
        if (stream) return stream;
    }

    // Applying clean-up to the output of an override would reverse the order of operations.
    const clean_up = decode_kwargs.clean_up_tokenization_spaces ?? tokenizer._tokenizer['clean_up_tokenization_spaces'];
    const { decoder, model } = tokenizer._tokenizerJSON;
    // Whisper delegates plain text to the base decoder, so clean-up can run incrementally.
    const plain_whisper =
        tokenizer.decode === WhisperTokenizer.prototype.decode &&
        tokenizer.decode_single === decode_single &&
        !decode_kwargs.decode_with_timestamps;
    if (
        (overridden && !plain_whisper && clean_up) ||
        // Suffix replacement runs after the decoder and can span multiple tokens.
        (decoder && model?.end_of_word_suffix) ||
        (decoder?.type === 'Sequence' && !can_stream_sequence(decoder.decoders))
    ) {
        return new BufferedDecodeStream(tokenizer, decode_kwargs);
    }
    return new FallbackDecodeStream(tokenizer, decode_kwargs, overridden && !plain_whisper);
}

class BufferedDecodeStream {
    constructor(tokenizer, decode_kwargs) {
        this.tokenizer = tokenizer;
        this.decode_kwargs = decode_kwargs;
        this.pending_ids = [];
    }

    step(ids) {
        for (const id of ids) this.pending_ids.push(id);
        return '';
    }

    finish() {
        return this.pending_ids.length ? this.tokenizer.decode(this.pending_ids, this.decode_kwargs) : '';
    }
}

// Timestamp tokens separate chunks, but can fall inside a UTF-8 character. Probe byte
// boundaries without clean-up or custom transformations, then decode the complete IDs
// through the original stream so its clean-up and override order is preserved.
function finish_whisper_chunk(stream) {
    const { pending_ids, tokenizer, decode_kwargs } = stream;
    // At most three bytes of one UTF-8 character can be incomplete, but one token
    // may finish a preceding character and start another. Check each link once.
    const suffix = [];
    let end = pending_ids.length;
    for (let i = end - 1; i >= 0 && suffix.length < 3; --i) {
        const id = Number(pending_ids[i]);
        if (!effective_token(tokenizer, id, decode_kwargs.skip_special_tokens)) continue;
        suffix.unshift(id);
        const bytes = tokenizer._tokenizer.decode_stream({
            skip_special_tokens: decode_kwargs.skip_special_tokens,
            clean_up_tokenization_spaces: false,
        });
        if (!bytes) break;
        const text = bytes.step(suffix);
        if (bytes.finish()) {
            end = i;
            // An orphaned continuation at the front can belong to the preceding
            // token. Probe that prefix without replaying the suffix we just found.
            if (!text.startsWith('\uFFFD')) break;
            suffix.length = 0;
        }
    }
    const carry = pending_ids.splice(end);
    const text = stream.finish();
    stream.pending_ids = carry;
    return text;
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
 * Streams complete characters to `callback_function` (stdout by default).
 *
 * When a decoder sequence can rewrite earlier text, fallback decoding replaces word
 * suffixes, or clean-up must run before a custom decoder, the streamer retains token
 * IDs and delivers the text at `end()`. `token_callback_function` still receives
 * each input row immediately, except for a prompt skipped with `skip_prompt`.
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
     * Receives a row of tokens and delivers any text that is ready to display.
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

        this.decode_stream ??= create_decode_stream(this.tokenizer, this.decode_kwargs);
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
 *
 * Text clean-up runs independently for each timestamped chunk. For example, a period at the
 * start of a chunk cannot remove a space from the preceding chunk, so joined text may differ
 * from decoding all tokens at once. An incomplete UTF-8 character carries over to the next chunk.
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
                    if (
                        this.decode_stream instanceof FallbackDecodeStream ||
                        this.decode_stream instanceof BufferedDecodeStream
                    ) {
                        this.on_finalized_text(finish_whisper_chunk(this.decode_stream), false);
                    } else if (this.decode_stream) {
                        const text = this.decode_stream.finish();
                        this.decode_stream = null;
                        this.on_finalized_text(text, false);
                    }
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
