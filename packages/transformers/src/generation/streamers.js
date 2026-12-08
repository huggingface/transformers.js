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

import {
    ByteFallbackDecoder,
    ByteLevelDecoder,
    MetaspaceDecoder,
    WordPieceDecoder,
    FuseDecoder,
    ReplaceDecoder,
    SequenceDecoder,
    StripDecoder,
} from '@huggingface/tokenizers';
import { PreTrainedTokenizer } from '../tokenization_utils.js';
import { apis } from '../env.js';

const is_chinese_char = (cp) =>
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f);

// The SentencePiece byte-fallback sequence can restart at a word-start token.
// It strips the leading space when restarted.
function wordStartMarker(tokenizer, options) {
    const decoder = tokenizer._tokenizer?.decoder;
    if (
        !decoder ||
        decoder.end_of_word_suffix ||
        tokenizer.decode !== PreTrainedTokenizer.prototype.decode ||
        tokenizer.decode_single !== PreTrainedTokenizer.prototype.decode_single ||
        (options.clean_up_tokenization_spaces ?? tokenizer._tokenizerConfig?.clean_up_tokenization_spaces) !== false
    ) {
        return null;
    }
    if (!(decoder instanceof SequenceDecoder) || decoder.decoders.length !== 4) return null;
    const [replace, bytes, fuse, strip] = decoder.decoders;
    return replace instanceof ReplaceDecoder &&
        replace.pattern?.source === '▁' &&
        replace.config.content === ' ' &&
        bytes instanceof ByteFallbackDecoder &&
        fuse instanceof FuseDecoder &&
        strip instanceof StripDecoder &&
        strip.content === ' ' &&
        strip.start === 1 &&
        strip.stop === 0
        ? '▁'
        : null;
}

function createDecodeStream(tokenizer, options) {
    if (
        tokenizer.decode !== PreTrainedTokenizer.prototype.decode ||
        tokenizer.decode_single !== PreTrainedTokenizer.prototype.decode_single
    ) {
        return null;
    }
    // Other decoders (including arbitrary Sequence decoders) buffer until finish().
    // Keep streaming those through decode() so users still receive word callbacks.
    const { decoder } = tokenizer._tokenizer;
    if (decoder) {
        const prototype = Object.getPrototypeOf(decoder);
        const incremental = [
            ByteLevelDecoder,
            WordPieceDecoder,
            MetaspaceDecoder,
            ReplaceDecoder,
            FuseDecoder,
            StripDecoder,
        ].some((type) => type.prototype === prototype);
        if (
            !incremental ||
            decoder._call !== prototype._call ||
            decoder.decode !== prototype.decode ||
            decoder.decode_chain !== prototype.decode_chain ||
            (decoder instanceof ByteLevelDecoder &&
                (decoder.convert_tokens_to_string !== prototype.convert_tokens_to_string ||
                    Object.getPrototypeOf(decoder.text_decoder) !== TextDecoder.prototype ||
                    decoder.text_decoder.decode !== TextDecoder.prototype.decode))
        ) {
            return null;
        }
    }
    return tokenizer._tokenizer.createDecodeStream(options);
}

const wordStartMarkers = new WeakMap();
const decodeStreams = new WeakMap();

function finishDecodeStream(streamer, state) {
    const text = state.pending + state.stream.finish();
    state.pending = '';
    state.stream = createDecodeStream(streamer.tokenizer, streamer.decode_kwargs);
    return text;
}

function lastPrintableSpace(text, streamer) {
    const clean_up =
        streamer.decode_kwargs.clean_up_tokenization_spaces ??
        streamer.tokenizer.config?.clean_up_tokenization_spaces ??
        true;
    if (!clean_up) return text.lastIndexOf(' ');

    // An incomplete UTF-8 character can still disappear (e.g. a split BOM).
    if (text.endsWith('\uFFFD')) text = text.slice(0, -1);

    // Adjacent spaces and apostrophes may disappear in chained cleanup.
    for (let i = text.lastIndexOf(' '); i >= 0; i = text.lastIndexOf(' ', i - 1)) {
        // A spaced apostrophe can consume one preceding space, then a contraction
        // can consume one more. Earlier spaces in the run are safe to deliver.
        if (text.startsWith('   ', i)) return i;
        if (text[i + 1] === "'") {
            // A bare quote can still form a contraction. Once another character
            // arrives, only 'v and 'r can still grow into 've and 're.
            const afterQuote = text[i + 2];
            const partialContraction = (afterQuote === 'v' || afterQuote === 'r') && i + 3 === text.length;
            if (afterQuote && afterQuote !== ' ' && !partialContraction) return i;
        } else if (text[i + 1] === 'n') {
            // Cleanup can form "n't" directly or first turn "n ' t" into "n't".
            // Once neither continuation is possible (as in "n'est"), the space is stable.
            const suffix = text.slice(i + 1);
            if (!"n't".startsWith(suffix) && !"n ' t".startsWith(suffix)) return i;
        } else if (text[i + 1] && text[i + 1] !== ' ') {
            return i;
        }
        if (i === 0) break;
    }
    return -1;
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
 * Simple text streamer that prints the token(s) to stdout as soon as entire words are formed.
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
        const stream = createDecodeStream(tokenizer, this.decode_kwargs);
        if (stream) decodeStreams.set(this, { stream, pending: '' });
        else wordStartMarkers.set(this, wordStartMarker(tokenizer, this.decode_kwargs));

        // variables used in the streaming process
        this.token_cache = [];
        this.print_len = 0;
        this.next_tokens_are_prompt = true;

        // Track special token IDs for special handling during streaming.
        this.special_ids = new Set(this.tokenizer.all_special_ids.map(BigInt));
    }

    /**
     * Receives tokens, decodes them, and prints them to stdout as soon as they form entire words.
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

        const state = decodeStreams.get(this);
        if (state) {
            const special = tokens.length === 1 && this.special_ids.has(tokens[0]);
            if (special && this.decode_kwargs.skip_special_tokens) return;
            if (is_prompt || special) {
                if (special && !is_prompt) this.on_finalized_text(finishDecodeStream(this, state), false);
                this.on_finalized_text(this.tokenizer.decode(tokens, this.decode_kwargs), false);
                return;
            }
            const delta = state.stream.push(tokens);
            let printable_text = '';
            if (delta.endsWith('\n') || (delta && is_chinese_char(delta.charCodeAt(delta.length - 1)))) {
                printable_text = state.pending + delta;
                state.pending = '';
            } else {
                const boundary = delta.lastIndexOf(' ') + 1;
                if (boundary) {
                    printable_text = state.pending + delta.slice(0, boundary);
                    state.pending = delta.slice(boundary);
                } else {
                    state.pending += delta;
                }
            }
            this.on_finalized_text(printable_text, false);
            return;
        }

        // Handle special tokens: flush any existing text, then print or skip them
        if (tokens.length === 1 && this.special_ids.has(tokens[0])) {
            if (this.decode_kwargs.skip_special_tokens) return;

            // Flush any existing cached text first
            if (this.token_cache.length > 0) {
                const text = this.tokenizer.decode(this.token_cache, this.decode_kwargs);
                const printable_text = text.slice(this.print_len);
                this.on_finalized_text(printable_text, false);
                this.token_cache = [];
                this.print_len = 0;
            }
            // Print the special token immediately
            const special_text = this.tokenizer.decode(tokens, this.decode_kwargs);
            this.on_finalized_text(special_text, false);
            return;
        }

        for (const token of tokens) {
            this.token_cache.push(token);
        }
        const text = this.tokenizer.decode(this.token_cache, this.decode_kwargs);

        let printable_text;
        if (is_prompt || text.endsWith('\n')) {
            // After the symbol for a new line, we flush the cache.
            printable_text = text.slice(this.print_len);
            this.token_cache = [];
            this.print_len = 0;
        } else if (text.length > 0 && is_chinese_char(text.charCodeAt(text.length - 1))) {
            // If the last token is a CJK character, we print the characters.
            printable_text = text.slice(this.print_len);
            this.print_len += printable_text.length;
        } else {
            // Otherwise, prints until the last space char (simple heuristic to avoid printing incomplete words,
            // which may change with the subsequent token -- there are probably smarter ways to do this!)
            printable_text = text.slice(this.print_len, lastPrintableSpace(text, this) + 1);
            this.print_len += printable_text.length;

            // A singleton that advanced the word boundary wasn't filtered. An
            // ASCII word with its own leading space terminates any preceding
            // byte run, so later bytes cannot change the already emitted prefix.
            // Keep the word's ID: even a long row of invisible tokens must not
            // reset decoder context. Otherwise continue decoding the cache.
            const marker = wordStartMarkers.get(this);
            if (marker && printable_text && tokens.length === 1 && this.token_cache.length > 1) {
                const piece = this.tokenizer._tokenizer.id_to_token(Number(tokens[0]));
                const word = piece?.slice(1);
                if (piece?.startsWith(marker) && /^[A-Za-z]+$/.test(word) && text.endsWith(' ' + word)) {
                    this.token_cache = [tokens[0]];
                    this.print_len = 0;
                }
            }
        }

        this.on_finalized_text(printable_text, false);
    }

    /**
     * Flushes any remaining cache and prints a newline to stdout.
     */
    end() {
        let printable_text;
        const state = decodeStreams.get(this);
        if (state) {
            printable_text = finishDecodeStream(this, state);
        } else if (this.token_cache.length > 0) {
            const text = this.tokenizer.decode(this.token_cache, this.decode_kwargs);
            printable_text = text.slice(this.print_len);
            this.token_cache = [];
            this.print_len = 0;
        } else {
            printable_text = '';
        }
        this.next_tokens_are_prompt = true;
        this.on_finalized_text(printable_text, true);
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
