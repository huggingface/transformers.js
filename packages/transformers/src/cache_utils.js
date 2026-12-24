/**
 * @file Cache classes used by `generate()` to preserve and reuse decoder
 * past key/value tensors across calls. Pass a `DynamicCache` through
 * generation options when you need to persist KV state between turns, or
 * a `StaticCache` to keep the key/values in fixed-size GPU buffers on WebGPU.
 *
 * @module generation/cache
 */

/// <reference types="@webgpu/types" />

import { Tensor } from './utils/tensor.js';
import { DataTypeMap } from './utils/dtypes.js';
import { createGpuBufferTensor, isONNXProxy } from './backends/onnx.js';

/** @typedef {import('./utils/tensor.js').DataType} DataType */

/**
 * Map a cache output name to the corresponding cache input name.
 * @param {string} name The output name.
 * @returns {string} The matching input name.
 */
export function presentNameToPastName(name) {
    return (
        name
            // Hybrid cache architecture
            .replace('present_ssm', 'past_ssm') // Mamba
            .replace('present_conv', 'past_conv') // LFM2
            .replace('present_recurrent', 'past_recurrent') // Qwen3.5
            .replace('present_compressor', 'past_compressor') // Deepseek V4
            .replace('present_indexer', 'past_indexer') // Deepseek V4

            // Standard cache architecture
            .replace('present', 'past_key_values')
    );
}

/**
 * A cache class that stores past key values as named tensors.
 */
class _DynamicCache {
    /**
     * Create a DynamicCache, optionally pre-populated with entries.
     * @param {Record<string, Tensor>} [entries] Initial name→Tensor mappings.
     */
    constructor(entries) {
        if (!entries) return;
        for (const key in entries) {
            if (key in this) {
                throw new TypeError(`Key "${key}" conflicts with an existing property on DynamicCache`);
            }
            const value = entries[key];
            if (!(value instanceof Tensor)) {
                throw new TypeError(`Expected a Tensor for key "${key}", got ${typeof value}`);
            }
            this[key] = value;
        }
    }

    /**
     * Get the cached sequence length. This requires at least one attention cache entry to be present.
     * @returns {number} The past sequence length.
     */
    get_seq_length() {
        /** @type {Record<string, Tensor>} */
        const self = /** @type {any} */ (this);

        if (Object.keys(self).length === 0) {
            return 0;
        }

        for (const name in self) {
            if (name.startsWith('past_key_values.')) {
                return self[name].dims.at(-2);
            }
        }
        throw new Error('Unable to determine sequence length from the cache.');
    }

    /**
     * Update the cache in-place with new entries, disposing replaced GPU tensors.
     * @param {Record<string, Tensor>} newEntries The new name → Tensor mappings.
     */
    update(newEntries) {
        for (const key in newEntries) {
            const oldValue = this[key];
            const newValue = newEntries[key];
            if (oldValue && oldValue !== newValue && oldValue.location === 'gpu-buffer') {
                oldValue.dispose();
            }
            this[key] = newValue;
        }
    }

    /**
     * Dispose all contained tensors whose data resides on the GPU.
     * Returns a promise that resolves when all disposals are complete.
     * @returns {Promise<void>} Promise that resolves when all GPU tensors are disposed.
     */
    async dispose() {
        const promises = [];
        for (const t of /** @type {Tensor[]} */ (Object.values(this))) {
            if (t.location === 'gpu-buffer') {
                promises.push(t.dispose());
            }
        }
        await Promise.all(promises);
    }
}

/**
 * Mutable cache of decoder past key/value tensors used by `generate()`.
 *
 * Pass a `DynamicCache` through generation options when you need to preserve
 * cache tensors across calls or inspect them from `return_dict_in_generate`.
 *
 * @typedef {Record<string, Tensor> & _DynamicCache} DynamicCache
 */

export const DynamicCache = /** @type {new (entries?: Record<string, Tensor>) => DynamicCache} */ (
    /** @type {unknown} */ (_DynamicCache)
);

/**
 * Whether a cache input holds attention keys or values, which grow along a sequence axis.
 * Other states can share the `past_key_values.` prefix.
 * @param {string} name The cache input name.
 * @returns {boolean}
 */
function isAttentionEntry(name) {
    return name.startsWith('past_key_values.') && (name.endsWith('.key') || name.endsWith('.value'));
}

/**
 * A cache with a fixed, pre-allocated capacity. Attention entries are held in GPU buffers that are written in place.
 */
class _StaticCache {
    /** @type {number} */
    #max_cache_len;
    /** @type {number} */
    #seq_length = 0;
    /** @type {Record<string, Tensor|null>|null} Output name -> in-place output tensor (or null = ORT-allocated). */
    #fetches = null;
    /** @type {Map<string, string>} Output name -> the non-attention state it replaces after each run. */
    #states = new Map();
    /** @type {GPUBuffer[]} GPU buffers owned by this cache. */
    #buffers = [];
    /** @type {Object|null} The session the cache is allocated for. */
    #session = null;
    /** @type {boolean} */
    #disposed = false;
    /** @type {boolean} Whether a forward pass that did not write its outputs in place left the entries inconsistent. */
    #corrupted = false;
    /** @type {boolean} */
    #in_use = false;
    /** @type {boolean} Whether a forward pass is running. */
    #running = false;
    /** @type {Promise<void>|null} The allocation in flight, if any. */
    #allocation = null;

    /**
     * @param {Object} options
     * @param {number} options.max_cache_len Maximum total sequence length (prompt + generated tokens).
     */
    constructor({ max_cache_len }) {
        if (!Number.isInteger(max_cache_len) || max_cache_len <= 0) {
            throw new Error(`StaticCache requires a positive integer \`max_cache_len\`, got ${max_cache_len}.`);
        }
        this.#max_cache_len = max_cache_len;
    }

    get max_cache_len() {
        return this.#max_cache_len;
    }

    get allocated() {
        return this.#fetches !== null;
    }

    #assertUsable() {
        if (this.#disposed) {
            throw new Error('StaticCache has been disposed. Create a new StaticCache instead.');
        }
        if (this.#corrupted) {
            throw new Error(
                'StaticCache is in an inconsistent state after a forward pass that did not write its outputs in place. ' +
                    'Dispose it and create a new StaticCache instead.',
            );
        }
    }

    /**
     * Get the cached sequence length.
     * @returns {number} The past sequence length.
     */
    get_seq_length() {
        return this.#seq_length;
    }

    /**
     * No-op: attention outputs are written in place, and other states are replaced after each successful run.
     * @param {Record<string, Tensor>} newEntries Ignored.
     */
    update(newEntries) {}

    /**
     * Allocate the cache buffers from the decoder session's metadata. Nothing is attached to
     * the cache unless every allocation succeeds, and only one allocation can be in flight.
     *
     * @param {Object} session The decoder InferenceSession (with `.config.device` attached).
     * @param {Set<string>} cacheInputNames Cache input names (from `getCacheNames`).
     * @param {Record<string, number>} symbols Resolved symbolic dims (e.g. `{ batch_size: 1 }`).
     * @returns {Promise<void>}
     * @internal
     */
    async _allocate(session, cacheInputNames, symbols) {
        this.#assertUsable();
        if (this.#allocation) {
            throw new Error(
                'This StaticCache is already being allocated by a concurrent forward pass. ' +
                    'A StaticCache can only serve one generation at a time.',
            );
        }
        if (session.config?.device !== 'webgpu') {
            throw new Error(
                `StaticCache is only supported on the 'webgpu' device (got '${session.config?.device}'). ` +
                    'Use DynamicCache (the default) instead.',
            );
        }
        if (isONNXProxy()) {
            throw new Error('StaticCache is not supported when the ONNX backend is proxied.');
        }

        this.#allocation = this.#allocateEntries(session, cacheInputNames, symbols);
        try {
            await this.#allocation;
        } finally {
            this.#allocation = null;
        }
    }

    /**
     * Create the cache entries and commit them onto the cache, or release them all on failure.
     *
     * @param {Object} session The decoder InferenceSession.
     * @param {Set<string>} cacheInputNames Cache input names.
     * @param {Record<string, number>} symbols Resolved symbolic dims.
     * @returns {Promise<void>}
     * @internal
     */
    async #allocateEntries(session, cacheInputNames, symbols) {
        /** @type {Record<string, Tensor>} */
        const entries = Object.create(null);
        /** @type {GPUBuffer[]} */
        const buffers = [];
        try {
            // Resolve and validate every shape before allocating, as this only needs metadata.
            /** @type {Map<string, {type: string, dims: number[]}>} */
            const specs = new Map();
            for (const meta of session.inputMetadata) {
                if (!cacheInputNames.has(meta.name)) continue;

                const isAttention = isAttentionEntry(meta.name);
                const dims = meta.shape.map((d, i) => {
                    const isSequenceAxis = isAttention && i === meta.shape.length - 2;
                    if (typeof d === 'number' && d > 0) {
                        // A fixed sequence axis is the real capacity of the entry.
                        if (isSequenceAxis && d !== this.#max_cache_len) {
                            throw new Error(
                                `StaticCache: cache input '${meta.name}' has a fixed sequence length of ${d}, ` +
                                    `which does not match \`max_cache_len\` (${this.#max_cache_len}). ` +
                                    `Set \`max_cache_len\` to ${d} or use DynamicCache (the default) instead.`,
                            );
                        }
                        return d;
                    }
                    if (symbols[d] !== undefined) return symbols[d];
                    if (isSequenceAxis) return this.#max_cache_len;
                    throw new Error(
                        `StaticCache: unable to resolve dimension ${i} (${JSON.stringify(d)}) of cache input ` +
                            `'${meta.name}' (shape: [${meta.shape.map((x) => JSON.stringify(x)).join(', ')}]). ` +
                            'Use DynamicCache (the default) instead.',
                    );
                });
                specs.set(meta.name, { type: meta.type, dims });
            }
            if (specs.size === 0) {
                throw new Error(
                    'StaticCache: the model session has no cache inputs. ' +
                        'Use DynamicCache (the default) for models without a KV cache.',
                );
            }
            // Only attention entries are held in fixed-size buffers, so a StaticCache would bring no benefit.
            if (![...specs.keys()].some(isAttentionEntry)) {
                throw new Error(
                    'StaticCache: the model session has no attention key/value cache inputs. ' +
                        'Use DynamicCache (the default) instead.',
                );
            }

            /** @type {Record<string, string>} The cache input each cache output updates. */
            const pastNames = Object.create(null);
            for (const meta of session.outputMetadata) {
                const past = presentNameToPastName(meta.name);
                if (meta.name === past || !specs.has(past)) continue;
                // Only attention entries are written in place. Other states (e.g., conv or recurrent states) are
                // replaced by the new outputs after each run, as writing them in place is not verified for every export.
                if (isAttentionEntry(past)) {
                    this.#checkShareBufferSemantics(meta, past, specs.get(past));
                }
                pastNames[meta.name] = past;
            }
            // An entry that no output is written into would be fed to the model but never updated.
            const written = new Set(Object.values(pastNames));
            for (const name of specs.keys()) {
                if (!written.has(name)) {
                    throw new Error(
                        `StaticCache: cache input '${name}' has no matching output to be written back into. ` +
                            'Use DynamicCache (the default) instead.',
                    );
                }
            }

            for (const [name, { type, dims }] of specs) {
                if (!isAttentionEntry(name)) {
                    // The initial (zero) state, replaced by the model's output after the first run.
                    const size = dims.reduce((a, b) => a * b, 1);
                    entries[name] = new Tensor(/** @type {DataType} */ (type), new DataTypeMap[type](size), dims);
                    continue;
                }
                const { tensor, gpuBuffer } = await createGpuBufferTensor(type, dims);
                // Track the buffer before wrapping so it is destroyed on a later failure.
                buffers.push(gpuBuffer);
                entries[name] = new Tensor(tensor);
                this.#assertUsable();
            }

            const fetches = Object.create(null);
            const states = new Map();
            for (const { name } of session.outputMetadata) {
                const past = pastNames[name];
                const inPlace = past !== undefined && isAttentionEntry(past);
                fetches[name] = inPlace ? entries[past] : null;
                if (past !== undefined && !inPlace) states.set(name, past);
            }

            // Only reached once every allocation has succeeded.
            Object.assign(this, entries);
            this.#buffers = buffers;
            this.#fetches = fetches;
            this.#states = states;
            this.#session = session;
        } catch (e) {
            // Release the tensors, and destroy the buffers even if that fails.
            try {
                for (const tensor of Object.values(entries)) {
                    tensor.dispose();
                }
            } finally {
                for (const buffer of buffers) {
                    if (typeof buffer.destroy === 'function') buffer.destroy();
                }
            }
            throw e;
        }
    }

    /**
     * Check whether an attention output can safely share the buffer of its cache input.
     * Rejects what the metadata shows to be incompatible with writing in place: a different
     * data type or rank, a fixed dimension that differs, and concatenation-style shapes whose
     * sequence axis grows with the past length. Other symbolic dimensions are not checked.
     *
     * @param {{name: string, type: string, shape: ReadonlyArray<number|string>}} present The output's metadata.
     * @param {string} pastName The matching cache input name.
     * @param {{type: string, dims: number[]}} entry The data type and dims the cache entry will be allocated with.
     * @internal
     */
    #checkShareBufferSemantics(present, pastName, entry) {
        const { name, type, shape } = present;
        const { dims } = entry;
        if (type !== entry.type) {
            throw new Error(
                `StaticCache: '${name}' has data type '${type}', but cache input '${pastName}' has '${entry.type}'. ` +
                    'Use DynamicCache (the default) instead.',
            );
        }

        const hasSameRank = shape.length === dims.length;
        if (hasSameRank) {
            const axis = dims.length - 2;
            const presentDim = shape[axis];
            if (typeof presentDim === 'string' && presentDim.includes('+')) {
                throw new Error(
                    `StaticCache requires past/present buffer sharing (\`past_present_share_buffer\`), but ` +
                        `'${name}' declares its sequence axis as '${presentDim}', which grows with the past length. ` +
                        'Use DynamicCache (the default) instead.',
                );
            }
            if (typeof presentDim === 'number' && presentDim > 0 && presentDim !== dims[axis]) {
                throw new Error(
                    `StaticCache: '${name}' has a fixed sequence length of ${presentDim}, ` +
                        `which does not match the allocated cache length (${dims[axis]}). ` +
                        `Set \`max_cache_len\` to ${presentDim} or use DynamicCache (the default) instead.`,
                );
            }
        }
        if (!hasSameRank || shape.some((d, i) => typeof d === 'number' && d > 0 && d !== dims[i])) {
            throw new Error(
                `StaticCache: '${name}' has shape [${shape.map((x) => JSON.stringify(x)).join(', ')}], which does not ` +
                    `match the shape of cache input '${pastName}' ([${dims.join(', ')}]). ` +
                    'Use DynamicCache (the default) instead.',
            );
        }
    }

    /**
     * Mark the cache as in use by a generation.
     * @internal
     */
    _acquire() {
        this.#assertUsable();
        if (this.#in_use) {
            throw new Error(
                'This StaticCache is already in use by a concurrent generation. ' +
                    'A StaticCache can only serve one generation at a time.',
            );
        }
        this.#in_use = true;
    }

    /**
     * Release the cache after a generation has finished.
     * @internal
     */
    _release() {
        this.#in_use = false;
    }

    /**
     * Mark the start of a forward pass. Passes cannot overlap, as each one is fed the cache
     * as the previous one left it.
     * @internal
     */
    _startRun() {
        if (this.#running) {
            throw new Error(
                'This StaticCache is already in use by a concurrent forward pass. ' +
                    'A StaticCache can only serve one forward pass at a time.',
            );
        }
        this.#running = true;
    }

    /**
     * Mark the end of a forward pass.
     * @internal
     */
    _endRun() {
        this.#running = false;
    }

    /**
     * @internal
     */
    _getFetches() {
        return this.#fetches;
    }

    /**
     * Assert that the cache is used with the session it was allocated for, as its entries
     * and fetches only fit that session.
     * @param {Object} session The decoder InferenceSession about to run.
     * @internal
     */
    _assertSession(session) {
        this.#assertUsable();
        if (this.#session !== session) {
            throw new Error(
                'This StaticCache is not allocated for this model session. ' +
                    'A StaticCache can only be used with the model it was first used with.',
            );
        }
    }

    /**
     * Assert that the run wrote every attention output in place. Otherwise the new data is not in the
     * cache's buffers, while other outputs may have been written, so the cache cannot be used any further.
     * @param {Record<string, Tensor>} outputs The outputs returned by the run.
     * @internal
     */
    _assertWrittenInPlace(outputs) {
        if (!this.#fetches) return;
        for (const [name, tensor] of Object.entries(this.#fetches)) {
            if (tensor !== null && outputs[name] !== tensor) {
                this.#corrupted = true;
                throw new Error(
                    `StaticCache: the '${name}' output was not written into the pre-allocated cache tensor. ` +
                        'Use DynamicCache (the default) instead.',
                );
            }
        }
    }

    /**
     * Check that `numTokens` more tokens fit in the cache, without changing its state.
     * @param {number} numTokens Number of tokens about to be written.
     * @internal
     */
    _checkCapacity(numTokens) {
        this.#assertUsable();
        if (this.#seq_length + numTokens > this.#max_cache_len) {
            throw new Error(
                `StaticCache capacity exceeded: ${this.#seq_length} cached + ${numTokens} new tokens > ` +
                    `max_cache_len (${this.#max_cache_len}). Increase \`max_cache_len\`.`,
            );
        }
    }

    /**
     * Advance the cached sequence length, and replace the non-attention states with their new values.
     * Call only after the run has succeeded.
     * @param {number} numTokens Number of tokens that were written.
     * @param {Record<string, Tensor>} outputs The outputs returned by the run.
     * @internal
     */
    _commit(numTokens, outputs) {
        const previous = [];
        for (const [name, past] of this.#states) {
            previous.push(this[past]);
            this[past] = outputs[name];
        }
        this.#seq_length += numTokens;
        // Only released once the cache holds the new states, so that a failure here leaves the cache consistent.
        for (const tensor of previous) {
            if (tensor.location === 'gpu-buffer') tensor.dispose();
        }
    }

    /**
     * Release the cache's tensors and destroy its GPU buffers. Idempotent; any
     * further use of the cache throws.
     * @returns {Promise<void>}
     */
    async dispose() {
        if (!this.#disposed) {
            if (this.#in_use) {
                throw new Error('Cannot dispose a StaticCache while it is in use by a generation.');
            }
            if (this.#running) {
                throw new Error('Cannot dispose a StaticCache while it is in use by a forward pass.');
            }
            this.#disposed = true;
            try {
                // Release the tensors (drops references only), and destroy the buffers even if that fails.
                for (const key of Object.keys(this)) {
                    const tensor = this[key];
                    if (tensor instanceof Tensor) {
                        tensor.dispose();
                    }
                    delete this[key];
                }
            } finally {
                for (const buffer of this.#buffers) {
                    if (typeof buffer.destroy === 'function') buffer.destroy();
                }
                this.#buffers = [];
                this.#fetches = null;
                this.#states = new Map();
                this.#session = null;
                this.#seq_length = 0;
            }
        }
        // Wait for an allocation in flight, which releases its own buffers once it sees the disposed flag.
        await this.#allocation?.catch(() => {});
    }
}

/**
 * Fixed-capacity cache of decoder past key/value tensors used by `generate()` on WebGPU,
 * for decoder-only models with a batch size of 1.
 *
 * Each attention entry is allocated once at `max_cache_len` and the model's key/value
 * outputs are written in place onto the same buffers via run-fetches. Other states, such
 * as conv or recurrent states, are replaced by the model's new outputs after each run.
 *
 * A cache serves one operation at a time, so callers must serialize the operations
 * that share it. `generate()` rejects a concurrent generation, a direct forward pass
 * (`model(...)`) rejects a concurrent forward pass, and `dispose()` is rejected while
 * either is running.
 *
 * The cache is owned by the caller and must be disposed:
 * ```js
 * const past_key_values = new StaticCache({ max_cache_len: 4096 });
 * try {
 *   await generator(messages, { max_new_tokens: 256, past_key_values });
 * } finally {
 *   await past_key_values.dispose();
 * }
 * ```
 *
 * @typedef {Record<string, Tensor> & _StaticCache} StaticCache
 */

export const StaticCache = /** @type {new (options: { max_cache_len: number }) => StaticCache} */ (
    /** @type {unknown} */ (_StaticCache)
);
