/**
 * @file Shared types that describe model loading progress.
 *
 * `ProgressInfo` and its discriminated-union variants describe the payload
 * passed to a `progress_callback` so callers can render download UIs, log
 * byte counts, and react to the `ready` event.
 *
 * @module utils/core
 */

import { Callable } from './generic.js';

/**
 * @typedef {Object} InitiateProgressInfo
 * @property {'initiate'} status A file load is about to start.
 * @property {string} name The model ID or directory path.
 * @property {string} file The name of the file.
 */

/**
 * @typedef {Object} DownloadProgressInfo
 * @property {'download'} status A file download has started.
 * @property {string} name The model ID or directory path.
 * @property {string} file The name of the file.
 */

/**
 * @typedef {Object} ProgressStatusInfo
 * @property {'progress'} status A file download has reported byte progress.
 * @property {string} name The model ID or directory path.
 * @property {string} file The name of the file.
 * @property {number} progress A number between 0 and 100.
 * @property {number} loaded The number of bytes loaded.
 * @property {number} total The total number of bytes to be loaded.
 */

/**
 * @typedef {Object} FileLoadingProgress
 * @property {number} loaded The number of bytes loaded for this file.
 * @property {number} total The total number of bytes for this file.
 */

/**
 * @typedef {Record<string, FileLoadingProgress>} FilesLoadingMap
 * A mapping of file names to their loading progress. Each key is a file path and each value contains
 * the loaded and total bytes for that file.
 */

/**
 * @typedef {Object} TotalProgressInfo
 * @property {'progress_total'} status Aggregate progress across all files being loaded.
 * @property {string} name The model ID or directory path.
 * @property {number} progress A number between 0 and 100.
 * @property {number} loaded The number of bytes loaded.
 * @property {number} total The total number of bytes to be loaded.
 * @property {FilesLoadingMap} files A mapping of file names to their loading progress.
 */

/**
 * @typedef {Object} DoneProgressInfo
 * @property {'done'} status A file has finished loading.
 * @property {string} name The model ID or directory path.
 * @property {string} file The name of the file.
 */

/**
 * @typedef {Object} ReadyProgressInfo
 * @property {'ready'} status The requested pipeline is ready to use.
 * @property {string} task The loaded task.
 * @property {string} model The loaded model.
 */

/**
 * @typedef {InitiateProgressInfo | DownloadProgressInfo | ProgressStatusInfo | DoneProgressInfo | ReadyProgressInfo | TotalProgressInfo} ProgressInfo
 */

/**
 * A callback function that is called with progress information.
 * @callback ProgressCallback
 * @param {ProgressInfo} progressInfo
 * @returns {void}
 */

/**
 * Helper function to dispatch progress callbacks.
 *
 * @param {ProgressCallback | null | undefined} progress_callback The progress callback function to dispatch.
 * @param {ProgressInfo} data The data to pass to the progress callback function.
 * @returns {void}
 * @private
 */
export function dispatchCallback(progress_callback, data) {
    if (progress_callback) progress_callback(data);
}

/** @internal A file-progress listener with its own load scope. */
export class ScopedProgressCallback extends Callable {
    /** @param {ProgressCallback} callback */
    constructor(callback) {
        super();
        this.callback = callback;
        /** @type {Map<string, Promise<string|Uint8Array|null>>} */
        this.loads = new Map();
    }

    /** @param {ProgressInfo} info */
    _call(info) {
        this.callback(info);
    }
}

/**
 * A callable progress callback that wraps an original callback and emits
 * aggregate `progress_total` events. Because it extends `Callable`, instances
 * can be passed directly wherever a plain callback function is expected.
 *
 * Callers can check `callback instanceof DefaultProgressCallback` to avoid
 * double-wrapping when both `pipeline()` and `from_pretrained()` would
 * otherwise each add their own wrapper.
 */
export class DefaultProgressCallback extends ScopedProgressCallback {
    /**
     * @param {ProgressCallback} callback The original callback.
     * @param {FilesLoadingMap} [files_loading] Mutable map storing per-file progress. If omitted, buffer events until file sizes are known.
     */
    constructor(callback, files_loading = null) {
        super(callback);
        this.files_loading = files_loading;
        this.pending = [];
    }

    /** @param {FilesLoadingMap} files_loading Initial byte totals for this pipeline's files. */
    setFileTotals(files_loading) {
        this.files_loading = files_loading;
        for (const event of this.pending.splice(0)) this._call(event);
    }

    /**
     * @param {ProgressInfo} info
     */
    _call(info) {
        if (!this.files_loading) {
            this.pending.push(info);
            return;
        }
        if (info.status === 'progress') {
            this.files_loading[info.file] = {
                loaded: info.loaded,
                total: info.total,
            };

            const loaded = Object.values(this.files_loading).reduce((acc, curr) => acc + curr.loaded, 0);
            const total = Object.values(this.files_loading).reduce((acc, curr) => acc + curr.total, 0);
            const progress = total > 0 ? (loaded / total) * 100 : 0;

            this.callback({
                status: 'progress_total',
                name: info.name,
                progress,
                loaded,
                total,
                files: structuredClone(this.files_loading),
            });
        }
        this.callback(info);
    }
}

/**
 * Check if a value is an integer.
 * @param {*} x The value to check.
 * @returns {boolean} True if the value is a string, false otherwise.
 */
export function isIntegralNumber(x) {
    return Number.isInteger(x) || typeof x === 'bigint';
}

/**
 * Determine if a provided width or height is nullish.
 * @param {*} x The value to check.
 * @returns {boolean} True if the value is `null`, `undefined` or `-1`, false otherwise.
 */
export function isNullishDimension(x) {
    return x === null || x === undefined || x === -1;
}

/**
 * Calculates the dimensions of a nested array.
 *
 * @param {any[]} arr The nested array to calculate dimensions for.
 * @returns {number[]} An array containing the dimensions of the input array.
 */
export function calculateDimensions(arr) {
    const dimensions = [];
    let current = arr;
    while (Array.isArray(current)) {
        dimensions.push(current.length);
        current = current[0];
    }
    return dimensions;
}

/**
 * Efficiently merge arrays, creating a new copy.
 * Adapted from https://stackoverflow.com/a/6768642/13989043
 * @param  {any[]} arrs Arrays to merge.
 * @returns {any[]} The merged array.
 */
export function mergeArrays(...arrs) {
    return Array.prototype.concat.apply([], arrs);
}

/**
 * Compute the Cartesian product of given arrays
 * @param {...any[]} a Arrays to compute the product
 * @returns {any[]} Returns the computed Cartesian product as an array
 * @private
 */
export function product(...a) {
    // Cartesian product of items
    // Adapted from https://stackoverflow.com/a/43053803
    return a.reduce((a, b) => a.flatMap((d) => b.map((e) => [d, e])));
}

/**
 * Calculates the index offset for a given index and window size.
 * @param {number} i The index.
 * @param {number} w The window size.
 * @returns {number} The index offset.
 */
export function calculateReflectOffset(i, w) {
    return Math.abs(((i + w) % (2 * w)) - w);
}

/**
 *
 * @param {Object} o
 * @param {string[]} props
 * @returns {Object}
 */
export function pick(o, props) {
    return Object.assign(
        {},
        ...props.map((prop) => {
            if (o[prop] !== undefined) {
                return { [prop]: o[prop] };
            }
        }),
    );
}

/**
 * Count the occurrences of a value in an array or string.
 * This mimics the behavior of Python's `count` method.
 * @param {any[]|string} arr The array or string to search.
 * @param {any} value The value to count.
 */
export function count(arr, value) {
    let count = 0;
    for (const v of arr) {
        if (v === value) ++count;
    }
    return count;
}
