/**
 * @file Utility functions to interact with the Hugging Face Hub (https://huggingface.co/models)
 *
 * @module utils/hub
 */

import { apis } from '../env.js';
import { DefaultProgressCallback, dispatchCallback } from './core.js';
import { FileResponse } from './hub/FileResponse.js';
import { AssetLoadingContext } from './hub/AssetLoadingContext.js';
import { handleError, isValidUrl, ModelFileNotFoundError, readResponse, toAbsoluteURL } from './hub/utils.js';
import { get_file_metadata_with_context } from './model_registry/get_file_metadata.js';
import { logger } from './logger.js';

export { MAX_EXTERNAL_DATA_CHUNKS } from './hub/constants.js';

/**
 * @typedef {boolean|number} ExternalData
 * Specifies whether to load the model using the external data format.
 * - `false`: Do not use external data format
 * - `true`: Use external data format with 1 chunk
 * - `number`: Use external data format with the specified number of chunks
 */

/**
 * @typedef {Object} PretrainedOptions Options for loading a pretrained model.
 * @property {import('./core.js').ProgressCallback} [progress_callback=null] If specified, this function is called during model construction with progress updates.
 * @property {import('../configs.js').PretrainedConfig} [config=null] Configuration to use for the model instead of an automatically loaded configuration. Configuration can be automatically loaded when:
 * - The model is provided by the library and loaded with the *model ID* string of a pretrained model.
 * - The model is loaded by supplying a local directory as `pretrained_model_name_or_path` and a configuration JSON file named *config.json* is found in the directory.
 * @property {Partial<import('../env.js').TransformersEnvironmentSession>} [env={}] Session-scopable environment overrides.
 * @property {string} [cache_dir=null] Path to a directory where downloaded model files should be cached if the standard cache should not be used.
 * @property {boolean} [local_files_only=false] Whether to only look at local files (e.g., not try downloading the model).
 * @property {string} [revision='main'] The model revision to use. This can be a branch name, tag name, or commit ID.
 * Because the Hub uses Git-based storage, `revision` can be any identifier accepted by Git. Ignored for local requests.
 */

/**
 * @typedef {Object} ModelSpecificPretrainedOptions Options for loading a pretrained model.
 * @property {string} [subfolder='onnx'] In case the relevant files are located inside a subfolder of the model repo on huggingface.co,
 * you can specify the folder name here.
 * @property {string} [model_file_name=null] Override the base ONNX model file name, excluding dtype and `.onnx` suffixes. This is most useful for single-session models.
 * @property {import("./devices.js").DeviceType|Record<string, import("./devices.js").DeviceType>} [device=null] The device to run the model on. If not specified, the device will be chosen from the environment settings.
 * @property {import("./dtypes.js").DataType|Record<string, import("./dtypes.js").DataType>} [dtype=null] The data type to use for the model. If not specified, the data type will be chosen from the environment settings.
 * @property {ExternalData|Record<string, ExternalData>} [use_external_data_format=null] Whether to load external data files. `null` uses the model configuration; `false` disables external data; `true` uses one chunk; a number selects the chunk count.
 * @property {import('onnxruntime-common').InferenceSession.SessionOptions} [session_options={}] User-specified ONNX Runtime session options. Suitable defaults are filled in when omitted.
 */

/**
 * @typedef {PretrainedOptions & ModelSpecificPretrainedOptions} PretrainedModelOptions Options for loading a pretrained model.
 */

/**
 * Helper function to get a file, using either the Fetch API or FileSystem API.
 *
 * @param {URL|string} urlOrPath The URL/path of the file to get.
 * @param {PretrainedOptions} [options] Loading options. Only `options.env` affects how the file is fetched.
 * @returns {Promise<FileResponse|Response>} A promise that resolves to a FileResponse object (if the file is retrieved using the FileSystem API), or a Response object (if the file is retrieved using the Fetch API).
 */
export async function getFile(urlOrPath, options = {}) {
    return new AssetLoadingContext(options).read(urlOrPath);
}

/**
 * Stores a resource in the cache.
 *
 * @param {string} path_or_repo_id The path or repo ID of the model.
 * @param {string} filename The name of the file to cache.
 * @param {import('./cache.js').CacheInterface} cache The cache instance to store in.
 * @param {string} cacheKey The cache key to use.
 * @param {Response|import('./hub/FileResponse.js').FileResponse} response The response to cache.
 * @param {Uint8Array} [result] The result buffer if already read.
 * @param {PretrainedOptions} [options] Options containing progress callback and context for progress updates.
 * @returns {Promise<void>}
 */
async function storeCachedResource(path_or_repo_id, filename, cache, cacheKey, response, result, options = {}) {
    // Check again whether request is in cache. If not, we add the response to the cache
    if ((await cache.match(cacheKey)) !== undefined) {
        return;
    }

    if (
        typeof Cache !== 'undefined' &&
        cache instanceof Cache &&
        !isValidUrl(toAbsoluteURL(cacheKey, { allowUnresolved: true }), ['http:', 'https:'])
    ) {
        // The browser Cache API only supports http(s) URLs as keys, so do not attempt to cache
        // responses for other schemes (e.g., files bundled within a browser extension). Relative
        // keys are resolved against the page URL first, since a relative key on an extension page
        // still resolves to a chrome-extension:// request.
        return;
    }

    if (!result) {
        // We haven't yet read the response body, so we need to do so now.
        // Ensure progress updates include consistent metadata.
        const wrapped_progress = options.progress_callback
            ? (data) =>
                  dispatchCallback(options.progress_callback, {
                      status: 'progress',
                      name: path_or_repo_id,
                      file: filename,
                      ...data,
                  })
            : undefined;
        await cache.put(cacheKey, /** @type {Response} */ (response), wrapped_progress);
    } else if (typeof response !== 'string') {
        // NOTE: We use `new Response(buffer, ...)` instead of `response.clone()` to handle LFS files
        // Explicitly set content-length from the buffer size, since the browser Cache API may strip it.
        const headers = new Headers(response.headers);
        headers.set('content-length', result.byteLength.toString());
        await cache
            .put(
                cacheKey,
                new Response(/** @type {any} */ (result), {
                    headers,
                }),
            )
            .catch((err) => {
                // Do not crash if unable to add to cache (e.g., QuotaExceededError).
                // Rather, log a warning and proceed with execution.
                logger.warn(`Unable to add response to browser cache: ${err}.`);
            });
    }
}

/**
 * Loads a resource file from local or remote sources.
 *
 * @param {string} path_or_repo_id This can be either:
 * - a string, the *model id* of a model repo on huggingface.co.
 * - a path to a *directory* potentially containing the file.
 * @param {string} filename The name of the file to locate.
 * @param {boolean} fatal Whether to throw an error if the file is not found.
 * @param {PretrainedOptions} options An object containing optional parameters.
 * @param {boolean} return_path Whether to return the path of the file instead of the file content.
 * @param {import('./cache.js').CacheInterface | null} cache The cache instance to use.
 * @param {AssetLoadingContext} context Captured resource-loading settings.
 * @param {boolean} [writeCache=true] Store downloaded files when loading, but not when inspecting registry manifests.
 *
 * @throws Will throw an error if the file is not found and `fatal` is true.
 * @returns {Promise<string|Uint8Array|null>} A Promise that resolves with the file content as a Uint8Array if `return_path` is false, or the file path as a string if `return_path` is true.
 */
async function loadResourceFile(
    path_or_repo_id,
    filename,
    fatal,
    options,
    return_path,
    cache,
    context,
    writeCache = true,
) {
    const resource = context.resolve(path_or_repo_id, filename, cache);
    const { requestURL, localPath, remoteURL, localCacheKey, proposedCacheKey, validModelId } = resource;

    /** @type {string} */
    let cacheKey;

    // Whether to cache the final response in the end.
    let toCacheResponse = false;

    // Whether an outdated cached copy was served because the replacement could not be fetched.
    let servedStale = false;

    // An outdated cached copy found before downloading; only then is there anything to clean up after storing.
    /** @type {Awaited<ReturnType<AssetLoadingContext['match']>>} */
    let stale;

    /** @type {Response|import('./hub/FileResponse.js').FileResponse|undefined|string} */
    let response;

    // Check cache
    const cached = await context.match(cache, resource.cacheKeys);
    response = cached?.response;

    const cacheHit = response !== undefined;
    if (cacheHit) {
        cacheKey = cached.key;
    } else {
        // Caching not available, or file is not cached, so we perform the request
        // Bypass the HTTP cache only when replacing an older cached asset.
        stale = await context.match(cache, resource.obsoleteCacheKeys);
        /** @type {RequestInit|undefined} */
        const requestInit = stale ? { cache: 'reload' } : undefined;

        if (context.settings.allowLocalModels) {
            // Accessing local models is enabled, so we try to get the file locally.
            // If request is a valid HTTP URL, we skip the local file check. Otherwise, we try to get the file locally.
            const isURL = isValidUrl(requestURL, ['http:', 'https:']);
            if (!isURL) {
                try {
                    response = await context.read(localPath, requestInit);
                    cacheKey = localCacheKey;
                } catch (e) {
                    // Something went wrong while trying to get the file locally.
                    // NOTE: error handling is done in the next step (since `response` will be undefined)
                    logger.warn(`Unable to load from local path "${localPath}": "${e}"`);
                }
                // A local miss must still try the Hub when available, even in browsers.
                if (
                    stale &&
                    typeof response !== 'string' &&
                    response?.status !== 200 &&
                    (!validModelId ||
                        !context.settings.allowRemoteModels ||
                        context.options.local_files_only ||
                        (response !== undefined && response.status !== 404))
                ) {
                    logger.warn(`Unable to refresh "${localPath}", using the previously cached copy.`);
                    response = stale.response;
                    cacheKey = stale.key;
                    servedStale = true;
                }
            } else if (context.options.local_files_only) {
                throw new Error(`\`local_files_only=true\`, but attempted to load a remote file from: ${requestURL}.`);
            } else if (!context.settings.allowRemoteModels) {
                throw new Error(
                    `\`env.allowRemoteModels=false\`, but attempted to load a remote file from: ${requestURL}.`,
                );
            }
        }

        if (response === undefined || (typeof response !== 'string' && response.status === 404)) {
            // File not found locally. This means either:
            // - The user has disabled local file access (`env.allowLocalModels=false`)
            // - the path is a valid HTTP url (`response === undefined`)
            // - the path is not a valid HTTP url and the file is not present on the file system or local server (`response.status === 404`)

            // NOTE: With remote access disabled, an outdated cached copy (if any) was already served above.
            if (context.options.local_files_only || !context.settings.allowRemoteModels) {
                // User requested local files only, but the file is not found locally.
                if (fatal) {
                    throw new ModelFileNotFoundError(
                        `\`local_files_only=true\` or \`env.allowRemoteModels=false\` and file was not found locally at "${localPath}".`,
                    );
                } else {
                    // File not found, but this file is optional.
                    // TODO in future, cache the response?
                    return null;
                }
            }

            if (!validModelId) {
                // Before making any requests to the remote server, we check if the model ID is valid.
                // This prevents unnecessary network requests for invalid model IDs.
                throw new ModelFileNotFoundError(
                    `Local file missing at "${localPath}" and download aborted due to invalid model ID "${path_or_repo_id}".`,
                );
            }

            // File not found locally, so we try to download it from the remote server
            /** @type {Response|import('./hub/FileResponse.js').FileResponse|undefined} */
            let remoteResponse;
            try {
                remoteResponse = await context.read(remoteURL, requestInit);
            } catch (e) {
                if (!stale) throw e;
                logger.warn(`Unable to refresh "${remoteURL}", using the previously cached copy: "${e}"`);
            }

            if (remoteResponse && remoteResponse.status !== 200 && stale) {
                logger.warn(
                    `Unable to refresh "${remoteURL}" (HTTP ${remoteResponse.status}), using the previously cached copy.`,
                );
                remoteResponse = undefined;
            }
            if (remoteResponse) {
                response = remoteResponse;
                if (response.status !== 200) {
                    return handleError(response.status, remoteURL, fatal);
                }

                // Success! We use the proposed cache key from earlier
                cacheKey = proposedCacheKey;
            } else {
                // Offline: an outdated copy is better than failing to load at all.
                // It stays cached under its old key, so the next online load replaces it.
                response = stale.response;
                cacheKey = stale.key;
                servedStale = true;
            }
        }

        // Only cache the response if:
        toCacheResponse =
            writeCache &&
            cache && // 1. A caching system is available
            typeof Response !== 'undefined' && // 2. `Response` is defined (i.e., we are in a browser-like environment)
            response instanceof Response && // 3. result is a `Response` object (i.e., not a `FileResponse`)
            response.status === 200 && // 4. request was successful (status code 200)
            !servedStale; // 5. response is not an outdated copy that is already cached
    }

    // Start downloading
    dispatchCallback(options.progress_callback, {
        status: 'download',
        name: path_or_repo_id,
        file: filename,
    });

    let result;
    if (apis.IS_NODE_ENV && return_path) {
        // In Node.js with return_path, we skip the buffer read (ONNX runtime
        // loads from disk directly). A completion progress event is emitted
        // after the caching block below to ensure progress_total reaches 100%.
    } else {
        /** @type {Uint8Array} */
        let buffer;

        if (typeof response !== 'string') {
            if (!options.progress_callback) {
                // If no progress callback is specified, we can use the `.arrayBuffer()`
                // method to read the response.
                buffer = new Uint8Array(await response.arrayBuffer());
            } else if (
                cacheHit && // The item is being read from the cache
                typeof navigator !== 'undefined' &&
                /firefox/i.test(navigator.userAgent) // We are in Firefox
            ) {
                // Due to bug in Firefox, we cannot display progress when loading from cache.
                // Fortunately, since this should be instantaneous, this should not impact users too much.
                buffer = new Uint8Array(await response.arrayBuffer());

                // For completeness, we still fire the final progress callback
                dispatchCallback(options.progress_callback, {
                    status: 'progress',
                    name: path_or_repo_id,
                    file: filename,
                    progress: 100,
                    loaded: buffer.length,
                    total: buffer.length,
                });
            } else {
                // Get expected file size from response headers or metadata
                // This helps with progress tracking when content-length is missing
                let expectedSize;
                const contentLength = response.headers.get('content-length');
                if (contentLength) {
                    expectedSize = parseInt(contentLength, 10);
                } else {
                    // Try to get size from metadata (useful when content-length is missing during download)
                    try {
                        const metadata = await get_file_metadata_with_context(path_or_repo_id, filename, context);
                        if (metadata.size) {
                            expectedSize = metadata.size;
                        }
                    } catch (e) {
                        // Ignore metadata fetch errors
                    }
                }

                buffer = await readResponse(
                    response,
                    (data) => {
                        dispatchCallback(options.progress_callback, {
                            status: 'progress',
                            name: path_or_repo_id,
                            file: filename,
                            ...data,
                        });
                    },
                    expectedSize,
                );
            }
        }
        result = buffer;
    }

    if (
        // Only cache web responses
        // i.e., do not cache FileResponses (prevents duplication)
        toCacheResponse &&
        cacheKey &&
        typeof response !== 'string'
    ) {
        await storeCachedResource(path_or_repo_id, filename, cache, cacheKey, response, result, options);
        if (stale) await context.cleanup(cache, resource, cacheKey);
    }

    // In Node.js with return_path, the buffer read is skipped so no progress
    // events are emitted during loading. Emit a final completion event so
    // that aggregate progress_total tracking reaches 100%. This is placed
    // after storeCachedResource so it doesn't conflict with caching progress.
    if (apis.IS_NODE_ENV && return_path && options.progress_callback && typeof response !== 'string') {
        const size = parseInt(response.headers.get('content-length'), 10) || 0;
        dispatchCallback(options.progress_callback, {
            status: 'progress',
            name: path_or_repo_id,
            file: filename,
            progress: 100,
            loaded: size,
            total: size,
        });
    }

    dispatchCallback(options.progress_callback, {
        status: 'done',
        name: path_or_repo_id,
        file: filename,
    });

    if (result) {
        if (!apis.IS_NODE_ENV && return_path) {
            throw new Error('Cannot return path in a browser environment.');
        }
        return result;
    }
    if (response instanceof FileResponse) {
        return response.filePath;
    }

    // Otherwise, return the cached response (most likely a `FileResponse`).
    // NOTE: A custom cache may return a Response, or a string (file path)
    const cachedResponse = await cache?.match(cacheKey);
    if (cachedResponse instanceof FileResponse) {
        return cachedResponse.filePath;
    } else if (cachedResponse instanceof Response) {
        return new Uint8Array(await cachedResponse.arrayBuffer());
    } else if (typeof cachedResponse === 'string') {
        return cachedResponse;
    }

    throw new Error('Unable to get model file path or buffer.');
}

/** @type {Map<string, Promise<string|Uint8Array|null>>} Pending file loads keyed by resource identity. */
const INFLIGHT_LOADS = new Map();
// Plain file-progress listeners must not join a request that dispatches only to another listener.
const LISTENER_LOADS = new WeakMap();

/** Read a JSON manifest for registry discovery without writing cache entries or dispatching download events.
 * @internal
 */
export async function readRegistryJSON(modelId, filename, options, optional = false) {
    const context = new AssetLoadingContext(options);
    try {
        const bytes = await loadResourceFile(
            modelId,
            filename,
            true,
            {},
            false,
            await context.getCache(),
            context,
            false,
        );
        return JSON.parse(new TextDecoder().decode(/** @type {Uint8Array} */ (bytes)));
    } catch (err) {
        if (optional && err instanceof ModelFileNotFoundError && (err.status === null || err.status === 404))
            return null;
        throw err;
    }
}

/**
 * Retrieves a file from either a remote URL using the Fetch API or from the local file system using the FileSystem API.
 * If the filesystem is available and `env.useCache = true`, the file will be downloaded and cached.
 *
 * @param {string} path_or_repo_id This can be either:
 * - a string, the *model id* of a model repo on huggingface.co.
 * - a path to a *directory* potentially containing the file.
 * @param {string} filename The name of the file to locate in `path_or_repo`.
 * @param {boolean} [fatal=true] Whether to throw an error if the file is not found.
 * @param {PretrainedOptions} [options] An object containing optional parameters.
 * @param {boolean} [return_path=false] Whether to return the path of the file instead of the file content.
 *
 * @throws Will throw an error if the file is not found and `fatal` is true.
 * @returns {Promise<string|Uint8Array>} A Promise that resolves with the file content as a Uint8Array if `return_path` is false, or the file path as a string if `return_path` is true.
 */
export async function getModelFile(path_or_repo_id, filename, fatal = true, options = {}, return_path = false) {
    const context = new AssetLoadingContext(options);
    if (!context.settings.allowLocalModels) {
        // User has disabled local models, so we just make sure other settings are correct.

        if (context.options.local_files_only) {
            throw Error(
                'Invalid configuration detected: local models are disabled (`env.allowLocalModels=false`) but you have requested to only use local models (`local_files_only=true`).',
            );
        } else if (!context.settings.allowRemoteModels) {
            throw Error(
                'Invalid configuration detected: both local and remote models are disabled. Fix by setting `env.allowLocalModels` or `env.allowRemoteModels` to `true`.',
            );
        }
    }

    // Deduplicate loads of the same file. When an aggregate progress callback
    // is active, scope dedup to its `loads` map so concurrent and sequential
    // sibling calls within one pipeline() share a single download (and a
    // single `initiate` event). Other callers share only in-flight loads
    // with the same listener (or no listener), clearing entries on settle.
    const key = context.key(path_or_repo_id, filename, fatal, return_path);
    const { progress_callback } = options;
    const aggregate = progress_callback instanceof DefaultProgressCallback;
    let loads = INFLIGHT_LOADS;
    if (aggregate) {
        loads = progress_callback.loads;
    } else if (progress_callback) {
        loads = LISTENER_LOADS.get(progress_callback);
        if (!loads) {
            loads = new Map();
            LISTENER_LOADS.set(progress_callback, loads);
        }
    }
    let pending = loads.get(key);
    if (!pending) {
        dispatchCallback(progress_callback, {
            status: 'initiate',
            name: path_or_repo_id,
            file: filename,
        });
        pending = context
            .getCache()
            .then((cache) => loadResourceFile(path_or_repo_id, filename, fatal, options, return_path, cache, context));
        if (!aggregate) {
            pending = pending.finally(() => loads.delete(key));
        }
        loads.set(key, pending);
    }
    return await pending;
}

/**
 * Fetches a text file from a given path and file name.
 *
 * @param {string} modelPath The path to the directory containing the file.
 * @param {string} fileName The name of the file to fetch.
 * @param {boolean} [fatal=true] Whether to throw an error if the file is not found.
 * @param {PretrainedOptions} [options] An object containing optional parameters.
 * @returns {Promise<string|null>} The text content of the file.
 * @throws Will throw an error if the file is not found and `fatal` is true.
 */
export async function getModelText(modelPath, fileName, fatal = true, options = {}) {
    const buffer = await getModelFile(modelPath, fileName, fatal, options, false);
    if (buffer === null) {
        return null;
    }

    const decoder = new TextDecoder('utf-8');
    return decoder.decode(/** @type {Uint8Array} */ (buffer));
}

/**
 * Fetches a JSON file from a given path and file name.
 *
 * @param {string} modelPath The path to the directory containing the file.
 * @param {string} fileName The name of the file to fetch.
 * @param {boolean} [fatal=true] Whether to throw an error if the file is not found.
 * @param {PretrainedOptions} [options] An object containing optional parameters.
 * @returns {Promise<Object>} The JSON data parsed into a JavaScript object.
 * @throws Will throw an error if the file is not found and `fatal` is true.
 */
export async function getModelJSON(modelPath, fileName, fatal = true, options = {}) {
    const text = await getModelText(modelPath, fileName, fatal, options);
    if (text === null) {
        // Return empty object
        return {};
    }

    return JSON.parse(text);
}
