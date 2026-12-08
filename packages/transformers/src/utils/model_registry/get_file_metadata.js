/**
 * @file File metadata utilities for cache-aware operations
 */

import { AssetLoadingContext } from '../hub/AssetLoadingContext.js';
import { FileResponse } from '../hub/FileResponse.js';
import { handleError, isValidUrl } from '../hub/utils.js';
import { memoizePromise } from '../memoize_promise.js';

/**
 * @typedef {import('./ModelRegistry.js').RegistryLoadingOptions} RegistryLoadingOptions
 */

/** @param {string} path @param {AssetLoadingContext} context */
async function readMetadataHeaders(path, context, method = 'GET') {
    const headers = method === 'GET' ? { Range: 'bytes=0-0' } : {};
    const response = await context.read(path, { method, headers, cache: 'no-store' });
    // FileResponse gets its headers from stat; accessing its body would open a stream.
    // Stop fetch bodies even if Range was ignored, without waiting for another clone.
    if (!(response instanceof FileResponse)) void response.body?.cancel().catch(() => {});
    return { status: response.status, headers: response.headers };
}

/** @param {{status: number, headers: Headers}} response @param {boolean} fromCache */
function fileMetadata({ status, headers }, fromCache) {
    const range = status === 206 ? headers.get('content-range')?.match(/bytes \d+-\d+\/(\d+)/) : null;
    const size = status === 206 ? range?.[1] : headers.get('content-length');
    return {
        exists: true,
        size: size ? parseInt(size, 10) : undefined,
        contentType: headers.get('content-type') || undefined,
        fromCache,
    };
}

/**
 * Makes a Range request to get file metadata without downloading full content.
 *
 * We use a Range request (first byte only) instead of HEAD because:
 * 1. Ensures we get the uncompressed file size, which is critical for accurate progress tracking
 * 2. When compression is used, HEAD request content-length reflects compressed size
 * 3. But during actual download, fetch API decompresses transparently and reports uncompressed bytes
 * 4. This mismatch causes progress bar inconsistencies when tracking multiple files
 * 5. Range requests typically aren't compressed, and content-range header shows true uncompressed size
 *
 * @param {string} urlOrPath The URL/path of the file.
 * @param {AssetLoadingContext} context Captured resource-loading settings.
 * @returns {Promise<{status: number, headers: Headers}|null>} Remote status and headers, or null if not supported.
 * @private
 */
async function fetch_file_head(urlOrPath, context) {
    // Range requests only make sense for HTTP URLs
    if (!isValidUrl(urlOrPath, ['http:', 'https:'])) {
        return null;
    }

    return memoizePromise(context.key(urlOrPath, 'metadata'), async () => {
        const response = await readMetadataHeaders(urlOrPath, context);
        if ((response.status < 200 || response.status >= 300) && response.status !== 404 && response.status !== 416) {
            handleError(response.status, urlOrPath, true);
        }
        return response;
    });
}

/**
 * Gets file metadata (size, content-type, etc.) without downloading the full content.
 * Uses Range requests for remote files to be efficient.
 * Can also be used as a lightweight file existence check by checking the `.exists` property.
 *
 * @param {string} path_or_repo_id This can be either:
 * - a string, the *model id* of a model repo on huggingface.co.
 * - a path to a *directory* potentially containing the file.
 * @param {string} filename The name of the file to check.
 * @param {RegistryLoadingOptions} [options] Discovery options (no progress callbacks).
 * @returns {Promise<{exists: boolean, size?: number, contentType?: string, fromCache?: boolean}>} A Promise that resolves to file metadata. `exists: false` means the file was not found.
 * @throws {import('../hub/utils.js').ModelFileNotFoundError} If access to the file was denied (401/403), e.g. a gated or private repository without a valid token.
 * @throws {Error} On network or server failures.
 */
export function get_file_metadata(path_or_repo_id, filename, options = {}) {
    return get_file_metadata_with_context(path_or_repo_id, filename, new AssetLoadingContext(options));
}

/**
 * Like `get_file_metadata`, but reuses an existing loading context (and its cache).
 * @param {string} path_or_repo_id @param {string} filename @param {AssetLoadingContext} context
 * @private
 */
export async function get_file_metadata_with_context(path_or_repo_id, filename, context) {
    /** @type {import('../cache.js').CacheInterface | null} */
    const cache = await context.getCache();
    const resource = context.resolve(path_or_repo_id, filename, cache);
    const { localPath, remoteURL, validModelId } = resource;

    // Check cache first - if cached, we can get metadata from the cached response
    const cachedResponse = (await context.match(cache, resource.cacheKeys))?.response;
    if (cachedResponse !== undefined && typeof cachedResponse !== 'string') {
        return fileMetadata(cachedResponse, true);
    }

    // Check local file system
    if (context.settings.allowLocalModels) {
        const isURL = isValidUrl(localPath, ['http:', 'https:']);
        if (!isURL) {
            try {
                let response = await readMetadataHeaders(localPath, context);
                // An empty local file cannot satisfy a first-byte request.
                if (response.status === 416 && response.headers.get('content-range') === 'bytes */0') {
                    return { exists: true, size: 0, fromCache: false };
                }
                if (response.status === 416) {
                    // The local source answered the range request. If HEAD is
                    // unavailable, retain that source with an unknown size.
                    try {
                        response = await readMetadataHeaders(localPath, context, 'HEAD');
                    } catch {
                        return { exists: true, fromCache: false };
                    }
                    if (response.status !== 404 && (response.status < 200 || response.status >= 300)) {
                        return { exists: true, fromCache: false };
                    }
                }
                if (response.status !== 404) {
                    if (response.status !== 200 && response.status !== 206) {
                        const stale = await context.match(cache, resource.obsoleteCacheKeys);
                        if (stale) return { exists: true, fromCache: true };
                    }
                    return fileMetadata(response, false);
                }
            } catch (e) {
                // File doesn't exist locally, continue to remote check
            }
        }
    }

    // Check remote if allowed - use Range request for efficiency
    if (context.settings.allowRemoteModels && !context.options.local_files_only && validModelId) {
        // A Range request reads the metadata without downloading the file.
        // Transport failures propagate unless an older cached copy can be loaded offline.
        let rangeResponse;
        try {
            rangeResponse = await fetch_file_head(remoteURL, context);
        } catch (error) {
            // Match getModelFile's offline fallback, but don't mask a failure when no older copy exists.
            const stale = await context.match(cache, resource.obsoleteCacheKeys);
            if (!stale) throw error;
            return { exists: true, fromCache: true };
        }

        if (rangeResponse && rangeResponse.status >= 200 && rangeResponse.status < 300) {
            return fileMetadata(rangeResponse, false);
        }

        const stale = await context.match(cache, resource.obsoleteCacheKeys);
        if (stale) return { exists: true, fromCache: true };
    }

    // Old configs are also loadable for local paths that cannot be refreshed from the Hub.
    if (!validModelId || !context.settings.allowRemoteModels || context.options.local_files_only) {
        const stale = await context.match(cache, resource.obsoleteCacheKeys);
        if (stale) return { exists: true, fromCache: true };
    }
    return { exists: false, fromCache: false };
}
