import { apis, ENV_TOKEN_ORIGIN, resolveEnv } from '../../env.js';
import { getCacheForEnvironment, tryCache } from '../cache.js';
import { FileCache } from '../cache/FileCache.js';
import { CrossOriginStorage } from '../cache/CrossOriginStorageCache.js';
import { FileResponse } from './FileResponse.js';
import { credentialFingerprint } from './credential_fingerprint.js';
import { isValidHfModelId, isValidUrl, makePretrainedOptionsKey, pathJoin } from './utils.js';

// Only assets explicitly listed here receive new cache keys. Model weights and
// all other resources retain their existing keys. Versions affect storage, not
// source URLs or the contents of downloaded files.
const ASSET_CACHE_VERSIONS = new Map([['tokenizer_config.json', 1]]);

// Settings that cannot change which file a load returns. Every other setting
// splits loading keys, so a setting missing here costs a duplicate download
// rather than merging two different loads. `hfToken` is keyed separately as
// the token actually sent (none outside Node).
const KEY_IGNORED_SETTINGS = new Set(['version', 'backends', 'logLevel', 'useWasmCache', 'hfToken']);

const OBJECT_IDS = new WeakMap();
let nextObjectId = 0;

/** @param {object|null|undefined} object @private */
function objectId(object) {
    if (!object) return null;
    if (!OBJECT_IDS.has(object)) OBJECT_IDS.set(object, ++nextObjectId);
    return OBJECT_IDS.get(object);
}

/**
 * Add a version to cache identity without changing the download URL.
 * @private
 * @param {string} key
 * @param {number} version
 */
function versionedKey(key, version) {
    if (!version) return key;
    // Preserve relative URLs as well as existing query parameters and fragments.
    const hashIndex = key.indexOf('#');
    const url = hashIndex < 0 ? key : key.slice(0, hashIndex);
    const hash = hashIndex < 0 ? '' : key.slice(hashIndex);
    return `${url}${url.includes('?') ? '&' : '?'}__transformersjs_cache_version=${version}${hash}`;
}

/**
 * Internal resource-loading dependency. Shallow-copies the environment, with
 * any session overrides from `options.env` applied, at the loading boundary;
 * public pretrained options stay intact.
 * @private
 */
export class AssetLoadingContext {
    /** @param {import('../hub.js').PretrainedOptions} [options] */
    constructor(options = {}) {
        /** @type {import('../../env.js').TransformersEnvironment} */
        this.settings = resolveEnv(options.env);
        this.options = {
            revision: options.revision ?? 'main',
            cache_dir: options.cache_dir ?? null,
            local_files_only: options.local_files_only ?? false,
        };
        this.userAgent = apis.IS_NODE_ENV
            ? `transformers.js/${this.settings.version}; is_ci/${!!process.env?.TESTING_REMOTELY};`
            : null;
        // Authorization headers are never sent outside Node, since that would expose the token to the client.
        this.token = apis.IS_NODE_ENV ? this.settings.hfToken : null;
        this.tokenFingerprint = credentialFingerprint(this.token);
        this.tokenOrigin = apis.IS_NODE_ENV ? (ENV_TOKEN_ORIGIN.get(this.settings) ?? null) : null;
        /** @type {Promise<import('../cache.js').CacheInterface|null>|undefined} */
        this.cache = undefined;
    }

    getCache() {
        return (this.cache ??= getCacheForEnvironment(
            this.settings,
            this.options.cache_dir,
            this.options.local_files_only,
        ));
    }

    /** @param {URL|string} urlOrPath */
    getHeaders(urlOrPath) {
        const headers = new Headers();
        if (this.userAgent) headers.set('User-Agent', this.userAgent);
        if (this.token && this.isHubURL(urlOrPath)) {
            headers.set('Authorization', `Bearer ${this.token}`);
        }
        return headers;
    }

    /**
     * A custom Hub endpoint must match by origin, so the token isn't sent over a
     * downgraded protocol or to another port.
     * @param {URL|string} urlOrPath
     */
    isHubURL(urlOrPath) {
        try {
            const { protocol, origin } = new URL(urlOrPath);
            if (protocol !== 'https:' && protocol !== 'http:') return false;
            return origin === 'https://huggingface.co' || origin === 'https://hf.co' || origin === this.tokenOrigin;
        } catch {
            return false;
        }
    }

    /**
     * @param {URL|string} urlOrPath
     * @param {RequestInit} [init]
     * @returns {Promise<FileResponse|Response>}
     */
    async read(urlOrPath, init = {}) {
        if (this.settings.useFS && !isValidUrl(urlOrPath, ['http:', 'https:', 'blob:'])) {
            return new FileResponse(
                urlOrPath instanceof URL
                    ? urlOrPath.protocol === 'file:'
                        ? urlOrPath.pathname
                        : urlOrPath.toString()
                    : urlOrPath,
            );
        }
        const headers = this.getHeaders(urlOrPath);
        new Headers(init.headers).forEach((value, key) => headers.set(key, value));
        return this.settings.fetch(urlOrPath, { ...init, headers });
    }

    /**
     * @param {string} path_or_repo_id
     * @param {string} filename
     * @param {import('../cache.js').CacheInterface|null} [cache]
     */
    resolve(path_or_repo_id, filename, cache = null) {
        const { revision } = this.options;
        for (const [name, value] of Object.entries({ revision, filename })) {
            if (String(value).split(/[\\/]/).includes('..')) {
                throw new Error(`Invalid ${name} ${JSON.stringify(value)}: ".." path segments are not allowed.`);
            }
        }
        const requestURL = pathJoin(path_or_repo_id, filename);
        const validModelId = isValidHfModelId(path_or_repo_id);
        const localPath = validModelId ? pathJoin(this.settings.localModelPath, requestURL) : requestURL;
        const remoteURL = pathJoin(
            this.settings.remoteHost,
            this.settings.remotePathTemplate
                .replaceAll('{model}', path_or_repo_id)
                .replaceAll('{revision}', encodeURIComponent(revision)),
            filename,
        );
        const baseCacheKey =
            cache instanceof FileCache
                ? revision === 'main'
                    ? requestURL
                    : pathJoin(path_or_repo_id, revision, filename)
                : remoteURL;
        const version = ASSET_CACHE_VERSIONS.get(filename) ?? 0;
        const localCacheKey = versionedKey(localPath, version);
        const proposedCacheKey = versionedKey(baseCacheKey, version);
        const cacheKeys = [...new Set([localCacheKey, proposedCacheKey])];
        const obsoleteCacheKeys = [];
        for (let previous = 0; previous < version; ++previous) {
            obsoleteCacheKeys.push(versionedKey(localPath, previous), versionedKey(baseCacheKey, previous));
        }
        return {
            requestURL,
            localPath,
            remoteURL,
            validModelId,
            localCacheKey,
            proposedCacheKey,
            cacheKeys,
            obsoleteCacheKeys: [...new Set(obsoleteCacheKeys)],
        };
    }

    /**
     * Return the matching key too: a local cache hit must not be mistaken for a
     * remote-key hit when returning a filesystem path or removing an entry.
     * @param {import('../cache.js').CacheInterface|null} cache
     * @param {string[]} keys The resource's `cacheKeys`, or its `obsoleteCacheKeys` to find an outdated copy.
     */
    async match(cache, keys) {
        if (cache) {
            for (const key of keys) {
                const response = await tryCache(cache, key);
                if (response !== undefined) return { key, response };
            }
        }
        return undefined;
    }

    /**
     * Best-effort cleanup only after a replacement was successfully stored.
     * Custom caches need not implement deletion or enumerate their entries.
     * @param {import('../cache.js').CacheInterface} cache
     * @param {ReturnType<AssetLoadingContext['resolve']>} resource
     * @param {string} storedKey
     */
    async cleanup(cache, resource, storedKey) {
        if (!cache.delete || !resource.obsoleteCacheKeys.length || !(await tryCache(cache, storedKey))) return;
        for (const key of resource.obsoleteCacheKeys) {
            try {
                // Versioned FileCache keys alias one physical payload. Publication already replaced
                // that entry; there is no separate obsolete file to remove. Custom caches keep their aliases.
                if (cache instanceof FileCache && cache.isSameFile(key, storedKey)) continue;
                if (cache instanceof CrossOriginStorage) {
                    await cache._deleteObsolete(key, storedKey);
                } else {
                    await cache.delete(key);
                }
            } catch {
                // Cleanup must not turn a successful asset load into a failure.
            }
        }
    }

    /** @param {string} modelId @param {...unknown} parts */
    key(modelId, ...parts) {
        // Backend objects may be circular, so objects and functions (fetch,
        // customCache) are keyed by identity.
        const settings = Object.fromEntries(
            Object.entries(this.settings)
                .filter(([name]) => !KEY_IGNORED_SETTINGS.has(name))
                .map(([name, value]) => [
                    name,
                    (value !== null && typeof value === 'object') || typeof value === 'function'
                        ? objectId(value)
                        : value,
                ]),
        );
        return makePretrainedOptionsKey(
            modelId,
            this.options,
            settings,
            this.tokenFingerprint,
            this.tokenOrigin,
            ...parts,
        );
    }
}
