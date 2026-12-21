/// <reference path="./cross-origin-storage.d.ts" />

import { env } from '../../env.js';

const HASH_ALGORITHM = 'SHA-256';

/**
 * Name of the Cache API bucket used to persist the url→hash mapping.
 */
const HASH_CACHE_NAME = 'experimental_transformers-hash-cache';

/**
 * Builds the hash descriptor object expected by the cross-origin storage API.
 *
 * @param {string} value Hex-encoded SHA-256 hash.
 * @returns {{ algorithm: string, value: string }}
 */
const makeHashDescriptor = (value) => ({ algorithm: HASH_ALGORITHM, value });

/**
 * How long a lookup of a repo's file listing may take. Only a first visit, with no stored listing, waits for it.
 */
const LISTING_TIMEOUT_MS = 4000;

/** A Git object ID: a commit hash or a blob ID. */
const GIT_ID_PATTERN = /^[0-9a-f]{40}$/i;
const SHA256_PATTERN = /^[0-9a-f]{64}$/i;

/**
 * @typedef {Object} RepoListing
 * @property {Record<string, string>} hashes The SHA-256 of each file in Git LFS, by path.
 * @property {Record<string, string>} blobs The Git blob ID of each other file, by path.
 */

/**
 * @typedef {Object} HubFile
 * @property {string} listing URL of the revision's file listing, which is also its key in `HASH_CACHE_NAME`.
 * @property {boolean} pinned Whether the revision is a commit hash, whose listing never changes.
 * @property {string} path The file's path in the repo.
 * @property {(blobId: string) => string} blobKey Returns the `HASH_CACHE_NAME` key for the hash of a Git blob.
 */

/**
 * Parses a Hugging Face file URL (`<origin>/<repo>/resolve/<revision>/<path>`).
 *
 * @param {string} url
 * @returns {HubFile|null} The file, or `null` for any other URL.
 */
const parseHubFile = (url) => {
    try {
        const { origin, pathname } = new URL(url);
        const match = pathname.match(/^\/((?:[^/]+\/)?[^/]+)\/resolve\/([^/]+)\/(.+)$/);
        if (!match) {
            return null;
        }
        const [, repo, revision, path] = match;
        return {
            listing: `${origin}/api/models/${repo}/revision/${revision}?blobs=true`,
            pinned: GIT_ID_PATTERN.test(decodeURIComponent(revision)),
            path: path.split('/').map(decodeURIComponent).join('/'),
            blobKey: (blobId) => `${origin}/git-blobs/${blobId}`,
        };
    } catch {
        return null;
    }
};

/**
 * Returns `value` if it is a well-formed {@link RepoListing}, else `null`.
 *
 * @param {any} value
 * @returns {RepoListing|null}
 */
const validateListing = (value) => {
    const { hashes, blobs } = value ?? {};
    for (const [map, pattern] of [
        [hashes, SHA256_PATTERN],
        [blobs, GIT_ID_PATTERN],
    ]) {
        if (!map || typeof map !== 'object' || !Object.values(map).every((id) => pattern.test(id))) {
            return null;
        }
    }
    return { hashes, blobs };
};

/**
 * Returns `map[key]` if `map` has that own property, else `undefined`.
 *
 * @param {Record<string, string>} map
 * @param {string} key
 * @returns {string|undefined}
 */
const getOwn = (map, key) => (Object.hasOwn(map, key) ? map[key] : undefined);

/**
 * A cache implementation backed by the experimental `navigator.crossOriginStorage` API,
 * which allows sharing cached files (identified by content hash) across origins.
 *
 * Implements {@link import('../cache.js').CacheInterface}.
 *
 * @see https://github.com/explainers-by-googlers/cross-origin-storage
 */
export class CrossOriginStorage {
    /**
     * Per listing URL: the listing an earlier visit stored, and this page's lookup. Shared by all
     * instances. Only a failed lookup can be retried, once per distinct fetch implementation.
     * @type {Map<string, { stored: Promise<RepoListing|null>, current: Promise<RepoListing|null>, attempted: WeakSet<Function>, failed: boolean }>}
     */
    static #listings = new Map();

    /** @type {Promise<Cache> | null} */
    #hashCache = null;

    /**
     * @param {Object} [options]
     * @param {(input: string | URL, init?: any) => Promise<any>} [options.fetch] Fetch implementation used for file listing lookups. Defaults to `env.fetch`.
     * @param {boolean} [options.allowRemote=true] Whether file listings may be looked up on the Hub. When `false`
     * (`local_files_only` or `env.allowRemoteModels=false`), only stored listings are used.
     */
    constructor(options = {}) {
        this.fetch = options.fetch ?? env.fetch;
        this.allowRemote = options.allowRemote ?? true;
    }

    /**
     * Returns (and lazily opens) the hash cache, reusing the same promise across concurrent callers.
     * @returns {Promise<Cache>}
     */
    _getHashCache = () => {
        this.#hashCache ??= caches.open(HASH_CACHE_NAME);
        return this.#hashCache;
    };

    /**
     * Returns whether the `navigator.crossOriginStorage` API is available in the current environment.
     * Checks for `getFileHandle()` itself, so that an implementation exposing
     * `navigator.crossOriginStorage` without the method falls back to the next cache.
     * @returns {boolean}
     */
    static isAvailable = () =>
        typeof navigator !== 'undefined' && typeof navigator.crossOriginStorage?.getFileHandle === 'function';

    /**
     * Looks up a cached response for the given URL by resolving its SHA-256 hash and requesting
     * the corresponding file handle from cross-origin storage.
     *
     * Implements `CacheInterface.match`.
     *
     * @param {string} request The URL of the resource to look up.
     * @returns {Promise<Response|undefined>} The cached `Response`, or `undefined` if not found.
     */
    match = async (request) => {
        const { hash, key, blobId } = await this._resolveFile(request);
        try {
            let hashValue = hash;
            if (!hashValue) {
                if (!blobId || !key) {
                    return undefined;
                }
                // Earlier versions stored the hash under the URL, which may now name a different blob.
                const hashCache = await this._getHashCache();
                const legacy = await hashCache.match(request);
                hashValue = await legacy?.text();
                if (!hashValue || !SHA256_PATTERN.test(hashValue)) {
                    return undefined;
                }
            }
            const handle = await navigator.crossOriginStorage.getFileHandle(makeHashDescriptor(hashValue));
            const blob = await handle.getFile();
            if (!hash) {
                if ((await this._getGitBlobId(blob)) !== blobId.toLowerCase()) {
                    return undefined;
                }
                try {
                    const hashCache = await this._getHashCache();
                    await hashCache.put(key, new Response(hashValue));
                    // Retire the URL only after promotion so delete() cannot resurrect the entry.
                    await hashCache.delete(request);
                } catch {
                    // The verified bytes are usable even if the metadata could not be updated.
                }
            }
            return new Response(blob, {
                headers: {
                    'Content-Length': String(blob.size),
                },
            });
        } catch {
            return undefined;
        }
    };

    /**
     * Stores a response in cross-origin storage, keyed by its SHA-256 hash.
     *
     * For files in Git LFS, the hash comes from the repo's file listing, without reading the
     * response body a second time. `put` waits for this page's lookup of the listing, so that a
     * file downloaded after a change on its branch is not stored under the hash it had before.
     *
     * For other resources the hash is unknown upfront.  In that case the body is consumed
     * in the background: the stream is read to compute the content hash, the file is written
     * into cross-origin storage, and the computed hash is persisted to `HASH_CACHE_NAME`
     * so that future `match` calls can resolve the file without a network round-trip.
     * Without a key that stays valid for those contents (see `_resolveFile`), nothing is stored.
     *
     * Implements `CacheInterface.put`.
     *
     * @param {string} request The URL of the resource.
     * @param {Response} response The response whose body will be written to the cache.
     * @returns {Promise<void>}
     */
    put = async (request, response) => {
        const { hash: hashValue, key, blobId } = await this._resolveFile(request, true);

        if (hashValue) {
            // Fast path: hash already known. Consume the body and store directly.
            const blob = await response.blob();
            await this._storeBlobInCOS(blob, hashValue);
        } else if (key) {
            // Slow path: hash unknown. Process in the background so put() returns promptly.
            // The caller already holds a reference to the original response; we receive it
            // here only to buffer and hash its body.
            this._processAndStore(key, response.body, blobId);
        }
    };

    /**
     * Writes a blob into cross-origin storage using the given pre-computed hex hash string.
     *
     * @param {Blob} blob
     * @param {string} hashHex Hex-encoded SHA-256 hash of `blob`.
     * @returns {Promise<void>}
     */
    _storeBlobInCOS = async (blob, hashHex) => {
        const handle = await navigator.crossOriginStorage.getFileHandle(makeHashDescriptor(hashHex), {
            create: true,
            origins: '*',
        });
        const writableStream = await handle.createWritable();
        await writableStream.write(blob);
        await writableStream.close();
    };

    /**
     * Background task for non-LFS resources: consumes `stream`, computes the SHA-256 hash
     * of the resulting blob, stores it in cross-origin storage, and persists the computed
     * hash to `HASH_CACHE_NAME` keyed by `request` so future `match` calls can resolve the
     * file without a network round-trip.
     *
     * Called fire-and-forget from `put` — errors are swallowed so failures never surface to
     * the caller.
     *
     * If `blobId` is given, nothing is stored unless the downloaded bytes have that Git blob ID: a
     * branch can move between the listing lookup and the download, and a hash must never be filed
     * under the blob ID of different contents.
     *
     * @param {string} request The hash-cache key from `_resolveFile`.
     * @param {ReadableStream} stream The response body stream to consume.
     * @param {string} [blobId] The Git blob ID the listing gives for the file.
     * @returns {Promise<void>}
     */
    _processAndStore = async (request, stream, blobId) => {
        try {
            const chunks = [];
            for await (const chunk of stream) {
                chunks.push(chunk);
            }
            const blob = new Blob(chunks);
            if (blobId && (await this._getGitBlobId(blob)) !== blobId.toLowerCase()) {
                return;
            }
            const hashHex = await this._getBlobHash(blob);

            await this._storeBlobInCOS(blob, hashHex);

            // Persist the computed hash so future match() calls resolve without the network.
            try {
                const hashCache = await this._getHashCache();
                await hashCache.put(request, new Response(hashHex));
            } catch {
                // Cache API unavailable (e.g. non-secure context): COS entry still written.
            }
        } catch {
            // Non-fatal: background store failure must not affect the caller.
        }
    };

    /**
     * Deletes the cache entry for the given request.
     *
     * Removes the computed hash entry from `HASH_CACHE_NAME`, which permanently prevents `match`
     * from resolving that file. Cross-origin storage itself does not expose a delete API, and the
     * hash of a file in Git LFS comes from its repo's file listing: for such files nothing is
     * deleted, and `delete` resolves to `false`.
     *
     * Implements `CacheInterface.delete`.
     *
     * @param {string} request
     * @returns {Promise<boolean>} Resolves to `true` if the hash entry was deleted, `false` otherwise.
     */
    delete = async (request) => {
        try {
            const { hash, key } = await this._resolveFile(request);
            if (!hash || !key) {
                return false;
            }
            const hashCache = await this._getHashCache();
            return await hashCache.delete(key);
        } catch {
            return false;
        }
    };

    /**
     * Remove only a distinct mapping. Versioned URLs can share the same Git blob key.
     * Use the listing seen by match(), without starting a lookup for an obsolete URL.
     * @param {string} request
     * @param {string} storedRequest
     */
    _deleteObsolete = async (request, storedRequest) => {
        /** @param {string} url */
        const mappingKey = async (url) => {
            const file = parseHubFile(url);
            if (!file) return url;

            const entry = CrossOriginStorage.#listings.get(file.listing);
            const listing = (await entry?.stored) ??
                (this.allowRemote && entry ? await entry.current : await this._readListing(file.listing));
            if (!listing || getOwn(listing.hashes, file.path)) return null;
            const blobId = getOwn(listing.blobs, file.path);
            return blobId ? file.blobKey(blobId) : null;
        };
        const [key, storedKey] = await Promise.all([mappingKey(request), mappingKey(storedRequest)]);
        if (key && storedKey && key !== storedKey) {
            const hashCache = await this._getHashCache();
            await hashCache.delete(key);
        }
    };

    /**
     * Resolves the SHA-256 hash for a given URL.
     *
     * For a Hugging Face file URL, the hash of a file in Git LFS comes from the file listing of
     * its repo revision (see `_getListing`). A file in Git has no hash in the listing: its hash is
     * computed when it is first downloaded, and persisted to `HASH_CACHE_NAME` under its Git blob
     * ID from the listing. The blob ID follows from the file's contents, so the hash stays valid
     * for an unchanged file when its branch moves, and a changed file gets a new key.
     *
     * Any other URL keeps its computed hash under the URL itself, as does a Hugging Face file when
     * `match` finds no listing.
     *
     * @param {string} url The resource URL to resolve a hash for.
     * @param {boolean} [fresh=false] Whether to wait for this page's lookup of the listing.
     * @returns {Promise<{ hash: string|null, key: string|null, blobId?: string }>} The hex-encoded SHA-256
     * hash, or `null` if unavailable; the `HASH_CACHE_NAME` key for a computed hash, or `null` if the hash
     * comes from a listing or no listing is available; and the Git blob ID of a file in Git.
     */
    _resolveFile = async (url, fresh = false) => {
        let key = url;
        /** @type {string|undefined} */
        let blobId;
        const file = parseHubFile(url);
        if (file) {
            const listing = await this._getListing(file, fresh);
            if (listing) {
                const hash = getOwn(listing.hashes, file.path);
                if (hash) {
                    return { hash, key: null };
                }
                blobId = getOwn(listing.blobs, file.path);
                if (!blobId) {
                    return { hash: null, key: null };
                }
                key = file.blobKey(blobId);
            } else if (fresh) {
                return { hash: null, key: null };
            }
            // Without a listing (offline, or remote access disabled), read the hash that versions before
            // listings stored under the URL itself, so that files cached by them keep loading offline.
        }
        try {
            const hashCache = await this._getHashCache();
            const cached = await hashCache.match(key);
            return { hash: cached ? await cached.text() : null, key, blobId };
        } catch {
            return { hash: null, key, blobId };
        }
    };

    /**
     * Returns the file listing of a Hugging Face file's repo revision.
     *
     * A listing an earlier visit stored in `HASH_CACHE_NAME` is used without waiting, so loading
     * never blocks on the network and works offline. Unless the revision is a commit, the listing
     * is looked up again in the background, so that a change on the branch
     * reaches the next load. Only when no listing is stored does `match` wait for the lookup, up to
     * `LISTING_TIMEOUT_MS`. Without remote access, only a stored listing is used.
     *
     * @param {HubFile} file
     * @param {boolean} [fresh=false] Whether to wait for this page's lookup even if a listing is stored.
     * @returns {Promise<RepoListing|null>} The listing, or `null` if none is stored and the lookup failed.
     */
    _getListing = async (file, fresh = false) => {
        let entry = CrossOriginStorage.#listings.get(file.listing);
        if (!this.allowRemote) {
            // Leave the page's lookup to a load that may reach the Hub.
            return (await entry?.stored) ?? this._readListing(file.listing);
        }
        if (!entry || (entry.failed && !entry.attempted.has(this.fetch))) {
            const stored = entry?.stored ?? this._readListing(file.listing);
            const attempted = entry?.attempted ?? new WeakSet();
            attempted.add(this.fetch);
            // A commit's files never change, so its stored listing needs no lookup.
            const current = stored.then((known) => (known && file.pinned ? known : this._fetchListing(file.listing)));
            entry = { stored, current, attempted, failed: false };
            CrossOriginStorage.#listings.set(file.listing, entry);
            // Share in-flight requests. Only allow a retry once this lookup has finished writing metadata.
            current.then((listing) => {
                entry.failed = !listing;
            });
        }
        // For a branch, `fresh` ignores the stored listing even when the lookup fails: it may predate
        // a change, and a new download must not be stored under the file's old hash or blob ID.
        return (!fresh && (await entry.stored)) || entry.current;
    };

    /**
     * Reads a listing stored in `HASH_CACHE_NAME`.
     *
     * @param {string} listingUrl
     * @returns {Promise<RepoListing|null>}
     */
    _readListing = async (listingUrl) => {
        try {
            const hashCache = await this._getHashCache();
            const cached = await hashCache.match(listingUrl);
            return cached ? validateListing(await cached.json()) : null;
        } catch {
            return null;
        }
    };

    /**
     * Fetches a listing from the Hub's revision API, which returns the SHA-256 of each file in Git LFS
     * (`siblings[].lfs.sha256`) and the Git blob ID of every file (`siblings[].blobId`), and stores it
     * in `HASH_CACHE_NAME`.
     *
     * @see https://huggingface.co/docs/hub/en/api#get-apimodelsrepoidrevisionrevision
     * @param {string} listingUrl
     * @returns {Promise<RepoListing|null>} The listing, or `null` if the request fails or times out.
     */
    _fetchListing = async (listingUrl) => {
        try {
            const response = await this.fetch(listingUrl, { signal: AbortSignal.timeout(LISTING_TIMEOUT_MS) });
            if (!response.ok) {
                return null;
            }
            const { siblings } = await response.json();
            if (!Array.isArray(siblings)) {
                return null;
            }
            /** @type {RepoListing} */
            const parsed = { hashes: {}, blobs: {} };
            for (const { rfilename, blobId, lfs } of siblings) {
                if (typeof rfilename !== 'string') {
                    continue;
                }
                if (lfs?.sha256 !== undefined) {
                    parsed.hashes[rfilename] = lfs.sha256;
                } else if (blobId !== undefined) {
                    parsed.blobs[rfilename] = blobId;
                }
            }
            const listing = validateListing(parsed);
            if (listing) {
                try {
                    const hashCache = await this._getHashCache();
                    await hashCache.put(listingUrl, new Response(JSON.stringify(listing)));
                } catch {
                    // Cache API unavailable (e.g. non-secure context): the listing serves this page only.
                }
            }
            return listing;
        } catch {
            return null;
        }
    };

    /**
     * Computes the SHA-256 hash of a `Blob`'s contents.
     *
     * @param {Blob} blob The blob to hash.
     * @param {string} [algorithm] The Web Crypto digest algorithm. Defaults to SHA-256.
     * @returns {Promise<string>} The lowercase hex-encoded SHA-256 hash.
     */
    _getBlobHash = async (blob, algorithm = HASH_ALGORITHM) => {
        const arrayBuffer = await blob.arrayBuffer();
        const hashBuffer = await crypto.subtle.digest(algorithm, arrayBuffer);
        const hashArray = Array.from(new Uint8Array(hashBuffer));
        return hashArray.map((byte) => byte.toString(16).padStart(2, '0')).join('');
    };

    /**
     * Computes the Git blob ID of a `Blob`'s contents: the SHA-1 of a `blob <size>` header, a NUL
     * byte, and the contents.
     *
     * @param {Blob} blob The blob to identify.
     * @returns {Promise<string>} The lowercase hex-encoded blob ID.
     */
    _getGitBlobId = (blob) => this._getBlobHash(new Blob([`blob ${blob.size}\0`, blob]), 'SHA-1');
}
