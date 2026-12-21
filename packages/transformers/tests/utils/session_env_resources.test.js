import { jest } from "@jest/globals";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";

import { CrossOriginStorage } from "../../src/utils/cache/CrossOriginStorageCache.js";
import { env, resolveEnv } from "../../src/env.js";
import { FileCache } from "../../src/utils/cache/FileCache.js";
import { AssetLoadingContext } from "../../src/utils/hub/AssetLoadingContext.js";
import { getModelFile, getModelJSON } from "../../src/utils/hub.js";
import { Pipeline, getSessionEnv, prepareImages, prepareAudios } from "../../src/pipelines/_base.js";

describe("Session-scoped resource loading", () => {
  describe("Cross-origin storage", () => {
    const originalCaches = globalThis.caches;

    beforeEach(() => {
      globalThis.caches = {
        open: async () => ({
          match: async () => undefined,
          put: async () => {},
        }),
      };
    });

    afterAll(() => {
      globalThis.caches = originalCaches;
    });

    it("should pass the session fetch to cross-origin storage", async () => {
      const fetch = jest.fn(async () => new Response("version https://git-lfs.github.com/spec/v1\noid sha256:abc123\n"));
      const navigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, "navigator");
      const originalExperimental = env.experimental_useCrossOriginStorage;
      const originalUseBrowserCache = env.useBrowserCache;
      const originalUseFSCache = env.useFSCache;
      const originalUseCustomCache = env.useCustomCache;

      Object.defineProperty(globalThis, "navigator", {
        configurable: true,
        // `CrossOriginStorage.isAvailable()` requires `getFileHandle()`; reject to simulate a cache miss.
        value: { crossOriginStorage: { getFileHandle: async () => Promise.reject(new Error("NotFoundError")) } },
      });
      env.experimental_useCrossOriginStorage = true;
      env.useBrowserCache = false;
      env.useFSCache = false;
      env.useCustomCache = false;

      try {
        const cache = await new AssetLoadingContext({ env: { fetch } }).getCache();

        await expect(cache.match("https://huggingface.co/org/model/resolve/main/model.onnx")).resolves.toBeUndefined();
        expect(fetch).toHaveBeenCalledWith("https://huggingface.co/api/models/org/model/revision/main?blobs=true", expect.anything());
      } finally {
        env.experimental_useCrossOriginStorage = originalExperimental;
        env.useBrowserCache = originalUseBrowserCache;
        env.useFSCache = originalUseFSCache;
        env.useCustomCache = originalUseCustomCache;
        if (navigatorDescriptor) {
          Object.defineProperty(globalThis, "navigator", navigatorDescriptor);
        } else {
          delete globalThis.navigator;
        }
      }
    });

    it("should use the scoped fetch for file listing lookups", async () => {
      const fetch = jest.fn(async () => new Response("version https://git-lfs.github.com/spec/v1\noid sha256:abc123\n"));
      const cache = new CrossOriginStorage({ fetch });

      await cache.match("https://huggingface.co/org/scoped-model/resolve/main/model.onnx");

      expect(fetch).toHaveBeenCalledWith("https://huggingface.co/api/models/org/scoped-model/revision/main?blobs=true", expect.anything());
    });

    describe("File listings", () => {
      const OLD_COMMIT = "a".repeat(40);
      const NEW_COMMIT = "b".repeat(40);
      const OLD_HASH = "1".repeat(64);
      const NEW_HASH = "2".repeat(64);
      // The Git blob ID of a file, as the Hub lists it.
      const gitBlobId = (text) => createHash("sha1").update(`blob ${Buffer.byteLength(text)}\0${text}`).digest("hex");
      const BLOB_ID = gitBlobId("{}");
      const CONFIG_HASH = createHash("sha256").update("{}").digest("hex");
      const navigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, "navigator");

      /** @type {Map<string, string>} */
      let hashCache;
      /** @type {Map<string, Blob>} */
      let storage;
      /** @type {jest.Mock} */
      let getFileHandle;

      // Each test uses its own repo: listings are looked up once per page, so they outlive a test.
      const fileUrl = (repo, revision, path) => `https://huggingface.co/org/${repo}/resolve/${revision}/${path}`;
      const listingUrl = (repo, revision) => `https://huggingface.co/api/models/org/${repo}/revision/${revision}?blobs=true`;
      const listingResponse = (sha, siblings) => new Response(JSON.stringify({ sha, siblings }));
      const storeListing = (repo, revision, hashes, blobs = {}) => hashCache.set(listingUrl(repo, revision), JSON.stringify({ hashes, blobs }));
      const waitFor = async (condition) => {
        for (let i = 0; i < 100 && !condition(); ++i) {
          await new Promise((resolve) => setTimeout(resolve, 1));
        }
      };

      beforeEach(() => {
        hashCache = new Map();
        storage = new Map();
        globalThis.caches = {
          open: async () => ({
            match: async (key) => (hashCache.has(key) ? new Response(hashCache.get(key)) : undefined),
            put: async (key, response) => void hashCache.set(key, await response.text()),
            delete: async (key) => hashCache.delete(key),
          }),
        };
        getFileHandle = jest.fn(async ({ value }, { create } = {}) => {
          if (!storage.has(value) && !create) throw new Error("NotFoundError");
          return {
            getFile: async () => storage.get(value),
            createWritable: async () => {
              const chunks = [];
              return {
                write: async (chunk) => void chunks.push(chunk),
                close: async () => void storage.set(value, new Blob(chunks)),
              };
            },
          };
        });
        Object.defineProperty(globalThis, "navigator", { configurable: true, value: { crossOriginStorage: { getFileHandle } } });
      });

      afterEach(() => {
        if (navigatorDescriptor) {
          Object.defineProperty(globalThis, "navigator", navigatorDescriptor);
        } else {
          delete globalThis.navigator;
        }
      });

      it("should use a stored listing without waiting and look it up again once per page", async () => {
        storeListing("stored", "main", { "model.onnx": OLD_HASH });
        storage.set(OLD_HASH, new Blob(["old"]));
        // A lookup that never settles: matching must not wait for it.
        const fetch = jest.fn(() => new Promise(() => {}));

        const first = await new CrossOriginStorage({ fetch }).match(fileUrl("stored", "main", "model.onnx"));
        const second = await new CrossOriginStorage({ fetch }).match(fileUrl("stored", "main", "model.onnx"));

        await expect(first.text()).resolves.toBe("old");
        await expect(second.text()).resolves.toBe("old");
        expect(fetch).toHaveBeenCalledTimes(1);
        expect(fetch).toHaveBeenCalledWith(listingUrl("stored", "main"), expect.anything());
      });

      it("should store a file overwritten on its branch under its new hash", async () => {
        storeListing("overwritten", "main", { "model.onnx": OLD_HASH });
        const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [{ rfilename: "model.onnx", lfs: { sha256: NEW_HASH } }]));
        const cache = new CrossOriginStorage({ fetch });
        const url = fileUrl("overwritten", "main", "model.onnx");

        await expect(cache.match(url)).resolves.toBeUndefined();
        await cache.put(url, new Response("new"));

        expect(storage.has(OLD_HASH)).toBe(false);
        await expect(storage.get(NEW_HASH).text()).resolves.toBe("new");
        expect(JSON.parse(hashCache.get(listingUrl("overwritten", "main")))).toEqual({ hashes: { "model.onnx": NEW_HASH }, blobs: {} });
      });

      it("should load without cross-origin storage when no listing is stored and the lookup fails", async () => {
        const fetch = jest.fn(async () => Promise.reject(new TypeError("Failed to fetch")));
        const cache = new CrossOriginStorage({ fetch });
        const url = fileUrl("offline", "main", "model.onnx");

        await expect(cache.match(url)).resolves.toBeUndefined();
        await cache.put(url, new Response("bytes"));

        expect(getFileHandle).not.toHaveBeenCalled();
        expect(hashCache.size).toBe(0);
      });

      it("should not look up a stored listing of a commit again", async () => {
        storeListing("pinned", OLD_COMMIT, { "model.onnx": OLD_HASH });
        storage.set(OLD_HASH, new Blob(["pinned"]));
        const fetch = jest.fn();

        const response = await new CrossOriginStorage({ fetch }).match(fileUrl("pinned", OLD_COMMIT, "model.onnx"));

        await expect(response.text()).resolves.toBe("pinned");
        expect(fetch).not.toHaveBeenCalled();
      });

      it("should store the computed hash and Git ID under the exact URL", async () => {
        const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [{ rfilename: "config.json", blobId: BLOB_ID }]));
        const cache = new CrossOriginStorage({ fetch });
        const url = fileUrl("git", "main", "config.json");

        await cache.put(url, new Response("{}"));
        await waitFor(() => hashCache.has(url));

        expect(hashCache.get(url)).toBe(`${CONFIG_HASH} ${BLOB_ID}`);
        expect(storage.has(CONFIG_HASH)).toBe(true);
        await expect((await cache.match(url)).text()).resolves.toBe("{}");
        hashCache.delete(listingUrl("git", "main"));
        const offline = await visit({ allowRemote: false });
        await expect((await offline.match(url)).text()).resolves.toBe("{}");
      });

      it.each([
        ["the listing predates the download", "old", "new"],
        ["the download predates the listing", "new", "old"],
      ])("should not store a file in Git whose contents differ from its listed blob ID when %s", async (_, listed, downloaded) => {
        const repo = `race-${listed}`;
        const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [{ rfilename: "config.json", blobId: gitBlobId(listed) }]));
        const cache = new CrossOriginStorage({ fetch });

        const url = fileUrl(repo, "main", "config.json");
        const previous = `${CONFIG_HASH} ${BLOB_ID}`;
        hashCache.set(url, previous);
        const store = jest.spyOn(cache, "_processAndStore");
        await cache.put(url, new Response(downloaded));
        await store.mock.results[0].value;

        expect(hashCache.get(url)).toBe(previous);
        expect(getFileHandle).not.toHaveBeenCalled();
        expect(storage.size).toBe(0);
      });

      // Each visit is a new page: a fresh module, with no listing looked up yet.
      const visit = async (options) => {
        let module;
        await jest.isolateModulesAsync(async () => {
          module = await import("../../src/utils/cache/CrossOriginStorageCache.js");
        });
        return new module.CrossOriginStorage(options);
      };

      describe.each([
        ["missing", undefined],
        ["non-array", {}],
        ["all-invalid", [null, { rfilename: "config.json", blobId: [BLOB_ID] }, { rfilename: "model.onnx", lfs: { sha256: [OLD_HASH] } }]],
      ])("listing with %s siblings", (variant, siblings) => {
        it("preserves the stored listing for the next offline visit", async () => {
          const repo = `warm-${variant}`;
          const url = fileUrl(repo, "main", "model.onnx");
          storeListing(repo, "main", { "model.onnx": OLD_HASH });
          const stored = hashCache.get(listingUrl(repo, "main"));
          storage.set(OLD_HASH, new Blob(["weights"]));
          const cache = await visit({ fetch: async () => listingResponse(NEW_COMMIT, siblings) });
          const refresh = jest.spyOn(cache, "_fetchListing");
          await expect((await cache.match(url)).text()).resolves.toBe("weights");
          await expect(refresh.mock.results[0].value).resolves.toBeNull();
          expect(hashCache.get(listingUrl(repo, "main"))).toBe(stored);

          const offline = await visit({ allowRemote: false });
          await expect((await offline.match(url)).text()).resolves.toBe("weights");
        });

        it("allows another session to retry a cold lookup", async () => {
          const repo = `cold-${variant}`;
          const url = fileUrl(repo, "main", "model.onnx");
          storage.set(NEW_HASH, new Blob(["weights"]));
          const cache = new CrossOriginStorage({ fetch: async () => listingResponse(NEW_COMMIT, siblings) });
          await expect(cache.match(url)).resolves.toBeUndefined();
          expect(hashCache.has(listingUrl(repo, "main"))).toBe(false);

          const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [{ rfilename: "model.onnx", lfs: { sha256: NEW_HASH } }]));
          await expect((await new CrossOriginStorage({ fetch }).match(url)).text()).resolves.toBe("weights");
          expect(fetch).toHaveBeenCalledTimes(1);
        });
      });

      it("ignores invalid siblings without treating broken LFS pointers as Git files", async () => {
        const cache = new CrossOriginStorage({ fetch: async () => listingResponse(NEW_COMMIT, [
          null, { rfilename: "", blobId: BLOB_ID }, { rfilename: 42, blobId: BLOB_ID },
          { rfilename: "bad", lfs: {}, blobId: BLOB_ID },
          { rfilename: "config.json", blobId: BLOB_ID.toUpperCase() },
          { rfilename: "model.onnx", lfs: { sha256: NEW_HASH.toUpperCase() } },
        ]) });
        storage.set(NEW_HASH, new Blob(["weights"]));
        await expect((await cache.match(fileUrl("mixed", "main", "model.onnx"))).text()).resolves.toBe("weights");
        expect(JSON.parse(hashCache.get(listingUrl("mixed", "main")))).toEqual({
          hashes: { "model.onnx": NEW_HASH }, blobs: { "config.json": BLOB_ID },
        });
      });

      it("stores an empty siblings array as a valid listing and ignores old URL records", async () => {
        const cache = new CrossOriginStorage({ fetch: async () => listingResponse(NEW_COMMIT, []) });
        const url = fileUrl("empty", "main", "model.onnx");
        hashCache.set(url, OLD_HASH);
        storage.set(OLD_HASH, new Blob(["old"]));
        await expect(cache.match(url)).resolves.toBeUndefined();
        await cache.put(url, new Response("new"));
        expect(getFileHandle).not.toHaveBeenCalled();
        expect(JSON.parse(hashCache.get(listingUrl("empty", "main")))).toEqual({ hashes: {}, blobs: {} });
      });

      it("should keep an unchanged file in Git readable offline after its branch moves", async () => {
        const listingAt = (sha, modelHash) => async () =>
          listingResponse(sha, [
            { rfilename: "config.json", blobId: BLOB_ID },
            { rfilename: "model.onnx", blobId: "d".repeat(40), lfs: { sha256: modelHash } },
          ]);
        const url = fileUrl("moved", "main", "config.json");

        // Visit 1: `main` is at commit A, and config.json is downloaded.
        const first = await visit({ fetch: jest.fn(listingAt(OLD_COMMIT, OLD_HASH)) });
        await expect(first.match(url)).resolves.toBeUndefined();
        await first.put(url, new Response("{}"));
        await waitFor(() => hashCache.has(url));
        storage.set(OLD_HASH, new Blob(["old"]));
        storage.set(NEW_HASH, new Blob(["new"]));
        const weights = fileUrl("moved", "main", "model.onnx");

        // Visit 2: `main` moved to commit B, which changed model.onnx but not config.json.
        // The stored listing serves config.json, and the listing is refreshed to B.
        const second = await visit({ fetch: jest.fn(listingAt(NEW_COMMIT, NEW_HASH)) });
        await expect((await second.match(url)).text()).resolves.toBe("{}");
        await expect((await second.match(weights)).text()).resolves.toBe("old");
        await waitFor(() => hashCache.get(listingUrl("moved", "main")).includes(NEW_HASH));
        expect(hashCache.get(listingUrl("moved", "main"))).toContain(NEW_HASH);

        // Visit 3: offline, with `local_files_only`.
        const fetch = jest.fn();
        const third = await visit({ fetch, allowRemote: false });
        await expect((await third.match(url)).text()).resolves.toBe("{}");
        await expect(third.delete(weights)).resolves.toBe(false);
        await expect((await third.match(weights)).text()).resolves.toBe("new");
        expect(fetch).not.toHaveBeenCalled();
      });

      it("rejects a stale pair after refresh and replaces it with a verified download", async () => {
        const url = fileUrl("changed", "main", "config.json");
        storeListing("changed", "main", {}, { "config.json": gitBlobId("old") });
        hashCache.set(url, `${OLD_HASH} ${gitBlobId("old")}`);
        storage.set(OLD_HASH, new Blob(["old"]));
        const fetch = async () => listingResponse(NEW_COMMIT, [{ rfilename: "config.json", blobId: BLOB_ID }]);
        const warm = await visit({ fetch });
        const refresh = jest.spyOn(warm, "_fetchListing");
        await expect((await warm.match(url)).text()).resolves.toBe("old");
        await refresh.mock.results[0].value;
        const next = await visit({ fetch });
        await expect(next.match(url)).resolves.toBeUndefined();
        await next.put(url, new Response("{}"));
        await waitFor(() => hashCache.get(url) === `${CONFIG_HASH} ${BLOB_ID}`);
        await expect((await next.match(url)).text()).resolves.toBe("{}");
      });

      it("keeps non-Hub resources keyed by URL with a bare hash", async () => {
        const url = "https://example.org/config.json";
        const fetch = jest.fn();
        const cache = new CrossOriginStorage({ fetch });
        await cache.put(url, new Response("{}"));
        await waitFor(() => hashCache.has(url));
        expect(hashCache.get(url)).toBe(CONFIG_HASH);
        await expect((await cache.match(url)).text()).resolves.toBe("{}");
        await expect(cache.delete(url)).resolves.toBe(true);
        await expect(cache.match(url)).resolves.toBeUndefined();
        expect(fetch).not.toHaveBeenCalled();
      });

      it("should read a hash stored under the URL by earlier versions when no listing is available", async () => {
        const url = fileUrl("upgraded", "main", "model.onnx");
        hashCache.set(url, OLD_HASH);
        storage.set(OLD_HASH, new Blob(["cached"]));
        const fetch = jest.fn(async () => Promise.reject(new TypeError("Failed to fetch")));
        const cache = new CrossOriginStorage({ fetch });

        await expect((await cache.match(url)).text()).resolves.toBe("cached");
        await cache.put(url, new Response("new"));

        expect(hashCache.get(url)).toBe(OLD_HASH);
        expect(storage.size).toBe(1);
      });

      it("should promote a legacy config offline once another file populates the listing", async () => {
        const url = fileUrl("mixed-upgrade", "main", "config.json");
        const hash = createHash("sha256").update("{}").digest("hex");
        hashCache.set(url, hash);
        storage.set(hash, new Blob(["{}"]));
        storage.set(NEW_HASH, new Blob(["weights"]));
        const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [
          { rfilename: "config.json", blobId: BLOB_ID },
          { rfilename: "model.onnx", lfs: { sha256: NEW_HASH } },
        ]));
        const offline = new CrossOriginStorage({ fetch, allowRemote: false });
        const verify = jest.spyOn(offline, "_getGitBlobId");
        await expect((await offline.match(url)).text()).resolves.toBe("{}");
        const online = new CrossOriginStorage({ fetch });
        await expect((await online.match(fileUrl("mixed-upgrade", "main", "model.onnx"))).text()).resolves.toBe("weights");

        getFileHandle.mockClear();
        const response = await offline.match(url);
        expect(response.headers.get("Content-Length")).toBe("2");
        await expect(response.text()).resolves.toBe("{}");
        expect(getFileHandle).toHaveBeenCalledTimes(1);
        expect(getFileHandle).toHaveBeenCalledWith({ algorithm: "SHA-256", value: hash });
        expect(hashCache.get(url)).toBe(`${hash} ${BLOB_ID}`);
        await expect((await offline.match(url)).text()).resolves.toBe("{}");
        expect(verify).toHaveBeenCalledTimes(1);
        expect(fetch).toHaveBeenCalledTimes(1);
      });

      it("should not promote or serve legacy bytes when the listed Git file changed", async () => {
        const url = fileUrl("changed-legacy", "main", "config.json");
        storeListing("changed-legacy", "main", {}, { "config.json": BLOB_ID });
        hashCache.set(url, OLD_HASH);
        storage.set(OLD_HASH, new Blob(["stale"]));
        const cache = new CrossOriginStorage({ allowRemote: false });

        await expect(cache.match(url)).resolves.toBeUndefined();
        expect(hashCache.get(url)).toBe(OLD_HASH);
      });

      it("should miss on missing or malformed legacy hashes and missing COS files", async () => {
        const url = fileUrl("missing-legacy", "main", "config.json");
        storeListing("missing-legacy", "main", {}, { "config.json": BLOB_ID });
        const cache = new CrossOriginStorage({ allowRemote: false });

        await expect(cache.match(url)).resolves.toBeUndefined();
        hashCache.set(url, "invalid");
        await expect(cache.match(url)).resolves.toBeUndefined();
        hashCache.set(url, `${OLD_HASH}  ${BLOB_ID}`);
        await expect(cache.match(url)).resolves.toBeUndefined();
        expect(getFileHandle).not.toHaveBeenCalled();
        hashCache.set(url, OLD_HASH);
        await expect(cache.match(url)).resolves.toBeUndefined();
        expect(hashCache.get(url)).toBe(OLD_HASH);
      });

      it("should keep verified legacy bytes readable if promotion fails", async () => {
        const url = fileUrl("failed-promotion", "main", "config.json");
        storeListing("failed-promotion", "main", {}, { "config.json": BLOB_ID });
        hashCache.set(url, OLD_HASH);
        storage.set(OLD_HASH, new Blob(["{}"]));
        const cache = new CrossOriginStorage({ allowRemote: false });
        jest.spyOn(await cache._getHashCache(), "put").mockRejectedValue(new Error("QuotaExceededError"));

        await expect((await cache.match(url)).text()).resolves.toBe("{}");
        expect(hashCache.get(url)).toBe(OLD_HASH);
        await expect((await cache.match(url)).text()).resolves.toBe("{}");
      });

      it("should only promote the exact versioned URL and respect deletion", async () => {
        const url = fileUrl("versioned-legacy", "refs%2Fpr%2F1", "my%20config.json");
        const versioned = `${url}?v=2`;
        const fetch = jest.fn();
        const online = new CrossOriginStorage({ fetch });
        storeListing("versioned-legacy", "refs%2Fpr%2F1", {}, { "my config.json": BLOB_ID });
        hashCache.set(url, OLD_HASH);
        storage.set(OLD_HASH, new Blob(["{}"]));
        const cache = new CrossOriginStorage({ allowRemote: false });

        hashCache.set(versioned, OLD_HASH);
        await expect(online.delete(versioned)).resolves.toBe(true);
        await expect(cache.match(versioned)).resolves.toBeUndefined();
        hashCache.set(versioned, OLD_HASH);
        await expect((await cache.match(versioned)).text()).resolves.toBe("{}");
        expect(hashCache.get(versioned)).toBe(`${OLD_HASH} ${BLOB_ID}`);
        await expect(online.delete(versioned)).resolves.toBe(true);
        await expect(cache.match(versioned)).resolves.toBeUndefined();
        expect(hashCache.get(url)).toBe(OLD_HASH);
        await expect((await cache.match(url)).text()).resolves.toBe("{}");
        expect(fetch).not.toHaveBeenCalled();
      });

      describe("Model file loading", () => {
        let saved;
        beforeEach(() => {
          const settings = {
            experimental_useCrossOriginStorage: true, allowLocalModels: true, localModelPath: "/models/",
            useFS: false, useCustomCache: false, useBrowserCache: false, useFSCache: false,
          };
          saved = Object.fromEntries(Object.keys(settings).map((key) => [key, env[key]]));
          Object.assign(env, settings);
        });
        afterEach(() => {
          Object.assign(env, saved);
        });

        it("keeps the current URL when refreshing an obsolete URL", async () => {
          const file = "tokenizer_config.json";
          const url = fileUrl("cleanup", "main", file);
          const hash = createHash("sha256").update("{}").digest("hex");
          hashCache.set(url, hash);
          storage.set(hash, new Blob(["{}"]));
          const fetch = jest.fn(async (key) => {
            if (key === listingUrl("cleanup", "main")) return listingResponse(NEW_COMMIT, [{ rfilename: file, blobId: BLOB_ID }]);
            if (key === url) return new Response("{}");
            return new Response(null, { status: 404 });
          });
          const load = (local_files_only) => getModelFile("org/cleanup", file, true, { local_files_only, env: { fetch } });

          expect(new TextDecoder().decode(await load(false))).toBe("{}");
          expect(fetch).toHaveBeenCalledWith(url, expect.objectContaining({ cache: "reload" }));
          const current = `${url}?__transformersjs_cache_version=1`;
          await waitFor(() => hashCache.has(current));
          expect(hashCache.get(current)).toBe(`${hash} ${BLOB_ID}`);
          fetch.mockClear();
          expect(new TextDecoder().decode(await load(true))).toBe("{}");
          expect(fetch).not.toHaveBeenCalled();
        });

        it("retries a failed listing with another session fetch and reads the weights from COS", async () => {
          const repo = "org/retry-session";
          const file = "model.onnx";
          const listing = listingUrl("retry-session", "main");
          const failed = jest.fn(async () => { throw new TypeError("offline"); });
          const load = (fetch) => getModelFile(repo, file, true, { env: { fetch, allowLocalModels: false } });
          storage.set(NEW_HASH, new Blob(["weights"]));
          await expect(load(failed)).rejects.toThrow("offline");
          expect(failed.mock.calls.map(([url]) => url)).toEqual([listing, fileUrl("retry-session", "main", file)]);

          const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [{ rfilename: file, lfs: { sha256: NEW_HASH } }]));
          expect(new TextDecoder().decode(await load(fetch))).toBe("weights");
          expect(fetch.mock.calls.map(([url]) => url)).toEqual([listing]);
        });

        it("shares listing attempts across files and only retries with a new remote fetch", async () => {
          const first = fileUrl("shared-retry", "main", "one.onnx");
          const second = fileUrl("shared-retry", "main", "two.onnx");
          const failed = jest.fn(async () => new Response(null, { status: 503 }));
          const matchBoth = (fetch) => Promise.all([first, second].map((url) => new CrossOriginStorage({ fetch }).match(url)));
          await matchBoth(failed);
          await matchBoth(failed);
          expect(failed).toHaveBeenCalledTimes(1);

          const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [
            { rfilename: "one.onnx", lfs: { sha256: NEW_HASH } },
            { rfilename: "two.onnx", lfs: { sha256: NEW_HASH } },
          ]));
          storage.set(NEW_HASH, new Blob(["weights"]));
          await expect(new CrossOriginStorage({ fetch, allowRemote: false }).match(first)).resolves.toBeUndefined();
          expect(fetch).not.toHaveBeenCalled();
          const hits = await matchBoth(fetch);
          expect(await Promise.all(hits.map((hit) => hit.text()))).toEqual(["weights", "weights"]);
          expect(fetch).toHaveBeenCalledTimes(1);
          const other = jest.fn();
          await expect((await new CrossOriginStorage({ fetch: other }).match(first)).text()).resolves.toBe("weights");
          expect(other).not.toHaveBeenCalled();
        });

        it("removes a distinct obsolete mapping even when it points to the same bytes", async () => {
          const fetch = jest.fn();
          const context = new AssetLoadingContext({ env: { fetch } });
          const cache = await context.getCache();
          const resource = context.resolve("org/distinct", "tokenizer_config.json", cache);
          hashCache.set(resource.localPath, OLD_HASH);
          hashCache.set(resource.localCacheKey, OLD_HASH);
          storage.set(OLD_HASH, new Blob(["{}"]));

          await context.cleanup(cache, resource, resource.localCacheKey);
          expect(hashCache.has(resource.localPath)).toBe(false);
          expect(hashCache.get(resource.localCacheKey)).toBe(OLD_HASH);
          expect(fetch).not.toHaveBeenCalled();
          expect(getFileHandle).toHaveBeenCalledTimes(1);
        });
      });

      it("should not look up listings when remote access is disabled", async () => {
        const stored = fileUrl("local-only", "main", "model.onnx");
        const legacy = fileUrl("local-only-legacy", "main", "model.onnx");
        storeListing("local-only", "main", { "model.onnx": OLD_HASH });
        hashCache.set(legacy, NEW_HASH);
        storage.set(OLD_HASH, new Blob(["listed"]));
        storage.set(NEW_HASH, new Blob(["legacy"]));
        const fetch = jest.fn(async () => listingResponse(NEW_COMMIT, [{ rfilename: "model.onnx", lfs: { sha256: NEW_HASH } }]));
        const cache = new CrossOriginStorage({ fetch, allowRemote: false });

        await expect((await cache.match(stored)).text()).resolves.toBe("listed");
        await expect((await cache.match(legacy)).text()).resolves.toBe("legacy");
        expect(fetch).not.toHaveBeenCalled();

        // A later load that may reach the Hub still looks the listing up.
        await new CrossOriginStorage({ fetch }).put(stored, new Response("new"));
        expect(fetch).toHaveBeenCalledWith(listingUrl("local-only", "main"), expect.anything());
      });

      it.each([
        ["local_files_only", { local_files_only: true }],
        ["env.allowRemoteModels=false", { env: { allowRemoteModels: false } }],
      ])("should disable listing lookups with %s", async (_, options) => {
        const saved = { ...env };
        Object.assign(env, { experimental_useCrossOriginStorage: true, useCustomCache: false, useBrowserCache: false, useFSCache: false });
        try {
          const online = await new AssetLoadingContext().getCache();
          const offline = await new AssetLoadingContext(options).getCache();

          expect(online.allowRemote).toBe(true);
          expect(offline.allowRemote).toBe(false);
        } finally {
          for (const name of ["experimental_useCrossOriginStorage", "useCustomCache", "useBrowserCache", "useFSCache"]) {
            env[name] = saved[name];
          }
        }
      });
    });
  });

  describe("Cache directory", () => {
    const originalUseBrowserCache = env.useBrowserCache;
    const originalUseCustomCache = env.useCustomCache;
    const originalUseFSCache = env.useFSCache;
    const originalExperimental = env.experimental_useCrossOriginStorage;

    beforeEach(() => {
      env.useBrowserCache = false;
      env.useCustomCache = false;
      env.experimental_useCrossOriginStorage = false;
      env.useFSCache = true;
    });

    afterAll(() => {
      env.useBrowserCache = originalUseBrowserCache;
      env.useCustomCache = originalUseCustomCache;
      env.useFSCache = originalUseFSCache;
      env.experimental_useCrossOriginStorage = originalExperimental;
    });

    it("should use the session-scoped cacheDir for the file system cache", async () => {
      const cache = await new AssetLoadingContext({ env: { cacheDir: "/session-cache/" } }).getCache();

      expect(cache).toBeInstanceOf(FileCache);
      expect(/** @type {FileCache} */ (cache).path).toBe("/session-cache/");
    });

    it("should let cache_dir override the session cacheDir", async () => {
      const cache = await new AssetLoadingContext({ cache_dir: "/legacy-cache/", env: { cacheDir: "/session-cache/" } }).getCache();

      expect(/** @type {FileCache} */ (cache).path).toBe("/legacy-cache/");
    });
  });

  describe("Environment variables", () => {
    const names = ["HF_TOKEN", "HF_ACCESS_TOKEN", "HF_ENDPOINT"];
    let saved;

    beforeEach(() => {
      saved = Object.fromEntries(names.map((name) => [name, process.env[name]]));
      for (const name of names) delete process.env[name];
    });

    afterEach(() => {
      env.hfToken = undefined;
      env.remoteHost = undefined;
      for (const name of names) {
        if (saved[name] === undefined) delete process.env[name];
        else process.env[name] = saved[name];
      }
    });

    it("should read HF_TOKEN and HF_ENDPOINT when accessed, not at import", () => {
      // e.g., `dotenv.config()` called after importing the library
      process.env.HF_TOKEN = "late-token";
      process.env.HF_ENDPOINT = "https://late-hub.example/";

      expect(env.hfToken).toBe("late-token");
      expect(env.remoteHost).toBe("https://late-hub.example/");
      expect(new AssetLoadingContext().getHeaders("https://late-hub.example/org/model").has("Authorization")).toBe(false);
    });

    it("should restore the environment-variable fallback when assigned undefined", () => {
      env.hfToken = "assigned-token";
      env.remoteHost = "https://assigned-hub.example/";
      env.hfToken = undefined;
      env.remoteHost = undefined;
      process.env.HF_TOKEN = "late-token";
      process.env.HF_ENDPOINT = "https://late-hub.example/";

      expect(env.hfToken).toBe("late-token");
      expect(env.remoteHost).toBe("https://late-hub.example/");
    });

    it("does not allow a globally assigned token to follow HF_ENDPOINT", () => {
      process.env.HF_ENDPOINT = "https://private-hub.example/";
      env.hfToken = "assigned-token";
      expect(new AssetLoadingContext().getHeaders("https://private-hub.example/file").get("Authorization")).toBeNull();
    });

    it("only authorizes a custom origin when both token and host come from the session", () => {
      const hfToken = "test-secret-token";
      const remoteHost = "http://private-hub.example:8080/";
      const customURL = `${remoteHost}file`;
      const officialURL = "https://huggingface.co/file";
      const session = { hfToken, remoteHost };
      const rows = [
        [session, {}, {}, customURL, true],
        [{ hfToken }, { remoteHost }, {}, customURL, false],
        [{ hfToken }, {}, { HF_ENDPOINT: remoteHost }, customURL, false],
        [{ remoteHost }, { hfToken }, {}, customURL, false],
        [{}, { hfToken, remoteHost }, {}, customURL, false],
        [{}, {}, { HF_TOKEN: hfToken, HF_ENDPOINT: remoteHost }, customURL, false],
        [session, {}, {}, "http://private-hub.example:8081/file", false],
        [session, {}, {}, "https://private-hub.example:8080/file", false],
      ];
      const keys = [];
      for (const [overrides, globals, variables, url, sendsToken] of rows) {
        env.hfToken = globals.hfToken;
        env.remoteHost = globals.remoteHost;
        for (const name of names) delete process.env[name];
        Object.assign(process.env, variables);
        const context = new AssetLoadingContext({ env: overrides });
        expect(context.getHeaders(url).get("Authorization")).toBe(sendsToken ? `Bearer ${hfToken}` : null);
        const key = context.key("org/model");
        expect(key).not.toContain(hfToken);
        keys.push(key);
      }
      expect(keys[0]).not.toBe(keys[3]);

      env.hfToken = hfToken;
      expect(new AssetLoadingContext().getHeaders(officialURL).get("Authorization")).toBe(`Bearer ${hfToken}`);
      const suppressed = new AssetLoadingContext({ env: { hfToken: null, remoteHost } });
      expect(suppressed.getHeaders(officialURL).has("Authorization")).toBe(false);
      expect(suppressed.getHeaders(customURL).has("Authorization")).toBe(false);
    });

    it("never sends token headers outside Node", () => {
      // `apis.IS_NODE_ENV` is fixed at import, so import the library in a child process with `process` hidden
      const moduleURL = new URL("../../src/utils/hub/AssetLoadingContext.js", import.meta.url).href;
      const script = `
        const proc = globalThis.process;
        globalThis.process = undefined;
        const { AssetLoadingContext } = await import(${JSON.stringify(moduleURL)});
        globalThis.process = proc;
        const context = new AssetLoadingContext({ env: { hfToken: "explicit-token", remoteHost: "https://private-hub.example/" } });
        const headers = ["https://huggingface.co/file", "https://private-hub.example/file"].map((url) => context.getHeaders(url));
        console.log(JSON.stringify(headers.flatMap((h) => [h.has("Authorization"), h.has("User-Agent")])));
      `;
      const result = spawnSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8" });
      expect(result.stderr).toBe("");
      expect(JSON.parse(result.stdout)).toEqual([false, false, false, false]);
    });

    it.each([
      ["HF_TOKEN", () => (process.env.HF_TOKEN = "secret-token")],
      ["an assigned token", () => (env.hfToken = "secret-token")],
    ])("keeps the token out of env enumeration and serialization with %s", (_name, configure) => {
      configure();
      expect(Object.keys(env)).not.toContain("hfToken");
      expect(Object.keys(env)).toContain("remoteHost");
      expect({ ...env }).not.toHaveProperty("hfToken");
      expect(JSON.stringify({ ...env })).not.toContain("secret-token");
      expect(JSON.stringify(env)).not.toContain("secret-token");
      expect(env.hfToken).toBe("secret-token");
      expect(resolveEnv().hfToken).toBe("secret-token");
      expect(resolveEnv({ hfToken: "session-token" }).hfToken).toBe("session-token");
      expect(resolveEnv({ hfToken: null }).hfToken).toBeNull();
      expect(new AssetLoadingContext({ env: { hfToken: "session-token" } }).getHeaders("https://huggingface.co/file").get("Authorization")).toBe("Bearer session-token");
    });

    it("keeps the assigned token after snapshot restore and falls back to HF_TOKEN after an explicit reset", () => {
      process.env.HF_TOKEN = "late-token";
      process.env.HF_ENDPOINT = "https://private-hub.example/";
      const snapshot = { ...env };
      env.hfToken = "assigned-token";
      Object.assign(env, snapshot);
      // The snapshot doesn't carry the token, so restoring it leaves the assignment in place.
      expect(env.hfToken).toBe("assigned-token");
      env.hfToken = undefined;

      expect(env.hfToken).toBe("late-token");
      const context = new AssetLoadingContext();
      expect(context.getHeaders("https://huggingface.co/file").get("Authorization")).toBe("Bearer late-token");
      expect(context.getHeaders("https://private-hub.example/file").has("Authorization")).toBe(false);
    });

    it.each([undefined, "", "   ", "\t\n"])("uses the official Hub when HF_ENDPOINT is %j", async (value) => {
      if (value !== undefined) process.env.HF_ENDPOINT = value;
      expect(env.remoteHost).toBe("https://huggingface.co/");
      expect(resolveEnv().remoteHost).toBe("https://huggingface.co/");
      const fetch = jest.fn(async () => new Response(JSON.stringify({ model_type: "bert" })));
      const model = `empty-endpoint/length-${value?.length ?? "unset"}`;
      const caches = { useFSCache: env.useFSCache, useBrowserCache: env.useBrowserCache, useCustomCache: env.useCustomCache, experimental_useCrossOriginStorage: env.experimental_useCrossOriginStorage };
      Object.assign(env, { useFSCache: false, useBrowserCache: false, useCustomCache: false, experimental_useCrossOriginStorage: false });
      try {
        const options = { env: { fetch, allowLocalModels: false, allowRemoteModels: true } };
        await expect(getModelJSON(model, "config.json", true, options)).resolves.toEqual({ model_type: "bert" });
      } finally {
        Object.assign(env, caches);
      }
      expect(fetch).toHaveBeenCalledTimes(1);
      expect(fetch.mock.calls[0][0]).toBe(`https://huggingface.co/${model}/resolve/main/config.json`);
    });

    it.each(["https://mirror.example", "https://mirror.example/", "  https://mirror.example/  "])("uses a non-empty HF_ENDPOINT %j", (value) => {
      process.env.HF_ENDPOINT = value;
      const context = new AssetLoadingContext();
      expect(context.resolve("org/model", "config.json").remoteURL).toBe("https://mirror.example/org/model/resolve/main/config.json");
    });

    it("keeps an explicit empty remoteHost distinguishable from an empty HF_ENDPOINT", () => {
      process.env.HF_ENDPOINT = "";
      env.remoteHost = "";
      expect(env.remoteHost).toBe("");
      expect(resolveEnv().remoteHost).toBe("");
      env.remoteHost = undefined;
      expect(env.remoteHost).toBe("https://huggingface.co/");
      expect(resolveEnv({ remoteHost: "" }).remoteHost).toBe("");
      expect(new AssetLoadingContext({ env: { remoteHost: "" } }).resolve("org/model", "config.json").remoteURL).toBe("/org/model/resolve/main/config.json");
    });

    it("keeps credential origins unchanged when HF_ENDPOINT is empty", () => {
      process.env.HF_ENDPOINT = " ";
      process.env.HF_TOKEN = "environment-token";
      const context = new AssetLoadingContext();
      expect(context.getHeaders("https://huggingface.co/file").get("Authorization")).toBe("Bearer environment-token");
      expect(context.getHeaders("https://cdn.example/file").has("Authorization")).toBe(false);
    });

    it("should fall back to HF_ACCESS_TOKEN and the official Hub", () => {
      process.env.HF_ACCESS_TOKEN = "legacy-token";

      expect(env.hfToken).toBe("legacy-token");
      expect(env.remoteHost).toBe("https://huggingface.co/");
    });

    it("ignores undefined session overrides and accepts null env", () => {
      process.env.HF_TOKEN = "fallback-token";
      expect(resolveEnv({ remoteHost: undefined, hfToken: undefined })).toEqual(resolveEnv());
      expect(resolveEnv(null)).toEqual(resolveEnv());
      const context = new AssetLoadingContext({ env: { remoteHost: undefined, hfToken: undefined } });
      expect(context.resolve("org/model", "config.json").remoteURL).toBe("https://huggingface.co/org/model/resolve/main/config.json");
      expect(context.getHeaders("https://huggingface.co/org/model").get("Authorization")).toBe("Bearer fallback-token");
      expect(new AssetLoadingContext({ env: { remoteHost: "https://cdn.example/", hfToken: undefined } }).getHeaders("https://cdn.example/file").has("Authorization")).toBe(false);
    });

    it("preserves explicit false, null and empty-string overrides", () => {
      expect(resolveEnv({ allowRemoteModels: false, hfToken: null, remoteHost: "" })).toMatchObject({ allowRemoteModels: false, hfToken: null, remoteHost: "" });
    });
  });

  describe("Pipeline env", () => {
    it("should keep session overrides off the public pipeline instance", () => {
      const sessionEnv = { hfToken: "scoped-token" };
      const pipe = new Pipeline({ task: "test", model: null, env: sessionEnv });

      expect(getSessionEnv(pipe)).toBe(sessionEnv);
      expect(Object.values(pipe)).not.toContain(sessionEnv);
      expect(JSON.stringify(Object.keys(pipe))).not.toMatch(/env/i);
    });
  });

  describe("Pipeline inputs", () => {
    const sessionEnv = {
      remoteHost: "https://private-hub.example/",
      hfToken: "scoped-token",
    };

    it("should download image URL inputs with the session fetch and token", async () => {
      const fetch = jest.fn(async () => ({ status: 404, statusText: "Not Found" }));

      await expect(prepareImages(new Pipeline({ task: "test", model: null, env: { ...sessionEnv, fetch } }), "https://private-hub.example/image.png")).rejects.toThrow('Unable to read image from "https://private-hub.example/image.png"');

      expect(fetch).toHaveBeenCalledWith("https://private-hub.example/image.png", expect.any(Object));
      expect(fetch.mock.calls[0][1].headers.get("Authorization")).toBe("Bearer scoped-token");
    });

    it("should download audio URL inputs with the session fetch and token", async () => {
      const originalAudioContext = globalThis.AudioContext;
      globalThis.AudioContext = class {
        constructor({ sampleRate }) {
          this.sampleRate = sampleRate;
        }
        async decodeAudioData() {
          return { numberOfChannels: 1, length: 2, getChannelData: () => new Float32Array([0.25, 0.5]) };
        }
      };
      const fetch = jest.fn(async () => new Response(new ArrayBuffer(8)));

      try {
        const [audio] = await prepareAudios(new Pipeline({ task: "test", model: null, env: { ...sessionEnv, fetch } }), "https://private-hub.example/audio.wav", 16000);

        expect(audio).toEqual(new Float32Array([0.25, 0.5]));
        expect(fetch).toHaveBeenCalledWith("https://private-hub.example/audio.wav", expect.any(Object));
        expect(fetch.mock.calls[0][1].headers.get("Authorization")).toBe("Bearer scoped-token");
      } finally {
        globalThis.AudioContext = originalAudioContext;
      }
    });
  });
});
