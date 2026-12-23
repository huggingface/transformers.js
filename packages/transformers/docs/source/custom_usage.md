# Use custom models

<include>
{
    "path": "../snippets/3_custom-usage.snippet"
}
</include>

## ONNX Runtime WASM files

By default, in the browser, Transformers.js loads ONNX Runtime's Asyncify WASM build (`ort-wasm-simd-threaded.asyncify.mjs` and `.wasm`) from jsDelivr, matching the `onnxruntime-web` version in use (Safari below 26 without WebGPU gets the plain `ort-wasm-simd-threaded.mjs` and `.wasm`). When `env.useWasmCache` is on, the files are cached after the first load.

### Self-hosted or offline files

To serve the files yourself (for example, to start offline), copy them from `onnxruntime-web/dist/` and point `env.backends.onnx.wasm.wasmPaths` at them before loading a model:

```javascript
import { env } from "@huggingface/transformers";

env.backends.onnx.wasm.wasmPaths = {
  mjs: "/ort/ort-wasm-simd-threaded.asyncify.mjs",
  wasm: "/ort/ort-wasm-simd-threaded.asyncify.wasm",
};
```

Transformers.js never replaces `wasmPaths` you set, so these paths keep working whether or not `env.useWasmJSPI` is set.

### JSPI build (opt-in)

ONNX Runtime also publishes a JSPI build (`ort-wasm-simd-threaded.jspi.mjs` and `.wasm`), which is smaller than the Asyncify build and can take much less memory to compile, notably in Safari. To use it, set `env.useWasmJSPI` before loading the first model:

```javascript
import { env } from "@huggingface/transformers";

env.useWasmJSPI = true;
```

Both JSPI files are then loaded from jsDelivr together, in place of the Asyncify files, but only when:

- the browser has both `WebAssembly.Suspending` and `WebAssembly.promising`;
- ONNX Runtime is the bundled `onnxruntime-web`, not one injected by the runtime through `Symbol.for('onnxruntime')`;
- you have not set `env.backends.onnx.wasm.wasmPaths` yourself.

Otherwise the Asyncify build is used as before. The JSPI files are separate downloads: an app that caches the Asyncify files for offline use needs to load the JSPI files once while online before relying on them offline. To self-host the JSPI build, set `wasmPaths` to the `.jspi.mjs` and `.jspi.wasm` files instead.

## Resource-loading precedence

Global `env` values are defaults. A loader's `options.env` object can override only the session-scopable resource-loading fields: `allowRemoteModels`, `remoteHost`, `remotePathTemplate`, `allowLocalModels`, `localModelPath`, `fetch`, `hfToken`, and `cacheDir`. Cache backend selection, filesystem capability, logging, and backend settings remain global.

```javascript
import { pipeline } from "@huggingface/transformers";

// Two pipelines in the same process, each loading from its own host and cache directory.
const publicPipe = await pipeline(
  "feature-extraction",
  "Xenova/all-MiniLM-L6-v2",
);
const privatePipe = await pipeline(
  "feature-extraction",
  "acme/internal-embeddings",
  {
    env: {
      remoteHost: "https://hub.internal.example/",
      hfToken: process.env.ACME_HUB_TOKEN,
      cacheDir: "/var/cache/acme-models/",
    },
  },
);
```

Fields that a loader's `options.env` does not override are read from the global `env` when they are needed, so later changes to the global `env` still apply. Pipelines also use their `options.env` when they download image or audio inputs given as URLs.

In Node.js, `env.remoteHost` defaults to `HF_ENDPOINT` when set and not empty, otherwise `https://huggingface.co/`. `env.hfToken` defaults to `HF_TOKEN`, falling back to `HF_ACCESS_TOKEN`. Both variables are read when they are needed, not when the library is imported, so they can be loaded afterwards (for example, with `dotenv`). Explicit global assignments replace those defaults, and an `options.env` value takes precedence for that loader.

Node.js-like runtimes automatically send the token to `https://huggingface.co` and `https://hf.co` on port 443. To authorize an additional origin, including a non-default port on either official hostname, pass `hfToken` and `remoteHost` together in the same `options.env`. That token is also sent to requests matching the configured scheme, hostname, and port. Custom HTTP endpoints are supported when explicitly paired this way. Browsers do not send automatic token authorization headers.

The `cache_dir` and `local_files_only` options keep working as before, and are applied after environment resolution:

- `local_files_only: true` prevents remote requests even if `allowRemoteModels` is `true`.
- `cache_dir` overrides both `options.env.cacheDir` and global `env.cacheDir` for that call.

## Filesystem cache namespaces

Session-scoped hosts and tokens do **not** partition the filesystem cache. Persisted files keep the existing model ID/revision/file layout, without automatic host or token namespaces. If two hosts serve different content under the same model ID and revision, use separate `options.env.cacheDir` values (or explicit `cache_dir` values):

```javascript
import { AutoTokenizer } from "@huggingface/transformers";

const modelId = "acme/shared-model";
const tokenizerA = await AutoTokenizer.from_pretrained(modelId, {
  revision: "main",
  env: {
    remoteHost: "https://hub-a.example/",
    cacheDir: "/var/cache/models/host-a/",
  },
});
const tokenizerB = await AutoTokenizer.from_pretrained(modelId, {
  revision: "main",
  env: {
    remoteHost: "https://hub-b.example/",
    cacheDir: "/var/cache/models/host-b/",
  },
});
```

Cache directories separate content namespaces, not credential authorization boundaries: loading a cached file does not reauthorize it with the current token. Rotating a token within the same content namespace should keep using the same directory. An explicit `cache_dir` still takes precedence over session and global `cacheDir` settings.

The filesystem cache stages each download in a temporary file and publishes it with an atomic rename,
so readers never observe a partially written file. Processes sharing a cache directory are not otherwise
coordinated: if one process deletes an entry while another replaces it, the replacement can be removed,
and it is downloaded again on the next load.
