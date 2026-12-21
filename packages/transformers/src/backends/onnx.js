/**
 * @file Handler file for choosing the correct version of ONNX Runtime, based on the environment:
 *   - When running in node, we use `onnxruntime-node` (`onnxruntime-web` is not bundled).
 *   - When running in the browser, we use `onnxruntime-web` (`onnxruntime-node` is not bundled).
 *
 * This module is not directly exported, but can be accessed through the environment variables:
 * ```javascript
 * import { env } from '@huggingface/transformers';
 * console.log(env.backends.onnx);
 * ```
 *
 * @module backends/onnx
 */

import { env, apis, LogLevel } from '../env.js';

// NOTE: Import order matters here. We need to import `onnxruntime-node` before `onnxruntime-web`.
import ONNX_NODE from './onnx-node.js';
import * as ONNX_WEB from 'onnxruntime-web/webgpu';
import { loadWasmBinary, loadWasmFactory } from './utils/cacheWasm.js';
import { isBlobURL, toAbsoluteURL } from '../utils/hub/utils.js';
import { logger } from '../utils/logger.js';

/**
 * @typedef {import('onnxruntime-common').InferenceSession.ExecutionProviderConfig} ONNXExecutionProviders
 */

/** @type {Record<import("../utils/devices.js").DeviceType, ONNXExecutionProviders>} */
const DEVICE_TO_EXECUTION_PROVIDER_MAPPING = Object.freeze({
    auto: null, // Auto-detect based on device and environment
    gpu: null, // Auto-detect GPU
    cpu: 'cpu', // CPU
    wasm: 'wasm', // WebAssembly
    webgpu: 'webgpu', // WebGPU
    cuda: 'cuda', // CUDA
    dml: 'dml', // DirectML
    coreml: 'coreml', // CoreML

    webnn: { name: 'webnn', deviceType: 'cpu' }, // WebNN (default)
    'webnn-npu': { name: 'webnn', deviceType: 'npu' }, // WebNN NPU
    'webnn-gpu': { name: 'webnn', deviceType: 'gpu' }, // WebNN GPU
    'webnn-cpu': { name: 'webnn', deviceType: 'cpu' }, // WebNN CPU
});

/**
 * Converts any LogLevel value to ONNX Runtime's numeric severity level (0-4).
 * This handles both standard LogLevel values (10, 20, 30, 40, 50) and custom intermediate values.
 *
 * @param {number} logLevel - The LogLevel value to convert
 * @returns {number} ONNX Runtime severity level (0-4)
 */
function getOnnxLogSeverityLevel(logLevel) {
    // ONNX Runtime's log severity levels are defined as follows:
    // (0) ORT_LOGGING_LEVEL_VERBOSE: Print all log messages.
    // (1) ORT_LOGGING_LEVEL_INFO: Print info and higher level log messages.
    // (2) ORT_LOGGING_LEVEL_WARNING: Print warning and higher level log messages.
    // (3) ORT_LOGGING_LEVEL_ERROR: Print error log messages.
    // (4) ORT_LOGGING_LEVEL_FATAL: Print only fatal log messages.
    //
    // In practice, ONNX Runtime's logging is extremely verbose (especially on session creation).
    // For this reason, we map multiple LogLevel values to the same ONNX severity level to avoid
    // overwhelming users with logs.
    if (logLevel <= LogLevel.DEBUG) {
        return 0; // ORT_LOGGING_LEVEL_VERBOSE
    } else if (logLevel <= LogLevel.INFO) {
        return 2; // ORT_LOGGING_LEVEL_WARNING
    } else if (logLevel <= LogLevel.WARNING) {
        return 3; // ORT_LOGGING_LEVEL_ERROR
    } else if (logLevel <= LogLevel.ERROR) {
        return 3; // ORT_LOGGING_LEVEL_ERROR
    } else {
        return 4; // ORT_LOGGING_LEVEL_FATAL
    }
}

/**
 * Maps ONNX Runtime numeric severity levels to string log levels.
 * @type {Record<0 | 1 | 2 | 3 | 4, 'verbose' | 'info' | 'warning' | 'error' | 'fatal'>}
 */
const ONNX_LOG_LEVEL_NAMES = {
    0: 'verbose',
    1: 'info',
    2: 'warning',
    3: 'error',
    4: 'fatal',
};

/**
 * The list of supported devices, sorted by priority/performance.
 * @type {import("../utils/devices.js").DeviceType[]}
 */
const supportedDevices = [];

/** @type {ONNXExecutionProviders[]} */
let defaultDevices;
let ONNX;
const ORT_SYMBOL = Symbol.for('onnxruntime');

if (ORT_SYMBOL in globalThis) {
    // If the JS runtime exposes their own ONNX runtime, use it
    ONNX = globalThis[ORT_SYMBOL];
} else if (apis.IS_NODE_ENV) {
    ONNX = ONNX_NODE;

    // Updated as of ONNX Runtime 1.23.0-dev.20250612-70f14d7670
    // The following table lists the supported versions of ONNX Runtime Node.js binding provided with pre-built binaries.
    // | EPs/Platforms         | Windows x64        | Windows arm64      | Linux x64          | Linux arm64        | MacOS x64          | MacOS arm64        |
    // | --------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
    // | CPU                   | ✔️                  | ✔️                  | ✔️                  | ✔️                  | ✔️                  | ✔️                  |
    // | WebGPU (experimental) | ✔️                  | ✔️                  | ✔️                  | ❌                  | ✔️                  | ✔️                  |
    // | DirectML              | ✔️                  | ✔️                  | ❌                  | ❌                  | ❌                  | ❌                  |
    // | CUDA                  | ❌                  | ❌                  | ✔️ (CUDA v12)       | ❌                  | ❌                  | ❌                  |
    // | CoreML                | ❌                  | ❌                  | ❌                  | ❌                  | ✔️                  | ✔️                  |
    switch (process.platform) {
        case 'win32': // Windows x64 and Windows arm64
            supportedDevices.push('dml');
            break;
        case 'linux': // Linux x64 and Linux arm64
            if (process.arch === 'x64') {
                supportedDevices.push('cuda');
            }
            break;
        case 'darwin': // MacOS x64 and MacOS arm64
            supportedDevices.push('coreml');
            break;
    }

    supportedDevices.push('webgpu');
    supportedDevices.push('cpu');
    defaultDevices = ['cpu'];
} else {
    ONNX = ONNX_WEB;

    if (apis.IS_WEBNN_AVAILABLE) {
        // TODO: Only push supported providers (depending on available hardware)
        supportedDevices.push('webnn-npu', 'webnn-gpu', 'webnn-cpu', 'webnn');
    }

    if (apis.IS_WEBGPU_AVAILABLE) {
        supportedDevices.push('webgpu');
    }

    supportedDevices.push('wasm');
    defaultDevices = ['wasm'];
}

/**
 * Get the list of devices supported in the current environment, sorted by priority/performance.
 * A new array is returned on each call, so modifying it does not affect device selection.
 * @returns {import("../utils/devices.js").DeviceType[]} The supported devices.
 */
export function getSupportedDevices() {
    return [...supportedDevices];
}

// @ts-ignore
const InferenceSession = ONNX.InferenceSession;

/**
 * The Tensor class of the ONNX Runtime in use. It is taken from that runtime rather than imported from
 * `onnxruntime-common`, because ONNX Runtime's builds bundle their own copy of `onnxruntime-common`:
 * with a second copy, tensors created here fail the runtime's `instanceof` checks (see `isONNXTensor`).
 * @type {typeof import('onnxruntime-common').Tensor}
 */
export const Tensor = ONNX.Tensor;

/**
 * Map a device to the execution providers to use for the given device.
 * @param {import("../utils/devices.js").DeviceType|"auto"|null} [device=null] (Optional) The device to run the inference on.
 * @returns {ONNXExecutionProviders[]} The execution providers to use for the given device.
 */
export function deviceToExecutionProviders(device = null) {
    // Use the default execution providers if the user hasn't specified anything
    if (!device) return defaultDevices;

    // Handle overloaded cases
    switch (device) {
        case 'auto':
            return supportedDevices;
        case 'gpu':
            return supportedDevices.filter((x) => ['webgpu', 'cuda', 'dml', 'webnn-gpu'].includes(x));
    }

    if (supportedDevices.includes(device)) {
        return [DEVICE_TO_EXECUTION_PROVIDER_MAPPING[device] ?? device];
    }

    throw new Error(`Unsupported device: "${device}". Should be one of: ${supportedDevices.join(', ')}.`);
}

/**
 * Currently, Transformers.js doesn't support simultaneous loading of sessions in WASM/WebGPU.
 * For this reason, we need to chain the loading calls.
 * @type {Promise<any>}
 */
let webInitChain = Promise.resolve();

/**
 * Promise that resolves when WASM binary has been loaded (if caching is enabled).
 * This ensures we only attempt to load the WASM binary once.
 * @type {Promise<void>|null}
 */
let wasmLoadPromise = null;

/**
 * Ensures the WASM binary is loaded and cached before creating an inference session.
 * Only runs once, even if called multiple times.
 *
 * @returns {Promise<void>}
 */
async function ensureWasmLoaded() {
    // If already loading or loaded, return the existing promise
    if (wasmLoadPromise) {
        return wasmLoadPromise;
    }

    // Check if we should load the WASM binary
    const shouldUseWasmCache =
        env.useWasmCache &&
        typeof ONNX_ENV?.wasm?.wasmPaths === 'object' &&
        ONNX_ENV?.wasm?.wasmPaths?.wasm &&
        ONNX_ENV?.wasm?.wasmPaths?.mjs;

    if (!shouldUseWasmCache) {
        // In Deno's web runtime, the WASM factory must be loaded via blob URL so that Node.js detection
        // can be patched out (see loadWasmFactory). Without caching, the factory is imported directly
        // from its URL and Deno would crash trying to use Node.js APIs. useWasmCache defaults to true
        // in this environment, so this only happens if the user explicitly disables it.
        if (apis.IS_DENO_WEB_RUNTIME) {
            throw new Error(
                "env.useWasmCache=false is not supported in Deno's web runtime. Remove the useWasmCache override.",
            );
        }
        wasmLoadPromise = Promise.resolve();
        return wasmLoadPromise;
    }

    // Start loading the WASM binary
    wasmLoadPromise = (async () => {
        // At this point, we know wasmPaths is an object (not a string) because
        // shouldUseWasmCache checks for wasmPaths.wasm and wasmPaths.mjs
        const urls = /** @type {{ wasm: string, mjs: string }} */ (ONNX_ENV.wasm.wasmPaths);

        // Load both in parallel; the .mjs blob URL is only kept if wasmBinary succeeded.
        // ORT only sets locateFile when wasmBinary is provided (onnxruntime PR https://github.com/microsoft/onnxruntime/pull/27411), which
        // prevents new URL(fileName, import.meta.url) from failing inside a blob URL factory.
        let wasmBinaryLoaded = false;
        await Promise.all([
            // Load and cache the WASM binary
            urls.wasm && !isBlobURL(urls.wasm)
                ? (async () => {
                      try {
                          const wasmBinary = await loadWasmBinary(toAbsoluteURL(urls.wasm));
                          if (wasmBinary) {
                              ONNX_ENV.wasm.wasmBinary = wasmBinary;
                              wasmBinaryLoaded = true;
                          }
                      } catch (err) {
                          logger.warn('Failed to pre-load WASM binary:', err);
                      }
                  })()
                : Promise.resolve(),

            // Load and cache the WASM factory as a blob URL
            urls.mjs && !isBlobURL(urls.mjs)
                ? (async () => {
                      try {
                          const wasmFactoryBlob = await loadWasmFactory(toAbsoluteURL(urls.mjs));
                          if (wasmFactoryBlob) {
                              // @ts-ignore
                              ONNX_ENV.wasm.wasmPaths.mjs = wasmFactoryBlob;
                          }
                      } catch (err) {
                          logger.warn('Failed to pre-load WASM factory:', err);
                      }
                  })()
                : Promise.resolve(),
        ]);

        // If wasmBinary failed to load, revert wasmPaths.mjs to the original URL (factory can only be loaded from blob if ONNX_ENV.wasm.wasmBinary is set. @see ORT PR #27411)
        if (!wasmBinaryLoaded) {
            // @ts-ignore
            ONNX_ENV.wasm.wasmPaths.mjs = urls.mjs;
        }
    })();

    return wasmLoadPromise;
}

/**
 * Create an ONNX inference session.
 * @param {Uint8Array|string} buffer_or_path The ONNX model buffer or path.
 * @param {import('onnxruntime-common').InferenceSession.SessionOptions} session_options ONNX inference session options.
 * @param {Object} session_config ONNX inference session configuration.
 * @returns {Promise<import('onnxruntime-common').InferenceSession & { config: Object }>} The ONNX inference session.
 */
export async function createInferenceSession(buffer_or_path, session_options, session_config) {
    await ensureWasmLoaded();
    const logSeverityLevel = getOnnxLogSeverityLevel(env.logLevel ?? LogLevel.WARNING);
    const load = () =>
        InferenceSession.create(buffer_or_path, {
            // Set default log severity level, but allow overriding through session options
            logSeverityLevel,
            ...session_options,
        });
    const session = await (apis.IS_WEB_ENV ? serializeOn(webInitChain, load, (next) => (webInitChain = next)) : load());
    session.config = session_config;
    return session;
}

/**
 * Run `fn` after every earlier call queued on `chain` has settled, and hand the caller
 * `fn`'s own result.
 *
 * The chain exists to serialize WASM/WebGPU work, so it must always advance. Chaining
 * `chain.then(fn)` and storing that back would make the chain itself reject the moment
 * one call failed; `.then(fn)` on a rejected promise skips `fn` entirely and forwards
 * the old error, so a single failed session creation broke every later one in the
 * process. The stored chain is therefore `result.then(noop, noop)`: a `Promise<void>` that
 * settles when this call settles but never rejects, so the next call always runs. The
 * caller still receives `result` itself, with its own value or rejection.
 * @template T
 * @param {Promise<any>} chain The current serialization chain.
 * @param {() => Promise<T>} fn The work to run once the chain has settled.
 * @param {(next: Promise<void>) => void} setChain Stores the advanced chain.
 * @returns {Promise<T>} The result of `fn` for this call.
 */
function serializeOn(chain, fn, setChain) {
    const result = chain.then(fn);
    const noop = () => {};
    setChain(result.then(noop, noop));
    return result;
}

/**
 * Currently, Transformers.js doesn't support simultaneous execution of sessions in WASM/WebGPU.
 * For this reason, we need to chain the inference calls (otherwise we get "Error: Session already started").
 * @type {Promise<any>}
 */
let webInferenceChain = Promise.resolve();

/**
 * Run an inference session.
 * @param {import('onnxruntime-common').InferenceSession} session The ONNX inference session.
 * @param {Record<string, import('onnxruntime-common').Tensor>} ortFeed The input tensors.
 * @param {Record<string, import('onnxruntime-common').Tensor|null>} [ortFetches] Optional pre-allocated
 *   output tensors. Outputs mapped to a tensor are written into it, outputs mapped to `null`
 *   are allocated by ONNX Runtime as usual.
 * @returns {Promise<Record<string, import('onnxruntime-common').Tensor>>} The output tensors.
 */
export async function runInferenceSession(session, ortFeed, ortFetches = undefined) {
    const run = () => (ortFetches ? session.run(ortFeed, ortFetches) : session.run(ortFeed));
    return apis.IS_WEB_ENV ? serializeOn(webInferenceChain, run, (next) => (webInferenceChain = next)) : run();
}

/** Bytes per element for the data types that may appear as model cache states (see `StaticCache`). */
const GPU_TENSOR_BYTES_PER_ELEMENT = Object.freeze({
    float16: 2,
    float32: 4,
    int32: 4,
    uint32: 4,
});

/**
 * Allocate a zero-initialized WebGPU-buffer ONNX tensor.
 *
 * @param {string} dataType The tensor data type.
 * @param {number[]} dims The tensor dimensions.
 * @returns {Promise<{tensor: import('onnxruntime-common').Tensor, gpuBuffer: import('onnxruntime-common').Tensor.GpuBufferType}>}
 */
export async function createGpuBufferTensor(dataType, dims) {
    const device = await ONNX_ENV?.webgpu?.device;
    if (!device) {
        throw new Error("No WebGPU device available. GPU-buffer tensors require the 'webgpu' device in the browser.");
    }
    const bytesPerElement = GPU_TENSOR_BYTES_PER_ELEMENT[dataType];
    if (!bytesPerElement) {
        throw new Error(
            `Unsupported data type for a GPU-buffer tensor: '${dataType}'. ` +
                `Supported types: ${Object.keys(GPU_TENSOR_BYTES_PER_ELEMENT).join(', ')}.`,
        );
    }
    const numElements = dims.reduce((a, b) => a * b, 1);
    const byteLength = Math.ceil((numElements * bytesPerElement) / 16) * 16; // 16-byte aligned
    // A larger buffer could be created, but not bound, so every run using it would fail.
    const maxByteLength = device.limits.maxStorageBufferBindingSize;
    if (byteLength > maxByteLength) {
        throw new Error(
            `Failed to allocate a GPU buffer of ${byteLength} bytes: the device only supports storage buffers ` +
                `of up to ${maxByteLength} bytes (\`maxStorageBufferBindingSize\`).`,
        );
    }

    // `createBuffer` does not throw if the allocation fails: it returns an invalid buffer
    // and reports the error to the error scopes.
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    let gpuBuffer, scopes;
    try {
        gpuBuffer = device.createBuffer({
            size: byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
    } finally {
        // Popped right away (innermost first), so that the scopes only cover this call.
        scopes = [device.popErrorScope(), device.popErrorScope()];
    }
    try {
        const [outOfMemory, validation] = await Promise.all(scopes);
        const error = outOfMemory ?? validation;
        if (error) {
            throw new Error(
                `Failed to allocate a GPU buffer of ${byteLength} bytes ` +
                    `(${outOfMemory ? 'out of memory' : 'validation error'}): ${error.message}`,
            );
        }
        const tensor = /** @type {any} */ (ONNX.Tensor).fromGpuBuffer(gpuBuffer, { dataType, dims });
        return { tensor, gpuBuffer };
    } catch (e) {
        gpuBuffer.destroy();
        throw e;
    }
}

/**
 * Check if an object is an ONNX tensor.
 * @param {any} x The object to check
 * @returns {boolean} Whether the object is an ONNX tensor.
 */
export function isONNXTensor(x) {
    return x instanceof Tensor;
}
/** @type {import('onnxruntime-common').Env} */
const ONNX_ENV = ONNX?.env;

/**
 * Check if ONNX's WASM backend is being proxied.
 * @returns {boolean} Whether ONNX's WASM backend is being proxied.
 */
export function isONNXProxy() {
    // TODO: Update this when allowing non-WASM backends.
    return ONNX_ENV?.wasm?.proxy;
}

if (ONNX_ENV) {
    if (ONNX_ENV.wasm) {
        // Initialize wasm backend with suitable default settings.

        // (Optional) Set path to wasm files. This will override the default path search behavior of onnxruntime-web.
        // By default, we only do this if we are not in a service worker and the wasmPaths are not already set.
        if (
            // @ts-ignore Cannot find name 'ServiceWorkerGlobalScope'.ts(2304)
            !(typeof ServiceWorkerGlobalScope !== 'undefined' && self instanceof ServiceWorkerGlobalScope) &&
            ONNX_ENV.versions?.web &&
            !ONNX_ENV.wasm.wasmPaths
        ) {
            const wasmPathPrefix = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ONNX_ENV.versions.web}/dist/`;

            let wasmPathSuffix = '.asyncify'; // Default to asyncify WASM build
            if (apis.IS_SAFARI_BELOW_26 && !apis.IS_WEBGPU_AVAILABLE) {
                // Disable asyncify for Safari below 26 when WebGPU is not available
                wasmPathSuffix = '';
            }

            ONNX_ENV.wasm.wasmPaths = {
                mjs: `${wasmPathPrefix}ort-wasm-simd-threaded${wasmPathSuffix}.mjs`,
                wasm: `${wasmPathPrefix}ort-wasm-simd-threaded${wasmPathSuffix}.wasm`,
            };
        }

        // Users may wish to proxy the WASM backend to prevent the UI from freezing,
        // However, this is not necessary when using WebGPU, so we default to false.
        ONNX_ENV.wasm.proxy = false;
    }

    if (ONNX_ENV.webgpu) {
        ONNX_ENV.webgpu.powerPreference = 'high-performance';
    }

    /**
     * A function to map Transformers.js log levels to ONNX Runtime log severity
     * levels, and set the log level environment variable in ONNX Runtime.
     * @param {number} logLevel The log level to set.
     */
    function setLogLevel(logLevel) {
        const severityLevel = getOnnxLogSeverityLevel(logLevel);
        ONNX_ENV.logLevel = ONNX_LOG_LEVEL_NAMES[severityLevel];
    }

    // Set the initial log level to be the default Transformers.js log level.
    setLogLevel(env.logLevel ?? LogLevel.WARNING);

    // Expose ONNX environment variables to `env.backends.onnx`
    env.backends.onnx = {
        ...ONNX_ENV,
        setLogLevel,
        getSupportedDevices,
    };
}
