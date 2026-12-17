import { jest } from "@jest/globals";

// Which onnxruntime-web build (Asyncify or JSPI) onnx.js points `wasmPaths` at. onnx.js picks its
// defaults on import, so every case imports a fresh copy with its own mocks.

const ORT_SYMBOL = Symbol.for("onnxruntime");
const CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const ASYNCIFY = {
  mjs: `${CDN}ort-wasm-simd-threaded.asyncify.mjs`,
  wasm: `${CDN}ort-wasm-simd-threaded.asyncify.wasm`,
};
const JSPI = {
  mjs: `${CDN}ort-wasm-simd-threaded.jspi.mjs`,
  wasm: `${CDN}ort-wasm-simd-threaded.jspi.wasm`,
};
// Self-hosted Asyncify files, as set by users who start offline.
const OFFLINE = {
  mjs: "/ort/ort-wasm-simd-threaded.asyncify.mjs",
  wasm: "/ort/ort-wasm-simd-threaded.asyncify.wasm",
};

// Node.js has both JSPI APIs, so each case removes the ones it doesn't want and restores them afterwards.
const JSPI_APIS = ["Suspending", "promising"];
const originalDescriptors = Object.fromEntries(JSPI_APIS.map((name) => [name, Object.getOwnPropertyDescriptor(WebAssembly, name)]));

function setJSPIApis({ Suspending, promising }) {
  for (const [name, present] of Object.entries({ Suspending, promising })) {
    if (present) {
      Object.defineProperty(WebAssembly, name, originalDescriptors[name] ?? { value: function () {}, configurable: true, writable: true });
    } else {
      delete WebAssembly[name];
    }
  }
}

/**
 * Import a fresh onnx.js.
 * @param {Object} options
 * @param {boolean} [options.injected] Provide ONNX Runtime through `Symbol.for('onnxruntime')`.
 * @param {Object} [options.wasmPaths] `wasmPaths` already set when onnx.js is imported.
 */
async function importOnnx({ injected = false, wasmPaths } = {}) {
  jest.resetModules();

  const ort = {
    env: { versions: { web: "1.31.1" }, wasm: wasmPaths ? { wasmPaths } : {} },
    InferenceSession: { create: jest.fn(async () => ({})) },
    Tensor: class {},
  };
  if (injected) {
    globalThis[ORT_SYMBOL] = ort;
  }

  const env = { backends: { onnx: {} }, useWasmCache: false, useWasmJSPI: false, logLevel: undefined };
  jest.unstable_mockModule("onnxruntime-web/webgpu", () => ort);
  // onnx-node.js loads the native onnxruntime-node binding on import.
  jest.unstable_mockModule("../../src/backends/onnx-node.js", () => ({ default: {} }));
  // `apis` is frozen, so the web path has to be selected by mocking the module.
  jest.unstable_mockModule("../../src/env.js", () => ({
    env,
    apis: {
      IS_NODE_ENV: false,
      IS_WEB_ENV: true,
      IS_WEBNN_AVAILABLE: false,
      IS_WEBGPU_AVAILABLE: true,
      IS_DENO_WEB_RUNTIME: false,
      IS_SAFARI_BELOW_26: false,
    },
    LogLevel: { WARNING: 2 },
  }));

  const { createInferenceSession } = await import("../../src/backends/onnx.js");
  return { env, ortWasm: ort.env.wasm, createInferenceSession };
}

describe("onnxruntime-web WASM build selection", () => {
  afterEach(() => {
    delete globalThis[ORT_SYMBOL];
    setJSPIApis({ Suspending: true, promising: true });
  });

  it("keeps the Asyncify build when env.useWasmJSPI is not set", async () => {
    setJSPIApis({ Suspending: true, promising: true });
    const { ortWasm, createInferenceSession } = await importOnnx();
    expect(ortWasm.wasmPaths).toEqual(ASYNCIFY);

    await createInferenceSession("model", {}, {});
    expect(ortWasm.wasmPaths).toEqual(ASYNCIFY);
  });

  it("selects the JSPI .mjs and .wasm together when opted in and both JSPI APIs exist", async () => {
    setJSPIApis({ Suspending: true, promising: true });
    const { env, ortWasm, createInferenceSession } = await importOnnx();
    // Set after import, as users do: the selection happens when the first session is created.
    env.useWasmJSPI = true;
    expect(ortWasm.wasmPaths).toEqual(ASYNCIFY);

    await createInferenceSession("model", {}, {});
    expect(ortWasm.wasmPaths).toEqual(JSPI);
  });

  it.each([
    ["WebAssembly.promising", { Suspending: true, promising: false }],
    ["WebAssembly.Suspending", { Suspending: false, promising: true }],
    ["either JSPI API", { Suspending: false, promising: false }],
  ])("keeps the Asyncify build when opted in without %s", async (_, apis) => {
    setJSPIApis(apis);
    const { env, ortWasm, createInferenceSession } = await importOnnx();
    env.useWasmJSPI = true;

    await createInferenceSession("model", {}, {});
    expect(ortWasm.wasmPaths).toEqual(ASYNCIFY);
  });

  it("keeps the old default for an injected ONNX Runtime", async () => {
    setJSPIApis({ Suspending: true, promising: true });
    const { env, ortWasm, createInferenceSession } = await importOnnx({ injected: true });
    env.useWasmJSPI = true;

    await createInferenceSession("model", {}, {});
    expect(ortWasm.wasmPaths).toEqual(ASYNCIFY);
  });

  it("keeps explicit Asyncify paths set after import (users starting offline)", async () => {
    setJSPIApis({ Suspending: true, promising: true });
    const { env, ortWasm, createInferenceSession } = await importOnnx();
    env.useWasmJSPI = true;
    env.backends.onnx.wasm.wasmPaths = { ...OFFLINE };

    await createInferenceSession("model", {}, {});
    expect(ortWasm.wasmPaths).toEqual(OFFLINE);
  });

  it("keeps the default paths when they were edited in place", async () => {
    setJSPIApis({ Suspending: true, promising: true });
    const { env, ortWasm, createInferenceSession } = await importOnnx();
    env.useWasmJSPI = true;
    ortWasm.wasmPaths.wasm = OFFLINE.wasm;

    await createInferenceSession("model", {}, {});
    expect(ortWasm.wasmPaths).toEqual({ mjs: ASYNCIFY.mjs, wasm: OFFLINE.wasm });
  });

  it.each([
    ["an object", { ...OFFLINE }],
    ["a path prefix", "/ort/"],
  ])("keeps wasmPaths set to %s before import", async (_, wasmPaths) => {
    setJSPIApis({ Suspending: true, promising: true });
    const { env, ortWasm, createInferenceSession } = await importOnnx({ wasmPaths });
    env.useWasmJSPI = true;

    await createInferenceSession("model", {}, {});
    expect(ortWasm.wasmPaths).toEqual(wasmPaths);
  });
});
