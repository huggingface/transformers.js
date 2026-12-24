import { jest } from "@jest/globals";

// Unit tests for the real backend selection in src/backends/onnx.js:
// AUX_SESSION_OPTIONS must key off the built-in Web selection
// (bundled onnxruntime-web) and stay empty for native and injected runtimes,
// even though ONNX Runtime envs expose `wasm` settings in every runtime.
// Regression coverage for the review on PR #1807.

const ORT_SYMBOL = Symbol.for("onnxruntime");

// jest.resetModules() clears the module registry but leaves unstable_mockModule
// registrations in place, so every case resets the registry and unregisters the
// Web-env and ORT-web mocks it does not use BEFORE importing the selector
// (otherwise a leaked Web mock re-evaluates the selection with ['wasm']).
beforeEach(() => {
  jest.resetModules();
  jest.unstable_unmockModule("onnxruntime-web/webgpu");
  jest.unstable_unmockModule("../../src/env.js");
  delete globalThis[ORT_SYMBOL];
});

describe("AUX_SESSION_OPTIONS (real backend selection)", () => {
  it("stays empty under Node (native defaults unchanged)", async () => {
    const { AUX_SESSION_OPTIONS } = await import("../../src/backends/onnx.js");
    expect(AUX_SESSION_OPTIONS).toEqual({});
  });

  it("stays empty when a runtime injects its own ONNX object (even one exposing env.wasm)", async () => {
    globalThis[ORT_SYMBOL] = {
      InferenceSession: class {},
      env: { wasm: { proxy: false }, logLevel: "warning" },
    };
    const { AUX_SESSION_OPTIONS } = await import("../../src/backends/onnx.js");
    expect(AUX_SESSION_OPTIONS).toEqual({});
  });

  it("stays empty when the injected runtime IS the bundled onnxruntime-web module (no load-time crash)", async () => {
    // Repro from the PR review: `globalThis[Symbol.for('onnxruntime')] =
    // await import('onnxruntime-web/webgpu')` before importing the library.
    // The injected namespace is then the same module instance the backend
    // bundles, so the options must be assigned only inside the bundled Web
    // selection branch, never from a general constructor.
    // ORT mock mounted before the import, removed again by beforeEach.
    jest.unstable_mockModule("onnxruntime-web/webgpu", () => ({
      InferenceSession: class {},
      env: { wasm: { proxy: false }, logLevel: "warning" },
    }));
    globalThis[ORT_SYMBOL] = await import("onnxruntime-web/webgpu");
    const { AUX_SESSION_OPTIONS } = await import("../../src/backends/onnx.js");
    expect(AUX_SESSION_OPTIONS).toEqual({});
  });

  it("pins WASM when the bundled onnxruntime-web backend is selected", async () => {
    // web selection: not Node (mocked apis), no injected ONNX object
    // Web-env mock mounted before the import, removed again by beforeEach.
    jest.unstable_mockModule("../../src/env.js", () => {
      const LogLevel = { DEBUG: 10, INFO: 20, WARNING: 30, ERROR: 40, FATAL: 50 };
      return {
        LogLevel,
        apis: Object.freeze({ IS_WEB_ENV: true, IS_BROWSER_ENV: true }),
        env: {
          logLevel: 30,
          backends: { onnx: { wasm: {} } },
        },
      };
    });
    const { AUX_SESSION_OPTIONS } = await import("../../src/backends/onnx.js");
    expect(AUX_SESSION_OPTIONS).toEqual({ executionProviders: ["wasm"] });
  });
});
