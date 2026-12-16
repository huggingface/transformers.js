import { jest } from "@jest/globals";

// Regression tests for https://github.com/huggingface/transformers.js/issues/1806:
// auxiliary operator sessions (TensorOpRegistry) must not fall back to ORT's
// default provider list in web environments (which may probe a GPU adapter even
// when the main model is pinned to WASM). The registry is internal: its
// session_options are read when each operator session is created.

jest.unstable_mockModule("../../src/backends/onnx.js", () => ({
  createInferenceSession: jest.fn(async () => ({ run: async (feed) => feed })),
  runInferenceSession: jest.fn(async (session, ortFeed) => ortFeed),
  isONNXProxy: jest.fn(() => false),
  deviceToExecutionProviders: jest.fn(() => ["wasm"]),
  // default mirrors the real backend for non-Web selections (native/injected): empty
  AUX_SESSION_OPTIONS: {},
  // minimal stub: utils/tensor.js only needs these bindings at import time,
  // and these tests never construct real tensors
  Tensor: class {},
  isONNXTensor: (x) => x instanceof Error,
}));

describe("TensorOpRegistry.session_options", () => {
  it("stays empty in non-web environments (native defaults unchanged)", async () => {
    const { TensorOpRegistry } = await import("../../src/ops/registry.js");
    expect(TensorOpRegistry.session_options).toEqual({});
  });

  it("pins auxiliary sessions to WASM in the official web runtime", async () => {
    // session_options is initialized at class-evaluation time from the
    // backend selection, so a web-backend instance needs a fresh module registry.
    jest.resetModules();
    // built-in Web selection: the bundled onnxruntime-web backend exports WASM defaults
    jest.unstable_mockModule("../../src/backends/onnx.js", () => ({
      createInferenceSession: jest.fn(async () => ({ run: async (feed) => feed })),
      runInferenceSession: jest.fn(async (session, ortFeed) => ortFeed),
      isONNXProxy: jest.fn(() => false),
      AUX_SESSION_OPTIONS: Object.freeze({ executionProviders: ["wasm"] }),
      Tensor: class {},
      isONNXTensor: (x) => x instanceof Error,
    }));
    // official runtime: the backend module populated `env.backends.onnx` (incl. wasm settings)
    jest.unstable_mockModule("../../src/env.js", () => ({
      apis: Object.freeze({ IS_WEB_ENV: true, IS_BROWSER_ENV: true }),
      env: { backends: { onnx: { wasm: {} } } },
    }));
    const { TensorOpRegistry } = await import("../../src/ops/registry.js");
    expect(TensorOpRegistry.session_options).toEqual({ executionProviders: ["wasm"] });

    const { createInferenceSession } = await import("../../src/backends/onnx.js");
    await TensorOpRegistry.matmul;
    expect(createInferenceSession).toHaveBeenCalled();
    expect(createInferenceSession.mock.calls[0][1]).toEqual({ executionProviders: ["wasm"] });
  }, 2000);

  it("keeps empty options for an injected runtime that exposes env.wasm", async () => {
    // Regression for the review on PR #1807: ORT envs expose `wasm` settings in
    // every runtime (and the backend re-exports them via `env.backends.onnx`),
    // so presence of `env.backends.onnx.wasm` must NOT flip the default. The
    // registry mirrors the backend's built-in selection instead: an injected
    // runtime (or native) yields empty options regardless of `env.wasm`.
    jest.resetModules();
    // injected runtime: the real onnx.js selects `globalThis[Symbol.for('onnxruntime')]`,
    // so AUX_SESSION_OPTIONS stays empty even though the injected env exposes wasm
    jest.unstable_mockModule("../../src/backends/onnx.js", () => ({
      createInferenceSession: jest.fn(async () => ({ run: async (feed) => feed })),
      runInferenceSession: jest.fn(async (session, ortFeed) => ortFeed),
      isONNXProxy: jest.fn(() => false),
      AUX_SESSION_OPTIONS: Object.freeze({}),
      Tensor: class {},
      isONNXTensor: (x) => x instanceof Error,
    }));
    jest.unstable_mockModule("../../src/env.js", () => ({
      apis: Object.freeze({ IS_WEB_ENV: true, IS_BROWSER_ENV: true }),
      env: { backends: { onnx: { wasm: { proxy: false } } } },
    }));
    const { TensorOpRegistry } = await import("../../src/ops/registry.js");
    expect(TensorOpRegistry.session_options).toEqual({});

    const { createInferenceSession } = await import("../../src/backends/onnx.js");
    await TensorOpRegistry.matmul;
    expect(createInferenceSession).toHaveBeenCalled();
    expect(createInferenceSession.mock.calls.at(-1)[1]).toEqual({});
  }, 2000);

  it("reads session_options when each operator session is created", async () => {
    // internal behavior, not a public override surface: a change to
    // session_options only affects operators that are not yet initialised
    const { TensorOpRegistry } = await import("../../src/ops/registry.js");
    const original = TensorOpRegistry.session_options;
    try {
      TensorOpRegistry.session_options = { executionProviders: ["webgpu"] };
      await TensorOpRegistry.slice;
      const { createInferenceSession } = await import("../../src/backends/onnx.js");
      expect(createInferenceSession).toHaveBeenCalled();
      expect(createInferenceSession.mock.calls.at(-1)[1]).toEqual({ executionProviders: ["webgpu"] });
    } finally {
      TensorOpRegistry.session_options = original;
    }
  }, 2000);
});
