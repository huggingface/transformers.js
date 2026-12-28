import { jest } from "@jest/globals";

const ORT_SYMBOL = Symbol.for("onnxruntime");
const createRequireMock = jest.fn();

describe("onnx-node conditional loading", () => {
  const originalOrt = globalThis[ORT_SYMBOL];

  beforeEach(() => {
    jest.resetModules();
    createRequireMock.mockReset();
  });

  afterEach(() => {
    if (originalOrt === undefined) {
      delete globalThis[ORT_SYMBOL];
    } else {
      globalThis[ORT_SYMBOL] = originalOrt;
    }
  });

  it("skips loading onnxruntime-node when globalThis[Symbol.for('onnxruntime')] is set", async () => {
    const create = jest.fn();
    globalThis[ORT_SYMBOL] = {
      env: { wasm: {} },
      InferenceSession: { create },
      Tensor: class {},
    };

    jest.unstable_mockModule("node:module", () => ({
      createRequire: createRequireMock,
    }));
    jest.unstable_mockModule("../../src/env.js", () => ({
      env: { backends: { onnx: {} }, useWasmCache: false, logLevel: undefined },
      apis: {
        IS_NODE_ENV: true,
        IS_WEB_ENV: false,
        IS_WEBNN_AVAILABLE: false,
        IS_WEBGPU_AVAILABLE: false,
        IS_DENO_WEB_RUNTIME: false,
        IS_SAFARI_BELOW_26: false,
      },
      LogLevel: { WARNING: 2 },
    }));

    const { default: onnxNode } = await import("../../src/backends/onnx-node.js");
    expect(onnxNode).toBeNull();
    expect(createRequireMock).not.toHaveBeenCalled();

    const { createInferenceSession } = await import("../../src/backends/onnx.js");
    create.mockResolvedValue({ run: async () => ({}) });
    await expect(createInferenceSession("pinned", {}, {})).resolves.toBeDefined();
    expect(create).toHaveBeenCalledTimes(1);
  });

  it("skips loading onnxruntime-node when not in Node environment", async () => {
    delete globalThis[ORT_SYMBOL];

    jest.unstable_mockModule("node:module", () => ({
      createRequire: createRequireMock,
    }));
    jest.unstable_mockModule("../../src/env.js", () => ({
      env: { backends: { onnx: {} }, useWasmCache: false, logLevel: undefined },
      apis: {
        IS_NODE_ENV: false,
        IS_WEB_ENV: true,
        IS_WEBNN_AVAILABLE: false,
        IS_WEBGPU_AVAILABLE: false,
        IS_DENO_WEB_RUNTIME: false,
        IS_SAFARI_BELOW_26: false,
      },
      LogLevel: { WARNING: 2 },
    }));

    const { default: onnxNode } = await import("../../src/backends/onnx-node.js");
    expect(onnxNode).toBeNull();
    expect(createRequireMock).not.toHaveBeenCalled();
  });
});
