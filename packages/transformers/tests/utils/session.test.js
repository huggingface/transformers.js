import { jest } from "@jest/globals";
import * as onnx from "../../src/backends/onnx.js";
import * as loader from "../../src/utils/model-loader.js";

const createInferenceSession = jest.fn();
const getCoreModelFile = jest.fn(async () => "model.onnx");
const getModelDataFiles = jest.fn(async () => []);
jest.unstable_mockModule("../../src/backends/onnx.js", () => ({ ...onnx, createInferenceSession }));
jest.unstable_mockModule("../../src/utils/model-loader.js", () => ({ ...loader, getCoreModelFile, getModelDataFiles }));
const { constructSessions } = await import("../../src/models/session.js");

describe("constructSessions", () => {
  it("releases all other sessions if one fails to load", async () => {
    const error = new Error("load failed");
    const loaded = { release: jest.fn() };
    const late = { release: jest.fn().mockRejectedValue(new Error("release failed")) };
    let finish_loading;
    createInferenceSession
      .mockResolvedValueOnce(loaded)
      .mockRejectedValueOnce(error)
      .mockReturnValueOnce(new Promise((resolve) => (finish_loading = resolve)));

    // The error is thrown immediately, without waiting for the last session.
    await expect(constructSessions("test", { loaded: "a", failed: "b", late: "c" }, { dtype: "fp32" })).rejects.toBe(error);

    finish_loading(late);
    await new Promise(setImmediate);
    expect(loaded.release).toHaveBeenCalledTimes(1);
    expect(late.release).toHaveBeenCalledTimes(1);
  });

  it("handles both the model and its external data failing to load", async () => {
    // NOTE: An unhandled rejection would crash the process.
    getCoreModelFile.mockRejectedValueOnce(new Error("model"));
    getModelDataFiles.mockRejectedValueOnce(new Error("external data"));
    await expect(constructSessions("test", { model: "model" }, { dtype: "fp32" })).rejects.toThrow("model");
  });
});

describe("constructSessions out of memory", () => {
  const BAD_ALLOC = "Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc";
  const SUGGESTION = "Check whether the model provides a smaller export, for example with a different dtype. ";

  // A buffer that reports the given size, without allocating it.
  const buffer_of = (bytes) => Object.defineProperty(new Uint8Array(new ArrayBuffer(8)), "byteLength", { value: bytes });

  // Each test sets the model file and its external data files.
  let model_file;
  let external_data;
  beforeEach(() => {
    model_file = buffer_of(1.5e9);
    external_data = [];
  });

  const load = (dtype = "fp32") => {
    getCoreModelFile.mockResolvedValueOnce(model_file);
    getModelDataFiles.mockResolvedValueOnce(external_data);
    return constructSessions("model", { model: "encoder_model" }, { device: "cpu", dtype });
  };

  it.each([BAD_ALLOC, "Can't create a session. failed to allocate a buffer of size 1181496152."])("says which model file did not fit into memory: %s", async (message) => {
    const original = new Error(message);
    createInferenceSession.mockRejectedValueOnce(original);

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32", 1.50 GB) on the configured device "cpu". ' + SUGGESTION + `Original error: ${message}`);
    expect(error.cause).toBe(original);
  });

  it("counts the external data files in the size", async () => {
    model_file = buffer_of(2e5);
    external_data = [
      { path: "encoder_model.onnx_data", data: buffer_of(1.2e9) },
      { path: "encoder_model.onnx_data_1", data: buffer_of(0.46e9) },
    ];
    createInferenceSession.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32", 1.66 GB including external data) on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
  });

  it.each([
    ["an external data file is a path", () => (external_data = ["encoder_model.onnx_data"])],
    ["the model file is a path", () => (model_file = "/models/encoder_model.onnx")],
  ])("leaves out the size if %s", async (_, setup) => {
    setup();
    createInferenceSession.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32") on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
  });

  it("gives the size of a small model in MB", async () => {
    model_file = buffer_of(4e6);
    createInferenceSession.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32", 4.0 MB) on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
  });

  it("gives the size from before the runtime transferred the buffers to a worker", async () => {
    model_file = new Uint8Array(1e7);
    external_data = [{ path: "encoder_model.onnx_data", data: new Uint8Array(2e7) }];
    createInferenceSession.mockImplementationOnce(async (buffer, options) => {
      // Like the WASM proxy, which transfers the buffers before the runtime fails.
      const buffers = [buffer.buffer, ...options.externalData.map((file) => file.data.buffer)];
      structuredClone(buffers, { transfer: buffers });
      throw new Error(BAD_ALLOC);
    });

    const error = await load().catch((e) => e);
    expect(model_file.byteLength).toBe(0);
    expect(external_data[0].data.byteLength).toBe(0);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32", 30.0 MB including external data) on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
  });

  it("does not suggest the dtype that failed", async () => {
    createInferenceSession.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load("q8").catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "q8", 1.50 GB) on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
    expect(error.message.match(/q8|fp16/g)).toEqual(["q8"]);
  });

  it("rethrows other errors unchanged", async () => {
    const original = new Error("Can't create a session. Invalid model");
    createInferenceSession.mockRejectedValueOnce(original);

    await expect(load()).rejects.toBe(original);
  });

  it("still releases the other sessions", async () => {
    const loaded = { release: jest.fn() };
    createInferenceSession.mockResolvedValueOnce(loaded).mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await constructSessions("model", { loaded: "encoder_model", failed: "decoder_model" }, { device: "cpu", dtype: "fp32" }).catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "decoder_model" model (dtype "fp32") on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
    await new Promise(setImmediate);
    expect(loaded.release).toHaveBeenCalledTimes(1);
  });
});
