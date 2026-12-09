import { jest } from "@jest/globals";

// The ONNX runtime is mocked, so that creating a session fails with a chosen error.
const create = jest.fn();
jest.unstable_mockModule("../../src/backends/onnx-node.js", () => ({
  default: { env: {}, InferenceSession: { create }, Tensor: class {} },
}));

// A buffer that reports the given size, without allocating it.
const buffer_of = (bytes) => Object.defineProperty(new Uint8Array(new ArrayBuffer(8)), "byteLength", { value: bytes });

// The model files are mocked: each test sets the model file and its external data files.
let model_file;
let external_data;
jest.unstable_mockModule("../../src/utils/model-loader.js", () => ({
  getCoreModelFile: async () => model_file,
  getModelDataFiles: async () => external_data,
  resolveExternalDataFormat: () => false,
  getExternalDataChunkNames: () => [],
}));

const { constructSessions } = await import("../../src/models/session.js");

const load = (dtype = "fp32") => constructSessions("model", { model: "encoder_model" }, { device: "cpu", dtype });

const BAD_ALLOC = "Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc";
const SUGGESTION = "Check whether the model provides a smaller export, for example with a different dtype. ";

describe("constructSessions", () => {
  beforeEach(() => {
    model_file = buffer_of(1.5e9);
    external_data = [];
  });

  it.each([BAD_ALLOC, "Can't create a session. failed to allocate a buffer of size 1181496152."])("says which model file did not fit into memory: %s", async (message) => {
    const original = new Error(message);
    create.mockRejectedValueOnce(original);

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
    create.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32", 1.66 GB including external data) on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
  });

  it.each([
    ["an external data file is a path", () => (external_data = ["encoder_model.onnx_data"])],
    ["the model file is a path", () => (model_file = "/models/encoder_model.onnx")],
  ])("leaves out the size if %s", async (_, setup) => {
    setup();
    create.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32") on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
  });

  it("gives the size of a small model in MB", async () => {
    model_file = buffer_of(4e6);
    create.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32", 4.0 MB) on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
  });

  it("gives the size from before the runtime transferred the buffers to a worker", async () => {
    model_file = new Uint8Array(1e7);
    external_data = [{ path: "encoder_model.onnx_data", data: new Uint8Array(2e7) }];
    create.mockImplementationOnce(async (buffer, options) => {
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
    create.mockRejectedValueOnce(new Error(BAD_ALLOC));

    const error = await load("q8").catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "q8", 1.50 GB) on the configured device "cpu". ' + SUGGESTION + `Original error: ${BAD_ALLOC}`);
    expect(error.message.match(/q8|fp16/g)).toEqual(["q8"]);
  });

  it("rethrows other errors unchanged", async () => {
    const original = new Error("Can't create a session. Invalid model");
    create.mockRejectedValueOnce(original);

    await expect(load()).rejects.toBe(original);
  });
});
