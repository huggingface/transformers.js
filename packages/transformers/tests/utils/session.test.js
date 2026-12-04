import { jest } from "@jest/globals";

// The ONNX runtime is mocked, so that creating a session fails with a chosen error.
const create = jest.fn();
jest.unstable_mockModule("../../src/backends/onnx-node.js", () => ({
  default: { env: {}, InferenceSession: { create }, Tensor: class {} },
}));

// A model file of 1.5 GB, without allocating it.
const modelBuffer = new Uint8Array(new ArrayBuffer(8));
Object.defineProperty(modelBuffer, "byteLength", { value: 1.5e9 });
jest.unstable_mockModule("../../src/utils/model-loader.js", () => ({
  getCoreModelFile: async () => modelBuffer,
  getModelDataFiles: async () => [],
  resolveExternalDataFormat: () => false,
  getExternalDataChunkNames: () => [],
}));

const { constructSessions } = await import("../../src/models/session.js");

const load = () => constructSessions("model", { model: "encoder_model" }, { device: "cpu", dtype: "fp32" });

describe("constructSessions", () => {
  it.each(["Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc", "Can't create a session. failed to allocate a buffer of size 1181496152."])("says which model file did not fit into memory: %s", async (message) => {
    const original = new Error(message);
    create.mockRejectedValueOnce(original);

    const error = await load().catch((e) => e);
    expect(error.message).toBe('Not enough memory to load the "encoder_model" model (dtype "fp32", 1.50 GB) on device "cpu". ' + 'Try a dtype with smaller weights, such as "fp16" or "q8", if the model provides one. ' + `Original error: ${message}`);
    expect(error.cause).toBe(original);
  });

  it("rethrows other errors unchanged", async () => {
    const original = new Error("Can't create a session. Invalid model");
    create.mockRejectedValueOnce(original);

    await expect(load()).rejects.toBe(original);
  });
});
