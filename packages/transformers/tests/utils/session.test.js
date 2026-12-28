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
