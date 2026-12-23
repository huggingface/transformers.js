import { jest } from "@jest/globals";
import * as onnx from "../../src/backends/onnx.js";
import * as loader from "../../src/utils/model-loader.js";

const create = jest.fn();
const graph = jest.fn();
const sidecars = jest.fn();
const proxy = jest.fn();
jest.unstable_mockModule("../../src/backends/onnx.js", () => ({
  ...onnx,
  createInferenceSession: create,
  deviceToExecutionProviders: (device) => [device],
  isONNXProxy: proxy,
}));
jest.unstable_mockModule("../../src/utils/model-loader.js", () => ({
  ...loader,
  getCoreModelFile: graph,
  getModelDataFiles: sidecars,
}));
const { constructSessions } = await import("../../src/models/session.js");

beforeEach(() => {
  jest.resetAllMocks();
  graph.mockImplementation(async (_, name) => name);
  sidecars.mockResolvedValue([]);
});

describe("constructSessions", () => {
  const load = () => constructSessions("test", { first: "a", second: "b" }, { dtype: "fp32" });

  it.each(["success", "absent", "rejects"])("waits for a late sibling and preserves the load error when release is %s", async (mode) => {
    const failure = new Error("load failed");
    const release = jest.fn();
    if (mode === "rejects") release.mockRejectedValue(new Error("release failed"));
    let finish;
    create.mockRejectedValueOnce(failure).mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    const result = load().catch((error) => error);
    const settled = jest.fn();
    result.then(settled);
    await new Promise(setImmediate);
    expect(settled).not.toHaveBeenCalled();
    finish(mode === "absent" ? {} : { release });
    expect(await result).toBe(failure);
    expect(release).toHaveBeenCalledTimes(mode === "absent" ? 0 : 1);
  });

  it("waits for every successful session to be released even when one release throws", async () => {
    const failure = new Error("load failed");
    const releaseEarly = jest.fn(() => { throw new Error("release failed"); });
    let finishLoad, finishRelease;
    const late = new Promise((resolve) => { finishLoad = resolve; });
    const cleanup = new Promise((resolve) => { finishRelease = resolve; });
    const releaseLate = jest.fn(() => cleanup);
    create.mockResolvedValueOnce({ release: releaseEarly }).mockRejectedValueOnce(failure).mockReturnValueOnce(late);

    const result = constructSessions("test", { early: "a", failed: "b", late: "c" }, { dtype: "fp32" });
    const settled = jest.fn();
    result.then(settled, settled);
    await new Promise(setImmediate);
    finishLoad({ release: releaseLate });
    await new Promise(setImmediate);
    expect(releaseLate).toHaveBeenCalled();
    expect(settled).not.toHaveBeenCalled();

    finishRelease();
    await expect(result).rejects.toBe(failure);
    expect(releaseEarly).toHaveBeenCalledTimes(1);
    expect(releaseLate).toHaveBeenCalledTimes(1);
  });

  it("reports the first declared failure even if it finishes last", async () => {
    create.mockImplementationOnce(() => new Promise((_, reject) => setImmediate(reject, new Error("first"))))
      .mockRejectedValueOnce(new Error("second"));
    await expect(load()).rejects.toThrow("first");
  });

  it("observes both graph and sidecar failures", async () => {
    graph.mockRejectedValueOnce(new Error("graph"));
    sidecars.mockRejectedValueOnce(new Error("sidecar"));
    await expect(constructSessions("test", { model: "model" }, { dtype: "fp32" })).rejects.toThrow("graph");
    expect(create).not.toHaveBeenCalled();
  });
});
