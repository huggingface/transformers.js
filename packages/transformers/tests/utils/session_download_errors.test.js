import { spawnSync } from "child_process";

const SESSION_URL = new URL("../../src/models/session.js", import.meta.url).href;
const ENV_URL = new URL("../../src/env.js", import.meta.url).href;

/**
 * Run `constructSessions` in a plain Node process with both downloads failing, so that an
 * unhandled rejection ends the process as it would for a user.
 */
const run = (modelDelay, dataDelay) => {
  const script = `
    import { constructSessions } from ${JSON.stringify(SESSION_URL)};
    import { env } from ${JSON.stringify(ENV_URL)};

    env.allowLocalModels = false;
    env.useFSCache = false;
    env.useBrowserCache = false;
    env.fetch = (url) => {
      const isData = String(url).endsWith(".onnx_data");
      return new Promise((_, reject) =>
        setTimeout(() => reject(new Error(isData ? "data failed" : "model failed")), isData ? ${dataDelay} : ${modelDelay}),
      );
    };

    try {
      await constructSessions("org/model", { model: "model" }, { device: "cpu", dtype: "fp32", use_external_data_format: true });
    } catch (error) {
      console.log("caught: " + error.message);
    }
    setTimeout(() => console.log("survived"), ${Math.max(modelDelay, dataDelay) + 100});
  `;
  return spawnSync(process.execPath, ["--input-type=module", "--eval", script], { encoding: "utf8" });
};

describe("constructSessions download failures", () => {
  it.each([
    ["model file", 10, 100, "model failed"],
    ["external data", 100, 10, "data failed"],
  ])("reports the %s error when it comes first, and survives the second", (_, modelDelay, dataDelay, first) => {
    const { status, stdout, stderr } = run(modelDelay, dataDelay);
    expect(stderr).not.toContain("failed");
    expect(stdout).toContain(`caught: `);
    expect(stdout).toContain(first);
    expect(stdout).toContain("survived");
    expect(status).toBe(0);
  });
});
