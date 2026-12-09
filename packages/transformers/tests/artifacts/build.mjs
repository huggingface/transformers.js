import { execSync } from "node:child_process";

// Jest runs this once when at least one artifact suite is selected, including by file path.
export default function buildArtifacts() {
  execSync("pnpm build", { cwd: new URL("../../", import.meta.url), stdio: "inherit" });
}
