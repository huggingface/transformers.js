// Guards for tests that consume BUILD ARTIFACTS instead of source (#1985).
//
// `browser_artifacts.test.js` runs against dist/ bundles and
// `types.test.js` compiles against the declarations typegen emits into
// types/. CI always builds first, but locally those directories may be
// missing or left over from an older build, in which case the suites
// would quietly exercise stale output. These helpers fail fast with the
// command that fixes the situation.

import { existsSync, readdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const PACKAGE_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");

/** Newest mtime among the package's source files (src/**). */
function newestSourceMtime(dir, newest = 0) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) newest = Math.max(newest, newestSourceMtime(full, newest));
    else if (/\.(?:js|mjs|cjs|ts)$/.test(name)) newest = Math.max(newest, st.mtimeMs);
  }
  return newest;
}

/**
 * Asserts the given generated artifact is present and not older than the
 * sources it is built from. Throws a Jest-actionable error otherwise.
 *
 * @param {string} relativePath Artifact path relative to the package root
 *   (e.g. "dist/transformers.js" or "types/transformers.d.ts").
 * @param {string} buildCommand The command a contributor should run.
 */
export function assertFreshArtifact(relativePath, buildCommand) {
  const artifact = join(PACKAGE_ROOT, relativePath);
  if (!existsSync(artifact)) {
    throw new Error(`Missing ${relativePath} — this suite consumes built output, not source. ` + `Run \`${buildCommand}\` first, then re-run. (CI builds before testing; locally the directory may never have been generated.)`);
  }
  const artifactMtime = statSync(artifact).mtimeMs;
  const srcMtime = newestSourceMtime(join(PACKAGE_ROOT, "src"));
  if (artifactMtime < srcMtime) {
    throw new Error(`Stale ${relativePath} — it predates a change under src/. This suite would test old output. ` + `Rebuild with \`${buildCommand}\`, then re-run.`);
  }
}
