import { execFileSync } from "node:child_process";
import pkg from "../packages/transformers/package.json" with { type: "json" };

function parseVersion(version) {
  if (typeof version !== "string") return null;
  const match = /^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+([0-9A-Za-z.-]+))?$/.exec(version);
  if (!match) return null;
  const [, major, minor, patch, prerelease, build] = match;
  const numbers = [major, minor, patch];
  if (numbers.some((n) => /^0\d/.test(n) || !Number.isSafeInteger(Number(n)))) return null;
  // Only numeric prerelease identifiers forbid leading zeros. Build metadata does not affect ordering.
  if (prerelease?.split(".").some((id) => !id || /^0\d+$/.test(id)) || build?.split(".").includes("")) return null;
  return { major: Number(major), minor: Number(minor), patch: Number(patch), prerelease };
}

function compareStable(a, b) {
  return a.major - b.major || a.minor - b.minor || a.patch - b.patch;
}

export function selectTag(version, prerelease, tags, versions) {
  const release = parseVersion(version);
  if (!release) throw new Error(`Invalid package version: ${version}`);
  if (release.prerelease) return "next";
  if (prerelease) throw new Error(`GitHub prereleases require a prerelease version, got ${version}`);

  const latest = parseVersion(tags.latest);
  if (!latest || latest.prerelease) throw new Error(`Expected a stable npm latest, got ${tags.latest}`);
  if (compareStable(release, latest) >= 0) return "latest";

  const tag = `maintenance-${release.major}.${release.minor}`;
  // A newer patch may have shipped under latest before this maintenance tag existed.
  if (!Array.isArray(versions) || !versions.length) throw new Error("Missing npm version history");
  for (const published of versions) {
    const prior = parseVersion(published);
    if (!prior || prior.prerelease || prior.major !== release.major || prior.minor !== release.minor) continue;
    if (prior.patch > release.patch) {
      throw new Error(`Refusing to set ${tag} to ${version}: newer patch ${published} already published`);
    }
  }
  if (Object.hasOwn(tags, tag)) {
    const current = parseVersion(tags[tag]);
    if (!current || current.prerelease) throw new Error(`Expected a stable npm ${tag}, got ${tags[tag]}`);
    if (compareStable(current, release) > 0) throw new Error(`Refusing to move ${tag} backwards from ${tags[tag]} to ${version}`);
  }
  return tag;
}

if (import.meta.main) {
  const { GITHUB_REF_NAME, PRERELEASE } = process.env;
  if (GITHUB_REF_NAME !== pkg.version) throw new Error(`Release tag ${GITHUB_REF_NAME} must match package version ${pkg.version}`);
  const metadata = execFileSync("npm", ["view", pkg.name, "dist-tags", "versions", "--json"], { encoding: "utf8" });
  const { "dist-tags": tags, versions } = JSON.parse(metadata);
  console.log(`NPM_TAG=${selectTag(pkg.version, PRERELEASE === "true", tags, versions)}`);
}
