import { execFileSync } from "node:child_process";
import semver from "semver";
import pkg from "../packages/transformers/package.json" with { type: "json" };

export function selectTag(version, prerelease, tags) {
  const release = semver.parse(version);
  if (!release) throw new Error(`Invalid package version: ${version}`);
  if (release.prerelease.length) return "next";
  if (prerelease) throw new Error(`GitHub prereleases require a prerelease version, got ${version}`);

  const latest = semver.parse(tags.latest);
  if (!latest || latest.prerelease.length) throw new Error(`Expected a stable npm latest, got ${tags.latest}`);
  if (semver.gte(release, latest)) return "latest";

  const tag = `maintenance-${release.major}.${release.minor}`;
  if (Object.hasOwn(tags, tag) && semver.gt(tags[tag], release)) {
    throw new Error(`Refusing to move ${tag} backwards from ${tags[tag]} to ${version}`);
  }
  return tag;
}

if (import.meta.main) {
  const { GITHUB_REF_NAME, PRERELEASE } = process.env;
  if (GITHUB_REF_NAME !== pkg.version) throw new Error(`Release tag ${GITHUB_REF_NAME} must match package version ${pkg.version}`);
  const tags = JSON.parse(execFileSync("npm", ["view", pkg.name, "dist-tags", "--json"], { encoding: "utf8" }));
  console.log(`NPM_TAG=${selectTag(pkg.version, PRERELEASE === "true", tags)}`);
}
