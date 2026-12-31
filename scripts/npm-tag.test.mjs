import assert from "node:assert/strict";
import test from "node:test";
import { selectTag } from "./npm-tag.mjs";

test("stable releases advance latest in SemVer order", () => {
  assert.equal(selectTag("4.10.0", false, { latest: "4.9.0" }), "latest");
  assert.equal(selectTag("5.0.0", false, { latest: "4.10.1" }), "latest");
  assert.equal(selectTag("4.4.1+build-1", false, { latest: "4.4.1" }), "latest");
  assert.throws(() => selectTag("4.4.1", false, {}), /stable npm latest/);
});

test("invalid versions stop publishing", () => {
  for (const version of ["4.4", "04.4.1", "4.4.1-", "4.4.1-rc..1", "4.4.1-rc.01", "4.4.1-rc_1", "4.4.1+"]) {
    assert.throws(() => selectTag(version, false, {}), /Invalid package version/);
  }
  assert.throws(() => selectTag("4.4.1", false, { latest: "5.0.0-rc.1" }), /stable npm latest/);
  assert.throws(() => selectTag("4.4.1", false, { latest: "5.0.0", "maintenance-4.4": "invalid" }), /stable npm maintenance/);
});

test("older lines can create and advance a maintenance tag but cannot roll it back", () => {
  const tags = { latest: "4.5.0" };
  assert.equal(selectTag("4.4.1", false, tags), "maintenance-4.4");
  tags["maintenance-4.4"] = "4.4.2";
  assert.equal(selectTag("4.4.10", false, tags), "maintenance-4.4");
  assert.throws(() => selectTag("4.4.1", false, tags), /backwards/);
});

test("only SemVer prereleases can publish under next", () => {
  assert.throws(() => selectTag("4.4.1", true, {}), /prerelease version/);
  assert.throws(() => selectTag("4.4.1+build-1", true, {}), /prerelease version/);
  assert.equal(selectTag("4.4.1-rc.1", true, {}), "next");
  assert.equal(selectTag("4.4.1-rc.1", false, {}), "next");
  assert.equal(selectTag("4.4.1-rc.1+build.01", true, {}), "next");
});
