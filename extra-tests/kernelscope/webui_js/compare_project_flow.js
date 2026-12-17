"use strict";
// The project strip's A/B line prints the server's outcome word, so a compare of a sample never reads as identical.
const assert = require("assert");
const { load } = require("./compare_load.js");

const F = load("project_flow.js", "ProjectFlow");
const t = (outcome, same, diffs) => F.abOutputsText({ outcome }, same, diffs || "");
assert.strictEqual(t({ state: "pass", word: "identical in a sample" }, true), "IDENTICAL IN A SAMPLE ✓");
assert.strictEqual(t({ state: "identical", word: "identical" }, true), "IDENTICAL ✓");
assert.strictEqual(t({ state: "pass", word: "within tolerance" }, false, "out first@3"), "WITHIN TOLERANCE ✓  (out first@3)");
assert.strictEqual(t({ state: "fail", note: "1 differs" }, false), "FAIL ✗  (1 differs)");
// an older reply without a word keeps the old line
assert.strictEqual(t({ state: "pass" }, true), "IDENTICAL ✓");
assert.strictEqual(F.abOutputsText({}, false, "out first@3"), "DIFFER ✗  (out first@3)");
console.log("ok");
