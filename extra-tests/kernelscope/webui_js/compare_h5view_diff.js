"use strict";
// The H5 Explorer's diff verdict counts differences from a zero reference instead of a max rel of 0.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const { load, esc } = require("./compare_load.js");

vm.runInThisContext(fs.readFileSync(path.resolve(__dirname, "../../../studio/kernelscope/webui/fmt.js"), "utf8"));
const D = load("h5view_diff.js", "H5ViewDiff");
D.bind({ FILE: "/f.h5", DIFF: { a: "ref_y", b: "out_y" }, VIEWS: { now: () => ({}) }, esc,
         dsOf: () => ({ dtype: "float32", shape: [2] }) });
const chips = (p) => {
  const out = { innerHTML: "" };
  D.paintDiff(out, Object.assign({ ok: true, failed_elements: 1, reference: "a", exact: 1,
    worst: [{ index: [0], a: 0.0, b: 5.0, abs: 5.0, rel: null }] }, p));
  const zeroChip = /class="h5-diffchip([^"]*)"[^>]*>rel n\/a/.exec(out.innerHTML);
  return { zeroBad: !!zeroChip && /h5-diffbad/.test(zeroChip[1]),
           chips: [...out.innerHTML.matchAll(/class="h5-diffchip[^"]*"[^>]*>([^<]*)<b>([^<]*)<\/b>/g)].map((m) => m[1] + m[2]),
           worstRel: /<tbody>.*<td>([^<]*)<\/td><\/tr>/.exec(out.innerHTML)[1] };
};
let c = chips({ allclose: false, word: "different", max_abs: 5.0, max_rel: 0.0, zero_ref_diffs: 1 });
assert.deepStrictEqual(c.chips.slice(0, 3), ["max |Δ| 5.0", "max rel 0.0", "rel n/a (A = 0) 1"]);
assert.strictEqual(c.worstRel, "n/a");
assert.strictEqual(c.zeroBad, true);
// a difference within tolerance at a zero reference is counted, but not marked as a failure
c = chips({ allclose: true, word: "within tolerance", max_abs: 1e-7, max_rel: 0.0, zero_ref_diffs: 1,
            failed_elements: 0 });
assert.strictEqual(c.zeroBad, false);
c = chips({ allclose: false, word: "different", max_abs: 5.0, max_rel: null, zero_ref_diffs: 1 });
assert.deepStrictEqual(c.chips.slice(0, 2), ["max |Δ| 5.0", "rel n/a (A = 0) 1"]);
// no zero reference: the chips are as before
c = chips({ allclose: false, word: "different", max_abs: 5.0, max_rel: 0.5, zero_ref_diffs: 0 });
assert.deepStrictEqual(c.chips.slice(0, 3), ["max |Δ| 5.0", "max rel 0.5", "failed 1"]);
// a largest difference the server could not take exactly says so
c = chips({ allclose: false, word: "different", max_abs: 9007199254740994, max_rel: 1, zero_ref_diffs: 0,
            max_abs_approximate: true });
assert.ok(c.chips[0].startsWith("max |Δ| ≈"), c.chips[0]);
console.log("ok");
