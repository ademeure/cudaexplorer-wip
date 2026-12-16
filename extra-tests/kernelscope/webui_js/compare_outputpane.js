"use strict";
// The Execution pane's Overview: relative differences against zero and tiny references, a buffer only one side
// returned, a zero-element expected check, and numscope's rows for an exact (integer) output.
const assert = require("assert");
const { load, esc, text } = require("./compare_load.js");

const R = load("outputpane_render.js", "OutputPaneRender",
  ["relOf", "deltaOf", "rowOf", "expCheck", "compareRowsOf", "countsHtml", "deltaHtml", "expectedState",
   "expectedVerdictHtml"]);
R.bind({ esc });

// a zero reference has no relative difference; a tiny nonzero one keeps its true share
assert.strictEqual(R.relOf(0, 0), 0);
assert.strictEqual(R.relOf(1e-35, 0), "n/a (ref 0)");
assert.strictEqual(R.deltaOf(1e-38, 2e-38).rel, 1);
assert.strictEqual(R.deltaOf("0", "5").rel, "n/a (ref 0)");
assert.strictEqual(R.deltaOf(2, 3).rel, 0.5);
assert.strictEqual(R.rowOf({ v: 0, exact: true }, { v: 5, exact: true }, null, "f32").rel, "n/a (ref 0)");

// a buffer only one side returned keeps its row, and the counts never call the compare all identical
const run = {
  run_id: "r1",
  original: { outputs: [{ param: 0, name: "out", elem: "f32", values: [1, 2], read_back: 2, count: 2 },
                        { param: 1, name: "aux", elem: "f32", values: [5, 6], read_back: 2, count: 2 }] },
  patched: { outputs: [{ param: 0, name: "out", elem: "f32", values: [1, 2], read_back: 2, count: 2 },
                       { param: 2, name: "extra", elem: "f32", values: [7], read_back: 1, count: 1 }] },
  run: { compare: [{ param: 0, name: "out", identical: true, n_diff: 0, read_back: 2, count: 2, compared: "full" }] },
};
const rows = R.compareRowsOf(run, { a: "ref", b: "cur" });
assert.deepStrictEqual(rows.map((x) => [x.name, text(x.check.html)]),
  [["out", "identical"], ["aux", "missing on cur"], ["extra", "missing on ref"]]);
assert.strictEqual(text(R.countsHtml(rows, true)), "3 checked: 1 identical · 2 not compared");
// with both sides whole, the table is as before
const same = R.compareRowsOf({ run_id: "r2", original: { outputs: [run.original.outputs[0]] },
  patched: { outputs: [run.patched.outputs[0]] }, run: { compare: [run.run.compare[0]] } }, { a: "ref", b: "cur" });
assert.strictEqual(text(R.countsHtml(same, true)), "1 checked: 1 identical");

// a GPU server's failed whole-buffer verdict on a buffer neither side read back stays visible
const whole = (identical) => ({ param: 0, name: "w", identical, within_tol: identical, n_bad: identical ? 0 : 1,
  n_diff: identical ? 0 : 1, whole_by: "kernelbox", judged_elements: 1, compared: "full", read_back: 0, count: 1 });
const stub = (param, name) => ({ param, name, elem: "f32", count: 1, read_back: 0, values: [] });
const gpu = R.compareRowsOf({ run_id: "r3", original: { outputs: [stub(0, "w"), stub(1, "v")] },
  patched: { outputs: [stub(0, "w"), stub(1, "v")] },
  run: { compare: [whole(false), Object.assign(whole(true), { param: 1, name: "v" })] } }, { a: "ref", b: "cur" });
assert.deepStrictEqual(gpu.map((x) => [x.name, x.check.kind]), [["w", "differ"], ["v", "equal"]]);
assert.strictEqual(text(R.countsHtml(gpu, true)), "2 checked: 1 differs · 1 identical");
// a buffer with its capture off and no verdict on it still reads as capture off
const off = R.compareRowsOf({ run_id: "r4", original: { outputs: [stub(0, "w")] }, patched: { outputs: [stub(0, "w")] },
  run: { compare: [] } }, { a: "ref", b: "cur" });
assert.strictEqual(off[0].check.kind, "off");
// the server's empty-window rows (identical over 0 read-back elements) also read as capture off
const empties = R.compareRowsOf({ run_id: "r5", original: { outputs: [stub(0, "w"), stub(1, "v")] },
  patched: { outputs: [stub(0, "w"), stub(1, "v")] },
  run: { compare: [{ param: 0, name: "w", identical: true, read_back: 0, count: 1024 },
                   { param: 1, name: "v", identical: false, unverified_beyond_window: true, compared: "window",
                     read_back: 0, count: 1024 }] } }, { a: "ref", b: "cur" });
assert.deepStrictEqual(empties.map((x) => x.check.kind), ["off", "off"]);

// an expected check over zero elements compared nothing
const empty = { pass: true, n_diff: 0, numel: 0, max_abs: 0 };
assert.strictEqual(R.expectedState(empty), "unknown");
assert.strictEqual(R.expCheck(empty).kind, "unknown");
assert.ok(!/matches expected/.test(R.expectedVerdictHtml(empty)), R.expectedVerdictHtml(empty));
assert.strictEqual(R.expCheck({ pass: true, n_diff: 0, numel: 4, max_abs_diff: 0 }).kind, "equal");

// a difference within atol at a zero reference has no share: never "0 %" or "max rel 0"
const zero = { pass: true, numel: 1, n_diff: 1, max_abs: 1e-6, max_rel: 0.0, zero_ref_diffs: 1, atol: 1e-5, rtol: 1e-5 };
assert.strictEqual(text(R.deltaHtml(R.expCheck(zero))), "0.000001 (rel n/a at 1 zero ref)");
const said = text(R.expectedVerdictHtml(zero));
assert.ok(!/max rel 0/.test(said) && /1 at a zero reference \(rel n\/a\)/.test(said), said);
// a share beside zero references keeps its percentage
assert.strictEqual(text(R.deltaHtml(R.expCheck(Object.assign({}, zero, { max_rel: 0.01, zero_ref_diffs: 2 })))),
  "0.000001 (1.0 %; rel n/a at 2 zero refs)");

// numscope's exact output counts its misses as `mismatch` and words them in `headline`
const I = load("outputpane_insass.js", "OutputPaneInsass", ["runNumscope"]);
const report = { headline: "2 outputs", outputs: {
  y: { n: 64, verdict: "excess error p99=0.74 ULP", diagnosis: "y [float32] vs reference" },
  idx: { n: 64, kind: "exact", exact: 61, mismatch: 3, mismatch_frac: 3 / 64, headline: "3/64 mismatches (4.69%)" } } };
I.bind({ esc, post: async () => ({ ok: true, report }) });
const out = { innerHTML: "" };
I.runNumscope({ mode: "compare", h5_path: "/x.h5" }, null, out).then(() => {
  const cells = [...out.innerHTML.matchAll(/<tr><td><code>([^<]*)<\/code><\/td><td>([^<]*)<\/td><td class="se-note">([^<]*)<\/td><\/tr>/g)]
    .map((m) => m.slice(1));
  assert.deepStrictEqual(cells, [["y", "excess error p99=0.74 ULP", "y [float32] vs reference"],
                                 ["idx", "3/64 mismatch", "3/64 mismatches (4.69%)"]]);
  console.log("ok");
});
