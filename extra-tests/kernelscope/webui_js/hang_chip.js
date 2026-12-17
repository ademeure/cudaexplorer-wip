"use strict";
// A hang capture that kept only its first CTAs says how many warps it kept on its folded verdict chip and in the
// capture's name, and its tip names the Capture buffer choice that captures every warp.
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const WEBUI = path.join(__dirname, "../../../studio/kernelscope/webui");
globalThis.window = globalThis;
for (const f of ["ktmodel.js", "ktlayout.js", "ktsummary.js", "kttips.js", "ktpanel.js"])
  vm.runInThisContext(fs.readFileSync(path.join(WEBUI, f), "utf8"), { filename: f });

const MiB = 1048576;
const NARROWED = { ctas: [1, 127], warps: 1016, captured_ctas: [0, 0], captured_warps: 8, total_warps: 1024,
                   readback_bytes_all: 20 * MiB, readback_bytes_max: 32 * MiB };
function panel(verdict, notCaptured) {
  const hang = { verdict, states: { exited: 8 }, groups: [], live_reads: 2, timeout_s: 10,
                 ...(notCaptured ? { not_captured: notCaptured } : {}) };
  const S = { DATA: { capture_mode: "hang", arch: "sm_90a", kernel: "k", points: [], warps: [], hang },
              MODEL: { sms: 1, warps: 8 } };
  const Q = { coverageOf: () => ({ warps: 8, points: 0, points_total: 0 }) };
  return KtPanel.create(S, { Q });
}
const tipOf = (html) => /title="([^"]*)"/.exec(html)[1].replace(/&#39;/g, "'").replace(/&quot;/g, '"');

for (const verdict of ["completed", "deadlock"]) {
  const whole = panel(verdict, null), part = panel(verdict, NARROWED);
  // every warp captured: the chip and the name say nothing about a part
  assert.ok(!whole.hangChip().includes(" of "), whole.hangChip());
  assert.ok(whole.metaText().includes("8 warps on 1 SM"), whole.metaText());
  // the first CTAs only: the chip, its tip and the name say so, and the chip is no longer the same
  assert.notStrictEqual(part.hangChip(), whole.hangChip());
  assert.ok(part.hangChip().includes("8 of 1,024 warps"), part.hangChip());
  assert.ok(part.metaText().includes("8 of 1,024 warps recorded on 1 SM"), part.metaText());
  const tip = tipOf(part.hangChip());
  assert.ok(tip.includes("It recorded CTAs 0 to 0, 8 of 1,024 warps"), tip);
  assert.ok(tip.includes("To capture every warp (21.0 MB), choose Capture buffer 32 MiB"), tip);
}

// past the most a request may name and get, the tip says to choose fewer points
let tip = tipOf(panel("deadlock", { ...NARROWED, readback_bytes_all: 40 * MiB }).hangChip());
assert.ok(tip.includes("Every warp needs 41.9 MB, more than one capture brings back (32 MiB): choose fewer points"), tip);
// under it, but past every Capture buffer choice that is not over it
tip = tipOf(panel("deadlock", { ...NARROWED, readback_bytes_all: 18 * MiB, readback_bytes_max: 20 * MiB }).hangChip());
assert.ok(tip.includes("no Capture buffer choice up to the 20 MiB one capture brings back holds it"), tip);
// a server whose operator raised the cap offers a bigger buffer, and a capture without the cap reads the default
tip = tipOf(panel("deadlock", { ...NARROWED, readback_bytes_all: 40 * MiB, readback_bytes_max: 128 * MiB }).hangChip());
assert.ok(tip.includes("choose Capture buffer 64 MiB"), tip);
const { readback_bytes_max: _cap, ...older } = NARROWED;
assert.ok(tipOf(panel("completed", older).hangChip()).includes("choose Capture buffer 32 MiB"));
console.log("ok");
