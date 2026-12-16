"use strict";
// The page reads the serve's pick for a capture that left the choice open, and files each capture's measured cost
// under the Stamps choice the sent request was exactly, or under none.
const assert = require("assert"), path = require("path");
const R = require(path.join(__dirname, "../../../studio/kernelscope/webui/launchrules.js"));

// the serve's capture_fallback for each pick (serve/ktime_ops.py _picked)
const mbar = { ok: true, capture_fallback: { asked: {}, picked: "mbarrier", words: "Mbarrier waits only.", detail: "d" } };
assert.deepStrictEqual(R.ktimePicked(mbar), { picked: "mbarrier", words: "Mbarrier waits only.", detail: "d" });
const direct = { ok: true, capture_fallback: { asked: { capture_mode: "detailed" }, words: "Direct used.", detail: "" } };
assert.strictEqual(R.ktimePicked(direct).picked, "direct");
// a ring that fell back to Direct named its loops, so it is no pick; neither is a refusal
assert.strictEqual(R.ktimePicked({ ok: true, capture_fallback: { asked: { capture_mode: "detailed", loops: "ring" },
                                                                 words: "w" } }), null);
assert.strictEqual(R.ktimePicked(Object.assign({}, mbar, { ok: false })), null);
// nor is a picked mbarrier ring that ran as Direct: it names the ring it asked for
assert.strictEqual(R.ktimePicked({ ok: true, capture_fallback: Object.assign({}, mbar.capture_fallback,
  { asked: { capture_mode: "detailed", loops: "ring" } }) }), null);

// each Stamps choice's request maps back to it; a request shaped further belongs to none
assert.strictEqual(R.ktimeStampsOf({}), "auto");
assert.strictEqual(R.ktimeStampsOf({ capture_mode: "detailed", loops: "ring", points: { kinds: ["mbar_wait"] } }),
                   "mbarrier");
assert.strictEqual(R.ktimeStampsOf({ capture_mode: "direct", points: { kinds: ["mbar_wait", "region"] } }), "passes");
assert.strictEqual(R.ktimeStampsOf({ points: { kinds: R.POINT_KINDS } }), "every");
// every point as the Direct the serve picked and the kernel kept is still that choice, Detailed is not
assert.strictEqual(R.ktimeStampsOf({ capture_mode: "direct", points: { kinds: R.POINT_KINDS } }), "every");
assert.strictEqual(R.ktimeStampsOf({ capture_mode: "detailed", points: { kinds: R.POINT_KINDS } }), null);
assert.strictEqual(R.ktimeStampsOf({ quick: true }), null);
assert.strictEqual(R.ktimeStampsOf({ points: { opcodes: ["SYNCS"] } }), null);
assert.strictEqual(R.ktimeStampsOf({ capture_mode: "detailed" }), null);
assert.strictEqual(R.ktimeCostText(1.0034), "×1.003");
assert.strictEqual(R.ktimeCostText(1.46), "×1.46");
assert.strictEqual(R.ktimeCostText(0), "");
console.log("ktime_stamps: ok");
