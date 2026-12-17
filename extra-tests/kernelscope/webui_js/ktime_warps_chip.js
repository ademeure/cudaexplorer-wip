"use strict";
// A Warp timeline plan that records fewer warps than the grid has says so before Run, in a short chip with the plan's
// own reason on hover, and a finished capture's measured cost is filed under the Stamps choice it was, never a
// section's, whatever the serve picked.
const assert = require("assert"), path = require("path");
const R = require(path.join(__dirname, "../../../studio/kernelscope/webui/launchrules.js"));

const plan = (over) => Object.assign({ schema: "ktime_plan@1", status: "planned", request: {}, warnings: [],
                                       identity: { grid: [100, 1, 1], block: [256, 1, 1] },
                                       work: { warp_slots: 400 } }, over);
// 100 CTAs of 8 warps: 800 warps, of which the plan records 400
assert.deepStrictEqual(R.ktimeWarpsChip(plan()), { text: "Records 400 of 800 warps", why: "the plan keeps these warps" });
const budget = "the record is over the read-back budget: the build keeps the first 50 CTAs";
assert.strictEqual(R.ktimeWarpsChip(plan({ warnings: [budget] })).why, budget);
assert.strictEqual(R.ktimeWarpsChip(plan({ request: { warps: { blocks: [0] } } })).why,
                   "the request's warps filter keeps these warps");
// every warp recorded, Direct and Hang, a cap the request names, counted mode and a plan not yet made: no chip
assert.strictEqual(R.ktimeWarpsChip(plan({ work: { warp_slots: 800 } })), null);
for (const mode of ["direct", "hang"]) assert.strictEqual(R.ktimeWarpsChip(plan({ request: { capture_mode: mode } })), null);
assert.strictEqual(R.ktimeWarpsChip(plan({ request: { warps: { max_warps: 4 } } })), null);
assert.strictEqual(R.ktimeWarpsChip(plan({ warnings: ["slots are a cap (counted mode)"] })), null);
assert.strictEqual(R.ktimeWarpsChip(plan({ status: "refused" })), null);

// the cost of a capture: the mbarrier waits the serve picked for an open request, never a shaped one or a resumed one
assert.strictEqual(R.ktimeCostChoice({}, "mbarrier", false), "mbarrier");
assert.strictEqual(R.ktimeCostChoice({ points: { sections: [[0, 4]] } }, "mbarrier", false), null);
assert.strictEqual(R.ktimeCostChoice({}, "mbarrier", true), null);
assert.strictEqual(R.ktimeCostChoice({}, null, false), R.ktimeStampsOf({}));
