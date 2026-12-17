"use strict";
// A row with threads but no execution count (ncu gave none for it) ran an unknown number of times. Its hover and,
// when it has no samples, its NCU cell still name its threads and predicated-on count rather than dropping them, and
// neither says "executed 0x" or "never executed".
const assert = require("assert"), path = require("path");
const N = require(path.join(__dirname, "../../../studio/kernelscope/webui/ncusource.js"));

const counted = { addr: 0, samples: 4, not_issued: 1, executed: 32, threads: 1024, stall: { long_scoreboard: 4 } };
const noCount = { addr: 16, threads: 384, pred_on: 200 };
const page = { totals: { samples: 4, not_issued: 1, executed: 32, threads: 1408, stall: { long_scoreboard: 4 },
                         stall_ni: {} }, rows: [counted, noCount] };
const index = N.indexPage(page);

const tip = N.tipText(Object.assign({}, noCount, { samples: 3 }), index, "all");
assert.ok(tip.includes("384 threads, with no count of how often it ran · 200 predicated on"), tip);
assert.ok(!tip.includes("executed"), tip);

const cell = N.cellHtml(noCount, index, "all");
assert.ok(cell.includes('title="no samples · 384 threads, with no count of how often it ran · 200 predicated on"'),
          cell);
assert.ok(!/never executed|executed 0/.test(cell), cell);

// positive control: a counted row still says how often it ran and its threads per warp
const said = N.tipText(counted, index, "all");
assert.ok(said.includes("executed 32× · 1,024 threads (32.0 per warp)"), said);
console.log("ncu_threads_no_count: ok");
