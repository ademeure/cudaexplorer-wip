"use strict";
// A profile that sampled stalls and counted executions, but collected no not-issued samples and no thread counts,
// has page totals of null for those two (serve/ncu_source.py build_sidecar). The row's hover then names neither,
// rather than "0 not issued" and "0 threads (0.0 per warp)" as if they were measured zeros.
const assert = require("assert"), path = require("path");
const N = require(path.join(__dirname, "../../../studio/kernelscope/webui/ncusource.js"));

const row = { addr: 0, samples: 2, executed: 4, stall: { long_scoreboard: 2 } };
const page = { totals: { samples: 2, not_issued: null, executed: 4, threads: null, stall: { long_scoreboard: 2 },
                         stall_ni: {} }, rows: [row] };
const tip = N.tipText(row, N.indexPage(page), "all");
assert.ok(tip.includes("2 of 2 stall samples"), tip);
assert.ok(tip.includes("executed 4×"), tip);
assert.ok(!/not issued/.test(tip), "a not-issued count nobody collected reads as 0: " + tip);
assert.ok(!/threads/.test(tip), "a thread count nobody collected reads as 0: " + tip);

// with both collected, the hover still says them, zeros included
const full = { totals: { samples: 2, not_issued: 0, executed: 4, threads: 128, stall: {}, stall_ni: {} },
               rows: [Object.assign({}, row, { not_issued: 0, threads: 128 })] };
const said = N.tipText(full.rows[0], N.indexPage(full), "all");
assert.ok(said.includes("0 not issued") && said.includes("128 threads (32.0 per warp)"), said);
console.log("ncu_tip_uncollected: ok");
