"use strict";
// The loop card's table and its no-box words judge a loop with no counted pass by the same fired stamps, so a
// loop that warps reached is never also called one that never ran.
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const WEBUI = path.join(__dirname, "../../../studio/kernelscope/webui");
for (const f of ["ktmodel.js", "ktlayout.js"]) vm.runInThisContext(fs.readFileSync(path.join(WEBUI, f), "utf8"));

const mark = (id, slot) => ({ id, loop: "last", kind: "mark", slots: [slot] });
const byAt = (K) => Object.fromEntries(KtModel.loopTable(K).map((r) => [r.at, r]));

// One loop whose stamp in front of its first test fired, with a count of 0: the warp reached it and left.
{
  const K = { points: [mark(0, 0)], warps: [{ clocks: [10, 0, 0], fired: [true, false, false] }],
              loops: [{ header_row: 7, start: 1, count: 2, points: [0], every: [0] }] };
  const row = byAt(K)["#8"];
  assert.strictEqual(row.why, "1 warp reached it, none finished a pass");
  assert.strictEqual(row.warps, 1);
  assert.strictEqual(KtModel.loopBoxWhy(K),
    "the loop at #8 was reached, but no warp finished a pass, so there is no earlier iteration to box");
}

// A compiler-unrolled loop: its main body (#8) counts no pass and its remainder (#21) runs once. Slots: 0 and 1
// are the two loops' stamps, 2-3 the main body's start and count, 4-5 the remainder's.
function unrolled(mainFired) {
  return { points: [mark(0, 0), mark(1, 1)],
           warps: [0, 1].map(() => ({ clocks: [mainFired ? 10 : 0, 20, 0, 0, 15, 1],
                                      fired: [mainFired, true, false, false, true, true] })),
           loops: [{ header_row: 7, start: 2, count: 3, points: [0], every: [0] },
                   { header_row: 20, start: 4, count: 5, points: [1], every: [1] }] };
}
{
  // no warp reached the main body
  const K = unrolled(false), rows = byAt(K);
  assert.strictEqual(rows["#8"].why, "no warp entered it");
  assert.strictEqual(rows["#8"].warps, 0);
  assert.strictEqual(rows["#21"].why, "one pass, so no time between passes");
  assert.strictEqual(KtModel.loopBoxWhy(K), "the loop at #8 never ran and the loop at #21 ran at most once per "
    + "warp, so there is no earlier iteration to box");
}
{
  // both warps reached the main body and left at its first test
  const K = unrolled(true), rows = byAt(K);
  assert.strictEqual(rows["#8"].why, "2 warps reached it, none finished a pass");
  assert.strictEqual(KtModel.loopBoxWhy(K), "the loop at #8 was reached, but no warp finished a pass and the loop "
    + "at #21 ran at most once per warp, so there is no earlier iteration to box");
}

// A loop with no stamp of its own cannot say whether a warp reached it, so neither surface claims it never ran.
{
  const K = { points: [mark(0, 0)], warps: [{ clocks: [10, 0, 0], fired: [true, false, false] }],
              loops: [{ header_row: 7, start: 1, count: 2, points: [], every: [], last: 0 }] };
  assert.strictEqual(byAt(K)["#8"].why, "no stamp inside it, so nothing says whether a warp entered it");
  assert.strictEqual(KtModel.loopBoxWhy(K), "the loop at #8 counted no pass, and with no stamp inside, nothing says "
    + "whether a warp entered it, so there is no earlier iteration to box");
}
// A paired point inside the loop whose first stamp alone fired: the warp arrived and left before the second.
{
  const K = { points: [{ id: 0, loop: "last", kind: "sb_wait", pair: [0, 1], slots: [0, 1] }],
              warps: [{ clocks: [42, 0, 0, 0], fired: [true, false, false, false] }],
              loops: [{ header_row: 7, start: 2, count: 3, points: [0], every: [0] }] };
  assert.strictEqual(byAt(K)["#8"].why, "1 warp reached it, none finished a pass");
  assert.strictEqual(KtModel.loopBoxWhy(K),
    "the loop at #8 was reached, but no warp finished a pass, so there is no earlier iteration to box");
}
console.log("ok");
