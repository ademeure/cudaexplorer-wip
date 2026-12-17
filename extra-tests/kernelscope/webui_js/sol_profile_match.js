"use strict";
// Timing's speed of light takes a DRAM count nobody entered from the page's NCU profile only on proof that the
// profile measured the timed launch (timingpane.js profileWorkFor). Each guard is checked alone against one run and
// profile that match, so dropping any one of them fails here.
const assert = require("assert"), path = require("path");

let solWork;   // what outputpane_profile.js profileSolWork would read from the profile on the page
globalThis.window = { OutputPaneProfile: { profileSolWork: () => solWork } };
const T = require(path.join(__dirname, "../../../studio/kernelscope/webui/timingpane.js"));
const CUR = {};
T.bind({ CUR, esc: (s) => String(s) });

const SHA = "c".repeat(64);
const fills = [{ param: 0, pattern: "random", seed: 7, salt: 1 }, { param: 1, pattern: "zeros", value: 0 }];
function matching() {
  const run = {
    key: "k1", cubin_sha256: SHA,
    launch: { grid: [4, 1, 1], block: [128, 1, 1], shmem: 0 },
    params: [{ kind: "buffer", elem: "f32", count: 512, role: "input" },
             { kind: "buffer", elem: "f32", count: 512, role: "output" },
             { kind: "scalar", elem: "i32", ctype: "i32", value: 512 },
             { kind: "scalar", elem: "f32", ctype: "f32", value: 0.5 }],
    run: { input: { resolved: fills.map((f) => Object.assign({}, f)) } },
    benchmark: { l2_mode: "read", launches_per_sample: 1 },
    execution: { gpu: { device_name: "NVIDIA B200" } },
  };
  const got = {
    work: { dram_bytes: 4096 }, other: {}, cubin_sha256: SHA,
    launch: { grid: [4, 1, 1], block: [128, 1, 1], shmem: 0, args: { counts: [512, 512], scalars: [512, 0.5] } },
    ran: { grid: [4, 1, 1], block: [128, 1, 1], shmem: 0 },
    args: [{ kind: "buffer", elem: "f32", count: 512 }, { kind: "buffer", elem: "f32", count: 512 },
           { kind: "scalar", ctype: "i32", value: 512 }, { kind: "scalar", ctype: "f32", value: 0.5 }],
    params: null, fills: fills.map((f) => Object.assign({}, f)), cache: "all", launches: 1, gpu: "NVIDIA B200",
  };
  return { run, got };
}
// the profile object on the page: its cubin hash is read from it, its counts from profileSolWork
function taken(run, got) {
  solWork = got;
  CUR.profile = { cubin_sha256: got.cubin_sha256 };
  CUR.profileKey = "k1";
  return T.profileWorkFor(run);
}

{ const { run, got } = matching(); assert.strictEqual(taken(run, got), got, "the matching profile stands in"); }

const refused = {
  "another cubin": (r, g) => { g.cubin_sha256 = "d".repeat(64); },
  "a run with no cubin hash": (r) => { delete r.cubin_sha256; },
  "another SASS patch": (r) => { r.patch_id = 3; },
  "a Compare": (r) => { r.mode = "compare"; },
  "a stored side of a pair": (r) => { r.stored_side = "a"; },
  "a profile of two launches": (r, g) => { g.launches = 2; },
  "a profile that names no launch count": (r, g) => { g.launches = null; },
  "a profile of warm caches": (r, g) => { g.cache = "none"; },
  "a warm-start run": (r) => { r.benchmark.l2_start = "warm"; },
  "a dirty scrub": (r) => { r.benchmark.l2_start = "full-dirty"; },
  "a chain of launches per sample": (r) => { r.benchmark.launches_per_sample = 4; },
  "a stored Bench row, whose scrub is not recorded": (r) => { r.stored = true; },
  "another GPU": (r, g) => { g.gpu = "NVIDIA B300"; },
  "a run that names no GPU": (r) => { delete r.execution; },
  "a run on one domain's SMs": (r) => { r.launch.exec = { domain: 0 }; },
  "another cluster": (r, g) => { g.ran.cluster = [2, 1, 1]; },
  "another grid": (r, g) => { g.launch.grid = [8, 1, 1]; },
  "another fill seed": (r, g) => { g.fills[0].seed = 8; },
  "a -0 fill against a 0": (r, g) => { g.fills[1].value = -0; },
  "a -0 scalar against a 0.5": (r, g) => { g.args[3].value = -0; },
  "a chosen input set": (r) => { r.input_set = "edge"; },
  "a measured table": (r, g) => { r.run.input.resolved[1].pattern = "sm_side"; g.fills[1].pattern = "sm_side"; },
  "a fill integer past 2^53": (r, g) => { r.run.input.resolved[0].seed = 2 ** 60; g.fills[0].seed = 2 ** 60; },
  "a packed buffer": (r) => { r.params[0].pack = "fp4x2"; },
  "a scalar the worker binds": (r) => { r.params[2].gpu_id = true; },
};
for (const [what, change] of Object.entries(refused)) {
  const { run, got } = matching();
  change(run, got);
  assert.strictEqual(taken(run, got), null, `${what} gives the speed of light no profile counts`);
}

// an integer 0 scalar counts only where the profile's own params show it unbound, and a float 0 always counts
{
  const zero = (ctype, theirs) => {
    const { run, got } = matching();
    Object.assign(run.params[2], { elem: ctype, ctype, value: 0 });
    Object.assign(got.args[2], { ctype, value: 0 });
    got.launch.args.scalars[0] = 0;
    got.params = theirs;
    return taken(run, got);
  };
  assert.strictEqual(zero("i32", null), null, "a stored profile cannot show an integer 0 unbound");
  assert.ok(zero("i32", [{}, {}, {}, {}]), "a live profile's params show its integer 0 unbound");
  assert.strictEqual(zero("i32", [{}, {}, { num_gpu: true }, {}]), null, "a profile's bound integer 0 refuses");
  assert.ok(zero("f32", null), "a float 0 is never a launch binding");
}
console.log("sol_profile_match: ok");
