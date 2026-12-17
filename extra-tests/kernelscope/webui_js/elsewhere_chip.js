"use strict";
// The "B200 only · compile here" mark (staleness.js elsewhere) shows only where a build here can target the kernel's
// own arch, and follows a GPU catalog that lands after the rows.
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const WEBUI = path.join(__dirname, "../../../studio/kernelscope/webui");

// The page around staleness.js, as plain objects: the notice's elements, the settings and the server's answers.
const els = Object.fromEntries(["buildFreshness", "buildFreshnessText", "rebuildItem", "restoreOriginal", "hideDiffers"]
  .map((id) => [id, { id, hidden: true, disabled: false, innerHTML: "" }]));
globalThis.window = globalThis;
const events = [];
globalThis.document = { getElementById: (id) => els[id] || null, addEventListener: () => {},
  dispatchEvent: (e) => { events.push(e.type); return true; }, activeElement: null };
globalThis.KSettings = { on: () => {}, get: () => false };
globalThis.LiveEdit = { onDirty: () => {}, isDirty: () => false };
const server = { cpu: false, gpus: [], compileOnly: null, compileArches: [] };
let catalogCb = null;
const calls = { picker: 0, index: [] };
globalThis.Picker = { refresh: () => {}, refreshWhenIdle: () => { calls.picker++; } };
globalThis.AppLive = { artifact: () => ({ file: "cg.json" }), look: () => false,
                       refreshIndex: (...args) => calls.index.push(args) };
vm.runInThisContext(fs.readFileSync(path.join(WEBUI, "boundary_catalog.js"), "utf8"));
const C = KBoundaryCatalog;
globalThis.Boundary = {
  catalog: () => ({ gpus: server.gpus }), ownGpu: () => null, cpuOnly: () => server.cpu,
  compileOnly: () => server.compileOnly,
  compileArches: () => server.compileArches.slice(), canonArch: C.canonArch,
  onCatalog: (cb) => { catalogCb = cb; },
};
vm.runInThisContext(fs.readFileSync(path.join(WEBUI, "staleness.js"), "utf8"));

const ROW = { file: "cg.json", kernel: "cg", own_arch: true, arch: "sm_100a", freshness: { stale: false, reasons: [] } };
const PRO = { gpu_type: "RTX-PRO-6000", sm_arch: "sm_120a" };
const ALL = ["sm_80", "sm_89", "sm_90a", "sm_100a", "sm_120a"];
function judge(over) {
  Object.assign(server, { cpu: false, gpus: [PRO], compileOnly: null, compileArches: ALL }, over);
  KFreshness.adopt({ scratch: [ROW] });
  const b = KFreshness.badge("cg.json");
  return { badge: b && b.text, notice: els.buildFreshnessText.innerHTML };
}

// A GPU server that compiles sm_100a but has no B200 marks it, in the picker and in the notice.
let got = judge({});
assert.strictEqual(got.badge, "B200 only");
assert.ok(got.notice.includes("B200 only · compile here"), got.notice);
assert.strictEqual(judge({ gpus: [PRO, { gpu_type: "B200", sm_arch: "sm_100a" }] }).badge, null);

// A CPU-only server's catalog is its compile targets: an sm_89 one says nothing, and neither does any other.
got = judge({ cpu: true, gpus: [{ gpu_type: "L4", sm_arch: "sm_89" }], compileArches: [] });
assert.strictEqual(got.badge, null);
assert.ok(!got.notice.includes("compile here"), got.notice);
assert.strictEqual(judge({ cpu: true, gpus: [{ gpu_type: "L4", sm_arch: "sm_89" }] }).badge, null);

// A compile-only server builds its own arch alone, and only one its compiler still names.
assert.strictEqual(judge({ compileOnly: "sm_89" }).badge, null);
assert.strictEqual(judge({ compileOnly: "sm_100a" }).badge, "B200 only");
assert.strictEqual(judge({ compileOnly: "SM100a" }).badge, "B200 only");
assert.strictEqual(judge({ compileOnly: "sm_100a", compileArches: ["sm_89"] }).badge, null);

// A compiler that names its arches without sm_100a cannot build it; one that names none says nothing either way.
assert.strictEqual(judge({ compileArches: ["sm_89", "sm_120a"] }).badge, null);
assert.strictEqual(judge({ compileArches: [] }).badge, "B200 only");

// The GPU catalog lands after the rows: the mark appears, and the kernel menus are drawn again once, not on every
// later word of a catalog that marks the same kernels. staleness.js only asks for it with a "kscope:gpu-marks" event,
// and app_nav.js draws the menus again from the list the page holds, with no new index read.
Object.assign(server, { cpu: false, gpus: [], compileOnly: null, compileArches: ALL });
KFreshness.adopt({ scratch: [ROW] });
assert.strictEqual(KFreshness.badge("cg.json"), null);
assert.ok(catalogCb, "staleness.js listens for the GPU catalog");
server.gpus = [PRO];
catalogCb();
assert.strictEqual(KFreshness.badge("cg.json").text, "B200 only");
assert.ok(els.buildFreshnessText.innerHTML.includes("B200 only · compile here"));
assert.deepStrictEqual([events, calls.picker, calls.index.length], [["kscope:gpu-marks"], 0, 0]);
catalogCb();
assert.deepStrictEqual([events, calls.picker, calls.index.length], [["kscope:gpu-marks"], 0, 0]);
// a later catalog from a compile-only sm_89 server takes the mark away again
server.compileOnly = "sm_89";
catalogCb();
assert.strictEqual(KFreshness.badge("cg.json"), null);
assert.ok(!els.buildFreshnessText.innerHTML.includes("compile here"));
assert.deepStrictEqual([events.length, calls.picker, calls.index.length], [2, 0, 0]);
console.log("ok");
