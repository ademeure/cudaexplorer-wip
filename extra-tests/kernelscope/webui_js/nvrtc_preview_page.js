"use strict";
// NVRTC's preview on the page (lineinfo_split/nvrtc_preview.py, docs/perf/EDIT_LOOP.md section 15): preview rows always
// wear the preview mark, and nothing but nvcc's own rows is ever shown as final or verified. The real page functions
// run here, cut from app.js, app_load.js and app_sass.js, over stubs of what they call.
const assert = require("assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const WEBUI = path.join(__dirname, "../../../studio/kernelscope/webui");

// A top-level function of a page script: its one line, or from its `function name(` line to the `}` that closes it
// at column 0.
function fnSource(file, name) {
  const src = fs.readFileSync(path.join(WEBUI, file), "utf8");
  const m = new RegExp("^(async )?function " + name + "\\(", "m").exec(src);
  if (!m) throw new Error(name + " is not in " + file);
  const first = src.slice(m.index, src.indexOf("\n", m.index));
  if (first.split("{").length === first.split("}").length && first.trimEnd().endsWith("}")) return first + "\n";
  return src.slice(m.index, src.indexOf("\n}\n", m.index) + 2);
}
function lineSource(file, start) {
  const src = fs.readFileSync(path.join(WEBUI, file), "utf8");
  const i = src.indexOf("\n" + start);
  if (i < 0) throw new Error(start + " is not in " + file);
  return src.slice(i + 1, src.indexOf("\n", i + 1));
}

function classes() {
  const set = new Set();
  return { add: (...c) => c.forEach((x) => set.add(x)), remove: (...c) => c.forEach((x) => set.delete(x)),
           contains: (c) => set.has(c), toggle: (c, on) => { if (on === undefined) on = !set.has(c);
                                                             if (on) set.add(c); else set.delete(c); return on; } };
}
function element(id) {
  return { id, classList: classes(), dataset: {}, firstElementChild: null, textContent: "", title: "", innerHTML: "",
           options: [], replaceChildren() { this.firstElementChild = null; } };
}

// A page holding the cut functions, with each stub the test may replace in `over`.
function page(over = {}) {
  const els = {};
  const ctx = {
    console, Promise, Map, Set, Object, Array, JSON, String, Number, Error,
    els, reloads: [], timers: [],
    $: (id) => els[id] || (els[id] = element(id)),
    document: { body: { classList: classes() }, dispatchEvent() {} },
    CustomEvent: function CustomEvent(type, init) { this.type = type; this.detail = init && init.detail; },
    setTimeout: (fn, ms) => { ctx.timers.push({ fn, ms }); return ctx.timers.length; },
    clearTimeout() {},
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  const prelude = `
    var DATA = null, COMPILE_FUNCTIONS = {}, loadedFile = null, LOOK = null, loadTok = 0, FUNC = "k";
    var LIBFILES = [], LIBTEXT = new Map(), partialWant = null, artifactProjection = null, workingArtifactEpoch = 0;
    var partialSettle = null, KINDEX = {}, KSettings = { get: () => undefined };
    var sassHold = null, sassHoldTok = 0, sassRenderKey = null, SASS_HOLD_KEEP_MS = 1000, SASS_HOLD_MAX_MS = 10000;
    var sassDrawn = { key: null, insns: null, preview: false };
    var columnsPending = null, fetchBody = null;
    var sliceConsent = null, loadTarget = null, GLOBAL_SECTIONS = [], sectionInFlight = new Map();
    function takeSliceWant() { return null; } function loadArtifactSlice() { return true; } function wireSectionPanes() {}
    function fetch(url) { return Promise.resolve({ ok: true, json: async () => fetchBody }); }
    function reloadKernel(file, data, opts) { reloads.push({ file, data }); return true; }
    function noteDefaultFunc() {} function defaultFuncNow() { return null; } function paintEquiv() {}
    function repaintBuildStatus() {} function refreshActiveSass() { return Promise.resolve(); }
    function paintActiveSassProvenance() {} function refreshRefStrip() {} function fillFuncSelect() {}
    function artifactFuncs() { return Object.keys(DATA.functions || {}); } function buildTabs() {}
    function funcTip() { return ""; } function functionSection(fn) { return COMPILE_FUNCTIONS[fn]; }
    function selectFunc() {} function insassKey() { return "k"; }
    function sassColumnsPending() { return columnsPending; }
    var FnNames = { labels: () => new Map() };
    var AppLive = { isLive: () => false };
    var SECTION_REFRESH = { latency() {}, split_insns() {}, flow() {}, orig_insns() {}, register_map() {},
                            ptx_insns() {}, ptx_source() {} };
  `;
  const cut = [
    fnSource("app_load.js", "isPartialArtifact"), fnSource("app_load.js", "markArtifactPartial"),
    fnSource("app_load.js", "settlePartial"),
    fnSource("app_load.js", "partialEnded"), fnSource("app_load.js", "libraryFiles"),
    lineSource("app_load.js", "const libraryDepthOn ="),
    fnSource("app.js", "adoptVerdict"), fnSource("app.js", "adoptWhole"), fnSource("app.js", "sameListing"),
    fnSource("app_sass.js", "sassRenderIdentity"), fnSource("app_sass.js", "endSassHold"),
    fnSource("app_sass.js", "hideHeldSass"), fnSource("app_sass.js", "holdSass"),
    fnSource("app_sass.js", "previewVerifiedBeside"), fnSource("app_sass.js", "sameRowsText"),
    fnSource("app_sass.js", "heldBesideVerdict"), fnSource("app_sass.js", "unmarkedOtherRows"),
    fnSource("app.js", "inlineSassBuild"),
    fnSource("app.js", "adoptSlice"), fnSource("app.js", "withHeldPanes"),
    fnSource("app.js", "holdsBuildView"),
  ].join("\n");
  vm.runInContext(prelude + cut + "\n" + Object.keys(over).map((k) => k + " = __over." + k + ";").join("\n"),
                  Object.assign(ctx, { __over: over }));
  return ctx;
}
const run = (ctx, code) => vm.runInContext(code, ctx);
const body = (ctx) => ctx.document.body.classList;

// NVRTC's preview of build T, as phase A's reply brings it, and what nvcc makes of the same edit
const preview = () => ({
  kernel: "k", arch: "sm_120a", phase: "parts", compiled: true, upgrade_token: "T", view_id: "preview-1",
  preview: { compiler: "nvrtc" }, partial: { functions: ["k"], sections_omitted: ["orig_insns", "ptx_insns", "flow",
                                                                                  "latency", "split_insns"] },
  functions: { k: { split_insns: [{ sass: "MOV R2, 42", addr: 0 }], register_map: { bindings: [] } } },
  library_files_index: [],
});
const nvccWhole = (sass = "MOV R2, 7") => ({
  kernel: "k", arch: "sm_120a", phase: "parts", compiled: true, upgrade_token: "T", view_id: "whole-1",
  functions: { k: { split_insns: [{ sass, addr: 0, inline_frames: [{ file: "cuda_bf16.hpp", line: 9 }] }],
                    flow: { n: 1 }, orig_insns: [], register_map: { bindings: [] } } },
  library_files_index: [{ path: "cuda_bf16.hpp", readable: true, sha256: "ab", rows: 1 }],
});
const verified = (sass = "MOV R2, 7") => ({ kernel: "k", arch: "sm_120a", compiled: true, verified: true,
                                            functions: { k: { split_insns: [{ sass, addr: 0 }] } } });

function showing(ctx, view) {
  ctx.DATA = view;
  ctx.COMPILE_FUNCTIONS = view.functions;
  ctx.loadedFile = "k.json";
  run(ctx, "markArtifactPartial(DATA)");
}

(async () => {
  // The build watch and the poll never brought nvcc's whole view, so the poll's end cleared the
  // preview's `partial` (partialEnded). The upgrade then says the panes are unchanged, about nvcc's whole view, which
  // the page never showed: the verdict must reload the rows rather than adopt NVRTC's as verified.
  {
    const ctx = page();
    showing(ctx, preview());
    assert.ok(body(ctx).contains("artifact-preview"));
    run(ctx, "partialEnded(DATA)");
    assert.strictEqual(ctx.DATA.partial, null);
    assert.ok(body(ctx).contains("artifact-preview"), "a preview nvcc never checked keeps its mark");
    assert.ok(body(ctx).contains("artifact-preview-unchecked"), "and says nvcc never checked it");
    const final = verified();
    ctx.final = final;
    await run(ctx, 'adoptVerdict("k.json", final, {}, "whole-1")');
    assert.strictEqual(ctx.reloads.length, 1, "the verified artifact is loaded whole");
    assert.strictEqual(ctx.reloads[0].data, final);
    assert.ok(!(ctx.DATA === final && ctx.COMPILE_FUNCTIONS.k.split_insns[0].sass === "MOV R2, 42"),
              "NVRTC's row never stands beside the verified artifact");
  }
  // The same verdict over nvcc's whole view, the one the serve compared, joins in place; without the serve's word on
  // which view it compared (an older serve), or over another view, it reloads.
  {
    const ctx = page();
    showing(ctx, nvccWhole());
    ctx.final = verified();
    assert.strictEqual(await run(ctx, 'adoptVerdict("k.json", final, {}, "whole-1")'), true);
    assert.strictEqual(ctx.reloads.length, 0);
    assert.strictEqual(ctx.DATA, ctx.final);
    for (const said of [undefined, "", "whole-2"]) {
      const c = page();
      showing(c, nvccWhole());
      c.final = verified();
      c.said = said;
      await run(c, 'adoptVerdict("k.json", final, {}, said)');
      assert.strictEqual(c.reloads.length, 1, "view " + JSON.stringify(said) + " is not the view on screen");
    }
  }
  // Nvcc disagreed, and its view's load took the preview's mark off the page before the SASS pane
  // drew nvcc's rows. While the pane holds the preview's rows for their replacement's columns, they keep a mark.
  {
    const ctx = page();
    showing(ctx, preview());
    ctx.sassRenderKey = run(ctx, "sassRenderIdentity()");
    ctx.$("sass").firstElementChild = {};
    run(ctx, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");    // the preview's rows draw
    showing(ctx, nvccWhole());                                                    // loadKernel of nvcc's view
    assert.ok(!body(ctx).contains("artifact-preview"));
    ctx.columnsPending = new Promise(() => {});
    assert.strictEqual(run(ctx, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)"), true);
    const pane = ctx.$("sassPane").classList;
    assert.ok(pane.contains("sass-held") && !pane.contains("sass-wait"), "the preview's rows are still on screen");
    assert.ok(body(ctx).contains("artifact-preview") || pane.contains("sass-preview-held"),
              "the preview's rows on screen wear a preview mark");
    // hidden after the hold's second, they need no mark; nvcc's rows drawn, neither
    ctx.timers.find((t) => t.ms === 1000).fn();
    assert.ok(pane.contains("sass-wait") && !pane.contains("sass-preview-held"));
    ctx.columnsPending = null;
    assert.strictEqual(run(ctx, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)"), false);
    assert.ok(!pane.contains("sass-preview-held") && !pane.contains("sass-held"));
    assert.strictEqual(ctx.sassDrawn.preview, false);
  }
  // the upgrade's verified artifact replaced a preview nvcc never confirmed on screen: NVRTC's rows go at once, never
  // held beside the verdict, and so do held ones once the verdict lands
  {
    const ctx = page();
    showing(ctx, preview());
    ctx.sassRenderKey = run(ctx, "sassRenderIdentity()");
    ctx.$("sass").firstElementChild = {};
    run(ctx, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    showing(ctx, verified());
    ctx.columnsPending = new Promise(() => {});
    run(ctx, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    const pane = ctx.$("sassPane").classList;
    assert.ok(pane.contains("sass-wait") && !pane.contains("sass-preview-held"), "hidden, not held, beside a verdict");
    const c = page();
    showing(c, preview());
    c.sassRenderKey = run(c, "sassRenderIdentity()");
    c.$("sass").firstElementChild = {};
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    showing(c, nvccWhole());
    c.columnsPending = new Promise(() => {});
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    assert.ok(c.$("sassPane").classList.contains("sass-preview-held"));
    c.DATA.verified = true;                                                       // the verdict joins in place
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    assert.ok(c.$("sassPane").classList.contains("sass-wait") && !c.$("sassPane").classList.contains("sass-preview-held"));
  }
  // nvcc's rows over nvcc's rows (no preview) hold as before, with no preview mark
  {
    const ctx = page();
    showing(ctx, nvccWhole());
    ctx.sassRenderKey = run(ctx, "sassRenderIdentity()");
    ctx.$("sass").firstElementChild = {};
    run(ctx, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    showing(ctx, nvccWhole("MOV R2, 8"));
    ctx.columnsPending = new Promise(() => {});
    run(ctx, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    assert.ok(ctx.$("sassPane").classList.contains("sass-held"));
    assert.ok(!ctx.$("sassPane").classList.contains("sass-preview-held"));
  }
  // Nvcc confirmed the preview, and its rows name a toolkit header NVRTC's line table could not.
  // The header joins the source navigator, and the rows on screen are nvcc's, whole.
  {
    const ctx = page();
    showing(ctx, preview());
    run(ctx, "LIBFILES = libraryFiles(DATA)");
    assert.strictEqual(ctx.LIBFILES.length, 0);
    const whole = Object.assign(nvccWhole("MOV R2, 42"), { preview_check: { same: true } });
    ctx.whole = whole;
    assert.strictEqual(await run(ctx, 'adoptWhole("k.json", DATA, whole, {})'), true);
    assert.strictEqual(ctx.reloads.length, 0);
    assert.strictEqual(ctx.LIBFILES.map((f) => f.path).join(), "cuda_bf16.hpp");
    assert.strictEqual(ctx.COMPILE_FUNCTIONS.k, whole.functions.k, "nvcc's rows, not the preview's with additions");
    assert.ok(!body(ctx).contains("artifact-preview"));
  }
  // nvcc disagreed, or said nothing about the preview: its view loads whole
  for (const check of [{ same: false, why: "its split_insns of k differ" }, undefined]) {
    const ctx = page();
    showing(ctx, preview());
    ctx.whole = Object.assign(nvccWhole("MOV R2, 7"), check ? { preview_check: check } : {});
    await run(ctx, 'adoptWhole("k.json", DATA, whole, {})');
    assert.strictEqual(ctx.reloads.length, 1);
  }
  // a preview whose build ended (partialEnded) is no longer held for nvcc's whole view: a late one loads whole
  {
    const ctx = page();
    showing(ctx, preview());
    run(ctx, "partialEnded(DATA)");
    ctx.whole = Object.assign(nvccWhole("MOV R2, 42"), { preview_check: { same: true } });
    await run(ctx, 'adoptWhole("k.json", DATA, whole, {})');
    assert.strictEqual(ctx.reloads.length, 1);
  }
  // An agent paired with the page (pairloop.js get ["sass"], and the person's selection) sees no chip: while the rows on
  // screen are a preview, it gets no rows, and a selection of them says they are NVRTC's
  {
    const PL = require(path.join(WEBUI, "pairloop_logic.js"));
    assert.match(PL.logic.previewWhy(preview()), /NVRTC's preview/);
    assert.strictEqual(PL.logic.previewWhy(nvccWhole()), null);
    assert.strictEqual(PL.logic.previewWhy(null), null);
    const src = fs.readFileSync(path.join(WEBUI, "pairloop.js"), "utf8");
    const sassNow = src.slice(src.indexOf("function sassNow("), src.indexOf("function settle("));
    assert.ok(/previewWhy\(shownArtifact\(\)\)/.test(sassNow) && /return \{ why: preview \}/.test(sassNow),
              "get sass refuses a preview's rows");
  }
  // The reply left the panes out, and only the view the serve compared fills them; another
  // view, or a reply that names none, is read whole
  {
    const ctx = page();
    showing(ctx, nvccWhole());
    ctx.view = ctx.DATA;
    const reply = (said) => ({ artifact_json: { kernel: "k", verified: true, compiled: true },
                               artifact_keys: ["kernel", "verified", "compiled", "functions"],
                               artifact_json_omits: ["functions"], ...(said === undefined ? {} : { panes_unchanged_view: said }) });
    for (const said of [undefined, "", "whole-2"]) {
      ctx.reply = reply(said);
      assert.strictEqual(run(ctx, 'withHeldPanes("k.json", view, "T", reply)'), null, "view " + JSON.stringify(said));
    }
    ctx.reply = reply("whole-1");
    const out = run(ctx, 'withHeldPanes("k.json", view, "T", reply)');
    assert.ok(out && out.functions === ctx.DATA.functions && out.verified === true);
  }
  // The reply carried no artifact, so the page reads data/<file>, which another tab's build may
  // have replaced: only the artifact of the reply's own cubin joins the rows in place, any other loads whole
  {
    const ctx = page();
    showing(ctx, nvccWhole());
    ctx.fetchBody = Object.assign(verified("MOV R2, 99"), { arch: "sm_89", cubin_sha256: "other-build" });
    await run(ctx, 'adoptVerdict("k.json", undefined, {}, "whole-1", "this-build")');
    assert.strictEqual(ctx.reloads.length, 1, "another build's artifact loads whole");
    assert.strictEqual(ctx.reloads[0].data, ctx.fetchBody);
    for (const sha of [undefined, ""]) {
      const c = page();
      showing(c, nvccWhole());
      c.fetchBody = Object.assign(verified(), { cubin_sha256: "this-build" });
      c.sha = sha;
      await run(c, 'adoptVerdict("k.json", undefined, {}, "whole-1", sha)');
      assert.strictEqual(c.reloads.length, 1, "a reply naming no cubin adopts nothing it read");
    }
    const c = page();
    showing(c, nvccWhole());
    c.fetchBody = Object.assign(verified(), { cubin_sha256: "this-build" });
    assert.strictEqual(await run(c, 'adoptVerdict("k.json", undefined, {}, "whole-1", "this-build")'), true);
    assert.strictEqual(c.reloads.length, 0);
    assert.strictEqual(c.DATA, c.fetchBody);
  }
  // The verdict joins in place while the pane still holds a listing for the new rows' columns.
  // NVRTC's held rows go at once, and so does any held listing that is not the verified rows; one that is keeps its hold
  {
    const hold = (drawnView, nextView) => {
      const c = page();
      showing(c, drawnView);
      c.sassRenderKey = run(c, "sassRenderIdentity()");
      c.$("sass").firstElementChild = {};
      run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
      showing(c, nextView);
      c.columnsPending = new Promise(() => {});
      run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
      return c;
    };
    const c1 = hold(preview(), nvccWhole("MOV R2, 42"));
    assert.ok(c1.$("sassPane").classList.contains("sass-preview-held"));
    c1.final = verified("MOV R2, 42");
    await run(c1, 'adoptVerdict("k.json", final, {}, "whole-1")');
    const p1 = c1.$("sassPane").classList;
    assert.ok(p1.contains("sass-wait") && !p1.contains("sass-preview-held"), "the preview's held rows go with the verdict");
    const c2 = hold(nvccWhole("MOV R2, 7"), nvccWhole("MOV R2, 8"));
    assert.ok(c2.$("sassPane").classList.contains("sass-held"));
    c2.final = verified("MOV R2, 8");
    await run(c2, 'adoptVerdict("k.json", final, {}, "whole-1")');
    assert.ok(c2.$("sassPane").classList.contains("sass-wait"), "another build's held rows go with the verdict");
    const c3 = hold(nvccWhole("MOV R2, 8"), Object.assign(nvccWhole("MOV R2, 8"), { view_id: "whole-1" }));
    c3.final = verified("MOV R2, 8");
    await run(c3, 'adoptVerdict("k.json", final, {}, "whole-1")');
    const p3 = c3.$("sassPane").classList;
    assert.ok(p3.contains("sass-held") && !p3.contains("sass-wait"), "the verified rows' own listing keeps its hold");
  }
  // An edit of a kernel with a __sass__ block: the early view keeps the previous build's patched listing on screen,
  // dimmed and marked insass-prev, until the patch applies. When the verified artifact lands, its marker rows wait for
  // the patch, and the marked previous listing keeps its hold rather than the pane going blank; the hold still ends
  // after its second
  {
    const c = page();
    showing(c, Object.assign(verified("FFMA R2, R2, 3, R4"), { phase: "parts", view_id: "patched" }));
    c.sassRenderKey = run(c, "sassRenderIdentity()");
    c.$("sass").firstElementChild = {};
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");          // the patched rows draw
    run(c, 'endSassHold(); $("sassPane").classList.add("sass-held", "insass-veiled", "insass-prev")');   // the early view
    showing(c, verified("BRA `(.L_x_0)"));                                             // the verified marker rows
    c.columnsPending = new Promise(() => {});                                          // waiting for the patch
    assert.strictEqual(run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)"), true);
    const pane = c.$("sassPane").classList;
    assert.ok(pane.contains("sass-held") && !pane.contains("sass-wait"), "the marked previous listing stays on screen");
    run(c, "heldBesideVerdict()");
    assert.ok(pane.contains("sass-held") && !pane.contains("sass-wait"), "and the verdict keeps it there");
    c.timers.find((t) => t.ms === 1000).fn();
    assert.ok(pane.contains("sass-wait"), "until the hold's second ends");
  }
  // The same edit as the page meets it: the verified artifact comes before the pre-patch veil is on the pane, its
  // inline SASS not applied yet (inline_sass.blocks, not patched), and its marker rows wait for the patch. The previous
  // listing keeps its hold, through the verdict and through the patch's answer, and so it does when the patch fails
  // (a half-typed instruction), where the next render brings the same marker rows again
  for (const outcome of ["patched", "failed"]) {
    const c = page();
    showing(c, Object.assign(verified("FFMA R2, R2, 3, R4"), { phase: "parts", view_id: "patched" }));
    c.sassRenderKey = run(c, "sassRenderIdentity()");
    c.$("sass").firstElementChild = {};
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    showing(c, Object.assign(verified("BRA `(.L_x_0)"), { inline_sass: { blocks: 1 } }));
    c.columnsPending = new Promise(() => {});
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    const pane = c.$("sassPane").classList;
    assert.ok(pane.contains("sass-held") && !pane.contains("sass-wait"), outcome + ": held through the verdict");
    run(c, "heldBesideVerdict()");
    if (outcome === "patched") {
      c.COMPILE_FUNCTIONS = { k: { split_insns: [{ sass: "FFMA R2, R2, 5, R4", addr: 0 }] } };   // the patch's rows
      run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    } else {
      run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");             // the same marker rows
    }
    assert.ok(pane.contains("sass-held") && !pane.contains("sass-wait"), outcome + ": still held");
  }
  // An edit that changes only scheduling keeps every instruction's text and changes its encoding: under a verified
  // artifact the held listing goes, and a listing with the same encodings keeps its hold
  {
    const coded = (ic) => Object.assign(nvccWhole("MOV R2, 7"), { functions: { k: { split_insns: [
      { sass: "MOV R2, 7", addr: 0, ic } ] } } });
    const c = page();
    showing(c, coded("000000000000000000000000000ffde0"));
    c.sassRenderKey = run(c, "sassRenderIdentity()");
    c.$("sass").firstElementChild = {};
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    showing(c, Object.assign(coded("000000000000000000000000001fe5e0"), { verified: true }));
    c.columnsPending = new Promise(() => {});
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    assert.ok(c.$("sassPane").classList.contains("sass-wait"), "another encoding is not the verified rows");
    const d = page();
    showing(d, coded("000000000000000000000000000ffde0"));
    d.sassRenderKey = run(d, "sassRenderIdentity()");
    d.$("sass").firstElementChild = {};
    run(d, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    showing(d, Object.assign(coded("000000000000000000000000000ffde0"), { verified: true }));
    d.columnsPending = new Promise(() => {});
    run(d, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    const p = d.$("sassPane").classList;
    assert.ok(p.contains("sass-held") && !p.contains("sass-wait"), "the same encodings keep their hold");
  }
  // A verified slice joins in place while the pane holds another listing for the new rows' columns: that listing goes
  {
    const slice = (sass, extra) => Object.assign({ kernel: "k", arch: "sm_120a", phase: "parts", compiled: true,
      upgrade_token: "T", slice: { function: "k", functions: ["k"] },
      functions: { k: { split_insns: [{ sass, addr: 0 }] } } }, extra || {});
    const c = page();
    showing(c, slice("MOV R2, 7"));
    c.loadTarget = "k.json";
    c.sassRenderKey = run(c, "sassRenderIdentity()");
    c.$("sass").firstElementChild = {};
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    showing(c, slice("MOV R2, 8"));
    c.columnsPending = new Promise(() => {});
    run(c, "holdSass(COMPILE_FUNCTIONS.k, COMPILE_FUNCTIONS.k.split_insns)");
    assert.ok(c.$("sassPane").classList.contains("sass-held"));
    c.payload = slice("MOV R2, 8", { verified: true, phase: undefined });
    delete c.payload.phase;
    assert.strictEqual(await run(c, 'adoptSlice("k.json", payload, {}, true)'), true);
    assert.strictEqual(c.reloads.length, 0);
    const pane = c.$("sassPane").classList;
    assert.ok(pane.contains("sass-wait"), "the held listing goes with the slice's verdict");
  }
  console.log("nvrtc_preview_page: ok");
})().catch((e) => { console.error(e); process.exit(1); });
