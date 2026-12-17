"use strict";
// The merged main view on the Panes framework: line-part attribution (original / split / SASS / PTX) plus
// register bindings. app_*.js load first and share this top-level scope; main() below starts the page.

// Live-loop hooks (liveedit.js). The SASS view strip's binary group: original | active pN, or pre-patch | patched pN.
let ACTIVE_SASS_STARTED_AT = 0;
let ACTIVE_SASS_ERROR = null;     // the last active-analysis refusal, or null

// One painter, pure over the module state: every change of which listing is on screen ends here.
function paintSassViewStrip() {
  if (!window.SassViewStrip) return;
  const inline = inlineSassBuild();
  const active = ACTIVE_SASS_TARGET;
  const rec = ACTIVE_SASS_META && ACTIVE_SASS_META.record;
  const kind = (rec && rec.kind) || "derived";
  const sha = ((ACTIVE_SASS_META && ACTIVE_SASS_META.cubin_sha256) ||
               (rec && rec.sha256) || "").slice(0, 12);
  const facts = active ? `p${active} · ${kind}${sha ? ` · ${sha}` : ""}` : "";
  const origOn = inline ? isPrePatchSassView() : SASS_BINARY_VIEW === "original";
  const prev = INSASS_LAST_PATCHED && INSASS_LAST_PATCHED.key === insassKey();
  const activeFn = ACTIVE_SASS_OVERRIDES.get(FUNC);
  const latencyExact = !!(activeFn && activeFn.latency);
  const snapBacked = !!(activeFn && activeFn.active_binary &&
    SNAPSHOT_SOURCES.has(activeFn.active_binary.attribution_source));
  const exactNote = `Rows, control gutters${latencyExact ? ", CFG deps and latency" : " and CFG deps"} are recomputed from this cubin. ` +
    (latencyExact ? "" : "No latency for this function. ") +
    (snapBacked ? "" : "Rewritten rows have no source or register bindings. ") +
    "The value waveform is hidden.";
  const options = [];
  if (inline) {
      // the pre-patch view is the original view: one flag (setSassBinaryView)
    options.push({ key: "original", label: "pre-patch", on: origOn || !!ACTIVE_SASS_ERROR,
      title: "The compiled program before inline SASS was applied. This unpatched build cannot run." });
    let label, title;
    if (active) {
      // an unverified schedule says so on the label
      const uv = rec && rec.unverified_schedule;
      const uvb = uv && window.OutputPane && OutputPane.scheduleBadge
        ? OutputPane.scheduleBadge(rec.schedule_verdict) : { pending: false, text: "UNVERIFIED schedule" };
      label = `patched ${facts.split(" · ")[0]}` + (uv ? (uvb.pending ? " · checking…" : " · unverified") : "");
      title = (uv ? `${uvb.text} (${uv.reason || "not verified"}): ` +
        "rows below their scheduling floor may read stale values. " : "") +
        `patched ${facts}. ` + exactNote;
    } else if (INSASS_PATCHING) {
      const n = INSASS_PATCHING.blocks;
      label = "patching" + (n ? ` ${n} block${n === 1 ? "" : "s"}` : "") + "…";
      title = "Applying inline SASS. " + (prev ? "The last patched instructions stay visible until the new build is ready."
                                         : "The instructions will appear when the build is ready.");
    } else {
      label = "not patched";
      title = "Inline SASS has not been applied to this build. Check the source errors and build again.";
    }
    if (ACTIVE_SASS_ERROR) title = `active analysis unavailable: ${ACTIVE_SASS_ERROR}`;
    options.push({ key: "active", label, on: !origOn && !ACTIVE_SASS_ERROR, title,
                   clock: true, pending: !!(rec?.unverified_schedule && rec?.schedule_verdict?.pending),
                   startedAt: rec?.schedule_verdict?.pending ? KElapsed.start(rec.schedule_verdict) : INSASS_PATCHING?.startedAt ?? ACTIVE_SASS_STARTED_AT,
                   busy: !!(INSASS_PATCHING || INSASS_ACTIVE_LOADING),
                   disabled: !!ACTIVE_SASS_ERROR });
    // before the first /api/patches answer the page does not know whether it is patched
    if (!active && !INSASS_PATCHING && !ACTIVE_SASS_RESOLVED) options.length = 0;
  } else if (active) {
    options.push({ key: "original", label: "original", on: origOn || !!ACTIVE_SASS_ERROR,
      title: "p0: the source compiler's original cubin and compile-time mappings",
      help: true });
    options.push({ key: "active", label: `active p${active}`, on: !origOn && !ACTIVE_SASS_ERROR,
      clock: true, pending: !!(rec?.unverified_schedule && rec?.schedule_verdict?.pending),
                   startedAt: rec?.schedule_verdict?.pending ? KElapsed.start(rec.schedule_verdict) : INSASS_PATCHING?.startedAt ?? ACTIVE_SASS_STARTED_AT,
                   busy: !!(INSASS_PATCHING || INSASS_ACTIVE_LOADING), disabled: !!ACTIVE_SASS_ERROR,
      title: ACTIVE_SASS_ERROR
        ? `active analysis unavailable: ${ACTIVE_SASS_ERROR} · showing original`
        : INSASS_ACTIVE_LOADING
          ? `loading exact active p${active} · ${FUNC} (original rows shown temporarily)`
          : `active ${facts}. ` + exactNote });
  }
  const peek = !!PATCH_PEEK;
  // a failed active analysis falls back to the original rows, with the reason in a note
  SassViewStrip.set("binary", {
    label: "SASS listing: original or active binary",
    options, dim: peek,
    note: (ACTIVE_SASS_ERROR && options.length) ? "active analysis unavailable: original rows shown" : "",
    noteKind: "bad", noteTitle: ACTIVE_SASS_ERROR || "",
    dimTitle: "a ktime shard listing is on screen; pick baseline, or one of " +
              "these, to come back to the binary views",
    onPick: (key) => {
      if (window.OutputPane && OutputPane.clearKtimePickError) OutputPane.clearKtimePickError();
      if (PATCH_PEEK) clearPatchSassPeek();
      else peekSassTok++;   // a shard pick still in flight answers for a view no longer chosen
      setPrePatchSassView(key === "original");
    },
  });
}

function paintActiveSassProvenance(error) {
  // the analysis has answered either way, so the load-time veil comes down
  const loadingNoteUp = INSASS_VEIL_PAINTED;
  INSASS_ACTIVE_LOADING = false;
  ACTIVE_SASS_ERROR = error ? String(error) : null;
  // a failed load must not leave "loading SASS…" up: draw the original rows with the reason
  if (error && loadingNoteUp && DATA && FUNC && functionSection(FUNC)) renderSass();
  paintSassViewStrip();
}

function paintActiveSassLoading(fn) {
  // raised before the strip paints, so any render this turn already sees it
  ACTIVE_SASS_STARTED_AT = performance.now(); INSASS_ACTIVE_LOADING = true;
  ACTIVE_SASS_ERROR = null;
  applyPrePatchVeil();
  paintSassViewStrip();
}

function setSassBinaryView(view) {
  if (view !== "active" && view !== "original") return;
  SASS_BINARY_VIEW = view;
  // on an inline-SASS build "show original" is the pre-patch view: one flag
  setPrePatchFlag(view === "original");
  if (!DATA || !FUNC || !COMPILE_FUNCTIONS[FUNC]) return;
  if (view === "original") {
    rerenderCurrentFunction();
    paintActiveSassProvenance();
    return;
  }
  const active = ACTIVE_SASS_OVERRIDES.get(FUNC);
  if (active) {
    rerenderCurrentFunction();
    paintActiveSassProvenance();
  } else if (ACTIVE_SASS_TARGET && loadedFile) {
    paintActiveSassLoading(FUNC);
    refreshActiveSass({
      name: String(loadedFile).replace(/\.json$/, ""),
      target: ACTIVE_SASS_META || ACTIVE_SASS_TARGET,
    }).catch(() => {});
  }
}

// Inline SASS: while the patch runs the pane keeps the previous patched SASS (or nothing), never the marker loops;
// a note and one control in the one-line pane header say so, so nothing moves. A view whose rows are the patched
// program already (`inline_sass.patched`, a visitor's compile-only build) has no marker loops to hide.
function inlineSassBuild() {
  const b = DATA && DATA.inline_sass;
  if (!b || typeof b !== "object" || b.patched) return false;
  const n = Number(b.blocks);
  return isFinite(n) && n > 0;
}
// The marker loops are on screen whenever an inline-SASS build shows the original compile.
function prePatchOnScreen() {
  return inlineSassBuild() &&
         (!ACTIVE_SASS_TARGET || SASS_BINARY_VIEW === "original" ||
          INSASS_ACTIVE_LOADING);
}
// The contract other lanes read: is the user deliberately looking at the pre-patch SASS? Mirrored on
// #sassPane[data-prepatch-view] and announced as `kernelscope:prepatch-view`.
function isPrePatchSassView() {
  return SASS_BINARY_VIEW === "original" ||
         !!(INSASS_PREPATCH_VIEW && prePatchOnScreen());
}
function setPrePatchFlag(on) {
  INSASS_PREPATCH_VIEW = !!on;
  const pane = $("sassPane");
  const now = isPrePatchSassView();
  if (pane) pane.dataset.prepatchView = now ? "1" : "";
  try {
    window.dispatchEvent(new CustomEvent("kernelscope:prepatch-view", {
      detail: { on: now, name: String(loadedFile || "").replace(/\.json$/, ""),
                patching: !!INSASS_PATCHING } }));
  } catch (e) {}
}
// While the patch runs the marker rows come from the artifact; after it, the original/active selector swaps.
function setPrePatchSassView(on) {
  if (INSASS_PATCHING) {
    setPrePatchFlag(on);
    if (DATA && FUNC && functionSection(FUNC)) renderSass();
    else applyPrePatchVeil();
    return;
  }
  setSassBinaryView(on ? "original" : "active");
  // no active patch: nothing to swap in, so paint from the flag alone
  if (!ACTIVE_SASS_TARGET && DATA && FUNC && functionSection(FUNC)) renderSass();
  paintSassViewStrip();
}
function prePatchVeiled() {
  if (!prePatchOnScreen() || INSASS_PREPATCH_VIEW) return false;
  // Not before the first /api/patches answer: it would blink the pane on every patched load. A kernel whose last
  // build was not patched keeps its note while the next build reloads, rather than blinking the marker rows.
  return !!INSASS_PATCHING || ACTIVE_SASS_RESOLVED || $("sassPane")?.dataset.unpatched === insassKey();
}
// The held rows include links to exact instruction bits on one architecture.
function insassKey() { return [String(loadedFile || "").replace(/\.json$/, ""), FUNC, DATA?.arch].join("\n"); }
// Pure. While the active SASS loads the line stays neutral: "NOT in this cubin" read as an error beside "patched p1".
function prePatchVeilNote(patching, loading, startedAt) {
  if (loading && !patching)
    return '<div class="insass-hidden-note insass-loading">' + KElapsed.wait("loading SASS…", startedAt) + '</div>';
  return '<div class="insass-hidden-note">' + (patching
    ? KElapsed.wait("Applying inline SASS…", patching.startedAt ?? startedAt, {title: "The instructions will appear when the build is ready."})
    : "Inline SASS has not been applied to this build. " +
      '<button type="button" data-ks-act="source-rebuild">Build again</button> ' +
      '<button type="button" data-ks-act="source-problems">Show errors</button>') + '</div>';
}
// Called at the end of every SASS render, so no re-render can leak the marker rows.
function applyPrePatchVeil() {
  const pane = $("sassPane"), el = $("sass"), cnt = $("sassCount");
  if (!pane || !el) return;
  const veil = prePatchVeiled();
  const lifted = !veil && pane.classList.contains("insass-veiled");
  pane.classList.toggle("insass-veiled", veil);
  // reserve the view strip's row from the first paint (loading.css) so the listing does not drop by it
  pane.classList.toggle("svs-reserve", inlineSassBuild());
  if (!veil) {
    INSASS_VEIL_PAINTED = false;
    pane.classList.toggle("insass-prev", false);
    paintSassViewStrip();
    // The veil turns the Source joins off (app_source.js sourceJoins), so the line marks built under it are empty.
    // Build them again once it is down, or a SASS row's hover lights no Source line.
    if (lifted) queueMicrotask(refreshSourceMarks);
    return;
  }
  const prev = INSASS_LAST_PATCHED && INSASS_LAST_PATCHED.key === insassKey() ? INSASS_LAST_PATCHED : null;
  el.innerHTML = prev ? prev.html : prePatchVeilNote(INSASS_PATCHING, INSASS_ACTIVE_LOADING, ACTIVE_SASS_STARTED_AT);
  // the held rows, not the listing renderSass just drew (globalThis: tests run this function under node); an unpatched
  // build shows no rows at all, so the SM Latency Model, the register strip and the column header have none to describe.
  // The next build shows no rows either until it lands, so they stay gone through it instead of flashing back.
  const unpatched = !prev && (INSASS_PATCHING ? pane.dataset.unpatched === insassKey() : !INSASS_ACTIVE_LOADING);
  if (prev) globalThis.SassFlow?.clearCurrent("held");
  else if (unpatched) globalThis.SassFlow?.clearCurrent("unpatched");
  if (cnt) cnt.textContent = prev ? prev.count : "";
  pane.classList.toggle("insass-prev", !!prev);
  if (unpatched) pane.dataset.unpatched = insassKey();
  INSASS_VEIL_PAINTED = true;
  paintSassViewStrip();
}
// Called once a patch has landed and painted: the next patch shows these rows instead of marker loops.
function keepPatchedSassSnapshot() {
  const el = $("sass"), cnt = $("sassCount");
  if (!el || INSASS_VEIL_PAINTED) return;
  if (!inlineSassBuild() || !ACTIVE_SASS_TARGET ||
      SASS_BINARY_VIEW !== "active") return;
  delete $("sassPane").dataset.unpatched;
  INSASS_LAST_PATCHED = {
    key: insassKey(),
    html: el.innerHTML,
    count: cnt ? cnt.textContent : "",
  };
}

// While liveedit.js's patch window is open the cubin on record holds the marker loops.
document.addEventListener("kscope:inline-sass-patching", (e) => {
  const d = (e && e.detail) || {};
  if (d.phase === "start") {
    INSASS_PATCHING = { name: String(d.name || ""), blocks: +d.blocks || 0, startedAt: d.startedAt ?? performance.now() };
    setPrePatchFlag(false);
    applyPrePatchVeil();
    return;
  }
  const wasVeiled = INSASS_VEIL_PAINTED;
  INSASS_PATCHING = null;
  // A landed patch painted its own rows: keep them for the next patch of this kernel to show.
  if (!wasVeiled) keepPatchedSassSnapshot();
  // A patch that did not land leaves the marker rows as the cubin, so they paint back.
  if (wasVeiled && DATA && FUNC && functionSection(FUNC)) renderSass();
  else applyPrePatchVeil();
});
function derivedAttribution(rows) {
  const projects = new Set((FILES || []).map(f => fileKeyOf(f.path)));
  const out = { insns: 0, part_mapped: 0, line_only_library: 0,
                line_only_project: 0, line_only_ambiguous: 0, none: 0 };
  (rows || []).forEach(row => {
    if (!row || row.label != null) return;
    out.insns++;
    if (row.part != null) out.part_mapped++;
    else if (row.line == null) out.none++;
    else if (projects.has(fileKeyOf(row.file))) out.line_only_project++;
    else out.line_only_library++;
  });
  return out;
}

function rerenderCurrentFunction(preserveTrace) {
  if (!DATA || !FUNC || !functionSection(FUNC)) return;
  const fn = FUNC;
  installingActiveSass = true;
  try { selectFunc(fn, preserveTrace); }
  finally { installingActiveSass = false; }
}

// Install /api/latency_recompute's triple: insns and flow travel together so reordered rows never inherit old
// dependency indices; register_map is cleared, as this analysis has not re-proved it.
function installActiveSass(fn, payload, meta) {
  // Clear the veil before anything renders: afterwards left the new rows under it with nothing to lift it.
  INSASS_ACTIVE_LOADING = false;
  const section = payload && payload.functions && payload.functions[fn];
  if (!DATA || !COMPILE_FUNCTIONS[fn] || !section ||
      !Array.isArray(section.insns) || !section.flow) {
    return { ok: false, error: "active-cubin analysis returned no exact rows/flow" };
  }
  const rows = section.insns;
  // Snapshot-backed rows (edit._snapshot_cubin_variant; "snapshot-analysis" while version_pending) carry the
  // line-table join and the snapshot's attribution policy; the live part-less recompute is the fallback.
  const snap = (SNAPSHOT_SOURCES.has(section.attribution_source) ||
                SNAPSHOT_SOURCES.has(payload.attribution_source));
  const snapLabel = snap
    ? (payload.attribution_source === "snapshot-analysis" ||
       section.attribution_source === "snapshot-analysis"
       ? "snapshot-analysis" : "immutable-snapshot")
    : "live-partless-recompute";
  const rmap = (snap && section.register_map &&
                typeof section.register_map === "object")
    ? section.register_map
    : { bindings: [], by_register: {},
        unavailable: "active derived SASS has no re-certified source variable/register map" };
  const effective = Object.assign({}, COMPILE_FUNCTIONS[fn], {
    split_insns: rows,
    flow: section.flow,
    latency: section.latency || null,
    register_map: rmap,
    attribution: (snap && section.attribution) || derivedAttribution(rows),
    active_binary: {
      schema: "lineinfo-split/active-binary@1",
      patch_id: ACTIVE_SASS_TARGET,
      cubin_sha256: payload.cubin_sha256 || null,
      target: payload.target || null,
      attribution_source: snapLabel,
      exact: ["sass", "control", "flow"]
        .concat(section.latency ? ["latency"] : [])
        .concat(snap ? ["source-part-map", "source-line-anchors"] : []),
      unavailable: (snap ? [] : ["source-part-map-for-rewritten-rows",
                                 "register-map"])
        .concat(section.latency ? [] : ["latency"]),
    },
  });
  ACTIVE_SASS_OVERRIDES = new Map(ACTIVE_SASS_OVERRIDES).set(fn, effective);
  if (meta) ACTIVE_SASS_META = Object.assign({}, ACTIVE_SASS_META || {}, meta);
  if (fn === FUNC && SASS_BINARY_VIEW === "active") rerenderCurrentFunction();
  paintActiveSassProvenance();
  return { ok: true };
}

// Look at a ktime shard's listing without activating anything: /api/latency_recompute takes the file its capture keeps
// (serve/latency_ops _inspect_capture_cubin), or on a capture from an older store the retained patch's node id
// (_inspect_cubin); rows the ktime engine inserted (`new_pcs`) wear `.kt-ins`.

function paintPatchPeek() {
  if (window.OutputPane && OutputPane.paintKtimeViewSwitch) OutputPane.paintKtimeViewSwitch();
  paintSassViewStrip();           // the binary group dims under a peek
}

function markPeekRows(insns, newPcs) {
  const want = new Set();
  (newPcs || []).forEach((x) => {
    const a = typeof x === "number" ? x : parseInt(String(x), 16);
    if (isFinite(a)) want.add(a);
  });
  if (!want.size) return { rows: insns, inserted: 0 };
  let n = 0;
  const rows = insns.map((ins) => {
    if (!ins || ins.addr == null || !want.has(Number(ins.addr))) return ins;
    n++;
    return Object.assign({}, ins, { ktime_new: true });
  });
  return { rows: rows, inserted: n };
}

// -> the peek's detail, or {ok: false, error} (with superseded: true when a later pick took over); the strip says a
// refusal (outputpane_ktime.js selectKtimeView).
async function peekPatchSass(opts) {
  opts = opts || {};
  const name = String(opts.name || "").replace(/\.json$/, "");
  const loadedName = String(loadedFile || "").replace(/\.json$/, "");
  const kept = opts.capture_file ? String(opts.capture_file) : null;
  const pid = kept ? null : Number(opts.patch_id);
  const fn = opts.function || FUNC;
  if (!DATA || !name || name !== loadedName)
    return { ok: false, error: "that capture belongs to another artifact" };
  if (!kept && (!Number.isInteger(pid) || pid <= 0))
    return { ok: false, error: "this shard has no recorded cubin to show" };
  if (!COMPILE_FUNCTIONS[fn])
    return { ok: false, error: `this artifact has no function ${fn}` };
  if (fn !== FUNC) selectFunc(fn);
  const artifact = DATA, attempt = ++peekSassTok;
  const lt = await Panes.httpPost("api/latency_recompute",
                                  kept ? { name: name, function: fn, capture_file: kept }
                                       : { name: name, function: fn, patch_id: pid });
  if (DATA !== artifact || attempt !== peekSassTok || FUNC !== fn)
    return { ok: false, superseded: true, error: "shard SASS inspection superseded" };
  const r = lt.json;
  const section = r && r.functions && r.functions[fn];
  if (!r || !section || !Array.isArray(section.insns) || !section.flow)
    return { ok: false, error: (r && (r.error || r.stage)) || `HTTP ${lt.status || "?"}` };
  const marked = markPeekRows(section.insns, opts.new_pcs);
  const eff = Object.assign({}, COMPILE_FUNCTIONS[fn], {
    split_insns: marked.rows,
    flow: section.flow,
    latency: section.latency || null,
    // never built from source: no register map was re-proved for it
    register_map: { bindings: [], by_register: {},
      unavailable: "an instrumented ktime shard has no source variable map" },
    attribution: derivedAttribution(marked.rows),
    active_binary: {
      schema: "lineinfo-split/active-binary@1",
      patch_id: pid,
      cubin_sha256: r.cubin_sha256 || null,
      target: r.target || null,
      attribution_source: "ktime-shard",
      exact: ["sass", "control", "flow"].concat(section.latency ? ["latency"] : []),
      unavailable: ["source-part-map-for-inserted-rows", "register-map"],
    },
  });
  PATCH_PEEK = { name: name, file: loadedFile, patch_id: pid, listing: kept || String(pid), fn: fn,
                 label: String(opts.label || `ktime shard`),
                 rows: eff, inserted: marked.inserted,
                 marked: (opts.new_pcs || []).length };
  try {
    if (window.KSettings && KSettings.set) KSettings.set("sass.ctrlGutter", true, "ktime-shard");
  } catch (e) {}
  rerenderCurrentFunction();
  paintPatchPeek();
  const detail = { ok: true, name: name, patch_id: pid, function: fn,
                   rows: marked.rows.length, inserted: marked.inserted };
  window.dispatchEvent(new CustomEvent("kernelscope:patch-peek",
                                       { detail: detail }));
  return detail;
}

function clearPatchSassPeek() {
  peekSassTok++;
  const was = PATCH_PEEK;
  PATCH_PEEK = null;
  if (was && DATA && COMPILE_FUNCTIONS[was.fn]) {
    if (was.fn === FUNC) rerenderCurrentFunction();
  }
  paintPatchPeek();
  window.dispatchEvent(new CustomEvent("kernelscope:patch-peek",
                                       { detail: { ok: true, cleared: true } }));
  return { ok: true, cleared: !!was };
}

// The SASS pane holds a live kernel's listing until the cubin it shows is known (app_sass.js holdSass): the asks
// in flight, and what the last one that settled was for (the artifact in hand, the function, the active patch).
let ACTIVE_SASS_ASKS = 0, ACTIVE_SASS_SETTLED = null;
// the asks in flight per artifact, so one still out for another kernel's artifact holds nothing up here
const ACTIVE_SASS_ASKS_OF = new Map();
async function refreshActiveSass(opts) {
  const data = DATA;
  ACTIVE_SASS_ASKS++;
  ACTIVE_SASS_ASKS_OF.set(data, (ACTIVE_SASS_ASKS_OF.get(data) || 0) + 1);
  try { return await refreshActiveSassNow(opts); }
  finally {
    ACTIVE_SASS_ASKS--;
    const left = ACTIVE_SASS_ASKS_OF.get(data) - 1;
    if (left > 0) ACTIVE_SASS_ASKS_OF.set(data, left); else ACTIVE_SASS_ASKS_OF.delete(data);
    if (!ACTIVE_SASS_ASKS) ACTIVE_SASS_SETTLED = { data: DATA, fn: FUNC, target: ACTIVE_SASS_TARGET };
    document.dispatchEvent(new CustomEvent("kscope:active-sass-settled"));
  }
}
// The artifact on screen is not read yet: a build's verified view lands before its ask settles the active patch, and
// until then SHOWN, the state a checkout says it leaves, may be the state before it (app_state.js undoStep waits,
// the reported case).
function activeSassUnread() {
  return !ACTIVE_SASS_RESOLVED && ACTIVE_SASS_ASKS_OF.has(DATA);
}
// A read that failed (a 5xx from a busy serve, a dropped connection) leaves a live artifact unread with nothing out:
// an arrow asks once more before it goes, rather than leave from the state before the build. True when it
// asked.
function activeSassReread() {
  if (ACTIVE_SASS_RESOLVED || ACTIVE_SASS_ASKS_OF.has(DATA) || !DATA || LOOK || DATA.unbuilt ||
      isPreVerifyArtifact(DATA) || !isLive(KINDEX[loadedFile], loadedFile)) return false;
  refreshActiveSass({ name: String(loadedFile).replace(/\.json$/, "") }).catch(() => {});
  return true;
}
// null when the rows functionSection gives are the ones to show; else a promise that settles with the next ask:
// before the first /api/patches answer of a live load, or while the active patch's rows of FUNC are on their way.
function activeSassUnknown() {
  if (!DATA || LOOK || PATCH_PEEK || DATA.unbuilt || isPreVerifyArtifact(DATA) || SASS_BINARY_VIEW === "original" ||
      !isLive(KINDEX[loadedFile], loadedFile)) return false;
  // the patch's rows of FUNC are read after its first draw is asked for (selectFunc), so they are unknown until
  // an ask for this function and patch has settled, whatever it found
  const s = ACTIVE_SASS_SETTLED, mine = !!s && s.data === DATA;
  if (!ACTIVE_SASS_RESOLVED) return ACTIVE_SASS_ASKS > 0 || !mine;
  if (!ACTIVE_SASS_TARGET || ACTIVE_SASS_OVERRIDES.has(FUNC)) return false;
  return ACTIVE_SASS_ASKS > 0 || !(mine && s.fn === FUNC && s.target === ACTIVE_SASS_TARGET);
}
function activeSassPending() {
  return activeSassUnknown()
    ? new Promise((res) => document.addEventListener("kscope:active-sass-settled", () => res(), { once: true }))
    : null;
}

// History -> pane sync. target is a patches response or an active patch id, else one GET /api/patches; `force`
// re-reads held rows (sassmarks.js stale_listing says the rows on screen are not the active patch's).
async function refreshActiveSassNow(opts) {
  // The early view: /api/patches is refused (409) until the upgrade lands, and the verified paint refreshes then.
  if (isPreVerifyArtifact(DATA)) return null;
  if (LOOK) return { ok: false, error: "look mode: the frozen build is on screen" };
  opts = opts || {};
  const name = String(opts.name || "").replace(/\.json$/, "");
  const expectedFile = loadedFile;
  const loadedName = String(loadedFile || "").replace(/\.json$/, "");
  if (!DATA || !FUNC || !name || name !== loadedName) {
    return { ok: false, error: "artifact switched before active SASS refresh" };
  }
  const tok = ++activeSassTok;
  let state = opts.target;
  if (typeof state === "number") state = { active_patch: state };
  // `onActive` (liveinline.js runReady sends an armed Run naming the active patch and the state shown) runs when this
  // refresh makes its target active, before the listeners and the panes repaint. A refresh that has to read the active
  // patch first never calls it, so that path sends its Run after the chain, as before: a request sent ahead differs
  // from the chain's own when the catalog lands in between and names the patch's version, and this keeps that
  // race to the path that already had it.
  let onActive = typeof opts.onActive === "function" ? opts.onActive : null;
  if (!state || typeof state !== "object" || state.active_patch == null) {
    onActive = null;
    state = await Panes.fetchPatches(name);
  }
  if (tok !== activeSassTok || expectedFile !== loadedFile)
    return { ok: false, superseded: true, error: "active SASS refresh superseded" };
  if (!state || state.active_patch == null) {
    return { ok: false, error: "could not read active SASS history" };
  }
  const active = Number(state.active_patch);
  if (!Number.isInteger(active) || active < 0) {
    return { ok: false, error: "active SASS history returned an invalid id" };
  }
  // Known now: before this an inline-SASS build must not be judged unpatched (prePatchVeiled).
  ACTIVE_SASS_RESOLVED = true;
  const stack = Array.isArray(state.stack) ? state.stack : [];
  const all = state.patches && typeof state.patches === "object"
    ? state.patches : {};
  // A function switch passes the meta as the target: keep its record when it is this patch's own.
  const rec = all[String(active)] || stack.find(x => x && x.id === active) ||
    (state.record && Number(state.record.id) === active ? state.record : null);

  if (active !== ACTIVE_SASS_TARGET) {
    if (!LOOK) workingArtifactEpoch++;
    ACTIVE_SASS_OVERRIDES = new Map();
    // "show original" is a temporary inspection mode: a history change must reveal its result.
    SASS_BINARY_VIEW = "active";
    setPrePatchFlag(false);
    ACTIVE_SASS_TARGET = active;
    ACTIVE_SASS_META = {
      active_patch: active, record: rec,
      cubin_sha256: rec && rec.sha256,
    };
    noteShown(onActive);
    if (window.KStateBar) KStateBar.repaint();     // "working" names the patch's version
  } else if (rec) {
    ACTIVE_SASS_META = Object.assign({}, ACTIVE_SASS_META || {}, {
      record: rec, cubin_sha256: rec.sha256,
    });
  }
  noteShown();                       // the working state is known now
  // A patched build ends the "no patched rows" words the SM Latency Model kept through the reload (app_sass.js
  // hideHeldSass), so it waits for the rows as the SASS pane does.
  if (active !== 0 && window.SassFlow?.bare?.() === "unpatched") SassFlow.clearCurrent();

  // An inline-SASS record carries its bind report, so a reload repaints the register map from it; the live
  // kscope:inline-sass event stays authoritative for the same patch id.
  if (rec && rec.kind === "inline-sass" &&
      rec.bind_report && typeof rec.bind_report === "object" &&
      Array.isArray(rec.bind_report.instances) &&
      !(INLINE_SASS && INLINE_SASS.patch_id === active &&
        INLINE_SASS.name === name)) {
    INLINE_SASS = {
      name: name, file: loadedFile, patch_id: active,
      payload: Object.assign({ ok: true }, rec.bind_report),
    };
    paintInlineSassDecos();
    // an unverified schedule keeps its banner across a reload
    const uv = rec.unverified_schedule || rec.bind_report.unverified_schedule;
    if (uv && window.OutputPane && OutputPane.showInlineSass) {
      try {
        OutputPane.showInlineSass(Object.assign({ ok: true, op: "apply",
          name: name, patch_id: active, unverified_schedule: uv,
          restored: true }, rec.bind_report));
      } catch (e) {}
    }
  }

  if (active === 0) {
    ACTIVE_SASS_OVERRIDES = new Map();
    ACTIVE_SASS_META = { active_patch: 0, record: null };
    rerenderCurrentFunction();
    paintActiveSassProvenance();
    const result = { ok: true, active_patch: 0, target: { cubin: "base", patch_id: 0 } };
    window.dispatchEvent(new CustomEvent("kernelscope:active-sass", { detail: result }));
    return result;
  }

  const fn = FUNC;
  const force = !!opts.force;
  const cached = ACTIVE_SASS_OVERRIDES.get(fn);
  // held rows answer only for this patch id
  if (!force && cached && functionSection(fn) === cached &&
      cached.active_binary && Number(cached.active_binary.patch_id) === active) {
    paintActiveSassProvenance();
    return { ok: true, active_patch: active,
             target: cached.active_binary && cached.active_binary.target,
             cubin_sha256: (cached.active_binary || {}).cubin_sha256 };
  }
  const recSha = rec && typeof rec.sha256 === "string" ? rec.sha256 : "";
  const cacheKey = recSha ? `${name}:p${active}:${recSha}:${fn}` : null;
  const cachedPayload = !force && cacheKey && ACTIVE_SASS_CACHE.get(cacheKey);
  if (cachedPayload) {
    ACTIVE_SASS_META = Object.assign({}, ACTIVE_SASS_META || {}, {
      active_patch: active, record: rec,
      cubin_sha256: cachedPayload.cubin_sha256,
    });
    const installed = installActiveSass(fn, cachedPayload);
    if (installed.ok) {
      const result = { ok: true, active_patch: active,
        target: cachedPayload.target,
        cubin_sha256: cachedPayload.cubin_sha256, cached: true };
      window.dispatchEvent(new CustomEvent(
        "kernelscope:active-sass", { detail: result }));
      return result;
    }
  }
  paintActiveSassLoading(fn);
  // No arch: the selected GPU decides on the server (KBOX_BOUNDARY §4); DATA.arch 400'd on an sm_89 boundary.
  const lt = await Panes.httpPost("api/latency_recompute", { name, function: fn }, { ks_role: "panes_rows" });
  const status = lt.status, response = lt.json;
  // The patched rows' pipes are asked before they install, but not awaited: the rows' hold (app_sass.js holdSass)
  // waits for this same ask in flight (panes_sass.js askArch), so the rows still paint labelled, and their other
  // columns' reads (sass_pane) go out alongside it instead of a round trip later.
  if (response && response.functions && DATA && window.Panes && Panes.primePipes)
    Panes.primePipes({ arch: DATA.arch, functions: response.functions, listing: true });
  if (tok !== activeSassTok || expectedFile !== loadedFile || fn !== FUNC) {
    // Superseded: lower the flag only if nothing raised it since, or the newer request's veil drops.
    if (tok === activeSassTok) { INSASS_ACTIVE_LOADING = false; applyPrePatchVeil(); }
    return { ok: false, superseded: true, error: "active SASS refresh superseded" };
  }
  const analyzed = response && response.target && Number(response.target.patch_id);
  const exactSection = response && response.functions &&
    response.functions[fn] && Array.isArray(response.functions[fn].insns) &&
    response.functions[fn].flow;
  if (!response || !exactSection || analyzed !== active) {
    const why = !response ? `network/JSON error (HTTP ${status || "?"})`
      : analyzed !== active
        ? `history changed during analysis (wanted p${active}, got p${analyzed})`
        : (response.error || response.stage || `HTTP ${status}`);
    // Never leave the previous node's rows under a new active chip: fall back visibly to p0.
    ACTIVE_SASS_OVERRIDES = new Map();
    rerenderCurrentFunction();
    paintActiveSassProvenance(String(why));
    return { ok: false, active_patch: active, error: String(why) };
  }
  ACTIVE_SASS_META = Object.assign({}, ACTIVE_SASS_META || {}, {
    active_patch: active, record: rec,
    cubin_sha256: response.cubin_sha256,
  });
  if (cacheKey) {
    ACTIVE_SASS_CACHE.set(cacheKey, response);
    while (ACTIVE_SASS_CACHE.size > 48)
      ACTIVE_SASS_CACHE.delete(ACTIVE_SASS_CACHE.keys().next().value);
  }
  const installed = installActiveSass(fn, response);
  if (!installed.ok) {
    ACTIVE_SASS_OVERRIDES = new Map();
    rerenderCurrentFunction();
    paintActiveSassProvenance(installed.error);
    return { ok: false, active_patch: active, error: installed.error };
  }
  const result = { ok: true, active_patch: active, target: response.target,
                   cubin_sha256: response.cubin_sha256 };
  window.dispatchEvent(new CustomEvent("kernelscope:active-sass", { detail: result }));
  return result;
}

// Patch a build's own version row into the crumb's projection (serve `version_row`) rather than re-read 3 MB.
// The versions this page's own builds made (their replies' version rows): never "newer" than the page, though the
// catalog can land one before the reload shows it (app_state.js newerState).
const BUILT_HERE = new Set();
function applyVersionRow(row) {
  const put = putVersionRow(row);
  if (put) BUILT_HERE.add(row.desc.id);
  // a catalog read already out may land later without this row: it is put back then (app_traces.js:loadVindex)
  // (one per version, the newest few: a catalog read prunes them, and a build loop with none in between stays small)
  if (put && typeof vindexRows !== "undefined") {
    vindexRows = vindexRows.filter(r => r.row.desc.id !== row.desc.id).concat([{ at: vindexAsked, row }]).slice(-16);
  }
  return put;
}
function putVersionRow(row) {
  if (!row || typeof row !== "object" || !VINDEX) return false;
  const d = row.desc;
  if (!d || typeof d !== "object" || typeof d.id !== "string") return false;
  const vs = VINDEX.versions;
  const i = vs.findIndex(v => v && v.id === d.id);
  if (i >= 0) vs[i] = d; else vs.push(d);
  VINDEX.aliases = Object.assign(VINDEX.aliases || {}, row.aliases || {});
  if (i < 0 && window.KVName) KVName.index(vs.map(x => x && x.id));
  if (window.KSassArch) KSassArch.paint();
  return true;
}

// The picker refresh is off the paint path (it delayed "painted" ~400 ms): the selector fills from the reply's
// index at once, then subjects + vindex refresh. The signature is what the selector reads from those loads.
// loadSubjects and loadSubjectRows replace SUBJECTS whole and nothing edits it, so its half is kept per payload object;
// VINDEX is edited in place (applyVersionRow), so its half is read each time.
let SUBJ_SIG = null;
// A forced reload needs the subject projection read by the current catalog refresh.
let catalogRefresh = null, reloadAsked = 0;
// One reload from catalog wait through publication. choice is undefined until a new intent, or null for default.
let reloadPending = null;   // {file, choice}, also carried by the loaders as opts.reload
let loadReload = null;      // the logical reload owning the current loader, including internal slice handoffs
function selectorInputsSig() {
  const S = typeof SUBJECTS === "undefined" ? null : SUBJECTS;
  const V = typeof VINDEX === "undefined" ? null : VINDEX;
  const vs = (V && V.versions) || [];
  if (!SUBJ_SIG || SUBJ_SIG.of !== S) SUBJ_SIG = { of: S, sig: JSON.stringify(S ? [S.projects, S.scratch] : null) };
  return SUBJ_SIG.sig + "|" + JSON.stringify(
    V ? [vs.length, vs.length ? vs[vs.length - 1] && vs[vs.length - 1].id : null, V.aliases || null] : null);
}
// `built`: the artifact a build just saved, whose own rows of the subject list are read again (loadSubjectRows) rather
// than the whole list; without it the whole list is read.
async function refreshIndex(inlineIdx, versionRow, opts, built) {
  try {
    const wellFormed = inlineIdx && typeof inlineIdx === "object" &&
      Array.isArray(inlineIdx.kernels) &&
      inlineIdx.kernels.every(k => k && typeof k === "object" &&
                                   typeof k.file === "string");
    if (typeof Panes !== "undefined" && Panes.readChanged) {
      Panes.readChanged("vindex");
      Panes.readChanged("subjects");
    }
    // the catalog moved, so may the working copy: History is read again (app_state.js newerState)
    if (typeof treeChanged === "function") treeChanged(loadedFile);
    // guarded by name: tests run this function bare in node
    const rowApplied = typeof applyVersionRow === "function" && applyVersionRow(versionRow);
    // A refused read (a 500 catalog_busy, say) fills nothing: the picker keeps the catalog it holds, rather than one
    // made of the error body, and the subject and version reloads below still run
    const idx = wellFormed ? inlineIdx
      : await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("data/index.json", opts)
          .then(r => r.ok === false ? null : r.json());
    const shown = idx || (typeof LAST_INDEX !== "undefined" ? LAST_INDEX : null);
    if (idx) {
      const endPicker = opts?.kscopeProfile !== false && typeof BuildProfile !== "undefined"
        ? BuildProfile.begin("picker render") : () => {};
      try { fillKernelSel(idx); } finally { endPicker(); }
    }
    // The detached follow-ups refill only when their content changed (both loads assign fresh objects).
    const later = [];
    const sig0 = selectorInputsSig();
    if (SUBJECTS) later.push(built ? loadSubjectRows(built, opts) : loadSubjects(opts));
    if (!rowApplied) later.push(loadVindex(opts));   // a recompile snapshots a new version
    if (later.length) {
      const refresh = Promise.all(later).then(() => {
        if (shown && selectorInputsSig() !== sig0 &&
            (typeof LAST_INDEX === "undefined" || LAST_INDEX === shown))
          fillKernelSel(shown);
      }).catch(() => {});
      catalogRefresh = refresh;
      refresh.finally(() => { if (catalogRefresh === refresh) catalogRefresh = null; });
    }
  }
  catch (e) {}
}

// The one reference-strip refresh (tests/test_patches_fetch_ui.py pins it); never pre-verify (409 upgrade_pending).
function refreshRefStrip() {
  if (window.RefCompare && !isPreVerifyArtifact(DATA)) RefCompare.refresh();
}

// The upgrade's verdict over the panes on screen. `viewId` is the view the serve compared with the verified artifact
// (panes_unchanged_view, serve/recompile_persist.py), always nvcc's whole parts view of this build: the verdict joins
// in place only while the panes show exactly that view, and any other view takes the full load. NVRTC's preview, or a
// view of one function the build ended without completing (partialEnded), never stands in for it. `cubinSha`: the
// reply's cubin_sha256. An artifact read here rather than carried by the reply is this build's only when it names the
// same cubin: another tab's build may have replaced the file since, and that one loads whole.
async function adoptVerdict(file, inlineData, opts, viewId, cubinSha) {
  const tok = loadTok;
  let data = inlineData;
  if (!data) {
    const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("data/" + file, { cache: "no-cache" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    data = await r.json();
    if (!data || typeof cubinSha !== "string" || !cubinSha || data.cubin_sha256 !== cubinSha)
      return tok === loadTok ? reloadKernel(file, data, opts) : false;
  }
  if (tok !== loadTok) return false;
  // a view of one function (phase A's `partial`) takes the full load: the function list and sections change
  const onScreen = DATA && loadedFile === file && DATA.phase === "parts" && !DATA.partial &&
    !DATA.preview && !DATA.partialFunctions && typeof viewId === "string" && !!viewId && DATA.view_id === viewId &&
    !!DATA.compiled && data && typeof data === "object" && !!data.compiled &&
    !data.phase && data.kernel === DATA.kernel;
  if (!onScreen) return reloadKernel(file, data, opts);
  if (opts?.admit && !opts.admit(data)) return false;
  DATA = data;
  // a listing the SASS pane still holds that is not the verified rows goes now (app_sass.js heldBesideVerdict)
  if (typeof heldBesideVerdict === "function") heldBesideVerdict();
  noteDefaultFunc();                                  // the verified document's default, for the URL
  workingArtifactEpoch++;
  opts?.adopted?.(data);
  if (window.Panes && Panes.primePipes) Panes.primePipes(DATA);
  paintEquiv(DATA, loadedFile);
  markArtifactPartial(DATA);
  repaintBuildStatus(loadedFile);       // the verdict's own build facts in the proof tip, not the phase's it replaced
  // Adopting the verdict skips the full reload: the serve proved (panes_unchanged) the verified artifact draws the
  // same. The SASS panes re-ask now, sharing refreshActiveSass's one GET (E1-23).
  document.dispatchEvent(new CustomEvent("kscope:verdict-adopted", { detail: { file } }));
  if (AppLive.isLive(KINDEX[file], file)) {
    const name = String(file || "").replace(/\.json$/, "");
    refreshActiveSass({ name }).catch(() => {});
  } else {
    paintActiveSassProvenance();
  }
  refreshRefStrip();
  return true;
}

// Phase A's whole view over its view of one function (fast_function): the function on screen draws the same, so the
// other functions and the sections it lacked join in place. The full reload drew every pane a second time, 1.8 s to
// 4.2 s of main-thread time per megakernel build. A view that does not line up takes the full load. Over NVRTC's
// preview (lineinfo_split/nvrtc_preview.py) only nvcc's word keeps the rows drawn: its view says whether the preview
// had its code bytes and rows (preview_check.same), and any other answer takes the full load.
async function adoptWhole(file, view, data, opts) {
  const held = !!DATA && DATA === view && !!DATA.partial && loadedFile === file && !LOOK;
  const fns = held ? (DATA.partial.functions || []) : [];
  const confirmed = !DATA || !DATA.preview || (!!data && !!data.preview_check && data.preview_check.same === true);
  const fits = held && confirmed && !!data && !data.partial && !!data.functions && data.phase === DATA.phase &&
    fns.length === Object.keys(data.functions).length && fns.every((fn) => data.functions[fn]) &&
    Object.keys(COMPILE_FUNCTIONS).every((fn) => sameListing(COMPILE_FUNCTIONS[fn], data.functions[fn]));
  if (!fits) return reloadKernel(file, data, opts);
  if (opts?.admit && !opts.admit(data)) return false;
  const endAdopt = typeof BuildProfile !== "undefined" ? BuildProfile.begin("whole view adopted", opts?.clock) : () => {};
  try {
  const waiting = partialWant && partialWant.file === file ? partialWant : null;
  const omitted = DATA.partial.sections_omitted || [];
  // The functions on screen keep the rows they drew, with the sections they lacked. A confirmed preview keeps nothing
  // of NVRTC's: nvcc's rows replace its rows whole (their toolkit-header frames are new), and its other fields too.
  const drawn = {};
  if (!DATA.preview) Object.keys(COMPILE_FUNCTIONS).forEach((fn) => {
    const add = {};
    omitted.forEach((n) => { if (n in data.functions[fn]) add[n] = data.functions[fn][n]; });
    drawn[fn] = Object.assign({}, COMPILE_FUNCTIONS[fn], add);
  });
  COMPILE_FUNCTIONS = Object.assign({}, data.functions, drawn);
  DATA = data;
  markArtifactPartial(DATA);                          // a preview's mark goes with it
  // the library headers nvcc's line table names, which NVRTC's preview could not list (app_load.js libraryFiles)
  LIBFILES = libraryFiles(DATA);
  noteDefaultFunc();                                  // the whole view's default, which the first view could not know
  // the pick that waited for this view; fn null is a link without k, which means that default
  const want = waiting ? (waiting.fn || defaultFuncNow()) : null;
  workingArtifactEpoch++;
  artifactProjection = null;
  partialWant = null;
  settlePartial();
  opts?.adopted?.(data);
  if (window.Panes && Panes.primePipes) Panes.primePipes(DATA);
  // each pane once: four of the sections redraw the function on screen
  new Set(omitted.map((n) => SECTION_REFRESH[n]).filter(Boolean)).forEach((update) => {
    try { update(false); } catch (e) { /* the pane redraws on its next use */ }
  });
  // the selector's tooltips count each function's instructions, unknown until now for the ones not drawn; and the
  // rows that arrived can place a kernel the partial view could not (artifactFuncs' source order), so a changed
  // order fills the selector again, as the breadcrumb's menu reads it
  const funcs = artifactFuncs();
  if ([...$("func").options].map((o) => o.value).join("\n") !== funcs.join("\n")) fillFuncSelect();
  else {
    const lmap = FnNames.labels(funcs);
    [...$("func").options].forEach((o) => { if (lmap.has(o.value)) o.title = funcTip(o.value, lmap.get(o.value)); });
  }
  // a function the partial view lacked may hold a file's only SASS rows, which is that tab's device code (buildTabs)
  buildTabs();
  if (want && want !== FUNC && functionSection(want)) selectFunc(want);
  return true;
  } finally { endAdopt(); }
}
// The verified slice of a slice-mode build (livebuild.js inline_slice): `payload` is what GET artifact_slice returns
// for the artifact just saved (withHeldSlice fills what the reply left out), or null when the serve could not cut it or
// the page does not hold what it left out, and the open path then reads it. When the
// serve proved the panes unchanged (`unchanged`) and the one function on screen draws the same listing, the verdict
// joins in place, as adoptWhole and adoptVerdict do; otherwise the slice takes a full load. The file keeps slice mode,
// a renamed build's too, and a function picked during the build opens as its own slice.
async function adoptSlice(file, payload, opts, unchanged, error) {
  const fn = (payload && payload.slice && payload.slice.function) || FUNC;
  sliceConsent = { file, fn };
  // A pick made during the build, or a function on screen that is not the one built, opens as its own slice. The
  // verdict ends the build's wait, so a pick from now on is answered as any other.
  const picked = takeSliceWant();
  const listed = (payload && payload.slice && payload.slice.functions) || [];
  const here = loadedFile === file && loadTarget === file;
  // no navigation since the build: its pick opens in the artifact it saved, under whatever name
  const want = picked && picked !== fn && loadTarget === loadedFile && listed.includes(picked) ? picked
    : partialWant && partialWant.file === file && partialWant.fn && partialWant.fn !== fn ? partialWant.fn
    : (FUNC && FUNC !== fn && here && listed.includes(FUNC) ? FUNC : null);
  if (want) { partialWant = null; return loadArtifactSlice(file, want, opts); }
  // the build renamed or removed the function on screen: its first function opens, as a whole load shows it
  const left = !payload && error && Array.isArray(error.functions) ? error.functions : [];
  if (left.length && !left.includes(fn) && here) return loadArtifactSlice(file, left[0], opts);
  if (!payload) return reloadKernel(file, undefined, opts);
  const drawn = COMPILE_FUNCTIONS[fn];
  const fits = !!unchanged && !!DATA && loadedFile === file && !LOOK && DATA.phase === "parts" && !!DATA.compiled &&
    !!payload.compiled && !payload.phase && payload.kernel === DATA.kernel && !!payload.functions &&
    !!payload.functions[fn] && Object.keys(COMPILE_FUNCTIONS).length === 1 && !!drawn &&
    sameListing(drawn, payload.functions[fn]);
  if (!fits) return reloadKernel(file, payload, opts);
  if (opts?.admit && !opts.admit(payload)) return false;
  const omitted = (DATA.partial || DATA.slice || {}).sections_omitted || [];
  // the function on screen keeps the rows it drew, with the sections it lacked
  const add = {};
  omitted.forEach((n) => { if (n in payload.functions[fn]) add[n] = payload.functions[fn][n]; });
  COMPILE_FUNCTIONS = { [fn]: Object.assign({}, drawn, add) };
  // a section the build's view loaded meanwhile (a pane opened during the build) is this build's too: kept, and no
  // longer listed as omitted
  const prev = DATA;
  if (payload.slice) {
    GLOBAL_SECTIONS.forEach((n) => { if (!(n in payload) && prev && n in prev) payload[n] = prev[n]; });
    payload.slice = Object.assign({}, payload.slice, { sections_omitted: (payload.slice.sections_omitted || [])
      .filter((n) => !(n in COMPILE_FUNCTIONS[fn]) && !(GLOBAL_SECTIONS.includes(n) && n in payload)) });
  }
  DATA = payload;
  if (typeof heldBesideVerdict === "function") heldBesideVerdict();   // as adoptVerdict: held rows the verdict does not cover go
  sectionInFlight.clear();
  wireSectionPanes();          // a pane opened during the build reads what is still omitted, from this artifact
  workingArtifactEpoch++;
  artifactProjection = null;
  partialWant = null;
  settlePartial();
  opts?.adopted?.(payload);
  if (window.Panes && Panes.primePipes) Panes.primePipes(DATA);
  // only what the verdict filled redraws (a section still omitted, such as the original listing, would redraw the rows)
  Object.keys(add).forEach((n) => { try { if (SECTION_REFRESH[n]) SECTION_REFRESH[n](false); } catch (e) { /* the pane redraws on its next use */ } });
  paintEquiv(DATA, loadedFile);
  markArtifactPartial(DATA);
  repaintBuildStatus(loadedFile);       // the verdict's own build facts in the proof tip, not the phase's it replaced
  // a phase-A slice may have listed fewer functions than the verdict does
  const funcs = artifactFuncs();
  if ([...$("func").options].map((o) => o.value).join("\n") !== funcs.join("\n")) fillFuncSelect();
  else {
    const lmap = FnNames.labels(funcs);
    [...$("func").options].forEach((o) => { if (lmap.has(o.value)) o.title = funcTip(o.value, lmap.get(o.value)); });
  }
  document.dispatchEvent(new CustomEvent("kscope:verdict-adopted", { detail: { file } }));
  if (AppLive.isLive(KINDEX[file], file)) {
    const name = String(file || "").replace(/\.json$/, "");
    refreshActiveSass({ name }).catch(() => {});
  } else {
    paintActiveSassProvenance();
  }
  refreshRefStrip();
  return true;
}
// The verified artifact from an upgrade reply that left out the panes equal to this build's whole parts view
// (panes_if_changed, serve/recompile_persist.py). `view` is that view as the serve sent it (livebuild never passes
// one it changed, such as a view whose files it refilled); while it is still DATA, its panes fill the keys the reply
// names, in the artifact's own key order. Null otherwise, and the caller reads the artifact instead.
function withHeldPanes(file, view, token, reply) {
  const a = reply && reply.artifact_json;
  if (!a || typeof a !== "object" || !Array.isArray(reply.artifact_keys) || !holdsBuildView(file, view, token))
    return null;
  // only the view the serve compared (panes_unchanged_view) fills what the reply left out: any other is read whole
  if (typeof reply.panes_unchanged_view !== "string" || !reply.panes_unchanged_view ||
      DATA.view_id !== reply.panes_unchanged_view)
    return null;
  const held = new Set(reply.artifact_json_omits);
  const out = {};
  for (const k of reply.artifact_keys) {
    if (held.has(k) ? !(k in DATA) : !(k in a)) return null;
    out[k] = held.has(k) ? DATA[k] : a[k];
  }
  return out;
}
// The verified slice from an upgrade reply that left out what this build's slice on screen holds, which the serve
// proved equal to it (panes_if_changed with inline_slice, serve/recompile_persist.py). `view` is that slice as the serve
// sent it; while it is still DATA, it and the function's rows fill what the reply names. Null otherwise, and the
// caller reads the slice instead, so a listing from anything but this build never stands in for the verdict's.
function withHeldSlice(file, view, token, reply) {
  const a = reply && reply.artifact_slice, held = reply && reply.artifact_slice_omits;
  const fn = a && a.slice && a.slice.function, rows = fn && a.functions && a.functions[fn], drawn = fn && COMPILE_FUNCTIONS[fn];
  if (!rows || !drawn || !holdsBuildView(file, view, token) || !held.keys.every((k) => k in DATA) ||
      !held.row.every((k) => k in drawn))
    return null;
  const out = Object.assign({}, a, { functions: { [fn]: Object.assign({}, drawn, rows) } });
  held.keys.forEach((k) => { out[k] = DATA[k]; });
  return out;
}
// Is `view`, this build's parts view as the serve sent it, what the panes show?
function holdsBuildView(file, view, token) {
  return !!token && !!view && DATA === view && loadedFile === file && !LOOK && DATA.phase === "parts" && !DATA.partial &&
    DATA.upgrade_token === token;
}
// The same listing by its length and its two ends: a cheap guard, the serve builds both views from one parse.
function sameListing(a, b) {
  const x = a && a.split_insns, y = b && b.split_insns;
  if (!Array.isArray(x) || !Array.isArray(y) || x.length !== y.length) return false;
  const end = (r, i) => (r[i] ? String(r[i].sass || "") + "|" + String(r[i].addr ?? "") : "");
  return !x.length || (end(x, 0) === end(y, 0) && end(x, x.length - 1) === end(y, y.length - 1));
}

// A reload publishes the subject's coordinates. A project target takes them from the subject catalog (its version, and
// whether it is an unbuilt workspace), so its reload waits for the catalog read that a build's refreshIndex started
//. A scratch kernel the catalog already lists without a version has nothing there for that read to move, and the
// armed inline-SASS patch waits for this reload, so it loads at once. A row named like a target's artifact
// (<pid>__<tid>_<sha8>, names.artifact_name) still waits: it may be a removed target's kept artifact just added back,
// which only the fresh read shows as a project's again. Scratch rows carry no version today, so the version test only
// keeps this deciding as publish does.
function reloadNeedsCatalog(file) {
  if (!SUBJECTS || !subjScratchRow(file) || /_[0-9a-f]{8}\.json$/.test(file)) return true;
  const c = window.KSubject ? KSubject.resolveCoords(SUBJECTS, file, null) : null;
  return !c || c.project !== "scratch" || !!c.version;
}

function pendingReload(file) {
  return reloadPending && reloadPending === loadReload && reloadPending.file === file && loadTarget === file;
}

async function reloadKernel(file, inlineData, opts) {
  const owner = opts?.navigation || window.KSubject?.navigation();
  if (window.KSubject && !KSubject.ownsNavigation(owner)) return false;
  // A look holds the screen: "Back to working" fetches the moved working copy fresh.
  if ((LOOK && LOOK.file === file) || (lookWant && lookWant.file === file)) return;
  const request = ++reloadAsked, generation = loadTok;
  const previous = pendingReload(file) ? reloadPending : null;
  const pending = reloadPending = loadReload = { file, choice: previous?.choice };
  try {
    const refresh = catalogRefresh && reloadNeedsCatalog(file) ? catalogRefresh : null;
    if (refresh) {
      await refresh;
      // A later reload, navigation or frozen view owns the screen while metadata arrives.
      if (request !== reloadAsked || !subjectLoadCurrent(generation, owner) ||
          (LOOK && LOOK.file === file) || (lookWant && lookWant.file === file)) return false;
    }
    const keep = DATA ? { fn: FUNC, file: activeFile } : null;
    // a function picked while phase A showed another one alone opens once the whole view is here
    if (keep && partialWant && partialWant.file === file && !(inlineData && inlineData.partial))
      keep.fn = partialWant.fn;
    const ksel = $("kernel");
    ensureKernelOption(file);              // index fetch raced/failed, or filtered
    ksel.value = file;
    // The kept function rides the deferred-extras slot; one the new build lacks falls back quietly.
    if (pending.choice !== undefined) hashExtras = pending.choice;
    else if (keep && keep.fn)
      hashExtras = { file, func: keep.fn, version: null, keep: true };
    const loaded = await loadKernel(file, inlineData, { ...opts, navigation: owner, reload: pending });
    if (request !== reloadAsked) return false;
    if (loaded === false) {
      if (loadFailure && loadFailure.file === file)
        throw new Error(`artifact reload failed for ${file}: ` +
          String((loadFailure.error && loadFailure.error.message) || loadFailure.error));
      return false;                                // superseded by a newer selection
    }
    if (window.KSubject && !KSubject.ownsNavigation(owner)) return false;
    // loadKernel selected from the latest extras before publishing. A transferred owner does not mean the earlier
    // kept function is still wanted. Source tabs belong to that function, so restore them only if it stayed.
    if (!keep || keep.fn !== FUNC) return true;
    if (keep.file && keep.file !== activeFile && FILES.some(f => f.path === keep.file))
      setActiveFile(keep.file);
    // a project-only tab re-derives asynchronously, so queue its restore
    else if (keep.file && keep.file !== activeFile &&
             !LIBFILES.some(f => f.path === keep.file))
      pendingSrcFile = { file, path: keep.file };
    return true;
  } finally {
    if (reloadPending === pending) reloadPending = null;
    if (loadReload === pending) loadReload = null;
  }
}

// A capture's refresh (AppLive.refreshTraces): `files` are the reader's own from now on, and the capture's one tab move
// (app_traces.js captureMove) lives only while this runs, so a paint started later, a Build's or a function switch's
// included, never opens the CUDA trace tab.
async function refreshCapturedTraces(files, fresh, capture) {
  // A catalog-only refresh can finish an existing capture's paint, but never replaces its gesture.
  if (!files || !files.length) return refreshTraces(files, fresh, capture, captureMove);
  files.forEach(f => FRESH_TRACE_FILES.add(f));
  tracePick = null;              // a capture of yours takes the CUDA trace tab over a stored trace the reader picked
  const move = captureMove = new Set(files);
  move.buildEpoch = captureBuildEpoch;
  try { return await refreshTraces(files, fresh, capture, move); }
  finally { if (captureMove === move) captureMove = null; }
}
// Held paints keep their own token after refresh returns. Build invalidates all of them, not just the published one.
function dropCaptureReveal() {
  captureBuildEpoch++;
  captureMove = null;
}

// After a live /api/trace: re-read the catalog, drop cached copies of refreshed traces and re-join.
// `fresh` (the op's catalog rows) makes the capture land: switch to its function and open the waveform.
async function refreshTraces(files, fresh, capture, move) {
  const rtok = ++traceRefreshTok;
  const artifact = DATA, look = LOOK?.vid || null;
  let epoch = workingArtifactEpoch;
  let selected = FUNC;
  const current = () => rtok === traceRefreshTok && DATA === artifact && epoch === workingArtifactEpoch &&
    (LOOK?.vid || null) === look && FUNC === selected && (!capture || window.OutputPane?.captureCurrent(capture));
  waveTok++;                                    // supersede pre-refresh diff loads now
  // the catalog is installed even when this refresh paints no more (a function or kernel picked meanwhile), so the
  // trace on screen is judged against it then
  const installed = await loadTraceCatalog(files);
  if (!current()) {
    if (installed) traceCatalogLanded();
    return;
  }
  // a capture snapshots the build it ran on: with the build on screen not known yet (an artifact with no cubin hash
  // the catalog had not named), the catalog is read again so the new trace is judged against it
  if (!look && typeof traceScreenBuild === "function" && !traceScreenBuild()) {
    Panes.readChanged("vindex");
    await loadVindex();
    if (!current()) return;
  }
  const landed = freshTraceFunc(fresh, FUNC);
  if (landed) {
    if (landed !== FUNC) {
      // the flag spans only selectFunc's fire-and-forget trace load, which is done properly below
      retargetingFunc = true;
      try { selectFunc(landed); }
      finally { retargetingFunc = false; }
      selected = FUNC;
      epoch = workingArtifactEpoch;
      if (capture) { capture = OutputPane.retargetRead(capture); if (!capture) return; }
    }
    if (window.Panes) Panes.setPaneVisible("output", true);
  }
  if (FUNC) {
    await loadTraceFor(FUNC);
    if (!current()) return;
    onTraceReady();
    await updateWavePane(FUNC, {reveal: files && files.length ? !!landed : undefined, move});
  }
}

// The one "is this artifact live?" rule: the index's `live` flag or the older `_live` name.
function isLive(meta, file) {
  const base = String(file || (meta && meta.file) || "").replace(/\.json$/, "");
  // a look shows a frozen version under this name, never the live one
  if (LOOK && base === String(LOOK.file || "").replace(/\.json$/, "")) return false;
  if (meta && meta.live) return true;
  return /_live$/.test(base);
}

// the newest AppLive.loadKernel: the boot's first navigation waits for one it overlaps (main)
let askedLoad = null;
window.AppLive = { refreshIndex, refreshSubjects: loadSubjects, reloadKernel,
  loadKernel: (...args) => (askedLoad = loadKernel(...args)),
  refreshTraces: refreshCapturedTraces, dropCaptureReveal, isLive,
  beginNavigation: beginSubjectNavigation,
  // Folder picks use filenames; activity names a kernel. Both read the same catalog.
  // Before its first read, the page has no evidence that an agent's kernel is new.
  hasKernel: (name) => {
    if (typeof LAST_INDEX === "undefined" || !LAST_INDEX) return true;
    const key = String(name || ""), file = key.endsWith(".json") ? key : key + ".json";
    return (LAST_INDEX.kernels || []).some(k => k && k.file === file);
  },
  // every function of the kernel on screen, a slice's unloaded ones too (app_load.js artifactFuncs)
  funcs: () => artifactFuncs(),
  // the saved text a restore kept as a draft of the state it left (serve/rebuild_ops.py), offered back
  offerKept: (file, kept) => putBackDraftFor(nameOfFile(file), kept.base_state, kept.id, true),
  // a source file on screen as a tab click shows it; empty is the main source
  showFile: (path) => onTabClick(path || MAIN),
  clearRegHl,
  // the row the SASS footer describes (app_sass.js): a register's first click shows its row there before it pins
  sassRowShown,
  // A pane reading server state asks first: the serve refuses those reads during the upgrade.
  isPreVerify: () => isPreVerifyArtifact(DATA),
  // when this page's own build of the file and cubin on screen landed (ms), or null (app_load.js builtHere)
  builtAt: (file, cubin) => builtHereAt(file, cubin),
  versionById: (id) => ((VINDEX && VINDEX.versions) || []).find(v => v && v.id === id) || null,
  preview: (vid) => previewVersion(vid),
  versions: () => ((VINDEX && VINDEX.versions) || []).slice(),
  aliases: () => Object.assign({}, (VINDEX && VINDEX.aliases) || {}),
  // one tooltip vocabulary for every navigation surface
  tips: { project: projectTip, target: targetTip, scratch: scratchTip,
          catalog: catalogTip, func: funcTip,
          projectOf: (pid) => ((SUBJECTS && SUBJECTS.projects) || [])
            .find(p => p && p.id === pid) || null },
  // The subject bus carries coordinates; subscribers pull the body here (a look's frozen one, `live: false`).
  loadTarget: () => loadTarget,
  // the file a load is bringing while it is not the one on screen, else null: another kernel opening, or a build's
  // reload under a fork's name, which launchrun.js openingOther sets apart
  opening: () => (loadedFile && loadTarget && loadTarget !== loadedFile ? loadTarget : null),
  artifact: () => (DATA
    ? { data: artifactData(), file: loadedFile,
        entry: LOOK ? Object.assign({}, KINDEX[loadedFile] || {}, { live: false })
                    : (KINDEX[loadedFile] || null),
        look: LOOK ? LOOK.vid : null }
    : null),
  look: () => (LOOK ? Object.assign({}, LOOK) : null),
  workingArtifactEpoch: () => workingArtifactEpoch,
  artifactIdentity: () => DATA,
  // The build on screen, null in a look: its kernel's file, its cubin's sha256 and, for a build this page made, when
  // it landed (builtHere), so every build the page sees complete is a new one, even of the same cubin (an include that
  // changes no code). A function's slice and the full load after a parts view replace DATA and keep it.
  buildIdentity: () => (DATA && !LOOK ? [loadedFile, DATA.cubin_sha256 || "",
                                         builtHere && builtHere.file === loadedFile ? builtHere.at : ""].join("\u0000")
                                      : null),
  func: () => FUNC,
  partialEnded,
  // the target's working state, in look mode too
  workingState: (file) => {
    const f = file || loadedFile;
    if (!f) return null;
    return shownState(f) || trueWorking(f);
  },
  workingNow: (file) => workingNow(file || loadedFile),
  stateActor, stateSince, newerState,
  lookWrites,
  undoStep, undoInfo, loadUndo, stateName, builtMode, revealPane,
  workFromHere: () => (LOOK ? checkoutState(LOOK.file, LOOK.vid, "look")
                            : Promise.resolve({ ok: false })),
  // back to a bookmark (serve/reset_ops.py): `to` is "original", a bookmark's name or a state; the
  // state left is bookmarked "before reset", and the toast's Undo goes back
  // `one`: a project target's one file (its path in the project) instead of every file
  resetTo: (file, to, label, one) => checkoutState(file || loadedFile, to, "reset",
                                                   { to, label, one: one || null }),
  // the source pane's open file (a project's relative path)
  activeSourceFile: () => activeFile || null,
  // a shipped tutorial kernel (app_nav.js): it always has an original to reset to
  isTutorial: (file) => !!tutorialOf({ file: file || loadedFile }),
  repairCheckout,
  checkoutBusy: () => (wfhBusy ? Object.assign({}, wfhBusy) : null),
  canWork: () => !!serveNow(),
  // the status probe has not settled yet, so a disabled Work from here waits rather than failed
  servePending: () => serveNow() === undefined,
  // the looked build's source paths (statebar.js: a one-file target's checkout takes only <name>.cu back)
  lookFiles: () => (LOOK && DATA ? (DATA.files || []).map((f) => (f && f.path) || null) : null),
  // the patch stack of a live artifact is still being read; outputpane.js holds its stored-results paint
  workingPending: () => !!(loadedFile && !LOOK && !ACTIVE_SASS_RESOLVED &&
    !isPreVerifyArtifact(DATA) && isLive(KINDEX[loadedFile], loadedFile)),
  rebuiltFrom: () => (loadedFile && REBUILT[loadedFile]
    ? Object.assign({}, REBUILT[loadedFile]) : null),
  lookToolchain: () => (LOOK ? lookToolchain(LOOK.desc) : null),
  activePatch: () => (LOOK ? 0 : ACTIVE_SASS_TARGET || 0),
  // The build on screen holds inline SASS blocks that are not patched in: its patch step never landed (the page
  // reloaded or was cancelled before it, another client built in between, or a route that does not patch built it).
  // The SASS view strip says "not patched", and a GPU press builds first (launchpane.js buildFirstWhy). Never before
  // the first /api/patches answer, while a patch runs, or in look mode.
  inlineSassUnapplied: () => !LOOK && inlineSassBuild() && ACTIVE_SASS_RESOLVED && !ACTIVE_SASS_TARGET &&
    !INSASS_PATCHING,
  // The saved state on screen for `name`'s cubin `pid` (0, or the active patch), which a GPU request names as
  // expect_version so another tab's build refuses rather than run under this page's label. Null
  // unless that state's frozen cubin is the one on screen right now: a stale guess would refuse this page's own build.
  shownVersion: (name, pid) => {
    if (LOOK || !loadedFile || !VINDEX || nameOfFile(loadedFile) !== name) return null;
    const s = SHOWN[loadedFile];
    const vid = !s ? null : !pid ? s.version : pid === ACTIVE_SASS_TARGET ? s.patch_version : null;
    const desc = vid && (VINDEX.versions || []).find(v => v && v.id === vid);
    const onScreen = !pid ? DATA && DATA.cubin_sha256 : ACTIVE_SASS_META && ACTIVE_SASS_META.cubin_sha256;
    return desc && onScreen && (desc.hashes || {}).cubin_sha256 === onScreen ? vid : null;
  },
  // the kernel whose reference twin `name` (a kernel name or its .json file, the loaded one by default) is
  // (app_nav.js twinOfFile), else null
  twinKernel: (name) => {
    const n = String(name || "");
    const f = twinOfFile(n ? (n.endsWith(".json") ? n : n + ".json") : loadedFile);
    return f ? String(f).replace(/\.json$/, "") : null;
  },
  // the catalog's own working version of `file` (its current: alias), from the last catalog read: unlike
  // workingVersion it never names a patch this page shows, which an agent's recompile may have cleared on the serve
  catalogWorking: (file) => {
    const f = file || loadedFile;
    if (!VINDEX || !f) return null;
    const al = VINDEX.aliases || {};
    return al["current:" + nameOfFile(f)] || al[f] || null;
  },
  // the working version: the alias claim, or with a patch stack on the active patch's alias
  workingVersion: () => {
    if (!VINDEX || !loadedFile || LOOK) return null;
    const al = VINDEX.aliases || {};
    return (ACTIVE_SASS_TARGET > 0
      ? al["patch:" + loadedFile.replace(/\.json$/, "") + ":p" + ACTIVE_SASS_TARGET]
      : al[loadedFile]) || null;
  },
  sassRow: (i) => sassInsns[i],
  sassRows: () => sassInsns,
  // a SASS row's {where: "file:line", code, key} (app_lines.js rowSource), and the light a SASS row with no
  // sub-expression of its own gives its source line (applyLineHl; a null key clears it)
  rowSource: (ins) => rowSource(ins),
  // the SASS trace's line join is SASS-side: nav.jumpSass applies
  // `o.from`: the pane whose jump choice applies ("trace" for the SASS trace's), else the SASS pane's
  lightLine: (key, o) => (key ? applyLineHl(key, null, o, (o && o.from) || "sass") : clearLineHl()),
  selectLineKey: (key) => {
    if (!key || !DATA) return false;
    const first = (lineAttr[key] || [])[0];
    const row = first != null ? Panes.rowFor($("sass"), first, false) : null;   // a lookup: it moves no pane
    Panes.pinAnchor({ el: row || null,
      resolveEl: () => (first != null ? sassRow(first) : null),
      // a pin restored after an import-follow reload is a repaint: it lights the line again and moves no pane
      apply: () => applyLineHl(key, null, { still: true }, "sass") });
    return true;
  },
  applyArtifact: (file, data, opts) => reloadKernel(file, data, opts),
  adoptVerdict: (file, data, opts, viewId, cubinSha) => adoptVerdict(file, data, opts, viewId, cubinSha),
  adoptWhole: (file, view, data, opts) => adoptWhole(file, view, data, opts),
  adoptSlice: (file, payload, opts, unchanged, error) => adoptSlice(file, payload, opts, unchanged, error),
  beginSliceBuild: (token, file) => beginSliceBuild(token, file),
  endSliceBuild: (token) => endSliceBuild(token),
  sliceBuild: () => sliceBuild(),
  withHeldPanes,
  withHeldSlice,
  arch: () => DATA && DATA.arch,
  storedListing,
  seedSassColumns, sassColumnsAsk, sassSeeded: () => SASS_SEEDED,
  refreshActiveSass, installActiveSass,
  peekPatchSass, clearPatchSassPeek,
  patchPeek: () => (PATCH_PEEK
    ? { patch_id: PATCH_PEEK.patch_id, listing: PATCH_PEEK.listing, fn: PATCH_PEEK.fn,
        label: PATCH_PEEK.label,
        inserted: PATCH_PEEK.inserted } : null),
  isActiveSassView: () => SASS_BINARY_VIEW === "active",
  sectionDeferred, ensureSections,
  setSassBinaryView,
  isPrePatchSassView, prePatchOnScreen,
  setPrePatchSassView,
  // the inline SASS patch applying, of kernel `name` when one is named (app_source.js reads it so)
  isInlineSassPatching: (name) => !!INSASS_PATCHING && (name == null || INSASS_PATCHING.name === name),
  isInlineSassBuild: () => inlineSassBuild(),
  activeSass: () => ({
    patch_id: ACTIVE_SASS_TARGET,
    meta: ACTIVE_SASS_META,
    exact_functions: [...ACTIVE_SASS_OVERRIDES.keys()],
  }),
  rerenderSass: () => { if (DATA && FUNC) renderSass(); },
  wrapRegs,
  librarySource: (path, sha256) => librarySource(path, sha256),
  libraryOpened: (path, text, sha256) => libraryOpened(path, text, sha256),
  openSourceFile: (file, path) => {
    if (!file || !path) return false;
    if (loadedFile === file &&
        (FILES.some(f => f.path === path) ||
         LIBFILES.some(f => f.path === path) ||
         EXTRAFILES.some(f => f.path === path))) {
      openWithText(path, setActiveFile);     // a listed library header opens once its text is here
      return true;
    }
    pendingSrcFile = { file, path };
    return false;
  }
};

// Keyed by section: one arrival invalidates one piece of state; the whole cascade would drop pins and scroll.
const SECTION_REFRESH = {
  ptx_insns: renderPtx,
  ptx_source: renderPtx,
  latency: () => { if (window.LatView) LatView.setFunction(artifactData(), FUNC); },
  register_map: rerenderCurrentFunction,
  orig_insns: rerenderCurrentFunction,
  flow: rerenderCurrentFunction,
  split_insns: rerenderCurrentFunction,
};

async function main() {
  // Boot is an intent too, including an empty catalog and explicit loads while its catalog reads are pending.
  KSubject.acceptHash(location.hash);
  registerPanes();
  // A built-in is worked out for its window by layoutdefault.js builtinLayout; these lists are the copy for a page
  // without it.
  const builtin = (id, d) => Object.assign({ id }, d, window.KLayout && KLayout.builtinLayout
    ? { at: (w, h) => KLayout.builtinLayout(id, w, h) } : {});
  Panes.installDefaultLayouts([
    // Source beside SASS and no bottom dock. `legacy`: the panes its plain copy seeded before
    // 2026-10-09 stored, Execution included, named "source+sass" until 2026-10-04; an unchanged copy becomes the
    // built-in.
    builtin("source+sass", { name: "Source + SASS", visible: ["orig", "sass"], weights: { orig: 1, sass: 1 },
      legacyNames: ["Source + SASS", "source+sass"],
      legacy: ["orig", "sass", "output"], legacyWeights: { orig: 1, sass: 1, output: 2.4 } }),
    // Retired because it was not worth its place (the PTX pane stays a pill): a saved copy falls back to
    // "Source + SASS". `legacy`: the panes a profile seeded before 2026-10-09 stored; an unchanged copy counts.
    builtin("source+sass+ptx", { retired: true, fallback: "source+sass", name: "Source + SASS + PTX",
      legacyNames: ["Source + SASS + PTX", "+ptx+issue"],
      legacy: ["orig", "sass", "ptx", "output", "lat"],
      legacyWeights: { orig: 1, sass: 1, ptx: 1, lat: 1, output: 2.4 },
      visible: ["orig", "sass", "ptx", "output"], weights: { orig: 1, sass: 1, ptx: 1, output: 2.4 },
      zones: { ptx: "bottom" } }),
  ]);
  // The boot reveal waits for the catalog: the variant-banner row is reserved from KINDEX (style.css).
  // Flush any pending toolbar relayout before revealing so the first visible frame never flashes un-spilled controls.
  const reveal = () => {
    if (window.KToolbar && KToolbar.get) {
      for (const k of ["src", "sass"]) { const tb = KToolbar.get(k); if (tb && tb.relayout) tb.relayout(); }
    }
    document.body.classList.add("ks-booted");
    window.KBootMark?.("layout");
  };
  wireViewPreferences();
  wireSrcHeat();
  wireSrcLevels();
  wireSrcHoverCtl();
  wireSrcUnroll1();
  wireSrcCtAdv();
  if (window.SrcTransfer) SrcTransfer.init({
    files: () => FILES.concat(EXTRAFILES),
    active: () => activeFile,
    setActive: setActiveFile,
    docKey: srcDocKey,
  });
  let catalogError = false;
  // The kernel list and the subjects were asked for while the page's scripts loaded (bootreads.js). A reply of the
  // list that failed or was refused is asked for again here, as if it had not been asked early.
  const early = { index: window.KBootReads && KBootReads.take("index"),
                  subjects: window.KBootReads && KBootReads.take("subjects") };
  const earlyIndex = async () => {
    try { const r = await early.index; return r && r.ok ? await r.json() : null; }
    catch (e) { return null; }
  };
  // A failed or cut-off list is read once more before the page says it could not load the kernels: a delete that
  // commits while the list renders cuts it off.
  const readKernelCatalog = async () => {
    try {
      const list = (await earlyIndex()) || await fetchJsonRetry("data/index.json");
      if (!list || !Array.isArray(list.kernels)) throw new Error("Invalid kernel list");
      return list;
    }
    catch (e) {
      catalogError = true;
      return { kernels: [] };
    }
  };
  // Deep link > last selection > first catalogued kernel; a failed hash falls back the same way but says so. Each is
  // read from the list and the saved pick of its moment, so a later fallback opens a pick saved or a list read since.
  const pickSaved = () => {
    let saved = null;
    try { saved = localStorage.getItem(KSEL_KEY); } catch (e) {}
    // a reference twin is part of its kernel (app_nav.js twinBase): a pick saved while it was listed opens the kernel
    return saved && KINDEX[saved]
      ? twinBase(KINDEX[saved], new Set(LAST_INDEX.kernels.map(k => k.file))) || saved : null;
  };
  // The four reads go out together. The kernel menu and the first navigation below read the kernel list and the
  // subjects alone, so the boot goes on when those two land. The version and trace catalogs may land after them
  // (docs/LOADING.md), and each repaints what is on screen when it lands: loadVindex its readers, and the
  // trace catalog the trace of the function on screen (traceCatalogLanded). Any of them may land first
  // (test_boot_catalog_ui.py).
  const versions = loadVindex();
  loadTraceCatalog().then((installed) => { if (installed) traceCatalogLanded(); });
  const subjects = loadSubjects(undefined, early.subjects);
  const idx = await readKernelCatalog();
  // The kernel the boot opens when the kernel list alone names it: the link's, else, with no kernel in the link and no
  // share link, the person's last pick. It opens with its own rows of the subjects, and the whole list follows
  // (bootSubjects).
  indexKernels(idx);
  const bootHash = location.hash;
  const named = subjectFromHash();
  const shared = !!(window.KSubject && KSubject.parseHash(location.hash).share);
  const own = named.status === "ok" ? named.file : named.status === "none" && !shared ? pickSaved() : null;
  // A first visit (no kernel in the link, no share link, no saved pick) opens the serve's start kernel, which the
  // serve's first answer names, its "loading" answer included, so the boot opens on that kernel's rows rather than
  // waiting for the whole list. The pick is the one defaultFile makes below; when the rows show it is not
  // (an archived, hidden or agent's copy), the whole list decides, as before. A share link opens without any of the
  // person's rows (bootSubjects), and its fallback, when the link is gone, is that same pick.
  const startKernel = await (named.status === "none" && !own ? startKernelAnswer : null);
  const welcomeRow = startKernel && !shared ? welcomeKernelPick(listedKernels(LAST_INDEX.kernels || []), startKernel)
    : null;
  await bootSubjects(own || (welcomeRow && welcomeRow.file), subjects, shared);
  const ksel = $("kernel");
  wireHiddenKernels();
  // the list read above, or a newer one an agent's new kernel brought meanwhile (agentactivity.js refreshIndex); the
  // menu is filled before the waits below, as on main (test_boot_catalog_ui.py), and a newer list or the whole
  // subjects list repaints it (refreshIndex, wholeListLanded)
  fillKernelSel(LAST_INDEX);
  // A link naming a version other than the one /api/subjects gives its kernel (a project target's own URL names that
  // one) is judged against the version catalog, so the boot waits for it first, as every boot once did: the loading
  // note stays up, and nothing of the working copy opens under the link's URL.
  const otherVersion = () => {
    const linked = subjectFromHash();
    return !!(linked.version && window.KSubject &&
              linked.version !== KSubject.resolveCoords(SUBJECTS, linked.file, linked.func).version);
  };
  if (otherVersion()) await versions;
  // A link edited while the boot waited may name a kernel those rows do not place: the whole list decides it, as it
  // always did, and the version catalog then judges its version.
  if (subjectsPartialSince !== null && location.hash !== bootHash) {
    await wholeSubjects;
    if (otherVersion()) await versions;
  }
  const defaultFile = () => {
    // The default subject comes from the filtered catalog: a hidden probe/smoke row must not open the
    // page for sorting first. Deep links and the saved pick stay honoured, hidden or not.
    const ordinary = listedKernels(LAST_INDEX.kernels).filter(k => !kernelArchived(k) &&
      !agentCopyOf(k.file) && (showHiddenKernels() || !kernelHidden(k)));
    // A first visit to a serve opens the walkthrough demo's newest build (a serve's index is in build order). The boot's
    // own rows carry no start kernel, so the one the serve's first answer named stands for it.
    const welcome = SUBJECTS ? welcomeKernelPick(ordinary, SUBJECTS.start_kernel || startKernel) : null;
    return pickSaved()
      || (welcome ? welcome.file : null)
      || ((ordinary[0] || LAST_INDEX.kernels[0] || {}).file || null);
  };
  // A first visit opened on its pick's rows alone: when the pick those rows allow is another kernel, the whole list
  // decides, as it did before.
  if (welcomeRow && subjectsPartialSince !== null && defaultFile() !== welcomeRow.file) await wholeSubjects;
  reveal();
  // A person's pick: Source then jumps to the kernel's declaration (fnlens.js pick); no other caller arms that.
  const userPick = (coords, go) => (window.FnLens ? FnLens.pick(coords, go) : go());
  ksel.onchange = () => {
    // The same funnel as the breadcrumb and the hash: the same dedupe, extras and URL path.
    const c = { file: ksel.value };
    if (window.KSubject) userPick(c, () => KSubject.navigate(c));
  };
  $("func").onchange = () => {
    const c = { kernel: $("func").value };
    userPick(c, () => KSubject.navigate(c));
  };
  const hr = subjectFromHash();
  const savedPick = pickSaved();
  const first = hr.file || defaultFile();
  // Registered before the first navigation below.
  if (window.KSubject) KSubject.onNavigate(navigateSubject);
  if (window.KCatalog)
    KCatalog.init({
      onScreen: onScreenFile,
      refresh: refreshAfterDelete,
      refreshNew: refreshAfterCreate,
      leave: leaveKernelForDelete,
      holdDrafts,
      settleDrafts,
      deleteSettled,
      dropDraft: dropDraftOf,
      showEmpty: showEmptyAfterDelete,
      navigate: (coords) => { if (window.KSubject) KSubject.navigate(coords); },
      takenNames: catalogNames,
      archivedName: (n) => kernelArchived({ file: n + ".json" }),
      copySource: copySourceOfScreen,
    });
  if (window.Breadcrumb)
    Breadcrumb.init({ choices: crumbChoices, preview: (act, row) => previewVersion(row.vid) });
  if (window.KCmdk) KCmdk.init({ choices: crumbChoices });
  if (window.Picker)
    Picker.init({
      choices: crumbChoices,
      // since when the whole subjects list has been on its way, while the boot's own rows stand for it (bootSubjects)
      loading: () => subjectsPartialSince,
      // the probe/smoke chip in the picker footer only writes KSettings; the owner refills on()
      hidden: {
        info: () => {
          const entries = (LAST_INDEX && LAST_INDEX.kernels) || [];
          const cur = $("kernel").value || loadTarget || "";
          const n = entries.filter(k => kernelHidden(k) &&
                                   k.file !== cur).length;
          return { n, shown: showHiddenKernels(),
                   title: `${n} kernel(s) tagged probe or smoke; ` +
                     `the picker hides them by default` };
        },
        toggle: () => KSettings.set("picker.showHidden",
                                    !showHiddenKernels()),
      },
      act: (action, row) => window.KCatalog && KCatalog.act(action, row),
      newKernel: { can: () => !!(window.KCatalog && KCatalog.canCreate()),
                   open: () => KCatalog.newKernel() },
      categories: catalogCategories,
      bulk: {
        info: () => ({ n: hiddenScratchEntries().length,
                       title: "Asks first. Project and evidence kernels stay." }),
        run: bulkDeleteHidden,
      },
    });
  // A new person's starting kernels are still being built: a deep link or a saved pick opens as ever, but the
  // default waits until the start kernel is fully built (app_nav.js:awaitStartingKernel).
  const startingBusy = !!(SUBJECTS && SUBJECTS.starting_pending) && !hr.file && !savedPick;
  // After the fallback navigation (navigateBoot): the funnel clears stale banners, and this one describes it. While the
  // boot's failed catalog read stands (no refresh has replaced it), no link can be judged, and the welcome says why.
  const unresolved = (h) => h.status !== "ok" && h.status !== "none";
  const warnHash = (h) => {
    if (!(catalogError && LAST_INDEX === idx)) _kernelHashWarn(h.status, h.count, null, null, h.want);
  };
  // A share link (#share=<id>, share.js) shows in the boot's place. Leaving it, or a link that is gone, opens the
  // person's own kernel: their last pick, as a boot would, under an address that names it, or under the link's own
  // (`keepAddress`) when it could not be read, so a reload tries it again. -> the file it opens, else null.
  const openOwn = (keepAddress) => {
    const own = defaultFile();
    if (own) { KSubject.navigate({ file: own, preserveHash: !!keepAddress }); return own; }
    // no kernel of their own: the page starts again without the link's address (a reload would reopen the link)
    else if (!keepAddress && window.KBrowserKernel && KBrowserKernel.active()) showEmptyAfterDelete();
    else showKernelWelcome(catalogError);
    return null;
  };
  const shareId = KSubject.parseHash(location.hash).share;
  const navigateBoot = () => {
    if (first && !startingBusy) {
      // A deep link's function and version bind only to the artifact they named. A function alone, with no kernel in
      // the link (subjectFromHash reads one that names a kernel as that kernel's link), binds to the kernel opened,
      // which says when it has no such function rather than dropping it unsaid.
      const named = hr.status === "ok" && hr.file === first;
      const funcAlone = hr.status === "none" && !!hr.func;
      navigateSubject({ file: first,
                        kernel: named || funcAlone ? hr.func : null,
                        version: named ? hr.version : null,
                        look: named ? hr.look : null, fromHash: true,
                        preserveHash: hr.status !== "ok" && hr.status !== "none" });
      // the rest of a new person's starting kernels land meanwhile (only a whole list says so: a later one starts this
      // in app_nav.js wholeListLanded)
      if (SUBJECTS && SUBJECTS.starting_pending) keepListingOnce();
    }
    else {
      showKernelWelcome(catalogError);
      if (!catalogError && SUBJECTS && SUBJECTS.start_kernel) awaitStartingKernel();
    }
    if (unresolved(hr)) warnHash(hr);
  };
  // A load asked for while the catalogs were read (AppLive.loadKernel) is newer than the link and the saved pick. When
  // it opens another kernel and still answers to the URL (KSubject.ownsNavigation), the boot navigates only after it
  // and any explicit load that replaced it, and only when the last failed and nothing else is loading. One too big to
  // open unasked has not failed: its consent banner stays. A load of the link's own kernel takes the link's function,
  // version and look from the boot's navigation, as any load under way does, and a link edited meanwhile is the newer
  // choice. From the yield on, a person's pick is their own (navSeen), so it is saved when made.
  if (askedLoad && loadTarget && loadTarget !== first && KSubject.ownsNavigation(KSubject.navigation())) {
    navSeen = true;
    (async () => {
      for (let p; p !== askedLoad;) { p = askedLoad; await p.catch(() => {}); }
      // a navigation claimed while the boot waits for the whole list (bootSubjects) is newer than the boot's: the boot
      // gives way to it
      if (subjectsPartialSince !== null) {
        const nav = KSubject.navigation();
        await wholeSubjects;
        if (KSubject.navigation() !== nav) return;
      }
      if (!loadTarget && !loadFailure?.error?.megaDeferred) navigateBoot();
    })();
  }
  else if (shareId && window.KShare) KShare.open(shareId, openOwn);
  else navigateBoot();
  if (hr.pane) revealPane(hr.pane);
  // Live hash edits navigate without a reload, through the funnel's dedupe (a reload can re-fetch 125 MB).
  let heldEdit = null;          // the navigation of a link edit held for the whole list, while it waits (below)
  window.addEventListener("hashchange", async () => {
    // An edit to another kernel (or a share link) while the boot's own rows stand for the subjects is read with the
    // whole list (bootSubjects). It claims the navigation now, as it would at any time, so the load under way stops and
    // a later explicit load runs under it, and keeps the address as typed meanwhile (a repaint's announce writes no
    // other). A later edit, pick or open takes the navigation from it; a later edit of only the pane is its own, and
    // the held edit reads the address when it goes on. A load begun under it meanwhile (an explicit load) stands, and
    // the address follows that load again. Otherwise it is taken as the handler takes any edit (a link that names
    // nothing keeps its words). An edit of the kernel on screen or loading (its function, its version) goes on now, as
    // ever, and keeps the transfer under way.
    if (heldEdit && KSubject.ownsNavigation(heldEdit)) {
      const pane = subjectFromHash().pane;
      if (pane) revealPane(pane);         // the pane shows now; the held edit reads the rest of the address
      return;
    }
    const edit = subjectFromHash();
    const sameKernel = edit.status === "ok" && !!edit.file && (edit.file === loadTarget || edit.file === loadedFile);
    if (subjectsPartialSince !== null && !sameKernel && !KSubject.ownsNavigation(KSubject.navigation())) {
      cancelSubjectLoad();
      const intent = KSubject.acceptHash(location.hash, true), asked = askedLoad, from = loadTarget;
      heldEdit = intent;
      await wholeSubjects;
      if (heldEdit === intent) heldEdit = null;
      if (!KSubject.ownsNavigation(intent)) return;
      if (askedLoad !== asked || loadTarget !== from) {
        KSubject.acceptHash(location.hash, false, intent);
        if (loadedFile && loadTarget === loadedFile) announceSubject();
        return;
      }
      KSubject.acceptHash(location.hash, unresolved(subjectFromHash()));
    }
    const share = KSubject.parseHash(location.hash).share;
    if (share && window.KShare) { KShare.open(share, openOwn); return; }
    const hr2 = subjectFromHash();
    if (unresolved(hr2)) {
      if (!KSubject.ownsNavigation(KSubject.navigation())) {
        cancelSubjectLoad();
        KSubject.acceptHash(location.hash, true);
      }
      // Before the first model, a rejected intent still needs the ordinary fallback. It owns the unresolved
      // fragment without canonicalizing it, just like an invalid startup link.
      const fallback = defaultFile();
      if (!loadedFile && fallback && loadTarget !== fallback)
        navigateSubject({ file: fallback, fromHash: true, preserveHash: true });
      warnHash(hr2);
      return;
    }
    if (hr2.file)
      navigateSubject({ file: hr2.file,
                        kernel: hr2.status === "ok" ? hr2.func : null,
                        version: hr2.status === "ok" ? hr2.version : null,
                        look: hr2.status === "ok" ? hr2.look : null,
                        fromHash: true });
    else {
      if (!KSubject.ownsNavigation(KSubject.navigation())) {
        cancelSubjectLoad();
        KSubject.acceptHash(location.hash);
      }
      _clearKernelHashWarn();
      if (loadedFile) $("kernel").value = loadedFile;
      const fallback = defaultFile();
      if (!loadedFile && fallback && loadTarget !== fallback)
        navigateSubject({ file: fallback, fromHash: true });
    }
    // after the navigation, whose _clearKernelHashWarn must not eat the pane warning
    if (hr2.pane) revealPane(hr2.pane);
  });
}

main();
