"use strict";
// The Project pane orchestrator for multi-file, multi-target project@2 projects (docs/MULTIFILE_PLAN.md).
// Split parts: project_entries.js (ProjectEntries), project_flow.js (ProjectFlow), project_build.js (ProjectBuild).

(function () {
  const esc = Panes.esc;
  const body = $("projBody");
  if (!body || !$("projPane")) return;

  Panes.registerPane("proj", { title: "Project", el: $("projPane"),
    weight: 1.8, order: 38, zone: "bottom", defaultVisible: false,
    minWidth: 340, advanced: true });

  const FLOOR_L = 56, FLOOR_R = 40, SPLIT_PX = 21, FOCUS_BOTH = 1680;

  Panes.injectCss("proj-css", `
    .proj-body { display: flex; flex-direction: column; padding: 8px 12px;
                 font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); min-height: 0;
                 --projL: 1; --projR: 1; }
    .proj-cols { display: flex; gap: 6px; min-height: 0; }
    #projPane:has(> .proj-body.proj-want-both) { --focus-max: calc(${FOCUS_BOTH}px * var(--box-scale, 1)); }
    .proj-body.proj-mode-both .proj-left { min-width: ${FLOOR_L}em; }
    .proj-body.proj-mode-both .proj-right { min-width: ${FLOOR_R}em; }
    .proj-toolbar { display: flex; align-items: center; flex-wrap: wrap;
                    gap: 5px; padding-bottom: 6px; }
    .proj-toolbar select { min-width: 100px; max-width: 100%; flex: 1; }
    .proj-body.proj-none :is(#projSel, #projDelete, .proj-filterrow, #projFlow) { display: none; }
    .proj-left { flex: var(--projL, 1) 1 0%; min-width: 0; overflow: auto; }
    .proj-right { flex: var(--projR, 1) 1 0%; min-width: 0; display: flex;
                  flex-direction: column; gap: 4px; }
    .proj-split { flex: 0 0 9px; cursor: col-resize; user-select: none;
                  display: flex; flex-direction: column; align-items: center;
                  justify-content: center;
                  border-left: 1px solid rgba(125,125,125,.25); }
    .proj-split .proj-sgrip { opacity: .3;
                              font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
    #projCtl .proj-tabbtn { background: none; border: 1px solid transparent;
                            color: var(--muted); font: inherit;
                            font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));
                            padding: 1px 7px; border-radius: 5px;
                            min-height: 24px; cursor: pointer;
                            text-transform: none; letter-spacing: normal; }
    #projCtl .proj-tabbtn:hover:not([aria-disabled="true"]) { color: var(--fg);
                                  border-color: var(--border); }
    #projCtl .proj-tabbtn[aria-disabled="true"] { opacity: .45; cursor: default; }
    #projCtl .proj-tabbtn.proj-on { color: var(--fg);
                                    background: var(--cffffff12);
                                    border-color: var(--border); }
    .proj-body.proj-mode-kernels .proj-right,
    .proj-body.proj-mode-kernels .proj-split,
    .proj-body.proj-mode-settings .proj-left,
    .proj-body.proj-mode-settings .proj-split { display: none; }
    .proj-body.proj-mode-kernels .proj-left,
    .proj-body.proj-mode-settings .proj-right { flex: 1 1 0%; }
    .proj-body.proj-unpicked :is(.proj-right, .proj-split, #projDelete, .proj-filterrow, #projFlow) { display: none; }
    .proj-body.proj-unpicked .proj-left { display: block; flex: 1 1 0%; }
    .proj-act.proj-dirty { color: var(--warn); font-weight: 600; }
    .proj-ent { width: 100%; border-collapse: collapse; }
    .proj-ent td { padding: 0 6px; white-space: nowrap; overflow: hidden;
                   text-overflow: ellipsis; }
    .proj-ent td:nth-child(1) { max-width: 0; width: var(--projNameW, 60%); }
    .proj-ent td:nth-child(2) { max-width: 0; width: var(--projLocW, 40%); }
    .proj-path { min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis;
                 direction: rtl; text-align: left; }
    .proj-ent td.proj-path { opacity: .7; }
    .proj-ent td:nth-child(n+3) { width: 1%; }
    .proj-ent tr:hover { background: rgba(125,125,125,.12); }
    .proj-ent tr.proj-sel { background: color-mix(in srgb, var(--accent) 14%, transparent); }
    .proj-tgt { font-weight: 600; padding: 5px 6px; margin-top: 5px;
                display: flex; flex-wrap: wrap; align-items: center; gap: 5px;
                position: sticky; top: 0; z-index: 1; background: var(--bg2);
                border-bottom: 1px solid var(--border); border-radius: 5px 5px 0 0; }
    .proj-tgt > .proj-act { margin-left: 0; }
    .proj-st { font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); border-radius: 3px; padding: 0 4px;
               border: 1px solid rgba(125,125,125,.5); }
    .proj-st.built { color: var(--ok); } .proj-st.stale { color: var(--warn); } .proj-st.error { color: var(--bad); }
    .proj-st.unbuilt, .proj-st.prov { color: var(--muted); }
    .proj-st.ok { color: var(--ok); border-color: var(--ok); }
    .proj-st.err { color: var(--bad); border-color: var(--bad); }
    .proj-act { cursor: pointer; text-decoration: none;
                margin-left: 6px; user-select: none;
                background: none; border: 0; padding: 0 2px; color: var(--accent);
                font: inherit; min-height: 24px; vertical-align: middle; }
    .proj-act:hover:not(:disabled) { text-decoration: underline; }
    .proj-act:disabled { opacity: .35; cursor: default; color: var(--muted); }
    .proj-ent .proj-act { margin-left: 4px; padding: 0 4px; }
    .proj-ent .proj-act:focus-visible { outline-offset: -2px; }
    .proj-act.proj-btn { height: 24px; min-height: 0; padding: 0 9px; margin: 0;
                display: inline-flex; align-items: center; white-space: nowrap;
                font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); font-weight: 500;
                color: var(--fg); background: color-mix(in srgb, var(--chip) 70%, transparent);
                border: 1px solid var(--border); border-radius: 6px;
                transition: border-color .12s, background-color .12s; }
    .proj-act.proj-btn:hover:not(:disabled) { text-decoration: none;
                border-color: color-mix(in srgb, var(--accent) 55%, var(--border)); }
    .proj-act.proj-btn.proj-danger:hover:not(:disabled) {
                border-color: color-mix(in srgb, var(--bad) 60%, var(--border)); color: var(--bad); }
    button.proj-vchip { cursor: pointer; background: none; color: inherit;
                        font: inherit;
                        font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
                        min-height: 24px; vertical-align: middle; }
    button.proj-vchip:hover:not(:disabled) { filter: brightness(1.35); }
    button.proj-vchip:disabled { opacity: .3; cursor: default; }
    .proj-ent .proj-st, .proj-tgt .proj-st { display: inline-flex;
                         align-items: center; min-height: 24px;
                         vertical-align: middle; }
    .proj-json { flex: 1; min-height: 90px; font: 11px/1.35 monospace;
                 white-space: pre; resize: vertical; }
    .proj-out { flex: 0 0 auto; align-self: flex-start; max-width: 100%; box-sizing: border-box;
                max-height: 170px; overflow: auto;
                font: 11px/1.3 monospace; white-space: pre-wrap;
                margin: 6px 0 0; padding: 2px 8px; border: 1px solid var(--border); border-radius: 6px;
                background: color-mix(in srgb, var(--chip) 70%, transparent); }
    .proj-out:empty { display: none; }
    .proj-err { color: var(--bad); }
    .proj-out.proj-err { border-color: color-mix(in srgb, var(--bad) 55%, var(--border)); position: sticky; bottom: 0;
                         background: color-mix(in srgb, var(--chip) 70%, var(--panel)); }
    .proj-vis { border: 1px solid rgba(125,125,125,.35); border-radius: 4px;
                padding: 4px 6px; }
    .proj-vis h4 { margin: 2px 0 3px; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); opacity: .75;
                   font-weight: 600; }
    .proj-dims { border-collapse: collapse; }
    .proj-dims td { padding: 0 3px; }
    .proj-dims input { width: 150px; font-family: monospace; }
    .proj-dims input.pd-name { width: 84px; }
    .proj-tgts { display: grid; grid-template-columns: fit-content(45%) auto minmax(0, 1fr);
                 align-items: center; gap: 2px 6px; }
    .proj-tid { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
    .proj-tarrow { color: var(--muted); }
    .proj-tmain { position: relative; display: inline-flex; align-items: center; justify-self: start;
                  max-width: 100%; box-sizing: border-box; min-height: 24px; padding: 0 6px;
                  border: 1px solid var(--border); border-radius: 6px; cursor: pointer; }
    .proj-tmain::after { content: "▾"; margin-left: 6px; color: var(--muted); }
    .proj-tmain:hover { border-color: color-mix(in srgb, var(--accent) 55%, var(--border)); }
    .proj-tmain:has(select:focus-visible) { outline: 2px solid var(--accent); outline-offset: 1px; }
    .proj-tmain.proj-lost { color: var(--warn); }
    .proj-tmain select { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0;
                         cursor: pointer; }
    .proj-lrow input { width: 150px; font-family: monospace; }
    .proj-filter { width: 150px; box-sizing: border-box; height: 24px;
                   padding: 0 8px; background: var(--bg2); color: var(--fg);
                   border: 1px solid var(--border); border-radius: 6px;
                   font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
    .proj-filter:focus { outline: none; border-color: var(--accent); }
    .proj-filter:disabled { opacity: .5; }
    .proj-empty { padding: 14px 4px; max-width: 46ch; line-height: 1.45; }
    .proj-empty p { margin: 0 0 8px; }
    .proj-empty .proj-sub { color: var(--muted); }
    .proj-x { cursor: pointer; opacity: .5; padding: 0 3px; background: none;
              border: 0; color: inherit; font: inherit;
              min-height: 24px; min-width: 24px; }
    .proj-x:hover { opacity: 1; color: var(--bad); }
    .proj-files { display: flex; gap: 4px; flex-wrap: wrap;
                  align-items: center; }
    .proj-file { cursor: pointer; border: 1px solid rgba(125,125,125,.4);
                 border-radius: 3px; padding: 2px 6px; font: inherit;
                 background: none; color: inherit; min-height: 24px; max-width: 100%;
                 display: inline-flex; flex-wrap: wrap; align-items: center; column-gap: 5px; }
    .proj-file .proj-fsz { flex: none; opacity: .55; }
    .proj-file .proj-fmain { opacity: .7; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
    .proj-file:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); }
    .proj-file:disabled { opacity: .3; cursor: default; }
    .proj-ent tr[data-fid] { cursor: pointer; }
    .proj-ent tr[data-fid]:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
    .proj-flow { display: flex; align-items: center; gap: 2px; flex-wrap: wrap;
                 margin: 5px 0 2px; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); user-select: none; }
    .pf-step { border: 1px solid rgba(125,125,125,.4); border-radius: 10px;
               padding: 1px 8px; opacity: .45; white-space: nowrap;
               background: none; color: inherit; font: inherit;
               min-height: 24px; }
    .pf-step:disabled { cursor: default; }
    .pf-step.ready { opacity: .95; cursor: pointer;
                     border-color: color-mix(in srgb, var(--accent) 55%, transparent); }
    .pf-step.ready:hover { background: color-mix(in srgb, var(--accent) 15%, transparent); }
    .pf-step.done { opacity: .95; cursor: pointer; color: var(--ok);
                    border-color: color-mix(in srgb, var(--ok) 65%, transparent); }
    .pf-step.done:hover { background: color-mix(in srgb, var(--ok) 12%, transparent); }
    .pf-arrow { opacity: .35; }
  `);

  function verdict(t) {
    if (!t.sent) return { ok: false, stage: "network", error: "the server did not answer" };
    return t.json || { ok: false, error: "HTTP " + t.status };
  }
  const PROJ_READS = { project_entries: 1, project_load: 1, projects: 1 };
  async function api(op, req) {
    const t = await Panes.httpPost("api/" + op, req || {}, { cache: "no-store" });
    const pid = req && req.id;
    if (pid && !PROJ_READS[op]) {
      Panes.readChanged("project_load:" + pid);
      Panes.readChanged("project_entries:" + pid);
      LASTSUBJ = null;
    }
    return verdict(t);
  }
  async function apiShared(key, op, req, opts) {
    return verdict(await Panes.sharedPost(key, "api/" + op, req || {}, { cache: "no-store", ...opts }));
  }

  let PROJECTS = null, PID = null, GEN = 0, ENTRIES = null, LASTSUBJ = null;
  let DOC = null, SELFID = null, VERDICT = {}, FLOW = {}, FILTER = "";
  let BUSY = false, DIRTY = false, EGEN = 0, LOADED_NS = null;
  let BUILD_ALL = Promise.resolve();
  let projectReadStartedAt = performance.now();
  let BUSYN = 0, BUSY_FOCUS = null, OUT_SEQ = 0, FOLLOW = null;
  const BUSY_OPS = [[/^building /, "build"], [/^build all/, "build all"], [/^trace /, "CUDA trace"],
                    [/^rescheduling /, "reschedule"], [/^A\/B /, "A/B"]];
  const LONG = [];
  const NEEDS_PROJECT = new Set(["projDelete", "projBuildAll", "projRunAll", "projSave", "projReload"]);
  const PE = window.ProjectEntries, PF = window.ProjectFlow, PB = window.ProjectBuild;
  const renderFiles = (...a) => PE.renderFiles(...a);
  const renderEntries = (...a) => PE.renderEntries(...a);
  const renderVisual = (...a) => PE.renderVisual(...a);
  const invalidatePatches = (...a) => PE.invalidatePatches(...a);
  const targetBuilt = (...a) => PB.targetBuilt(...a);
  const failuresFirst = (...a) => PB.failuresFirst(...a);

  const state = () => ({
    PROJECTS, PID, GEN, ENTRIES, DOC, SELFID, VERDICT, FLOW, FILTER,
    BUSY, DIRTY, EGEN, BUSY_FOCUS, OUT_SEQ, READ_AT: projectReadStartedAt,
  });
  function syncParts() {
    const s = state();
    PE?.sync(s); PF?.sync(s); PB?.sync(s);
  }

  const host = {
    state,
    body: () => body,
    out,
    setBusy,
    syncBusy,
    setDirty,
    pushDoc,
    api,
    saveDoc,
    loadEntries,
    refresh,
    setMode,
    paintProjTabs,
    outSeq: () => OUT_SEQ,
    setSelfId: (fid) => { SELFID = fid; syncParts(); },
    setFilter: (f) => { FILTER = f; syncParts(); },
    setBusyFocus: (el) => { BUSY_FOCUS = el; syncParts(); },
    selectCreated: (id) => {
      PID = id; PROJECTS = null; GEN++; DOC = null; ENTRIES = null; SELFID = null;
      const selectedGen = GEN, selectedEditGen = EGEN;
      VERDICT = {}; FLOW = {}; LOADED_NS = null; FILTER = "";
      syncParts();
      return { selectedGen, selectedEditGen };
    },
    clearDeleted: () => {
      PID = null; DOC = null; ENTRIES = null; SELFID = null;
      PROJECTS = null; LOADED_NS = null;
      syncParts();
    },
  };
  PE?.bind(host); PF?.bind(host); PB?.bind(host);

  window.ProjectPane = {
    isBusy: () => BUSY,
    newProject: (...a) => PB.newProject(...a),
    buildAllSettled: () => BUILD_ALL,
    dispatch: async (verb, opts) => {
      const sub = (opts && opts.subject) || {};
      if (!PID || (sub.pid && sub.pid !== PID)) {
        const why = "refused: the Project pane is showing " +
                    (PID || "no project") + ", not " + (sub.pid || "?");
        out("launch " + why, true);
        return { line: why };
      }
      const rowOf = () => [...document.querySelectorAll("#projList tr[data-fid]")]
        .find((r) => r.dataset.tid === sub.tid &&
                     (!sub.fn || r.dataset.sym === sub.fn || r.dataset.qn === sub.fn)) || null;
      let tr = rowOf();
      if (!tr && ENTRIES && ENTRIES.ok) { PE.renderEntries(); tr = rowOf(); }
      return PF.dispatchAction(verb, sub.tid, tr, (opts && opts.launch) || null, sub.fn || null);
    },
    preview: async (sub) => {
      if (PF.cpuOnly()) return { ok: false, stage: "preview", preview: true, error: PF.CPU_ONLY_LINE };
      if (!(sub && sub.fn))
        return { ok: false, stage: "preview", preview: true,
                 error: "no kernel selected for " + ((sub && sub.tid) || "this target") +
                        " — click a kernel row; a target-level build has no per-kernel launch to preview" };
      return api("project_run", { id: sub.pid || PID, target: sub.tid, function: sub.fn, dry_run: true });
    },
    focusWhenFree: (c) => {
      if (BUSY && c && body.contains(c)) { BUSY_FOCUS = c; syncParts(); return; }
      c?.focus?.();
    },
    _mergeBag: (req, L) => PF.mergeBag(req, L),
  };

  function setBusy(b, what) {
    if (b && !BUSY && body.contains(document.activeElement)) BUSY_FOCUS = document.activeElement;
    BUSYN = Math.max(0, BUSYN + (b ? 1 : -1));
    BUSY = BUSYN > 0;
    const el = $("projBusy");
    const title = (what || "working") + "…";
    if (el) KElapsed.show(el, BUSY ? esc(title) : "", BUSY);
    const hit = b && BUSY_OPS.find(([re]) => re.test(String(what || "")));
    if (b) LONG.push(hit ? { op: hit[1], title } : null); else LONG.pop();
    if (!BUSY) LONG.length = 0;
    const top = [...LONG].reverse().find(Boolean);
    if (window.KBusy)
      KBusy.sync("project", top && { op: top.op, title: top.title, host: "#projBusy", pane: "proj",
                                     alive: () => LONG.some(Boolean) });
    syncParts();
    syncBusy();
    if (!BUSY) {
      if (BUSY_FOCUS && document.activeElement === document.body) {
        BUSY_FOCUS.focus({ preventScroll: true });
        if (document.activeElement === document.body) KFocus.rest(BUSY_FOCUS.closest("#projList, #projVis, #projFlow") || body);
      }
      BUSY_FOCUS = null;
      syncParts();
    }
    if (!BUSY && FOLLOW) setTimeout(followPending, 0);
  }

  function syncBusy() {
    body.querySelectorAll("button.proj-act, button.proj-file, button.proj-vchip")
      .forEach((a) => { a.disabled = BUSY || (!PID && NEEDS_PROJECT.has(a.id)); });
    const ra = $("projRunAll");
    if (ra) { ra.hidden = PF.cpuOnly(); ra.style.display = ra.hidden ? "none" : ""; }
    const f = $("projFilter");
    if (f) f.disabled = !PID;
  }

  function out(txt, isErr, startedAt) {
    const el = $("projOut");
    if (!el) return;
    OUT_SEQ++;
    KElapsed.show(el, esc(txt), startedAt != null, startedAt);
    el.classList.toggle("proj-err", !!isErr);
  }

  function setDirty(v) {
    if (v) EGEN++;
    DIRTY = !!v;
    syncParts();
    const s = $("projSave");
    if (s) {
      s.textContent = DIRTY ? "Save •" : "Save";
      s.classList.toggle("proj-dirty", DIRTY);
      s.title = DIRTY
        ? "Unsaved local edits: Save validates and stores them"
        : "Validate and store the project document";
      if (DIRTY) delete s.dataset.tip; else s.dataset.tip = "help";
    }
    const r = $("projReload");
    if (r) {
      if (DIRTY) r.title = "DISCARD your unsaved edits and re-read the stored project (asks first)";
      else { r.removeAttribute("title"); r.removeAttribute("data-kstip"); }
    }
  }

  function pushDoc(note, keepEditor) {
    setDirty(true);
    if (note) out(note + "  (unsaved — press save)");
    if (!keepEditor) PE.renderVisual();
    PE.renderFiles();
  }

  async function loadEntries(quiet, opts) {
    const pid = PID, gen = GEN;
    if (!pid) { ENTRIES = null; syncParts(); renderEntries(); return; }
    if (!quiet) setBusy(true, "entries");
    const e = await apiShared("project_entries:" + pid, "project_entries", { id: pid }, opts);
    if (!quiet) setBusy(false);
    if (gen !== GEN || pid !== PID) return;
    if (quiet && ENTRIES && JSON.stringify(e) === JSON.stringify(ENTRIES)) return;
    ENTRIES = e;
    syncParts();
    Panes.paintWhenShown("project-entries", $("projPane"), () => { renderEntries(); renderVisual(); });
  }

  async function loadProject(opts) {
    projectReadStartedAt = performance.now();
    const pid = PID, gen = GEN, eg = EGEN;
    if (!pid) return;
    const r = await apiShared("project_load:" + pid, "project_load", { id: pid }, opts);
    if (gen !== GEN || pid !== PID) return;
    if (r.ok && r.project) {
      if (eg !== EGEN) {
        out("you edited while the project re-loaded — kept your unsaved edits (save stores them; reload discards them)", true);
        await loadEntries(true, opts);
        return;
      }
      DOC = r.project;
      LOADED_NS = (typeof DOC.updated_ns === "number") ? DOC.updated_ns : null;
      syncParts();
      setDirty(false);
      renderFiles();
    } else {
      out(failuresFirst(pid) + "load failed: " + (r.error || ""), true);
    }
    await loadEntries(false, opts);
    return !!(r.ok && r.project);
  }

  async function saveDoc(force, L) {
    if (!DOC) { out("no project selected", true); return null; }
    const pid = PID;
    setBusy(true, "saving");
    const req = Panes.withCancelId({ id: pid, project: DOC }, L);
    if (!force && LOADED_NS != null) req.expect_updated_ns = LOADED_NS;
    const r = await api("project_save", req);
    setBusy(false);
    if (!r.ok && r.stage === "conflict" && pid === PID) {
      if (window.confirm("The stored project changed since this pane loaded it (another tab, or a source-pane build wrote edits back).\nOverwrite it with this pane's version?"))
        return saveDoc(true, L);
      out("save refused: " + (r.error || "") +
          "\n(press reload to take the stored version — discards these edits)", true);
      return r;
    }
    if (!r.ok) { out("save refused: " + (r.error || ""), true); return r; }
    if (pid !== PID) return r;
    if (typeof r.updated_ns === "number") LOADED_NS = r.updated_ns;
    await loadProject();
    const stale = ENTRIES && ENTRIES.ok ? Object.values(ENTRIES.targets || {}).filter((t) => t.status === "stale") : [];
    const words = [...new Set(stale.map((t) => (PE.ownEdit(t) ? "edited" : "out-of-date")))].sort().join(" and ");
    out(`saved ${r.id}` + (stale.length
      ? ` — document changed: rebuild the ${words} targets before measuring`
      : " — entries refresh with the new revision"));
    return r;
  }

  let switchTo = () => {};
  function followPending() {
    const pid = FOLLOW;
    FOLLOW = null;
    if (!pid || BUSY || DIRTY || pid === PID || subjectProject() !== pid) return;
    switchTo(pid);
  }
  const subjectProject = () => {
    const c = window.KSubject && KSubject.current ? KSubject.current() : null;
    const pid = c && c.project;
    return pid && (PROJECTS || []).some((p) => p.id === pid) ? pid : null;
  };

  function scaffold() {
    body.innerHTML = `
      <div class="proj-toolbar">
        <select id="projSel" aria-label="Project" data-not-setting="which project is open"></select>
        <button type="button" class="proj-act proj-btn" id="projRefresh" title="Re-list projects and entries; keeps unsaved edits" data-tip="help">Refresh</button>
        <button type="button" class="proj-act proj-btn" id="projNew" title="Create a project with a main.cu stub and one target" data-tip="help">New project</button>
        <button type="button" class="proj-act proj-btn proj-danger" id="projDelete" title="Delete the stored project.json; built artifacts stay (asks first)" data-tip="help">Delete project</button>
        <span id="projBusy" role="status" style="opacity:.75"></span>
      </div>
      <div class="proj-cols">
      <div class="proj-left">
        <div class="proj-filterrow">
          <input id="projFilter" class="proj-filter" aria-label="Filter project kernels" placeholder="filter kernels${/* not a wait: an action label, input hint or layout measurement. */ "…"}" data-not-setting="a filter of the list">
          <button type="button" class="proj-act proj-btn" id="projBuildAll" title="Build every target that is not up to date (Shift-click rebuilds all)" data-tip="help">Build all</button>
          <button type="button" class="proj-act proj-btn" id="projRunAll" title="Run every listed kernel in turn on the GPU; the filter sets the scope" data-tip="help">Run shown</button>
        </div>
        <div id="projFlow" class="proj-flow"></div>
        <div id="projList" style="margin-top:4px"></div>
      </div>
      <div id="projSplit" class="proj-split" title="Drag to resize the two halves" data-tip="help">
        <span class="proj-sgrip">⋮</span>
      </div>
      <div class="proj-right">
        <div id="projVis" class="proj-vis"></div>
        <div>
          <span style="opacity:.75" title="Open file in Source; Build saves changes" data-tip="help">Project files</span>
          <button type="button" class="proj-act proj-btn" id="projSave">Save</button>
          <button type="button" class="proj-act proj-btn" id="projReload">Reload</button>
        </div>
        <div id="projFiles" class="proj-files"></div>
      </div>
      </div>
      <pre id="projOut" class="proj-out" role="status"></pre>`;
    $("projSel").onchange = () => {
      if (DIRTY && DOC && ($("projSel").value || null) !== PID &&
          !window.confirm("Discard your unsaved edits to " + (PID || "?") + "?\nSwitching projects loses them.")) {
        $("projSel").value = PID || "";
        return;
      }
      switchTo($("projSel").value || null);
    };
    switchTo = (pid) => {
      FOLLOW = null;
      if ($("projSel") && $("projSel").value !== (pid || "")) $("projSel").value = pid || "";
      PID = pid || null; GEN++; SELFID = null;
      VERDICT = {}; FLOW = {};   // per-project session state — never leak across
      FILTER = "";
      if ($("projFilter")) $("projFilter").value = "";
      ENTRIES = null; DOC = null; LOADED_NS = null;
      syncParts();
      PB.outFailures();
      setDirty(false);
      PE.renderFiles();
      PE.renderVisual();
      const l = $("projList");
      if (!PID) { PE.renderEntries(); PF.renderFlow(); return; }
      if (l) l.innerHTML = `<div style="opacity:.6">${KElapsed.wait(`loading ${esc(PID || "")}…`, projectReadStartedAt = performance.now())}</div>`;
      syncParts();
      syncBusy();
      PF.renderFlow();
      loadProject();
    };
    $("projRefresh").onclick = () => { PB.outFailures(); refresh(); };
    $("projBuildAll").onclick = (ev) => (BUILD_ALL = PB.buildAll(!!(ev && ev.shiftKey)));
    $("projRunAll").onclick = () => PF.runShown();
    Panes.onStatus(() => { syncBusy(); PF.renderFlow(); });
    $("projNew").onclick = () => PB.newProject();
    $("projDelete").onclick = () => PB.deleteProject();
    $("projSave").onclick = () => saveDoc();
    $("projReload").onclick = () => {
      if (DIRTY && !window.confirm("Discard your unsaved project edits?\nReload re-reads the stored project and the local changes are lost."))
        return;
      loadProject();
    };
    $("projFilter").oninput = () => { FILTER = $("projFilter").value.trim(); syncParts(); PE.renderEntries(); };
    setDirty(false);
    wireSplit();
  }

  const SPLIT_KEY = Panes.lsKey ? Panes.lsKey("projsplit") : null;
  const MODES = ["kernels", "both", "settings"];
  function loadSplit() {
    const raw = (SPLIT_KEY && Panes.lsGet(SPLIT_KEY, null)) || {};
    const drag = Number(raw.drag);
    const legacy = raw.solo === "left" ? "kernels" : raw.solo === "right" ? "settings" : null;
    const dragged = drag >= 0.15 && drag <= 0.85;
    return { ratio: dragged ? drag : 0.5, dragged, mode: MODES.includes(raw.mode) ? raw.mode : (legacy || "kernels") };
  }
  const SPLIT = loadSplit();
  if (SPLIT_KEY) {
    const raw0 = Panes.lsGet(SPLIT_KEY, null);
    if (raw0 && (raw0.solo !== undefined || raw0.ratio !== undefined || !MODES.includes(raw0.mode))) saveSplit();
  }
  function saveSplit() {
    if (SPLIT_KEY)
      Panes.lsSet(SPLIT_KEY, SPLIT.dragged ? { mode: SPLIT.mode, drag: SPLIT.ratio } : { mode: SPLIT.mode });
  }
  const bodyEm = () => parseFloat(getComputedStyle(body).fontSize) || 12;
  const boxScale = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--box-scale")) || 1;
  const splitPx = () => SPLIT_PX * boxScale();
  const cols = () => body.querySelector(".proj-cols") || body;
  function roomForBoth() {
    const pane = $("projPane");
    if (pane && pane.classList.contains("pane-focused") && pane.closest(".pane-focus-mode") && pane.parentElement)
      return Math.min(pane.parentElement.clientWidth, FOCUS_BOTH * boxScale()) - (pane.clientWidth - cols().clientWidth);
    return cols().clientWidth;
  }
  let NARROW = false;
  function applySplit() {
    body.classList.toggle("proj-want-both", SPLIT.mode === "both");
    NARROW = roomForBoth() < (FLOOR_L + FLOOR_R) * bodyEm() + splitPx();
    const shown = NARROW && SPLIT.mode === "both" ? "kernels" : SPLIT.mode;
    body.style.setProperty("--projL", String(SPLIT.ratio));
    body.style.setProperty("--projR", String(1 - SPLIT.ratio));
    for (const m of MODES) body.classList.toggle("proj-mode-" + m, shown === m);
  }
  function setMode(m) {
    if (!MODES.includes(m) || m === SPLIT.mode) return;
    SPLIT.mode = m;
    applySplit();
    saveSplit();
    paintProjTabs();
  }
  const TAB_TIP = {
    both: "Kernel list and editor side by side; drag the divider to resize",
    settings: "Only the editor half: files, targets and dims",
  };
  const TAB_NAME = { kernels: "Kernels", both: "Both", settings: "Files & targets" };
  const NARROW_TIP = "Side by side needs a wider pane: widen or maximise it";
  const UNPICKED_TIP = "Pick a project first, or make one with New project";
  function paintProjTabs() {
    const el = $("projCtl");
    if (!el) return;
    const shown = NARROW && SPLIT.mode === "both" ? "kernels" : SPLIT.mode;
    const unpicked = body.classList.contains("proj-unpicked");
    const had = el.contains(document.activeElement) && document.activeElement.dataset.mode;
    el.innerHTML = MODES.map((m) => {
      const narrow = m === "both" && NARROW, none = unpicked && shown !== m;
      const tip = none ? UNPICKED_TIP : narrow ? NARROW_TIP : TAB_TIP[m];
      return `<button type="button" class="proj-tabbtn${shown === m ? " proj-on" : ""}" ` +
        `data-mode="${m}" data-not-setting="which tab is open" aria-pressed="${shown === m}"` +
        `${none ? ` aria-disabled="true"` : narrow ? ` aria-disabled="true" aria-describedby="projBothWhy"` : ""}` +
        `${tip ? ` title="${esc(tip)}" data-tip="help"` : ""}>${TAB_NAME[m] || m}</button>`;
    }).join("") + `<span id="projBothWhy" hidden>${esc(NARROW_TIP)}</span>`;
    el.querySelectorAll(".proj-tabbtn").forEach((b) => {
      b.onclick = () => { if (b.getAttribute("aria-disabled") !== "true") setMode(b.dataset.mode); };
      if (b.dataset.mode === had) b.focus({ preventScroll: true });
    });
  }
  function wireSplit() {
    const sp = $("projSplit");
    if (!sp) return;
    sp.addEventListener("pointerdown", (ev) => {
      const rect = cols().getBoundingClientRect();
      try { sp.setPointerCapture(ev.pointerId); } catch (e) { }
      const gap = splitPx(), room = Math.max(1, rect.width - gap), em = bodyEm();
      const lo = Math.max(0.15, FLOOR_L * em / room), hi = Math.min(0.85, 1 - FLOOR_R * em / room);
      const move = (mv) => {
        const x = (mv.clientX - rect.left - gap / 2) / room;
        SPLIT.ratio = Math.min(hi, Math.max(lo, x));
        SPLIT.dragged = true;
        applySplit();
      };
      const up = () => {
        sp.removeEventListener("pointermove", move);
        sp.removeEventListener("pointerup", up);
        sp.removeEventListener("pointercancel", up);
        sp.removeEventListener("lostpointercapture", up);
        saveSplit();
      };
      sp.addEventListener("pointermove", move);
      sp.addEventListener("pointerup", up);
      sp.addEventListener("pointercancel", up);
      sp.addEventListener("lostpointercapture", up);
      ev.preventDefault();
    });
    applySplit();
    paintProjTabs();
    const reflow = () => {
      const was = NARROW;
      applySplit();
      if (NARROW !== was) paintProjTabs();
    };
    if (window.ResizeObserver) new ResizeObserver(reflow).observe(body);
    window.addEventListener("resize", reflow);
  }

  let REFRESH_TRY = 0;
  async function refresh() {
    const r = await api("projects", { loading_ok: true });
    if (r && r.loading && REFRESH_TRY < 120 && !Panes.preview()) {
      REFRESH_TRY += 1;
      let n = body.querySelector(".proj-loading");
      if (!n) { n = document.createElement("div"); n.className = "proj-loading"; n.style.opacity = ".6";
                body.insertBefore(n, body.firstChild); }
      KElapsed.show(n, "loading projects…", true, performance.now());
      setTimeout(refresh, Math.max(200, Math.min(+r.retry_ms || 500, 2000)));
      return;
    }
    REFRESH_TRY = 0;
    { const n = body.querySelector(".proj-loading"); if (n) n.remove(); }
    if (Panes.preview() && (r.loading || (!r.ok && KPreview.refused(r)))) {
      body.innerHTML = `<div class="se-note">${KPreview.quietHtml()}</div>`;
      const ctl = $("projCtl");
      if (ctl) ctl.innerHTML = "";
      return;
    }
    if (!r.ok) {
      const why = `Projects could not be read: ${String(r.error || "server error").replace(/[.\s]+$/, "")}.`;
      if (PROJECTS) { out(`${why} Refresh asks again.`, true); return; }
      body.innerHTML = `<div class="se-note">${esc(`${why} Reload the page to try again.`)}</div>`;
      const ctl = $("projCtl");
      if (ctl) ctl.innerHTML = "";
      return;
    }
    if (!$("projSel")) scaffold();
    PROJECTS = (r.projects || []).filter((p) => p.schema === "lineinfo-split/project@2");
    syncParts();
    const sel = $("projSel");
    const tip = (pid) => {
      const t = window.AppLive && AppLive.tips;
      const row = t && t.projectOf && t.projectOf(pid);
      return row ? t.project(row) : pid;
    };
    const was = PID;
    sel.innerHTML = `<option value="">— project —</option>` +
      PROJECTS.map((p) =>
        `<option value="${esc(p.id)}" title="${esc(tip(p.id))}">${esc(p.name || p.id)}</option>`).join("");
    if (PID && PROJECTS.some((p) => p.id === PID)) sel.value = PID;
    else if (subjectProject()) { PID = subjectProject(); sel.value = PID; }
    else if (PROJECTS.length) { PID = PROJECTS[0].id; sel.value = PID; }
    syncParts();
    // The open project left the list, so the pane switches whole: keeping a dirty DOC under the new PID would let
    // Save write one project's document under another's id.
    if (was && PID !== was) {
      const lost = DIRTY;
      switchTo(PID);
      if (lost) out(`Project ${was} is gone, so its unsaved edits were dropped.`, true);
      syncBusy();
      return;
    }
    if (PID && DIRTY && DOC) await loadEntries(true);
    else if (PID) await loadProject();
    else PE.renderEntries();
    syncBusy();
  }

  document.addEventListener("kscope:project-built", (e) => {
    const d = (e && e.detail) || {};
    if (!d.project) return;
    Panes.readChanged("project_load:" + d.project, e);
    Panes.readChanged("project_entries:" + d.project, e);
    LASTSUBJ = null;
    if (d.target && !d.collect) targetBuilt(d.project, d.target);
    if (!PID || d.project !== PID) return;
    if (d.target) invalidatePatches(d.target);
    const what = d.target ? "a source-pane build of " + d.target
                          : "a project document edit (dialog or source tab)";
    const opts = { kscopeProfile: d.kscopeProfile };
    if (DIRTY) {
      d.reloaded = loadEntries(true, opts);
      out(failuresFirst(d.project) + "the stored project changed: " + what + " wrote into the " +
          "document — this pane has UNSAVED edits, so nothing here was " +
          "touched.\npress reload to take the stored version (discards " +
          "these edits) or save to overwrite it", true);
    } else {
      d.reloaded = loadProject(opts).then((loaded) => {
        if (!loaded || DIRTY || d.quiet || PID !== d.project) return;
        if (d.collect && d.seq !== OUT_SEQ) return;
        const failed = failuresFirst(d.project);
        out(failed ? failed + "the document and entry list are reloaded"
          : "updated from " + what + " — the document and entry list are fresh", !!failed);
      });
    }
  });

  document.addEventListener("kscope:subject", (e) => {
    const d = (e && e.detail) || {};
    if (d.phase === "prepare") return;
    if (d.project && d.project !== PID && !DIRTY &&
        (PROJECTS || []).some((p) => p.id === d.project)) {
      if (BUSY) { FOLLOW = d.project; return; }
      switchTo(d.project);
      return;
    }
    FOLLOW = null;
    if (!PID || d.project !== PID || BUSY) return;
    if (window.AppLive && AppLive.isPreVerify && AppLive.isPreVerify()) return;
    const key = [GEN, d.project, d.target, d.kernel, d.version].join("\u0000");
    if (key === LASTSUBJ) return;
    LASTSUBJ = key;
    loadEntries(true);
  });

  scaffold();
  refresh();
})();
