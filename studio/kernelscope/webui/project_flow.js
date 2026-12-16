"use strict";
// Project pane workflow strip, entry open/run/trace/reschedule/A/B dispatch, and kernel sweep.

(function () {
  const esc = Panes.esc;
  let _h = {};
  let PID = null, ENTRIES = null, DOC = null, SELFID = null;
  let VERDICT = {}, FLOW = {}, BUSY = false, DIRTY = false;

  function sync(s) {
    ({ PID, ENTRIES, DOC, SELFID, VERDICT, FLOW, BUSY, DIRTY } = s);
  }
  function bind(h) { _h = h; sync(h.state()); }

  const $ = (id) => document.getElementById(id);
  const out = (txt, isErr, startedAt) => _h.out(txt, isErr, startedAt);
  const setBusy = (b, what) => _h.setBusy(b, what);
  const api = (op, req) => _h.api(op, req);
  const saveDoc = (force, L) => _h.saveDoc(force, L);
  const loadEntries = (quiet, opts) => _h.loadEntries(quiet, opts);
  const selRow = () => window.ProjectEntries.selRow();
  const renderEntries = () => window.ProjectEntries.renderEntries();
  const holdFocus = (el, at) => window.ProjectEntries.holdFocus(el, at);
  const jumpVerdict = (act, tr) => window.ProjectEntries.jumpVerdict(act, tr);
  const invalidatePatches = (tid) => window.ProjectEntries.invalidatePatches(tid);
  const migrateFid = (tid, qn, oldFid) => window.ProjectEntries.migrateFid(tid, qn, oldFid);
  const targetBuilt = (pid, tid) => window.ProjectBuild.targetBuilt(pid, tid);
  const phasedBuild = (breq, quiet) => window.ProjectBuild.phasedBuild(breq, quiet);
  const asWrittenWords = (r) => window.ProjectBuild.asWrittenWords(r);
  const collectWords = (r) => window.ProjectBuild.collectWords(r);
  const failuresFirst = (pid) => window.ProjectBuild.failuresFirst(pid);

  const cpuOnly = () => !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  const CPU_ONLY_LINE = "refused: this server runs no GPU work";

  /**
   * Attaches the split verification mode for an auto-built run or trace request.
   * @param {string} op Endpoint operation name.
   * @param {object} req Mutable request body.
   * @returns {Promise<object>}
   */
  async function withBuildMode(op, req) {
    const t = (ENTRIES && ENTRIES.targets && ENTRIES.targets[req.target]) || {};
    if (t.status === "built" || req.verify != null || !(window.LiveEdit && LiveEdit.splitModeBodyFor)) return req;
    const mode = (await LiveEdit.splitModeBodyFor(op, {})).verify;
    if (mode) req.verify = mode;
    return req;
  }

  /**
   * Augments a project build request with verify mode and cpu-only target GPU selection.
   * @param {object} req Project build request payload.
   * @returns {object}
   */
  function buildRequest(req) {
    if (window.LiveEdit && LiveEdit.splitModeBody) LiveEdit.splitModeBody(req);
    if (!cpuOnly() || req.gpu_type || req.arch || !(window.Boundary && Boundary.buildGpu)) return req;
    const t = (ENTRIES && ENTRIES.targets && ENTRIES.targets[req.target]) || {};
    const arch = Boundary.compileOnly && Boundary.compileOnly();
    if (arch) { req.arch = arch; return req; }
    const gt = Boundary.buildGpu(null, artBase(t) || null);
    if (gt) req.gpu_type = gt;
    return req;
  }

  const gpuFor = (arch, name) => (window.Boundary && Boundary.resolveRunGpu && arch)
    ? Boundary.resolveRunGpu(arch, name) : null;
  const artBase = (t) => String(t.artifact || "").replace(/\.json$/, "");

  function selRef() {
    const s = selRow();
    if (!s) return null;
    return { tid: s.tid, sym: s.e.symbol || "",
             qn: s.e.qualified_name || "",
             fid: s.e.fid || `${s.tid}::${s.e.symbol || s.e.qualified_name}`,
             t: (ENTRIES.targets || {})[s.tid] || {} };
  }

  /** Renders the linear step strip for the currently selected kernel entry. */
  function renderFlow() {
    const el = $("projFlow");
    if (!el) return;
    const r = selRef();
    const f = (r && FLOW[r.fid]) || {};
    const built = r && r.t.status === "built";
    // This shortcut always requests a whole-kernel reorder. Public serves offer the SASS dialog's refill instead.
    const limited = window.UICaps?.status?.()?.public;
    const name = r ? (r.qn || r.sym || "").slice(0, 26) : null;
    const steps = [
      { k: "pick", label: r ? `▶ ${name}` : "▶ Pick a kernel",
        st: r ? "done" : "ready",
        tip: "Click a kernel row in the list; every step here acts on it" },
      { k: "build", label: r && r.t.status === "stale" ? "Rebuild" : "Build",
        st: !r || r.t.status === "error" ? "off" : built ? "done" : "ready",
        tip: "Compile the target with NVCC and prove the split is machine-code identical" },
      { k: "run", label: "Run", st: !r ? "off" : f.run ? "done" : "ready",
        tip: "Run on a real GPU; outputs and input provenance print below" },
      { k: "trace", label: "CUDA trace", st: !r ? "off" : f.trace ? "done" : "ready",
        tip: "Capture the traced operations' values on the GPU, then open the CUDA trace" },
      { k: "wave", label: "Values", st: f.trace ? "done" : "off",
        tip: "The captured values, lane by lane, in the CUDA trace tab" },
      { k: "edit", label: "Edit SASS", st: built ? "ready" : "off",
        tip: "Edit this kernel's SASS; Apply re-assembles with automatic stall and barrier repair" },
      { k: "resched", label: "Reschedule",
        st: limited || !built ? "off" : f.patch != null ? "done" : "ready",
        tip: limited ? "Too much CPU for the public site. Use SASS › ⋯ › optimize for control words."
          : "Rename registers and reschedule the cubin into the patch stack (needs a Blackwell build)" },
      { k: "ab", label: "A/B", st: f.patch != null ? "ready" : "off",
        tip: "Run the original (an inline SASS kernel's reference) and the patch on identical inputs; compare outputs and timings" },
    ];
    const GPU_STEPS = ["run", "trace", "wave", "ab"];
    const shownSteps = cpuOnly() ? steps.filter((s) => GPU_STEPS.indexOf(s.k) < 0) : steps;
    const putBack = holdFocus(el, (c) => (c.dataset.flow ? `[data-flow="${c.dataset.flow}"]` : null));
    el.innerHTML = shownSteps.map((s) =>
      `<button type="button" class="pf-step ${s.st}" data-flow="${s.k}" ` +
      `title="${esc(s.tip)}" data-tip="help"${s.st === "off" ? " disabled" : ""}>` +
      `${esc(s.label)}</button>`
    ).join(`<span class="pf-arrow">→</span>`);
    el.querySelectorAll(".pf-step.ready, .pf-step.done").forEach((b) => {
      b.onclick = () => onFlow(b.dataset.flow);
    });
    putBack();
  }

  async function onFlow(k) {
    const r = selRef();
    if (!r) {
      out("click a kernel row in the list to select it");
      $("projList").querySelector("tr[data-fid]")?.focus({ preventScroll: true });
      return;
    }
    if (k === "pick") return;
    if (BUSY) { out("busy — one operation at a time"); return; }
    const ref = { fid: r.fid, tid: r.tid, sym: r.sym, qn: r.qn };
    if (k === "build") return onAction("build", r.tid, null);
    if (k === "run" || k === "trace") return onAction(k, r.tid, { dataset: ref });
    if (k === "wave") return jumpVerdict("trace", { dataset: ref });
    if (k === "edit") {
      const opened = await openEntry(r.tid, ref);
      if (opened && window.SassEditor) {
        SassEditor.show();
        if (window.Panes) Panes.focusPane("sass");
      }
      return;
    }
    if (k === "resched") return doReschedule(r);
    if (k === "ab") return doAB(r);
  }

  /**
   * Reschedules the selected built entry into the patch stack.
   * @param {object} r Selected entry reference returned by `selRef()`.
   * @returns {Promise<void>}
   */
  async function doReschedule(r) {
    let t = r.t;
    if (t.status !== "built") {
      if (!await openEntry(r.tid, r)) return;
      t = (ENTRIES.targets || {})[r.tid] || {};
    }
    let sym = r.sym;
    if (!sym)
      for (const e of (t.entries || []))
        if (e.qualified_name === r.qn && e.symbol) { sym = e.symbol; break; }
    if (!sym) { out("no built symbol for this entry", true); return; }
    setBusy(true, "rescheduling " + (r.qn || sym));
    const resp = await api("kbox_reschedule", { name: artBase(t), function: sym });
    setBusy(false);
    if (!resp.ok) {
      out("reschedule failed [" + (resp.stage || "?") + "]: " + (resp.error || "") +
          (resp.hint ? "\nhint: " + resp.hint : ""), true);
      return;
    }
    if (resp.applied !== true || resp.patch_id == null) {
      out("reschedule made no applied patch: " +
          (resp.note || resp.reason || JSON.stringify(resp).slice(0, 200)));
      return;
    }
    const fidNow = (SELFID && SELFID.startsWith(r.tid + "::")) ? SELFID : r.fid;
    FLOW[fidNow] = Object.assign({}, FLOW[fidNow], { patch: resp.patch_id });
    const extra = ["renamed", "rescheduled", "regs", "stats"]
      .filter((k) => resp[k] !== undefined)
      .map((k) => `${k}: ${JSON.stringify(resp[k])}`).join("  ");
    out(`rescheduled ${r.qn || sym} → patch p${resp.patch_id}` +
        (extra ? "\n" + extra : "") +
        "\nnext: A/B runs original vs the patch on the same inputs");
    renderFlow();
  }

  /**
   * Runs an A/B comparison between the original/reference cubin and the patched cubin.
   * @param {object} r Selected entry reference returned by `selRef()`.
   * @returns {Promise<void>}
   */
  async function doAB(r) {
    if (cpuOnly()) { out(CPU_ONLY_LINE, true); return; }
    const f = FLOW[r.fid] || {};
    if (f.patch == null) {
      out("reschedule (or apply a SASS edit) first — A/B needs a patch");
      return;
    }
    if (!await openEntry(r.tid, r)) return;
    const t = (ENTRIES.targets || {})[r.tid] || {};
    const arch = (window.AppLive && AppLive.arch) ? AppLive.arch() : null;
    const req = { name: artBase(t), function: r.sym || r.qn,
                  patch_id: f.patch, compare: true };
    const marker = !!(window.SassEdit && SassEdit.markerTwinBase && SassEdit.markerTwinBase());
    const RC = window.RefCompare;
    if (marker && RC && RC.pinned && RC.whenKnown) {
      await RC.whenKnown(10000);
      if (RC.known() && !RC.pinned()) {
        // a source that states its reference has it built only while the kernel's compare switch is on
        const stated = RC.statesRef && RC.statesRef(artBase(t));
        out("A/B runs an inline SASS kernel's patch against its reference, and none is pinned: " +
            (stated ? "turn on \"compare with reference\" in the Execution pane, which builds it, then press A/B again"
              : "give every __sass__ block an else and build, or pin a version as the reference"), true);
        return;
      }
    }
    if (marker) req.ref = "ref";
    const gt = gpuFor(arch, artBase(t));
    if (gt) req.gpu_type = gt;
    setBusy(true, `A/B ${marker ? "reference" : "original"} vs p${f.patch}`);
    if (window.SassEdit && SassEdit.recordRunBody)
      SassEdit.recordRunBody(req, req.function);
    const resp = await api("sassrun", req);
    setBusy(false);
    if (!resp.ok) {
      out("A/B failed [" + (resp.stage || "?") + "]: " + (resp.error || "") +
          (resp.hint ? "\nhint: " + resp.hint : ""), true);
      return;
    }
    const vev = (resp.verdict || {}).evaluated || {};
    const cmp = (((resp.run || {}).compare) || []).filter((c) =>
      !(c.not_judged && (!vev[c.name] || vev[c.name].role === "not_judged")));
    const same = cmp.length && cmp.every((c) => c.identical);
    const diffs = cmp.filter((c) => !c.identical)
      .map((c) => `${c.name || "p" + c.param} first@${c.first_diff_index} maxabs=${c.max_abs_diff}`)
      .join("; ");
    const gpu = ResultGpu.of(resp) || "GPU";
    const ms0 = (resp.original || {}).elapsed_ms;
    const ms1 = (resp.patched || {}).elapsed_ms;
    FLOW[r.fid] = Object.assign({}, FLOW[r.fid], { ab: true });
    out(`A/B on ${gpu} — outputs ${abOutputsText(resp, same, diffs)}` +
        `\noriginal ${ms0} ms  vs  patch p${f.patch} ${ms1} ms` +
        `\nrecorded as run ${resp.run_id || "?"} (runs pane + activity)`);
    renderFlow();
  }

  /**
   * Formats the output comparison summary using server outcome precedence.
   * @param {object} resp Server `/api/sassrun` reply.
   * @param {boolean} same True when all judged compare rows are bit-identical.
   * @param {string} diffs Human-readable mismatch summary.
   * @returns {string}
   */
  function abOutputsText(resp, same, diffs) {
    const so = resp.outcome != null ? (typeof resp.outcome === "object" ? resp.outcome : {}) : null;
    const st = so ? (typeof so.state === "string" && so.state ? so.state : "malformed") : null;
    if (so && st !== "pass" && st !== "identical")
      return `${st.toUpperCase()} ✗` + (so.note != null && so.note !== "" ? `  (${String(so.note)})` : "");
    // the server's word says how much a pass covers ("identical in a sample" judged only a read-back window)
    const word = so && typeof so.word === "string" && so.word ? so.word : null;
    if (word) return `${word.toUpperCase()} ✓` + (word !== "identical" && diffs ? `  (${diffs})` : "");
    if (st === "identical") return "IDENTICAL ✓";
    if (st === "pass") return same ? "IDENTICAL ✓" : "ACCEPTED ✓" + (diffs ? "  (within tolerance: " + diffs + ")" : "");
    return same ? "IDENTICAL ✓" : "DIFFER ✗  (" + diffs + ")";
  }

  /**
   * Opens a kernel entry in the viewer, auto-building an unbuilt target first.
   * @param {string} tid Target identifier.
   * @param {?object} ref Row element or dataset map identifying the kernel.
   * @param {?object} L Optional launch bag whose cancel id rides save/build.
   * @param {?object} owner Optional navigation token.
   * @returns {Promise<boolean>}
   */
  async function openEntry(tid, ref, L, owner) {
    if (!ENTRIES || !ENTRIES.ok) return false;
    if (!(ENTRIES.targets || {})[tid]) {
      out(`no target ${tid} in this project — the row list was refreshing; click again`, true);
      return false;
    }
    let t = (ENTRIES.targets || {})[tid] || {};
    ref = (ref && ref.dataset) ? ref.dataset : (ref || {});
    let sym = ref.sym || null;
    const fid = ref.fid || null;
    const qn = ref.qn || "";
    let rebuilt = false;
    const pid0 = PID;
    const navigation = owner === undefined ? window.AppLive?.beginNavigation() : owner;
    if (window.KSubject && !KSubject.ownsNavigation(navigation)) return false;
    setBusy(true, "opening");
    try {
      const workspace = (DOC?.extra || {}).agent_workspace;
      if (t.status === "unbuilt" && workspace && window.KSubject) {
        return KSubject.navigate({ project: pid0, target: tid });
      }
      if (t.status === "unbuilt") {
        if (DIRTY && DOC) {
          await saveDoc(false, L);
          if (DIRTY || PID !== pid0) return false;
          t = (ENTRIES.targets || {})[tid] || {};
        }
        setBusy(true, "building " + tid);
        const r = await api("project_build",
                            buildRequest(Panes.withCancelId({ id: pid0, target: tid }, L)));
        setBusy(false);
        if (!r.ok) {
          out("build failed [" + (r.stage || "?") + "]: " + (r.error || "") +
              (r.stderr ? "\n" + r.stderr : ""), true);
          return false;
        }
        rebuilt = true;
        targetBuilt(pid0, tid);
        invalidatePatches(tid);
        if (window.AppLive) await AppLive.refreshIndex();
        await loadEntries();
        t = (ENTRIES.targets || {})[tid] || {};
      }
      if (!sym) {
        const m = migrateFid(tid, qn, fid);
        if (typeof m === "number") {
          out(m === 0
            ? `no built kernel matches '${qn}'`
            : `'${qn}' has ${m} template instantiations — pick a concrete row`, true);
          renderEntries();
          return false;
        }
        sym = m.symbol;
        renderEntries();
      }
      if (!window.AppLive || !t.artifact) return false;
      if (window.KSubject && !KSubject.ownsNavigation(navigation)) return false;
      let word = "opened";
      const ksel = $("kernel"), fsel = $("func");
      if (rebuilt || !(ksel && ksel.value === t.artifact && sym && fsel && fsel.value === sym)) {
        await AppLive.refreshIndex();
        if (window.KSubject && !KSubject.ownsNavigation(navigation)) return false;
        if (rebuilt && window.AppLive.reloadKernel) {
          const ok = await AppLive.reloadKernel(t.artifact, undefined, { navigation })
            .then(result => result !== false, () => false);
          if (!ok) { out("could not load " + t.artifact, true); return false; }
          if (window.KSubject && !KSubject.ownsNavigation(navigation)) return false;
          if (sym && window.KSubject) KSubject.navigate({ kernel: sym });
        } else {
          if (!(window.KSubject && KSubject.navigate({ file: t.artifact, kernel: sym || null }))) {
            out("could not open " + t.artifact, true);
            return false;
          }
          word = "opening";
        }
      }
      out(`${word} ${t.artifact}${sym ? " @ " + sym : ""}` +
          (word === "opening" ? /* not a wait: navigation was handed off and this receipt has no pending read. */ "…" : ""));
      return true;
    } finally {
      setBusy(false);
    }
  }

  function subjectOf(tid, tr) {
    const t = ((ENTRIES && ENTRIES.targets) || {})[tid] || {};
    const fn = (tr && tr.dataset && (tr.dataset.sym || tr.dataset.qn)) || null;
    return { kind: "project", pid: PID, tid,
             name: artBase(t) || null,
             fid: (tr && tr.dataset && (tr.dataset.qn || tr.dataset.sym))
                  ? tid + "::" + (tr.dataset.qn || tr.dataset.sym) : "",
             fn, short: (tr && tr.dataset.qn) || null };
  }

  /**
   * Copies touched launch-panel fields onto a project request payload.
   * @param {object} req Mutable request object.
   * @param {?object} L Launch bag from LaunchPanel.
   * @returns {object}
   */
  function mergeBag(req, L) {
    if (!L) return req;
    if (L.grid) req.grid = L.grid;
    if (L.block) req.block = L.block;
    if (L.smem !== undefined && String(L.smem).trim() !== "")
      req.shmem = parseInt(L.smem, 10) || 0;
    if (L.gpu) req.gpu_type = L.gpu;
    const inp = (window.LaunchPanel && LaunchPanel.inputBody)
      ? LaunchPanel.inputBody(L) : null;
    if (inp) req.input = inp;
    if (L.args && Object.keys(L.args).length) req.args = L.args;
    if (L.bench || L.bench === false) req.bench = L.bench;
    if (L.phased_timing !== undefined) req.phased_timing = L.phased_timing;
    if (L.readback_elements) req.readback_elements = L.readback_elements;
    if (L.readback_storage) req.readback_storage = L.readback_storage;
    if (L.warp !== undefined && L.warp !== null) req.warp = L.warp;
    else if (L.warps) req.warps = L.warps;
    Panes.withCancelId(req, L);
    return req;
  }

  async function onAction(act, tid, tr) {
    if (act !== "open" && window.LaunchPanel && LaunchPanel.arm && LaunchPanel.launch) {
      LaunchPanel.arm(subjectOf(tid, tr), act, { reveal: false });
      try {
        return await LaunchPanel.launch(act);
      } finally {
        if (LaunchPanel.refresh) LaunchPanel.refresh();
      }
    }
    return dispatchAction(act, tid, tr, null);
  }

  /**
   * Executes a `build`, `open`, `run`, or `trace` verb for a project target/entry.
   * @param {string} act Verb name.
   * @param {string} tid Target identifier.
   * @param {?object} tr Row element or dataset holder.
   * @param {?object} L Optional launch bag.
   * @param {?string} fnHint Optional fallback kernel symbol name.
   * @returns {Promise<?object>}
   */
  async function dispatchAction(act, tid, tr, L, fnHint) {
    if (act !== "build" && act !== "open" && cpuOnly()) {
      out(CPU_ONLY_LINE, true);
      return { line: CPU_ONLY_LINE };
    }
    if (BUSY) {
      out("busy — one operation at a time");
      return { line: "refused: the Project pane is busy — one operation at a time" };
    }
    const fid = tr ? tr.dataset.fid : null;
    const pid0 = PID;
    const navigation = window.KSubject?.navigation();
    const sym = (tr && tr.dataset && (tr.dataset.sym || tr.dataset.qn)) || fnHint || null;
    if (act === "build" && DIRTY && DOC) {
      const saved = await saveDoc(false, L);
      if (PID !== pid0)
        return { line: "refused: the pane switched projects while saving" };
      if (DIRTY)
        return { line: saved && saved.stage === "cancelled"
                   ? "build cancelled: the save before it was stopped"
                   : "build stopped: the save was refused — see the Project pane output" };
    }
    if (act === "build") {
      const sel = selRow();
      const selQn = sel ? sel.e.qualified_name : null;
      const selOld = SELFID;
      setBusy(true, "building " + tid);
      const breq = Panes.withCancelId({ id: pid0, target: tid }, L);
      const r = await phasedBuild(breq);
      setBusy(false);
      const bline = r.ok
        ? `built ${r.name} rev ${r.revision} in ${r.elapsed_ms} ms — ` +
          `${(r.entries || []).length} entries` + asWrittenWords(r) +
          (r.upgrade_token ? collectWords(r)
            : (r.identical === false ? "  (split NOT identical)" : "") +
              (r.verified === false ? "  (NOT verified)" : ""))
        : "build failed [" + (r.stage || "?") + "]: " + (r.error || "");
      out(r.ok ? bline
               : (PID === pid0 ? failuresFirst(pid0) : "") + bline + (r.stderr ? "\n" + r.stderr : ""), !r.ok);
      if (r.ok) invalidatePatches(tid);
      if (r.ok && window.AppLive) await AppLive.refreshIndex();
      if (r.ok && window.AppLive && r.name && window.KSubject &&
          KSubject.current().file === r.name + ".json")
        await AppLive.reloadKernel(r.name + ".json", undefined, { navigation }).catch(() => {});
      await loadEntries();
      if (r.ok && selQn) { migrateFid(tid, selQn, selOld); renderEntries(); }
      return { line: bline.split("\n")[0] };
    }
    if (act === "open") {
      await openEntry(tid, tr);
      return null;
    }
    if (act === "run" || act === "trace") {
      setBusy(true, act + " " + (sym || fid));
      const OP = window.OutputPane;
      const capture = OP?.beginCapture(act === "run" ? "run" : "trace");
      if (OP && act === "run" && OP.showBusy)
        OP.showBusy("running " + esc((tr && tr.dataset && tr.dataset.qn) || sym || fid || "") + " on the GPU…",
                    { op: "run" });
      const t0 = Date.now();
      const op = act === "run" ? "project_run" : "project_trace";
      const req = await withBuildMode(op, mergeBag({ id: pid0, target: tid, function: sym }, L));
      const r = await api(op, req);
      const dt = ((Date.now() - t0) / 1000).toFixed(1);
      setBusy(false);
      if (OP?.captureCurrent(capture) === false) return { stale: true, payload: r };
      if (OP && act === "run" && OP.showRun) OP.showRun(r, { fn: sym || fid || "", capture });
      if (OP && act === "trace" && OP.showTraceResult) OP.showTraceResult(r, { capture, project: true });
      if (!r.ok) {
        VERDICT[fid] = { cls: "err", text: act + " ✗", act,
                         title: `[${r.stage}] ${r.error || ""}`.slice(0, 300) };
        out(act + " failed [" + (r.stage || "?") + "]: " + (r.error || "") +
            (r.hint ? "\nhint: " + r.hint : "") + (r.stderr ? "\n" + r.stderr : ""), true);
      } else if (act === "run") {
        VERDICT[fid] = { cls: "ok", text: `run ✓ ${dt}s`, act, title: JSON.stringify(r.launch) };
        FLOW[fid] = Object.assign({}, FLOW[fid], { run: true });
        const gpu = ResultGpu.of(r) || "GPU";
        const lines = [(r.auto_built ? "(auto-built)  " : "") +
          `ran ${r.function} on ${gpu} in ${r.elapsed_ms} ms — launch ` + JSON.stringify(r.launch)];
        for (const o of r.outputs || []) {
          const v = (o.values || []).slice(0, 8).map((x) => typeof x === "number" ? +x.toPrecision(5) : x);
          lines.push(`  ${o.name || "p" + o.param} [${o.elem}×${o.count}] = ${JSON.stringify(v)}${/* not a wait: an abbreviated value or static text. */ "…"}`);
        }
        if (r.stale_warning) lines.push("STALE: " + r.stale_warning);
        for (const i of ((r.input || {}).resolved || []))
          if (i.pattern === "h5")
            lines.push(`  ${i.name || "p" + i.param} ← REAL data ${i.path}:${i.dataset} (${i.elems} values)`);
        out(lines.join("\n"));
      } else {
        const k = (r.kernels || [])[0] || {};
        VERDICT[fid] = { cls: "ok", text: `trace ✓ ${k.records}r`, act, title: k.file || "" };
        FLOW[fid] = Object.assign({}, FLOW[fid], { trace: true });
        const cap = k.device_cap ? `  cap K=${k.device_cap.k}${k.device_cap.truncated ? ` (suppressed ${k.device_cap.suppressed})` : ""}` : "";
        const realIn = (Array.isArray(r.input) ? r.input : (r.input || {}).resolved || [])
          .filter((i) => i.pattern === "h5")
          .map((i) => `\n  ${i.name || "p" + i.param} ← REAL data ${i.path}:${i.dataset} (${i.elems} values)`).join("");
        out((r.auto_built ? "(auto-built)  " : "") +
            `traced ${k.kernel}: ${k.records} records, ${k.threads} threads${cap}` +
            realIn + `\n${k.source_file || ""} → ${k.file}`);
      }
      if (r.auto_built) {
        invalidatePatches(tid);
        await loadEntries();
        migrateFid(tid, (tr && tr.dataset.qn) || "", fid);
        renderEntries();
      } else renderEntries();
      if (act === "trace" && r.ok && !window.AppLive?.look?.()) {
        const traceMsg = $("projOut") ? $("projOut").textContent : "";
        const opened = await openEntry(tid, tr, L, navigation);
        if (window.AppLive && AppLive.refreshTraces)
          await AppLive.refreshTraces((r.kernels || []).map((x) => x.file), r.kernels);
        if (opened && window.Panes) Panes.setPaneVisible("output", true);
        if (traceMsg) out(traceMsg + (opened ? "\n→ CUDA trace in the Execution pane" : ""));
      }
      if (!r.ok)
        return { line: act + " failed [" + (r.stage || "?") + "] " + String(r.error || "").slice(0, 120) };
      if (act === "run")
        return { line: `ran ${r.function} in ${r.elapsed_ms} ms` + (r.auto_built ? " (auto-built)" : "") };
      const k0 = (r.kernels || [])[0] || {};
      return { line: `traced ${k0.kernel || sym || ""}: ${k0.records} records` + (r.auto_built ? " (auto-built)" : "") };
    }
    return null;
  }

  /** Runs every currently listed kernel row sequentially and prints a summary sweep log. */
  async function runShown() {
    if (cpuOnly()) { out(CPU_ONLY_LINE, true); return; }
    if (BUSY) { out("busy — one operation at a time"); return; }
    const refs = [...document.querySelectorAll("#projList tr[data-fid]")]
      .map((tr) => ({ fid: tr.dataset.fid, tid: tr.dataset.tid, sym: tr.dataset.sym, qn: tr.dataset.qn }));
    if (!refs.length) { out("no entries shown — clear the filter?"); return; }
    const t0 = performance.now();
    let okN = 0, failN = 0;
    const fails = [];
    for (let i = 0; i < refs.length; i++) {
      const ref = refs[i];
      out(`sweep ${i + 1}/${refs.length}… — ${okN} ✓ ${failN} ✗`, false, t0);
      await dispatchAction("run", ref.tid, { dataset: ref }, null);
      const v = VERDICT[ref.fid];
      if (v && v.cls === "ok") okN++;
      else {
        failN++;
        fails.push(`${ref.qn || ref.sym}: ${(v && v.title) || "?"}`);
        if (v && /mcp-config/.test(v.title || "")) break;
      }
    }
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    out(`sweep done in ${dt}s — ${okN} ✓ / ${failN} ✗ of ${refs.length}` +
        (fails.length ? "\n" + fails.slice(0, 8).join("\n") : ""), failN > 0);
  }

  window.ProjectFlow = {
    bind, sync, cpuOnly, CPU_ONLY_LINE, withBuildMode, buildRequest, gpuFor, artBase,
    selRef, renderFlow, onFlow, doReschedule, doAB, abOutputsText, openEntry,
    subjectOf, mergeBag, onAction, dispatchAction, runShown,
  };
})();
