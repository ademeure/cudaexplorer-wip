"use strict";
// Project pane phased builds, background verification tracking, Build all sweep, and project CRUD.

(function () {
  let _h = {};
  let PID = null, GEN = 0, ENTRIES = null, DOC = null, SELFID = null;
  let BUSY = false, DIRTY = false, EGEN = 0, OUT_SEQ = 0;

  function sync(s) {
    ({ PID, GEN, ENTRIES, DOC, SELFID, BUSY, DIRTY, EGEN, OUT_SEQ } = s);
  }
  function bind(h) { _h = h; sync(h.state()); }

  const $ = (id) => document.getElementById(id);
  const body = () => _h.body();
  const out = (txt, isErr, startedAt) => _h.out(txt, isErr, startedAt);
  const setBusy = (b, what) => _h.setBusy(b, what);
  const setDirty = (v) => _h.setDirty(v);
  const api = (op, req) => _h.api(op, req);
  const saveDoc = (force, L) => _h.saveDoc(force, L);
  const loadEntries = (quiet, opts) => _h.loadEntries(quiet, opts);
  const refresh = () => _h.refresh();
  const setMode = (m) => _h.setMode(m);
  const renderFiles = () => window.ProjectEntries.renderFiles();
  const renderVisual = () => window.ProjectEntries.renderVisual();
  const renderEntries = () => window.ProjectEntries.renderEntries();
  const selRow = () => window.ProjectEntries.selRow();
  const invalidatePatches = (tid) => window.ProjectEntries.invalidatePatches(tid);
  const migrateFid = (tid, qn, oldFid) => window.ProjectEntries.migrateFid(tid, qn, oldFid);
  const buildRequest = (req) => window.ProjectFlow.buildRequest(req);

  const UPGRADES = new Set();
  function savesOnly(r) { return !!r && (r.verify_mode === "off" || r.verify_mode === "quick"); }
  function collectWords(r) { return savesOnly(r) ? "  (saving in background)" : "  (verifying in background)"; }
  function asWrittenWords(r) { return savesOnly(r) ? "  (built as written: no split, no proof)" : ""; }

  const COLLECT_FAILED = new Map();
  const NEWEST_BUILD = new Map();
  const BUILD_ALL_STOPPED = new Map();
  const failKey = (pid, tid) => pid + "\u0000" + (tid || "");

  function collectFailures(pid) {
    return [...COLLECT_FAILED].filter(([k]) => k.startsWith(pid + "\u0000"))
      .map(([, f]) => [f.line, f.away].filter(Boolean).join("\n"));
  }

  function outFailures() {
    const lines = PID ? collectFailures(PID) : [];
    if (BUILD_ALL_STOPPED.has(PID)) { lines.push(BUILD_ALL_STOPPED.get(PID)); BUILD_ALL_STOPPED.delete(PID); }
    out(lines.join("\n"), lines.length > 0);
  }

  function failuresFirst(pid) {
    const failures = pid ? collectFailures(pid) : [];
    return failures.length ? failures.join("\n") + "\n" : "";
  }

  function targetBuilt(pid, tid) {
    COLLECT_FAILED.delete(failKey(pid, tid));
  }

  /**
   * Starts a phased target build and tracks its background `/api/project_build_upgrade` collect.
   * @param {object} breq Build request payload with `id` and `target`.
   * @param {boolean} [quiet=false] Suppress immediate output banner when driven by `buildAll`.
   * @returns {Promise<object>} Phase-A reply carrying optional `collected` promise.
   */
  async function phasedBuild(breq, quiet = false) {
    const key = failKey(breq.id, breq.target);
    const req = buildRequest(Object.assign({ phased: true }, breq));
    const r = await api("project_build", req);
    if (r.ok) {
      COLLECT_FAILED.delete(key);
      if (r.upgrade_token) NEWEST_BUILD.set(key, r.upgrade_token); else NEWEST_BUILD.delete(key);
    }
    if (r.ok && r.upgrade_token && !UPGRADES.has(r.upgrade_token)) {
      const tok = r.upgrade_token;
      const target = breq.target || "the target";
      const what = savesOnly(r) ? "save" : "verify";
      UPGRADES.add(tok);
      if (window.KBusy)
        KBusy.begin("project-verify:" + tok, { op: what, host: "#projBusy", pane: "proj",
          title: savesOnly(r) ? "saving " + target + " (built as written: no split, no proof)"
            : "verifying " + target + " (split + identity proof)", alive: () => UPGRADES.has(tok) });
      r.collected = (async () => {
        let failed = null;
        const fail = (q, why) => {
          if (q && ((q.stage === "upgrade_lost" && q.reason === "generation_superseded")
                    || (q.stage === "cancelled" && q.reason === "superseded"))) return;
          if (NEWEST_BUILD.get(key) !== tok) return;
          failed = what + " (" + (breq.target || "?") + ") failed" + why;
          COLLECT_FAILED.set(key, { tok, line: failed, away: (COLLECT_FAILED.get(key) || {}).away });
          if (!quiet && PID === breq.id) out(failed, true);
        };
        try {
          const q = await api("project_build_upgrade", { id: breq.id, target: breq.target, upgrade_token: r.upgrade_token });
          const unanswered = !q || !q.stage || q.stage === "network";
          if (q && q.ok === false) fail(q, " [" + (q.stage || "http") + "]: " + (q.error || "") +
                                          (unanswered ? ", so nothing says the build was saved" : ""));
        } catch (e) { fail(null, ": the page lost its answer, so nothing says the build was saved"); }
        finally {
          UPGRADES.delete(r.upgrade_token);
          if (window.KBusy) KBusy.end("project-verify:" + r.upgrade_token);
          const detail = { project: breq.id, target: breq.target, quiet: quiet || NEWEST_BUILD.get(key) !== tok,
                           collect: true, seq: _h.outSeq() };
          try { document.dispatchEvent(new CustomEvent("kscope:project-built", { detail })); } catch (e2) { }
          try { await detail.reloaded; } catch (e3) { }
        }
        return failed;
      })();
    }
    return r;
  }

  /**
   * Builds every non-current (or all, when forced) target sequentially and tracks background collects.
   * @param {boolean} force Rebuild up-to-date targets as well.
   * @returns {Promise<void>}
   */
  async function buildAll(force) {
    if (BUSY) { out("busy — one operation at a time"); return; }
    if (!PID || !ENTRIES || !ENTRIES.ok) { out("no project selected", true); return; }
    const pid = PID;
    const navigation = window.KSubject?.navigation();
    if (DIRTY && DOC) {
      await saveDoc();
      if (DIRTY || PID !== pid) return;
    }
    const tids = Object.keys(ENTRIES.targets || {});
    const todo = force ? tids : tids.filter((t) => (ENTRIES.targets[t] || {}).status !== "built");
    if (!todo.length) {
      out(`all ${tids.length} target${tids.length === 1 ? " is" : "s are"} ` +
          "up to date — Shift-click Build all to force a rebuild");
      return;
    }
    const sel = selRow();
    const selQn = sel ? sel.e.qualified_name : null;
    const selTid = sel ? sel.tid : null;
    const selOld = SELFID;
    const log = [force
      ? `rebuilding all ${todo.length} target${todo.length === 1 ? "" : "s"}`
      : `building ${todo.length} of ${tids.length} targets (up-to-date targets skipped — shift-click forces)`];
    let okN = 0, failN = 0, awayFail = null, started = 0, aborted = false;
    const collects = [];
    setBusy(true, "build all");
    try {
      for (const tid of todo) {
        if (PID !== pid) {
          aborted = true;
          BUILD_ALL_STOPPED.set(pid, `build all stopped when the pane left ${pid}: ` +
            `${todo.slice(started).join(", ")} not built`);
          break;
        }
        started++;
        log.push(`  ${tid}: building`);
        out(log.join("\n"), failN > 0);
        const r = await phasedBuild({ id: pid, target: tid }, true);
        if (r.ok) {
          okN++;
          invalidatePatches(tid);
          const built = `  ${tid}: ✓ ${(r.entries || []).length} entries in ${r.elapsed_ms} ms` +
            asWrittenWords(r) + (r.identical === false ? "  (split NOT identical)" : "");
          log[log.length - 1] = built + (r.upgrade_token ? collectWords(r) : "");
          if (r.collected) collects.push({ tid, tok: r.upgrade_token, at: log.length - 1, built, done: r.collected });
        } else {
          failN++;
          const stage = r.stage || "?", error = String(r.error || "").split("\n")[0].slice(0, 160);
          log[log.length - 1] = `  ${tid}: ✗ [${stage}] ${error}`;
          if (PID !== pid) {
            const key = failKey(pid, tid), standing = COLLECT_FAILED.get(key) || { tok: null, line: null };
            const rec = { tok: standing.tok, line: standing.line, away: `build (${tid}) failed [${stage}]: ${error}` };
            COLLECT_FAILED.set(key, rec);
            awayFail = { tid, rec };
          }
        }
        if (PID === pid) out(log.join("\n"), failN > 0);
      }
    } finally {
      setBusy(false);
    }
    const summary = () => `build all: ${okN} ✓ / ${failN} ✗ of ${todo.length}` + (aborted ? " (stopped early)" : "");
    log.push(summary());
    if (PID === pid) out(log.join("\n"), failN > 0 || aborted);
    const logSeq = _h.outSeq();
    const stayed = PID === pid;
    if (stayed) {
      if (window.AppLive) {
        try { await AppLive.refreshIndex(); } catch (e) { }
        const curF = window.KSubject && KSubject.current().file;
        const onScreen = curF && Object.entries(ENTRIES.targets || {})
          .find(([tid, t]) => t.artifact === curF && todo.indexOf(tid) >= 0);
        if (onScreen && AppLive.reloadKernel)
          await AppLive.reloadKernel(curF, undefined, { navigation }).catch(() => {});
      }
      await loadEntries();
      if (selQn && selTid) { migrateFid(selTid, selQn, selOld); renderEntries(); }
    }
    if (!collects.length) return;
    for (const c of collects) c.failed = await c.done;
    const lost = [];
    for (const c of collects) {
      const f = COLLECT_FAILED.get(failKey(pid, c.tid));
      const failed = c.failed && f && f.tok === c.tok ? c.failed : null;
      if (failed) { okN--; failN++; lost.push(`  ${c.tid}: ✗ ${failed}`); }
      log[c.at] = failed ? lost[lost.length - 1]
        : c.failed ? c.built + "  (not saved: a later build of it took over)" : c.built;
    }
    const awayNow = awayFail && COLLECT_FAILED.get(failKey(pid, awayFail.tid));
    if (awayNow && awayNow.away === awayFail.rec.away) lost.push(`  ${awayFail.tid}: ✗ ${awayFail.rec.away}`);
    log[log.length - 1] = summary();
    if (PID !== pid) return;
    if (stayed && _h.outSeq() === logSeq) out(log.join("\n"), failN > 0 || aborted);
    else if (lost.length) out(lost.concat(summary()).join("\n"), true);
  }

  const SCRATCH_MSG = "project id 'scratch' is reserved for the default project " +
    "(the kernels no project claims) — pick another id";

  function refocus(had, ...ids) {
    const a = document.activeElement;
    if (!had || (a && a !== document.body && a.isConnected && a.checkVisibility())) return;
    ids.map($).find((e) => e && e.checkVisibility())?.focus({ preventScroll: true });
  }

  const STUB = { files: { "main.cu": "__global__ void k(float* o) { o[threadIdx.x] = 0.f; }\n" }, main: "main.cu" };

  /**
   * Prompts for a project id, validates uniqueness, and creates a new `project@2` document.
   * @param {object} [seed=STUB] Initial `{ files, main, name? }` seed payload.
   * @returns {Promise<void>}
   */
  async function newProject(seed = STUB) {
    if (BUSY) return;
    const had = body().contains(document.activeElement);
    const pid = (window.prompt("new project id (letters, digits, - _)", seed.name || "") || "").trim();
    if (!pid) return;
    if (pid.toLowerCase() === "scratch") { out(SCRATCH_MSG, true); return; }
    if (DIRTY && !window.confirm("Discard your unsaved edits to " + PID +
        "?\nCreating a project switches to its files.")) return;
    const files = {};
    for (const [path, text] of Object.entries(seed.files)) files[path] = { content: text };
    const doc = { schema: "lineinfo-split/project@2", id: pid, name: pid, files,
      targets: [{ id: "t1", main: seed.main }] };
    const gen = GEN, editGen = EGEN;
    setBusy(true, "creating");
    const r = await api("project_save", { id: pid, project: doc, expect_updated_ns: 0 });
    if (r.ok) _h.setBusyFocus(null);
    setBusy(false);
    if (!r.ok) {
      out(r.stage === "conflict"
        ? `Project ${pid} already exists. Open it from the project selector, or choose a different name.`
        : "create refused: " + (r.error || ""), true);
      return;
    }
    if (GEN !== gen || EGEN !== editGen) {
      await refresh();
      out(`created ${r.id} — kept your current project and edits. Open the new project from the selector.`);
      return;
    }
    const { selectedGen, selectedEditGen } = _h.selectCreated(r.id);
    if ($("projFilter")) $("projFilter").value = "";
    setDirty(false);
    renderFiles(); renderVisual(); renderEntries();
    await refresh();
    if (GEN !== selectedGen || EGEN !== selectedEditGen || PID !== r.id) return;
    setMode("settings");
    out(`created ${r.id} — open ${seed.main} to edit the source, or use Manage files & targets to add files`);
    refocus(had, "projSel", "projNew");
  }

  /** Prompts and deletes the currently selected project after checking `doc_sha256`. */
  async function deleteProject() {
    if (!PID) { out("no project selected", true); return; }
    const pid = PID, had = body().contains(document.activeElement);
    setBusy(true, "checking");
    const plan = await api("project_delete", { id: pid, dry_run: true });
    setBusy(false);
    const sha = plan.ok && plan.would_delete && plan.would_delete.doc_sha256;
    if (typeof sha !== "string" || !sha) {
      out("delete refused: " + (plan.error || "the serve did not name the stored version") +
        " — nothing was deleted", true);
      return;
    }
    if (!window.confirm(`delete project ${pid}? The stored project.json ` +
        "is removed (built artifacts stay in the catalog).")) return;
    if (PID !== pid) return;
    setBusy(true, "deleting");
    const r = await api("project_delete", { id: pid, expect_doc_sha256: sha });
    setBusy(false);
    if (!r.ok) { out("delete refused: " + (r.error || ""), true); return; }
    _h.clearDeleted();
    setDirty(false);
    renderEntries();
    await refresh();
    renderFiles();
    renderVisual();
    out(`deleted ${r.id}`);
    refocus(had, "projSel", "projNew");
  }

  window.ProjectBuild = {
    bind, sync, savesOnly, collectWords, asWrittenWords, collectFailures,
    outFailures, failuresFirst, targetBuilt, phasedBuild, buildAll, refocus,
    newProject, deleteProject,
  };
})();
