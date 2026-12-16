"use strict";
// Project pane entry list, status badges, target/dim visual editor, and project files inventory.

(function () {
  const esc = Panes.esc;
  let _h = {};
  let PROJECTS = null, PID = null, ENTRIES = null, DOC = null, SELFID = null;
  let VERDICT = {}, FLOW = {}, FILTER = "", BUSY = false, BUSY_FOCUS = null;
  let READ_AT = 0;

  function sync(s) {
    ({ PROJECTS, PID, ENTRIES, DOC, SELFID, VERDICT, FLOW, FILTER, BUSY, BUSY_FOCUS, READ_AT } = s);
  }
  function bind(h) { _h = h; sync(h.state()); }

  const $ = (id) => document.getElementById(id);
  const body = () => _h.body();
  const out = (txt, isErr, startedAt) => _h.out(txt, isErr, startedAt);
  const syncBusy = () => _h.syncBusy();
  const pushDoc = (note, keepEditor) => _h.pushDoc(note, keepEditor);
  const cpuOnly = () => !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  const openEntry = (...a) => window.ProjectFlow.openEntry(...a);
  const onAction = (...a) => window.ProjectFlow.onAction(...a);
  const renderFlow = () => window.ProjectFlow.renderFlow();

  /**
   * Focus-preservation helper around DOM repaints; restores focus to the selector returned by `at`.
   * @param {HTMLElement} el Container element being repainted.
   * @param {function(Element): ?string} at Maps the previously focused element to a CSS selector.
   * @returns {function(): void} Callback to run after repainting `el`.
   */
  function holdFocus(el, at) {
    const held = [document.activeElement, BUSY_FOCUS].find((c) => c && el.contains(c));
    if (!held || held === el) return () => {};
    const sel = at(held);
    return () => {
      const again = sel && el.querySelector(sel);
      if (BUSY) { _h.setBusyFocus(again || el); return; }
      again?.focus({ preventScroll: true });
      if (document.activeElement !== again) KFocus.rest(el);
    };
  }

  function listControl(c) {
    const tr = c.closest("tr[data-fid]");
    if (tr) return `tr[data-fid="${CSS.escape(tr.dataset.fid)}"]` + (c === tr ? ""
      : c.dataset.act ? ` .proj-act[data-act="${CSS.escape(c.dataset.act)}"]` : " .proj-vchip");
    const tid = c.dataset.stbuild || c.dataset.tid;
    return tid ? `.proj-act[data-tid="${CSS.escape(tid)}"]` : null;
  }

  function editorControl(c) {
    if (c.id) return `#${c.id}`;
    const key = ["dim", "dimval", "deldim", "tgtmain"].find((k) => c.dataset[k] !== undefined);
    return key ? `[data-${key}="${CSS.escape(c.dataset[key])}"]` : null;
  }

  /** Renders the project files strip and wires file open and dialog buttons. */
  function renderFiles() {
    if (typeof _h !== "undefined" && _h.state) sync(_h.state());
    const el = $("projFiles");
    if (!el) return;
    if (!DOC) {
      el.innerHTML = `<span style="opacity:.6">no project selected</span>`;
      return;
    }
    DOC.files = DOC.files || {};
    // null prototype: file names are user-typed keys (`__proto__` is data)
    const mains = Object.create(null);
    (DOC.targets || []).forEach((t) => {
      if (t && t.main) (mains[t.main] = mains[t.main] || []).push(t.id);
    });
    const back = holdFocus(el, (c) => c.id === "projManage" ? "#projManage"
      : c.dataset.file != null ? `[data-file="${CSS.escape(c.dataset.file)}"]` : null);
    el.innerHTML = Object.keys(DOC.files).map((n) => {
      const sz = String((DOC.files[n] || {}).content || "").length;
      const used = mains[n] || [];
      const list = used.length ? `main of ${used.join(", ")}` : "";
      return `<button type="button" class="proj-file" data-file="${esc(n)}" data-tip="cut" ` +
        `title="${esc([n, `${sz} chars`, list].filter(Boolean).join(", "))}"` +
        `><span class="proj-path"><bdi>${esc(n)}</bdi></span>` +
        `<span class="proj-fsz">${sz} chars</span>` +
        (list ? `<span class="proj-fmain">${esc(list)}</span>` : "") + `</button>`;
    }).join("") +
      `<button type="button" class="proj-act" id="projManage">Manage files &amp; targets</button>`;
    el.querySelectorAll("[data-file]").forEach((s) => {
      s.onclick = () => {
        if (BUSY) { out("busy — one operation at a time"); return; }
        openDocFile(s.dataset.file);
      };
    });
    const mg = $("projManage");
    if (mg) mg.onclick = openManage;
    syncBusy();
    back();
  }

  function openManage() {
    if (window.ProjectDialog) ProjectDialog.open({ pid: PID });
    else out("the files & targets dialog is unavailable on this page", true);
  }

  /**
   * Opens a project source file through KSubject in an owning target, then focuses its tab.
   * @param {string} rel Relative source file path within the project document.
   * @returns {Promise<void>}
   */
  async function openDocFile(rel) {
    if (!DOC) return;
    if (!ENTRIES || !ENTRIES.ok) {
      out("entries not loaded yet — press Refresh, then click again", true);
      return;
    }
    const tids = Object.keys(ENTRIES.targets || {});
    let tid = ((DOC.targets || []).find((t) => t && t.main === rel) || {}).id || null;
    if (!tid && window.KSubject) {
      const c = KSubject.current();
      if (c.project === PID && c.target && tids.indexOf(c.target) >= 0) tid = c.target;
    }
    if (!tid) tid = tids[0] || null;
    if (!tid) {
      out("this project has no targets: add one with Manage files & targets", true);
      return;
    }
    const t = (ENTRIES.targets || {})[tid] || {};
    const e0 = (t.entries || [])[0] || {};
    let opened;
    if (t.status === "unbuilt" && DOC?.extra?.agent_workspace && window.KSubject) {
      opened = await KSubject.navigate({ project: PID, target: tid });
    } else if (!e0.symbol && !e0.qualified_name) {
      if (t.artifact && t.status !== "unbuilt" && window.KSubject)
        opened = KSubject.navigate({ file: t.artifact });
      else {
        out(`target ${tid} has no kernels and no built artifact yet — ` +
            "build it first (its build action above)", true);
        return;
      }
    } else {
      opened = await openEntry(tid, { dataset: {
        sym: e0.symbol || "", qn: e0.qualified_name || "", fid: e0.fid || "" } });
    }
    if (!opened) return;
    if (window.AppLive && AppLive.openSourceFile)
      AppLive.openSourceFile(((ENTRIES.targets || {})[tid] || {}).artifact, rel);
    if (window.Panes) {
      Panes.setPaneVisible("orig", true);
      if (document.body.classList.contains("ks-mobile")) Panes.focusPane("orig");
    }
  }

  const ST_TIP = {
    provisional: "listed from the source AST (not compiled yet); templates " +
                 "resolve to real symbols at build time",
  };
  const ownEdit = (t) => !(t && t.stale_reason) && !!window.KFreshness?.ownEdit(t && t.freshness);
  const stWord = (status, t) => (status !== "stale" ? status : ownEdit(t) ? "edited" : "outdated");

  /**
   * Builds the tooltip text describing a target's build freshness status.
   * @param {string} status Target status string.
   * @param {object} t Target record from `/api/project_entries`.
   * @param {boolean} click Whether clicking the chip triggers a build.
   * @returns {string}
   */
  function stTip(status, t, click) {
    const r8 = (x) => (x ? String(x).slice(0, 8) : "?");
    const rev = ENTRIES && ENTRIES.revision;
    // an edit that does not compile is never called stale, and a rebuild would only fail again
    if (status === "error")
      return ((t && t.freshness && t.freshness.reasons) || []).find((x) => x.code === "edit_does_not_compile")?.text || "";
    if (status === "stale" && t && t.stale_reason)
      return "Out of date: it was built for another GPU architecture. Rebuild before measuring.";
    if (status === "stale" && !ownEdit(t)) {
      const why = ((t && t.freshness && t.freshness.reasons) || []).map((x) => x.text).join(" ")
        .replace(/^[A-Z]/, (c) => c.toLowerCase());
      return "Out of date" + (why ? ": " + why : ".") + " Rebuild before measuring.";
    }
    if (status === "stale")
      return "Its source has edits since this build. Rebuild before measuring.";
    if (status === "built")
      return "artifact is current with the saved project.json (revision " + r8(rev) + ")";
    if (status === "unbuilt")
      return "not compiled yet — open/run/trace build automatically" + (click ? "\nclick: build now" : "");
    return ST_TIP[status] || "";
  }

  const entBase = (e) => {
    const F = typeof window !== "undefined" && window.FnNames;
    return e.qualified_name || (F ? F.label(e.symbol || "?") : (e.symbol || "?"));
  };

  /**
   * Computes display labels for entry rows, disambiguating duplicate names by symbol.
   * @param {Array<object>} rows Entry rows for one target.
   * @returns {Array<string>}
   */
  function entLabels(rows) {
    const F = typeof window !== "undefined" && window.FnNames;
    const base = rows.map(entBase);
    const dup = {};
    base.forEach((l) => { dup[l] = (dup[l] || 0) + 1; });
    return rows.map((e, i) => {
      if (dup[base[i]] <= 1 || !F) return base[i];
      const d = F.disambig(e.symbol || "");
      return d ? base[i] + " \u2039" + d + "\u203a" : base[i];
    });
  }

  function keyedOverride(tid, e) {
    const ents = (DOC && DOC.entries) || {};
    return ents[`${tid}::${e.symbol}`] || ents[`${tid}::${e.qualified_name}`];
  }

  function matches(e) {
    if (!FILTER) return true;
    const f = FILTER.toLowerCase();
    return (e.qualified_name || "").toLowerCase().includes(f)
        || (e.file || "").toLowerCase().includes(f)
        || (e.symbol || "").toLowerCase().includes(f);
  }

  /**
   * Formats one table row HTML for a project kernel entry.
   * @param {string} tid Target identifier.
   * @param {object} e Entry descriptor.
   * @param {object} t Target descriptor.
   * @param {string} lbl Precomputed display label.
   * @returns {string}
   */
  function entRow(tid, e, t, lbl) {
    const status = t.status;
    const st = e.provisional ? "prov" : status;
    const stTxt = e.provisional ? "provisional" : stWord(status, t);
    const loc = e.file ? `${e.file}:${e.line || "?"}` : "—";
    const label = esc(lbl || entBase(e));
    const tip = esc(e.demangled || e.qualified_name || "") + (e.symbol ? "\n" + esc(e.symbol) : "");
    const fid = e.fid || (tid + "::" + (e.symbol || e.qualified_name));
    const v = VERDICT[fid];
    const vChip = v ? `<button type="button" class="proj-st ${v.cls} proj-vchip" data-jump="${esc(v.act || "")}" title="${esc(v.title || "")}${v.act === "trace" ? "\nopen the CUDA trace" : v.act === "run" ? "\nopen the History pane on its runs view" : ""}">${esc(v.text)}</button>` : "";
    const ov = keyedOverride(tid, e) ? " ⚙" : "";
    return `<tr data-fid="${esc(fid)}" data-tid="${esc(tid)}"
                data-sym="${esc(e.symbol || "")}"
                data-qn="${esc(e.qualified_name || "")}"
                class="${fid === SELFID ? "proj-sel" : ""}">
      <td title="${tip}">${label}${ov}</td>
      <td class="proj-path" title="${esc(loc)}"><bdi>${esc(loc)}</bdi></td>
      <td>${st === "built" ? "" : `<span class="proj-st ${st}" title="${esc(e.provisional ? ST_TIP.provisional : stTip(status, t, false))}">${stTxt}</span>`} ${vChip}</td>
      <td><button type="button" class="proj-act" data-act="open" title="Open kernel; build if needed" data-tip="help">Open</button>
        ${cpuOnly() ? "" : `<button type="button" class="proj-act" data-act="run" title="Run on selected GPU; build if needed" data-tip="help">Run</button>
        <button type="button" class="proj-act" data-act="trace" title="Capture CUDA values; build if needed" data-tip="help">CUDA trace</button>`}</td>
    </tr>`;
  }

  function renderNoProject(el) {
    const none = !(PROJECTS || []).length;
    el.innerHTML = `<div class="proj-empty">` +
      (none
        // five or six words on the face, the rest in its tip
        ? `<p><b>No projects yet.</b></p>` +
          `<p class="proj-sub" title="New project makes one with a starter main.cu and one target. Add your CUDA ` +
          `source, then build it here.">New project starts one.</p>`
        : `<p><b>No project selected.</b></p>` +
          `<p class="proj-sub">Pick one above, or make a new one with New project.</p>`) + `</div>`;
    syncBusy();
  }

  /** Renders the project kernel table grouped by target and wires row/button actions. */
  function renderEntries() {
    if (typeof _h !== "undefined" && _h.state) sync(_h.state());
    const el = $("projList");
    if (!el) return;
    const putBack = holdFocus(el, listControl);
    const b = body();
    b.classList.toggle("proj-none", !PID && !(PROJECTS || []).length);
    if (b.classList.contains("proj-unpicked") !== !PID) {
      b.classList.toggle("proj-unpicked", !PID);
      _h.paintProjTabs();
    }
    if (!PID) { renderNoProject(el); return; }
    if (!ENTRIES) { el.innerHTML = `<div style="opacity:.6">${KElapsed.wait("loading " + esc(PID) + "…", READ_AT)}</div>`; return; }
    if (!ENTRIES.ok) {
      el.innerHTML = `<div style="opacity:.6">${esc((ENTRIES && ENTRIES.error) || "no project selected")}</div>`;
      return;
    }
    const parts = [];
    let total = 0, nameCh = 8, locCh = 8;
    for (const t of Object.values(ENTRIES.targets || {})) {
      const all = t.entries || [];
      entLabels(all).forEach((l, i) => { nameCh = Math.max(nameCh, String(l || entBase(all[i])).length + 2); });
      for (const e of all)
        locCh = Math.max(locCh, String(e.file || "").split("/").pop().length + String(e.line || "?").length + 7);
    }
    const namePct = Math.round(Math.min(60, Math.max(25, 100 * nameCh / (nameCh + locCh))));
    el.style.setProperty("--projNameW", namePct + "%");
    el.style.setProperty("--projLocW", (100 - namePct) + "%");
    for (const [tid, t] of Object.entries(ENTRIES.targets || {})) {
      const rows = (t.entries || []).filter(matches);
      total += (t.entries || []).length;
      if (!rows.length && FILTER) continue;
      parts.push(`<div class="proj-tgt">${esc(tid)}
        ${t.status === "built" || t.status === "error"
          ? `<span class="proj-st ${esc(t.status)}" title="${esc(stTip(t.status, t, false))}">${esc(stWord(t.status, t))}</span>`
          : `<button type="button" class="proj-st ${esc(t.status)} proj-vchip" data-stbuild="${esc(tid)}" title="${esc(stTip(t.status, t, true))}">${esc(stWord(t.status, t))}</button>`}
        ${t.status === "error" ? "" : `<button type="button" class="proj-act" data-tid="${esc(tid)}" data-act="build">${t.status === "stale" ? "rebuild" : "build"}</button>`}
        ${(t.orphaned || []).length ? `<span class="proj-st err" title="authored entry keys matching nothing: ${esc(t.orphaned.join(", "))}">orphaned ×${t.orphaned.length}</span>` : ""}
        <span style="opacity:.5">${rows.length}/${(t.entries || []).length} entries</span></div>`);
      const lbls = entLabels(rows);
      parts.push(`<table class="proj-ent"><tbody>${rows.map((e, i) => entRow(tid, e, t, lbls[i])).join("")}</tbody></table>`);
    }
    el.innerHTML = parts.join("") ||
      (FILTER
        ? `<div style="opacity:.7">no kernel matches <b>${esc(FILTER)}</b>` +
          (total ? ` — ${total} entr${total === 1 ? "y is" : "ies are"} hidden ` +
                   `<button type="button" class="proj-act" id="projClearFilter">clear filter</button>` : "") + `</div>`
        : `<div style="opacity:.6">no targets</div>`);
    const cf = $("projClearFilter");
    if (cf) cf.onclick = () => {
      _h.setFilter("");
      if ($("projFilter")) $("projFilter").value = "";
      renderEntries();
    };
    renderFlow();
    el.querySelectorAll("[data-stbuild]").forEach((c) => {
      c.onclick = () => onAction("build", c.dataset.stbuild, null);
    });
    el.querySelectorAll(".proj-act[data-act]").forEach((a) => {
      a.onclick = () => onAction(a.dataset.act,
        a.closest("[data-tid]") ? a.closest("[data-tid]").dataset.tid : a.dataset.tid,
        a.closest("tr"));
    });
    el.querySelectorAll("tr[data-fid] button.proj-vchip").forEach((c) => {
      c.onclick = () => {
        const tr = c.closest("tr");
        const ref = { dataset: { fid: tr.dataset.fid, tid: tr.dataset.tid,
                                 sym: tr.dataset.sym, qn: tr.dataset.qn } };
        _h.setSelfId(ref.dataset.fid);
        renderEntries();
        renderVisual();
        jumpVerdict(c.dataset.jump, ref);
      };
    });
    el.querySelectorAll("tr[data-fid]").forEach((tr) => {
      tr.addEventListener("click", (ev) => {
        if (ev.target.closest("button")) return;
        _h.setSelfId(tr.dataset.fid);
        renderEntries();
        renderVisual();
        if (!BUSY) openEntry(tr.dataset.tid, tr);
      });
      tr.tabIndex = 0;
      tr.addEventListener("keydown", (ev) => {
        if (ev.target !== tr || (ev.key !== "Enter" && ev.key !== " ")) return;
        ev.preventDefault();
        tr.click();
      });
    });
    syncBusy();
    putBack();
  }

  /**
   * Navigates to the History runs view or Execution waveform tab for a verdict badge click.
   * @param {string} act Verdict action ("run" or "trace").
   * @param {object} tr Row reference object carrying `dataset`.
   * @returns {Promise<void>}
   */
  async function jumpVerdict(act, tr) {
    if (!window.Panes) return;
    if (act === "run") {
      Panes.setPaneVisible("history", true);
      if (window.HistoryPane) HistoryPane.setView("runs");
      Panes.focusPane("history");
    } else if (act === "trace") {
      const opened = await openEntry(tr.dataset.tid, tr);
      if (opened) {
        Panes.setPaneVisible("output", true);
        if (window.AppLive && AppLive.refreshTraces) await AppLive.refreshTraces();
        if (window.OutputPane) OutputPane.selectTab("waveform");
        Panes.focusPane("output");
      }
    }
  }

  function selRow() {
    if (!SELFID || !ENTRIES || !ENTRIES.ok) return null;
    for (const [tid, t] of Object.entries(ENTRIES.targets || {}))
      for (const e of (t.entries || [])) {
        const fid = e.fid || `${tid}::${e.symbol || e.qualified_name}`;
        if (fid === SELFID) return { tid, e };
      }
    return null;
  }

  /** Renders the visual editor for shared project dimensions and target main files. */
  function renderVisual() {
    if (typeof _h !== "undefined" && _h.state) sync(_h.state());
    const el = $("projVis");
    if (!el) return;
    const putBack = holdFocus(el, editorControl);
    if (!DOC) {
      el.innerHTML = `<h4>visual editor</h4><div style="opacity:.6">no project selected</div>`;
      putBack();
      return;
    }
    // Each handler edits only the document it was drawn for: a load or a project switch can replace DOC while a
    // focused box is still on screen, and its change must not land in another document, whose dims and
    // target order may differ. A change made while the same project reloads is dropped, and the redraw shows it.
    const drawn = DOC;
    const dims = DOC.dims || {};
    const dimRows = Object.entries(dims).map(([k, v]) =>
      `<tr><td><input class="pd-name" data-dim="${esc(k)}" value="${esc(k)}" aria-label="dim name"></td>
       <td><input data-dimval="${esc(k)}" value="${esc(String(v))}" aria-label="value of dim ${esc(k)}"></td>
       <td><button type="button" class="proj-x" data-deldim="${esc(k)}" aria-label="Remove dim ${esc(k)}" title="Remove dim ${esc(k)}" data-tip="help">✕</button></td></tr>`).join("");
    const files = Object.keys(DOC.files || {});
    const tgtRows = (DOC.targets || []).map((t, i) => {
      const lost = t.main && !files.includes(t.main) ? `⚠ ${t.main} (deleted — pick a file or the save refuses)` : "";
      return `<span class="proj-tid" title="${esc(t.id || "?")}">${esc(t.id || "?")}</span>
        <span class="proj-tarrow" aria-hidden="true">←</span>
        <label class="proj-tmain${lost ? " proj-lost" : ""}" title="${esc(lost || t.main || "")}">
          <span class="proj-path"><bdi>${esc(lost ? `⚠ ${t.main} (deleted)` : t.main || "")}</bdi></span>
          <select data-tgtmain="${i}" aria-label="main file of target ${esc(t.id || "?")}">${(lost
            ? `<option value="" selected disabled>${esc(lost)}</option>` : "") + files.map((f) =>
            `<option value="${esc(f)}"${t.main === f ? " selected" : ""}>${esc(f)}</option>`).join("")}
          </select></label>`;
    }).join("");
    el.innerHTML = `<div class="proj-lrow">
        <button type="button" class="proj-act" id="projNvGo" style="margin-left:0"
          title="NVCC flags, fast math and register limits" data-tip="help">Compiler →</button>
        <button type="button" class="proj-act" id="projLaunchGo"
          title="Launch dimensions, inputs and checks" data-tip="help">Plan →</button></div>
      <h4>Shared dimensions</h4>
      <table class="proj-dims" data-not-setting="part of the project file"><tbody>${dimRows}</tbody></table>
      <button type="button" class="proj-act" id="projAddDim" style="margin-left:0">+ add dim</button>
      <h4>Targets · main file</h4>
      <div class="proj-tgts" data-not-setting="part of the project file">${tgtRows}</div>`;
    const nvGo = $("projNvGo");
    if (nvGo) nvGo.onclick = () => {
      if (window.CompilePane && CompilePane.open) CompilePane.open();
      else out("the compiler tab is unavailable on this page", true);
    };
    const lGo = $("projLaunchGo");
    if (lGo) lGo.onclick = () => {
      if (window.OutputPane && OutputPane.selectTab) {
        if (window.Panes) Panes.setPaneVisible("output", true);
        OutputPane.selectTab("launch");
      } else out("the Plan tab is unavailable on this page", true);
    };
    el.querySelectorAll("[data-dimval]").forEach((inp) => {
      inp.onchange = () => {
        if (DOC !== drawn) return;
        const k = inp.dataset.dimval, raw = inp.value.trim(), n = Number(raw);
        DOC.dims = DOC.dims || {};
        DOC.dims[k] = (raw !== "" && Number.isInteger(n)) ? n : raw;
        inp.value = String(DOC.dims[k]);
        pushDoc(`dims.${k} = ${inp.value}`, true);
      };
    });
    el.querySelectorAll("[data-dim]").forEach((inp) => {
      inp.onchange = () => {
        if (DOC !== drawn) return;
        const oldK = inp.dataset.dim, newK = inp.value.trim();
        if (!newK || newK === oldK || Object.hasOwn(DOC.dims || {}, newK)) {
          if (newK && newK !== oldK) out(`A dim named ${newK} already exists, so ${oldK} keeps its name.`, true);
          inp.value = oldK;
          return;
        }
        DOC.dims = Object.fromEntries(Object.entries(DOC.dims).map(([k, v]) => [k === oldK ? newK : k, v]));
        const row = inp.closest("tr"), val = row.querySelector("[data-dimval]"), x = row.querySelector("[data-deldim]");
        inp.value = inp.dataset.dim = val.dataset.dimval = x.dataset.deldim = newK;
        val.setAttribute("aria-label", `value of dim ${newK}`);
        x.title = `Remove dim ${newK}`;
        x.setAttribute("aria-label", x.title);
        pushDoc(`dim ${oldK} → ${newK}`, true);
      };
    });
    el.querySelectorAll("[data-deldim]").forEach((x) => {
      x.onclick = () => {
        if (DOC !== drawn) return;
        delete DOC.dims[x.dataset.deldim];
        pushDoc(`removed dim ${x.dataset.deldim}`);
      };
    });
    const add = $("projAddDim");
    if (add) add.onclick = () => {
      if (DOC !== drawn) return;
      DOC.dims = DOC.dims || {};
      let k = "new_dim", n = 1;
      while (k in DOC.dims) k = `new_dim${n++}`;
      DOC.dims[k] = 1;
      pushDoc(`added dim ${k}`);
    };
    el.querySelectorAll("[data-tgtmain]").forEach((sel) => {
      sel.onchange = () => {
        if (DOC !== drawn) return;
        const t = (DOC.targets || [])[+sel.dataset.tgtmain];
        if (t) { t.main = sel.value; pushDoc(`target ${t.id} ← ${t.main}`); }
      };
    });
    syncBusy();
    putBack();
  }

  function invalidatePatches(tid) {
    for (const k of Object.keys(FLOW))
      if (k.startsWith(tid + "::") && FLOW[k]) delete FLOW[k].patch;
  }

  /**
   * Migrates verdict, flow, and selection state from a provisional entry id to its built symbol id.
   * @param {string} tid Target identifier.
   * @param {string} qn Qualified kernel name.
   * @param {?string} oldFid Previous provisional fid.
   * @returns {object|number} Matched entry object, or match count (0 or >=2) when ambiguous.
   */
  function migrateFid(tid, qn, oldFid) {
    if (!ENTRIES || !ENTRIES.ok || !qn) return 0;
    const t = (ENTRIES.targets || {})[tid] || {};
    const m = (t.entries || []).filter((e) => e.qualified_name === qn && e.symbol);
    if (m.length !== 1) return m.length;
    const nf = m[0].fid || `${tid}::${m[0].symbol}`;
    if (oldFid && nf !== oldFid) {
      if (VERDICT[oldFid]) { VERDICT[nf] = VERDICT[oldFid]; delete VERDICT[oldFid]; }
      if (FLOW[oldFid]) {
        FLOW[nf] = Object.assign({}, FLOW[nf], FLOW[oldFid]);
        delete FLOW[oldFid];
      }
      if (SELFID === oldFid) _h.setSelfId(nf);
    }
    return m[0];
  }

  window.ProjectEntries = {
    bind, sync, renderFiles, openManage, openDocFile, ST_TIP, stTip, ownEdit, stWord,
    entBase, entLabels, entRow, keyedOverride, matches, renderNoProject, holdFocus,
    listControl, renderEntries, jumpVerdict, selRow, editorControl, renderVisual,
    invalidatePatches, migrateFid,
  };
})();
