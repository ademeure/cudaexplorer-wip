"use strict";
// window.ProjectDialog: one manager for a project's files (add, rename, remove; removing a target's main is refused,
// naming the targets) and targets (add, clone with its per-entry overrides, remove: the built artifact stays in the
// catalog). Every action is one project_load/project_save cycle guarded by expect_updated_ns; a save fires
// kscope:project-built, which every surface already follows. It never edits file contents.
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // The frame, close button, buttons and fields are the New kernel dialog's (catalog.css .kc-dlg, .kc-btn,
  // .kc-input), so this dialog wears the page's theme tokens in light and dark like the others. Only the
  // file and target tables and the add rows' layout are its own.
  Panes.injectCss("pjd-css", `
    /* a little wider than New kernel for the tables; at 700 px and below catalog.css makes it full-width and square */
    @media not all and (max-width: 700px) { dialog.pjd { width: min(560px, calc(100vw - 32px)); } }
    .pjd-head h2 { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; overflow-wrap: normal; }
    .pjd-body { gap: 6px; }
    .pjd-body h3 { margin: 6px 0 0;
                   font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
                   font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
    .pjd-table { width: 100%; border-collapse: collapse; }
    .pjd-table td { padding: 2px 6px 2px 0; white-space: nowrap;
                    overflow: hidden; text-overflow: ellipsis;
                    max-width: 220px; }
    .pjd-table tr:hover { background: color-mix(in srgb, var(--accent) 8%, transparent); }
    .pjd-dim { color: var(--muted); }
    .pjd-act { cursor: pointer; text-decoration: underline dotted;
               background: none; border: 0; color: var(--fg); font: inherit;
               padding: 3px 4px; margin-left: 4px; }
    .pjd-act:hover { color: var(--accent); }
    /* inside the button: the cell clips anything outside it, which cut the ring to two side bars */
    .pjd-act:focus-visible { outline-offset: -2px; }
    .pjd-act.pjd-danger:hover { color: var(--bad); }
    .pjd-act:disabled { opacity: .45; cursor: default; }
    .pjd-st { font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
              border-radius: 3px; padding: 0 4px; margin-left: 6px;
              border: 1px solid var(--border); color: var(--muted); }
    .pjd-st.built { color: var(--ok); } .pjd-st.stale { color: var(--warn); }
    .pjd-addrow { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
    /* a row of fields and a button: the field takes the room, and both stand the button's 28 px */
    .pjd-addrow .kc-input { flex: 1 1 10em; width: auto; min-width: 0; height: 28px; }
    .pjd-addrow select.kc-input { flex: 0 1 auto; padding-right: 4px; text-overflow: ellipsis; }
    .pjd-content.kc-input { height: auto; min-height: 56px; resize: vertical; white-space: pre;
                            padding: 6px 11px; line-height: 1.4; }
    .pjd-note { white-space: pre-wrap; color: var(--muted);
                font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
    .pjd-note:empty { display: none; }
    .pjd-note.pjd-bad { color: var(--bad); }
  `);

  let dlg = null, opener = null;
  let PID = null;          // the project this dialog manages
  let DOC = null;          // its loaded document (render source only)
  let ENT = null;          // /api/project_entries payload (status, artifacts)
  let BUSY = false, operationStartedAt = 0;
  const OPENS = Panes.latest();   // the latest open wins: a reopen drops (and aborts) the loads of the one before

  const api = (op, req, signal) => Panes.op(op, req, { cache: "no-store", signal });

  function note(text, bad) {
    const n = dlg && dlg.querySelector("#pjdNote");
    if (!n) return;
    KElapsed.show(n, esc(text || ""), BUSY, operationStartedAt);
    n.className = "pjd-note" + (bad ? " pjd-bad" : "");

  }

  function syncBusy() {
    if (!dlg) return;
    dlg.setAttribute("aria-busy", String(BUSY));
    const n = $("pjdNote"); if (n) KElapsed.show(n, n.querySelector(".ks-wait-label")?.innerHTML || n.innerHTML, BUSY);
    dlg.querySelectorAll("button:not(#pjdClose)").forEach(b => { b.disabled = BUSY; });
  }

  function ensure() {
    if (dlg) return dlg;
    dlg = document.createElement("dialog");
    dlg.className = "kc-dlg pjd"; dlg.id = "pjDialog";
    dlg.setAttribute("aria-labelledby", "pjdTitle");
    dlg.innerHTML = `<div class="kc-frame pjd-frame">
      <div class="kc-head pjd-head">
        <h2 id="pjdTitle">Files &amp; targets — <span id="pjdPid"></span></h2>
        <button type="button" class="kc-x pjd-x" id="pjdClose"
                title="Close (Esc)" data-tip="help" aria-label="Close files and targets">✕</button>
      </div>
      <div class="kc-body pjd-body">
        <h3>files</h3>
        <table class="pjd-table"><tbody id="pjdFiles"></tbody></table>
        <div class="pjd-addrow">
          <input id="pjdFName" class="kc-input" placeholder="new-file.cuh" spellcheck="false"
                 aria-label="new file path">
          <button type="button" class="kc-btn" id="pjdFAdd" title="The new file appears as a source tab" data-tip="help">add file</button>
        </div>
        <textarea id="pjdFContent" class="kc-input pjd-content" spellcheck="false"
          aria-label="Initial content for the new file"
          placeholder="Initial content (optional)"></textarea>
        <h3>targets</h3>
        <table class="pjd-table"><tbody id="pjdTargets"></tbody></table>
        <div class="pjd-addrow">
          <input id="pjdTId" class="kc-input" placeholder="new target id" spellcheck="false"
                 aria-label="new target id">
          <span class="pjd-dim">Main file</span>
          <select id="pjdTMain" class="kc-input" aria-label="main file of the new target"></select>
          <button type="button" class="kc-btn" id="pjdTAdd" title="Compile the selected file; flags in Execution → Compiler" data-tip="help">add target</button>
        </div>
        <div class="pjd-note" id="pjdNote" role="status"></div>
      </div>
    </div>`;
    document.body.appendChild(dlg);
    dlg.querySelector("#pjdClose").onclick = close;
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
    dlg.addEventListener("close", () => {
      // A save repaints the pane behind the dialog, which can replace the button that opened it.
      const back = opener && !opener.isConnected && opener.id ? $(opener.id) : opener;
      if (back && back.focus) {
        try { window.ProjectPane?.focusWhenFree ? ProjectPane.focusWhenFree(back) : back.focus(); } catch (e) { /* gone */ }
      }
    });
    dlg.querySelector("#pjdFAdd").onclick = () => {
      const rel = dlg.querySelector("#pjdFName").value.trim();
      const content = dlg.querySelector("#pjdFContent").value;
      const opened = OPENS.now();
      if (!rel) { note("type a file name first (e.g. util.cuh)", true); return; }
      if (badName(rel)) return;
      mutate(`added file ${rel}`, (doc) => {
        if (doc.files[rel]) return `file ${rel} already exists`;
        doc.files[rel] = { content: content || "" };
        return null;
      }).then((ok) => {
        if (ok && opened.live() && dlg.querySelector("#pjdFName").value.trim() === rel &&
            dlg.querySelector("#pjdFContent").value === content) {
          dlg.querySelector("#pjdFName").value = "";
          dlg.querySelector("#pjdFContent").value = "";
        }
      });
    };
    dlg.querySelector("#pjdTAdd").onclick = () => {
      const tid = dlg.querySelector("#pjdTId").value.trim();
      const main = dlg.querySelector("#pjdTMain").value;
      const opened = OPENS.now();
      if (!tid) { note("type a target id first", true); return; }
      mutate(`added target ${tid} ← ${main}`, (doc) => {
        if ((doc.targets || []).some((t) => t.id === tid))
          return `target ${tid} already exists`;
        if (!doc.files[main]) return `${main} is not a project file any more`;
        doc.targets.push({ id: tid, main });
        return null;
      }).then((ok) => {
        if (ok && opened.live() && dlg.querySelector("#pjdTId").value.trim() === tid)
          dlg.querySelector("#pjdTId").value = "";
      });
    };
    return dlg;
  }

  // The files a pair's go add made (extra.agent_files, pairloop.js addFiles) follow a rename (`to`), or go with a removal.
  function retag(doc, rel, to) {
    const tag = doc.extra && doc.extra.agent_files;
    if (Array.isArray(tag) && tag.includes(rel))
      doc.extra.agent_files = tag.filter((f) => f !== rel).concat(to ? [to] : []).sort();
  }

  // Scrub every file-list reference to rel, so the strict save cannot refuse a dangling name.
  function scrubFileRefs(doc, rel) {
    (doc.targets || []).forEach((t) => {
      ["split", "lineinfo"].forEach((k) => {
        const d = t[k];
        if (d && Array.isArray(d.files)) {
          d.files = d.files.filter((f) => f !== rel);
          if (!d.files.length) delete d.files;
          if (!Object.keys(d).length) delete t[k];
        }
      });
    });
  }

  function render() {
    if (!dlg) return;
    dlg.querySelector("#pjdPid").textContent = PID || "?";
    const files = (DOC && DOC.files) || {};
    const targets = (DOC && DOC.targets) || [];
    const ents = (ENT && ENT.ok && ENT.targets) || {};
    // Null prototype: file names are user-typed keys (__proto__ is data).
    const mains = Object.create(null);
    targets.forEach((t) => {
      if (t && t.main) (mains[t.main] = mains[t.main] || []).push(t.id);
    });
    const fb = dlg.querySelector("#pjdFiles");
    fb.innerHTML = Object.keys(files).map((n) => {
      const used = mains[n] || [];
      const sz = String((files[n] || {}).content || "").length;
      return `<tr data-file="${esc(n)}">
        <td class="pjd-name" title="${esc(n)}">${esc(n)}</td>
        <td class="pjd-dim">${sz} chars</td>
        <td class="pjd-dim">${used.length
          ? "main of " + esc(used.join(", ")) : ""}</td>
        <td><button type="button" class="pjd-act" data-ren="${esc(n)}" aria-label="Rename ${esc(n)}">rename</button>
          <button type="button" class="pjd-act pjd-danger" data-delf="${esc(n)}" aria-label="Remove ${esc(n)}"${used.length
              ? ` title="refused: ${esc(n)} is the main of target ${esc(used.join(", "))} — repoint or remove that target first"`
              : ""}>remove</button></td>
      </tr>`;
    }).join("");
    const tb = dlg.querySelector("#pjdTargets");
    tb.innerHTML = targets.map((t) => {
      const st = (ents[t.id] || {}).status || "unbuilt";
      return `<tr data-tid="${esc(t.id)}">
        <td class="pjd-name">${esc(t.id)}</td>
        <td class="pjd-dim">← ${esc(t.main || "?")}</td>
        <td><span class="pjd-st ${esc(st)}">${esc(st)}</span></td>
        <td><button type="button" class="pjd-act" data-clone="${esc(t.id)}" aria-label="Clone target ${esc(t.id)}"
              title="Copy target settings under a new id" data-tip="help">clone</button>
          <button type="button" class="pjd-act pjd-danger" data-delt="${esc(t.id)}" aria-label="Remove target ${esc(t.id)}"
            title="Remove target; keep built artifacts" data-tip="help">remove</button></td>
      </tr>`;
    }).join("");
    const sel = dlg.querySelector("#pjdTMain");
    const keep = sel.value;
    sel.innerHTML = Object.keys(files).map((f) =>
      `<option value="${esc(f)}">${esc(f)}</option>`).join("");
    if (keep && files[keep]) sel.value = keep;
    // wire the row actions
    fb.querySelectorAll("[data-ren]").forEach((a) => {
      a.onclick = () => renameFile(a.dataset.ren);
    });
    fb.querySelectorAll("[data-delf]").forEach((a) => {
      a.onclick = () => removeFile(a.dataset.delf);
    });
    tb.querySelectorAll("[data-clone]").forEach((a) => {
      a.onclick = () => cloneTarget(a.dataset.clone);
    });
    tb.querySelectorAll("[data-delt]").forEach((a) => {
      a.onclick = () => removeTarget(a.dataset.delt);
    });
    syncBusy();
  }

  async function reload() {
    const pid = PID, opened = OPENS.now();
    const [d, e] = await Promise.all([
      api("project_load", { id: pid }, opened.signal),
      api("project_entries", { id: pid }, opened.signal),
    ]);
    if (pid !== PID || !opened.live() || !dlg || !dlg.open) return;
    if (!d.ok || !d.project) {
      note("could not load project " + pid + ": " + (d.error || ""), true);
      return;
    }
    DOC = d.project;
    ENT = e;
    render();
  }

  // A save disables the dialog's buttons and repaints its rows, which drops the focus to the page body. It goes back to
  // the same control, or rests on its list when its row is gone.
  function focusPlace() {
    const c = dlg.contains(document.activeElement) ? document.activeElement : null;
    if (!c) return null;
    const key = ["ren", "delf", "clone", "delt"].find((k) => c.dataset[k] !== undefined);
    return { at: key ? `[data-${key}="${CSS.escape(c.dataset[key])}"]` : c.id && `#${c.id}`,
             list: key === "clone" || key === "delt" ? "#pjdTargets" : "#pjdFiles" };
  }
  function focusBack(place) {
    const a = document.activeElement;
    if (!place || !dlg || !dlg.open || (a && a !== document.body && a !== dlg)) return;
    const again = place.at && dlg.querySelector(place.at);
    again?.focus({ preventScroll: true });
    if (document.activeElement !== again) KFocus.rest(dlg.querySelector(place.list));
  }

  // fn(doc) mutates in place and returns a refusal or null. Resolves true when the save landed.
  async function mutate(desc, fn) {
    if (BUSY) { note("one change at a time — still saving", true); return false; }
    // Pinned, never re-read after an await: reopening on another project mid-save must not retarget the doc.
    const pid = PID, opened = OPENS.now();
    if (!pid) return false;
    const place = focusPlace();
    operationStartedAt = performance.now(); BUSY = true;
    syncBusy();
    note("saving…");
    try {
      const fresh = await api("project_load", { id: pid });
      if (!fresh.ok || !fresh.project) {
        if (PID === pid)
          note("could not load project " + pid + ": " + (fresh.error || ""), true);
        return false;
      }
      const doc = fresh.project;
      const ns = (typeof doc.updated_ns === "number") ? doc.updated_ns : null;
      const refuse = fn(doc);
      if (refuse) {
        if (PID === pid) { note(refuse, true); await reload(); }
        return false;
      }
      const req = { id: pid, project: doc };
      if (ns != null) req.expect_updated_ns = ns;
      const r = await api("project_save", req);
      if (!r.ok) {
        if (PID === pid) {
          note("refused: " + (r.error || "") +
            (r.stage === "conflict"
              ? "\n(the document moved while this dialog was open — it re-reads now; retry)"
              : ""), true);
          await reload();
        }
        return false;
      }
      // Dispatched with the saved project's id, always.
      try {
        document.dispatchEvent(new CustomEvent("kscope:project-built",
          { detail: { project: pid } }));
      } catch (e) { /* a listener threw; not this dialog's business */ }
      if (PID === pid) {
        await reload();
        if (PID === pid && opened.live()) note(desc + " — saved");
      }
      return true;
    } finally {
      BUSY = false;
      syncBusy();
      focusBack(place);
    }
  }

  // __proto__ is a prototype accessor on the doc's plain objects: as a key it would corrupt the map.
  function badName(rel) {
    if (rel !== "__proto__") return false;
    note("refused: '__proto__' cannot be used as a file name here", true);
    return true;
  }

  function renameFile(rel) {
    const to = (window.prompt(`rename ${rel} to`, rel) || "").trim();
    if (!to || to === rel) return;
    if (badName(to)) return;
    mutate(`renamed ${rel} → ${to}`, (doc) => {
      if (!doc.files[rel]) return `${rel} is not in the project any more`;
      if (doc.files[to]) return `file ${to} already exists`;
      doc.files[to] = doc.files[rel];
      delete doc.files[rel];
      retag(doc, rel, to);
      (doc.targets || []).forEach((t) => {
        if (t.main === rel) t.main = to;
        ["split", "lineinfo"].forEach((k) => {
          if (t[k] && Array.isArray(t[k].files))
            t[k].files = t[k].files.map((f) => (f === rel ? to : f));
        });
      });
      return null;
    });
  }

  function removeFile(rel) {
    // Refuse before the confirm, naming the targets; mutate re-checks against the stored doc.
    const used = ((DOC && DOC.targets) || [])
      .filter((t) => t.main === rel).map((t) => t.id);
    if (used.length) {
      note(`refused: ${rel} is the main file of target ` +
        `${used.join(", ")} — point ${used.length === 1 ? "it" : "them"} ` +
        "at another file (Project pane) or remove the target first", true);
      return;
    }
    if (Object.keys((DOC && DOC.files) || {}).length <= 1) {
      note("refused: a project needs at least one file", true);
      return;
    }
    if (!window.confirm(`remove ${rel} from the project?\nIts content is ` +
        "deleted from the project document.")) return;
    mutate(`removed file ${rel}`, (doc) => {
      if (!doc.files[rel]) return `${rel} is not in the project any more`;
      const u2 = (doc.targets || []).filter((t) => t.main === rel)
        .map((t) => t.id);
      if (u2.length)
        return `refused: ${rel} is now the main of target ${u2.join(", ")}`;
      if (Object.keys(doc.files).length <= 1)
        return "refused: a project needs at least one file";
      delete doc.files[rel];
      scrubFileRefs(doc, rel);
      retag(doc, rel, null);
      return null;
    });
  }

  function cloneTarget(tid) {
    const nid = (window.prompt(`clone target ${tid} as`, tid + "_copy") || "")
      .trim();
    if (!nid || nid === tid) return;
    mutate(`cloned target ${tid} → ${nid}`, (doc) => {
      const src = (doc.targets || []).find((t) => t.id === tid);
      if (!src) return `target ${tid} is not in the project any more`;
      if (doc.targets.some((t) => t.id === nid))
        return `target ${nid} already exists`;
      const copy = JSON.parse(JSON.stringify(src));
      copy.id = nid;
      doc.targets.push(copy);
      // per-entry overrides ride the clone: `tid::kernel` keys copy
      const ents = doc.entries || {};
      Object.keys(ents).forEach((k) => {
        if (k.indexOf(tid + "::") === 0) {
          const nk = nid + "::" + k.slice(tid.length + 2);
          if (!(nk in ents))
            ents[nk] = JSON.parse(JSON.stringify(ents[k]));
        }
      });
      return null;
    });
  }

  function removeTarget(tid) {
    if (((DOC && DOC.targets) || []).length <= 1) {
      note("refused: a project needs at least one target", true);
      return;
    }
    const art = (((ENT && ENT.targets) || {})[tid] || {}).artifact || null;
    if (!window.confirm(`remove target ${tid}?` + (art
        ? `\nIts built artifact ${art} stays in the catalog — it just ` +
          "stops rebuilding from this project."
        : "\nIt has no built artifact yet."))) return;
    mutate(`removed target ${tid}`, (doc) => {
      const i = (doc.targets || []).findIndex((t) => t.id === tid);
      if (i < 0) return `target ${tid} is not in the project any more`;
      if (doc.targets.length <= 1)
        return "refused: a project needs at least one target";
      doc.targets.splice(i, 1);
      // Orphaned keys otherwise.
      const ents = doc.entries || {};
      Object.keys(ents).forEach((k) => {
        if (k.indexOf(tid + "::") === 0) delete ents[k];
      });
      return null;
    });
  }

  function open(opts) {
    const pid = opts && opts.pid;
    if (!pid || String(pid).toLowerCase() === "scratch") return false;
    ensure();
    PID = String(pid);
    OPENS.cancel(); operationStartedAt = performance.now();
    DOC = null; ENT = null;
    opener = document.activeElement;
    dlg.querySelector("#pjdPid").textContent = PID;
    dlg.querySelector("#pjdFiles").innerHTML =
      `<tr><td class="pjd-dim">${KElapsed.wait("loading…", operationStartedAt)}</td></tr>`;
    dlg.querySelector("#pjdTargets").innerHTML = "";
    note("");
    if (!dlg.open) dlg.showModal();
    reload();
    return true;
  }
  function close() { if (dlg && dlg.open) dlg.close(); }

  window.ProjectDialog = { open, close,
    isOpen: () => !!(dlg && dlg.open),
    isBusy: () => BUSY };
})();
