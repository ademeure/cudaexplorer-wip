"use strict";
// window.KCatalog: the catalog's actions and dialogs (docs/CATALOG.md): the New kernel gallery, archive, category, and
// a fail-closed delete (the kernel on screen refuses; everything else is the serve's dry-run plan, confirmed by name).
// The pure half exports through CJS for node tests; the serve's NEW_NAME_RE (serve/catalog_ops.py) is the authority
// and a test pins the two together.

(function () {
  const NEW_NAME_RE = /^[A-Za-z0-9](?:[A-Za-z0-9_-]{0,62}[A-Za-z0-9])?$/;

  function nameError(name, taken) {
    const n = String(name == null ? "" : name);
    if (!n) return "type a name";
    if (!NEW_NAME_RE.test(n))
      return n.length > 64 ? "64 characters at most"
        : "letters, digits, - and _ only, starting and ending with a " +
          "letter or digit";
    if (n.indexOf("__") >= 0)
      return "'__' is reserved for names CUDA Explorer derives (references, variants)";
    if (/index$/i.test(n)) return "a name ending in 'index' is reserved";
    if (taken && taken.has(n)) return "taken — pick another name";
    return null;
  }

  const isStamp = (v) => typeof v === "string" && /^[0-9a-f]{64}$/.test(v);

  function suggestName(base, taken) {
    const t = taken || new Set();
    let b = String(base || "kernel").replace(/[^A-Za-z0-9_-]+/g, "_")
      .replace(/_{2,}/g, "_").replace(/^[^A-Za-z0-9]+/, "")
      .replace(/[^A-Za-z0-9]+$/, "").replace(/index$/i, "idx")
      .slice(0, 56) || "kernel";
    if (!nameError(b, t)) return b;
    for (let i = 2; i < 10000; i++) {
      const c = b + "_" + i;
      if (!nameError(c, t)) return c;
    }
    return "kernel_" + Date.now().toString(36);
  }

  function planLines(plan, cap) {
    const p = plan || {};
    // the kernel's reference goes with it (serve/artifact_ops.py:_with_twin), so its files are listed too
    const files = planFiles(p).concat(p.twin ? planFiles(p.twin) : []);
    const n = cap || 12;
    const shown = files.slice(0, n);
    if (files.length > n) shown.push( `${/* not a wait: truncated text or a range. */ "…"}and ${files.length - n} more files`);
    return shown;
  }
  function planFiles(p) {
    const files = [];
    if (p.artifact) files.push("data/" + p.artifact);
    if (p.workdir)
      files.push("work/" + p.workdir + " (cubins, run outputs, patches)");
    (p.trace_files || []).forEach(f => files.push("data/" + f));
    (p.sass_trace_files || []).forEach(f => files.push("data/" + f));
    (p.h5_exports || []).forEach(f => files.push("data/h5/" + f));
    (p.version_files || []).forEach(f => files.push("data/" + f));
    // comparisons of a version that goes, whichever kernel is on their other side
    (p.comparison_files || []).forEach(f => files.push("data/" + f));
    if (p.supersede_marker) files.push("work/" + p.supersede_marker);
    return files;
  }

  // kernel_delete's plan counts in words, zero counts left out: "4 versions, 12 runs, 3 captures and history".
  const COUNT_WORDS = [["versions", "version"], ["runs", "run"], ["failed_runs", "failed run"],
    ["captures", "capture"], ["comparisons", "comparison"], ["drafts", "draft"]];
  function countsPhrase(counts, skip) {
    const c = counts || {}, no = new Set(skip || []), parts = [];
    COUNT_WORDS.forEach(([k, one]) => {
      const n = Number(c[k]) || 0;
      if (!no.has(k) && n > 0) parts.push(n + " " + one + (n === 1 ? "" : "s"));
    });
    if (!no.has("history_events") && Number(c.history_events) > 0) parts.push("history");
    return parts.length < 2 ? parts.join("")
      : parts.slice(0, -1).join(", ") + " and " + parts[parts.length - 1];
  }

  // How the picker names a member of a kernel's family: its reference twin is its "ref variant".
  function memberLabel(member, name) {
    return member === KSubject.twinName(name) ? "ref variant" : member;
  }

  // The confirm for a kernel_delete dry run: what goes of the kernel, and the
  // other kernels that go with it (its reference twin, agents' copies), each with what goes of it. o.name is the
  // kernel's name; o.archive offers "Archive instead".
  function deleteDialog(what, dry, o) {
    const plan = (dry && dry.plan) || {}, name = (o && o.name) || what;
    const notes = (Array.isArray(plan.notes) ? plan.notes : []).filter(Boolean);
    const others = (Array.isArray(plan.family) ? plan.family : []).filter(n => n && n !== name);
    // the serve's plan counts each member of the family on its own (kernel_delete.py:_plan_reply)
    const members = plan.members && typeof plan.members === "object" ? plan.members : {};
    const p = countsPhrase(members[name]);
    return { title: "Delete kernel “" + what + "”?",
             msg: (p ? "Deletes its " + p + "." : "Deletes it.") + (others.length ? " These go with it:" : ""),
             items: others.map(n => {
               const label = memberLabel(n, name), q = countsPhrase(members[n]);
               return (label === n ? n : label + " (" + n + ")") + (q ? ": " + q : "");
             }),
             note: "This cannot be undone. " + (notes.length ? notes.join(" ") : "Share links made earlier are not deleted."),
             ok: "Delete kernel", danger: true, alt: o && o.archive ? "Archive instead" : null };
  }

  function suggestBase(id, copy) {
    if (id === "copy")
      return String((copy && (copy.suggest || copy.name)) || "kernel") + "_copy";
    if (!id || id === "empty") return "new_kernel";
    return String(id);
  }

  function archNum(arch) {
    const m = /^sm_(\d+)/i.exec(String(arch || ""));
    return m ? Number(m[1]) : 0;
  }

  // Why a template card cannot create here, or null. The serve re-checks and refuses by name; this only keeps a card
  // that must fail from looking like it will work.
  function startBlocked(t, ctx) {
    if (!t) return null;
    const c = ctx || {};
    const needs = Array.isArray(t.needs) ? t.needs : [];
    const eng = engineWhy(t, c);
    if (eng) return eng;
    if (Array.isArray(t.arches) && c.arch && !t.arches.includes(c.arch))
      return `builds for ${t.arches.join(" and ")} only; this build targets ${c.arch}`;
    // An inline-SASS template's floor is its example's, not the engine's (inline SASS works from sm_80).
    if (archGap(t, c))
      return (needs.indexOf("inline_sass") >= 0
        ? "this example's SASS is written for" : "needs") +
        ` sm_${Number(t.min_sm)} or newer; this build targets ` + c.arch;
    return null;
  }

  function engineWhy(t, ctx) {
    const cap = (ctx || {}).inlineSass;
    const needs = t && Array.isArray(t.needs) ? t.needs : [];
    if (ctx?.cudaOnly && (t?.short || needs.includes("inline_sass"))) return ctx.cudaOnly;
    return needs.indexOf("inline_sass") >= 0 && cap && cap.available === false
      ? "this server cannot patch inline SASS" + (cap.why ? ": " + cap.why : "")
      : null;
  }

  // 0 also for an unknown arch: the serve decides. Only an arch shortfall: a GPU switch cannot fix a missing engine.
  function archGap(t, ctx) {
    if (!t || engineWhy(t, ctx)) return 0;       // a switch cannot fix that
    const want = Number(t.min_sm) || 0, have = archNum((ctx || {}).arch);
    return want && have && have < want ? want : 0;
  }

  function gapNote(t) {
    const want = Number(t && t.min_sm) || 0;
    if ((t.needs || []).indexOf("inline_sass") >= 0)
      return "This example's SASS is written for " +
        (want >= 100 ? `Blackwell (sm_${want}+)` : `sm_${want} or newer`) +
        ". Inline SASS itself works from sm_80.";
    const what = String(t.label || t.id);
    const gen = want >= 100 ? "a Blackwell GPU" : want >= 90
      ? "a Hopper or newer GPU" : "";
    return gen ? `${what} needs ${gen} (sm_${want}+).`
      : `${what} needs sm_${want} or newer.`;
  }

  // B200 when the install opened it, else the oldest open GPU that fits; never a selectable: false one.
  function switchTarget(gpus, want) {
    if (!(want > 0) || !Array.isArray(gpus)) return null;
    const fit = gpus.filter(g => g && g.gpu_type && g.selectable !== false &&
      archNum(g.sm_arch) >= want);
    if (!fit.length) return null;
    const b200 = fit.find(g => g.gpu_type === "B200");
    if (b200) return b200.gpu_type;
    fit.sort((a, b) => archNum(a.sm_arch) - archNum(b.sm_arch));
    return fit[0].gpu_type;
  }

  // The simplest card the serve can build, preferring plain CUDA and skipping the copy.
  function pickDefault(list, ctx) {
    const tpl = (list || []).filter(s => s && s.kind !== "copy");
    const ok = (s) => !startBlocked(s, ctx);
    const pick = tpl.find(s => s.id === "empty" && ok(s)) ||
      tpl.find(s => !(s.needs || []).length && ok(s)) || tpl.find(ok) || tpl[0];
    return pick ? pick.id : undefined;
  }

  function cIdent(name) {
    const s = String(name || "").replace(/[^A-Za-z0-9_]/g, "_") || "kernel";
    return /^[0-9]/.test(s) ? "k_" + s : s;
  }

  // The glimpse is rendered for new_kernel; whole words only.
  function renameIdent(text, name) {
    const n = String(name || "").trim();
    return n ? String(text || "").replace(/\bnew_kernel\b/g, cIdent(n))
      : String(text || "");
  }

  // Up/down keep the column (down onto a short last row lands on the last card); Home/End go to the ends.
  function gridStep(i, key, n, cols) {
    if (!(n > 0)) return -1;
    const c = Math.max(1, cols | 0), last = n - 1;
    switch (key) {
      case "ArrowRight": return Math.min(last, i + 1);
      case "ArrowLeft": return Math.max(0, i - 1);
      case "ArrowDown":
        if (i + c <= last) return i + c;
        return Math.floor(last / c) > Math.floor(i / c) ? last : i;
      case "ArrowUp": return i - c >= 0 ? i - c : i;
      case "Home": return 0;
      case "End": return last;
      default: return i;
    }
  }

  const API = { NEW_NAME_RE, nameError, suggestName, planLines, isStamp,
                countsPhrase, deleteDialog, memberLabel,
                suggestBase, archNum, startBlocked, gridStep, archGap,
                gapNote, switchTarget, pickDefault, cIdent, renameIdent };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined")
    return;                        // node lift-and-run: the pure half only

  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  let H = {};                      // app.js hooks (init)

  async function post(op, body) {
    let t;
    try {
      t = window.Panes && Panes.httpPost
        ? await Panes.httpPost("api/" + op, body)
        : null;
    } catch (e) {
      return { ok: false, error: "the server did not answer (" + e + ")" };
    }
    if (!t) return { ok: false, error: "this page has no server" };
    if (!t.sent) return { ok: false, error: "the server did not answer" };
    const p = t.parsed && t.json && typeof t.json === "object" ? t.json : {};
    if (!t.parsed) p.error = p.error || ("HTTP " + t.status);
    p.ok = t.ok && p.ok === true;
    return p;
  }

  let toastEl = null, toastTimer = null, toastRun = null;
  function toast(text, opts) {
    const o = opts || {};
    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.id = "kcToast";
      toastEl.className = "kc-toast";
      toastEl.setAttribute("role", "status");
      toastEl.setAttribute("aria-live", "polite");
      toastEl.hidden = true;
      document.body.appendChild(toastEl);
      toastEl.addEventListener("click", (e) => {
        if (e.target.closest(".kc-toast-act")) {
          const run = toastRun;
          hideToast();
          if (run) run();
        } else if (e.target.closest(".kc-toast-x")) hideToast();
      });
    }
    toastRun = o.action ? o.action.run : null;
    toastEl.className = "kc-toast" + (o.kind ? " kc-" + o.kind : "");
    toastEl.innerHTML = `<span class="kc-toast-msg">${KElapsed.message(esc(text), o.busy === true, o.startedAt)}</span>` +
      (o.action ? `<button type="button" class="kc-toast-act">` +
        `${esc(o.action.label)}</button>` : "") +
      `<button type="button" class="kc-toast-x" aria-label="Dismiss">✕` +
      `</button>`;
    toastEl.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(hideToast, o.ms || (o.action ? 9000 : 5000));
  }
  function hideToast() {
    clearTimeout(toastTimer);
    toastRun = null;
    if (toastEl) toastEl.hidden = true;
  }

  let dlg = null, dlgResolve = null;
  function ensureDialog() {
    if (dlg) return dlg;
    dlg = document.createElement("dialog");
    dlg.id = "kcDialog";
    dlg.className = "kc-dlg";
    dlg.setAttribute("aria-labelledby", "kcDlgTitle");
    dlg.innerHTML = `<form method="dialog" class="kc-frame">
      <div class="kc-head"><h2 id="kcDlgTitle"></h2></div>
      <div class="kc-body">
        <div class="kc-msg" id="kcDlgMsg"></div>
        <ul class="kc-list" id="kcDlgList" hidden></ul>
        <label class="kc-check" id="kcDlgCheckRow" hidden>
          <input type="checkbox" id="kcDlgCheck"><span id="kcDlgCheckLbl"></span>
        </label>
        <ul class="kc-list kc-sub" id="kcDlgCheckList" hidden></ul>
        <div class="kc-note" id="kcDlgNote"></div>
      </div>
      <div class="kc-foot">
        <button type="button" class="kc-btn kc-alt" id="kcDlgAlt" hidden></button>
        <span class="kc-gap"></span>
        <button type="button" class="kc-btn" id="kcDlgCancel">Cancel</button>
        <button type="button" class="kc-btn kc-primary" id="kcDlgOk">OK</button>
      </div></form>`;
    document.body.appendChild(dlg);
    const done = (choice) => {
      const r = dlgResolve;
      dlgResolve = null;
      const checked = !!dlg.querySelector("#kcDlgCheck").checked;
      if (dlg.open) dlg.close();
      if (r) r({ choice, checked });
    };
    dlg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.id === "kcDlgOk") done("ok");
      else if (b.id === "kcDlgAlt") done("alt");
      else if (b.id === "kcDlgCancel") done(null);
    });
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); done(null); });
    dlg.querySelector("#kcDlgCheck").addEventListener("change", () => {
      const cl = dlg.querySelector("#kcDlgCheckList");
      if (cl.dataset.follow === "1")
        cl.classList.toggle("kc-off", !dlg.querySelector("#kcDlgCheck").checked);
    });
    return dlg;
  }

  // Resolves {choice: "ok"
  // "alt"
  // null, checked}.
  function confirmDlg(opts) {
    const o = opts || {};
    const d = ensureDialog();
    if (dlgResolve) dlgResolve({ choice: null, checked: false });
    d.querySelector("#kcDlgTitle").textContent = o.title || "";
    d.querySelector("#kcDlgMsg").textContent = o.msg || "";
    const list = d.querySelector("#kcDlgList");
    list.innerHTML = (o.items || []).map(t => `<li>${esc(t)}</li>`).join("");
    list.hidden = !(o.items && o.items.length);
    const cr = d.querySelector("#kcDlgCheckRow");
    const cl = d.querySelector("#kcDlgCheckList");
    cr.hidden = !o.check;
    cl.hidden = !(o.check && o.check.items && o.check.items.length);
    if (o.check) {
      d.querySelector("#kcDlgCheckLbl").textContent = o.check.label || "";
      d.querySelector("#kcDlgCheck").checked = !!o.check.checked;
      cl.innerHTML = (o.check.items || []).map(t => `<li>${esc(t)}</li>`)
        .join("");
      cl.dataset.follow = "1";
      cl.classList.toggle("kc-off", !o.check.checked);
    }
    d.querySelector("#kcDlgNote").textContent = o.note || "";
    d.querySelector("#kcDlgNote").hidden = !o.note;
    const ok = d.querySelector("#kcDlgOk");
    ok.textContent = o.ok || "OK";
    ok.classList.toggle("kc-danger", !!o.danger);
    const cancel = d.querySelector("#kcDlgCancel");
    cancel.hidden = o.cancel === false;
    cancel.textContent = o.cancel || "Cancel";
    const alt = d.querySelector("#kcDlgAlt");
    alt.hidden = !o.alt;
    alt.textContent = o.alt || "";
    d.classList.toggle("kc-alert", o.cancel === false);
    return new Promise((resolve) => {
      dlgResolve = resolve;
      if (!d.open) d.showModal();
      // The safe choice takes the focus: a stray Enter never deletes.
      (o.cancel === false ? ok : cancel).focus();
    });
  }
  const alertDlg = (title, msg, note) =>
    confirmDlg({ title, msg, note, ok: "OK", cancel: false });

  function projectChanged(pid) {
    // The project pane re-reads the moved document, or says so when it holds unsaved edits.
    try {
      document.dispatchEvent(new CustomEvent("kscope:project-built",
        { detail: { project: pid, meta: true } }));
    } catch (e) { /* a listener threw; not ours */ }
  }

  async function archiveKernel(name, label, archived, quiet) {
    const r = await post("kernel_meta", { name, archived: !!archived });
    if (!r.ok) {
      await alertDlg(archived ? "Archive refused" : "Restore refused",
        r.error || "the server said no", "Nothing was changed.");
      return false;
    }
    if (H.refresh) await H.refresh();
    if (!quiet)
      toast((archived ? "Archived " : "Restored ") + (label || name), {
        action: { label: "Undo",
                  run: () => archiveKernel(name, label, !archived, true) } });
    return true;
  }

  async function archiveProject(pid, label, archived, quiet) {
    const r = await post("project_meta", { id: pid, archived: !!archived });
    if (!r.ok) {
      await alertDlg(archived ? "Archive refused" : "Restore refused",
        r.error || "the server said no", "Nothing was changed.");
      return false;
    }
    projectChanged(pid);
    if (H.refresh) await H.refresh();
    if (!quiet)
      toast((archived ? "Archived project " : "Restored project ") +
        (label || pid), { action: { label: "Undo",
          run: () => archiveProject(pid, label, !archived, true) } });
    return true;
  }

  async function setCategory(pid, label, category) {
    const cat = String(category || "").trim();
    const r = await post("project_meta", { id: pid, category: cat });
    if (!r.ok) {
      await alertDlg("Category refused", r.error || "the server said no",
        "Nothing was changed.");
      return false;
    }
    projectChanged(pid);
    if (H.refresh) await H.refresh();
    toast(cat ? `Filed ${label || pid} under ${cat}`
              : `${label || pid} has no category now`);
    return true;
  }

  // kernel_delete: a dry run plans, the confirm shows it, and the confirmed call
  // carries the plan's fingerprint, so a kernel built, run or changed meanwhile refuses with subject_changed and
  // nothing goes. Every kernel the plan names (its family) is left first if on screen, and no draft of them is saved
  // again.
  let deletesStarted = 0;
  async function deleteKernel(name, label, archive) {
    // a twin's row is labelled "└ ref variant": the confirm names the kernel
    const what = (label && !KSubject.isTwin(name)) ? label : name;
    // an earlier delete's "Deleted kernel …" would contradict this one's dialogs: hidden now, and
    // never shown once a later delete has started
    const mine = ++deletesStarted;
    hideToast();
    const dry = await post("kernel_delete", { name, dry_run: true });
    if (!dry.ok) {
      await alertDlg("Not deleted", dry.error || "the server said no",
        dry.hint || "Nothing was deleted.");
      return false;
    }
    const fp = dry.fingerprint;
    if (!isStamp(fp)) {
      await alertDlg("Not deleted", "The server did not say which state of “" + what +
        "” its plan describes.", "Reload the page and try again. Nothing was deleted.");
      return false;
    }
    const fam = ((dry.plan || {}).family || []).filter(n => typeof n === "string" && n);
    if (fam.indexOf(name) < 0) fam.push(name);
    const res = await confirmDlg(deleteDialog(what, dry, { name, archive: archive !== false }));
    if (res.choice === "alt") { await archiveKernel(name, label, true); return false; }
    if (res.choice !== "ok") return false;
    // A kernel of the family on screen: go to another one first, so no pane reads or saves a kernel that is going.
    const from = window.KSubject && KSubject.current ? (KSubject.current() || {}).file : null;
    const left = H.leave ? await H.leave(fam) : "off";
    if (left === "failed") {
      await alertDlg("Not deleted", "Could not open another kernel first.", "Nothing was deleted.");
      return false;
    }
    if (H.holdDrafts) H.holdDrafts(fam, true);
    if (H.settleDrafts) await H.settleDrafts();
    const done = await post("kernel_delete", { name, dry_run: false, expect_fingerprint: fp });
    if (H.deleteSettled) H.deleteSettled(fam);
    // a refusal the serve made before deleting anything; anything else may have deleted some or all of it
    const nothing = !done.ok && !done.deleted && (typeof done.code === "string" || done.stage === "busy");
    if (nothing) {
      if (H.holdDrafts) H.holdDrafts(fam, false);
      if (left === "left" && from && window.KSubject) KSubject.navigate({ file: from });
      if (done.code === "subject_changed") {
        const again = await confirmDlg({ title: "Not deleted",
          msg: "Changed since you opened this. Nothing was deleted.", ok: "Check again" });
        return again.choice === "ok" ? deleteKernel(name, label, archive) : false;
      }
      await alertDlg("Not deleted", done.error || "the server said no", done.hint || "Nothing was deleted.");
      return false;
    }
    if (done.ok || done.deleted) {
      if (H.dropDraft) H.dropDraft(fam);
    }
    const failed = (done.failed || []).slice();
    if (!done.ok) failed.unshift(done.error || "the server did not finish the delete");
    if (left === "none" && H.showEmpty && (done.ok || done.deleted)) {
      if (failed.length) await alertDlg("Deleted, but not all of it", "", failed.join("\n"));
      H.showEmpty();
      return true;
    }
    if (H.refresh) await H.refresh();
    if (!done.ok && !done.deleted) {
      // the outcome is unknown: the kernels the list still shows were not deleted
      const listed = H.takenNames ? H.takenNames() : new Set();
      if (H.holdDrafts) H.holdDrafts(fam.filter(n => listed.has(n)), false);
      await alertDlg("Delete may be partial", done.error || "the server did not answer",
        "Check the kernel list.");
      return false;
    }
    if (failed.length) await alertDlg("Deleted, but not all of it", "", failed.join("\n"));
    else if (mine === deletesStarted) toast("Deleted kernel " + what);
    return true;
  }

  async function deleteProject(pid, label) {
    const what = label || pid;
    hideToast();      // as in deleteKernel: an earlier toast would contradict this delete's dialogs
    const cur = window.KSubject ? KSubject.current() : {};
    if (cur && cur.project === pid) {
      await alertDlg("Not deleted", "A kernel of “" + what + "” is on screen.",
        "Open a kernel outside this project first. Nothing was deleted.");
      return;
    }
    const dry = await post("project_delete", { id: pid, dry_run: true });
    if (!dry.ok) {
      await alertDlg("Delete refused", dry.error || "the server said no",
        "Nothing was deleted.");
      return;
    }
    const w = dry.would_delete || {};
    // The serve refuses if the document's bytes changed meanwhile: a plan without the stamp could delete an unseen version.
    const sha = w.doc_sha256;
    if (!isStamp(sha)) {
      await alertDlg("Not deleted", "The server did not say which version " +
        "of “" + what + "” its plan describes.",
        "Reload the page and try again. Nothing was deleted.");
      return;
    }
    const built = (w.kept && w.kept.artifacts) || [];
    const fps = {};
    (w.targets || []).forEach(t => {
      if (t && t.built && isStamp(t.fingerprint))
        fps[t.artifact_name] = t.fingerprint;
    });
    const items = [w.document + " (the project document)"];
    if (w.index) items.push(w.index + " (its build index)");
    const res = await confirmDlg({
      title: "Delete project “" + what + "”?",
      msg: "These files go:",
      items,
      check: built.length ? {
        label: `Also delete its ${built.length} built kernel` +
          (built.length === 1 ? "" : "s") + " (files, traces, snapshots)",
        items: built, checked: true } : null,
      note: (built.length ? "Unticked, the built kernels stay, in the default " +
        "project. A kernel whose runs carry evidence refuses and stays. "
        : "") + (w.kept && w.kept.plans ? "Its plan folder " + w.kept.plans +
        " stays. " : "") + "This cannot be undone — Archive keeps " +
        "everything and only moves the project out of the list.",
      alt: "Archive instead", ok: "Delete project", danger: true });
    if (res.choice === "alt") { await archiveProject(pid, label, true); return; }
    if (res.choice !== "ok") return;
    const cur2 = window.KSubject ? KSubject.current() : {};
    if (cur2 && cur2.project === pid) {
      await alertDlg("Not deleted", "A kernel of “" + what + "” came on " +
        "screen while the dialog was open.", "Nothing was deleted.");
      return;
    }
    // Always guarded: a project rewritten since the plan refuses (409 project_changed).
    const done = await post("project_delete",
                            { id: pid, expect_doc_sha256: sha });
    if (!done.ok) {
      if (done.code === "project_changed") {
        projectChanged(pid);
        if (H.refresh) await H.refresh();
      }
      await alertDlg(done.code === "project_changed" ? "Not deleted"
        : "Delete refused", done.error || "the server said no",
        "Nothing was deleted.");
      return;
    }
    const refused = [];
    let gone = 0;
    if (res.checked) {
      for (const name of built) {
        // Each kernel is its own fail-closed delete: one with evidence refuses and the rest still go.
        if (H.onScreen && H.onScreen(name + ".json")) {
          refused.push(name + ": the kernel on screen — kept");
          continue;
        }
        if (!fps[name]) {
          refused.push(name + ": the plan named no version of it — kept");
          continue;
        }
        const r = await post("artifact_delete",
                             { name, expect_fingerprint: fps[name] });
        if (r.ok) gone++;
        else refused.push(name + ": " + (r.error || "refused"));
      }
    }
    projectChanged(pid);
    if (H.refresh) await H.refresh();
    if (refused.length)
      await alertDlg("Project deleted; some kernels stayed",
        `Deleted project “${what}” and ${gone} of its ${built.length} ` +
        "kernels. These stayed, in the default project:", refused.join("\n"));
    else toast(`Deleted project ${what}` + (res.checked && gone
      ? ` and ${gone} kernel${gone === 1 ? "" : "s"}` : ""));
  }

  // A card click selects (docs/CATALOG.md "New kernel"); Create makes exactly the selected card under the field's name.
  // Hovering only previews below the cards and never rewrites the field.
  let nd = null, ndBusy = false, ndTyped = false, ndCopy = null;
  let ndSel = null, ndHover = null, ndClicked = null, ndGpuSig = "";
  function templates() {
    const st = window.UICaps && UICaps.status ? UICaps.status() : null;
    const t = st && st.ui && Array.isArray(st.ui.kernel_templates)
      ? st.ui.kernel_templates : [];
    return t.filter(x => x && typeof x.id === "string");
  }
  const canCreate = () => templates().length > 0;

  const CARD_ICON = { sass_playground: "chip", empty: "plus", latency: "timer",
    sass_microbench: "wave", multi_file: "layers", copy: "compare" };

  function starts() {
    const out = templates().map(t => Object.assign({ kind: "template", inMenu: t.short || t.starter || t.tutorial }, t));
    if (ndCopy) {
      const b = ndCopy.bag || {};
      const text = typeof b.source === "string" ? b.source
        : (b.files && b.main && typeof b.files[b.main] === "string"
           ? b.files[b.main] : "");
      const empty = out.findIndex(t => t.id === "empty");
      out.splice(empty < 0 ? out.length : empty + 1, 0, {
        id: "copy", kind: "copy", label: "Copy of " + ndCopy.label,
        // A share link has no kernel here to take build settings or plans from.
        doc: !ndCopy.name ? "the shared link's source"
          : (ndCopy.dirty ? "the source as in the editor (with your " +
             "unsaved edits)" : "its source") + ", build settings and " +
            "launch plans",
        glimpse: String(text).split("\n").filter(l => l.trim()).slice(0, 6)
          .join("\n") });
    }
    return out;
  }

  function buildTarget() {
    const at = window.LiveEdit && LiveEdit.archTarget ? LiveEdit.archTarget()
      : {};
    const gpu = at.gpu_type || null;
    const arch = at.arch || (gpu && window.Boundary && Boundary.archOfGpu
      ? Boundary.archOfGpu(gpu) : null);
    return { gpu, arch };
  }
  function availCtx() {
    const st = window.UICaps && UICaps.status ? UICaps.status() : null;
    const arch = buildTarget().arch;
    return { inlineSass: st ? st.inline_sass : null, arch,
      cudaOnly: window.Boundary?.cudaOnlyReason?.(arch) };
  }

  function ensureNew() {
    if (nd) return nd;
    nd = document.createElement("dialog");
    nd.id = "kcNew";
    nd.className = "kc-dlg kc-new";
    nd.setAttribute("aria-labelledby", "kcNewTitle");
    nd.addEventListener("click", e => {
      if (e.target.closest("#kcNewWorkspace")) {
        closeNew();
        if (window.FileWatch) FileWatch.createWorkspace();
      }
      if (e.target.closest("#kcNewImport")) {
        closeNew();
        if (window.KCubinImport) KCubinImport.open();
      }
    });
    nd.innerHTML =  `<form method="dialog" class="kc-frame" id="kcNewForm">
      <div class="kc-head"><h2 id="kcNewTitle">New kernel</h2>
        <button type="button" class="kc-x" id="kcNewX" aria-label="Close">✕</button></div>
      <div class="kc-body">
        <div class="kc-new-files">
          <button type="button" class="kc-btn" id="kcNewWorkspace">Agent workspace${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>
          <p class="kc-hint">Watch a folder for edits. Write its <code>go</code> file to request a build or run.</p>
          <button type="button" class="kc-btn" id="kcNewImport" hidden>Import cubin${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>
          <p class="kc-hint" id="kcNewImportHint" hidden>Inspect a compiled kernel with its source and IR, without rebuilding it. <a href="dsl.html" target="_blank" rel="noopener">How to bring a Triton or CuTe DSL kernel</a></p>
        </div>
        <label class="kc-lbl" for="kcNewName">Name</label>
        <input id="kcNewName" class="kc-input" autocomplete="off"
               spellcheck="false" maxlength="64" placeholder="my_kernel"
               aria-describedby="kcNewHint">
        <div class="kc-hint" id="kcNewHint"></div>
        <div class="kc-lbl" id="kcNewStartLbl">Start from <span
          class="kc-lbl-note">pick one, then Create</span></div>
        <div class="kc-cards" id="kcNewStarts" role="group"
             aria-labelledby="kcNewStartLbl"></div>
        <select class="kc-input" id="kcNewExamples" aria-label="Starters, short examples and tutorials"
                aria-describedby="kcNewExampleNote" hidden></select>
        <div class="kc-hint" id="kcNewExampleNote" hidden></div>
        <div class="kc-gpunote" id="kcNewGpuNote" hidden>
          <span id="kcNewGpuText"></span>
          <button type="button" class="kc-btn" id="kcNewGpuSwitch"
                  hidden></button></div>
        <div class="kc-preview" id="kcNewPreview">
          <div class="kc-pcap"><span class="kc-pfile" id="kcNewPFile"></span>
            <span class="kc-pnote" id="kcNewPNote"></span></div>
          <pre class="kc-glimpse" id="kcNewGlimpse" tabindex="-1"></pre>
        </div>
        <div class="kc-status" id="kcNewStatus" role="status" aria-live="polite"></div>
      </div>
      <div class="kc-foot">
        <span class="kc-where" id="kcNewWhere"></span>
        <span class="kc-gap"></span>
        <button type="button" class="kc-btn" id="kcNewCancel">Cancel</button>
        <button type="submit" class="kc-btn kc-primary" id="kcNewCreate">Create</button>
      </div></form>`;
    document.body.appendChild(nd);
    const name = nd.querySelector("#kcNewName");
    const box = nd.querySelector("#kcNewStarts");
    name.addEventListener("input", () => {
      ndTyped = true;
      validateNew();
      paintPreview();
    });
    nd.querySelector("#kcNewExamples").addEventListener("change", e => {
      if (ndBusy) return;
      ndHover = null;
      select(e.target.value);
      const preview = nd.querySelector("#kcNewPreview");
      const body = nd.querySelector(".kc-body");
      const menuTop = e.target.getBoundingClientRect().top;
      const bottom = preview.getBoundingClientRect().bottom;
      if (bottom - menuTop <= body.clientHeight) preview.scrollIntoView({block: "nearest"});
    });
    box.addEventListener("click", (e) => {
      const c = e.target.closest(".kc-card");
      if (!c || ndBusy) return;
      e.preventDefault();
      select(c.dataset.start);
      const s = startById(c.dataset.start);
      const why = s && s.kind !== "copy" ? startBlocked(s, availCtx()) : null;
      if (why) setNewBusy(false, why, true);
    });
    // The pointer previews only when it moves: a dialog opening under a resting pointer is no choice.
    box.addEventListener("focusin", (e) => {
      const c = e.target.closest(".kc-card");
      if (c) { ndHover = null; select(c.dataset.start); }
    });
    box.addEventListener("pointermove", (e) => {
      const c = e.target.closest(".kc-card");
      const id = c ? c.dataset.start : null;
      if (id && id !== ndHover) { ndHover = id; previewChanged(); }
    });
    box.addEventListener("pointerleave", () => {
      if (ndHover !== null) { ndHover = null; previewChanged(); }
    });
    box.addEventListener("keydown", (e) => {
      const c = e.target.closest(".kc-card");
      if (!c) return;
      const cards = [...box.querySelectorAll(".kc-card")];
      const i = cards.indexOf(c);
      const cols = (getComputedStyle(box).gridTemplateColumns || "")
        .split(" ").filter(Boolean).length || 1;
      const j = gridStep(i, e.key, cards.length, cols);
      if (j !== i && j >= 0) {
        e.preventDefault();
        cards[j].focus();
      }
    });
    nd.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (b && (b.id === "kcNewCancel" || b.id === "kcNewX")) closeNew();
    });
    nd.querySelector("#kcNewGpuSwitch").addEventListener("click", switchGpu);
    // The GPU catalog may land while the dialog is open.
    if (window.Boundary && Boundary.onCatalog)
      Boundary.onCatalog(() => {
        if (!nd || !nd.open || ndBusy || gpuSig() === ndGpuSig) return;
        const keep = ndSel;
        paintCards();
        select(keep);
        nd.querySelector("#kcNewWhere").textContent = whereText();
      });
    nd.addEventListener("cancel", (e) => { e.preventDefault(); closeNew(); });
    nd.querySelector("#kcNewForm").addEventListener("submit", (e) => {
      e.preventDefault();
      createNew(ndSel);
    });
    return nd;
  }

  function takenNames() {
    return H.takenNames ? H.takenNames() : new Set();
  }

  const shownId = () => ndHover || ndSel;
  const startById = (id) => starts().find(s => s.id === id) || null;

  const suggestionOf = (id) => suggestName(suggestBase(id, ndCopy),
                                           takenNames());
  function suggestFor(id) {
    nd.querySelector("#kcNewName").value = suggestionOf(id);
    ndTyped = false;
  }
  const nameFor = (id) => ndTyped
    ? nd.querySelector("#kcNewName").value.trim() : suggestionOf(id);

  function select(id) {
    if (!id || !startById(id)) return;
    ndSel = id;
    const example = startById(id).inMenu;
    nd.querySelector("#kcNewExamples").value = example ? id : "";
    nd.querySelectorAll(".kc-card").forEach((c, i) => {
      const on = c.dataset.start === id;
      c.classList.toggle("kc-sel", on);
      c.setAttribute("aria-current", String(on));
      c.tabIndex = on || (example && i === 0) ? 0 : -1;             // one tab stop; arrows move inside
    });
    if (!ndBusy && !ndTyped) suggestFor(id);
    if (!ndBusy) {                          // a refusal was about another card
      const st = nd.querySelector("#kcNewStatus");
      st.textContent = ""; st.className = "kc-status";
    }
    previewChanged();
  }

  function previewChanged() {
    if (!nd) return;
    nd.querySelectorAll(".kc-card").forEach(c =>
      c.classList.toggle("kc-shown", c.dataset.start === shownId()));
    validateNew();
    paintPreview();
  }

  function paintPreview() {
    const s = startById(shownId());
    // a multi-file template names its files, main first (kernel_templates.catalog)
    nd.querySelector("#kcNewPFile").textContent = !s ? ""
      : s.files ? s.files.join(" + ")
      : (nameFor(s.id) || "new_kernel") + ".cu";
    nd.querySelector("#kcNewPNote").textContent = !s ? ""
      : s.kind === "copy" ? "a copy"
      : s.inMenu ? (s.tutorial ? "Tutorial with its launch plans" : (s.needs || []).includes("inline_sass")
        ? "Launch plan · inline SASS" : s.short ? "Launch plan · CUDA block trace" : "Launch plan · CUDA")
      : [s.plan ? "ships its own plan: runs as-is" : "gets the generated " +
           "default plan, with placeholder sizes to set",
         (s.needs || []).indexOf("inline_sass") >= 0
           ? "its __sass__ block is patched at creation" : ""]
        .filter(Boolean).join(" · ");
    nd.querySelector("#kcNewGlimpse").textContent = !s ? ""
      : s.kind === "copy" ? (s.glimpse || "")
      : renameIdent(s.glimpse || "", nameFor(s.id));
  }

  function validateNew() {
    const input = nd.querySelector("#kcNewName");
    const hint = nd.querySelector("#kcNewHint");
    const name = input.value.trim();
    let why = nameError(name, takenNames());
    // An archived kernel keeps its name: say where it is.
    if (why && takenNames().has(name) && H.archivedName && H.archivedName(name))
      why = "taken by an archived kernel — restore it from Archive, or " +
            "pick another name";
    const empty = !name;
    input.setAttribute("aria-invalid", String(!!why && !empty));
    hint.className = "kc-hint" + (empty ? "" : why ? " kc-bad" : " kc-ok");
    hint.textContent = empty
      ? "Letters, digits, - and _. It is kept in the default project until you " +
        "archive or delete it."
      : why || "✓ available — kept in the default project until you archive or delete it";
    const sel = startById(ndSel);
    const blocked = sel ? startBlocked(sel, availCtx()) : "pick a template";
    const note = nd.querySelector("#kcNewExampleNote");
    note.hidden = !sel?.inMenu;
    note.classList.toggle("kc-bad", !!blocked);
    note.textContent = sel?.inMenu ? (blocked || sel.doc) : "";
    const c = nd.querySelector("#kcNewCreate");
    c.disabled = !!why || !!blocked || ndBusy;
    c.title = blocked || "";                  // why it is blocked, only
    if (!c.title) c.removeAttribute("data-kstip");   // tooltips.js contract
    return !why;
  }

  function paintCards() {
    const box = nd.querySelector("#kcNewStarts");
    const ctx = availCtx();
    const list = starts();
    const menu = nd.querySelector("#kcNewExamples");
    menu.hidden = !list.some(s => s.inMenu);
    const placeholder = new Option("Starters, short examples and tutorials", "");
    placeholder.disabled = true;
    menu.replaceChildren(placeholder);
    for (const [key, label] of [["starter", "Starters"], ["short", "Short examples"], ["tutorial", "Tutorials"]]) {
      const rows = list.filter(s => s[key]);
      if (!rows.length) continue;
      const group = document.createElement("optgroup");
      group.label = label;
      group.append(...rows.map(s => new Option(s.label, s.id)));
      menu.append(group);
    }
    box.innerHTML = list.filter(s => !s.inMenu).map((s, i) => {
      const why = s.kind === "copy" ? null : startBlocked(s, ctx);
      // A GPU-greyed card's reason is the one line under the cards (paintGpuNote), so its face keeps saying what
      // it is and wears the floor as a chip; the sentence stays on hover. An engine refusal has no line: it says why.
      const gap = why ? archGap(s, ctx) : 0;
      const tags = [];
      if (gap) tags.push(`<span class="kc-tag kc-tag-floor">sm_${gap}+</span>`);
      if (s.plan) tags.push(`<span class="kc-tag" title="Ships its own ` +
        `launch plan, so it runs as-is">own plan</span>`);
      if ((s.needs || []).indexOf("inline_sass") >= 0)
        tags.push(`<span class="kc-tag kc-tag-sass" title="Its __sass__ ` +
          `block is patched at creation">inline SASS</span>`);
      const ico = window.KIcons && KIcons.svg
        ? KIcons.svg(CARD_ICON[s.id] || "dot", { size: 15 }) : "";
      return `<button type="button" class="kc-card${i === 0 ? " kc-first" : ""}` +
        `${why ? " kc-off" : ""}" data-start="${esc(s.id)}" tabindex="-1" ` +
        `aria-current="false"${why ? ` aria-disabled="true" title="${esc(why)}"`
          : ""}>` +
        `<span class="kc-cicon" aria-hidden="true">${ico}</span>` +
        `<span class="kc-cname">${esc(s.label)}</span>` +
        `<span class="kc-cdoc">${esc((gap ? s.doc : why) || s.doc || "")}</span>` +
        (tags.length ? `<span class="kc-ctags">${tags.join("")}</span>` : "") +
        `</button>`;
    }).join("");
    paintGpuNote();
  }

  // The GPU-greyed cards' reasons, the offered switch and the build target, so it repaints only on a real change.
  function gpuSig() {
    const B = window.Boundary, ctx = availCtx();
    return JSON.stringify([starts().map(s => s.kind === "copy" ? null
      : startBlocked(s, ctx)), B && B.gpus ? B.gpus().map(g => g.gpu_type) : 0,
      B && B.compileOnly ? B.compileOnly() : null, whereText()]);
  }

  function paintGpuNote() {
    ndGpuSig = gpuSig();
    const note = nd.querySelector("#kcNewGpuNote");
    const btn = nd.querySelector("#kcNewGpuSwitch");
    const ctx = availCtx();
    const gap = starts().filter(s => !s.inMenu && s.kind !== "copy" && archGap(s, ctx));
    note.hidden = !gap.length;
    if (!gap.length) { btn.hidden = true; return; }
    nd.querySelector("#kcNewGpuText").textContent =
      gap.map(gapNote).join(" ");
    const B = window.Boundary;
    // Compile only builds for its own arch: a GPU switch would change nothing.
    const co = B && B.compileOnly ? B.compileOnly() : null;
    const to = co ? null : switchTarget(B && B.gpus ? B.gpus() : [],
                            Math.max(...gap.map(s => archGap(s, ctx))));
    btn.hidden = !to;
    btn.dataset.gpu = to || "";
    btn.textContent = to ? "Switch to " + gpuNameOf(to) : "";
    btn.disabled = false;
  }

  async function switchGpu() {
    const btn = nd.querySelector("#kcNewGpuSwitch");
    const to = btn.dataset.gpu;
    if (!to || ndBusy || !window.Boundary || !Boundary.setGpu) return;
    const grey = starts().filter(s => !s.inMenu && s.kind !== "copy" &&
      archGap(s, availCtx()))[0];
    // Locked meanwhile: nothing is made against a GPU that is about to change.
    setNewBusy(true, "Switching the default GPU to " + gpuNameOf(to) + "…");
    nd.querySelector("#kcNewCreate").textContent = "Create";
    const r = await Boundary.setGpu(to);
    setNewBusy(false, "");
    if (!r || !r.ok) {
      paintGpuNote();
      setNewBusy(false, "Could not switch to " + gpuNameOf(to) + ": " +
        ((r && r.error) || "the server said no"), true);
      return;
    }
    paintCards();
    if (grey && !startBlocked(grey, availCtx())) select(grey.id);
    else select(ndSel);
    nd.querySelector("#kcNewWhere").textContent = whereText();
  }

  // A GPU as the page names it: a local server's board under its own name (boundary.js gpuName), else its label.
  const gpuNameOf = (gt) => (gt && window.Boundary && Boundary.gpuName ? Boundary.gpuName(gt) : gt);
  function whereText() {
    const t = buildTarget();
    return t.gpu ? `builds for ${gpuNameOf(t.gpu)}${t.arch ? " · " + t.arch : ""}`
      : t.arch ? `builds for ${t.arch}` : "builds for the server's default GPU";
  }

  function newKernel(opts) {
    // a visitor's preview makes nothing: + New and Alt+N open the sign-in dialog (preview.js)
    if (Panes.preview()) { KPreview.ask(); return; }
    if (!canCreate()) {
      // A slow serve is not one without templates: wait for the status once.
      const st = window.UICaps && UICaps.status ? UICaps.status() : null;
      if (!st && !(opts && opts.statusWaited) && window.Panes && Panes.probeStatus) {
        Promise.resolve().then(() => Panes.probeStatus()).catch(() => null)
          .then(() => newKernel(Object.assign({}, opts, { statusWaited: true })));
        return;
      }
      alertDlg("New kernel", (window.UICaps && UICaps.status && UICaps.status())
        ? "This serve offers no kernel templates." : "The serve did not answer, so no kernel can be made — reload the page once it runs.");
      return;
    }
    const d = ensureNew();
    if (d.open) {
      if (!ndBusy && opts && opts.template && startById(opts.template)) {
        ndHover = null;
        select(opts.template);
      }
      d.querySelector("#kcNewName").focus();
      return;
    }
    // A build still in flight: resetting would hand its completion a dialog it did not open.
    if (ndBusy) { d.showModal(); return; }
    ndCopy = H.copySource ? H.copySource() : null;
    ndHover = null;
    ndClicked = null;
    paintCards();
    const ctx = availCtx();
    const list = starts();
    const want = opts && opts.copy && ndCopy ? "copy"
      : (opts && opts.template && startById(opts.template) ? opts.template
         : pickDefault(list, ctx));
    setNewBusy(false, "");
    ndTyped = false;
    select(want);
    d.querySelector("#kcNewWhere").textContent = whereText();
    // Import cubin, where this serve takes the page's import (cubinimport.js)
    const imports = !!(window.KCubinImport && KCubinImport.offered());
    d.querySelector("#kcNewImport").hidden = d.querySelector("#kcNewImportHint").hidden = !imports;
    d.showModal();
    const input = d.querySelector("#kcNewName");
    input.focus();
    input.select();
  }

  function setNewBusy(on, text, bad, startedAt) {
    ndBusy = on;
    if (!nd) return;
    nd.setAttribute("aria-busy", String(on));
    nd.querySelector("#kcNewName").disabled = on;
    nd.querySelector("#kcNewExamples").disabled = on;
    nd.querySelectorAll(".kc-card").forEach(c => {
      c.classList.toggle("kc-busy", on && c.dataset.start === ndClicked);
      if (on) c.setAttribute("aria-disabled", "true");
      else if (!c.classList.contains("kc-off")) c.removeAttribute("aria-disabled");
    });
    nd.querySelector("#kcNewStarts").classList.toggle("kc-locked", on);
    nd.querySelector("#kcNewGpuSwitch").disabled = on;
    const st = nd.querySelector("#kcNewStatus");
    KElapsed.show(st, esc(text || ""), on, startedAt);
    st.className = "kc-status" + (bad ? " kc-bad" : on ? " kc-busy" : "");
    const c = nd.querySelector("#kcNewCreate");
    c.textContent = "Create";
    // A refusal or grey card must not leave Create enabled for a card it cannot make.
    if (on) c.disabled = true;
    else validateNew();
    // The build disabled the field or button the key was on: the focus rests on the dialog, not the page body.
    if (on && nd.open && (document.activeElement === document.body || document.activeElement?.disabled))
      window.KFocus?.rest(nd);
  }

  function closeNew() {
    if (!nd) return;
    // Closing does not cancel the build: the result lands as a toast with Open.
    if (nd.open) nd.close();
  }

  async function createNew(startId) {
    if (ndBusy || !nd) return;
    const s = startById(startId || ndSel);
    if (!s) return;
    const blocked = s.kind === "copy" ? null : startBlocked(s, availCtx());
    if (blocked) {
      setNewBusy(false, blocked, true);
      return;
    }
    const input = nd.querySelector("#kcNewName");
    if (startId && startId !== ndSel) select(startId);
    if (!validateNew()) {
      input.focus();
      input.select();
      return;
    }
    const name = input.value.trim();
    const body = { name };
    if (s.kind === "copy") {
      if (!ndCopy || !ndCopy.bag) {
        setNewBusy(false, "The kernel on screen has no source to copy.", true);
        return;
      }
      Object.assign(body, ndCopy.bag);
      if (ndCopy.name) body.copy_from = ndCopy.name;
    } else body.template = s.id;
    const at = buildTarget();
    if (at.gpu) body.gpu_type = at.gpu;
    else if (at.arch) body.arch = at.arch;
    const t0 = performance.now();
    const sass = s.kind === "copy"
      ? /__sass__\s*\(/.test(JSON.stringify(body))
      : (s.needs || []).indexOf("inline_sass") >= 0;
    const steps = [sass ? "patching its __sass__ block" : "",
      s.kind !== "copy" && s.plan ? "saving its plan" : ""]
      .filter(Boolean).join(", ");
    const say = () => `Building ${name}` + (steps ? ` (then ${steps})` : "") +
      "…";
    ndClicked = s.id;
    setNewBusy(true, say(), false, t0);
    if (window.KBusy) KBusy.begin("catalog", { t0, op: "new kernel", title: say, alive: () => ndBusy });
    // its first build follows the person's Split mode where the serve's kernel_new takes the mode, a copy's too, which
    // naming none would keep the mode of the kernel it copies
    if (window.LiveEdit && LiveEdit.splitModeBodyFor) await LiveEdit.splitModeBodyFor("kernel_new", body);
    const r = await post("kernel_new", body);
    setNewBusy(false, "");
    if (window.KBusy) KBusy.end("catalog");
    ndClicked = null;
    if (!r.ok) {
      // A refused template whose rollback could not delete keeps its kernel (created: true): list it.
      if (r.created === true && H.refresh)
        Promise.resolve(H.refresh()).catch(() => {});
      if (!nd.open) {
        toast(`Could not create ${name}: ` + (r.error || "refused"),
              { kind: "bad", ms: 12000 });
        return;
      }
      let msg = r.error || "the server said no";
      if (r.stage === "compile" && r.stderr)
        msg = String(r.stderr).split("\n").filter(Boolean).slice(0, 6)
          .join("\n");
      setNewBusy(false, msg, true);
      if (r.code === "name_taken" || r.code === "bad_name") {
        input.focus();
        input.select();
      }
      validateNew();
      return;
    }
    const open = nd.open;
    closeNew();
    // the index the open reads; the kernel list follows behind it (app_state.js refreshAfterCreate)
    if (H.refreshNew) await H.refreshNew();
    // Open on the function the saved plan launches, so Run runs it, not the first kernel in source order
    // (the Multi-File Project's plan is for its second kernel).
    const planned = (r.plan_saved && r.plan_saved.function) || null;
    const go = () => { if (H.navigate) H.navigate({ project: "scratch", target: name,
                                                     kernel: planned }); };
    const warn = Array.isArray(r.warnings) && r.warnings.length
      ? " — " + r.warnings[0] : "";
    const say2 = `Created ${name} in the default project` + warn;
    const o = warn ? { kind: "warn", ms: 12000 } : {};
    if (open) {
      go();
      toast(say2, o);
    } else toast(say2, Object.assign(o, { action: { label: "Open",
                                                    run: go } }));
  }

  // Hidden until /api/status lists templates, so the page never shows a door that cannot open.
  const MAC = typeof navigator !== "undefined" &&
    /Mac|iPhone|iPad/.test(navigator.platform || "");
  const NEW_KEYS = MAC ? "⌥N" : "Alt+N";
  function headerButton() {
    const hdr = document.querySelector("body > header");
    if (!hdr || document.getElementById("ksNewBtn")) return;
    const b = document.createElement("button");
    b.type = "button";
    b.id = "ksNewBtn";
    b.hidden = true;
    b.innerHTML = (window.KIcons && KIcons.svg ? KIcons.svg("plus", { size: 14 })
      : "+") + "<span>new kernel</span>";
    b.title = `New kernel from a template (${NEW_KEYS})`;
    b.dataset.tip = "help";
    b.setAttribute("aria-label", "New kernel from a template");
    b.setAttribute("aria-keyshortcuts", "Alt+N");
    b.setAttribute("aria-haspopup", "dialog");
    // DOM order is visual order, so Tab reads the header left to right: after the last of the crumb, its steps nav
    // and the compare chip that is there (chrome.js header() keeps the same rule as they mount).
    const group = ["ksPairSlot", "ksStepsNav", "ksCrumb"].map((id) => document.getElementById(id))
      .find((e) => e && e.parentNode === hdr);
    const equiv = document.getElementById("equiv");
    if (group) group.after(b);
    else if (equiv && equiv.parentNode === hdr) hdr.insertBefore(b, equiv);
    else hdr.appendChild(b);
    b.addEventListener("click", () => newKernel());
    // a visitor's preview shows it too, so they find it; its press asks them to sign in
    const show = () => { b.hidden = !canCreate() && !Panes.preview(); };
    if (window.Panes && Panes.probeStatus) Panes.probeStatus().then(show, show);
    else show();
  }
  // the Source pane's early view (srcearly.js) stands in for the editor until Monaco has loaded, and refuses ⌥N's key
  const isTextTarget = (t) => !!(t && t.closest &&
    t.closest("input, textarea, select, [contenteditable=''], " +
              "[contenteditable='true'], .monaco-editor, .src-early"));
  document.addEventListener("keydown", (e) => {
    if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.code !== "KeyN")
      return;
    if (!canCreate() && !Panes.preview()) return;       // a visitor's Alt+N asks them to sign in, as + New does
    // ⌥N types a dead key on a Mac: never take it from a text field.
    if (MAC && isTextTarget(e.target)) return;
    const open = document.querySelector("dialog[open]");
    if (open && open !== nd) return;
    e.preventDefault();
    e.stopPropagation();
    newKernel();
  }, true);
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", headerButton);
  else headerButton();

  function act(action, row) {
    const r = row || {};
    switch (action) {
      case "archive": return archiveKernel(r.name, r.label, true);
      case "unarchive": return archiveKernel(r.name, r.label, false);
      case "restore-original": return window.KFreshness?.restore(r.name + ".json");
      // "Archive instead" only where the row's own menu offers Archive (a project target or an archived row has none)
      case "delete": return deleteKernel(r.name, r.label,
                                         (r.acts || []).indexOf("archive") >= 0);
      case "project-archive": return archiveProject(r.pid, r.label, true);
      case "project-unarchive": return archiveProject(r.pid, r.label, false);
      case "project-delete": return deleteProject(r.pid, r.label);
      case "category": return setCategory(r.pid, r.label, r.category);
      case "share": return window.KShare && KShare.make(r.name);
      case "new": return newKernel(r);
      default: return null;
    }
  }

  // After the index refresh, reload the imported kernel if it is on screen or still loading.
  // Picking a function in that kernel does not stop the reload. If the page targets another kernel,
  // open the import only if the person has not navigated since the import began.
  async function openKernel(name, versionRow, nav) {
    const file = name + ".json", L = window.AppLive;
    // the version catalog takes the reply's row, or is read again when there is none (an unchanged import's)
    if (L && L.refreshIndex) await L.refreshIndex(null, versionRow || null);
    if (L && L.loadTarget && L.loadTarget() === file) {
      await L.reloadKernel(file);
      return;
    }
    if (nav && KSubject.navigation() !== nav) return;
    if (H.refreshNew) await H.refreshNew();          // the picker, as for a created kernel
    if (nav && KSubject.navigation() !== nav) return;
    if (H.navigate) H.navigate({ project: "scratch", target: name });
  }

  window.KCatalog = Object.assign(API, {
    init: (hooks) => { H = hooks || {}; },
    act, newKernel, openKernel, canCreate, templates, toast, hideToast,
    confirm: confirmDlg, alert: alertDlg,
    archiveKernel, archiveProject, setCategory, deleteKernel, deleteProject,
    stats: () => ({ newOpen: !!(nd && nd.open), busy: ndBusy,
                    selected: ndSel, previewed: ndHover,
                    dialogOpen: !!(dlg && dlg.open),
                    toast: toastEl && !toastEl.hidden ? toastEl.textContent
                      : null }),
  });
})();
