"use strict";
// Freshness, rebuild and restore use the same controls for every catalog item.
(() => {
  const rows = new Map();
  let running = null;
  // A rebuild's refusal is about one item: its notice says it while that item is as the rebuild left it, and a build,
  // a rebuild of that item or a new reason drops it (a refusal shown on every kernel stayed after the person had moved
  // on). Each refused item keeps its own.
  const notes = new Map();   // file -> {text, state}
  let dirtyWired = false;
  const $ = (id) => document.getElementById(id);
  const currentFile = () => window.AppLive?.artifact()?.file;
  const sassDirty = () => !!window.SassEditor?.hasUnappliedChanges?.();
  const dirty = () => !!(window.LiveEdit?.isDirty() || sassDirty());
  // Typing is the Source pane's (its Build button says so): it never makes an item stale or counts toward a rebuild,
  // and only a rebuild pressed while typing builds the typed text (run).
  const sourceDirty = (file) => file === currentFile() && !window.AppLive?.look() && !!window.LiveEdit?.isDirty();
  // The rebuilt item is on screen, clean, and no navigation is taking the page elsewhere: its new version loads.
  const shown = (file) => file === currentFile() && (window.AppLive?.loadTarget?.() ?? file) === file && !dirty();
  // With Your Modal GPU on, the person's own GPU runs every build, so the arch the serve judged against its own GPU
  // is judged again against theirs (kboxlink.js, boundary.js ownGpu); the serve's other reasons stand.
  const ARCH = "arch_changed";
  function judged(r) {
    const B = window.Boundary, gt = B?.ownGpu?.(), want = gt && B.canonArch(B.archOfGpu(gt));
    // a starting kernel with an arch of its own is never out of date for a GPU (starting_kernels.py own_arch)
    if (!want || !r.freshness || r.own_arch) return r;
    const reasons = (r.freshness.reasons || []).filter((x) => x.code !== ARCH);
    if (r.arch && B.canonArch(r.arch) !== want)
      reasons.push({ code: ARCH, text: "It was built for another GPU architecture." });
    return Object.assign({}, r, { freshness: Object.assign({}, r.freshness, { stale: reasons.length > 0, reasons }) });
  }
  // A kernel that keeps an arch of its own (the serve's own_arch: a starting kernel's `arch`) that no GPU of this
  // server, nor the person's own, can run: it builds and can be edited here, but it never runs here, so it is marked
  // that way and never "outdated", as the megakernels were. A server with no GPU at all says nothing, and neither does
  // a CPU-only server (its catalog is its compile targets) or a compile-only one for another arch, or for an arch its
  // compiler no longer names, because their builds may not reach the kernel's arch; the Run line says why.
  function elsewhere(r) {
    const B = window.Boundary, C = window.KBoundaryCatalog, gpus = B?.catalog?.()?.gpus;
    if (!r?.own_arch || !r.arch || !C || !Array.isArray(gpus) || !gpus.length || B.cpuOnly?.()) return null;
    const only = B.compileOnly?.(), arches = B.compileArches?.() || [];
    if (only && C.canonArch(only) !== C.canonArch(r.arch)) return null;
    if (arches.length && !arches.some((a) => C.canonArch(a) === C.canonArch(r.arch))) return null;
    const runs = (a) => C.archAccepts(a, r.arch);
    if (gpus.some((g) => g && g.selectable !== false && runs(g.sm_arch))) return null;
    const own = B.ownGpu?.();
    if (own && runs(B.archOfGpu(own))) return null;
    const gpu = C.gpuWordForArch(r.arch), arch = C.canonArch(r.arch);
    const what = gpu === arch ? `an ${arch} GPU` : `${/^[aefhilmnorsx]/i.test(gpu) ? "an" : "a"} ${gpu} (${arch})`;
    return { gpu, chip: `${gpu} only · compile here`,
      title: `It builds and can be edited here, but this build runs only on ${what}, and none is offered here.` };
  }
  let last = null;
  // the files elsewhere() marks and the badge each shows ("B200 only", or "edited" over it, with its hover), as the
  // menus were last drawn: when rows were first adopted, or marks last changed
  let awayDrawn = null;
  const awayMarks = () => [...rows.values()].filter((r) => elsewhere(r)).map((r) => {
    const b = badge(r.file);
    return [r.file, b?.text, b?.title].join(" ");
  }).join("\n");
  function adopt(subjects) {
    if (!dirtyWired && window.LiveEdit?.onDirty) {
      dirtyWired = true;
      LiveEdit.onDirty(() => { paint(); refreshPicker(); });
      document.addEventListener("kscope:compile-state", () => paint());
      // The GPU catalog says which GPUs this server offers (elsewhere), and it can land after the menus are drawn. When
      // the kernels it marks change, the kernel menus are drawn again from the list the page holds (app_nav.js): the
      // native select once it loses focus, and an open picker once a row menu or category form in it has closed (a
      // repaint closed the form and lost its typing).
      window.Boundary?.onCatalog?.(() => {
        paint();
        if (awayDrawn === null) return;              // a held catalog calls back at once, before any rows: adopt draws
        const away = awayMarks();
        if (away === awayDrawn) return;
        awayDrawn = away;
        document.dispatchEvent(new CustomEvent("kscope:gpu-marks"));   // app_nav.js draws the menus again
      });
      KSettings.on("layout.differsNotice", () => paint());
      // Your Modal GPU on or off, or another GPU of theirs: the same rows, judged again
      // (a turn later, so the GPU chip has taken the change first)
      const again = () => setTimeout(() => { if (last) adopt(last); });
      document.addEventListener("kscope:kbox-gpu", again);
      // Another server GPU or where: the serve judged each row's arch against the old GPU, so its rows are read
      // again (re-judging the old rows kept "built for another GPU architecture" after a switch to a B200).
      document.addEventListener("kscope:gpu-changed", (ev) => setTimeout(async () => {
        const kept = last;
        Panes.readChanged("subjects", ev);
        let got = null;
        try { got = await window.AppLive?.refreshSubjects?.(); } catch (e) { got = null; }
        // a failed read adopts no rows: the old ones, judged again, stand, unless another read has adopted rows
        // since
        if (!got && kept && last === null) adopt(kept);
      }));
    }
    last = subjects;
    rows.clear();
    for (const r of subjects?.scratch || []) rows.set(r.file,
      judged(Object.assign({ scope: "scratch" }, r, { version_id: r.build_version_id || r.version_id || null })));
    for (const p of subjects?.projects || []) for (const t of p.targets || []) {
      const file = t.artifact_name + ".json", base = rows.get(file);
      for (const r of rows.values()) if (r.variant && r.base === base?.kernel)
        r.scope = p.id;
      rows.set(file, judged(Object.assign({ scope: p.id, file }, t)));
    }
    // a read of the rows alone draws no menu, so marks it changes are drawn again as a catalog change's are, once the
    // read's own adoption (archive, tags, tutorials: app_nav.js adoptSubjects) has finished
    const away = awayMarks();
    if (awayDrawn !== null && away !== awayDrawn)
      setTimeout(() => document.dispatchEvent(new CustomEvent("kscope:gpu-marks")));
    awayDrawn = away;
    paint();
  }
  // The stale items that a rebuild would help, in one scope or in all of them.
  function items(scope) {
    return [...rows.values()].filter(r => r.freshness?.stale && !broken(r) && (!scope || r.scope === scope));
  }
  // A build behind only the person's own saved edits. Their own edit is never called stale or out of date, so its
  // badge reads "edited" and its notice says the reason alone; a build behind for any other reason (another
  // KernelScope, changed compiler settings, another GPU) is "outdated", as its notice starts "Out of date".
  const ownEdit = (fresh) => !!fresh?.stale && !!fresh.reasons?.length && fresh.reasons.every(x => x.code === "source_changed");
  function badge(file) {
    const r = rows.get(file);
    // an edit that does not compile is never called stale; the notice says why
    if (broken(r)) return { text: "error", kind: "stale", title: brokenReason(r).text };
    if (r?.freshness?.stale) return { text: ownEdit(r.freshness) ? "edited" : "outdated", kind: "stale", title: text(file) };
    // the picker's badge column holds two words; the notice says the rest (paint)
    const away = elsewhere(r);
    if (away) return { text: away.gpu + " only", kind: "elsewhere", title: away.title };
    if (r?.demo?.differs) return { text: "differs", kind: "differs", title: differs(r.demo) };
    return null;
  }
  function text(file) {
    return (rows.get(file)?.freshness?.reasons || []).map(r => r.text).join(" ");
  }
  // A copy of a tutorial whose built source is not today's shipped text, edited or not (the serve's demo_state). It is
  // the person's own and never "out of date", so the notice says it in these plain words and a neutral colour.
  const differs = (demo) => `Your copy differs from the ${demo.kind === "tutorial" ? "tutorial" : "demo"}'s original.`;
  // Restore is also the way back from saved text that will not build (a failed build leaves it saved), so it shows
  // on a tutorial copy whose saved source is ahead of its build too.
  const restorable = (r) => !!r?.demo && (r.demo.differs || !!r.freshness?.reasons?.some(x =>
    x.code === "source_changed" || x.code === "edit_does_not_compile"));
  // A saved edit that failed to compile has nothing to run. The serve's reason says so in
  // the words the gate line uses; a rebuild would only fail again, so it is not offered or counted.
  const brokenReason = (r) => r?.freshness?.reasons?.find(x => x.code === "edit_does_not_compile");
  const broken = (r) => !!brokenReason(r);
  // The gate line (launchpaint.js) says it, with its own Restore, while the page holds that build's error itself.
  const gateSays = (file) => {
    const ce = window.LiveEdit?.compileError?.();
    return !!ce && ce.file === file && !ce.sourceChanged && ce.kind !== "inline-sass";
  };
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  let painted = null;
  function refreshPicker() { window.Picker?.refresh(); }
  const stateOf = (file) => JSON.stringify([rows.get(file)?.version_id ?? null, rows.get(file)?.freshness ?? null]);
  // A kernel that is not open has no notice on screen (Restore original from the picker's ⋯ restores any kernel), so
  // its refusal says so once in a toast, or the rebuild would end with no word.
  function refuse(file, text) {
    if (!file || !text) return;
    notes.set(file, { text, state: stateOf(file) });
    if (file !== currentFile())
      window.KStateBar?.toast(`${file.replace(/\.json$/, "")} did not rebuild: ${text}`, { kind: "bad" });
  }
  // A rebuild disables the notice's buttons, so the keyboard rests on the notice while it runs (paint). After it, the
  // keyboard goes back to the pressed button, or rests on what is left around it when the button went with the notice.
  const pressedNotice = () => (document.activeElement?.closest("#ksNotices button") || null);
  function givePressedBack(button) {
    const at = document.activeElement;
    if (!button || (at !== document.body && at !== $("buildFreshness"))) return;
    if (button.checkVisibility() && !button.disabled) button.focus({ preventScroll: true });
    else if (at === document.body || !at.checkVisibility()) KFocus.rest(button);
  }
  function noteFor(file) {
    const n = notes.get(file);
    if (n && n.state !== stateOf(file)) notes.delete(file);
    return notes.get(file)?.text || "";
  }
  function paint(file) {
    const f = file || currentFile();
    // the rebuilt item's new version is on its way to the screen: its row changes in that frame, not before (land)
    if (running && running.held === f) return;
    const row = rows.get(f), stale = !!row?.freshness?.stale, copy = !!row?.demo?.differs, said = noteFor(f);
    const txt = $("buildFreshnessText"), host = $("buildFreshness");
    if (!host || !txt) return;
    // The notice's row under the header exists only while it shows, with no empty row reserved for it: for a
    // stale build, a copy that differs from its tutorial's original, and a rebuild's refusal. It follows the built
    // state the serve reports, so typing never adds or drops it, and Restore waits while there is typed text (run
    // would refuse it). A rebuild's progress, clock and cancel are the busy chip's (KBusy), from any kernel, so the
    // notice keeps its words while one runs and only its buttons wait.
    const warn = said || (broken(row) ? (gateSays(f) ? "" : brokenReason(row).text)
      : ownEdit(row?.freshness) ? text(f)
      : stale ? ("Out of date: " + text(f).replace(/^[A-Z]/, (c) => c.toLowerCase())).trim() : "");
    // the copy's line is a fact, not a warning, so a person may hide it for good (its ✕, Settings › Layout)
    const calm = !said && copy && KSettings.get("layout.differsNotice") ? differs(row.demo) : "";
    const away = elsewhere(row);
    host.hidden = !(warn || calm || away);
    const html = [away && `<span class="ks-elsewhere" title="${esc(away.title)}">${esc(away.chip)}</span>`,
      warn && esc(warn), calm && `<span class="ks-calm">${esc(calm)}</span>`].filter(Boolean).join(" ");
    if (painted !== html) { txt.innerHTML = html; painted = html; }
    const rebuild = $("rebuildItem"), restore = $("restoreOriginal"), hide = $("hideDiffers");
    rebuild.hidden = !stale || broken(row);
    restore.hidden = !restorable(row) || sourceDirty(f);
    hide.hidden = !calm;
    rebuild.disabled = restore.disabled = !!running;
    const had = document.activeElement;
    if ([rebuild, restore, hide].includes(had) && (had.disabled || had.hidden)) KFocus.rest(host);
    rebuild.onclick = () => run(row, null, true);
    restore.onclick = () => run(row, "restore");
    // the line goes with the ✕, so the keyboard rests where the line was (KFocus.rest walks up past the hidden host)
    hide.onclick = () => { KSettings.set("layout.differsNotice", false); KFocus.rest(host); };
  }
  // The busy line's chip and the top bar's sweep (busy.js): a rebuild's clock and its stop, from any kernel.
  function busy(job, original, key = "rebuild") {
    return window.KBusy?.begin(key, { op: original === "restore" ? "restore original" : key, t0: job.startedAt,
      title: () => job === running ? `Rebuilding ${job.file.replace(/\.json$/, "")}` : "", alive: () => job === running,
      cancel: cancelRun, cancelling: () => job.cancelled });
  }
  async function cancelRun() {
    const job = running;
    if (!job || job.cancelled) return;
    job.cancelled = true;
    window.KBusy?.update("rebuild", {});
    paint();
    await Panes.httpPost("api/cancel", { cancel_id: job.id }, { kscopeProfile: false });
  }
  // The new version names itself once its working state settles (kscope:working, which the crumb's version face
  // follows), a moment after it loads: the row waits for that, so it changes in the frame the version does.
  const working = (file) => new Promise((resolve) => {
    const done = () => { document.removeEventListener("kscope:working", on); clearTimeout(cap); resolve(); };
    const on = (e) => { if (e.detail?.file === file) done(); };
    const cap = setTimeout(done, 2000);
    document.addEventListener("kscope:working", on);
  });
  // A rebuild that went through lands: the lists refresh, and the rebuilt item's new version loads while it is still
  // on screen. While it loads, the item's notice waits (job.held, paint), so the notice changes in the frame the
  // version does.
  async function land(job, row, reply) {
    Panes.readChanged("subjects");
    try {
      await AppLive.refreshSubjects({ kscopeProfile: false });
      await AppLive.refreshIndex(null, null, { kscopeProfile: false });
      // asked again: the person may have moved on or started an edit while the lists refreshed
      if (job.held === row.file && shown(row.file)) {
        const named = working(row.file); await AppLive.reloadKernel(row.file); await named;
        window.LiveEdit?.clearCompileError?.();
        const kept = reply.rebuilt?.[0]?.kept_draft;
        if (kept) window.AppLive?.offerKept?.(row.file, kept);
      }
    } finally { job.held = null; }
    paint();
    if (row.scope !== "scratch") document.dispatchEvent(new CustomEvent("kscope:project-built", {
      detail: { project: row.scope, target: row.id, name: row.artifact_name, kscopeProfile: false },
    }));
  }
  // Rebuilds one item: the open kernel's notice (Rebuild, Restore original), the picker's ⋯ Restore original, or the
  // gate line's. A refusal is the item's own, which its notice says, or a toast for a kernel that is not open.
  // `allowEdit` lets the notice's Rebuild build the text typed in the Source pane.
  async function run(row, original, allowEdit) {
    if (running || !row) return;
    const pressed = pressedNotice();
    if (row.file === currentFile() && dirty()) {
      if (allowEdit && sourceDirty(row.file) && !sassDirty()) {
        const job = { startedAt: performance.now(), id: "rebuild-" + crypto.randomUUID(), file: row.file, cancelled: false };
        running = job; notes.delete(row.file);
        // An edit's rebuild is the Source pane's build, so it takes that op's slot while the slot is free: the build
        // is then one op on the chip whose stop is this job's (the build's request carries its cancel id). A build's
        // own entry presses the open kernel's [cancel], which another kernel's line does not have.
        const tok = window.KBusy?.list().some(e => e.key === "build") ? null : busy(job, original, "build");
        paint();
        try {
          const result = await LiveEdit.recompile({ buildOnly: true, launch: { cancel_id: job.id } });
          if (result?.ready) await result.ready;
          if (!result?.ok && !job.cancelled) refuse(row.file, result?.error || "The rebuild could not finish.");
          Panes.readChanged("subjects");
          await AppLive.refreshSubjects();
          await AppLive.refreshIndex();
        } finally { running = null; if (tok) window.KBusy.end("build", tok); paint(); refreshPicker(); givePressedBack(pressed); }
        return;
      }
      refuse(row.file, "Build or save your current edit first."); paint(); return;
    }
    const job = { startedAt: performance.now(), id: "rebuild-" + crypto.randomUUID(), file: row.file, cancelled: false,
      held: null };
    running = job; busy(job, original);
    notes.delete(row.file);
    paint();
    try {
      const req = {
        items: [{ name: row.file.replace(/\.json$/, ""), version_id: row.version_id || null }],
        ...(original ? { original } : {}), cancel_id: job.id,
      };
      // the rebuild names the person's Split mode where the serve's rebuild takes one, because a rebuild naming none
      // keeps the mode the kernel was last built in (serve/look_measure.py kept_verify)
      if (window.LiveEdit?.splitModeBodyFor) await LiveEdit.splitModeBodyFor("rebuild", req);
      const res = await Panes.httpPost("api/rebuild", req, { kscopeProfile: false });
      if (res.json?.ok) {
        // held from the reply on, so the notice changes when the new version shows
        if (shown(row.file)) job.held = row.file;
        await land(job, row, res.json);
      } else if (!job.cancelled) {
        // a cancel is the person's own: it says nothing more
        refuse(row.file, res.json?.error || "The rebuild could not finish.");
      }
    } catch (e) {
      if (!job.cancelled) refuse(row.file, e.message || "The rebuild could not finish.");
    } finally { running = null; window.KBusy?.end("rebuild"); paint(); refreshPicker(); givePressedBack(pressed); }
  }
  window.KFreshness = { adopt, badge, text, paint, items,
    // the Project pane's chips and save line use the same rule (project.js ownEdit)
    ownEdit,
    // the picker's ⋯ "Restore original" (app_nav.js scratchRow, catalog.js act)
    canRestore: (file) => restorable(rows.get(file)),
    restore: (file) => { const r = rows.get(file); if (restorable(r)) return run(r, "restore"); },
    // the gate line's Restore original (launchpaint.js) on a tutorial copy: the typed text is the build that failed,
    // which the serve saved and Restore keeps as a draft, so the editor lets it go first
    tutorial: (file) => !!rows.get(file)?.demo,
    restoreFailed: (file) => {
      const r = rows.get(file);
      if (!r?.demo || !gateSays(file)) return;
      window.LiveEdit?.dropWorkingEdits?.(file);
      return run(r, "restore");
    },
    cancel: cancelRun };
})();
