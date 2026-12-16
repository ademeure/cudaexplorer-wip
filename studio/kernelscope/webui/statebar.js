"use strict";
// The state bar (docs/ux/HISTORY_STATE_CONTRACTS.md §1.3; WEBUI_MAP.md "State bar"): one strip under the header, shown
// only when the screen is not simply the working version (look mode, a checkout in flight, an unbuilt-text offer, a
// checkout that could not be undone). It says what the looked state is (age, actor, last step); how it differs is the
// panes' job. The steps nav (#ksStepsNav, `↶ v_8aef ▾ ↷`) is state undo/redo plus the version menu. It owns no state
// beyond what it shows, acts only through KSubject.navigate and AppLive's verbs, and installs two listeners once.

(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // Its shortest unique prefix (vname.js; under node, with no catalog).
  let VN = null;
  const shortId = (v) => {
    if (!v) return "";
    if (!VN) VN = typeof KVName !== "undefined" ? KVName
      : (typeof require === "function" ? require("./vname.js") : null);
    return VN ? VN.short(v) : String(v).slice(0, 10);
  };

  // "3 h older", "2 d newer", "same time" (under a minute); "" when unknown.
  function ageWords(a, b) {
    const ta = Date.parse(a || ""), tb = Date.parse(b || "");
    if (!isFinite(ta) || !isFinite(tb)) return "";
    const d = (tb - ta) / 1000, s = Math.abs(d);
    if (s < 60) return "same time";
    const n = s < 3600 ? Math.floor(s / 60) + " min" : s < 86400
      ? Math.floor(s / 3600) + " h" : Math.floor(s / 86400) + " d";
    return n + (d > 0 ? " older" : " newer");
  }
  // Vs its own parent. No edit counts: on the bar they would read as a difference from the working copy.
  function editWords(desc) {
    const lin = (desc && desc.lineage) || {};
    const fn = typeof lin.function === "string" && lin.function ? lin.function : "";
    const of = fn ? " of " + fn : "";
    switch (lin.kind) {
      case "sass-textedit": return "SASS edit" + of;
      case "inline-sass": return "inline SASS" + of;
      case "sass-patch": return "SASS patch" + of;
      case "kbox-reschedule": return "rescheduled" + of;
      case "compileiq": return "CompileIQ build";
      case "import": return "imported binary";
      case "variant": return "variant" + (lin.base ? " of " + lin.base : "");
      case "source-build": return "source build";
      default: return typeof lin.kind === "string" ? lin.kind.replace(/[-_]/g, " ") : "";
    }
  }
  // "" for none, "unknown", or "local" (naming the one local person says nothing).
  function actorWords(a) {
    const w = typeof a === "string" ? a.replace(/^(human|agent):/, "") : "";
    return w === "unknown" || w === "local" ? "" : w;
  }
  /** PURE: the line about state `desc` beside `ref` (the working state's
   *  descriptor): [its age against it, who made it, its own last step]. It
   *  says what the state IS; the panes show how it differs. */
  function aboutParts(desc, ref, actor, refWord) {
    const age = desc && ref && desc.id !== ref.id ? ageWords(desc.created_at, ref.created_at) : "";
    const vs = refWord ? (age === "same time" ? " as " : " than ") + refWord : "";
    const step = editWords(desc);
    return [age ? age + vs : "",
            actorWords(actor) ? "made by " + actorWords(actor) : "",
            step ? "its last step: " + step : ""].filter(Boolean);
  }

  // "working" paints nothing: the crumb and steps nav name it, and a picked B's chip is in the header.
  function model(subj, look, ctx) {
    if (!subj || !subj.file) return { mode: "none" };
    const c = ctx || {};
    // a Work from here in flight: the state it is making the working copy
    if (c.busy && c.busy.vid)
      return { mode: "busy", vid: c.busy.vid, startedAt: c.busy.startedAt,
               text: "working " + shortId(c.busy.vid) + " · rebuilding…",
               title: "Making " + c.busy.vid + " your working copy: building its " +
                 "source, then applying its SASS edit (if any) again" };
    const u = c.undo || null;
    const steps = !!(u && u.entries && u.entries.length);
    const wdesc = c.workingDesc || null;
    // a reference twin (app_nav.js twinOfFile) is read-only: its kernel's builds make it, from that kernel's source
    const twin = c.twinOf || null;
    const twinWhy = twin ? "This is " + twin + "'s reference. Each build of " + twin + " rebuilds it, so it has " +
      "no working copy of its own: edit " + twin + " instead" : null;
    if (subj.look) {
      const d = (look && look.vid === subj.look) ? look : null;
      const desc = d && d.desc;
      const tc = c.toolchain || null;
      // null when it can. Another nvcc release no longer stands it down: it rebuilds and says how the code differs.
      // A project target comes back from its files (serve/reset_ops.py), so a state that is not a source build cannot.
      const kind = ((desc && desc.lineage) || {}).kind;
      const project = !!(subj.project && subj.project !== "scratch");
      const projectEdit = project && !!kind && kind !== "source-build";
      // Any other target comes back as one <name>.cu (serve/checkout_ops.py _form_refusal), <name> being the
      // target the state was built as (an agent's copy, for a state brought back from it).
      const paths = Array.isArray(c.lookFiles) ? c.lookFiles : [];
      const stem = String(((desc && desc.resources) || {}).original_artifact || subj.file || "")
        .replace(/\.json$/, "");
      const manyFiles = !project && (paths.length > 1 ||
        (paths.length === 1 && paths[0] != null && paths[0] !== stem + ".cu"));
      const noServe = c.servePending ? "the serve's first answer" : "the serve, which has not answered — reload the page once it runs";
      const workWhy = twinWhy || (!c.canWork
        ? "Work from here needs " + noServe
        : projectEdit ? "This state is not a source build of a project target: Work from here brings " +
          "back a project's source builds, so look at the build it was made on"
        : manyFiles ? "This state was built from several files outside a project: Work from here " +
          "brings back one-file kernels and project targets" : null);
      // lookmeasure.js: null when it can, else why not.
      const measureWhy = !c.canWork ? "Measuring needs " + noServe : null;
      return { mode: "look", vid: subj.look, workWhy, steps, measureWhy, newer: c.newer || null, twin,
               measuring: c.measuring || null, measureStartedAt: c.measureStartedAt,
               // a cpu-only server measures nothing, so look mode offers no Measure
               noMeasure: !!c.cpuOnly,
               built: tc && tc.drift ? "built with CUDA " + tc.then : "",
               text: "looking at " + shortId(subj.look) + (twin ? " of " + twin + "'s reference" : "") + " (read-only)",
               title: "A frozen version of " + (twin ? twin + "'s reference" : "this kernel") + ", read-only: " +
                 subj.look +
                 (wdesc && wdesc.id ? " (your working copy is " + wdesc.id + ")" : "") +
                 ". Looking builds nothing and writes no file; your working copy stays as it was.",
               // B2: how it differs from the working copy, in one short line
               about: desc ? aboutParts(desc, wdesc, c.lookActor, "working") : [],
               // ☆/★ for the looked state (bookmarks.js; "" with no serve)
               star: c.starOf ? c.starOf(subj.look) : "" };
    }
    // The vindex's claim first: with a patch stack, the active patch's version, never the stack's base.
    const patch = (look && look.patch) || 0;
    const w = (look && look.working) || null;
    const v = w || subj.version || null;
    const base = { steps, undo: u ? u.undo : null, redo: u ? u.redo : null,
                   newer: c.newer || null, newest: !!c.newestKnown && !c.newer };
    if (twin)
      return Object.assign(base, { mode: "twin", twin, vid: v, patch: 0,
        text: twin + "'s reference (read-only)",
        title: twinWhy + "." + (v ? " Its version on screen is " + v + "." : ""),
        about: ["built from the __ref__ and else blocks in " + twin + "'s source"] });
    // a patch with no catalogued version yet: say the patch, and its base
    const text = patch && !w
      ? "working p" + patch + (subj.version ? " · on " + shortId(subj.version) : "")
      : "working" + (v ? " " + shortId(v) : " copy");
    const title = patch && !w
      ? "Your working copy: SASS patch p" + patch + (subj.version
        ? " on " + subj.version : "") + " (no saved version names the patched build yet)"
      : v ? "Your working copy: the build on screen is " + v
        : "Your working copy (no saved version names this build)";
    // the bar is gone on the working version, a B picked or not: the
    // steps nav names the version, the header's chip carries B
    const rb = c.rebuilt && v && c.rebuilt.state === v ? c.rebuilt : null;
    return Object.assign(base, { mode: "working", vid: patch && !w ? null : v, text, title,
                                 patch: patch && !w ? patch : 0, rebuilt: rb });
  }

  /** PURE: an arrow's tooltip, "↶ s13 · rebuild", with its step and key. */
  function arrowTitle(dir, e) {
    if (!e) return dir === "undo" ? "Nothing to undo" : "Nothing to redo";
    return (dir === "undo" ? "Undo to " : "Redo to ") + e.name + " · " + (e.how === "instant"
      ? "instant" : "rebuild") + (e.label ? " · " + e.label : "") +
      (dir === "undo" ? "  (Ctrl+Alt+Z)" : "  (Ctrl+Alt+Shift+Z)");
  }
  // `vid` is the working copy: the page's claim, or the catalog's own working version. An agent's recompile moves
  // the catalog's and clears the serve's patch stack, while the page's claim can still name the patch it shows.
  function isWorking(A, file, vid) {
    if (!A || !vid) return false;
    return vid === (A.workingVersion ? A.workingVersion() : null) ||
      vid === (A.catalogWorking ? A.catalogWorking(file) : null);
  }
  /** PURE: the newer-version marker's hover. n: {vid, actor, when}. */
  function newerTitle(n) {
    const who = actorWords(n.actor);
    return "newest: " + n.vid + (who ? " · by " + who : "") + (n.when ? " · " + n.when : "") +
      (n.working ? ". It is your working copy now, built after the one on screen. Click to load it."
        : ". Made after your working copy. Click to look at it (read-only); from there, Work from " +
          "here makes it your working copy.");
  }
  // Undo, the version name (it opens the steps menu; at 390 px it is the version control), redo, then the newer
  // mark's slot: an amber dot when a version was made after the working copy became what it is. In look mode the
  // arrows hide.
  // m: {vid, patch, rebuilt, undo, redo, newer, newest}.
  function arrowsHtml(m, look) {
    const btn = (dir) => {
      const e = m[dir];
      return `<button type="button" class="sb-btn sb-arrow sb-${dir}" data-sb="${dir}"` +
        `${e ? "" : " disabled"} title="${esc(arrowTitle(dir, e))}" aria-label="${esc(
          e ? (dir === "undo" ? "Undo to " : "Redo to ") + e.name : arrowTitle(dir, null))}">` +
        `${dir === "undo" ? "↶" : "↷"}</button>`;
    };
    const name = m.vid ? shortId(m.vid) : m.patch ? "p" + m.patch : "working";
    const rb = !look && m.rebuilt && m.rebuilt.from ? m.rebuilt : null;
    const title = (m.vid ? (look ? "Looking at " : "Your working copy: ") + m.vid
                        : "Your working copy" + (m.patch ? ": SASS patch p" + m.patch : "")) +
      (rb ? " · rebuilt from " + rb.from + " source; machine code differs" : "") +
      (!look && m.newest ? " · the newest version" : "") +
      " · steps, versions and compare";
    const list = `<button type="button" class="sb-btn sb-arrow sb-stepsbtn sb-name" data-sb="steps" ` +
      `${m.vid ? `data-vid="${esc(m.vid)}" ` : ""}aria-haspopup="menu" aria-expanded="false" ` +
      `aria-label="${esc("Version " + name + ": your steps, the versions, compare")}" ` +
      `title="${esc(title)}">${esc(name)} ▾</button>`;
    // an amber dot in a slot that is always there: it comes after a History read or mid-session, and the compare
    // chip and + New after it must not move under the pointer
    const n = m.newer && m.newer.vid && m.newer.vid !== m.vid ? m.newer : null;
    const mark = n ? `<button type="button" class="sb-btn sb-newer" data-sb="newer" data-state="${esc(n.vid)}" ` +
      `data-vid="${esc(n.vid)}" aria-label="${esc(n.working ? "Your working copy is newer, " + shortId(n.vid) + ": load it"
        : "A newer version, " + shortId(n.vid) + ": look at it")}" ` +
      `title="${esc(newerTitle(n))}">●</button>` : `<span class="sb-newer sb-newer-none" aria-hidden="true"></span>`;
    return (look ? list : btn("undo") + list + btn("redo")) + mark;
  }

  /** PURE: the bar's HTML for a model ("" = no bar: the working version). */
  function html(m) {
    if (!m || m.mode === "none" || m.mode === "working") return "";
    if (m.mode === "busy")
      return `<span class="sb-chip sb-busy" data-vid="${esc(m.vid)}" title="${esc(m.title)}">` +
        KElapsed.wait(esc(m.text), m.startedAt) + `</span>`;
    const about = (m.about || []).length
      ? `<span class="sb-about" title="${esc(m.about.join(" · "))}">` +
        `${esc(m.about.join(" · "))}</span>` : "";
    // a twin goes back to its kernel, never to a working copy of its own
    const back = m.twin
      ? `<button type="button" class="sb-btn sb-back" data-sb="kernel" data-file="${esc(m.twin)}.json" ` +
        `title="${esc("Open " + m.twin + ", the kernel this reference belongs to")}">Back to ${esc(m.twin)}</button>`
      : `<button type="button" class="sb-btn sb-back" data-sb="back" ` +
        `title="Leave look mode and show your working copy again">Back to working</button>`;
    if (m.mode === "twin")
      return `<span class="sb-chip sb-twinchip" data-vid="${esc(m.vid || "")}" title="${esc(m.title)}">` +
        `<span class="sb-dot" aria-hidden="true">◆</span> ${esc(m.text)}</span>` + about + back;
    const workTitle = m.workWhy || "Make this state your working copy: its source is " +
      "built again and its SASS edit applied again. Your unbuilt edits are saved " +
      "with the state you leave. Undo is in the toast.";
    return `<span class="sb-chip sb-look" data-vid="${esc(m.vid)}" title="${esc(m.title)}">` +
      `<span class="sb-dot" aria-hidden="true">◌</span> ${esc(m.text)}</span>` +
      (m.star || "") + about +
      (m.built ? `<span class="sb-meta sb-drift">${esc(m.built)}</span>` : "") +
      `<button type="button" class="sb-btn sb-work" data-sb="work"` +
      `${m.workWhy ? " disabled" : ""} title="${esc(workTitle)}">Work from here</button>` +
      // run, time or profile THIS state's own frozen build (lookmeasure.js)
      (m.noMeasure ? "" : `<button type="button" class="sb-btn sb-measure" data-wait-label="${/* not a wait: an invisible width measurement. */ "Measuring…"}" data-sb="measure" aria-haspopup="menu" ` +
      `aria-expanded="false"${m.measureWhy || m.measuring ? " disabled" : ""} title="${esc(m.measureWhy ||
        (m.measuring ? "Measuring " + m.vid + ": " + m.measuring + /* not a wait: the tooltip describes the timed action. */ "…"
          : "Measure this state: run, time or profile its own frozen build, on the GPU. " +
            "Your working copy stays as it was; the result is this state's run."))}">` +
      // the busy face is the verb and its clock, and the hover says what it captures, so the button keeps only that
      // face's room: the whole "Measuring… (capturing its Warp timeline)" made "Measure ▾" a 396 px button
      `${m.measuring ? KElapsed.wait("Measuring…", m.measureStartedAt) : "Measure ▾"}</button>`) +
      back;
  }

  // the bookmarks in the menu's order: the tutorial's original first
  function markOrder(marks) {
    const ms = (marks || []).filter((m) => m && m.state);
    const orig = ms.find((m) => m.kind === "original");
    return orig ? [orig].concat(ms.filter((m) => m !== orig)) : ms;
  }

  /** PURE: the "Bookmarks · reset to" rows. marks: [{state, face, when, kind}] (bookmarks.js, yours and the shared
   *  ones); tutorial: the kernel is a shipped tutorial, so "original" is always offered (the server finds or builds
   *  it); working: the state you stand on, whose row resets nothing. */
  // one: a project target's open file, which each bookmark can put back alone. sel: stepsHtml's {shown, mark}, the
  // state on screen and the bookmark that is the menu's one current row (null when another row is)
  function resetRows(marks, tutorial, working, dirty, one, sel) {
    const ms = markOrder(marks);
    const orig = ms.find((m) => m.kind === "original");
    // with unbuilt edits in an editor, even the state you are at is somewhere to go back to
    const at = (state) => !dirty && state === working;
    const shown = sel ? sel.shown : working;
    const current = sel ? sel.mark : ms.find((m) => at(m.state)) || null;
    const rows = [];
    const row = (m, to, face, title) => {
      const here = !!m && at(m.state);
      const cur = !!m && m === current;
      // the menu's one current row says "you are here"; another at your working copy names what it is
      const word = cur ? "you are here" : !here ? "reset" : m.state === shown ? "same as now" : "working";
      return `<button type="button" role="menuitem" class="sb-step sb-st-bm${cur ? " sb-st-here" : ""}" ` +
        `data-act="reset" data-to="${esc(to)}" data-l="${esc(face)}"${here ? ` data-here="1"` : ""}` +
        `${here ? "" : ` title="${esc(title)}"`}>` +
        `<span class="sb-st-k" aria-hidden="true">${cur ? "●" : here ? "" : "↺"}</span>` +
        `<b class="sb-st-n">${esc(face)}</b><span class="sb-st-t">${esc((m && m.when) || "")}</span>` +
        `<span class="sb-st-l"></span><span class="sb-st-tag">${esc(word)}</span></button>`;
    };
    const how = ": it becomes your working copy, where you are now is bookmarked \u201cbefore reset\u201d, " +
      "and Undo goes back";
    if (tutorial || orig)
      rows.push(row(orig, "original", "original", "Reset to the tutorial as shipped (source and launch plans)" + how));
    ms.filter((m) => m !== orig).forEach((m) => {
      rows.push(row(m, m.state, m.face, "Reset to \u2605 " + m.face + how));
      if (one)
        rows.push(`<button type="button" role="menuitem" class="sb-step sb-st-bm sb-st-one" ` +
          `data-act="reset" data-to="${esc(m.state)}" data-l="${esc(m.face)}" data-file="${esc(one)}" ` +
          `title="${esc("Put back only " + one + " as it was at \u2605 " + m.face +
                        "; the project's other files stay as they are")}">` +
          `<span class="sb-st-k" aria-hidden="true">\u21b3</span>` +
          `<b class="sb-st-n">only ${esc(one)}</b><span class="sb-st-t"></span>` +
          `<span class="sb-st-l"></span><span class="sb-st-tag">reset file</span></button>`);
    });
    return rows.length ? `<div class="sb-st-head">Bookmarks · reset to</div>` + rows.join("") : "";
  }

  // A rebuilt-from note first, then your steps newest first, your bookmarks to reset to, the target's versions,
  // History and "Compare with a state…".
  // o: {versions, working, looking, rebuilt, when(iso), since (the working row's "built again 3m ago"), newer, stem,
  //     marks, tutorial, dirty, one (resetRows), mode(vid) (the Split mode that state was built in, app_state.js builtMode)}.
  function stepsHtml(info, clock, looking, o) {
    const opt = o || {};
    const es = (info && info.entries) || [];
    // The menu's one current row (the dot, the band, "you are here") is the state on screen: your step there, else
    // the first bookmark there, else its version. Your undo cursor alone does not make a step current, because a
    // paired agent's or a collaborator's build moves the working state without moving your cursor. In look mode a
    // bookmark row resets, so it is never the current one.
    const look = !!(looking || opt.looking);
    const shown = opt.looking || opt.working;
    const curStep = es.slice().reverse().find((e) => e.state === shown && (look || e.here)) || null;
    const curMark = curStep || look || opt.dirty ? null
      : markOrder(opt.marks).find((m) => m.state === shown) || null;
    const curVer = curStep || curMark ? null : shown;
    // a state built verbatim or quick (verify "off" or "quick") says so, so an undo between it and a proven split build
    // is never silent
    const verbatim = (vid) => {
      const mode = opt.mode ? opt.mode(vid) : "full";
      return mode === "off" ? `<span class="sb-st-vb" title="Built with no sub-expression split (verify &quot;off&quot;): ` +
        `its SASS rows link to statements and lines">statement lines</span>`
        : mode === "quick" ? `<span class="sb-st-vb" title="Built in Quick Split Mode (verify &quot;quick&quot;): its ` +
        `SASS rows link to sub-expressions where one split compile made the same code">quick split</span>` : "";
    };
    const rows = es.map((e, i) => ({ e, i })).reverse().map(({ e, i }) => {
      const ub = e.draft && e.draft.lines > 0
        ? ` <span class="sb-st-ub">+ ${e.draft.lines} unbuilt line${e.draft.lines === 1 ? "" : "s"}</span>`
        : "";
      const cur = e === curStep;
      const tag = cur ? "you are here" : e.state === opt.working ? "working"
        : e.how === "instant" ? "instant" : "rebuild";
      const mark = cur ? "●" : e.here ? "" : (i < info.cursor ? "↶" : "↷");
      // the current row looks at nothing, so its hover would only repeat its name as the raw id: it has none, unless
      // its words are cut (openSteps)
      const tip = cur ? (e.was ? e.state + " came back as this version of " + e.was : "")
        : "Look at " + e.state + (e.was ? " (came back as this version of " + e.was + ")" : "");
      return `<button type="button" role="menuitem" class="sb-step${cur ? " sb-st-here" : ""}" ` +
        `data-state="${esc(e.state)}"${tip ? ` title="${esc(tip)}"` : ""}>` +
        `<span class="sb-st-k" aria-hidden="true">${mark}</span>` +
        `<b class="sb-st-n">${esc(e.name)}</b>` +
        `<span class="sb-st-t">${esc(clock(e.t))}</span>` +
        `<span class="sb-st-l">${esc(e.label || "")}</span>${ub}${verbatim(e.state)}` +
        `<span class="sb-st-tag">${esc(tag)}</span></button>`;
    }).join("");
    const rb = opt.rebuilt && opt.rebuilt.from ? opt.rebuilt : null;
    const when = opt.when || (() => "");
    const vrows = (opt.versions || []).map((v) => {
      const cur = v.id === curVer;
      const working = v.id === opt.working;
      // a row is a look unless it is the working copy; only the current row, the working one and a newer one carry
      // a word
      const tag = cur ? "you are here" : working ? "working" : v.id === opt.newer ? "newer" : "";
      // the label is the kernel's own name for a plain build: it says nothing there
      const label = v.label && v.label !== opt.stem ? v.label : "";
      const since = working && opt.since ? opt.since : "";
      return `<button type="button" role="menuitem" class="sb-step sb-st-ver${cur ? " sb-st-here" : ""}" ` +
        `data-kind="version" data-state="${esc(v.id)}" data-vid="${esc(v.id)}" title="${esc(
          (working ? "Your working copy: " : "Look at ") + v.id + (v.label ? " · " + v.label : "") +
          (since ? " · first built " + when(v.created_at) : ""))}">` +
        `<span class="sb-st-k" aria-hidden="true">${cur ? "●" : ""}</span>` +
        `<b class="sb-st-n">${esc(shortId(v.id))}</b>` +
        `<span class="sb-st-t">${esc(since || when(v.created_at))}</span>` +
        `<span class="sb-st-l">${esc(label)}</span>${verbatim(v.id)}` +
        (tag ? `<span class="sb-st-tag${cur ? "" : " sb-st-" + tag}">${esc(tag)}</span>` : "") + `</button>`;
    }).join("");
    return (rb ? `<div class="sb-st-rebuilt" title="${esc("Rebuilt from " + rb.from +
        "'s source with today's toolchain: its machine code differs from that state's")}">` +
        `rebuilt from <span data-vid="${esc(rb.from)}">${esc(shortId(rb.from))}</span>'s source (today's toolchain)</div>` : "") +
      `<div class="sb-st-head">Your steps · newest first</div>` +
      (rows || `<div class="sb-st-empty">No steps yet: a build or an edit adds one.</div>`) +
      resetRows(opt.marks, opt.tutorial, opt.working, opt.dirty, opt.one, { shown, mark: curMark }) +
      (vrows ? `<div class="sb-st-head">Versions · newest first</div>` + vrows : "") +
      `<button type="button" role="menuitem" class="sb-step sb-st-hist" data-act="history">` +
      `Open History ▸</button>` +
      // a visitor's preview compares with no state (statepair.js)
      (!(typeof window !== "undefined" && window.Panes && window.Panes.preview && window.Panes.preview())
        ? `<button type="button" role="menuitem" class="sb-step sb-st-pair" data-act="pair" ` +
          `title="Pick a state to compare with: every pane then shows its difference">` +
          `Compare with a state${/* not a wait: an action label, input hint or layout measurement. */ "…"} ▸</button>`
        : "");
  }

  /** PURE: the menu's versions, the 30 newest of this target's, plus the one you look at when it is older, so that
   *  the state on screen always has its row. all: AppLive.versions(), oldest first. */
  function menuVersions(all, file, working, looking, aliases) {
    const mine = (all || []).filter((v) => v && v.id && ((v.resources || {}).original_artifact === file ||
      v.id === working || v.id === (aliases || {})[file]));
    const vs = mine.slice().reverse().slice(0, 30);
    const seen = looking && !vs.some((v) => v.id === looking) && (all || []).find((v) => v && v.id === looking);
    return seen ? vs.concat([seen]) : vs;
  }

  /** PURE: the working row's "built again 3m ago" ("" when it last became working when it was made).
   *  s: AppLive.stateSince's {t, built}; rel: an ISO -> "3m ago". */
  function sinceWords(desc, s, rel) {
    const made = Date.parse((desc && desc.created_at) || "") / 1000;
    if (!s || !isFinite(made) || !(s.t - made > 60)) return "";
    const ago = rel(new Date(s.t * 1000).toISOString());
    // beside the "working" tag: "working · since 3m ago" (a Work from here, an undo), else a build of its code
    return ago ? (s.built ? "built again " : "since ") + ago : "";
  }

  if (typeof module === "object" && module.exports)
    module.exports = { model, html, shortId, arrowTitle, arrowsHtml, stepsHtml, resetRows, menuVersions, newerTitle, sinceWords,
                       ageWords, editWords, actorWords, aboutParts };
  if (typeof document === "undefined" || typeof window === "undefined") return;

  let LAST = "";
  let MODEL = null;          // what the bar last painted (model)
  const relTime = (iso) => (window.Breadcrumb && Breadcrumb.relTime ? Breadcrumb.relTime(iso) : "");
  // What the bar shows beside the state.
  let OFFER = null;          // {text, put, dismiss}
  let BROKEN = null;         // {text, name, id}
  // The red bar leads: its button must never scroll out of sight.
  function brokenHtml() {
    if (!BROKEN) return "";
    return (BROKEN.id ? `<button type="button" class="sb-btn sb-repair" data-sb="repair" ` +
        (BROKEN.prev ? `data-vid="${esc(BROKEN.prev)}" ` : "") +
        `title="Put your previous working copy back exactly (checkout_repair)">` +
        `Put ${esc(shortId(BROKEN.prev) || "it")} back</button>` : "") +
      `<span class="sb-broken-msg" title="${esc(BROKEN.text)}">⚠ ${esc(BROKEN.text)}</span>`;
  }
  function extrasHtml(m) {
    let h = "";
    // the offer is the WORKING copy's: put back only there
    if (OFFER && m && m.mode === "working")
      h += `<span class="sb-offer"><span class="sb-offer-msg">${esc(OFFER.text)}</span>` +
        `<button type="button" class="sb-btn sb-put" data-sb="put" title="${esc(OFFER.putTitle ||
          "Put these edits back into the editor (not built)")}">${esc(OFFER.putText || "Put back")}</button>` +
        `<button type="button" class="sb-btn sb-dismiss" data-sb="dismiss" ` +
        `title="Delete these saved edits">Discard</button></span>`;
    return h;
  }
  // Built once, right after the version crumb, so undo and redo stay one click away while the bar is gone.
  function stepsNav() {
    let nav = $("ksStepsNav");
    if (nav) return nav;
    const header = document.querySelector("header");
    if (!header) return null;
    nav = document.createElement("span");
    nav.id = "ksStepsNav";
    nav.className = "sb-nav";
    nav.setAttribute("role", "group");
    nav.setAttribute("aria-label", "Undo, your steps, redo");
    const crumb = $("ksCrumb");
    if (crumb && crumb.parentNode === header) crumb.after(nav);
    else header.appendChild(nav);
    return nav;
  }
  let NAVLAST = "";
  function paintNav(m) {
    const nav = stepsNav();
    if (!nav) return;
    // a checkout's model names no steps: the arrows stay as they are until its state lands
    if (m.mode === "busy") return;
    const show = m.mode === "working" || m.mode === "look" || m.mode === "twin";
    // a twin's steps would move it, so it shows only its versions, as a look does
    const h = show ? arrowsHtml(m, m.mode !== "working") : "";
    nav.hidden = !h;
    if (h === NAVLAST) return;
    const a = document.activeElement;
    const had = a && nav.contains(a) && a.dataset ? a.dataset.sb : null;
    nav.innerHTML = h; NAVLAST = h;
    // the new ▾ says its menu is still open (the HTML writes every opener closed)
    const sb = document.getElementById("sbSteps") && nav.querySelector("[data-sb=steps]");
    if (sb) sb.setAttribute("aria-expanded", "true");
    if (had) {
      // the last undo or redo disables its own arrow, and the other arrow's next Enter would take the step back
      const n = nav.querySelector(`[data-sb="${had}"]`);
      if (n && !n.disabled) n.focus(); else KFocus.rest(nav);
    }
  }
  function paint(detail) {
    const bar = $("ksStateBar");
    if (!bar) return;
    const A = window.AppLive;
    // An undo or redo leaves the header as it is until its state lands, a moment later, and the busy chip names it.
    if (A && A.checkoutBusy && A.checkoutBusy()?.arrow) return;
    const file = detail && detail.file;
    // The name is the state on screen: when an agent rebuilt the working copy under this page, the catalog's claim
    // moved past what the page shows, and that claim is the newer version (its dot). An active patch the catalog
    // names no version for (a text edit whose snapshot failed) is named as the patch, never as its base.
    const claim = A && A.workingVersion ? A.workingVersion() : null;
    const wvid = A && A.workingState ? A.workingState(file) : null;
    const patch = A && A.activePatch ? A.activePatch() : 0;
    const look = (A && A.look ? A.look() : null) ||
      { working: patch && !claim ? null : (wvid || claim), patch };
    const byId = (v) => (v && A && A.versionById ? A.versionById(v) : null);
    const actor = (v) => (v && A && A.stateActor ? A.stateActor(file, v) : null);
    // a version made after the working copy became what it is (app_state.js newerState; undefined: not known yet)
    const nw = file && A && A.newerState ? A.newerState(file) : undefined;
    // the newer version IS the working copy (an agent rebuilt it under this page): its click loads it
    const newer = nw ? Object.assign({}, nw, { actor: actor(nw.vid), when: relTime(nw.created_at),
                                               working: !(A.look && A.look()) && isWorking(A, file, nw.vid) }) : null;
    // the working copy's age is when it last became what it is: a build of an old version's code keeps its old
    // created_at, and the look line would call a state made before that build "newer than working"
    const wd = byId(wvid);
    const ws = wd && A && A.stateSince ? A.stateSince(file, wvid) : null;
    const wdesc = ws && ws.t * 1000 > Date.parse(wd.created_at || "")
      ? Object.assign({}, wd, { created_at: new Date(ws.t * 1000).toISOString() }) : wd;
    const m = model(detail, look, {
      undo: A && A.undoInfo ? A.undoInfo() : null,
      busy: A && A.checkoutBusy ? A.checkoutBusy() : null,
      canWork: !!(A && A.canWork && A.canWork()),
      servePending: !!(A && A.servePending && A.servePending()),
      cpuOnly: !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow()),
      lookFiles: A && A.lookFiles ? A.lookFiles() : null,
      measureStartedAt: window.KLookMeasure?.busy?.()?.startedAt,
      measuring: (() => {
        const b = window.KLookMeasure && KLookMeasure.busy ? KLookMeasure.busy() : null;
        const k = b && (KLookMeasure.KINDS || []).find((x) => x.kind === b.kind);
        return k ? k.busy : null; })(),
      toolchain: A && A.lookToolchain ? A.lookToolchain() : null,
      workingDesc: wdesc,
      newer, newestKnown: nw === null,
      lookActor: detail && detail.look ? actor(detail.look) : null,
      twinOf: file && A && A.twinKernel ? A.twinKernel(file) : null,
      rebuilt: A && A.rebuiltFrom ? A.rebuiltFrom() : null,
      starOf: window.KBookmarks ? (vid) => KBookmarks.barHtml(vid) : null });
    MODEL = m;
    paintNav(m);
    const main = html(m);
    const extras = extrasHtml(m);
    const lead = !main && extras && m.mode === "working"
      ? `<span class="sb-chip sb-working" title="${esc(m.title)}">` +
        `<span class="sb-dot" aria-hidden="true">●</span> ${esc(m.text)}</span>` : "";
    const h = brokenHtml() + lead + main + extras;
    if (h !== LAST) {
      // A repaint must not drop the keyboard: the control that had it gets it back.
      const a = document.activeElement;
      const inBar = !!(a && bar.contains(a));
      // the bookmark's rename box (bookmarks.js keeps what was typed); a box that closed hands over to the name
      const box = inBar && a.classList.contains("bm-name-in");
      const had = inBar ? (a.dataset && a.dataset.sb ? `[data-sb="${a.dataset.sb}"]`
        : box ? ".bm-name-in, .bm-name" : null) : null;
      const caret = box ? [a.selectionStart, a.selectionEnd] : null;
      bar.innerHTML = h; LAST = h;
      // ON THE WORKING VERSION THE BAR IS GONE: no reserved empty row
      bar.hidden = !h;
      const n = had ? bar.querySelector(had) : null;
      if (n && !n.disabled) { n.focus(); if (caret && n.setSelectionRange) n.setSelectionRange(caret[0], caret[1]); }
      // The crumb takes the focus, else (a phone hides it) the steps nav's name: the control has gone or is disabled,
      // as Measure is while it measures.
      else if (inBar && !bar.contains(document.activeElement)) {
        const v = [document.querySelector('#ksCrumb [data-level="version"]'),
                   stepsBtn()]
          .find((x) => x && !x.disabled && x.offsetParent);
        if (v) v.focus({ preventScroll: true });
      }
    }
    bar.classList.toggle("sb-broken", !!BROKEN);
    const on = m.mode === "look";
    bar.classList.toggle("sb-looking", on);
    bar.classList.toggle("sb-twin", !!m.twin);
    document.body.classList.toggle("ks-look", on);
    // the panes that show the frozen build, or a twin, say so in their titles
    [["srcPane", "sbRoSrc"], ["sassPane", "sbRoSass"]].forEach(([pane, id]) => {
      let b = $(id);
      if (!on && !m.twin) { if (b) b.remove(); return; }
      const t = document.querySelector("#" + pane + " .pane-title");
      if (!t) return;
      if (!b) {
        b = document.createElement("span");
        b.id = id;
        b.className = "sb-ro";
        b.textContent = "read-only";
        t.appendChild(b);
      }
      b.title = on ? "The frozen build of " + m.vid + ": nothing here edits or builds"
        : "This is " + m.twin + "'s reference. Each build of " + m.twin + " rebuilds it, so nothing here " +
          "edits or builds it.";
    });
  }

  // Outside the bar, which would clip it.
  let stepsEl = null;
  // The subject the open menu was painted for. The same subject announced again (the SASS on screen arriving after a
  // load or a build paints the function again) keeps the menu open; another kernel, function, version or look closes it.
  const subjectKey = (s) => (s ? JSON.stringify([s.file, s.func, s.version, s.look]) : "");
  let stepsFor = "";
  // the page's one clock (fmt.js), as the offer above the panes and every other stamp read it
  const clock = (t) => (t ? fmtWhenShort(t) : "");
  // The ▾ on the page now: a repaint of the arrows (paintNav) replaces it while its menu is open.
  function stepsBtn() { return document.querySelector("#ksStepsNav [data-sb=steps]"); }
  // Esc and a picked row hand focus back to the ▾ that opened it (XCUT-6), or the keyboard falls to <body>.
  function closeSteps(refocus) {
    const had = !!(stepsEl && stepsEl.contains(document.activeElement));
    if (stepsEl) { stepsEl.remove(); stepsEl = null; }
    const b = stepsBtn();
    if (b) b.setAttribute("aria-expanded", "false");
    if (refocus && had && b) b.focus();
  }
  // unbuilt text in the source or SASS editor for this target
  function unbuilt(file) {
    const wt = window.LiveEdit && LiveEdit.workingTexts ? LiveEdit.workingTexts() : null;
    if (wt && wt.file === file && wt.dirty) return true;
    const SE = window.SassEditor;
    const sub = SE && SE.subject ? SE.subject() : null;
    const se = SE && SE.current ? SE.current() : null;
    return !!(sub && sub.file === file && se && se.dirty);
  }
  function openSteps(anchor) {
    const A = window.AppLive;
    const info = A && A.undoInfo ? A.undoInfo() : null;
    closeSteps();
    stepsEl = document.createElement("div");
    stepsEl.id = "sbSteps";
    stepsEl.className = "sb-steps";
    stepsEl.setAttribute("role", "menu");
    stepsEl.setAttribute("aria-label", "Your steps");
    const cur = window.KSubject ? KSubject.current() : null;
    stepsFor = subjectKey(cur);
    const file = cur && cur.file;
    const all = A && A.versions ? A.versions() : [];
    const al = A && A.aliases ? A.aliases() : {};
    const working = A && A.workingState ? A.workingState(file) : null;
    const versions = menuVersions(all, file, working, cur && cur.look, al);
    const wd = working && A.versionById ? A.versionById(working) : null;
    const nw = A && A.newerState ? A.newerState(file) : null;
    const ws = wd && A.stateSince ? A.stateSince(file, working) : null;
    const since = ws ? sinceWords(wd, ws, relTime) : "";
    // newest first by when each was last made: the working row by its last build (app_nav.js does the same)
    const made = (v) => (v.id === working && since ? ws.t * 1000 : Date.parse(v.created_at || "")) || 0;
    versions.sort((x, y) => made(y) - made(x));
    // where a reset can go: your bookmarks and the shared ones (bookmarks.js), on a serve that can build
    const K = window.KBookmarks;
    const canReset = !!(A && A.canWork && A.canWork() && A.resetTo);
    const marks = canReset && K && K.list ? K.list(file).map((m) => ({
      state: m.state, kind: m.kind, face: m.label || (K.face ? K.face(m) : shortId(m.state)),
      when: m.t ? clock(m.t) : "" })) : [];
    stepsEl.innerHTML = stepsHtml(info, clock, !!(cur && cur.look), {
      versions, working, looking: cur && cur.look || null,
      rebuilt: !(cur && cur.look) && A && A.rebuiltFrom ? A.rebuiltFrom() : null,
      when: relTime, newer: nw ? nw.vid : null, stem: String(file || "").replace(/\.json$/, ""), since,
      marks, tutorial: canReset && !!(A.isTutorial && A.isTutorial(file)), dirty: unbuilt(file),
      mode: A && A.builtMode ? A.builtMode : null,
      // a project target: each bookmark can put back just the open file
      one: canReset && cur && cur.project && cur.project !== "scratch" && A.activeSourceFile
        ? A.activeSourceFile() : null });
    document.body.appendChild(stepsEl);
    if (window.KChrome && KChrome.menuKeys) KChrome.menuKeys(stepsEl, stepsBtn, () => closeSteps());
    const r = anchor.getBoundingClientRect();
    const w = stepsEl.offsetWidth;
    stepsEl.style.left = Math.max(8, Math.min(r.left, window.innerWidth - w - 8)) + "px";
    stepsEl.style.top = (r.bottom + 4) + "px";
    // A bookmark row that resets names the bookmark whole in its hover. One you are at, and the current step, have
    // nothing to explain, so only when their words are cut (statebar.css) does the hover carry them whole, which never
    // repeats what shows.
    stepsEl.querySelectorAll(".sb-st-bm[data-here], .sb-st-here:not([title])").forEach((b) => {
      const cut = [...b.querySelectorAll(".sb-st-n, .sb-st-l")].filter((n) => n.scrollWidth > n.clientWidth + 1);
      if (cut.length) b.title = cut.map((n) => n.textContent).join(" · ");
    });
    anchor.setAttribute("aria-expanded", "true");
    const first = stepsEl.querySelector(".sb-st-here") || stepsEl.querySelector(".sb-step");
    if (first) first.focus();
  }
  function pickStep(el) {
    const cur = window.KSubject ? KSubject.current() : null;
    closeSteps(true);
    if (!cur || !cur.file) return;
    if (el.dataset.act === "history") {
      if (window.AppLive && AppLive.revealPane) AppLive.revealPane("history", true);
      return;
    }
    if (el.dataset.act === "reset") {
      // one click: the server bookmarks where you are, then goes there (serve/reset_ops.py)
      const A = window.AppLive;
      if (!el.dataset.here && A && A.resetTo)
        A.resetTo(cur.file, el.dataset.to, el.dataset.l || null, el.dataset.file || null);
      return;
    }
    if (el.dataset.act === "pair") {
      // After this click settles, or statepair.js reads it as a click outside its menu.
      if (window.KPair && KPair.pick) setTimeout(() => KPair.pick(), 0);
      return;
    }
    const vid = el.dataset.state;
    const A = window.AppLive;
    // a version row: the working one goes back to working, any other looks
    if (el.dataset.kind === "version") {
      const working = A && A.workingState ? A.workingState(cur.file) : null;
      if (vid === working) { if (cur.look) back(); return; }
      KSubject.navigate({ file: cur.file, kernel: cur.func || null, look: vid });
      return;
    }
    const info = A && A.undoInfo ? A.undoInfo() : null;
    const here = info && info.entries.find(e => e.here);
    // where you stand is the working copy; any other step opens read-only
    if (here && here.state === vid) {
      if (cur.look) back();
      return;
    }
    KSubject.navigate({ file: cur.file, kernel: cur.func || null, look: vid });
  }
  document.addEventListener("keydown", (e) => {
    if (stepsEl && e.key === "Escape") { e.preventDefault(); e.stopImmediatePropagation(); closeSteps(true); }
  }, true);
  document.addEventListener("kscope:subject", (e) => { if (subjectKey(e.detail) !== stepsFor) closeSteps(true); });
  document.addEventListener("kscope:palette-open", () => closeSteps(true));

  function back() {
    const cur = window.KSubject ? KSubject.current() : null;
    if (!cur || !cur.file) return;
    KSubject.navigate({ file: cur.file, kernel: cur.func || null, look: null });
  }

  // The settled subject only: the prepare phase has not rendered yet.
  document.addEventListener("kscope:subject", (e) => {
    const d = e && e.detail;
    if (!d || d.phase === "prepare") return;
    paint(d);
  });
  const repaint = () => paint(window.KSubject ? KSubject.current() : null);
  // A new catalog can lengthen a name on screen (vname.js).
  document.addEventListener("kscope:vnames", repaint);

  // One element, built on first use.
  let toastEl = null, toastTimer = null, toastRun = null, toastText = "";
  function toast(text, opts) {
    const o = opts || {};
    toastText = String(text);
    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.id = "sbToast";
      toastEl.setAttribute("role", "status");
      toastEl.setAttribute("aria-live", "polite");
      document.body.appendChild(toastEl);
    }
    toastRun = o.action ? o.action.run : null;
    toastEl.className = "sb-toast" + (o.kind ? " sb-toast-" + o.kind : "");
    // o.title: the detail behind a short line, on hover
    toastEl.innerHTML = `<span class="sb-toast-msg"${o.title ? ` title="${esc(o.title)}"` : ""}>${esc(text)}</span>` +
      (o.action ? `<button type="button" class="sb-toast-act" title="${esc(
        o.action.title || "")}">${esc(o.action.label)}</button>` : "") +
      `<button type="button" class="sb-toast-x" aria-label="Dismiss">✕</button>`;
    // o.busy: the line is a wait (a performance.now() start), with its clock running until the next toast replaces it
    if (o.busy != null && window.KElapsed) KElapsed.show(toastEl.querySelector(".sb-toast-msg"), esc(text), true, o.busy);
    toastEl.hidden = false;
    clearTimeout(toastTimer);
    // With an action it stays until dismissed: a 10 s timer took the button away mid-read. A plain line goes after 6 s.
    if (o.busy == null && (o.ms || !o.action)) toastTimer = setTimeout(hideToast, o.ms || 6000);
  }
  // What the one slot holds, so a caller can wait rather than replace an action (dlready.js's download notices).
  function toastState() {
    const open = !!toastEl && !toastEl.hidden;
    return { open, action: open && !!toastRun, text: open ? toastText : "" };
  }
  function hideToast() {
    clearTimeout(toastTimer);
    toastRun = null;
    if (toastEl) toastEl.hidden = true;
  }

  document.addEventListener("click", (e) => {
    const t = e.target;
    if (stepsEl) {
      const st = t && t.closest ? t.closest("#sbSteps .sb-step") : null;
      if (st) { pickStep(st); return; }
      const inside = t && t.closest && (t.closest("#sbSteps") ||
                                        t.closest("#ksStepsNav [data-sb=steps]"));
      if (!inside) closeSteps();
      else if (t.closest("#ksStepsNav [data-sb=steps]")) { closeSteps(); return; }
    }
    if (t && t.closest && toastEl && toastEl.contains(t)) {
      if (t.closest(".sb-toast-act")) {
        const run = toastRun;
        hideToast();
        if (run) run();
      } else if (t.closest(".sb-toast-x")) hideToast();
      return;
    }
    const b = t && t.closest ? t.closest("#ksStateBar [data-sb], #ksStepsNav [data-sb]") : null;
    if (!b || b.disabled) return;
    const act = b.dataset.sb;
    const A = window.AppLive;
    if (act === "back") back();
    else if (act === "kernel") {
      const cur = window.KSubject ? KSubject.current() : null;
      KSubject.navigate({ file: b.dataset.file, kernel: (cur && cur.func) || null, look: null });
    }
    else if (act === "newer") {
      // a look, never a switch: Work from here there makes it the working copy. A newer version that IS the
      // working copy (an agent rebuilt it under this page) loads the working copy itself, never a read-only look.
      const cur = window.KSubject ? KSubject.current() : null;
      const vid = b.dataset.state;
      if (!cur || !cur.file || !vid) return;
      if (!cur.look && isWorking(A, cur.file, vid) && A.reloadKernel) A.reloadKernel(cur.file);
      else KSubject.navigate({ file: cur.file, kernel: cur.func || null, look: vid });
    }
    else if (act === "undo" || act === "redo") { if (A && A.undoStep) A.undoStep(act); }
    else if (act === "steps") openSteps(b);
    else if (act === "measure" && window.KLookMeasure) {
      if (document.getElementById("sbMeasure")) KLookMeasure.close(); else KLookMeasure.open(b);
    }
    else if (act === "work" && A && A.workFromHere) A.workFromHere();
    else if (act === "put" || act === "dismiss") {
      const o = OFFER;
      OFFER = null;
      repaint();
      if (o) (act === "put" ? o.put : o.dismiss)();
    } else if (act === "repair" && BROKEN && A && A.repairCheckout)
      A.repairCheckout(BROKEN.name, BROKEN.id);
  });

  window.KStateBar = { model, html, shortId, back, repaint, toast, toastState, hideToast, sinceWords,
    // why the bar's Work from here cannot make look `vid` the working copy now, or null when it can
    workWhy: (vid) => (MODEL && MODEL.mode === "look" && vid && MODEL.vid === vid ? MODEL.workWhy
                       : "the state bar shows no look of " + vid),
    openSteps: () => { const b = stepsBtn();
                       if (b && !b.disabled) openSteps(b); },
    closeSteps,
    // "Unbuilt edits from 12:58 · [Put back] [Discard]" (null clears it; not "Restore", which sat beside the notice's
    // "Restore original" and meant the opposite)
    offer: (o) => { OFFER = o || null; repaint(); },
    offering: () => !!OFFER,
    // the red bar of a checkout that could not be undone (null clears it)
    broken: (b) => { BROKEN = b || null; repaint(); } };
})();
