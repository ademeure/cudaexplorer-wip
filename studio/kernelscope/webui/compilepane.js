// The one compiler-settings pane: it edits the kernel's build record (launch_spec.json "build",
// docs/LAUNCH_SETTINGS.md): fast math, max regs, the compiler, extra flags and defines, one record per target. ftz/div/sqrt/fma were
// always extra_flags tokens and show there. Not here on purpose: the target arch (the header GPU, or the SM picker
// beside Build, docs/KBOX_BOUNDARY.md §4), the "writes as" name (a dispatch decision), and forced unroll (edited beside
// the editor it rewrites, #edUnrollSrc, though hydrated and copied from here). The SM picker's CUDA choice is this
// card's compiler (CompilePane.setCompiler). Static markup hydrated on paint; one document
// listener; every record change dispatches kscope:build-record.

// window.KCudaPick: the compiler picker's choices, shared by the Compiler card below and a compile-only preview's
// picker beside Build (liveedit.js paintGuestCompiler). A value is the compiler, "auto", "nvcc" or "nvrtc", on the
// pinned CUDA release, or "nvcc@13.0" and "nvrtc@13.0" for another release's first compile (status cuda_releases,
// serve/validate.py; the serve refuses auto on another release). A build record and a guest build leave out what is
// the default: auto, and the pinned release.
window.KCudaPick = (function () {
  const NAMES = { auto: "CUDA", nvcc: "NVCC", nvrtc: "NVRTC" };
  const compilerOf = (v) => (v === "nvcc" || v === "nvrtc") ? v : null;
  const label = (v) => { const [name, cuda] = v.split("@"); return (NAMES[name] || name) + (cuda ? " " + cuda : ""); };
  // a value -> {compiler, cuda}, each null where it is the default
  function parts(v, pinned) {
    const [name, cuda] = String(v || "auto").split("@");
    return { compiler: compilerOf(name), cuda: cuda && cuda !== pinned ? cuda : null };
  }
  // a build record's {compiler, cuda} -> the value it shows as
  const valueOf = (b, pinned) => ((b && b.compiler) || "auto") + (b && b.cuda && b.cuda !== pinned ? "@" + b.cuda : "");
  // Show value `v` in `sel`. A value with no option (a record naming a release status does not list, or status not
  // read yet) gets one of its own, so the picker never shows a blank.
  function show(sel, v) {
    if (sel.options && ![...sel.options].some((o) => o.value === v)) sel.add(new Option(label(v), v));
    sel.value = v;
  }
  // Fill `sel` from status's cuda_releases block, keeping its value: the pinned release's three choices, then nvcc and
  // NVRTC of each other release, newest first. A release this server lacks stays listed, disabled, in a group "Not
  // installed" at the end (a word on each would widen the picker past its card's other controls), with the serve's
  // reason as its title. -> the pinned release, or null, leaving `sel` alone, for a block it cannot read.
  function fill(sel, cr) {
    if (!cr || !cr.pinned || !Array.isArray(cr.releases)) return null;
    const pinned = cr.pinned, value = sel.value;
    sel.textContent = "";
    sel.add(new Option("CUDA " + pinned, "auto"));
    sel.add(new Option("NVCC " + pinned, "nvcc"));
    sel.add(new Option("NVRTC " + pinned, "nvrtc"));
    const others = cr.releases.filter((r) => r && r.release && r.release !== pinned)
      .sort((a, b) => b.release.localeCompare(a.release, undefined, { numeric: true }));
    let missing = null;
    for (const r of others) for (const name of ["nvcc", "nvrtc"]) {
      const o = new Option(label(name + "@" + r.release), name + "@" + r.release);
      if (r.installed) { sel.add(o); continue; }
      o.disabled = true;
      o.title = r.why || "";
      if (!missing) { missing = document.createElement("optgroup"); missing.label = "Not installed"; }
      missing.appendChild(o);
    }
    if (missing) sel.appendChild(missing);
    if (value) show(sel, value);
    return pinned;
  }
  return { parts, valueOf, show, fill };
})();

(function () {
  const body = $("compilerBody");
  if (!body || !window.Panes) return;

  let NAME = null;           // the artifact whose record is shown
  let REC = null;            // /api/launch_spec read (the record, resolved)
  let LIVE = false;          // the serve answered /api/status
  const READS = Panes.latest();   // the latest record read wins; a save and a move supersede it too
  let WRITE = null;          // one write; subsequent reads wait for its result
  let QUEUED = null;         // {event, cap, form?}: an edit committed while WRITE is out; it saves next
  let BOUNCED = null;        // a queued edit refused while its kernel is shown: {name, vals, error, field}
  let LOAD_ERROR = null;
  let HYDRATE_ALL = false;   // next paint hydrates the focused field too: true, or {id: value} of the fields a save sent
  // The controls hold an edit the record does not (refused or unparseable): LiveEdit asks pending() and refuses in
  // words rather than build the saved settings under the new ones on screen.
  let REFUSED = null;        // null | {error, field}
  let PINNED = null;         // the pinned CUDA release, once status names it (paintReleases)
  let RELEASES_SHOWN = "";   // the status cuda_releases block the compiler picker's options were last built from


  async function postJson(op, body, extra) {
    let t;
    try { t = await Panes.httpPost("api/" + op, body || {}, extra); }
    catch (e) { return { ok: false, error: String(e.message || e) }; }
    if (!t.sent) return { ok: false, stage: "unreachable", error: "server unreachable" };
    if (t.parsed && t.json && t.json.ok && t.json.name !== body.name)
      return { ok: false, stage: "protocol", error: "build record reply names another kernel" };
    return t.parsed ? t.json : { ok: false, stage: "protocol", error: "bad reply" };
  }

  // always: the input changes the SASS at any arch (an nvcc flag); without it the listener compares the resolved arch first.
  function announceSassInput(what, always) {
    try {
      document.dispatchEvent(new CustomEvent("kscope:sass-input", {
        detail: { what: what, always: !!always } }));
    } catch (e) { /* a listener threw; not this pane's business */ }
  }
  function announceRecord() {
    try { document.dispatchEvent(new CustomEvent("kscope:build-record")); }
    catch (e) { /* ditto */ }
  }

  // null for scratch.
  function projectSiblings(name) {
    const S = window.KSubject && KSubject.subjects ? KSubject.subjects() : null;
    if (!name || !S || !Array.isArray(S.projects)) return null;
    for (const p of S.projects) {
      const ts = Array.isArray(p.targets) ? p.targets : [];
      if (!ts.some((t) => t && t.artifact_name === name)) continue;
      return { project: p.id, names: ts.map((t) => t && t.artifact_name)
        .filter((n) => n && n !== name) };
    }
    return null;
  }

  // The register cap is the only one: fast math is the record's policy, not a token.
  function ownerOf(tok) {
    const mrr = /^--?maxrregcount=(\d+)$/.exec(String(tok));
    return mrr ? ["lxRegs", mrr[1]] : null;
  }
  function structuredValues(extra) {
    const vals = {};
    for (const tok of extra || []) {
      const own = ownerOf(tok);
      if (own) vals[own[0]] = own[1];
    }
    return vals;
  }

  // Quoting groups one argv token; nothing is expanded or run by a shell.
  function parseFlags(text) {
    const out = [];
    let token = "", quote = null, started = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (c === "\\" && quote !== "'") {
        if (++i === text.length) throw new Error("flags end with an unfinished escape");
        if (quote === '"' && !/["\\$`\n]/.test(text[i])) token += "\\";
        if (text[i] !== "\n") { token += text[i]; started = true; }
      } else if (quote) {
        if (c === quote) quote = null; else token += c;
      } else if (c === "'" || c === '"') {
        quote = c; started = true;
      } else if (/\s/.test(c)) {
        if (started) out.push(token);
        token = ""; started = false;
      } else { token += c; started = true; }
    }
    if (quote) throw new Error("flags have an unclosed " + quote + " quote");
    if (started) out.push(token);
    return out;
  }
  function formatFlags(flags) {
    return flags.map((token) => /^[\w@%+=:,./-]+$/.test(token) ? token
      : "'" + token.replace(/'/g, "'\\''") + "'").join(" ");
  }
  const capOf = (flags) => structuredValues(flags).lxRegs || "";
  // Editing changes only the cap's last occurrence; other tokens keep their order and repeats.
  function withCap(flags, value) {
    if (!value) return flags.filter((flag) => !ownerOf(flag));
    let last = -1;
    flags.forEach((flag, i) => { if (ownerOf(flag)) last = i; });
    const token = "-maxrregcount=" + value;
    if (last >= 0) flags[last] = token; else flags.push(token);
    return flags;
  }
  function composeExtra(changed, f) {
    const flags = parseFlags(String(f.vals.lxFlags || ""));
    if (changed === "lxRegs") return withCap(flags, String(f.vals.lxRegs || "").trim());
    // Typing that began before the record's cap changed (Tab out of Max registers, then type before its save came
    // back) never saw that cap: carry the record's. A cap edited in the text itself wins.
    if (!f.rec) return flags;
    const recCap = capOf(f.rec.build && f.rec.build.extra_flags);
    let shownCap;
    try { shownCap = capOf(parseFlags(f.flagsShown)); } catch (e) { shownCap = recCap; }
    return recCap !== shownCap && capOf(flags) === shownCap ? withCap(flags, recCap) : flags;
  }
  function flagsOrError(changed) {
    try { return composeExtra(changed, form()); }
    catch (e) {
      refuse(e.message, "lxFlags");
      return null;
    }
  }

  // nvcc and the server take 1..255: the field says so, not a server refusal about a flag never typed.
  const REGS_WHY = "max registers must be a whole number from 1 to 255 (or empty for auto)";
  // The stored value is never the user's error (an operator may allow any cap), so only typed values are checked. A
  // number field holding junk reads "" with validity.badInput: that is not "auto".
  let regsHydrated = "";
  let flagsShown = "";       // the Extra flags text the pane last wrote into the field
  function regsValid(f) {
    f = f || form();
    if (f.regsBad) return false;
    const v = String(f.vals.lxRegs || "").trim();
    if (!v || v === f.regsHydrated) return true;
    return /^[1-9][0-9]{0,2}$/.test(v) && +v <= 255;
  }
  // one field marked at a time: the one the refusal came from
  const FIELDS = ["lxRegs", "lxFlags", "lxDefines"];
  function markField(id) {
    for (const f of FIELDS) {
      const el = $(f);
      if (!el || !el.setAttribute) continue;
      if (f === id) el.setAttribute("aria-invalid", "true");
      else el.removeAttribute("aria-invalid");
      const note = f === "lxRegs" ? null : $(f + "Note");
      if (note) note.hidden = true;
    }
    regsMark(id === "lxRegs" && !regsValid());
  }
  // the Max registers field's own state, as the user types
  function regsMark(bad) {
    const el = $("lxRegs");
    if (el && el.setAttribute) {
      if (bad) el.setAttribute("aria-invalid", "true");
      else if (!(REFUSED && REFUSED.field === "lxRegs")) el.removeAttribute("aria-invalid");
    }
    const note = fieldNote("lxRegs");
    if (note) { note.hidden = !bad; note.textContent = bad ? REGS_WHY : ""; }
  }
  // The inline message under a field, created once (Max registers' beside the fast math note in its section, the
  // others under their hint); a paint only fills it.
  function fieldNote(id) {
    let n = $(id + "Note");
    if (n || !document.createElement) return n;
    const anchor = $(id === "lxRegs" ? "lxFastNote" : id + "Hint");
    if (!anchor || !anchor.parentNode) return null;
    n = document.createElement("div");
    n.id = id + "Note"; n.className = "cp-note"; n.hidden = true;
    n.setAttribute("role", "alert");
    anchor.parentNode.insertBefore(n, id === "lxRegs" ? anchor : anchor.nextSibling);
    return n;
  }
  function refuse(error, field) {
    REFUSED = { error: String(error), field: field || null };
    markField(field || null);
    // A refused field says why right under it, where a docked pane has it in view with the field, so the card's head
    // does not say it a second time. Max registers fills its own note as the user types.
    const note = field ? fieldNote(field) : null;
    if (note && field !== "lxRegs") { note.textContent = String(error); note.hidden = false; }
    const said = !!note && !note.hidden && note.textContent === String(error);
    $("lxBuildStatus").textContent = said ? "not saved" : "not saved: " + error;
    // The field now holds the refused words, so the box under it says what stays saved.
    if (field === "lxDefines" && REC?.build?.defines?.length) $("lxDefinesResolved")?.classList.remove("cp-samedefs");
  }
  function settle() { REFUSED = null; markField(null); window.LiveEdit?.cardSettled?.(); }

  // build.defines, the channel recompile and source_preprocessed read (serve/launch_spec.py). Input tokens NAME or
  // NAME=value -> the {NAME: value} sugar the server validates (clang_setup.validate_defines), or {error}. A bare NAME is
  // {NAME: ""} (defined to 1).
  function parseDefines(text) {
    const nameValue = /^([A-Za-z_][A-Za-z0-9_]*)(?:=(.*))?$/;
    // Object.create(null): __proto__ is a valid macro name and must be an own property, not a prototype setter that drops it.
    const obj = Object.create(null);
    const toks = String(text == null ? "" : text).split(/\s+/).filter(Boolean);
    for (const tok of toks) {
      const m = nameValue.exec(tok);
      if (!m) return { error: "bad define " + JSON.stringify(tok) +
        " (want NAME or NAME=value)" };
      obj[m[1]] = (m[2] == null) ? "" : m[2];
    }
    return { obj: obj };
  }
  // the stored token list -> the one-line display form (NAME or NAME=value,
  // space-separated), the mirror of formatFlags for defines.
  function formatDefines(tokens) {
    return (tokens || []).join(" ");
  }
  // {skip:true} without a defines field, {error} for a bad NAME, else {value: obj
  // null} (null clears).
  function definesEdit(f) {
    f = f || form();
    if (!("lxDefines" in f.vals)) return { skip: true };
    const r = parseDefines(f.vals.lxDefines);
    if (r.error) return { error: r.error };
    return { value: Object.keys(r.obj).length ? r.obj : null };
  }

  // on = fast_math (the product default), off = normal ("default" is the older spelling).
  function policyOf(f) { return (f || form()).vals.lxFastMath ? "fast_math" : "normal"; }
  function policyOn(pol) { return !pol || pol === "fast_math"; }

  // Null before a kernel opens: the blank document's placeholder name "live" is no kernel, and a read of its build
  // record started a lane worker for nothing. Only this pane skips the placeholder, because the launch pane's
  // plan read of it is what holds the save line's first ask until the kernel's plan is read.
  function viewerName() {
    const LE = window.LiveEdit;
    return (LE && LE.artifactName && (!LE.mainDocKey || LE.mainDocKey())) ? LE.artifactName() : null;
  }

  async function loadRecord() {
    const name = NAME, ask = READS.begin();
    LOAD_ERROR = null;
    $("lxBuildStatus").textContent = "";
    REC = null; paint();
    if (!name || !LIVE) { announceRecord(); return; }
    // A→B→A must not read A before its earlier save (or an edit queued behind it) landed.
    while (WRITE) await WRITE;
    if (!ask.live()) return;
    // a twin shows its kernel's record, which is what each build of the kernel rebuilds the twin with
    const r = await postJson("launch_spec", { name: twinOf() || name, source_hints: false },
                             { signal: ask.signal });
    if (!ask.live()) return;
    REC = (r && r.ok) ? r : null;
    LOAD_ERROR = REC ? null : (r && r.error) || "refused";
    $("lxBuildStatus").textContent = LOAD_ERROR ? "not loaded: " + LOAD_ERROR : "";
    paint();
    // A queued edit refused meanwhile goes back in its field, marked, as a refused save leaves it.
    const b = BOUNCED;
    BOUNCED = null;
    if (b && b.name === name && REC) {
      for (const id of Object.keys(b.vals)) {
        const el = $(id);
        if (el && el.type === "checkbox") el.checked = b.vals[id]; else if (el) el.value = b.vals[id];
      }
      refuse(b.error, b.field);
    }
    announceRecord();
  }

  // The previous subject's values must not survive into the next.
  function clearControls() {
    const ae = document.activeElement;
    if (ae && body.contains(ae) && ae.blur) ae.blur();
    $("lxFastMath").checked = true;
    $("lxRegs").value = ""; $("lxFlags").value = ""; regsHydrated = ""; flagsShown = "";
    if ($("lxDefines")) $("lxDefines").value = "";
    if ($("lxCompiler")) $("lxCompiler").value = "auto";
    settle();
    $("lxBuildStatus").textContent = "";
  }

  function follow() {
    const name = viewerName();
    // The same target: a look began or ended, so only the enabling is redrawn.
    if (name === NAME) { paint(false); return; }
    // An edit queued behind a save keeps its own copy of the fields (cleared below) and saves to its own kernel.
    if (QUEUED && NAME && !QUEUED.form) QUEUED.form = form();
    NAME = name; REC = null;
    clearControls();
    HYDRATE_ALL = true;
    paint();
    loadRecord();
  }

  // In look mode the build record is the working copy's, so nothing here writes it.
  const looking = () => !!(window.KSubject && KSubject.looking && KSubject.looking());
  // Nor for a kernel's reference twin (AppLive.twinKernel), which its kernel's builds build with the kernel's
  // settings, so the serve refuses a write to the twin's record (part_of_kernel). `twinOf` is that kernel, else "".
  const twinOf = () => (NAME && window.AppLive && AppLive.twinKernel ? AppLive.twinKernel(NAME) : null) || "";
  const frozen = () => looking() || !!twinOf() || !!imported();
  const twinWhy = (k) => "This is " + k + "'s reference. Each build of " + k + " rebuilds it with the same " +
    "settings, so change them on " + k + ".";
  const LOOK_WHY = "Looking at an earlier state: these are your working copy's settings, read-only here. " +
    "Back to working, in the state bar, changes them.";
  // An imported cubin's import record, else null: nothing here compiles it, so the card shows what its build note
  // says ptxas ran with and what each kernel uses, read-only, in place of a build record.
  const imported = () => (typeof DATA !== "undefined" && DATA && DATA.origin === "import" && DATA.import) || null;
  function importBuild(imp) {
    const n = imp.build_note || {};
    return n.options != null ? [n.tool || "ptxas", n.version, ...String(n.options).split(/\s+/)].filter(Boolean).join(" ")
      : "no ptxas build note" + (n.why ? ": " + n.why : "");
  }
  function importWhy(imp) {
    const ks = (Array.isArray(imp.kernels) ? imp.kernels : []).map((k) => k.symbol + ": " +
      (k.registers != null ? k.registers + " registers" : "registers unknown") +
      (Array.isArray(k.setmaxnreg) ? " at launch, " + k.setmaxnreg.join(" to ") + " after setmaxnreg" : "") +
      (k.smem_static != null ? ", " + k.smem_static + " B static shared" : ""));
    return "An imported cubin, built elsewhere: its build note's options, read-only, since nothing here compiles " +
      "it." + (ks.length ? " " + ks.join("; ") + "." : "");
  }
  // Why the card is read-only, said once under the resolved line, or "".
  const frozenWhy = () => (looking() ? LOOK_WHY : twinOf() ? twinWhy(twinOf())
    : imported() ? importWhy(imported()) : "");
  const valueOf = (el) => el && (el.type === "checkbox" ? el.checked : el.value);
  // The fields as a save reads them, with what they were shown against (the record, the flags text the pane wrote).
  function form() {
    const vals = {};
    for (const id of ["lxFastMath", "lxCompiler", ...FIELDS]) if ($(id)) vals[id] = valueOf($(id));
    const el = $("lxRegs");
    return { name: NAME, rec: REC, vals: vals, flagsShown: flagsShown, regsHydrated: regsHydrated,
             regsBad: !!(el && el.validity && el.validity.badInput) };
  }
  // A save's body from a form, or {error, field}.
  function compose(changed, f) {
    if (!regsValid(f)) return { error: REGS_WHY, field: "lxRegs" };
    let flags;
    try { flags = composeExtra(changed, f); } catch (e) { return { error: e.message, field: "lxFlags" }; }
    const de = definesEdit(f);
    if (de.error) return { error: de.error, field: "lxDefines" };
    const build = { nvcc_policy: policyOf(f), extra_flags: flags };
    // null clears; skip leaves the key out so a DOM without the field never touches stored defines.
    if (!de.skip) build.defines = de.value;
    // auto on the pinned release is sent only to clear a stored choice, so a save that never touched it keeps its
    // body; the compiler and its release go together. A DOM without the field never touches the stored choice.
    if ("lxCompiler" in f.vals) {
      const pick = pickParts(f.vals.lxCompiler), had = (f.rec && f.rec.build) || {};
      if (pick.compiler || pick.cuda || had.compiler || had.cuda) Object.assign(build, pick);
    }
    return { body: { name: f.name, build: build } };
  }
  const idOf = (event) => event && event.target && event.target.id;
  const textCap = () => { try { return capOf(parseFlags($("lxFlags").value)); } catch (e) { return null; } };
  // The next save sends every field; only the cap's own change composes it into the flags, so a queued cap stays
  // through later edits, unless the flags text then sets its own cap: the later edit wins.
  function queue(event) {
    const id = idOf(event);
    if (QUEUED && QUEUED.cap != null && id !== "lxRegs" && !(id === "lxFlags" && textCap() !== QUEUED.cap)) return;
    QUEUED = { event: event || {}, cap: id === "lxRegs" ? textCap() : null };
  }
  // After a write: the queued edit saves now; one whose kernel left the screen saves from its own copy.
  function drain() {
    if (!QUEUED) return;
    const next = QUEUED;
    QUEUED = null;
    if (next.form) saveAway(next); else save(next.event);
  }
  // The write in flight came back for a kernel no longer shown, or a reload began: the queued edit saves now, from
  // its own copy (or, on a reload, the fields), against the record that reply brought; the reload's read waits.
  function moved(name, r, sent) {
    if (!QUEUED) return;
    if (!QUEUED.form) {
      if (name !== NAME) { QUEUED = null; return; }
      if (r && r.ok && sent && "lxFlags" in sent) flagsShown = sent.lxFlags;
      QUEUED.form = form();
    }
    const q = QUEUED;
    QUEUED = null;
    saveAway(q, r && r.ok && r.name === q.form.name ? r : null);
  }
  const buildKey = (rec) => JSON.stringify(rec && rec.build ? [rec.build.nvcc_policy || null,
    rec.build.extra_flags || [], rec.build.defines || [], rec.build.compiler || null, rec.build.cuda || null] : null);
  const pickParts = (v) => KCudaPick.parts(v, PINNED);
  // The picker's options from status's cuda_releases, rebuilt only when that block changes.
  function paintReleases(st) {
    const sel = $("lxCompiler"), cr = st && st.cuda_releases;
    if (!sel || !sel.add || !cr) return;
    const key = JSON.stringify(cr);
    if (key === RELEASES_SHOWN) return;
    const pinned = KCudaPick.fill(sel, cr);
    if (pinned) { RELEASES_SHOWN = key; PINNED = pinned; }
  }
  // A queued edit whose kernel left the screen: its own write, from the copy follow() kept. A later read of that
  // kernel waits for it.
  async function saveAway(q, rec) {
    const f = rec ? Object.assign({}, q.form, { rec: rec }) : q.form;
    const c = compose(idOf(q.event), f);
    if (c.error) return;
    const prev = WRITE;
    const pending = WRITE = (async () => { if (prev) await prev; return postJson("launch_spec", c.body); })();
    const r = await pending;
    if (WRITE === pending) WRITE = null;
    if (r && r.ok) {
      if (r.name === NAME && buildKey(r) !== buildKey(f.rec)) announceSassInput("build inputs", true);
    } else if (c.body.name === NAME) {
      const id = idOf(q.event);
      BOUNCED = { name: NAME, vals: f.vals, error: (r && r.error) || "refused", field: FIELDS.includes(id) ? id : "lxFlags" };
    }
    drain();
  }
  async function save(event) {
    if (!NAME || !LIVE || !REC || frozen()) return;
    // One write at a time. The fields stay live while it is out (disabling them dropped the focus Tab had just
    // moved to the next field), so an edit committed meanwhile saves right after it.
    if (WRITE) { queue(event); return; }
    const changed = idOf(event);
    const f = form(), sent = f.vals;
    const c = compose(changed, f);
    if (c.error) { refuse(c.error, c.field); return; }
    const name = NAME, ask = READS.now(), body = c.body;
    // A blur with no edit must not fire the auto chain.
    const before = buildKey(REC);
    KElapsed.show($("lxBuildStatus"), "saving…", true, performance.now());
    const pending = WRITE = postJson("launch_spec", body);
    paint();
    const r = await pending;
    if (WRITE === pending) WRITE = null;
    // The subject moved or reloaded mid-save: the reply describes what is no longer shown.
    if (name !== NAME || !ask.live()) { moved(name, r, sent); return; }
    if (r && r.ok) {
      // This reply is newer than any read in flight: supersede the reads, or a slower one repaints the replaced flags.
      READS.cancel();
      REC = r; settle(); $("lxBuildStatus").textContent = "saved";
      if (buildKey(REC) !== before) announceSassInput("build inputs", true);
      // Hydrate from the saved record (the ordered flags and their structured controls must agree), every field not
      // typed in since: a queued edit's field keeps it and saves next, over the rest as the reply has them.
      HYDRATE_ALL = sent;
      // The record now holds what that text sent, so a cap the user has seen there is no longer unseen.
      if ("lxFlags" in sent) flagsShown = sent.lxFlags;
      announceRecord();
    }
    // Fast math is a switch the server always takes, so a refusal after it is the flags line it re-sent.
    else refuse((r && r.error) || "refused",
                FIELDS.includes(changed) ? changed : "lxFlags");
    paint(!!(r && r.ok));
    drain();
  }

  // Each target keeps its own record.
  async function applyToSiblings() {
    if (!NAME || !LIVE || !REC || WRITE || frozen()) return;
    const sib = projectSiblings(NAME);
    if (!sib || !sib.names.length) return;
    const flags = flagsOrError();
    if (!flags) return;
    if (!regsValid()) { refuse(REGS_WHY, "lxRegs"); return; }
    const name = NAME, ask = READS.now();
    // The control, not REC: the source header saves straight to /api/launch_spec, so REC can be one edit behind.
    const u = $("edUnrollSrc");
    const de = definesEdit();
    if (de.error) { $("lxBuildStatus").textContent = "not applied: " + de.error; return; }
    const build = { nvcc_policy: policyOf(),
                    extra_flags: flags,
                    unroll: (u && u.value) || null };
    if (!de.skip) build.defines = de.value;
    // every target takes this one's choice and release, auto on the pinned release (null, null) included
    if ($("lxCompiler")) Object.assign(build, pickParts($("lxCompiler").value));
    KElapsed.show($("lxBuildStatus"), "applying…", true, performance.now());
    let n = 0, bad = null;
    const pending = WRITE = (async () => {
      for (const name of sib.names) {
        const r = await postJson("launch_spec", { name: name, build: build });
        if (r && r.ok) n += 1; else bad = (r && r.error) || "refused";
      }
    })();
    paint();
    await pending;
    if (WRITE === pending) WRITE = null;
    if (name !== NAME || !ask.live()) { moved(name, null); return; }
    $("lxBuildStatus").textContent = "applied to " + n + " other target" +
      (n === 1 ? "" : "s") + (bad ? " — one refused: " + bad : "");
    // an edit made while the batch was out saves now, over fields left as typed
    paint(QUEUED ? false : undefined);
    drain();
  }

  function paint(hydrate) {

    const sub = $("cpSubject");
    // the crumbs above name the kernel and its project, so the line speaks only when there is no kernel
    if (sub) {
      sub.textContent = NAME ? "" : "no kernel selected";
      sub.hidden = !!NAME;
    }
    body.classList.toggle("cp-none", !NAME);
    // Hydrate all but the field being edited: an async read must not blank it, and an un-hydrated control would compose stale values.
    if (REC && !WRITE && hydrate !== false) {
      const all = HYDRATE_ALL;
      HYDRATE_ALL = false;
      // After a save, every field still holding what it sent refills, focused or not (Tab moved the focus on).
      const mine = (el) => all === true
        || (all && el.id in all ? valueOf(el) === all[el.id] : el !== document.activeElement);
      const put = (id, v) => {
        const el = $(id);
        if (el && mine(el)) el.value = v;
      };
      // No policy compiles with fast math; "default" is the older opt-out spelling.
      const fm = $("lxFastMath");
      if (fm && mine(fm))
        fm.checked = policyOn(REC.build && REC.build.nvcc_policy);
      const extra = (REC.build && REC.build.extra_flags) || [];
      const vals = structuredValues(extra);
      put("lxRegs", vals.lxRegs || "");
      const cs = $("lxCompiler");
      if (cs && mine(cs)) KCudaPick.show(cs, KCudaPick.valueOf(REC.build, PINNED));
      regsHydrated = vals.lxRegs || "";
      const ft = $("lxFlags");
      if (ft && mine(ft)) ft.value = flagsShown = formatFlags(extra);
      // the Defines panel hydrates from the stored token list, the same
      // non-active-field rule as every control above
      if ($("lxDefines"))
        put("lxDefines", formatDefines((REC.build && REC.build.defines) || []));
      // The record is the truth of the next build, so hydrate the source header's control too.
      // ...but a visitor's compile-only build has no record: their own pick stays (app_source.js guestUnroll)
      const guest = typeof guestUnroll === "function" ? guestUnroll() : null;
      const uv = guest !== null ? guest : (REC.build && REC.build.unroll)
        || (REC.build && REC.build.unroll1 ? "none_all" : "");
      const u = $("edUnrollSrc");
      if (u && u !== document.activeElement) u.value = uv;
      if (typeof repaintUnrollSource === "function") repaintUnrollSource();
      // The refused edit was replaced by the record's value.
      if (REFUSED && (all || !REFUSED.field || $(REFUSED.field) !== document.activeElement))
        settle();
    }
    const flags = resolvedFlags();
    // nothing compiles an import, so its card shows the build note alone, not this serve's switches
    const card = $("cpCard");
    if (card) card.classList.toggle("cp-import", !!imported());
    // What a build receives (the op's resolution or published default), never a client-side guess.
    const res = $("lxResolved");
    if (res) {
      // read-only (look mode, a twin), the flags still show, muted, and the note under them says why
      const text = !NAME ? "" : !LIVE ? "compiler settings require the live server"
        : !REC ? (LOAD_ERROR ? "build record unavailable" : "loading the build record…")
        : flags.length ? formatFlags(flags) : "(no flags: NVCC's own defaults)";
      // One unbreakable span per argument, so a line wraps between flags, never inside one.
      if (imported()) res.textContent = importBuild(imported());
      else if (REC && flags.length && res.appendChild && document.createElement) {
        res.textContent = "";
        flags.forEach((flag, i) => {
          if (i) res.appendChild(document.createTextNode(" "));
          const tok = document.createElement("span");
          tok.className = "cp-tok";
          tok.textContent = formatFlags([flag]);
          res.appendChild(tok);
        });
      } else KElapsed.show(res, KElapsed.escape(text), !!(NAME && LIVE && !REC && !LOAD_ERROR));
      res.classList.toggle("cp-muted", !REC || !flags.length || frozen());
    }
    // The stored set is the launch_spec tier; absent is the default. Per-build overrides (MCP) are not shown here.
    const dres = $("lxDefinesResolved");
    if (dres) {
      const dtoks = REC && REC.build && REC.build.defines;
      const definesText = !NAME ? "" : !LIVE ? "preprocessor defines require the live server"
        : !REC ? (LOAD_ERROR ? "build record unavailable" : "loading the build record…")
        : (Array.isArray(dtoks) && dtoks.length) ? formatDefines(dtoks)
        : "(no defines)";
      KElapsed.show(dres, KElapsed.escape(definesText), !!(NAME && LIVE && !REC && !LOAD_ERROR));
      dres.classList.toggle("cp-muted", !REC || !(Array.isArray(dtoks) && dtoks.length) || frozen());
      // The field already says what is saved, so the box shows only when it holds other words: a refused Defines
      // edit (refuse above), or the read-only and loading states. Another field's refusal leaves this section as it was.
      dres.classList.toggle("cp-samedefs", !!(NAME && LIVE && REC && !(REFUSED && REFUSED.field === "lxDefines")));
    }
    // Named, not spelled: the real argv also carries the proof tree's include links. The arch follows the header GPU.
    // Only a read-only state's reason takes a line under the command, and the usual words are the command's hover,
    // so this tab wastes no vertical space.
    const note = $("lxResolvedNote");
    if (note) {
      const own = REC && Array.isArray(REC.nvcc_flags), why = frozenWhy();
      note.textContent = why || (!REC ? "" : (own ? "" : "Default settings. ") +
        "Build adds GPU arch, lineinfo, includes and file paths.");
      note.hidden = !why;
      if (res) res.title = why ? "" : note.textContent;
    }
    // The flags win over the switch, so the switch alone would misstate the build.
    const fast = $("lxFastNote");
    if (fast) {
      const extra = (REC && REC.build && REC.build.extra_flags) || [];
      const back = !!REC && !policyOn(REC.build && REC.build.nvcc_policy)
        && extra.includes("--use_fast_math");
      fast.hidden = !back;
      fast.textContent = back ? "The extra compiler configuration keeps fast math enabled." : "";
    }
    const sib = NAME ? projectSiblings(NAME) : null;
    const all = $("lxBuildAll");
    if (all) {
      all.style.display = (sib && sib.names.length) ? "" : "none";
      if (sib && sib.names.length) all.textContent = "apply to all " +
        (sib.names.length + 1) + " targets of " + sib.project;
    }
    // .cp-foreign controls live in this tab but own their enabling. A write in flight holds the buttons only. Copy waits
    // for flags: with none it put an empty string on the clipboard and said "copied".
    const copy = $("lxCopy"), copyHadFocus = !!copy && copy === document.activeElement;
    body.querySelectorAll("input, select, button")
      .forEach((el) => {
        if (el.closest && el.closest(".cp-foreign")) return;
        el.disabled = !NAME || !LIVE || !REC || frozen() || (!!WRITE && el.tagName === "BUTTON") ||
          (el === copy && !flags.length);
      });
    if (copyHadFocus && copy.disabled && window.KFocus) KFocus.rest(copy.parentElement);
    // a hydrated record, a save or another kernel reaches the agent's table once the fields show it
    if (window.KSettings && KSettings.paneChanged) CARD_ROWS.forEach((r) => KSettings.paneChanged(r[1]));
  }

  // The card's fields and the source header's forced unroll as KSettings pane rows (docs/SETTINGS.md "Adding a
  // setting"). They are per-kernel build settings the agent may change. A set puts the value in the field and commits
  // it through the field's own change path (save, or the unroll select's change handler), so the next build uses it
  // exactly as if the person had typed it. A value the card would refuse is refused before the field changes.
  // [field id, setting id, label, type, default, help, options]
  const CARD_ROWS = [
    // the picker's enabled options, which status's CUDA releases fill (paintReleases)
    ["lxCompiler", "compiler.compiler", "Compiler", "select", "auto",
      "The CUDA option builds a file with no includes and no host code with NVRTC, anything else with NVCC. " +
      "Another CUDA release runs the first compile alone; every later step stays on the pinned release.",
      () => { const s = $("lxCompiler"); return s && s.options ? [...s.options].filter((o) => !o.disabled)
        .map((o) => ({ v: o.value, l: o.textContent })) : [{ v: "auto", l: "CUDA" }]; }],
    ["lxFastMath", "compiler.fastMath", "Fast math", "bool", true,
      "Flush denormals; fast division and square root; fused multiply-add"],
    ["lxRegs", "compiler.maxRegs", "Max registers", "number", 0, "-maxrregcount, 1 to 255 registers per thread; 0: auto"],
    ["lxFlags", "compiler.flags", "Extra flags", "text", "", "Extra NVCC arguments; quote spaces, no shell expansion"],
    ["lxDefines", "compiler.defines", "Defines", "text", "", "NAME or NAME=value, space separated; passed as -D"],
    ["edUnrollSrc", "compiler.unroll", "Forced unroll", "select", "", "Forces or forbids loop unrolling on the next build",
      () => { const u = $("edUnrollSrc"); return u ? [...u.options].map((o) => ({ v: o.value, l: o.textContent })) : []; }],
  ];
  // Why the card takes no edit now, in words, or null.
  function cardWhy() {
    if (!NAME) return "no kernel is open";
    if (!LIVE) return "compiler settings need the live server";
    if (!REC) return LOAD_ERROR ? "the build record did not load: " + LOAD_ERROR : "the build record is still loading";
    return frozenWhy() || null;
  }
  function cardGet(id) {
    const el = $(id);
    if (!el) return undefined;
    if (id === "lxRegs") return Number(el.value) || 0;
    return valueOf(el);
  }
  function cardSet(id, v) {
    const el = $(id);
    if (!el) return "this page has no " + id + " field";
    if (id === "edUnrollSrc") {
      // app_source.js wires this select and greys it while it saves or no build is open; its change handler saves
      // the record and rebuilds
      if (twinOf()) return twinWhy(twinOf());
      if (el.disabled) return "the forced unroll control is saving or no build is open";
      if (![...el.options].some((o) => o.value === v))
        return "one of " + [...el.options].map((o) => JSON.stringify(o.value)).join(", ");
      el.value = v;
      el.dispatchEvent(new Event("change"));
      return undefined;
    }
    const why = cardWhy();
    if (why) return why;
    const text = id === "lxRegs" ? (v ? String(v) : "") : v;
    const f = form();
    f.vals[id] = text;
    if (id === "lxRegs") f.regsBad = false;
    const c = compose(id, f);
    if (c.error) return c.error;
    if (el.type === "checkbox") el.checked = !!text; else el.value = text;
    if (id === "lxRegs") regsMark(false);
    save({ target: el });
    return undefined;
  }
  const tick = (ms) => new Promise((r) => { setTimeout(r, ms || 0); });
  // An agent's change has landed when no write is out and none is queued: -> the save's refusal, or nothing.
  async function cardSettled(field) {
    const until = Date.now() + 20000;
    while (Date.now() < until && (WRITE || QUEUED)) {
      if (WRITE) { try { await WRITE; } catch (e) { /* the save reports it */ } } else await tick(16);
    }
    await tick();                      // the save's own continuation (the record, the build inputs) runs first
    return REFUSED && (!REFUSED.field || REFUSED.field === field) ? REFUSED.error : undefined;
  }
  // The forced unroll select saves and rebuilds by itself (app_source.js): landed once it is enabled and idle.
  async function unrollSettled() {
    const until = Date.now() + 20000;
    await tick();
    while (Date.now() < until && (($("edUnrollSrc") || {}).disabled || !!(window.LiveEdit && LiveEdit.isBusy && LiveEdit.isBusy())))
      await tick(50);
  }
  // build: true is a build input, so a request that sets one builds before its kinds (pairloop.js)
  if (window.KSettings && KSettings.define)
    for (const [field, id, label, type, dflt, help, options] of CARD_ROWS)
      KSettings.define(Object.assign({ id, cat: "compiler", label, type, default: dflt, help, page: "index",
        build: field !== "edUnrollSrc",
        pane: { get: () => cardGet(field), set: (v) => cardSet(field, v),
                settled: () => (field === "edUnrollSrc" ? unrollSettled() : cardSettled(field)) } },
        options ? { options } : {}));

  // the flags the NEXT build receives: the record's own, else the published
  // default (the record says nothing)
  function resolvedFlags() {
    if (!REC) return [];
    if (Array.isArray(REC.nvcc_flags)) return REC.nvcc_flags;
    return Array.isArray(REC.nvcc_default) ? REC.nvcc_default : [];
  }
  async function copyResolved() {
    if (!REC) return;
    // KChrome.copyText falls back to a selection copy where the async clipboard is refused (off loopback), and
    // says on the button whether the copy worked
    await KChrome.copyText(formatFlags(resolvedFlags()), $("lxCopy"));
  }

  function wire() {
    for (const [field, id] of CARD_ROWS) { const el = $(field); if (el && el.dataset) el.dataset.setting = id; }
    $("lxFastMath").onchange = save;
    $("lxFlags").onchange = save;
    $("lxRegs").onchange = save;
    // the range is checked as the user types: the field says it at once
    $("lxRegs").oninput = () => regsMark(!regsValid());
    if ($("lxDefines")) $("lxDefines").onchange = save;
    if ($("lxCompiler")) $("lxCompiler").onchange = save;
    if ($("lxCopy")) $("lxCopy").onclick = copyResolved;
    $("lxBuildAll").onclick = applyToSiblings;
    document.addEventListener("kscope:subject", (e) => {
      if (e && e.detail && e.detail.phase === "prepare") return;
      follow();
    });
    // Never POST until the serve answers, on the first read or a later one after it failed. The pane still paints,
    // greyed. LIVE turns true only here, so the record is read once, by this follow(), never also by the one below.
    if (Panes.onStatus) Panes.onStatus((st, came) => {
      LIVE = !!st;
      paintReleases(st);
      if (came) { NAME = null; follow(); }
    });
    follow();
    everyBuildCard();
  }

  // The settings that shape what every kernel's build and inline SASS patch do, shown wherever a person would want to
  // change them, so here in the Execution pane's compiler tab as well as in Settings. They
  // are the Settings dialog's own rows (KSettingsDialog.mountRows: one stored value, one tip, kept in step), in a card
  // of their own beside this kernel's record; Settings stays their full home. The rows are drawn the first time the
  // card comes into view, so a page that never opens the tab builds none. A server row (Stall & Scoreboard Scheduling) is not
  // visible until the serve's settings first answer, so the rows are drawn again whenever what is visible changes.
  const EVERY_BUILD = ["edit.splitMode", "edit.schedPreset", "edit.inlineSassOnPressure",
                       "edit.inlineSassPredLiveOut", "edit.inlineSassForce", "edit.inlineSassSbScope"];
  let everyShown = false, everyDrawn = null;
  function mountEveryBuild() {
    const host = $("cpEveryRows");
    if (!host) return;
    everyShown = true;
    const specs = EVERY_BUILD.map((id) => KSettings.spec(id)).filter((s) => s && KSettings.visible(s));
    const drawn = specs.map((s) => s.id).join(" ");
    if (drawn === everyDrawn) return;
    everyDrawn = drawn;
    KSettingsDialog.mountRows(host, specs);
  }
  document.addEventListener("kscope:server-settings", () => { if (everyShown) mountEveryBuild(); });
  function everyBuildCard() {
    const record = $("cpCard");
    if (!record || $("cpEvery") || !window.KSettings || !window.KSettingsDialog || !KSettingsDialog.mountRows) return;
    const card = document.createElement("section");
    // cp-foreign: these rows never wait on this kernel's record (paint above leaves them alone)
    card.className = "cp-card cp-every cp-foreign"; card.id = "cpEvery";
    card.setAttribute("aria-labelledby", "cpEveryTitle");
    card.innerHTML = `<header class="cp-head"><h3 id="cpEveryTitle">Every kernel's builds</h3></header>` +
      `<div class="cp-every-rows" id="cpEveryRows"></div>`;
    record.after(card);
    if (!window.IntersectionObserver) { mountEveryBuild(); return; }
    const seen = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      seen.disconnect();
      mountEveryBuild();
    });
    seen.observe(card);
  }

  window.CompilePane = {
    // open the output pane on the compiler tab: every signpost lands here
    open() {
      // A user's door: a maximised other pane steps aside (app_nav.js revealPane), or the tab opened behind it.
      if (window.AppLive && AppLive.revealPane) AppLive.revealPane("output", true);
      else if (Panes.setPaneVisible) Panes.setPaneVisible("output", true);
      if (window.OutputPane && OutputPane.selectTab)
        OutputPane.selectTab("compiler");
      // The focus goes with the person to the tab, a few Tabs from its cards. Left on the signpost (the Source
      // drawer's ⋯ once the drawer closed), it was a whole page of Tabs away.
      const tab = $("opTab-compiler");
      if (tab && tab.getClientRects().length) tab.focus();
      follow();
      // A refused field and the reason under it come into view ("fix them" in the Source footer lands here): a short
      // docked pane kept the card where it was last scrolled, with the red box or its words out of sight.
      const bad = REFUSED && REFUSED.field && $(REFUSED.field);
      // The field comes last, so a reason too long for the pane never pushes the field itself out of sight.
      if (bad && bad.getClientRects().length) {
        const note = $(REFUSED.field + "Note");
        if (note && !note.hidden) note.scrollIntoView({ block: "nearest" });
        bad.scrollIntoView({ block: "nearest" });
      }
      if (LOAD_ERROR && LIVE && !WRITE) loadRecord();
    },
    // an import's build note (its ptxas options), or null: nothing here compiles it
    importNote: () => (imported() ? importBuild(imported()) : null),
    // The reply's own name is checked, not just the pane's. A twin's card holds its kernel's record.
    record(name) {
      return (name && name === NAME && REC && REC.name === (twinOf() || name)) ? REC : null;
    },
    // the compiler picker's value saved to the open kernel's record, as a pick in this card saves it: -> why not, or
    // undefined once the save went out (liveedit.js, the CUDA picker beside the SM picker)
    setCompiler: (v) => cardSet("lxCompiler", v),
    reload() { REC = null; loadRecord(); },
    // the tab, scrolled to "Every kernel's builds" with the focus on its first control (inlinewords.js's menu)
    openEveryBuild() {
      this.open();
      const card = $("cpEvery");
      if (!card) return;
      mountEveryBuild();
      card.scrollIntoView({ block: "nearest" });
      const first = card.querySelector("select, input, button");
      if (first) first.focus({ preventScroll: true });
    },
    // {error, field} when the card holds a refused edit, else null; waits for a save in flight (a Build press blurs the
    // field, starting one).
    async pending(name) {
      while (WRITE) { try { await WRITE; } catch (e) { /* settled below */ } }
      if (!name || name !== NAME) return null;
      if (REFUSED) return Object.assign({}, REFUSED);
      // An out-of-range cap typed but not committed can never save.
      if (REC && !regsValid()) return { error: REGS_WHY, field: "lxRegs" };
      return null;
    },
    // Every control re-hydrates and the refusal drops (the build strip's "reset").
    revert() {
      settle();
      $("lxBuildStatus").textContent = "";
      HYDRATE_ALL = true;
      paint();
    },
  };
  wire();
})();
