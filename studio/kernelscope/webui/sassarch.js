"use strict";
// window.KSassArch: the SASS pane's build chip (#sassArch, right of the title; docs/SASS_VIEWER.md §2.1b). The face is
// the arch the SASS on screen was compiled for and when it was built, on one line ("sm_89 · 14:32", "sm_89 · 10-12
// 14:32" on another day), so the header keeps its controls; the hover has the rest: toolkit, ptxas level, nvcc flags
// and the version id. A tint: the next build targets another arch (Boundary.nextBuild, the dispatch's own pairing).
// Unbuilt source edits are a ⚠ in the separator's place, the words in the hover: the SASS pane's one stale signal (style.css
// drops the header's "from the last build" chip while the mark shows). The time is the newest build of the version
// on screen: History's (AppLive.stateSince), since a build of an earlier version's exact source keeps that version's
// row and created_at, else its created_at (the vindex row); the artifact carries none, since a time there would change
// every version id. The same version is what the drawer's Active cubin group downloads (#sassDlCubin, #sassDlPtx): its
// cubin, and its build's PTX.
(function () {
  const p2 = (n) => String(n).padStart(2, "0");
  const hm = (t) => p2(t.getHours()) + ":" + p2(t.getMinutes());
  const canon = (a) => {
    const m = /^sm_?(\d{2,3})([a-z])?$/.exec(String(a == null ? "" : a).trim().toLowerCase());
    return m ? "sm_" + m[1] + (m[2] || "") : null;
  };

  // The face's time: fmt.js's one compact stamp ("14:32" today, "10-12 14:32" this year, "2025-10-12" before).
  const whenFace = (t, now) => (t instanceof Date ? fmtWhenShort(t, now) : "");
  const whenFull = (t) => t.getFullYear() + "-" + p2(t.getMonth() + 1) + "-" + p2(t.getDate()) + " " + hm(t);

  // in: {art, desc, noTime, next, dirty, now, rebuilt}. art: the artifact on screen; desc: its version descriptor (or
  // null); noTime: why there is none; next: Boundary.nextBuild(art.arch), with `name` the GPU's shown name (the
  // board's on a local box, Boundary.gpuName); dirty: unbuilt source edits; rebuilt: the
  // newest build History names (seconds), later than created_at when the same bytes were built again.
  function model(inp) {
    const art = inp && inp.art;
    const arch = art && art.arch ? String(art.arch) : "";
    if (!arch) return { hidden: true };
    const desc = inp.desc || null;
    const t = desc && desc.created_at ? new Date(desc.created_at) : null;
    const made = t && !isNaN(t) ? t : null;
    const r = desc && Number.isFinite(inp.rebuilt) ? new Date(inp.rebuilt * 1000) : null;
    const when = r && (!made || r > made) ? r : made;
    // "first built" only when the two are apart: the first build's own History event lands a moment after created_at
    const again = when !== made && made && when - made > 60e3;
    const whenText = when ? whenFace(when, inp.now) : "";
    const face = arch + (whenText ? " · " + whenText : "");
    const lines = [arch + " · " + (when ? "built " + whenFull(when) + (again ? " · first built " + whenFull(made) : "")
      : "build time not recorded" + (inp.noTime ? " (" + inp.noTime + ")" : ""))];
    const imp = art.origin === "import" ? (art.import || {}) : null;
    const tc = desc && desc.build && desc.build.toolchain;
    const flags = Array.isArray(art.nvcc_flags) ? art.nvcc_flags.filter(Boolean).join(" ") : "";
    const tool = imp
      ? ["imported from " + (imp.dsl || "a DSL") + (imp.dsl_version ? " " + imp.dsl_version : "")]
      : [tc && tc.nvcc ? "NVCC " + tc.nvcc : "", art.ptxas_opt ? "ptxas " + art.ptxas_opt : "",
         flags.length > 90 ? flags.slice(0, 89) + /* not a wait: an abbreviated value or static text. */ "…" : flags];
    const toolLine = tool.filter(Boolean).join(" · ");
    if (toolLine) lines.push(toolLine);
    if (desc && desc.id) lines.push("version " + desc.id);
    const nx = inp.next || null;
    const sa = canon(arch), na = nx && canon(nx.arch);
    const other = !!(sa && na && sa !== na);
    if (other) {
      const g = nx.name || nx.gpu || "?";
      const gpu = nx.how === "compile only" ? "compile only " + na
        : nx.how === "plan" ? "the launch plan's GPU " + g + " (" + na + ")"
        : nx.how === "project" ? "the project's GPU " + g + " (" + na + ")"
        : "your GPU " + g + " (" + na + (nx.how === "auto" ? ", auto" : "") + ")";
      lines.push("compiled for " + sa + " · " + gpu + " · the next build targets " + na);
    }
    const dirty = !!inp.dirty;
    if (dirty) lines.push("source edited since this build · Build to refresh");
    return { hidden: false, face, arch, whenText, other, dirty, title: lines.join("\n"),
             label: "SASS for " + arch + (when ? ", built " + whenFull(when) : "") +
               (other ? ", the next build targets " + na : "") + (dirty ? ", source edited since" : "") };
  }
  // A version's short hash: its cubin's first 8 hex digits, else its id's.
  function shortHash(desc) {
    const h = desc && desc.hashes && desc.hashes.cubin_sha256;
    return typeof h === "string" && /^[0-9a-f]{8}/.test(h) ? h.slice(0, 8)
      : String((desc && desc.id) || "").replace(/^v_/, "").slice(0, 8);
  }
  // A downloaded file's name says the kernel, the arch and the short hash, with "sassedit" before the hash for the bytes
  // of a SASS edit: "saxpy-sm_90a-1a2b3c4d.cubin", "saxpy-sm_90a-sassedit-5e6f7a8b.cubin". The kernel part keeps its
  // first 120 characters, so the whole name stays inside a file system's 255 bytes with its hash.
  function fileName(kernel, arch, hash, edited, ext) {
    const safe = (s) => String(s || "").replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[.-]+/, "");
    return [safe(kernel).slice(0, 120) || "kernel", canon(arch) || safe(arch).slice(0, 16) || "sm", edited ? "sassedit" : "",
            safe(hash)]
      .filter(Boolean).join("-") + "." + ext;
  }
  const PURE = { whenFace, model, canon, shortHash, fileName };
  if (typeof module !== "undefined" && module.exports) module.exports = PURE;
  if (typeof document === "undefined") return;

  const el = document.getElementById("sassArch");
  if (!el) return;
  const A = () => window.AppLive || null;
  let whenShown = {file: null, arch: null, text: ""};

  // The version of the rows on screen: a look's own; the active patch's while its exact rows show; else the base
  // build's. The base alias can move past the artifact on screen (a build the user typed over refreshes the index and
  // keeps the old rows), so its descriptor must carry the artifact's cubin, else the newest version that does is
  // taken (app_state.js noteShown's rule). A shard peek is no saved version.
  function versionOf(art) {
    const L = A();
    if (!L) return { desc: null, why: null };
    const lk = L.look ? L.look() : null;
    if (lk) {
      const desc = ofArt(art, lk.desc || (L.versionById ? L.versionById(lk.vid) : null));
      return { desc, why: null, file: lk.file || (L.artifact && L.artifact() || {}).file, base: desc, proven: true };
    }
    if (L.isPreVerify && L.isPreVerify()) return { desc: null, why: "unverified view", file: (L.artifact && L.artifact() || {}).file };
    const fn = window.KSubject && KSubject.current ? KSubject.current().func : null;
    const peek = L.patchPeek ? L.patchPeek() : null;
    if (peek && (!fn || peek.fn === fn)) return { desc: null, why: "the rows of " + (peek.label || "a ktime shard") };
    const act = L.activeSass ? L.activeSass() : null;
    const patched = !!(L.activePatch && L.activePatch() > 0 && L.isActiveSassView && L.isActiveSassView() &&
                       act && fn && (act.exact_functions || []).indexOf(fn) >= 0);
    const file = (L.artifact && L.artifact() || {}).file;
    const byId = (id) => ofArt(art, id && L.versionById ? L.versionById(id) : null);
    const hasCub = (d, h) => !!(d && h && d.hashes && d.hashes.cubin_sha256 === h);
    // the build under the rows: the base alias while it holds the artifact's cubin, else the newest version that does
    // (an alias moved to another arch is none of this artifact's, so it searches too)
    const aliasId = L.aliases ? L.aliases()[file] : null;
    const cub = art.cubin_sha256;
    let base = byId(aliasId);
    if (cub && !hasCub(base, cub) && (base || aliasId)) {
      base = null;
      for (const d of (L.versions ? L.versions() : [])) {
        // the newest by the moment its stamp names
        if (hasCub(d, cub) && ofArt(art, d) && (!base || whenMs(d.created_at) > whenMs(base.created_at))) base = d;
      }
    }
    const vid = patched ? (L.workingVersion ? L.workingVersion() : null) : aliasId;
    const desc = patched ? byId(vid) : base;
    const why = desc ? null : vid || (L.versions && L.versions().length) ? "no saved version matches these rows"
      : "no version history here";
    // An applied edit's saved version is the rows' own only while its cubin is the one they show (AppLive.shownVersion)
    const proven = !patched || hasCub(desc, act.meta && act.meta.cubin_sha256);
    return { desc, why, file, patched, base, proven };
  }
  // A descriptor for another arch or kernel is never this artifact's.
  function ofArt(art, d) {
    const tg = d && d.target;
    return d && !(tg && ((tg.arch && canon(tg.arch) !== canon(art.arch)) ||
                         (tg.kernel && art.kernel && tg.kernel !== art.kernel))) ? d : null;
  }
  const relayout = () => {
    const tb = window.KToolbar && KToolbar.get ? KToolbar.get("sass") : null;
    if (tb) tb.relayout();
  };
  // A title while an open tip has parked it (tooltips.js) goes to the stash.
  const setTip = (e, t) => { if (e.hasAttribute("data-kstip")) e.setAttribute("data-kstip", t); else e.title = t; };
  // A help tip's sentence, at most 90 characters (docs/SETTINGS.md, test_helptips_ui.py): a long reason is cut short.
  const tipSentence = (s) => s.length < 90 ? s + "."
    : s.slice(0, 89) + /* not a wait: an abbreviated value or static text. */ "…";

  // The download of the cubin on screen (#sassDlCubin and #sassDlPtx, the drawer's Active cubin group). It saves the
  // bytes of the version versionOf names: the active SASS edit's while its rows show, else the build's or a look's. The
  // serve's version route proves them again before it sends them (handler_api.py _version_route), and it serves a
  // person's own store alone. The PTX is that of the build under the rows, from its version's artifact, since a SASS
  // edit changes no PTX. A visitor's preview has no store, so it offers neither.
  const cubinBtn = document.getElementById("sassDlCubin");
  const ptxBtn = document.getElementById("sassDlPtx");
  const say = document.getElementById("sassDlSay");
  let DL = null, DL_SIG = "", BUSY = false;
  // A cubin made from another cubin (an applied SASS patch, a text edit, a reschedule), as versions.is_cubin_derived reads it
  const derived = (d) => { const l = (d && d.lineage) || {}; return l.kind === "sass-patch" || l.cubin_derived === true; };
  // Why the rows on screen are no saved version's, else null: a ktime shard's rows (a look's too, which versionOf
  // answers first for the chip), or rows the inline SASS veil holds while a patch applies or after one failed
  function unsaved(L) {
    const fn = window.KSubject && KSubject.current ? KSubject.current().func : null;
    const peek = L && L.patchPeek ? L.patchPeek() : null;
    if (peek && (!fn || peek.fn === fn)) return "the rows of " + (peek.label || "a ktime shard");
    const pane = document.getElementById("sassPane");
    return pane && pane.classList.contains("insass-veiled") ? "the inline SASS of this build is not applied yet" : null;
  }
  function paintDownload(art, v) {
    if (!cubinBtn || !ptxBtn || !say) return;
    const L = A();
    const off = unsaved(L);
    const vid = !off && v.desc && v.proven ? v.desc.id : null;
    // a SASS edit changes no PTX: an applied edit's PTX is the build's under it
    const ptxDesc = off ? null : v.patched ? v.base : v.desc;
    const edited = !!v.patched || derived(v.desc);
    const kernel = String(v.file || "").replace(/\.json$/, "");
    const preview = !!(window.Panes && Panes.preview && Panes.preview());
    DL = !art || !art.arch || preview ? null : {
      vid, ptxVid: (ptxDesc && ptxDesc.id) || null, edited,
      why: off || (v.desc && !v.proven ? "the edit's saved version is not the one on screen" : v.why)
        || "no saved version of these rows",
      cubin: vid ? fileName(kernel, art.arch, shortHash(v.desc), edited, "cubin") : "",
      ptx: ptxDesc ? fileName(kernel, art.arch, shortHash(ptxDesc), false, "ptx") : "",
    };
    const sig = JSON.stringify(DL);
    if (sig === DL_SIG) return;
    DL_SIG = sig;
    cubinBtn.hidden = ptxBtn.hidden = !DL;
    say.textContent = ""; say.removeAttribute("title");
    if (DL) {
      cubinBtn.disabled = BUSY || !DL.vid;
      ptxBtn.disabled = BUSY || !DL.ptxVid;
      // each help tip is one short sentence, so the file a click saves goes in data-file and the saved word's hover
      cubinBtn.dataset.file = DL.cubin;
      ptxBtn.dataset.file = DL.ptx;
      setTip(cubinBtn, DL.vid ? "Download the " + (DL.edited ? "SASS-edited " : "") + "cubin on screen."
        : tipSentence("No cubin to download: " + DL.why));
      setTip(ptxBtn, DL.ptxVid ? "Download the PTX of the build " + (v.patched ? "under the edit." : "on screen.")
        : tipSentence("No PTX to download: " + DL.why));
    }
    relayout();
  }

  // Fetched, not linked, so a refusal reads as a few words beside the buttons with the server's own on hover, never as a
  // saved file of JSON (dlready.js saveNcu does the same).
  const said = (short, long) => Object.assign(new Error(long), { short });
  async function reach(url) {
    let r;
    try { r = await fetch(url, { cache: "no-store" }); }
    catch (e) { throw said("server unreachable", "The server did not answer: " + ((e && e.message) || e)); }
    if (r.ok) return r;
    let why = "HTTP " + r.status;
    try { why = (await r.json()).error || why; } catch (e) { /* not JSON */ }
    throw said("the server refused it", why);
  }
  async function bytesOf(kind, d) {
    if (kind === "cubin") return (await reach("api/version/" + encodeURIComponent(d.vid) + "/cubin")).blob();
    const r = await reach("api/version/" + encodeURIComponent(d.ptxVid) + "/artifact?sections=ptx_source");
    let ptx = null;
    try { ptx = (await r.json()).ptx_source; }
    catch (e) { throw said("unreadable reply", "The server's reply was not readable: " + ((e && e.message) || e)); }
    if (typeof ptx !== "string" || !ptx)
      throw said("this build kept no PTX", "This build kept no PTX, so there is none to save.");
    return new Blob([ptx], { type: "text/plain" });
  }
  // One download at a time. Its bytes and name are those of the version clicked; its word goes beside the buttons only
  // while they still offer that version, so a late reply never speaks for another kernel's.
  async function save(kind, btn) {
    if (BUSY) return;
    paint();                                     // the rows on screen now, whatever changed since the last paint
    const d = DL, sig = DL_SIG;
    if (!d || btn.disabled) return;
    BUSY = true;
    cubinBtn.disabled = ptxBtn.disabled = true;
    say.textContent = ""; say.removeAttribute("title");
    const name = kind === "cubin" ? d.cubin : d.ptx;
    let short, long;
    try {
      DlReady.saveBlob(await bytesOf(kind, d), name);
      short = "saved"; long = "Saved as " + name + ".";
    } catch (e) {
      short = e.short || "download failed"; long = (e && e.message) || String(e);
    } finally {
      BUSY = false;
      cubinBtn.disabled = !(DL && DL.vid);
      ptxBtn.disabled = !(DL && DL.ptxVid);
    }
    if (DL_SIG === sig) { say.textContent = short; say.title = long; }
  }

  let dirtyHooked = false, SIG = "";
  function paint() {
    if (!dirtyHooked && window.LiveEdit && LiveEdit.onDirty) { LiveEdit.onDirty(paint); dirtyHooked = true; }
    const L = A();
    const art = L && L.artifactIdentity ? L.artifactIdentity() : null;
    const v = art ? versionOf(art) : { desc: null, why: null };
    paintDownload(art, v);
    const looking = !!(L && L.look && L.look());
    // History names a build by its own target: the version's file, not the target a look came from (an agent copy)
    const vfile = v.desc && ((v.desc.resources || {}).original_artifact || v.file);
    const built = vfile && L.stateSince ? L.stateSince(vfile, v.desc.id, true) : null;
    const nb = art && window.Boundary && Boundary.nextBuild ? Boundary.nextBuild(art.arch) : null;
    // A build of this page whose version is not saved yet (its pre-verify view, then the save) is dated by when it
    // landed here, so the face keeps a time from the build to its version row (app_load.js builtHere).
    const at = !v.desc && !looking && v.file && L.builtAt ? L.builtAt(v.file, art.cubin_sha256) : null;
    const m = model({
      art, desc: v.desc || (at ? { created_at: new Date(at).toISOString() } : null), noTime: v.why,
      rebuilt: built ? built.t : null,
      next: nb && nb.gpu && Boundary.gpuName ? Object.assign({}, nb, { name: Boundary.gpuName(nb.gpu) }) : nb,
      dirty: !looking && !!(window.LiveEdit && LiveEdit.isDirty && LiveEdit.isDirty()),
    });
    const sig = JSON.stringify([v.file, m]);
    if (sig === SIG) return;
    SIG = sig;
    el.hidden = m.hidden;
    if (m.hidden) {
      el.textContent = ""; el.removeAttribute("title"); el.removeAttribute("data-kstip");
      relayout();
      return;
    }
    el.classList.toggle("sa-other", m.other);
    el.classList.toggle("sa-dirty", m.dirty);
    // The arch, a separator and the time on one line, as wide as its words so the box is never sparse (style.css).
    // Unbuilt edits turn the separator into a ⚠ in the same cell, so typing never widens the chip or spills a control.
    const span = (cls, t) => { const e = document.createElement("span"); e.className = cls; e.textContent = t; return e; };
    const held = whenShown.file === v.file && whenShown.arch === m.arch ? whenShown.text : "";
    const text = m.whenText || held;
    whenShown = {file: v.file, arch: m.arch, text};
    el.replaceChildren(span("sa-arch", m.arch));
    if (m.dirty) el.append(span("sa-sep sa-stale", " \u26a0 "));
    else if (text) el.append(span("sa-sep", " · "));
    if (text) el.append(span("sa-when", text));
    if (!m.whenText && held) m.title += "\nShowing the last known build time while the new time is unavailable.";
    el.setAttribute("aria-label", m.label);
    setTip(el, m.title);
    // the chip sits outside the toolbar's observed core: a wider face must spill a control now, not at the next resize
    relayout();
  }

  if (cubinBtn && ptxBtn && say) {
    cubinBtn.addEventListener("click", () => save("cubin", cubinBtn));
    ptxBtn.addEventListener("click", () => save("ptx", ptxBtn));
  }
  document.addEventListener("kscope:subject", paint);
  document.addEventListener("kscope:plan-pin", paint);
  window.addEventListener("kernelscope:active-sass", paint);
  window.addEventListener("kernelscope:prepatch-view", paint);
  if (window.Boundary && Boundary.onCatalog) Boundary.onCatalog(paint);
  window.KSassArch = Object.assign({ paint }, PURE);
})();
