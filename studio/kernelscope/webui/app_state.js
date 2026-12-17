"use strict";
// Which state is on screen: deep links, notices, look mode, Work from here, drafts, undo and catalog deletes.

const KSEL_KEY = `lps2:${location.pathname}:kernel`;
// The saved pick follows navigation; a failed load hands it back, never over another tab's newer pick.
let navSeen = false;
// Whether this browser's storage is still this page's person's (personstore.js): a tab that someone else's
// sign-in has overtaken writes nothing more in it (drafts, the pick) and removes nothing of theirs. A stamped page
// where personstore.js did not run cannot tell, so it writes nothing, as kssession.js and filewatch.js do.
function storageIsMine() {
  if (window.PersonStore) return PersonStore.mine();
  return !(document.documentElement || { getAttribute() {} }).getAttribute("data-kg-person");
}
// The drafts code asks these two where Panes.preview() is too broad: it is also true on a person's own tab whose
// session ended on a door that shows a preview (docs/VISITOR_PREVIEW.md), and that tab keeps its person's storage,
// its draft copy and its autosave. stampedPreview: the door stamped this shell as a preview, a visitor's page or the
// demo of a person waiting for a seat. visitorStorage: personstore.js handed this browser's storage to a visitor,
// which it does on such a shell only, so a stamped page where it did not run removes nothing.
function stampedPreview() {
  return (document.documentElement || { getAttribute() {} }).getAttribute("data-kg-preview") === "1";
}
function visitorStorage() { return !!(window.PersonStore && PersonStore.who === PersonStore.VISITOR); }
function rememberPick(file) {
  if (!storageIsMine()) return;
  try { localStorage.setItem(KSEL_KEY, file); } catch (e) {}
}
function forgetFailedPick(file) {
  try {
    if (!storageIsMine() || localStorage.getItem(KSEL_KEY) !== file) return;
    if (loadedFile && loadedFile !== file) localStorage.setItem(KSEL_KEY, loadedFile);
  } catch (e) {}
}

// A kernel of index.json by its artifact file, its file without .json, or its kernel name, else null.
function kernelNamed(w) {
  const ks = Object.values(KINDEX);
  return ks.find(k => k.file === w) || ks.find(k => k.file === w + ".json") || ks.find(k => k.kernel === w) || null;
}
// #kernel=<x>: an artifact file, extensionless file, kernel name or source_sha16, resolved against index.json.
// A failed deep link must not look like success, but a bare `#word` matching nothing is ignored (any anchor).
function kernelFromHash() {
  const raw = location.hash.slice(1);
  let want = new URLSearchParams(raw).get("kernel");
  const bare = !want && raw && !/[=&]/.test(raw);
  if (bare) {
    try { want = decodeURIComponent(raw); } catch (e) { want = raw; }
  }
  if (!want) return { file: null, status: "none" };
  const hit = kernelNamed(want) || (bare && /^kernel[-:]./.test(want)
    ? kernelNamed(want.replace(/^kernel[-:]/, "")) : null);
  if (hit) return { file: hit.file, status: "ok" };
  if (bare) return { file: null, status: "none" };
  // sha256(source)[:16], kernelbox's viewer_url key: one source can build several entries, so only one match picks.
  const shaHits = Object.values(KINDEX).filter(k => k.source_sha16 === want);
  if (shaHits.length === 1) return { file: shaHits[0].file, status: "ok" };
  if (shaHits.length > 1) return { file: null, status: "ambiguous", count: shaHits.length };
  return { file: null, status: "not-found", want };
}

// An unresolved deep link gets one chip in #ksNotices (short reason, one fixing action), cleared on the next load.
function _noticeStrip() {
  // A page without the static strip (an embed, waveview) gets its notice at the end of the body.
  return document.getElementById("ksNotices") || document.body;
}
function _hashBanner() {
  let b = document.getElementById("kernelHashWarn");
  if (!b) {
    b = document.createElement("span");
    b.id = "kernelHashWarn";
    b.className = "ks-note";
    b.setAttribute("role", "status");
    _noticeStrip().appendChild(b);
  }
  return b;
}
// The hover layer is mouse-only, so the whole sentence is also the title and opens on click or Enter.
function _noteChip(shortText, full, opts) {
  opts = opts || {};
  const b = _hashBanner();
  b._note = { short: shortText, full: full || shortText,
              act: opts.act || null,
              icon: opts.icon === undefined ? "⚠" : opts.icon,
              tone: opts.tone || "",
              fixed: !!opts.wrap };
  b.dataset.kind = opts.kind || "";
  _notePaint(b, !!opts.wrap);
  return b;
}
function _notePaint(b, open) {
  const n = b._note;
  b.className = "ks-note" + (open ? " ksn-wrap" : "") +
    (n.tone === "info" ? " ksn-info" : "");
  // tooltips.js contract: clearing a title mid-hover must clear data-kstip too.
  if (open) { b.removeAttribute("title"); b.removeAttribute("data-kstip"); }
  else {
    b.title = n.full;
    if (b.hasAttribute("data-kstip")) b.setAttribute("data-kstip", n.full);
  }
  b.textContent = "";
  if (n.icon) {
    const ico = document.createElement("span");
    ico.className = "ksn-ico";
    ico.setAttribute("aria-hidden", "true");
    ico.textContent = n.icon;
    b.appendChild(ico);
  }
  const txt = document.createElement("span");
  txt.className = "ksn-txt" + (n.fixed ? "" : " ksn-more");
  txt.textContent = open ? n.full : n.short;
  b.appendChild(txt);
  if (!n.fixed) {
    b.tabIndex = 0;
    txt.onclick = (e) => { e.stopPropagation(); _notePaint(b, !open); };
    b.onkeydown = (e) => {
      if (e.target !== b) return;
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      _notePaint(b, !open);
    };
  }
  if (n.act) {
    const a = document.createElement("button");
    a.type = "button";
    a.className = "ksn-act";
    if (n.act.id) a.id = n.act.id;
    a.textContent = n.act.label;
    if (n.act.title) { a.title = n.act.title; a.dataset.tip = "help"; }
    // The menu this opens closes on an outside click, and the chip is outside it.
    a.onclick = (e) => { e.stopPropagation(); n.act.run(e); };
    b.appendChild(a);
  }
  const x = document.createElement("button");
  x.type = "button";
  x.className = "ksn-x";
  x.textContent = "✕";
  x.title = "hide this notice";
  x.dataset.tip = "help";
  x.setAttribute("aria-label", "hide this notice");
  // A keyboard press removes the focused button with the notice, so the focus rests on the strip, or on the pane bar
  // under it when the strip goes with its last notice, where the next Tab goes on as it did from the notice.
  x.onclick = (e) => {
    e.stopPropagation();
    const held = b.contains(document.activeElement), strip = b.parentElement;
    b.remove();
    if (held) KFocus.rest(strip.checkVisibility() ? strip : document.querySelector(".pane-bar") || strip);
  };
  b.appendChild(x);
}
function _kernelHashWarn(status, count, vid, cvid, want) {
  const cut = (v, n) => (v == null ? "" : (String(v).length > n
    ? String(v).slice(0, n) + /* not a wait: an abbreviated value or static text. */ "…" : String(v)));
  // The crumb and picker are hidden on phones, where the native selects are the controls.
  const onPhone = () => document.body.classList.contains("ks-mobile");
  const focusNative = (id) => {
    const el = $(id);
    if (!el) return;
    el.scrollIntoView({ block: "nearest" });
    el.focus();
  };
  const pickFunc = {
    label: "pick function",
    title: "The launch plan follows the function you pick",
    run: () => {
      if (onPhone()) { focusNative("func"); return; }
      if (window.Breadcrumb && Breadcrumb.openLevel)
        Breadcrumb.openLevel("function");
    },
  };
  const pickKernel = {
    label: "search kernels",
    title: "Search every project's kernels and functions",
    run: () => { if (window.Picker && Picker.open) Picker.open(); },
  };
  let shortText, full;
  const opts = {};
  if (status === "ambiguous") {
    shortText = `This link matches ${count} kernels.`;
    full = `The link matches ${count} kernels. ` +
      "CUDA Explorer does not guess which one you meant, so you see the " +
      "last or first kernel instead. Open the picker and choose.";
    opts.act = pickKernel;
  } else if (status === "look-not-here") {
    shortText = `${cut(vid, 12)} is not a saved version of this kernel.`;
    full = `The link asks to look at ${cut(vid, 12)}, which is not a saved ` +
      "version of this kernel. You see the working copy instead." +
      (want ? " " + want : "");
    opts.tone = "info";
    opts.icon = "ℹ";
  } else if (status === "look-slim") {
    // an old version retention keeps slim (versions.py SLIM_NOTE): its source and cubin stay, a build makes its listing
    shortText = "Kept slim: Work from here rebuilds it.";
    full = `${cut(vid, 12)} is kept slim to save space: its source, build settings and machine code stay, and ` +
      "Work from here builds its listing again with today's compiler, settings and KernelScope, so it is the same " +
      "listing only while those are unchanged. You see the working copy instead; nothing was changed.";
    opts.tone = "info";
    opts.icon = "ℹ";
    // the page shows the working copy, so the look's own Work from here is not on screen: this is it, for the
    // kernel the look asked for (`want`), which checkoutState refuses when the page shows another one
    const file = want;
    opts.act = { label: "Work from here", title: `Build ${cut(vid, 12)} again and make it your working copy`,
                 run: () => checkoutState(file, vid, "look") };
  } else if (status === "look-failed") {
    shortText = `The version ${cut(vid, 12)} could not be opened.`;
    full = `The frozen build of ${cut(vid, 12)} could not be read` +
      (want ? ` (${want})` : "") + ". You see the working copy instead; " +
      "nothing was changed.";
  } else if (status === "version-unverifiable") {
    shortText = "This link's version cannot be checked.";
    full = "The link names a saved version, but the build on screen has no " +
      "version id to compare it with. You see the current build.";
  } else if (status === "func-not-found") {
    const funcs = artifactFuncs().filter(f => f !== FUNC);
    shortText = want ? `This link's function "${cut(want, 20)}" is not here.`
                     : "This link names no function here.";
    full = (want ? `The link asks for the function "${want}". ` : "") +
      "This kernel does not have that function. " +
      (FUNC ? `You see "${FUNC}" instead. ` : "") +
      (funcs.length
        ? "It also has: " + funcs.slice(0, 6).join(", ") +
          (funcs.length > 6 ? ", and more" : "") + ". "
        : "") +
      "Pick another function here, or change the function in the link. The " +
      "launch plan follows the function you pick.";
    opts.act = pickFunc;
    // nothing failed, as with a missing kernel or version: the kernel's own function is on screen
    opts.tone = "info";
    opts.icon = "ℹ";
  } else if (status === "pane-not-found") {
    shortText = want ? `This link's pane "${cut(want, 20)}" is not here.` : "This link names no pane here.";
    full = (want ? `The link asks for the pane "${want}". ` : "") +
      "This page does not have that pane. The pane bar lists every pane.";
    opts.tone = "info";
    opts.icon = "ℹ";
  } else {
    // "not-found" or "unbuilt", from #p=&t= or a legacy #kernel=: often an old link, so one plain sentence that
    // reads without a hover. A miss may also be a typo, so it says what is not here and never guesses why.
    const f = loadedFile || ($("kernel") && $("kernel").value);
    const shown = f ? ((KINDEX[f] && KINDEX[f].kernel) || f.replace(/\.json$/, "")) : "";
    // A link to a project this page does not have names the project when the kernel on screen has the link's
    // kernel name: naming the kernel read 'names "saxpy", which is not here, so you see "saxpy" instead.'
    const proj = want && typeof want === "object" ? want.project : null;
    if (want && typeof want === "object") want = proj && shown === want.target ? null : want.target;
    shortText = (proj && !want ? `This link names the project "${cut(proj, 40)}", which`
      : want ? `This link names "${cut(want, 40)}", which` : "The kernel this link names") +
      (status === "unbuilt" ? " is not built yet" : " is not here") +
      (shown ? `, so you see "${cut(shown, 40)}" instead.` : ".");
    opts.act = pickKernel;
    opts.tone = "info";
    opts.icon = "ℹ";
    opts.wrap = true;
  }
  opts.kind = status;
  _noteChip(shortText, full, opts);
}
// No argument clears any notice; a kind clears only that one, so answering one keeps another true one.
function _clearKernelHashWarn(kind) {
  const b = document.getElementById("kernelHashWarn");
  if (b && (!kind || b.dataset.kind === kind)) b.remove();
}

// #p=&t=&k=&v=&pane=: subject coordinates plus a pane to reveal; legacy #kernel= stays an alias and loses to them.
function subjectFromHash() {
  const ks = window.KSubject;
  const ph = ks ? ks.parseHash(location.hash) : null;
  if (ks && ph && (ph.p || ph.t)) {
    const r = ks.fileForCoords(SUBJECTS, LAST_INDEX, ph.p, ph.t);
    // a project this page does not have rides along, so the notice can name it (_kernelHashWarn)
    const lost = ph.p && ph.t && ph.p.toLowerCase() !== "scratch" && r.status === "not-found" &&
      !((SUBJECTS && SUBJECTS.projects) || []).some((x) => x.id === ph.p);
    return { file: r.file, func: ph.k || null, version: ph.v || null,
             look: ph.s || null, pane: ph.pane || null, want: lost ? { target: ph.t, project: ph.p } : ph.t || ph.p,
             status: r.status };
  }
  const hr = kernelFromHash();
  if (ph) { hr.func = ph.k; hr.version = ph.v; hr.look = ph.s || null; hr.pane = ph.pane; }
  // A lone #k= names a function. While the page opens (the boot has not navigated, navSeen, and no kernel is on
  // screen, which a share link's boot puts there without navigating), one that names a kernel is that kernel's link,
  // and its load writes the canonical address (a script's "#k=<kernel>" once opened the default kernel instead); any
  // other binds to the kernel the page opens (app.js navigateBoot). An edit after that does nothing, as before.
  const lone = !navSeen && !DATA && hr.status === "none" && hr.func && !(ph && ph.share) ? kernelNamed(hr.func) : null;
  if (lone) Object.assign(hr, { file: lone.file, func: null, status: "ok" });
  return hr;
}

function applyHashExtras(hr) {
  if (hr.func && DATA) {
    if (functionSection(hr.func)) {
      if (FUNC !== hr.func) selectFunc(hr.func);
    } else if (!requestFunc(hr.func) && !hr.keep) {
      // `keep` is a rebuild restoring the user's place: pasted source may rename functions, and the default is right.
      _kernelHashWarn("func-not-found", 0, null, null, hr.func);
    }
  }
  if (hr.version && window.KSubject) {
    const cur = KSubject.current();
    // "Current" as the version crumb judges it: the asserted version, else the vindex alias, never under a SASS patch.
    const cvid = cur.version ||
      (VINDEX && cur.file && (VINDEX.aliases || {})[cur.file]) || null;
    const rv = window.KVName ? KVName.resolve(hr.version) : { id: hr.version };
    if (rv.id) hr.version = rv.id;
    // with no catalog to check the version against, the working copy stays, and the URL names it, not the version
    if (!cvid) { _kernelHashWarn("version-unverifiable"); announceSubject(); }
    // A link to another saved version opens it read-only (look mode) as `#s=`.
    else if (cvid !== hr.version || ACTIVE_SASS_TARGET > 0)
      navigateSubject({ file: cur.file, kernel: FUNC, look: hr.version, fromHash: true });
  }
}

// Look mode (docs/ux/HISTORY_STATE_CONTRACTS.md §1.5): open a frozen version read-only; it builds and
// writes nothing. The version must belong to the target: made from this artifact, or named by its alias.
function lookBelongs(file, vid) {
  const d = ((VINDEX && VINDEX.versions) || []).find(v => v && v.id === vid);
  if (!d) return null;
  const oa = d.resources && d.resources.original_artifact;
  // An agent's copy of this target: its states open here too.
  const cp = agentCopyOf(oa);
  const mine = oa === file || (VINDEX.aliases || {})[file] === vid ||
    (!!cp && cp.base + ".json" === file);
  return mine ? d : null;
}
// From DATA, never the name: the serve stamps copy_of from the copy's marker (serve/agent_copy.py).
function agentCopyOf(file) {
  if (!window.KAgentCopy || !file) return null;
  const f = String(file).endsWith(".json") ? String(file) : file + ".json";
  // app_nav.js's index when it is loaded (a node harness may load this file alone)
  const row = typeof subjScratchRow === "function" ? subjScratchRow(f)
    : ((SUBJECTS && SUBJECTS.scratch) || []).find(s => s && s.file === f);
  const name = f.replace(/\.json$/, "");
  // A copy made after this page read /api/subjects: History's forest is fresher.
  const of = (row && row.copy_of) || (window.KCopyOfSeen ? KCopyOfSeen(name) : null);
  return of ? KAgentCopy(name, of) : null;
}
// An agent's copy says so in one line; its action looks at the state on the person's own target.
function paintCopyBanner() {
  const el = $("ksCopyBanner");
  if (!el) return;
  const cp = agentCopyOf(loadedFile);
  const b = cp && window.KCopyBanner ? KCopyBanner(nameOfFile(loadedFile), cp.base) : null;
  if (!b) { el.hidden = true; el.textContent = ""; return; }
  el.hidden = false;
  el.innerHTML = `<span>${escHtml(b.text)}</span> <button type="button" class="se-btn">` +
    `${escHtml(b.action)}</button>`;
  el.querySelector("button").onclick = () => {
    const shown = SHOWN[loadedFile];
    const al = (VINDEX && VINDEX.aliases) || {};
    const vid = LOOK ? LOOK.vid : (shown && (shown.patch_version || shown.version)) ||
      al["current:" + nameOfFile(loadedFile)] || al[loadedFile] || null;
    if (vid && window.KSubject) KSubject.navigate({ file: b.target + ".json", look: vid });
  };
}
// /api/version/<id>/artifact re-proves the snapshot's hashes (409 "integrity").
async function fetchLookArtifact(desc) {
  const t = await Panes.httpJson("api/version/" + encodeURIComponent(desc.id) +
                                 "/artifact", { cache: "no-cache" });
  if (!t.ok || !t.json || t.json.ok === false)
    return { why: (t.json && t.json.error) || (t.sent ? "HTTP " + t.status : "the serve did not answer"),
             slim: !!(t.json && t.json.code === "slim") };
  return { art: t.json };
}
// Returns loadKernel's answer, or false when superseded or the version cannot be opened.
async function startLook(file, vid, func) {
  const owner = window.KSubject?.navigation();
  const tok = ++lookTok, progressStartedAt = performance.now();
  KElapsed.loading($("sassPane"), true, "Loading version", progressStartedAt);
  let lookWhy = null;
  document.body.classList.add("ks-loading-kernel");
  let desc = null, got = null;
  lookFetching = true;
  try {
    // The projection on hand first, then one fresh read for a version made after the page read it.
    for (let fresh = false; ; fresh = true) {
      if (fresh) Panes.readChanged("vindex");
      if (fresh || !VINDEX) await loadVindex();
      // a short name resolves only when exactly one version starts with it
      const r = window.KVName ? KVName.resolve(vid) : { id: vid };
      if (r.id && r.id !== vid) {
        if (lookWant && lookWant.vid === vid && lookWant.file === file) lookWant.vid = r.id;
        vid = r.id;
      }
      lookWhy = r.ambiguous ? `${vid} names more than one version (` +
        r.ambiguous.slice(0, 3).join(", ") + (r.ambiguous.length > 3 ? /* not a wait: an abbreviated value or static text. */ ", …" : "") +
        "): the link needs more of the id." : null;
      desc = lookBelongs(file, vid);
      if (desc || fresh) break;
    }
    if (desc) got = await fetchLookArtifact(desc);
  } catch (e) { got = { why: (e && e.message) || String(e) }; }
  finally { if (tok === lookTok) lookFetching = false; }
  if (tok !== lookTok || !lookWant || lookWant.vid !== vid || lookWant.file !== file)
    return false;
  if (window.KSubject && !KSubject.ownsNavigation(owner)) {
    cancelSubjectLoad();
    return false;
  }
  document.body.classList.remove("ks-loading-kernel");
  if (!desc || !got || !got.art) {
    KElapsed.loading($("sassPane"), false);
    lookWant = null;
    if (LOOK || loadedFile !== file) {
      hashExtras = { file, func: func || null, version: null, keep: true };
      await loadKernel(file, undefined, { navigation: owner });
    } else announceSubject();
    // a slim note's Work from here builds the version of `file`, the kernel asked for (not whatever loaded)
    const slim = !!(desc && got && got.slim);
    _kernelHashWarn(!desc ? "look-not-here" : slim ? "look-slim" : "look-failed", 0, vid, null,
                    slim ? file : desc ? got && got.why : lookWhy);
    return false;
  }
  hashExtras = { file, func: func || null, version: null, keep: true };
  return loadKernel(file, got.art, { navigation: owner, progressStartedAt, look: { vid, file, desc } });
}

// Work from here (HISTORY_STATE_CONTRACTS.md §1.6, §2.2): save the unbuilt text as a draft, then POST /api/checkout.
// The look's history entry is replaced so Back does not land in it; a toast offers Undo.
const LOOK_PASS_HEADER = "X-KScope-Look-Pass";
// The ops a look may send, only with the one-use pass Work from here mints.
const LOOK_PASS_OPS = ["checkout", "reset", "checkout_repair", "draft_save", "draft_drop"];
let lookPass = null;
// Drafts save the working copy's unbuilt text, so the autosave runs in a look too.
const DRAFT_PASS = Math.random().toString(36).slice(2) + Date.now().toString(36);
const DRAFT_OPS = new Set(["draft_save", "draft_drop"]);
let wfhBusy = null;
let undoWaiting = null;       // the file whose arrow waits for the build on screen (undoStep)
// one live draft per (person, tab, target, state)
const TAB_ID = (() => {
  const mint = () => "tab-" + Math.random().toString(36).slice(2, 12);
  try {
    let t = sessionStorage.getItem("kscope.tab");
    if (!t) { t = mint(); sessionStorage.setItem("kscope.tab", t); }
    return t;
  } catch (e) { return mint(); }
})();
const nameOfFile = (file) => String(file || "").replace(/\.json$/, "");
const draftKey = (name) => "kscope.draft." + name;
const shortVid = (v) => (v ? (window.KVName ? KVName.short(v) : String(v).slice(0, 10)) : "?");
// The working state this page shows per target: a checkout's `expect` and a draft's base. Never a fresh
// server read: a copy that moved behind the page must refuse, not be accepted unseen.
const SHOWN = Object.create(null);
// the saved version of `name`'s active SASS patch, or null when none is active
function activePatchVid(name) {
  if (!(ACTIVE_SASS_TARGET > 0)) return null;
  const rec = ACTIVE_SASS_META && ACTIVE_SASS_META.record;
  return (rec && rec.version_id) || ((VINDEX && VINDEX.aliases) || {})["patch:" + name + ":p" + ACTIVE_SASS_TARGET] || null;
}
// file -> {state, from}: working copies Work from here rebuilt from an older state's source
const REBUILT = Object.create(null);
// `onShown` runs once SHOWN holds what is on screen, or was left alone because that is not known, and before the
// listeners repaint for it, which take some ms (app.js refreshActiveSassNow's onActive).
function noteShown(onShown) {
  const state = recordShown();
  // the state is recorded and announced whatever the caller's step does
  if (onShown) { try { onShown(); } catch (e) { console.error("noteShown onShown", e); } }
  if (state) announceWorking(state);
}
// The saved state on screen into SHOWN -> that state's id, or null when it is not known.
function recordShown() {
  if (LOOK || !loadedFile || !VINDEX || isPreVerifyArtifact(DATA)) return null;
  const name = nameOfFile(loadedFile);
  const al = VINDEX.aliases || {};
  const version = al["current:" + name] || al[loadedFile] || null;
  // a catalog alias that moved past the loaded artifact is not what the editor shows
  const desc = version && (VINDEX.versions || []).find(v => v && v.id === version);
  const onScreen = DATA && DATA.cubin_sha256;
  if (!desc || !onScreen || (desc.hashes || {}).cubin_sha256 !== onScreen) return null;
  const pv = activePatchVid(name);
  if (!version) return null;
  SHOWN[loadedFile] = { version, patch_version: pv, patch: ACTIVE_SASS_TARGET > 0 ? ACTIVE_SASS_TARGET : 0 };
  return pv || version;
}
function announceWorking(state) {
  // The working state moved, so the result tabs follow it (outputpane.js followWorking), but only once the active
  // patch is known, so a base state never flips to its patch a moment later.
  const sentKey = loadedFile + "@" + state;
  if (!ACTIVE_SASS_RESOLVED || WORKING_SENT.last === sentKey) return;
  WORKING_SENT.last = sentKey;
  try {
    document.dispatchEvent(new CustomEvent("kscope:working",
      { detail: { file: loadedFile, state } }));
  } catch (e) {}
  learnRebuilt(loadedFile, state);
  if (FUNC) updateWavePane(FUNC);
}
const WORKING_SENT = { last: null };
// Read from vindex or History, never page memory alone, so the chip survives a reload.
async function learnRebuilt(file, state) {
  if (!file || !state) return;
  const from = ((VINDEX && VINDEX.aliases) || {})["rebuilt:" + nameOfFile(file) + ":" + state];
  if (from) {
    REBUILT[file] = { state, from };
    if (window.KStateBar) KStateBar.repaint();
    return;
  }
  if (REBUILT[file] && REBUILT[file].state !== state) delete REBUILT[file];
  if (window.KStateBar) KStateBar.repaint();
  if (serveNow() === null || !window.Panes || !Panes.httpPost) return;
  // the History read the state bar makes anyway, once it has seen this state
  const nodes = (await treeFresh(file)) || [];
  const ev = nodes.filter(n => n && n.op === "checkout" && n.version_id === state &&
                               n.rebuilt_from_source === true)
    .sort((a, b) => (a.t || 0) - (b.t || 0) || (a.seq || 0) - (b.seq || 0)).pop();
  if (!ev || loadedFile !== file || shownState(file) !== state) return;
  REBUILT[file] = { state, from: ev.from_state || null };
  if (window.KStateBar) KStateBar.repaint();
}
const shownState = (file) => {
  const s = SHOWN[file];
  return s ? (s.patch_version || s.version) : null;
};

// Reads that only refresh what a pane shows wait for a step to settle. An inline SASS edit makes two writes a moment
// apart (the build, then its patch), and each reply, the subject change it causes and the working state it learns
// all ask for the same lists again, while readshare.js cannot merge a read across a write. So such a read runs
// STEP_SETTLE_MS after it is first asked for, whatever is still in flight, and a newer ask for the same thing replaces
// the older one. A caller that acts on the answer (undoStep) reads for itself.
const STEP_SETTLE_MS = 100;
let stepTimer = null;
const stepWork = new Map();        // what to read once settled, by what it refreshes
function runSettledReads() {
  stepTimer = null;
  const work = Array.from(stepWork.values());
  stepWork.clear();
  work.forEach((read) => read());
}
function afterStep(key, read) {
  stepWork.set(key, read);
  if (stepTimer === null) stepTimer = setTimeout(runSettledReads, STEP_SETTLE_MS);
}

// The target's History events (exp_tree), read once per target and again after anything that may move its working
// copy (an op's reply, a checkout, a catalog refresh, a new working state): undefined until the first read lands,
// null without a serve. The last read stays while the next one runs; news in one task costs one read, and news
// while it runs marks it stale, so the next call reads again (after a step, readshare.js's fresh window answers
// that one); a failed read is asked again on the next call. Only the first read goes at once, because a later one
// waits for the step to settle (afterStep).
const TREE = Object.create(null);
function treeNodes(file) {
  if (!file) return undefined;
  const c = TREE[file] || (TREE[file] = { nodes: undefined, stale: true, busy: false, gen: 0 });
  if (c.stale && !c.busy) {
    c.busy = true;
    (async () => {
      await new Promise(r => (c.nodes === undefined ? setTimeout(r, 0) : afterStep("tree:" + file, r)));
      const gen = c.gen;
      let nodes;
      try {
        if (!(window.Panes && Panes.httpPost && (await serveStatus()))) {
          nodes = null; whenServe("tree:" + file, () => treeChanged(file));
        } else {
          const t = await Panes.httpPost("api/exp_tree", { name: nameOfFile(file) });
          if (t.ok && t.json && Array.isArray(t.json.nodes)) nodes = t.json.nodes;
        }
      } catch (e) { /* asked again */ }
      c.busy = false;
      if (nodes === undefined) { treeSettled(c, c.nodes); return; }
      c.nodes = nodes;
      if (c.gen === gen) c.stale = false;
      if (window.KStateBar) KStateBar.repaint();
      if (window.KSassArch) KSassArch.paint();     // its time is the newest build History names
      // changed while it was read: a waiter wants the read after the change
      if (!c.stale) treeSettled(c, nodes);
      else if (c.waiters && c.waiters.length) treeNodes(file);
    })();
  }
  return c.nodes;
}
// The target's History events from a read begun after its last change, or the last ones when a read fails.
function treeFresh(file) {
  const now = treeNodes(file);
  const c = file ? TREE[file] : null;
  if (!c || !c.stale) return Promise.resolve(now);
  return new Promise((resolve) => (c.waiters || (c.waiters = [])).push(resolve));
}
function treeSettled(c, nodes) {
  const ws = c.waiters || [];
  c.waiters = [];
  ws.forEach((resolve) => resolve(nodes));
}
// `learned`: the page learned its working state (a load): a first read still in flight is as new
function treeChanged(file, learned) {
  const c = file && TREE[file];
  if (c && !(learned && c.nodes === undefined)) { c.stale = true; c.gen++; }
}
const versionDesc = (vid) => ((VINDEX && VINDEX.versions) || []).find(v => v && v.id === vid) || null;
const isoSec = (iso) => { const t = Date.parse(iso || ""); return isFinite(t) ? t / 1000 : NaN; };

// Who made a state: the actor of the History event that created the version, within 2 minutes of its created_at
// (a later rebuild of the same bytes names the same version).
const CREATED_SLACK_S = 120;
function stateActor(file, vid) {
  if (!file || !vid) return null;
  const made = isoSec((versionDesc(vid) || {}).created_at);
  const nodes = isFinite(made) ? treeNodes(file) : null;
  if (!nodes) return null;
  const ev = nodes.filter(n => n && n.kind === "event" && n.version_id === vid &&
      n.op !== "checkout" && n.op !== "patch_history" && Number.isFinite(n.t) &&
      Math.abs(n.t - made) <= CREATED_SLACK_S)
    .sort((a, b) => Math.abs(a.t - made) - Math.abs(b.t - made))[0] || null;
  return ev && typeof ev.actor === "string" && ev.actor ? ev.actor : null;
}

// When `vid` last became the target's working copy: the newest History event that names it (a build that made its
// bytes again keeps its old created_at, the 02-06 lesson), or your own undo step onto it. {t (s), op} or null.
// builtOnly: the newest build of it (the SASS pane's build chip, sassarch.js).
const BUILD_OPS = new Set(["recompile", "recompile_upgrade", "project_build", "kernel_new", "import_binary"]);
function stateSince(file, vid, builtOnly) {
  if (!file || !vid) return null;
  const name = nameOfFile(file);
  let best = null;
  for (const n of treeNodes(file) || [])
    if (n && n.kind === "event" && n.version_id === vid && n.name === name && Number.isFinite(n.t) &&
        (!builtOnly || BUILD_OPS.has(n.op)) && (!best || n.t > best.t)) best = { t: n.t, op: n.op || "" };
  if (builtOnly) return best ? Object.assign(best, { built: true }) : null;
  // your own step onto it, when clearly later (an entry is pushed a moment after its build's event)
  const u = UNDO && UNDO.file === file ? UNDO : null;
  const here = u && u.entries ? u.entries[u.cursor] : null;
  if (here && here.state === vid && Number.isFinite(here.t) && (!best || here.t > best.t + 2))
    best = { t: here.t, op: here.label === "build" ? "recompile" : "step" };
  return best ? Object.assign(best, { built: BUILD_OPS.has(best.op) }) : null;
}

// The newest version of the target made after its working copy last became what it is: news, never a version the
// working copy was built past. null when there is none; undefined while unknown (History is being read: nothing
// flashes). Without History (its read failed) the newest cannot be known, so undefined too: a build of an older
// version's code keeps its old created_at (the 02-06 lesson), and created_at alone would point at a discarded variant.
function newerState(file) {
  const f = file || loadedFile;
  const w = f ? (shownState(f) || trueWorking(f)) : null;
  if (!w || !VINDEX) return undefined;
  if (!treeNodes(f)) return undefined;
  // this page's own build of it is running: its version can reach the catalog before the build's reply, and is
  // never news (after the reply, BUILT_HERE below names it)
  const L = typeof LiveEdit !== "undefined" ? LiveEdit : null;
  if (f === loadedFile && L && L.isBuildingCurrent && L.isBuildingCurrent()) return undefined;
  const s = stateSince(f, w);
  let bestT = Math.max(isoSec((versionDesc(w) || {}).created_at) || -Infinity, s ? s.t : -Infinity);
  if (!isFinite(bestT)) return undefined;
  // a state of your own steps is not news: an instant undo (patch_history, no History event) keeps the entry's
  // old time, so the state undone would read as newer than the one you stepped back to
  const u = UNDO && UNDO.file === f ? UNDO : null;
  const mine = new Set(((u && u.entries) || []).map(e => e && e.state));
  let best = null;
  for (const v of VINDEX.versions || []) {
    if (!v || v.id === w || mine.has(v.id) || (v.resources || {}).original_artifact !== f) continue;
    if (typeof BUILT_HERE !== "undefined" && BUILT_HERE.has(v.id)) continue;   // this page's own build
    const t = isoSec(v.created_at);
    if (t > bestT) { best = v; bestT = t; }
  }
  return best ? { vid: best.id, created_at: best.created_at, label: best.label || "" } : null;
}

// A cold `#s=` link's true working state: current version plus active patch; a failed patches read is asked again.
const TRUE_WORKING = Object.create(null);
const TRUE_WORKING_RETRY_MS = 3000;
const TRUE_WORKING_TRIES = 5;
const TRUE_WORKING_FAILED = Object.create(null);
// Each read's number per file: only the latest read (the one that set the "…" marker) may write the answer, count a
// failure or give up, so a read a working event made stale cannot wipe a newer read's marker.
const TRUE_WORKING_GEN = Object.create(null);
// Whether the serve answers: the page's status, else a fresh read, which brings the whole page back when it lands.
async function serveKnown() {
  if (await serveStatus()) return true;
  return !!(window.Panes && Panes.refreshStatus && (await Panes.refreshStatus().catch(() => null)));
}
// A /api/patches reply's active patch and the version it built: its record's, else the vindex alias.
function activePatchVersion(st, al, name) {
  const active = st && Number(st.active_patch) > 0 ? Number(st.active_patch) : 0;
  if (!active) return { active, pv: null };
  const rec = (st.patches || {})[String(active)] ||
    (Array.isArray(st.stack) ? st.stack.find(x => x && x.id === active) : null);
  return { active, pv: (rec && rec.version_id) || al["patch:" + name + ":p" + active] || null };
}
// The serve's answer to which state is working is still on its way: trueWorking asked and nothing came back yet, or a
// read failed and it asks again (TRUE_WORKING_TRIES in all). Once it has given up, nothing is pending.
function workingPending(file) {
  const f = TRUE_WORKING_FAILED[file];
  return TRUE_WORKING[file] === /* not a wait: an abbreviated value or static text. */ "…" || (TRUE_WORKING[file] === undefined && !!f && f.n < TRUE_WORKING_TRIES);
}
function trueWorking(file) {
  const w = TRUE_WORKING[file];
  if (w !== undefined) return w === /* not a wait: an abbreviated value or static text. */ "…" ? null : w;
  const f = TRUE_WORKING_FAILED[file];
  if (f && Date.now() - f.t < TRUE_WORKING_RETRY_MS) return null;
  TRUE_WORKING[file] = /* not a wait: an abbreviated value or static text. */ "…";
  const gen = TRUE_WORKING_GEN[file] = (TRUE_WORKING_GEN[file] || 0) + 1;
  const mine = () => TRUE_WORKING_GEN[file] === gen;
  (async () => {
    try {
      if (!VINDEX) await loadVindex();
      const name = nameOfFile(file);
      const al = (VINDEX && VINDEX.aliases) || {};
      const version = al["current:" + name] || al[file] || null;
      if (!(await serveKnown())) throw new Error("status read failed");
      if (!mine()) return;
      const st = window.Panes && Panes.fetchPatches ? await Panes.fetchPatches(name) : null;
      if (!st) throw new Error("patches read failed");
      if (!mine()) return;
      TRUE_WORKING[file] = activePatchVersion(st, al, name).pv || version;
      delete TRUE_WORKING_FAILED[file];
    } catch (e) {
      // Nothing is kept; the read re-arms itself a few times so an idle page recovers with the serve.
      if (!mine()) return;
      delete TRUE_WORKING[file];
      // (a visitor's preview: the door answers the same each time, so one failed read settles it)
      const n = Panes.preview() ? TRUE_WORKING_TRIES : ((TRUE_WORKING_FAILED[file] || {}).n || 0) + 1;
      TRUE_WORKING_FAILED[file] = { t: Date.now(), n };
      if (n < TRUE_WORKING_TRIES)
        setTimeout(() => { if (trueWorking(file) === null && window.KStateBar) KStateBar.repaint(); },
                   TRUE_WORKING_RETRY_MS + 50);
      // the reads gave up: the crumb stops waiting (workingPending is false now) and shows what is known, "N saved"
      else if (window.Breadcrumb && Breadcrumb.render && window.KSubject) Breadcrumb.render(KSubject.current());
      return;
    }
    if (window.KStateBar) KStateBar.repaint();
    // the crumb's version face reads the working state too (app_nav.js crumbChoices)
    if (window.Breadcrumb && Breadcrumb.render && window.KSubject) Breadcrumb.render(KSubject.current());
    if (window.KPair && KPair.refresh) KPair.refresh();
  })();
  return null;
}
// The target's working state read now from the serve (the catalog's current build and the active patch), for a
// choice that must not rest on the state the page kept (another tab may have built or patched since); null when
// either read fails.
async function workingNow(file) {
  try {
    Panes.readChanged("vindex");
    await loadVindex();
    const name = nameOfFile(file);
    const al = (VINDEX && VINDEX.aliases) || {};
    const version = al["current:" + name] || al[file] || null;
    if (!(await serveKnown())) return null;
    const st = window.Panes && Panes.fetchPatches ? await Panes.fetchPatches(name) : null;
    return st ? activePatchVersion(st, al, name).pv || version : null;
  } catch (e) { return null; }
}
document.addEventListener("kscope:working", (e) => {
  const f = e && e.detail && e.detail.file;
  // A new working state: any read in flight is stale, and the next read starts with its full TRUE_WORKING_TRIES.
  // Nothing is read here: noteShown, the event's sender, sets the shown state first, and the next reader takes it
  // (or asks trueWorking again).
  if (f) {
    delete TRUE_WORKING[f]; delete TRUE_WORKING_FAILED[f];
    TRUE_WORKING_GEN[f] = (TRUE_WORKING_GEN[f] || 0) + 1;
    treeChanged(f, true);
  }
});

// The serve's status, which panes_base.js owns (statusNow): undefined until a read answers, null when the page's first
// read failed and none has landed since. serveStatus awaits the first read.
const serveNow = () => (window.Panes && Panes.statusSync ? Panes.statusSync() : undefined);
async function serveStatus() {
  return (window.Panes && Panes.probeStatus && (await Panes.probeStatus().catch(() => null))) || null;
}
// Work a reader skipped because the serve had not answered runs again, once, when a status lands, and the state bar
// repaints with every status: Work from here and Measure wait for the serve's answer.
const SERVE_REDO = new Map();
// A status that landed while the reader waited for the first one's null runs the redo at once.
const whenServe = (key, redo) => (serveNow() ? redo() : SERVE_REDO.set(key, redo));
if (window.Panes && Panes.onStatus) Panes.onStatus((st) => {
  if (st) { const redo = Array.from(SERVE_REDO.values()); SERVE_REDO.clear(); redo.forEach((fn) => fn()); }
  if (window.KStateBar) KStateBar.repaint();
});

async function wfhPost(op, body) {
  const headers = { "Content-Type": "application/json" };
  if (lookPass) headers[LOOK_PASS_HEADER] = lookPass.token;
  else if (DRAFT_OPS.has(op)) headers[LOOK_PASS_HEADER] = DRAFT_PASS;
  return Panes.httpPost("api/" + op, body, { headers });
}

// The nvcc release that built the state's base against this serve's, for "exact rebuild uncertain".
function lookToolchain(desc) {
  if (!desc) return null;
  const lin = desc.lineage || {};
  const base = lin.parent_id && desc.capabilities &&
    desc.capabilities.source_recompilable === false
    ? (((VINDEX && VINDEX.versions) || []).find(v => v && v.id === lin.parent_id) || null)
    : desc;
  const then = base && base.build && base.build.toolchain && base.build.toolchain.nvcc;
  const st = serveNow();
  const raw = st && st.toolchain && st.toolchain.nvcc_release;
  const now = raw ? (String(raw).match(/\d+(?:\.\d+)*/) || [null])[0] : null;
  return then ? { then: String(then), now, drift: !!(now && now !== String(then)) } : null;
}

// The working state as the server judges `expect`, read fresh: in look mode the page's patch state is the look's.
async function workingExpect(file, fresh) {
  const name = nameOfFile(file);
  if (fresh || !VINDEX) {
    if (fresh) Panes.readChanged("vindex");
    await loadVindex();
  }
  const al = (VINDEX && VINDEX.aliases) || {};
  const version = al["current:" + name] || al[file] || null;
  const { active, pv } = activePatchVersion(await Panes.fetchPatches(name), al, name);
  return { version, patch_version: pv, patch: active };
}

// The browser keeps a copy of the unbuilt text until the server acknowledges it.
let DRAFT_SEQ = 0;
// The server keeps the newest of one draft, so a late older autosave never replaces a newer save.
const nextDraftSeq = () => Date.now() * 1000 + (++DRAFT_SEQ % 1000);
async function saveDraft(name, baseState, files, editor) {
  if (DELETED_NAMES.has(name)) return { ok: false, why: "the kernel was deleted" };
  const ed = editor || "source";
  const rec = { name, base_state: baseState || null, editor: ed,
                tab: TAB_ID, files, seq: nextDraftSeq() };
  // A stamped preview keeps no copy: nothing there reads one (offerDrafts offers none), and the net stops the save
  // whose answer would remove it. Where personstore.js did not run, its storage is not the page's to write either.
  if (ed === "source" && storageIsMine() && !stampedPreview())
    try { localStorage.setItem(draftKey(name), JSON.stringify(Object.assign({ t: Date.now() }, rec))); }
    catch (e) {}
  const sent = wfhPost("draft_save", rec);
  DRAFT_INFLIGHT.add(sent);
  let r;
  try { r = await sent; } finally { DRAFT_INFLIGHT.delete(sent); }
  if (r.ok && r.json && r.json.ok) {
    if (ed === "source" && storageIsMine())     // a save that comes back after someone else signed in removes nothing
      try { localStorage.removeItem(draftKey(name)); } catch (e) {}
    return { ok: true, id: r.json.id, t: r.json.t };
  }
  // retry: the kernel was busy (a create or import held it past the save's bound), so nothing was saved yet
  return { ok: false, why: (r.json && r.json.error) || ("HTTP " + r.status),
           retry: !!(r.json && r.json.retry === true) };
}

// A replaced history entry: a look of the state now worked on must not be one Back away.
async function showWorking(file, owner = window.KSubject?.navigation()) {
  if (window.KSubject && !KSubject.ownsNavigation(owner)) return false;
  const keepFn = loadedFile === file ? FUNC : null;
  cancelSubjectLoad();
  lookWant = null;
  lookTok++; lookFetching = false;
  if (window.KSubject && KSubject.pushLook) KSubject.pushLook(file, keepFn, null, true);
  hashExtras = { file, func: keepFn, version: null, keep: true };
  Panes.readChanged("vindex");
  await loadKernel(file, undefined, { navigation: owner });
  await loadVindex();
}

// `offer`: only offer it, as for a draft a restore kept (staleness.js), never put it in a clean editor.
function offerSourceDraft(file, files, offer) {
  const working = LiveEdit.workingTexts ? LiveEdit.workingTexts() : null;
  const paths = Object.keys(files || {});
  const fits = working ? paths.every(p => Object.prototype.hasOwnProperty.call(working.files, p))
    : paths.length === 1 && paths[0] === "";
  KStateBar.offer(fits ? offer : Object.assign({}, offer, {
    putText: "Save files", putTitle: "Download these saved edits, keeping every file's path",
    put: () => {
      if (LOOK || loadedFile !== file) return;
      FileWatch.downloadTexts(files);
    },
  }));
}

async function putBackDraftFor(name, state, id, offer) {
  const t = await Panes.httpJson("api/drafts?name=" + encodeURIComponent(name),
                                 { cache: "no-store" });
  const all = (t.ok && t.json && Array.isArray(t.json.drafts)) ? t.json.drafts : [];
  // `id`: that one draft (a reset's own), never another saved on the same state
  const d = all.find(x => x && x.base_state === state && x.editor === "source" &&
                     (!id || x.id === id));
  if (!d || !window.LiveEdit || !LiveEdit.putBack) return null;
  // the page may have moved while the list was fetched
  const file = name + ".json";
  if (LOOK || loadedFile !== file) return null;
  const wt = LiveEdit.workingTexts ? LiveEdit.workingTexts() : null;
  if (offer || !wt || wt.file !== file || wt.dirty) {
    offerSourceDraft(file, d.files || {}, {
      text: "Unbuilt edits from " + clock(d.t * 1000),
      put: () => {
        if (LOOK || loadedFile !== file || !LiveEdit.putBack(d.files || {})) return;
        dropAfterSave = d.id;
        scheduleAutosave();
      },
      dismiss: () => wfhPost("draft_drop", { id: d.id }),
    });
    return null;
  }
  if (!LiveEdit.putBack(d.files || {})) return null;
  // The durable copy stays until this tab's autosave holds the text.
  dropAfterSave = d.id;
  scheduleAutosave();
  return d;
}

// The SASS editor's unapplied text saved with `state` returns to that editor once loaded and clean; never applied.
// `drafts`: the target's drafts as a read just now answered them (offerDrafts), else read here.
let SASS_HELD = null;
async function putBackSassDraftFor(name, state, drafts) {
  const SE = window.SassEditor;
  if (!SE || !SE.putDraft || !window.KStateBar) return null;
  let all = drafts;
  if (!Array.isArray(all)) {
    const t = await Panes.httpJson("api/drafts?name=" + encodeURIComponent(name),
                                   { cache: "no-store" });
    all = (t.ok && t.json && Array.isArray(t.json.drafts)) ? t.json.drafts : [];
  }
  const d = all.find(x => x && x.base_state === state && x.editor === "sass");
  const file = name + ".json";
  if (!d || LOOK || loadedFile !== file) return null;
  const fn = Object.keys(d.files || {})[0];
  const text = fn ? d.files[fn] : null;
  if (typeof text !== "string") return null;
  const putWhenReady = async () => {
    for (let i = 0; i < 75; i++) {
      if (LOOK || loadedFile !== file || shownState(file) !== state) return false;
      const c = SE.current ? SE.current() : null;
      if (c && c.function === fn) {
        if (!SE.putDraft(fn, text)) return false;
        // The saved draft stays until applied, typed back or saved again: nothing autosaves the SASS editor.
        SASS_HELD = { file, state, fn, id: d.id };
        return true;
      }
      await new Promise(r => setTimeout(r, 200));
    }
    return false;
  };
  const open = SE.isOpen && SE.isOpen();
  const sub = SE.subject ? SE.subject() : null;
  if (open && (!sub || sub.func === fn || sub.func == null) && await putWhenReady()) {
    KStateBar.toast("Your unapplied SASS edits from " + clock(d.t * 1000) + " are back (not applied)");
    return d;
  }
  if (KStateBar.offering && KStateBar.offering()) return null;
  KStateBar.offer({
    text: "Unapplied SASS edits from " + clock(d.t * 1000),
    put: async () => {
      if (LOOK || loadedFile !== file) return;
      if (SE.show) SE.show();
      if (!await putWhenReady())
        KStateBar.toast("The SASS editor holds other typing: the saved edits stay saved",
                        { kind: "bad" });
    },
    dismiss: () => wfhPost("draft_drop", { id: d.id }),
  });
  return null;
}

// The 2 s autosave and the pagehide copy (§2.4): a dirty editor's text becomes this tab's draft of the state.
let autosaveTimer = null;
let liveDraft = null;
let dropAfterSave = null;
// A save the serve answers busy (a create or import holds the kernel) is tried again, each wait twice the last, up
// to 30 s, so a family that stays busy is not asked every few seconds while the tab stays open.
const AUTOSAVE_MS = 2000, AUTOSAVE_MAX_MS = 30000;
let autosaveRetryMs = AUTOSAVE_MS;
function scheduleAutosave(ms = AUTOSAVE_MS) {
  clearTimeout(autosaveTimer);
  autosaveTimer = setTimeout(autosaveNow, ms);
}
async function autosaveNow() {
  // A stamped preview saves nothing: the net stops a draft_save, and one it stops within a second of a press asks to
  // sign in (preview.js askIfPressed), even when that press only moved the caret. A page in preview by its status
  // alone still saves: the net stops the save there too, but the copy saveDraft keeps first holds what was typed.
  if (wfhBusy || !window.LiveEdit || !LiveEdit.workingTexts || stampedPreview()) return;
  // The working copy's models, also while a look is on screen: typing just before a look is saved too.
  const wt = LiveEdit.workingTexts();
  if (!wt || !wt.file) return;
  const file = wt.file;
  if (!wt.dirty) {
    if (liveDraft && liveDraft.file === file) {
      wfhPost("draft_drop", { id: liveDraft.id });
      liveDraft = null;
    }
    return;
  }
  const state = shownState(file);
  if (!state || serveNow() === null) return;
  return saveWorkingDraft(file, state, wt.files);
}
async function saveWorkingDraft(file, state, files) {
  const r = await saveDraft(nameOfFile(file), state, files);
  if (!r.ok && r.retry && !wfhBusy) {
    autosaveRetryMs = Math.min(2 * autosaveRetryMs, AUTOSAVE_MAX_MS);
    scheduleAutosave(autosaveRetryMs);
  }
  if (r.ok) autosaveRetryMs = AUTOSAVE_MS;
  if (!r.ok || wfhBusy) return r.ok;
  liveDraft = { file, id: r.id };
  if (dropAfterSave && dropAfterSave !== r.id) wfhPost("draft_drop", { id: dropAfterSave });
  dropAfterSave = null;
  return true;
}
if (typeof window !== "undefined") {
  window.addEventListener("pagehide", () => {
    try {
      // a visitor's preview saves nothing, and a beacon goes around its net (preview.js)
      if (!window.LiveEdit || !LiveEdit.workingTexts || Panes.preview()) return;
      const wt = LiveEdit.workingTexts();
      const state = wt && shownState(wt.file);
      if (!wt || !wt.dirty || !state || DELETED_NAMES.has(nameOfFile(wt.file))) return;
      const rec = { name: nameOfFile(wt.file), base_state: state, editor: "source",
                    tab: TAB_ID, files: wt.files, seq: nextDraftSeq() };
      const body = JSON.stringify(rec);
      if (!storageIsMine()) return;              // someone else's browser now: their front refuses the save too
      try { localStorage.setItem(draftKey(rec.name), JSON.stringify(Object.assign({ t: Date.now() }, rec))); }
      catch (e) {}
      // A request that outlives the page. On a studio with people it says whose page this is, which a beacon
      // cannot, so the front refuses it when someone else has signed in on this browser since (kssession.js).
      const whose = window.KSession && KSession.pagePerson;
      if (body.length >= 60000) return;
      if (whose && KSession.raw)
        KSession.raw("api/draft_save", { method: "POST", keepalive: true, body, redirect: "error",
          headers: { "Content-Type": "application/json", "X-KScope-Page-Person": whose } }).catch(() => {});
      else if (!document.documentElement.getAttribute("data-kg-person") && navigator.sendBeacon)
        navigator.sendBeacon("api/draft_save", new Blob([body], { type: "application/json" }));
    } catch (e) {}
  });
}

// The page's one clock (fmt.js): "16:04" today, "10-30 16:04" on another day, as every other stamp reads.
const clock = (t) => fmtWhenShort(t);

// Make `vid` of `file` the working copy. `via`: "look", "undo", "redo" or "reset". `opts.activate` (a patch id,
// 0 = base) makes it instant: patch_history activate, no build; "reset" posts /api/reset with `opts.to` (a
// bookmark's name, "original" or the state); otherwise POST /api/checkout.
async function checkoutState(file, vid, via, opts) {
  const owner = window.KSubject?.navigation();
  if (wfhBusy || !file || !vid) return { ok: false };
  const o = opts || {};
  const arrow = via === "undo" || via === "redo";
  const instant = arrow && Number.isInteger(o.activate) && o.activate >= 0;
  const name = nameOfFile(file);
  if (loadedFile !== file) {
    KStateBar.toast("Nothing changed: open " + name + " first (the page moved to " +
                    nameOfFile(loadedFile) + ")", { kind: "bad" });
    return { ok: false };
  }
  lookPass = { token: Math.random().toString(36).slice(2) + Date.now().toString(36),
               ops: new Set(LOOK_PASS_OPS) };
  wfhBusy = { vid, arrow, startedAt: performance.now() };
  if (window.KStateBar) KStateBar.repaint();
  if (window.KBusy) KBusy.begin("checkout", { op: instant ? "switch" : "rebuild", t0: wfhBusy.startedAt, host: "#ksStateBar",
    alive: () => !!wfhBusy, title: "Making " + shortVid(vid) + " your working copy" });
  let reply = null;
  let lookAfter = null;
  try {
    clearTimeout(autosaveTimer);
    // `expect` is the state this page showed; only a page opened at a look link asks the server.
    // `opts.expect`: the state an Undo was made for, so a page that moved on undoes nothing
    const expect = o.expect ? Object.assign({}, o.expect)
      : SHOWN[file] ? Object.assign({}, SHOWN[file])
      : await workingExpect(file, true);
    const prev = expect.patch_version || expect.version;
    // (1) The unbuilt text first, acknowledged before anything replaces it; only this target's.
    const wt0 = window.LiveEdit && LiveEdit.workingTexts ? LiveEdit.workingTexts() : null;
    const wt = wt0 && wt0.file === file ? wt0 : null;
    let draft = null;
    if (wt && wt.dirty) {
      draft = await saveDraft(name, prev, wt.files);
      liveDraft = null;
      if (!draft.ok) {
        KStateBar.toast("Nothing changed: your unbuilt edits could not be saved (" +
                        draft.why + ")", { kind: "bad" });
        return { ok: false };
      }
    }
    // The SASS editor's unapplied text the same way; auto-apply stops first so the arrival never applies it.
    const SE = window.SassEditor;
    const seSub = SE && SE.subject ? SE.subject() : null;
    let seDraft = null;
    if (SE && SE.cancelAutoApply && seSub && seSub.file === file) {
      SE.cancelAutoApply();
      const se = SE.current ? SE.current() : null;
      const text = se && se.dirty && SE.draftText ? SE.draftText() : null;
      const held = SASS_HELD && SASS_HELD.file === file ? SASS_HELD : null;
      SASS_HELD = null;
      if (held && text == null) wfhPost("draft_drop", { id: held.id });
      if (text != null) {
        const sd = await saveDraft(name, prev, { [se.function]: text }, "sass");
        if (held && sd.ok && sd.id !== held.id) wfhPost("draft_drop", { id: held.id });
        if (!sd.ok) {
          if (draft) wfhPost("draft_drop", { id: draft.id });
          KStateBar.toast("Nothing changed: your unapplied SASS edits could not be saved (" +
                          sd.why + ")", { kind: "bad" });
          return { ok: false };
        }
        seDraft = { fn: se.function, id: sd.id };
      }
    }
    // (2) the move: an activate (instant) or the checkout
    // a patch whose version is not recorded yet goes by its number (serve/checkout_ops.py:expect_now)
    const exp = { version: expect.version,
                  patch_version: expect.patch_version || (expect.patch > 0 ? "pending:p" + expect.patch : null) };
    const r = instant
      ? await wfhPost("patch_history", { name, op: "activate", patch_id: o.activate,
                                         via, expect: exp })
      : via === "reset" ? await wfhPost("reset", { name, to: o.to || vid, expect: exp,
                                                  ...(o.one ? { file: o.one } : {}) })
      : await wfhPost("checkout", { name, version_id: vid, expect: exp,
          // an arrow returns to a state this person stood on: its frozen bytes
          ...(arrow ? { via } : {}) });
    reply = r.json || {};
    if (!r.ok || reply.ok !== true) {
      // The text is still in the editor, so its draft would be offered twice.
      // (a reset that stopped for a save left the editor alone too)
      const kept = reply.nothing_changed || instant || reply.code === "saved_during_build";
      if (draft && kept) wfhPost("draft_drop", { id: draft.id });
      if (seDraft && kept) wfhPost("draft_drop", { id: seDraft.id });
      const why = reply.error || ("HTTP " + r.status);
      if (reply.code === "checkout_incomplete") {
        KStateBar.broken({ text: reply.error, name, id: reply.checkout_id,
                           prev: (reply.previous || {}).state });
      } else if (arrow) {
        // An arrow never stops with a dialog: the state opens in look mode with the reason (§2.3).
        lookAfter = why;
      } else if (reply.code === "saved_during_build") {
        // A save landed while the reset ran (serve/reset_ops.py): the serve kept it and stopped where it was, so its
        // own sentence says what is kept. The source strip offers the save's line, whose button reads the saved
        // file before it builds: the editor may still hold the text from before the save (livestatus.js).
        KStateBar.toast(why, { kind: "bad", ms: 12000 });
        if (loadedFile === file && window.LiveEdit && LiveEdit.showSaved) LiveEdit.showSaved(reply);
      } else if (reply.nothing_changed === false || reply.rollback_error) {
        // a project reset whose build refused after its write-back, and whose rollback failed
        KStateBar.toast((via === "reset" ? "The reset" : "Work from here") + " stopped part way: " +
                        (reply.rollback_error || why) +
                        " (" + why + ")", { kind: "bad" });
      } else {
        KStateBar.toast(/^Nothing changed/.test(why) ? why : "Nothing changed: " + why,
                        { kind: "bad", ms: 12000 });
      }
      return { ok: false, reply };
    }
    // (3) The editor lets go of the saved text, then the working copy loads unless the page moved meanwhile.
    if (draft && LiveEdit.dropWorkingEdits) LiveEdit.dropWorkingEdits(file, wt.files);
    // before the arrival loads, so the idle apply never lands on the destination
    if (seDraft && SE && SE.discardDraft) SE.discardDraft(seDraft.fn, false);
    const here = loadedFile === file;
    if (here) await showWorking(file, owner);
    const now = reply.version_id || (instant ? vid : null) || vid;
    offered.add(file + "@" + now);        // the arrival's draft is handled here
    const rs = reply.reset || {};
    // a project target's Work from here writes back the same way, without a reset's bookmark
    const pw = rs.project ? rs : (reply.project_write || {});
    const projectCheckout = !rs.project && !!pw.project;
    // an arrow onto a state that differs only in how it was built answers without building or writing
    const noBuild = projectCheckout && !!reply.same_source_as && !(pw.files || []).length && !reply.write_back;
    if (pw.project && !noBuild) {
      // a project reset or checkout wrote files back and built, as a pane build does: the project
      // pane, the file tabs and the target's built/stale mark all follow this news
      try {
        document.dispatchEvent(new CustomEvent("kscope:project-built", {
          detail: { project: pw.project, target: pw.target, name,
                    revision: reply.revision || null, write_back: reply.write_back || null } }));
      } catch (e) { /* a listener threw; the reset stands */ }
      // the subjects hold that mark; a reset onto the version it stood on moves no subject, so
      // the crumb repaints here (refreshAfterDelete does the same)
      (async () => {
        Panes.readChanged("subjects");
        try { await loadSubjects(); } catch (e) { return; }
        // the arrival published its subject from the subjects read before the build, so its version is the one
        // left: a target whose version moved publishes again, as any subject change does
        const cur = window.KSubject ? KSubject.current() : null;
        const moved = cur && !LOOK && loadedFile === file && cur.file === file &&
          KSubject.resolveCoords(SUBJECTS, file, cur.func).version !== cur.version;
        if (moved) announceSubject();
        else if (window.Breadcrumb && Breadcrumb.render && window.KSubject) Breadcrumb.render(KSubject.current());
        if (window.Picker && Picker.refresh) Picker.refresh();
      })();
    }
    // a reset to where you already are puts the editor back to it: the unbuilt text just saved
    // stays saved, and the toast's Undo returns it, rather than this arrival handing it back.
    // A project reset whose build lands on the state you stood on is one too: the draft it kept
    // of the project's unbuilt text is on that state, so the arrival would hand it straight back.
    // A project checkout onto the state it stands on keeps its draft the same way (project_write.draft).
    const serverDraft = via === "reset" ? rs.draft : (projectCheckout ? pw.draft : null);
    const own = serverDraft && serverDraft.base_state === now ? serverDraft : null;
    const kept = (via === "reset" && reply.unchanged && (draft || seDraft)) || !!own;
    const back = here && !kept ? await putBackDraftFor(name, now) : null;
    if (here && !kept) putBackSassDraftFor(name, now);
    const same = reply.same_cubin_as ? " · same cubin as " + shortVid(reply.same_cubin_as)
      : (reply.same_cubin_base ? " · on a same-cubin base " + shortVid(reply.same_cubin_base) : "");
    if (reply.rebuilt_from_source) REBUILT[file] = { state: now, from: reply.from_state || vid };
    else delete REBUILT[file];
    if (window.KStateBar) KStateBar.repaint();
    const extra = (draft ? " · your unbuilt edits stay with " + stateName(prev) : "") +
        (projectCheckout && pw.draft && !own ? " · the project's unbuilt text in " + pw.draft.files.join(", ") +
         " stays with " + stateName(prev) : "") +
        (back ? " · your unbuilt edits from " + clock(back.t * 1000) + " are back" : "");
    if (arrow) {
      // the other arrow is the inverse: a line only when there is news
      const line = reply.rebuilt_from_source ? String(reply.line || "Rebuilt from this state's source.")
        // a project target's state that differs only in how it was built: the arrow steps past it
        : reply.same_source_as ? stateName(vid) + " has the same source as your working copy; they differ " +
          "only in how they were built, so the working copy stays " + stateName(now)
        : projectCheckout && !reply.version_id ? "Built " + stateName(vid) + "'s source, but History did " +
          "not record the build"
        : (same ? "Now working from " + stateName(now) + same : "");
      // the project's unbuilt text the build moved aside stays a draft of this state, one press from the editor
      const aside = own && projectCheckout ? " · the project's unbuilt text in " + own.files.join(", ") +
        " is kept as a draft of " + stateName(now) : "";
      const msg = (line + extra + aside).replace(/^ · /, "");
      if (msg && !reply.unchanged)
        KStateBar.toast(msg[0].toUpperCase() + msg.slice(1), aside ? {
          action: { label: "Put back", title: "Put the project's unbuilt text back in the editor",
                    run: () => { if (!LOOK && loadedFile === file) putBackDraftFor(name, now, own.id); } } } : {});
      return { ok: true, reply };
    }
    // a reset names where it went by the bookmark, and the bookmark it left behind
    const to = via === "reset" ? (o.label || rs.label || stateName(rs.state || now)) +
      (rs.file ? " (" + rs.file + " only)" : "") : "";
    const left = (rs.before && rs.before.label ? " · where you were is bookmarked as \u201c" +
      rs.before.label + "\u201d" : "") + (reply.before_note ? " · " + reply.before_note : "") +
      (rs.draft ? " · the project's unbuilt text in " + rs.draft.files.join(", ") +
       " is kept as a draft of where you were" : "") +
      (reply.note ? " · " + reply.note : "") +
      (reply.original_error ? " · it is not marked as the original (" + reply.original_error + ")" : "") +
      // no id for the state it landed on (a project build's snapshot failed, or a rebuilt
      // original's inline SASS version was still being written): nothing to bind an Undo to
      (via === "reset" && !reply.version_id && rs.before && rs.before.label
        ? " · History did not record this build, so the bookmark \u201c" + rs.before.label +
          "\u201d is the way back" : "");
    if (kept) {
      KStateBar.toast("Back to \u201c" + (to || stateName(now)) + "\u201d · your unbuilt edits are saved", {
        action: { label: "Undo", title: "Put your unbuilt edits back in the editor",
                  run: () => {
                    if (LOOK || loadedFile !== file) return;
                    if (draft && wt && LiveEdit.putBack && LiveEdit.putBack(wt.files)) {
                      dropAfterSave = draft.id;
                      scheduleAutosave();
                    } else if (own) putBackDraftFor(name, now, own.id);
                    if (seDraft) putBackSassDraftFor(name, now);
                  } } });
      return { ok: true, reply };
    }
    const msg = reply.unchanged
      ? (to ? nameOfFile(file) + " is already at \u201c" + to + "\u201d"
         // a project checkout says where it stands (serve/reset_ops.py _checkout_reply)
         : reply.same_source_as ? stateName(vid) + " has the same source as your working copy; they differ " +
           "only in how they were built"
         : stateName(vid) + " is already your working copy")
      : to ? "Reset to \u201c" + to + "\u201d" + (reply.rebuilt_from_source || reply.rebuilt_from_bundle
          ? " (built again from its source)" : "") + left + extra
      : reply.rebuilt_from_source ? String(reply.line || "Rebuilt from this state's source.") + extra
      // a project build whose History snapshot failed names no version, so nothing can say it is this state
      : projectCheckout && !reply.version_id ? "Built " + stateName(vid) + "'s source, but History did " +
        "not record the build" + extra
      : "Now working from " + stateName(now) + same + extra;
    // No `ms`: an action toast stays until dismissed or replaced (statebar.js), so the Undo waits for the reader.
    // A project reset undoes by resetting to the star it left; a project checkout, by the undo list's step.
    // without the new state's id (its History snapshot failed) there is no state to bind it to
    const undoTo = rs.project && rs.before && rs.before.state && reply.version_id ? rs.before : null;
    KStateBar.toast(msg, (reply.unchanged || !prev || (rs.project && !undoTo) ||
                          ((via === "reset" || projectCheckout) && !reply.version_id)) ? {} : {
      // bound to this target and the state this step made: a page that moved on undoes nothing there
      action: { label: "Undo", title: "Work from " + stateName(prev) + " again",
                // the same files back (just the one a file reset changed), and only if the
                // target is still where this reset left it
                run: undoTo ? () => checkoutState(file, undoTo.state, "reset",
                                                  { to: undoTo.state, label: undoTo.label,
                                                    one: rs.file || null,
                                                    expect: { version: now, patch_version: null } })
                          : () => undoStep("undo", { file, from: now }) } });
    return { ok: true, reply };
  } catch (e) {
    KStateBar.toast("Nothing changed: " + ((e && e.message) || e), { kind: "bad" });
    return { ok: false, reply };
  } finally {
    lookPass = null;
    wfhBusy = null;
    // the move cancelled the autosave, so text still unsaved after it (a refused draft or move) is saved again
    const left = window.LiveEdit && LiveEdit.workingTexts ? LiveEdit.workingTexts() : null;
    if (left && left.dirty) scheduleAutosave();
    if (window.KStateBar) KStateBar.repaint();
    if (window.KBusy) KBusy.end("checkout");
    treeChanged(file);
    // A checkout the serve took read the list in its own reply (noteStepReply), so this read goes only if that one
    // is behind. One it refused (another tab moved the copy, say) or never sent read nothing, so this one always goes.
    refreshUndo(file, !!(reply && reply.ok === true && reply.upgrade_pending !== true));
    if (lookAfter !== null) lookAtRefused(file, vid, lookAfter);
  }
}

// Undo/redo (§1.3, §2.3; serve/undo_list.py keeps one list per person and target): an arrow moves one entry,
// instantly for a base or retained patch, else by checkout; both send `via`, so nothing is pushed.
const UNDO_OPS = new Set(["recompile", "recompile_upgrade", "sass_textedit", "inline_sass",
  "kbox_reschedule", "import_binary", "kernel_new", "checkout", "reset", "patch_history",
  "compileiq_apply", "project_build", "project_build_upgrade"]);
let UNDO = null;
let undoTok = 0;
// The versions index row of `vid`, or null. The state bar names each of the undo list's hundred entries on every
// paint, and a search of thousands of versions per name was most of a press's paint, so the ids are mapped to their
// places once per array and length (putVersionRow replaces a row by id in place, or appends one). The row is read
// live; an id whose place no longer holds it, or that the map lacks, is searched for once per map.
function versionRow(vid) {
  const arr = (VINDEX && VINDEX.versions) || null;
  if (!arr) return null;
  let m = versionRow.memo;
  if (!m || m.arr !== arr || m.len !== arr.length) {
    const at = new Map();
    arr.forEach((v, i) => { if (v && typeof v.id === "string" && !at.has(v.id)) at.set(v.id, i); });
    m = versionRow.memo = { arr, len: arr.length, at, absent: new Set() };
  }
  const i = m.at.get(vid);
  if (i !== undefined && arr[i] && arr[i].id === vid) return arr[i];
  if (m.absent.has(vid)) return null;
  const j = arr.findIndex(v => v && v.id === vid);
  if (j < 0) { m.absent.add(vid); return null; }
  m.at.set(vid, j);
  return arr[j];
}
// The Split mode version `vid` was built in (docs/VERIFY_MODES.md): "off" for nvcc's compile of the source as written
// with no sub-expression split, "quick" for one split compile placing nvcc's own rows, else "full". Its build record
// says so (Waveform.splitMode, the page's one reader of a build's mode); a SASS patch has none of its own, so the build
// it stands on answers, however many edits down, as the Python lineage reader walks (versions.built_version). "full"
// for a version the catalog does not hold, and for a lineage that loops, which a damaged catalog could hold.
function builtMode(vid) {
  const seen = new Set();
  for (let d = versionRow(vid); d && !seen.has(d); ) {
    seen.add(d);
    if (d.build && typeof d.build === "object") return Waveform.splitMode(d.build);
    const lin = d.lineage || {};
    const under = lin.parent_id || lin.base_version_id;
    d = typeof under === "string" ? versionRow(under) : null;
  }
  return "full";
}
// sN once versions carry their number, else the short id.
function stateName(vid) {
  if (!vid) return "?";
  const d = versionRow(vid);
  return d && Number.isInteger(d.n) ? "s" + d.n : shortVid(vid);
}
// `out` (optional): out.why says why the serve gave no list (a busy lane past lock_wait, a refusal).
async function loadUndo(file, out) {
  const f = file || loadedFile;
  if (!f || !window.Panes || !Panes.httpPost) return null;
  if (!(await serveStatus())) { whenServe("undo", () => { if (f === loadedFile) loadUndo(f); }); return null; }
  const tok = ++undoTok;
  undoReading = f;
  const bmTok = window.KBookmarks ? KBookmarks.readStart(f) : undefined;
  let r = null;
  try { r = await Panes.httpPost("api/undo_list", { name: nameOfFile(f) }); }
  catch (e) { r = null; }
  const got = r && r.ok && r.json && r.json.ok ? Object.assign({ file: f }, r.json) : null;
  if (!got && out) out.why = (r && r.json && r.json.error) || (r && r.status ? "HTTP " + r.status : "no answer");
  // A newer read owns the bar; this caller still gets its own answer, never an older list.
  if (tok !== undoTok) return got;
  UNDO = got;
  undoReading = null;
  if (got && window.KBookmarks) KBookmarks.feed(f, got.bookmarks, bmTok);
  if (window.KStateBar) KStateBar.repaint();
  // a subject change waited for this read: it reads again only if this list is behind the state on screen
  if (undoRecheck) {
    undoRecheck = false;
    if (f === loadedFile && !undoNames(f)) loadUndo(f);
  }
  return got;
}
let undoReading = null;            // the file whose list read is on its way
let undoRecheck = false;           // a subject change asked while it was
let undoMust = false;              // a step asked: its settled read always goes
const undoNames = (file) => !!(UNDO && UNDO.file === file && UNDO.working && UNDO.working.state === shownState(file));
// The undo list again once the step has settled (afterStep): the state bar's arrows follow it. `ifMoved` (a subject
// change) asks only for a move of the state, and is answered when the step has settled, not when asked: on a loaded
// box the list a step's read brings often lands in between, and a list that names the state on screen, or a read on
// its way, needs no read of its own.
function refreshUndo(file, ifMoved) {
  if (!ifMoved) undoMust = true;
  afterStep("undo", () => {
    const must = undoMust;
    undoMust = false;
    // only while that file is on screen: a read of the one the reader left would take the bar from the one opened
    if (file !== loadedFile) return;
    if (!must && undoNames(file)) return;
    if (!must && undoReading === file) { undoRecheck = true; return; }
    loadUndo(file);
  });
}
function undoInfo() {
  const u = UNDO;
  if (!u || u.file !== loadedFile) return null;
  const pick = (i) => (i == null || !u.entries[i]) ? null
    : Object.assign({ name: stateName(u.entries[i].state) }, u.entries[i]);
  // `file`, `working` (the state the list steps from) and `undo.state` make an undoStep bound to this list
  // (sasseditor.js offerBase)
  return { file: u.file, working: u.working ? u.working.state : null,
           undo: pick(u.undo_to), redo: pick(u.redo_to), cursor: u.cursor,
           entries: u.entries.map((e, i) => Object.assign(
             { name: stateName(e.state), here: i === u.cursor }, e)) };
}
// how long an arrow waits for the page's read of the state it shows: a read takes milliseconds, and seconds
// on a box under heavy load
const UNREAD_WAIT_MS = 15000;
async function undoStep(dir, bound) {
  if (LOOK || wfhBusy || !loadedFile) return { ok: false };
  const file = loadedFile;
  if (bound && bound.file !== file) {
    KStateBar.toast("That step was on " + nameOfFile(bound.file) + ": open it to undo it",
                    { kind: "bad" });
    return { ok: false };
  }
  // Work on screen that moves the working copy (a build, its inline SASS patch, a SASS Apply) lands after a checkout
  // sent now and refuses it, so the arrow waits for it and steps from what landed. A GPU op or reschedule on this
  // kernel's family holds its lane on the serve past the checkout's 60 s wait, so it is waited for too; one on another
  // kernel is not. The family is the serve's (items/family.py:root): `__ref` twins share it, agent copies do not.
  // A build lets the page go once its verified view is on screen, but SHOWN, the state a checkout says it leaves, may
  // follow only when the read of its patch state comes back (app.js activeSassUnread): an arrow sent before then
  // leaves from the state before the build and is refused. So that read is waited for too, once the other work
  // has landed, and one that failed is asked once more (activeSassReread), for UNREAD_WAIT_MS at most from when only
  // the read is left: a read that never comes back must not hold the arrows for good, and after that the arrow goes
  // and the serve's answer decides. `readFrom` is what the page held when it began to wait for the read: a read that
  // brings another active patch brings a change nobody saw on this page (an agent's patch), and the step must not
  // take it as the state it leaves (SHOWN's rule), so it says it leaves `readFrom.shown` and the serve refuses it.
  let asked = false, readSince = null, readFrom = null;
  const unread = () => {
    if (!asked && !activeSassUnread()) asked = activeSassReread();
    if (!activeSassUnread()) return false;
    if (readSince === null) {
      readSince = performance.now();
      readFrom = { target: ACTIVE_SASS_TARGET, shown: SHOWN[file] ? Object.assign({}, SHOWN[file]) : null };
    }
    return performance.now() - readSince < UNREAD_WAIT_MS;
  };
  const familyRoot = (n) => {
    const untwin = (x) => { while (KSubject.isTwin(x)) x = KSubject.kernelOf(x); return x; };
    const s = untwin(String(n)), m = /^(.+)--agent-[A-Za-z0-9_]{1,32}$/.exec(s);
    return m ? untwin(m[1]) + s.slice(m[1].length) : s;
  };
  const LE = window.LiveEdit, kernel = familyRoot(String(file).replace(/\.json$/, ""));
  const mine = (k) => k != null && familyRoot(k) === kernel;
  const out = () => !!((LE && (LE.isBusy?.() || LE.inlineSassBusy?.())) || window.SassEditor?.isBusy?.() ||
                       mine(window.SassEdit?.busyKernel?.()) || mine(window.LaunchPanel?.busyKernel?.()) ||
                       unread());
  if (out()) {
    const word = dir === "redo" ? "Redo" : "Undo";
    const note = word + " waits for the work on screen to finish";
    // that file's first press steps once the work lands; a second one says so again rather than vanish
    if (undoWaiting === file) { KStateBar.toast(note, { ms: 120000 }); return { ok: false }; }
    undoWaiting = file;
    KStateBar.toast(note, { ms: 120000 });
    try {
      // leaving the kernel or opening a look ends the wait: the Undo was about the work left behind
      for (const t0 = performance.now(); out() && loadedFile === file && !LOOK &&
                                          performance.now() - t0 < 120000;)
        await new Promise((r) => setTimeout(r, 100));
    } finally {
      if (undoWaiting === file) undoWaiting = null;
      // either arrow's note: a Redo pressed during an Undo's wait replaced it
      if (/^(Undo|Redo) waits for the work on screen/.test(KStateBar.toastState?.().text || "")) KStateBar.hideToast();
    }
    if (loadedFile !== file || LOOK) return { ok: false };
    if (out()) {
      KStateBar.toast("Nothing changed: the work on screen is still running after 2 minutes; press " + word +
                      " again once it lands", { kind: "bad" });
      return { ok: false };
    }
  }
  const read = {};
  const u = await loadUndo(file, read);
  // A list the serve did not give is not an empty one: say why, move nothing.
  if (!u && read.why) {
    KStateBar.toast("Nothing changed: the undo list of " + nameOfFile(file) +
                    " could not be read (" + read.why + ")", { kind: "bad" });
    return { ok: false };
  }
  if (bound && bound.from && u && u.working && u.working.state !== bound.from) {
    KStateBar.toast("Nothing changed: " + nameOfFile(file) + " moved on since that step " +
                    "(use ↶ on the bar)", { kind: "bad" });
    return { ok: false };
  }
  const i = u ? (dir === "redo" ? u.redo_to : u.undo_to) : null;
  const e = i == null ? null : u.entries[i];
  if (!e) {
    KStateBar.toast(dir === "redo" ? "Nothing to redo" : "Nothing to undo");
    return { ok: false };
  }
  // `bound.to`, the state the caller's list stepped to: the working state can come back to `from` by other moves
  // (p1, p2, p1 again), and the fresh list then steps elsewhere (sasseditor.js offerBase)
  if (bound && bound.to && e.state !== bound.to) {
    KStateBar.toast("Nothing changed: the next Undo of " + nameOfFile(file) + " no longer goes to " +
                    stateName(bound.to), { kind: "bad" });
    return { ok: false };
  }
  const unseen = readFrom && readFrom.shown && ACTIVE_SASS_TARGET !== readFrom.target ? { expect: readFrom.shown } : {};
  return checkoutState(file, e.state, dir,
                       Object.assign(e.how === "instant" ? { activate: e.activate } : {}, unseen));
}
// A refused arrow opens its state read-only with the reason; the working copy did not move.
function lookAtRefused(file, vid, why) {
  if (loadedFile !== file || !window.KSubject) return;
  const cur = KSubject.current();
  KSubject.navigate({ file, kernel: (cur && cur.func) || null, look: vid });
  const reason = String(why).replace(/\s*Nothing changed:?\s*(reload[^.]*\.?)?/g, " ")
    .replace(/\s+/g, " ").trim().replace(/\.$/, "");
  KStateBar.toast("Looking at " + stateName(vid) + " (read-only): " + reason +
                  ". Your working copy did not move.", { kind: "bad", ms: 12000 });
}
// A step that cut redo entries says which (they stay in History as branch tips).
function noteStepReply(op, j) {
  if (!j || j.ok !== true) return;
  // a phased build's first reply saved nothing: History and the undo list move with its upgrade's reply
  if (j.upgrade_pending === true) return;
  // a SASS edit applied on the state whose saved text was put back: that draft is built now
  if (op === "sass_textedit" && j.patch_id != null && SASS_HELD &&
      SASS_HELD.file === loadedFile) {
    wfhPost("draft_drop", { id: SASS_HELD.id });
    SASS_HELD = null;
  }
  const cut = j.undo && Array.isArray(j.undo.cut) ? j.undo.cut : null;
  if (cut && cut.length && window.KStateBar) {
    const tip = cut[cut.length - 1].state;
    KStateBar.toast(stateName(tip) + (cut.length > 1 ? " and " + (cut.length - 1) +
                    " more" : "") + " kept in History (no longer redo)");
  }
  // the op may have moved the working copy: History is read again (newerState, stateSince)
  treeChanged(loadedFile);
  refreshUndo(loadedFile);
}
document.addEventListener("keydown", (e) => {
  // Capture phase, before Monaco; Ctrl+Z stays the editor's text undo.
  if (!(e.ctrlKey && e.altKey) || e.metaKey || (e.code !== "KeyZ" &&
      String(e.key).toLowerCase() !== "z")) return;
  if (LOOK || !loadedFile) return;
  e.preventDefault(); e.stopImmediatePropagation();
  undoStep(e.shiftKey ? "redo" : "undo");
}, true);

async function repairCheckout(name, id) {
  const owner = window.KSubject?.navigation();
  lookPass = { token: Math.random().toString(36).slice(2), ops: new Set(LOOK_PASS_OPS) };
  try {
    const r = await wfhPost("checkout_repair", { name, id });
    const j = r.json || {};
    if (!r.ok || !j.ok) {
      KStateBar.broken({ text: j.error || ("HTTP " + r.status), name, id });
      return false;
    }
    KStateBar.broken(null);
    await showWorking(name + ".json", owner);
    KStateBar.toast(j.note || "your working copy is back");
    return true;
  } finally { lookPass = null; }
}

// The first working load in a new temporary account. Wait for the storage switch and Monaco, then give
// any navigation or typing that happened while we waited priority over the guest edit.
async function restoreGuestEdit(file, state) {
  const start = SUBJECTS?.start_kernel || await startKernelAnswer;
  try { await Promise.all([PersonStore.ready, new Promise(resolve => SrcView.onReady(resolve))]); }
  catch (e) { PersonStore.dropGuestEdit(); return; }
  const edit = PersonStore.takeGuestEdit(start);
  if (!edit || nameOfFile(file) !== start || loadedFile !== file || LOOK || wfhBusy || Panes.preview()
      || LiveEdit.subject().file !== file || LiveEdit.isDirty() || SrcView.isReadOnly()
      || SrcView.currentKey() !== LiveEdit.mainDocKey()) return;
  const files = { "": edit.text };
  if (!LiveEdit.putBack(files)) return;
  const editor = SrcView._editor();
  if (Number.isInteger(edit.line) && Number.isInteger(edit.column))
    editor.setPosition({ lineNumber: edit.line, column: edit.column });
  if (Number.isFinite(edit.top)) editor.setScrollTop(edit.top);
  clearTimeout(autosaveTimer);    // putBack scheduled it, save this edit now
  const saved = await saveWorkingDraft(file, state, files).catch(() => false);
  if (loadedFile !== file || !PersonStore.mine()) return;
  if (saved) KStateBar.toast("Your edits from the guest session are here.");
  else KStateBar.toast("Your guest edits are here but are not saved yet.", { kind: "bad" });
}

// A working load offers unbuilt text from a closed tab or a crash: the newer of the server draft and the local copy.
const offered = new Set();
const offerLoads = new WeakSet();
async function offerDrafts(file) {
  if (!file || LOOK || wfhBusy || !window.KStateBar || !window.LiveEdit || !LiveEdit.putBack) return;
  if (!(await serveStatus())) return whenServe("drafts", () => { if (loadedFile === file) offerDrafts(file); });
  if (!DATA || offerLoads.has(DATA) || LOOK || loadedFile !== file) return;
  offerLoads.add(DATA);
  const name = nameOfFile(file);
  const dropLocal = () => { try { if (storageIsMine()) localStorage.removeItem(draftKey(name)); } catch (e) {} };
  // No preview offers a copy: a person's tab whose session ended keeps theirs for when they sign in again. Storage
  // handed to a visitor keeps none (saveDraft), so a copy there is one another page left, which nothing would refresh
  // or remove: it goes.
  const preview = !!(window.Panes && Panes.preview());
  if (visitorStorage()) dropLocal();
  // the server's view: the page's own patch state may not have landed yet
  const carrying = !preview && window.PersonStore?.hasGuestEdit?.();
  const artifact = DATA;
  let ex = await workingExpect(file, carrying);
  // The catalog can predate the install. Wait for a base so we can check for an existing draft
  // and save the guest edit as soon as it goes into the editor.
  let ms = AUTOSAVE_MS;
  while (carrying && !ex.patch_version && !ex.version) {
    await new Promise(resolve => setTimeout(resolve, ms));
    if (DATA !== artifact || loadedFile !== file || LOOK || wfhBusy || !PersonStore.hasGuestEdit()) return;
    ex = await workingExpect(file, true);
    ms = Math.min(ms * 2, AUTOSAVE_MAX_MS);
  }
  const state = ex.patch_version || ex.version;
  const k = file + "@" + state;
  if (!state || offered.has(k) || LOOK || wfhBusy || loadedFile !== file || (carrying && DATA !== artifact)) return;
  offered.add(k);
  let local = null;
  if (!preview)
    try { local = JSON.parse(localStorage.getItem(draftKey(name)) || "null"); } catch (e) { local = null; }
  const t = await Panes.httpJson("api/drafts?name=" + encodeURIComponent(name), { cache: "no-store" });
  const drafts = t.ok && t.json && Array.isArray(t.json.drafts) ? t.json.drafts : null;
  const srv = (drafts || []).filter(d => d && d.base_state === state && d.editor === "source");
  let pick = srv.length ? { files: srv[0].files, t: srv[0].t * 1000, id: srv[0].id } : null;
  if (local && local.base_state === state && local.files && (!pick || local.t > pick.t))
    pick = { files: local.files, t: local.t, local: true };
  if (loadedFile !== file || LOOK) return;
  if (carrying) {
    if (DATA !== artifact) return;
    if (pick) PersonStore.dropGuestEdit();
    else return restoreGuestEdit(file, state);
  }
  // no source text: the SASS editor's saved text of this state, so a reload never loses it
  if (!pick) { putBackSassDraftFor(name, state, drafts); return; }
  const ids = srv.map(d => d.id);
  offerSourceDraft(file, pick.files, {
    text: "Unbuilt edits from " + clock(pick.t),
    // the durable copy stays until this tab's autosave holds it
    put: () => {
      if (loadedFile !== file || !LiveEdit.putBack(pick.files)) return;
      dropLocal();
      if (pick.id) dropAfterSave = pick.id;
      scheduleAutosave();
    },
    dismiss: () => { ids.forEach(id => wfhPost("draft_drop", { id })); dropLocal(); },
  });
}
let autosaveHooked = false;
document.addEventListener("kscope:subject", (e) => {
  const d = e && e.detail;
  if (!d || d.phase === "prepare") return;
  if (!autosaveHooked && window.LiveEdit && LiveEdit.onDirty) {
    autosaveHooked = true;
    LiveEdit.onDirty(() => { if (!wfhBusy) scheduleAutosave(); });
  }
  if (!d.look && d.file) {
    noteShown();
    afterStep("drafts", () => offerDrafts(d.file));
  }
  if (!d.file) return;
  if (!UNDO || UNDO.file !== d.file) { setTimeout(() => loadUndo(d.file), 0); return; }
  // a build's early view is not saved yet: its upgrade's reply reads the undo list (noteStepReply)
  const early = window.AppLive && AppLive.isPreVerify && AppLive.isPreVerify();
  // only a move of the state can change the list, so another function of the state it names reads nothing
  if (!d.look && !early) refreshUndo(d.file, true);
});

// The version preview (vpreview.js): a frozen snapshot as a read-only diff against the compiled build on screen.
function previewHost() {
  const sassRows = (a, fn) => {
    const F = ((a && a.functions) || {})[fn];
    if (!F) return null;
    return SassTail.rows(F.split_insns || [], F.flow)
      .filter(r => r && r.label == null && typeof r.sass === "string")
      .map(r => r.sass);
  };
  return {
    versions: () => (VINDEX && VINDEX.versions) || [],
    aliases: () => (VINDEX && VINDEX.aliases) || {},
    file: () => (window.KSubject ? KSubject.current().file : null) || loadedFile,
    // null in look mode, where DATA is the frozen version, and for the SASS while a patch is active, where DATA holds
    // the base's rows: the working build's text is then its saved version's (workingVid)
    current: (part) => (LOOK || (part === "sass" && ACTIVE_SASS_TARGET > 0) ? null : DATA),
    workingVid: () => {
      const f = loadedFile, s = f ? SHOWN[f] : null;
      const al = (VINDEX && VINDEX.aliases) || {};
      return (s && (s.patch_version || s.version)) ||
        (f ? activePatchVid(nameOfFile(f)) || al["current:" + nameOfFile(f)] || al[f] : null) || null;
    },
    screenFunc: () => FUNC || null,
    sassRows,
  };
}
function previewVersion(vid) {
  if (!window.KVPreview) return;
  KVPreview.init(previewHost());
  KVPreview.open(vid);
}

// catalog.js owns the delete flows, app.js the data. Delete fails closed: the kernel on screen refuses here, and
// the serve refuses project-owned artifacts and evidence-bearing runs.
async function _postDelete(name, dryRun, fingerprint) {
  const t = await Panes.httpPost("api/artifact_delete",
    dryRun ? { name, dry_run: true }
      : { name, expect_fingerprint: fingerprint });
  if (!t.sent) throw t.err;          // a dead serve still rejects
  const p = t.parsed ? t.json : {};  // unparseable body -> {}
  return { ok: t.ok && p.ok === true, p };
}

async function refreshAfterDelete() {
  Panes.readChanged("subjects");
  try { await loadSubjects(); } catch (e) {}
  await refillKernelSel();
  if (window.Picker && Picker.refresh) Picker.refresh();
}

// After a create, only the index is awaited: the dialog opens the new kernel through its row, whose `live` flag
// says what the editor writes to (liveedit.js). The kernel list, about 1 s on a store of 435 kernels
// (docs/perf/EDIT_LOOP.md, "A new kernel from a template"), lands behind the open, and the picker repaints then.
async function refreshAfterCreate() {
  await refillKernelSel();
  Panes.readChanged("subjects");
  loadSubjects().catch(() => {}).then(() => { if (window.Picker && Picker.refresh) Picker.refresh(); });
}

async function refillKernelSel() {
  const it = await Panes.httpJson("data/index.json", { cache: "no-store" });
  if (it.parsed) fillKernelSel(it.json);
}

const onScreenFile = (file) => !!file && (file === loadedFile ||
                                          file === loadTarget);

// The kernels a delete is taking (catalog.js deleteKernel): no draft of them is saved again, by the autosave, a
// timer set before the delete or the pagehide copy.
const DELETED_NAMES = new Set();
// The names whose delete is still being sent: a load of one of them never releases its hold.
const DELETING_NAMES = new Set();
function holdDrafts(names, on) {
  (names || []).forEach(n => {
    if (on) { DELETED_NAMES.add(n); DELETING_NAMES.add(n); }
    else DELETED_NAMES.delete(n);
  });
}
// Names loaded while their delete was being sent: made again meanwhile, released when it settles.
const LOADED_WHILE_DELETING = new Set();
function deleteSettled(names) {
  (names || []).forEach(n => {
    DELETING_NAMES.delete(n);
    if (LOADED_WHILE_DELETING.delete(n)) DELETED_NAMES.delete(n);
  });
}
// A kernel of a deleted name was made again and loaded: its drafts save as any kernel's do.
function releaseOnLoad(name) {
  if (DELETING_NAMES.has(name)) LOADED_WHILE_DELETING.add(name);
  else DELETED_NAMES.delete(name);
}
// The draft saves already sent, so a delete waits for them rather than racing one that lands after it.
const DRAFT_INFLIGHT = new Set();
const settleDrafts = () => Promise.allSettled([...DRAFT_INFLIGHT]);
// Before a kernel on screen is deleted: open a kernel outside `names` (the family the serve's plan named) and wait
// until it is the one loaded. "off" when none of `names` is on screen, "left", "none" when no other kernel is listed
// (the page shows the empty state after the delete), or "failed".
async function leaveKernelForDelete(names) {
  const files = new Set((names || []).map(n => n + ".json"));
  const onScreen = () => [...files].some(onScreenFile);
  if (!onScreen()) return "off";
  const entries = ((LAST_INDEX && LAST_INDEX.kernels) || []).filter(k => k && k.file && !files.has(k.file));
  const plain = entries.filter(k => !kernelHidden(k) && !kernelArchived(k) && !agentCopyOf(k.file));
  const next = kernelsByLabel(plain.length ? plain : entries)[0];
  if (!next) return "none";
  if (!(window.KSubject && KSubject.navigate({ file: next.file }))) return "failed";
  for (let i = 0; i < 300 && onScreen(); i++)
    await new Promise(r => setTimeout(r, 100));
  return onScreen() ? "failed" : "left";
}
// The page's unbuilt-edits copies of deleted kernels, and the saved pick if it named one.
function dropDraftOf(names) {
  if (!storageIsMine()) return;
  try {
    (names || []).forEach(n => {
      localStorage.removeItem(draftKey(n));
      if (localStorage.getItem(KSEL_KEY) === n + ".json") localStorage.removeItem(KSEL_KEY);
    });
  } catch (e) {}
}
// The last kernel was deleted while on screen: start again on the empty catalog, without the link that named it.
function showEmptyAfterDelete() {
  location.replace(location.pathname + location.search);
}
// Hidden probe/smoke scratch rows, never the kernel on screen or a project-claimed artifact.
function hiddenScratchEntries() {
  const entries = (LAST_INDEX && LAST_INDEX.kernels) || [];
  const claimed = claimedFiles();
  const cur = loadedFile || loadTarget;
  // (only kernels the subjects say are no project's: app_nav.js subjectsName)
  return entries.filter(k => k && k.file && subjectsName(k.file) && !claimed.has(k.file) &&
    kernelHidden(k) && k.file !== cur);
}

async function bulkDeleteHidden() {
  const rows = hiddenScratchEntries();
  if (!rows.length || !window.KCatalog) return;
  const all = rows.map(k => String(k.file).replace(/\.json$/, ""));
  // Each kernel's plan first: the delete names its version (expect_fingerprint), so a rebuilt kernel refuses.
  const startedAt = performance.now();
  const fps = new Map(), early = [];
  for (const [i, name] of all.entries()) {
    KCatalog.toast(`Checking probe/smoke kernels… ${i + 1}/${all.length}`,
                   { busy: true, startedAt, ms: 60000 });
    const r = await _postDelete(name, true).catch(e => ({ ok: false,
      p: { error: String(e) } }));
    const fp = r.ok && r.p.would_delete && r.p.would_delete.fingerprint;
    if (KCatalog.isStamp(fp)) fps.set(name, fp);
    else early.push(name + ": " + (r.p.error || "no version named"));
  }
  KCatalog.hideToast();
  const names = [...fps.keys()];
  if (!names.length) {
    await KCatalog.alert("Nothing to delete", "Every probe/smoke kernel " +
      "refused:", early.join("\n"));
    return;
  }
  const cap = 12;
  const res = await KCatalog.confirm({
    title: `Delete all ${names.length} probe/smoke kernels?`,
    msg: "These kernels go, each with its files, traces and snapshots:",
    items: names.slice(0, cap).concat(names.length > cap
      ? [ `${/* not a wait: truncated text or a range. */ "…"}and ${names.length - cap} more`] : []),
    note: (early.length ? `${early.length} more refuse and stay (` +
      early.slice(0, 3).join("; ") + (early.length > 3 ? /* not a wait: an abbreviated value or static text. */ "; …" : "") +
      "). " : "") + "A kernel rebuilt or made again after this check " +
      "stays too. This cannot be undone.",
    ok: `Delete ${names.length}`, danger: true });
  if (res.choice !== "ok") return;
  const deleteStartedAt = performance.now();
  let done = 0;
  const refused = [];
  for (const name of names) {
    KCatalog.toast(`Deleting probe/smoke kernels (${done + refused.length + 1}/${names.length})…`,
      {busy: true, startedAt: deleteStartedAt, ms: 60000});
    // Re-check per name: the subject can move mid-bulk, and the kernel on screen is never deleted.
    if (onScreenFile(name + ".json")) {
      refused.push(name + ": became the kernel on screen — skipped");
      continue;
    }
    const r = await _postDelete(name, false, fps.get(name)).catch(e => ({
      ok: false, p: { error: String(e) } }));
    if (r.ok) done++;
    else refused.push(name + ": " + (r.p.error || "refused"));
  }
  await refreshAfterDelete();
  KCatalog.hideToast();
  if (refused.length)
    await KCatalog.alert(`Deleted ${done}, ${refused.length} stayed`,
      "These kernels were not deleted:", refused.join("\n"));
  else KCatalog.toast(`Deleted ${done} probe/smoke kernel` +
                      (done === 1 ? "" : "s"));
}
