"use strict";
// window.FnLens: the kernel lenses, a line with no number above each __global__ kernel in the Source
// pane. The active kernel's says so and is no link; another's switches to it through the function picker's own path
// (app_load.js requestFunc). Only when the artifact holds more than one function, and only in Source: the Editor pane
// turns Monaco's lenses off, Monaco's diff editor (the compare view) has them off already, and any other editor's
// model is not the Source pane's.
// It also owns the picker's jump: a kernel or target the person picks in a menu scrolls Source to
// that kernel's declaration, found by the same declIn as the lenses, so the two never disagree.
(function () {
  const CMD = "kscope.makeKernelActive";

  // Where fn is declared in one file, as {sym, hit, all}, or null. o.at(fn) is fn's attributed lines [{file, line}]
  // (line in the file's original numbering, or null), or null when the artifact does not describe fn; o.key is this
  // file's name as those rows spell it. A file none of fn's rows names, while they name others, does not hold fn.
  // `all` is every kernel with fn's base name there (overloads, namespaces). The one whose span holds one of fn's
  // lines is it (hit); without such a line it is the only one, and of several none (sym null), since any would be a
  // guess.
  function declIn(fn, syms, o) {
    const name = o.base(fn);
    const ks = (syms || []).filter((s) => s.kind === "kernel" && s.name === name);
    if (!ks.length) return null;
    const at = o.at ? o.at(fn) : null;
    if (at && at.length) {
      if (!at.some((r) => r.file === o.key)) return null;
      const s = ks.find((k) => at.some((r) => r.file === o.key && r.line != null && r.line >= k.line && r.line <= k.endLine));
      if (s) return { sym: s, hit: true, all: ks };
    }
    return { sym: ks.length === 1 ? ks[0] : null, hit: false, all: ks };
  }

  // The kernel of a file's live outline that is the build's kernel `sym` (an outline of the text the build compiled):
  // the same name at the same place among the kernels of that name, when the live text has as many of them as the
  // build's had. Otherwise null, since an edit since the build added or removed one and which is which would be a
  // guess. Build lines never meet live spans.
  function carry(sym, buildSyms, liveSyms) {
    if (!sym) return null;
    if (buildSyms === liveSyms) return sym;
    const named = (ss) => (ss || []).filter((s) => s.kind === "kernel" && s.name === sym.name);
    const b = named(buildSyms), l = named(liveSyms), i = b.indexOf(sym);
    return i >= 0 && b.length === l.length ? l[i] : null;
  }

  // Of the candidate files [{path, d}] (d: declIn's answer there, or null), the one that declares the function: the
  // only one, else the only one with a hit. Two left (two files of one base name, whose rows read alike, or one name
  // and no rows to tell) is no answer, never the file on screen by default.
  function pickFile(cands) {
    const c = (cands || []).filter((x) => x && x.d);
    if (c.length <= 1) return c[0] || null;
    const hits = c.filter((x) => x.d.hit);
    return hits.length === 1 ? hits[0] : null;
  }

  // [{line, fn, title, active}]: one row per artifact function declared in this file (declIn), on its kernel's
  // declaration line in syms (the live outline). o.build is the outline of the text the build compiled, which the
  // rows' lines belong to; without it the live outline stands for both. Without a hit to tell same-named kernels
  // apart, the function gets a row on each of them. A template kernel built more than once gets one row per
  // instantiation, told apart by its mangled tail as the picker tells them apart.
  function rows(syms, all, active, o) {
    if (!all || all.length < 2) return [];
    const labels = o.labels(all);
    const build = o.build || syms;
    const bySym = new Map();
    for (const fn of all) {
      const d = declIn(fn, build, o);
      if (!d) continue;
      const on = d.hit ? [carry(d.sym, build, syms)]
        : (syms || []).filter((k) => k.kind === "kernel" && k.name === d.all[0].name);
      for (const s of on) {
        if (!s) continue;
        if (!bySym.has(s)) bySym.set(s, []);
        bySym.get(s).push(fn);
      }
    }
    const out = [];
    for (const s of syms || []) {
      const fns = bySym.get(s);
      if (!fns) continue;
      for (const fn of fns) {
        const lab = labels.get(fn) || fn;
        const k = fns.length > 1 ? lab.indexOf(" ‹") : -1;
        const tail = k >= 0 ? lab.slice(k) : "";
        out.push({ line: s.declLine || s.line, fn, label: lab, active: fn === active,
                   title: (fn === active ? "active kernel" : "make active") + tail });
      }
    }
    return out;
  }

  // Whether a pick's coordinates are the subject now on screen ({project, target, file, func}). A subject with no
  // function (an unbuilt workspace) matches on its place alone.
  function pickMatches(c, d) {
    if (!c || !d) return false;
    for (const k of ["project", "target", "file"]) if (c[k] != null && c[k] !== d[k]) return false;
    return c.kernel == null || d.func == null || c.kernel === d.func;
  }

  // The one pending pick. arm() takes the person's pick and the subject on screen: a kernel picked with no place (the
  // function select or menu) is this subject's. loading(file, own) hears every artifact load: one the pick's own
  // navigation starts (own) becomes the pick's file, and a load of another file afterwards drops it, as does a
  // failed load (failed). The next committed subject spends or drops it, matching or not, so a navigation that
  // supersedes the pick also ends it; it also expires. commit() returns what to jump to, {fn, file}, or for a
  // subject with no function {name, file}: the picked kernel, else `entry` (an unbuilt workspace's entry).
  const ARM_MS = 30000;
  function pickState() {
    let arm = null;
    return {
      arm(coords, cur, t) {
        const c = Object.assign({}, coords);
        if (c.file == null && c.project == null && c.target == null && cur && cur.file) c.file = cur.file;
        arm = { c, until: t + ARM_MS, load: null };
      },
      loading(file, own) {
        if (!arm) return;
        if (own) { arm.load = file; return; }
        const mine = arm.load || arm.c.file;
        if (mine && mine !== file) arm = null;
      },
      failed() { arm = null; },
      // whether the pick's own navigation started a load, so the subject on screen is not yet the pick's
      loads() { return !!(arm && arm.load); },
      drop() { arm = null; },
      armed() { return arm ? Object.assign({}, arm.c) : null; },
      commit(d, t, entry, isTutorial) {
        const a = arm;
        arm = null;
        if (!a || !d || t > a.until || !pickMatches(a.c, d) || (a.load && d.file !== a.load)) return null;
        // a tutorial picked as a whole opens at its first line, where its reading starts, not at its kernel
        if (a.c.kernel == null && isTutorial && isTutorial(d.file)) return null;
        if (d.func) return { fn: d.func, file: d.file || null };
        const name = a.c.kernel || entry || null;
        return name ? { name, file: d.file || null } : null;
      },
    };
  }

  // funcs in source order, where placeOf(fn) is [file index, line] of fn's declaration, or null when it cannot be told:
  // the placed ones by file, then line, and the rest after them. Ties and the rest keep the order they came in.
  function bySource(funcs, placeOf) {
    const keyed = (funcs || []).map((fn, i) => ({ fn, i, at: placeOf(fn) }));
    keyed.sort((a, b) => (!a.at || !b.at ? (!a.at - !b.at) || a.i - b.i
      : a.at[0] - b.at[0] || a.at[1] - b.at[1] || a.i - b.i));
    return keyed.map((k) => k.fn);
  }

  if (typeof document === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = { rows, declIn, carry, pickFile, pickMatches, pickState, bySource };
    return;
  }

  let MO = null, changed = null;
  let cache = { model: null, ver: -1, syms: [] };
  function outlineOf(model) {
    if (cache.model !== model || cache.ver !== model.getVersionId())
      cache = { model, ver: model.getVersionId(), syms: SrcIde.outline(model.getValue()) };
    return cache.syms;
  }
  // Files not on screen are read from the text the build gave them, outlined once per text.
  const fileOutlines = new Map();
  let outlinesOf = null;                       // the artifact they belong to: another one empties them
  function outlineOfText(path, text) {
    if (outlinesOf !== DATA) { fileOutlines.clear(); outlinesOf = DATA; }
    const c = fileOutlines.get(path);
    if (c && c.text === text) return c.syms;
    const syms = SrcIde.outline(text);
    fileOutlines.set(path, { text, syms });
    return syms;
  }

  // A row's line in the original numbering of file key, or null where the page places none. These are the
  // function-independent verdicts of the page's resolver (app_lines.js classifyLineKey): an ambiguous basename and
  // the producer's line_numbers_unknown stamp place nothing, the artifact's own src_line comes first, and a row's
  // `line` is original where no split renumbered the file. Its per-function span scan reads the active function only.
  // The file's verdict: "none" (no line placed), "orig" (`line` is original) or "src" (only src_line is).
  function lineRule(key) {
    if (typeof basenameAmbiguous === "function" && basenameAmbiguous(key)) return "none";
    const proj = (FILES || []).find((x) => fileKeyOf(x.path) === key);
    if (proj && proj.line_numbers_unknown) return "none";
    return origNumbered(key) ? "orig" : "src";
  }
  function origLine(rule, line, src) {
    return rule === "none" ? null : src != null ? src : rule === "orig" ? line : null;
  }
  function origNumbered(key) {
    if (typeof isPartialArtifact === "function" && isPartialArtifact(DATA)) return true;
    if (typeof isImportedArtifact === "function" && isImportedArtifact(DATA)) return true;
    if ((LIBFILES || []).some((l) => l.path === key)) return true;      // a header by its whole label
    const f = (FILES || []).find((x) => fileKeyOf(x.path) === key);
    return !!f && (f.split_source == null || f.split_source === f.orig_source);
  }
  // fn's attributed lines: every row's file and line, and its inline frames' (the call sites out to the kernel), once
  // per section. Null for a function the artifact does not describe (a slice's other functions).
  const attrCache = new WeakMap();
  function attributed(fn) {
    const F = typeof functionSection === "function" ? functionSection(fn) : null;
    if (!F || !F.split_insns || typeof fileKeyOf !== "function") return null;
    if (attrCache.has(F)) return attrCache.get(F);
    const seen = new Set(), out = [], rules = new Map();
    const add = (file, line, src) => {
      if (!file) return;
      if (!rules.has(file)) rules.set(file, lineRule(file));
      const l = origLine(rules.get(file), line, src);
      const k = file + ":" + l;
      if (seen.has(k)) return;
      seen.add(k);
      out.push({ file, line: l });
    };
    for (const i of F.split_insns) {
      if (!i || i.label != null) continue;
      add(i.file, i.line, i.src_line);
      for (const f of i.inline_frames || []) add(f.file, f.line, f.src_line);
    }
    attrCache.set(F, out);
    return out;
  }
  const declOpts = (path) => ({ base: FnNames.base, key: fileKeyOf(path), at: attributed });

  // The text the build compiled for a file (the artifact's own, or a project-only file's document text), outlined:
  // the rows' lines belong to it, whatever the editor holds now.
  function buildOutline(f) { return outlineOfText(f.path, (f && f.orig_source) || ""); }

  function lensesFor(model) {
    const ed = SrcView._editor();
    if (!ed || ed.getModel() !== model || typeof DATA === "undefined" || !DATA || !window.FnNames) return [];
    const all = artifactFuncs();
    if (all.length < 2) return [];            // no outline per keystroke for a one-function artifact
    const o = Object.assign({ labels: FnNames.labels, build: buildOutline(activeFileDef()) }, declOpts(activeFile));
    return rows(outlineOf(model), all, FUNC, o)
      .map((r) => {
        const range = { startLineNumber: r.line, startColumn: 1, endLineNumber: r.line, endColumn: 1 };
        return r.active
          ? { range, command: { id: "", title: r.title, tooltip: "The SASS pane shows this kernel" } }
          : { range, command: { id: CMD, title: r.title, tooltip: "Show " + r.label + " in the SASS pane",
                                arguments: [r.fn] } };
      });
  }

  // Where fn (or, before a build, a kernel's plain name) is declared, as {path, sym, build}: of the build's files, its
  // library headers and the project's other files, the one pickFile names, judged on the text the build compiled.
  function declOf(fn) {
    if (!fn || typeof DATA === "undefined" || !DATA || !window.FnNames || !window.SrcIde) return null;
    const cands = [];
    for (const f of [].concat(FILES || [], LIBFILES || [], EXTRAFILES || [])) {
      if (!f || f.placeholder) continue;
      const build = buildOutline(f);
      cands.push({ path: f.path, build, d: declIn(fn, build, declOpts(f.path)) });
    }
    const c = pickFile(cands);
    return c ? { path: c.path, sym: c.d.sym, build: c.build } : null;
  }

  // The artifact's functions in the order the source defines them: by the build's file that declares
  // each, in the page's file order (its files, then its library headers), then by the declaration's line there, so a
  // menu lists kernels as the code does. The declaring file is the one pickFile names over those files, with the
  // lenses' declIn; of same-named kernels it cannot tell apart, the first. Kept per artifact, list and resident rows
  // (a function's rows, once loaded, can tell its namesakes apart).
  let orderMemo = null;
  const kernelsByName = new WeakMap();         // outline -> Map(name -> its kernels), so a file is scanned once
  function kernelsNamed(syms, name) {
    let by = kernelsByName.get(syms);
    if (!by) {
      by = new Map();
      for (const s of syms) if (s.kind === "kernel") { if (!by.has(s.name)) by.set(s.name, []); by.get(s.name).push(s); }
      kernelsByName.set(syms, by);
    }
    return by.get(name) || [];
  }
  function sourceOrder(funcs) {
    const list = (funcs || []).slice();
    if (list.length < 2 || typeof DATA === "undefined" || !DATA || !window.FnNames || !window.SrcIde) return list;
    const resident = typeof functionSection === "function" ? list.map((f) => (functionSection(f) ? 1 : 0)).join("") : "";
    const key = list.join("\n") + "\n" + resident;
    const m = orderMemo;
    if (m && m.data === DATA && m.files === FILES && m.libs === LIBFILES && m.key === key) return m.out.slice();
    const files = [].concat(FILES || [], LIBFILES || []).map((f) => (!f || f.placeholder) ? null
      : { f, syms: buildOutline(f), opts: declOpts(f.path) });
    const out = bySource(list, (fn) => {
      const name = FnNames.base(fn);
      const c = pickFile(files.map((x, i) => x && { i, d: declIn(fn, kernelsNamed(x.syms, name), x.opts) }));
      const s = c && (c.d.sym || c.d.all[0]);
      return s ? [c.i, s.declLine || s.line] : null;
    });
    orderMemo = { data: DATA, files: FILES, libs: LIBFILES, key, out };
    return out.slice();
  }
  // Source opens the declaring file, scrolls its declaration into view and marks it once; focus stays where it is.
  // Nothing moves when the file cannot be told, or the edited text no longer says which kernel it is.
  function jumpTo(fn) {
    if (!window.SrcView || !SrcView.isReady()) return false;
    const d = declOf(fn);
    if (!d) return false;
    if (d.path !== activeFile) setActiveFile(d.path);
    const ed = SrcView._editor(), model = ed && ed.getModel();
    if (activeFile !== d.path || !model) return false;
    const live = carry(d.sym, d.build, outlineOf(model));
    if (!live) return false;
    const line = live.declLine || live.line;
    SrcView.revealLine(line);
    SrcView.markLine(line);
    return true;
  }

  // Armed only by a person's pick in a menu (the function and kernel selects, the breadcrumb, the kernel picker, the
  // palette). Every other road to requestFunc or the navigation funnel (a restored session, the boot's pick, a hash
  // link, an agent's go, a lens click) arms nothing, and the first subject committed after a pick ends it, so the
  // view never moves under the person.
  const PICK = pickState();
  let inPick = false;                          // inside a pick's own navigation (pick's go)
  const tutorialFile = (f) => !!(window.AppLive && AppLive.isTutorial && AppLive.isTutorial(f));
  const entryName = () => (DATA && DATA.workspace && typeof DATA.workspace.function === "string"
    ? DATA.workspace.function : null);
  function spend(j) {
    if (!j) return;
    // after the paint that announced it: the file switch and the model it opens are done by then
    setTimeout(() => {
      if (loadedFile !== j.file || (j.fn ? FUNC !== j.fn : FUNC != null)) return;
      jumpTo(j.fn || j.name);
    }, 0);
  }
  // go() runs the pick's navigation; false (nothing to open) disarms it. A pick of the subject already on screen
  // loads nothing and announces nothing, so it is spent now; a pick whose navigation started a load waits for it.
  function pick(coords, go) {
    PICK.arm(coords || {}, window.KSubject ? KSubject.current() : null, Date.now());
    let ok;
    inPick = true;
    try { ok = go(); } finally { inPick = false; }
    if (ok === false) { PICK.drop(); return ok; }
    const cur = window.KSubject ? KSubject.current() : null;
    const a = PICK.armed();
    // on screen already only when no load started for it, nor is one still in flight from before
    const settled = !PICK.loads() && loadTarget === loadedFile;
    if (a && settled && cur && cur.file && pickMatches(a, cur))
      spend(PICK.commit(cur, Date.now(), entryName(), tutorialFile));
    return ok;
  }
  // app_load.js tells every artifact load as it starts, and a failed one (failed: true).
  function noteLoad(file, failed) {
    if (failed) PICK.failed(); else PICK.loading(file, inPick);
  }
  document.addEventListener("kscope:subject", (e) => {
    const d = (e && e.detail) || {};
    if (d.phase === "prepare" || !PICK.armed()) return;
    spend(PICK.commit(d, Date.now(), entryName(), tutorialFile));
  });

  function init() {
    MO = SrcView._monaco();
    changed = new MO.Emitter();
    MO.editor.registerCommand(CMD, (_acc, fn) => { if (fn && window.KSubject) KSubject.navigate({ kernel: fn }); });
    MO.languages.registerCodeLensProvider("cuda", {
      onDidChange: changed.event,
      provideCodeLenses: (model) => ({ lenses: lensesFor(model), dispose() {} }),
    });
  }
  // The active function or the artifact changed (every selectFunc announces it), or the picker's list did
  // (app_load.js partialEnded): the lenses say so again.
  function refresh() { if (changed) changed.fire(); }

  window.FnLens = { refresh, rows, declIn, pick, noteLoad, jumpTo, sourceOrder, _armed: () => PICK.armed(),
                    _lenses: (m) => lensesFor(m || SrcView._editor().getModel()) };
  document.addEventListener("kscope:subject", refresh);
  if (window.SrcView) SrcView.onReady(init);
})();
