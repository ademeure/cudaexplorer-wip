"use strict";
// Line attribution, the SASS footer, row events and the source stack.

// Line-level attribution: SASS rows with a source line but no part (library headers, prologue, control flow;
// docs/FINDINGS.md §5) still link to it. Key "<basename>:<line>": a project file's split line, a library's real one.
let lineAttr = {};
let lineAttrSrc = {};     // ORIGINAL source line (artifact src_line)
let lineAttrPhys = {};    // PHYSICAL split line when the reported one is a #line logical line
let fnFileCounts = {};
let lineClassCache = {};
let fnSpanCache = {};
let curLK = null;
let curLKKeys = null;     // curLK plus its same-original-line siblings, re-marked by remarkLineHl
let curLKFrom = null;     // the pane whose hover or click lit curLK ("source" or "sass"; app_sass.js applyLineHl)

function resetLineAttr() {
  lineAttr = {}; lineAttrSrc = {}; lineAttrPhys = {};
  fnFileCounts = {}; lineClassCache = {}; fnSpanCache = {};
  curLK = null; curLKFrom = null;
}

function buildLineAttr() {
  resetLineAttr();
  sassInsns.forEach((ins, i) => {
    if (!ins || ins.label != null) return;
    if (ins.file) fnFileCounts[ins.file] = (fnFileCounts[ins.file] || 0) + 1;
    if (ins.file == null || ins.line == null) return;
    const k = ins.file + ":" + ins.line;
    if (ins.part == null) (lineAttr[k] || (lineAttr[k] = [])).push(i);
    // The pipeline's statement anchors (src_line / split_line); older artifacts fall back to the span scan.
    if (ins.src_line != null && lineAttrSrc[k] == null) lineAttrSrc[k] = ins.src_line;
    if (ins.split_line != null && lineAttrPhys[k] == null) lineAttrPhys[k] = ins.split_line;
  });
}

// identity unless the file is under #line numbering, where the artifact names the physical line
function splitLineForKey(key, line) {
  return lineAttrPhys[key] != null ? lineAttrPhys[key] : line;
}

// Relocatable device code (-rdc, -ewp) names every function local to its file "__nv_static_<n>_<file id>_<name>",
// the file id n characters long (nvcc 13.4 names `static __global__ void sk(float*)`
// "__nv_static_25__0fec4332_4_k_cu_acc5a52f__Z2skPf"): the name after it. Only a file id of nvcc's shape (a hex hash,
// then the length-prefixed file name) is read past, so another name that starts the same way stays whole. An anonymous
// namespace is a "_GLOBAL__N_…" part of the mangled name, prefixed or not, which the readers below step over.
function fnUnstatic(fn) {
  const m = /^__nv_static_(\d+)_/.exec(fn || "");
  if (!m) return fn;
  const id = fn.substr(m[0].length, +m[1]), rest = fn.slice(m[0].length + +m[1]);
  return /^_[0-9a-f]+_\d+_/.test(id) && rest.length > 1 && rest[0] === "_" ? rest.slice(1) : fn;
}

// "_Z11axpy_kernelIfEv…" -> "axpy_kernel", "_ZN7cutlass6KernelI…" -> "Kernel"; extern "C" passes through.
function fnBaseName(fn) {
  if (!fn) return null;
  fn = fnUnstatic(fn);
  const m = /^_ZN?/.exec(fn);
  if (!m) return fn;
  let i = m[0].length, last = null;
  for (;;) {
    const d = /^\d+/.exec(fn.slice(i));
    if (!d) break;
    const n = +d[0];
    i += d[0].length;
    last = fn.slice(i, i + n);
    i += n;
  }
  return last || fn;
}

// "_Z11axpy_kernelIfEvPT_" -> "IfEvPT_": where two instantiations of one kernel differ.
function fnTail(fn) {
  fn = fnUnstatic(fn || "");
  const m = /^_ZN?/.exec(fn);
  if (!m) return "";
  let i = m[0].length;
  for (;;) {
    const d = /^\d+/.exec(fn.slice(i));
    if (!d) break;
    i += d[0].length + +d[0];
  }
  return fn.slice(i).replace(/^E/, "");
}
function fnDisambig(fn) {
  const tail = fnTail(fn);
  return tail.length > 12 ? tail.slice(0, 11) + /* not a wait: an abbreviated value or static text. */ "…" : tail;
}

// Every surface listing functions shows the demangled label, with a short mangled tail only when two
// entries collide; the title carries the full name and wire values stay mangled.
window.FnNames = {
  base: fnBaseName,
  label: fnLabel,
  disambig: fnDisambig,
  // Deduped first: a repeated function is no collision; when even the short tails agree, the full tail decides, and
  // when that agrees too (the same name in two files of one linked cubin, or in two namespaces), the symbol itself.
  labels(names) {
    const base = new Map();
    (names || []).forEach(n => {
      const key = n == null ? "" : String(n);
      if (!base.has(key)) base.set(key, fnLabel(key));
    });
    const dup = {};
    base.forEach(l => { dup[l] = (dup[l] || 0) + 1; });
    const out = new Map(), taken = {};
    base.forEach((l, n) => {
      let lab = l;
      if (dup[l] > 1) {
        const d = fnDisambig(n);
        if (d) lab = l + " ‹" + d + "›";
        if (taken[lab]) {                 // truncated tails tied: full tail
          const full = fnTail(n);
          if (full) lab = l + " ‹" + full + "›";
        }
        if (taken[lab]) lab = n;          // full tails tied too: the symbol

        taken[lab] = 1;
      }
      out.set(n, lab);
    });
    return out;
  },
};

// The exact body span of fnBase: "fnBase(" at depth 0 reaching "{" before ";", closed by the matching brace.
// Any ambiguity returns null, so callers refuse to claim prologue/epilogue.
function fnSpanIn(src, fnBase) {
  if (!src || !fnBase) return null;
  const lines = src.split("\n");
  const nameRe = new RegExp(
    "(^|[^\\w])" + fnBase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\s*\\(");
  let depth = 0, sig = null, open = null, found = null;
  for (let i = 0; i < lines.length; i++) {
    let s = lines[i];
    const ci = s.indexOf("//");
    if (ci >= 0) s = s.slice(0, ci);
    let j = 0;
    if (sig == null && depth === 0) {
      const m = nameRe.exec(s);
      if (m) { sig = i + 1; j = m.index + m[0].length; }
    }
    for (; j < s.length; j++) {
      const ch = s[j];
      if (ch === "{") {
        if (sig != null && open == null) open = i + 1;
        depth++;
      } else if (ch === "}") {
        depth--;
        if (depth < 0) return null;                    // unbalanced
        if (sig != null && open != null && depth === 0) {
          if (found) return null;                      // two definitions: ambiguous
          found = { sig, open, close: i + 1 };
          sig = null; open = null;
        }
      } else if (ch === ";" && sig != null && open == null) {
        sig = null;                                    // a declaration
      }
    }
  }
  if (!found || depth !== 0) return null;
  if (found.close > found.open &&
      !/^\s*\}/.test(lines[found.close - 1])) return null;   // the close line must start with "}"
  return found;
}

function fnSpansFor(projFile) {   // {split, orig} spans of FUNC in one project file
  let sp = fnSpanCache[projFile.path];
  if (!sp) {
    const base = fnBaseName(FUNC);
    sp = fnSpanCache[projFile.path] = {
      split: fnSpanIn(projFile.split_source, base),
      orig: fnSpanIn(projFile.orig_source, base),
    };
  }
  return sp;
}

// Loaded files a SASS basename could resolve to; when two share one, the line's owner is unrecoverable (part=null).
// A library header is named by its whole label (srcstack.js makeResolver).
function loadedFilesForBase(file) {
  const out = [];
  FILES.forEach(f => { if (fileKeyOf(f.path) === file) out.push(f); });
  LIBFILES.forEach(l => { if (l.path === file) out.push(l); });
  return out;
}
function basenameAmbiguous(file) { return loadedFilesForBase(file).length > 1; }

// `inline_sass.spans` ({file: [[braceLine, closeLine], …]}, original lines): a body line is strictly inside a pair.
function inlineSassSpanHas(file, origLine) {
  const sp = DATA && DATA.inline_sass && DATA.inline_sass.spans;
  if (!sp || typeof sp !== "object" || origLine == null) return false;
  let pairs = sp[file];
  if (!Array.isArray(pairs))
    for (const label in sp) {
      if (baseOf(label) === file) { pairs = sp[label]; break; }
    }
  if (!Array.isArray(pairs)) return false;
  return pairs.some((p) => Array.isArray(p) && p.length >= 2 &&
                           origLine > +p[0] && origLine < +p[1]);
}

// cls: ambiguous | import | library | prologue | epilogue | inline-sass | statement | unknown.
// origLine: the original-source line to co-highlight, or null where it would be a guess.
// A key no SASS row places takes the live PTX rows' line (app_sass.js ptxSrcLine), so renderPtx drops what was cached
// for it before they were drawn: a pin re-applied while a load repaints the SASS pane classifies it first.
function forgetPtxLineClasses(keys) {
  for (const k of keys) if (lineAttrSrc[k] == null) delete lineClassCache[k];
}
function classifyLineKey(file, line) {
  const key = file + ":" + line;
  if (key in lineClassCache) return lineClassCache[key];
  let r;
  const owners = loadedFilesForBase(file);
  if (owners.length > 1) {
    r = { cls: "ambiguous", origLine: null,
          label: `ambiguous basename — ${owners.length} files named ${file}` };
  } else {
    const lib = LIBFILES.find(l => l.path === file);
    const proj = FILES.find(f => fileKeyOf(f.path) === file);
    if (proj && proj.line_numbers_unknown) {
      // the producer's stamp: a #line made this file's numbers unplaceable, in plain mode and imports too
      r = { cls: "unknown", origLine: null, unplaced: true, label: lineUnknownLabel(proj.line_numbers_unknown) };
    } else if (isImportedArtifact(DATA) && (lib || proj)) {
      r = { cls: "import", origLine: line,
            label: "imported cubin" +
                   (lib ? " — a library file" : "") };
    } else if (lib) {
      r = { cls: "library", origLine: line,
            label: "no sub-expression: a read-only library header" };
    } else if (!proj) {
      // a library basename pipeline.py did not embed (missing, oversize, ambiguous)
      r = { cls: "library", origLine: null,
            label: "library header — source not embedded " +
                   "(missing / oversize / ambiguous)" };
    } else {
      const sp = fnSpansFor(proj);
      const plain = plainActive();
      const spans = plain ? sp.orig : sp.split;
      const pl = plain ? line : splitLineForKey(key, line);  // line in the pane's source
      // the artifact's own src_line beats the span scan, #line-numbered files included; a line only PTX rows carry
      // takes theirs (app_sass.js ptxSrcLine)
      const src = lineAttrSrc[key] != null ? lineAttrSrc[key] : ptxSrcLine(key);
      if (spans && pl === spans.close)
        r = { cls: "epilogue", label: "epilogue — closing brace",
              origLine: src != null ? src : (sp.orig ? sp.orig.close : null) };
      else if (spans && pl >= spans.sig && pl <= spans.open)
        r = { cls: "prologue", label: "prologue — function signature",
              origLine: src != null ? src : (sp.orig ? sp.orig.sig : null) };
      else if (src != null && inlineSassSpanHas(file, src))
        // inside a `__sass__` body (serve/recompile.py inline_sass.spans): an instruction the user wrote
        r = { cls: "inline-sass",
              label: "inline SASS — the block's own row",
              origLine: src };
      else if (src != null)
        r = { cls: "statement",
              label: plain
                ? "regular -lineinfo — the original compile's own line"
                : "statement-level lineinfo — this source line was not " +
                  "split into sub-expressions",
              origLine: src };
      else
        r = { cls: "unknown", label: "no sub-expression on this line", origLine: null };
    }
  }
  return (lineClassCache[key] = r);
}

// Why a stamped file places no row: the #line the producer named (pipeline_rows.mark_unplaceable).
function lineUnknownLabel(s) {
  const at = s && s.file ? ` (${s.directive || "#line"} at ${s.file}:${s.line})` : "";
  return s && s.repeats ? `line numbers unknown — a #line sets a number an earlier line of this file took${at}`
    : s && s.names ? `line numbers unknown — a #line names this file and credits it with another's code${at}`
    : `line numbers unknown — a #line whose operand is not a plain number may set any line${at}`;
}

// The last source's lines: an import's line-level register map asks once per line, in file order.
let lineTextMemo = { src: null, lines: [] };
function lineTextFor(file, line) {
  const lib = LIBFILES.find(l => l.path === file);
  const proj = FILES.find(f => fileKeyOf(f.path) === file);
  if (!lib && proj && proj.line_numbers_unknown) return "";   // the producer's stamp: no line to quote
  const plain = !lib && (plainActive() || isImportedArtifact(DATA));
  const orig = (!lib && proj && !plain)
    ? classifyLineKey(file, line).origLine : null;
  const src = lib ? lib.orig_source
    : (proj ? ((plain || orig != null) ? proj.orig_source : proj.split_source)
            : null);
  if (!src) return "";
  const pl = (lib || plain) ? line
    : (orig != null ? orig : splitLineForKey(file + ":" + line, line));
  if (lineTextMemo.src !== src) lineTextMemo = { src, lines: src.split("\n") };
  const t = (lineTextMemo.lines[pl - 1] || "").trim();
  return t.length > 90 ? t.slice(0, 89) + /* not a wait: an abbreviated value or static text. */ "…" : t;
}

function sassRowsIn(root) {
  return root ? root.querySelectorAll(".row[data-i]")
              : document.querySelectorAll("#sass .row[data-i]");
}
function annotateSassLL(root) {
  sassRowsIn(root).forEach(r => {
    if (r.dataset.part != null) return;
    const ins = sassInsns[+r.dataset.i];
    if (!ins || ins.label != null || ins.part != null ||
        ins.file == null || ins.line == null) return;
    r.dataset.lk = ins.file + ":" + ins.line;
    r.classList.add("ll-live");
  });
}

// Where a SASS row comes from (docs/SASS_PROVENANCE.md): srcstack.js owns the rules, app.js paints.
const instructionEvidence = new WeakMap();
let SRC_RESOLVE = null;
function sourceFrame(frame) {
  if (!SRC_RESOLVE) SRC_RESOLVE = SrcStack.makeResolver({
    files: () => FILES, libfiles: () => LIBFILES, data: () => DATA || {},
    plain: () => plainActive(), anchor: (k) => lineAttrSrc[k] ?? null });
  return SRC_RESOLVE(frame);
}
// Split once per file object: resolving every frame against a fresh split of a 10k-line source cost seconds. A listed
// library header has no text until a person opens it (app_load.js libraryText), and nothing is kept for it before.
const srcLinesMemo = new WeakMap();
function srcLinesOf(source) {
  if (source.orig_source == null) return [];
  let lines = srcLinesMemo.get(source);
  if (!lines) { lines = (source.orig_source || "").split("\n"); srcLinesMemo.set(source, lines); }
  return lines;
}
// With library headers off (src.libraryDepth), the person's own files, which a row's frames keep (deriveSassRows,
// SrcStack.withoutLibraries); null keeps every frame.
let OWNKEYS = null;
function rowKeep() {
  if (libraryDepthOn()) return null;
  if (!OWNKEYS || OWNKEYS.files !== FILES) OWNKEYS = { files: FILES, keys: new Set(FILES.map(f => fileKeyOf(f.path))) };
  const keys = OWNKEYS.keys;
  return (file) => keys.has(file);
}
// The row's inline chain only, deepest first; SrcStack.chainOf is the one rule the stack panel shares.
function inlineFrames(ins) {
  return SrcStack.chainOf(ins).map(sourceFrame);
}
function frameLabel(f) { return `${f.file}:${f.shown ?? f.src_line ?? "?"}`; }
// A SASS row's source line as the SASS pane names it: {where: "file:line", code: that line's text, key: its line key
// (lineAttr, data-lk)}, or null for a row with no lineinfo. The gutter's hover, the SASS search and the SASS trace's
// columns read it.
function rowSource(ins) {
  if (!ins || ins.file == null || ins.line == null) return null;
  const f = sourceFrame({ file: ins.file, line: ins.line, src_line: ins.src_line, part: ins.part });
  const code = f.source && f.shown != null ? (srcLinesOf(f.source)[f.shown - 1] || "").trim() : "";
  return { where: frameLabel(f), code, key: ins.file + ":" + ins.line };
}

// Two provenance indexes (docs/SASS_PROVENANCE.md "Keys"), `part` and `line`, sharing one resolution of every
// row's frames, the costly half.
let STACKIX = null;
function stackIndexes() {
  const plain = plainActive(), S = STACKIX;
  if (S && S.rows === sassInsns && S.plain === plain && S.data === DATA && S.libs === LIBFILES) return S.ix;
  // A frame is file, line, src_line and part, so equal frames resolve once (305 distinct in 30,829 rows).
  const byFrame = new Map(), byRow = new Map();
  const resolve = (fr) => {
    const k = fr.file + "\u0000" + fr.line + "\u0000" + fr.src_line + "\u0000" + fr.part;
    let f = byFrame.get(k);
    if (f === undefined) { f = sourceFrame(fr); byFrame.set(k, f); }
    return f;
  };
  const resolved = (ins) => {
    let r = byRow.get(ins);
    if (!r) {
      r = { frames: SrcStack.framesOf(ins, resolve), primary: SrcStack.primaryOf(ins, resolve) };
      byRow.set(ins, r);
    }
    return r;
  };
  const build = (mode) => SrcStack.build(sassInsns, (ins) => resolved(ins).frames,
    { mode, data: DATA, primary: (ins) => resolved(ins).primary });
  const ix = { part: build("part"), line: build("line") };
  // keyed on LIBFILES, which the depth setting re-derives (app_load.js applyLibraryDepth)
  STACKIX = { rows: sassInsns, plain, data: DATA, libs: LIBFILES, ix, width: footWidth(ix) };
  return ix;
}
function stackIndex() { return stackIndexes().part; }
// The function's rows whose stack passes through a line of `path`, their own line or an inlined one.
function rowsThrough(path) {
  if (!DATA || !FUNC) return 0;
  const ix = stackIndexes().line, rows = new Set(), pre = "l:" + path + ":";
  for (const k of ix.keys()) if (k.startsWith(pre)) ix.group(k).forEach(i => rows.add(i));
  return rows.size;
}
function partKey(p) {
  const part = DATA && DATA.parts[p];
  if (!part) return null;
  const canon = SrcStack.canonParts(DATA);
  return "p:" + (canon.has(p) ? canon.get(p) : p);
}

// The SASS footer. FOOT = {row, op, line}: the stack button's row and the two groups the footer counts. It keeps
// the last answer when the pointer leaves, and a pin freezes it.
let FOOT = null;
// Follows kscope:pin-changed: a windowed list re-applies a pin by painting with it lifted (panes.js repaintMarks).
let FOOT_PINNED = false;
function footRow(i) {
  if (!DATA || !FUNC || i == null || !sassInsns[i] || sassInsns[i].label != null) return;
  const ix = stackIndexes(), op = ix.part.primaryKey(i);
  setFoot({ row: i, op: op && op.startsWith("p:") ? op : null, line: ix.line.primaryKey(i) });
}
function footKey(key) {
  if (!DATA || !FUNC || !key) return;
  const ix = stackIndexes(), p = key.startsWith("p:");
  const g = (p ? ix.part : ix.line).group(key);
  setFoot({ row: g.length ? g[0] : null, op: p ? key : null, line: p ? opLine(ix, key) : key });
}
// The line key of the frame that holds the sub-expression in its first row.
function opLine(ix, key) {
  const g = ix.part.group(key), e = g.length ? ix.part.stack(g[0]).find(x => x.key === key) : null;
  return e && e.f ? SrcStack.keyOf(e.f, "line") : null;
}
function setFoot(f) { FOOT = f; paintFoot(); }
// Rows that are the line and the sub-expression, plus `+M` reaching each only through inlining:
// `7 line · 5 op`. An op's rows are a subset of its line's, so equal counts are one figure: `5 SASS`.
function footCount(x, key) {
  if (!key) return null;
  const own = x.own(key);
  return { own, via: x.group(key).length - own };
}
function footFace(L, O) {
  const two = !!(L && O && (L.own !== O.own || L.via !== O.via));
  // `0 op +340` (a call site) keeps its `+` even when tight, or it would say nothing is there
  const fig = (x, word) => [`${x.own} ${word}` + (x.via ? ` +${x.via}` : ""),
    `<b>${x.own}</b> ${word}` + (x.via ? ` <span class="sf-via${x.own ? "" : " sf-keep"}">+${x.via}</span>` : "")];
  const a = two ? fig(L, "line") : fig(L || O, "SASS"), b = two ? fig(O, "op") : null;
  return { two, L, O, text: b ? a[0] + " · " + b[0] : a[0],
           html: b ? a[1] + ` <span class="sf-dot">·</span> ` + b[1] : a[1] };
}
// As wide as this function's widest face, set per index build, so the register view beside it never moves.
function footWidth(ix) {
  let ch = 0, depth = 0;
  const face = (L, O) => { if (L || O) ch = Math.max(ch, footFace(L, O).text.length); };
  for (let i = 0; i < sassInsns.length; i++) {
    const op = ix.part.primaryKey(i), line = ix.line.primaryKey(i);
    if (line || op) face(footCount(ix.line, line), op && op.startsWith("p:") ? footCount(ix.part, op) : null);
    depth = Math.max(depth, ix.part.depth(i), ix.line.depth(i));
  }
  for (const k of ix.part.keys()) if (k.startsWith("p:")) face(footCount(ix.line, opLine(ix, k)), footCount(ix.part, k));
  for (const k of ix.line.keys()) face(footCount(ix.line, k), null);
  return ch + Math.max(0, String(depth).length - 1);
}
// Over its 32ch column a face drops its `+` parts first (not beside a 0); CSS ellipsizes the rest.
function fitFoot(n) {
  n.classList.remove("sf-tight");
  if (n.querySelector(".sf-via:not(.sf-keep)") && n.scrollWidth > n.clientWidth + 0.5) n.classList.add("sf-tight");
}
function footTip(ix, c) {
  const at = (x, key) => (FOOT.row != null && key ? x.stack(FOOT.row).find(e => e.key === key) : null);
  const lf = (at(ix.line, FOOT.line) || {}).f, of = (at(ix.part, FOOT.op) || {}).f;
  const rows = (n) => n ? `${n} SASS row${n === 1 ? "" : "s"} ${n === 1 ? "is" : "are"}` : "No SASS row is";
  const more = (x) => x.via ? ` (${x.via} ${x.own ? "more " : ""}reach${x.via === 1 ? "es" : ""} it through inlining)` : "";
  const part = of && of.part != null && DATA.parts[of.part];
  const sub = part ? `its sub-expression ${String(part.text || "").trim().slice(0, 80)}` : "its sub-expression";
  const out = [];
  if (c.L) out.push(`${rows(c.L.own)} attributed to ${lf ? frameLabel(lf) : "this line"}${more(c.L)}.`);
  if (c.O && c.two) out.push(`${c.O.own ? c.O.own + " of them" : "None of them"} ${c.O.own > 1 ? "are" : "is"} ${sub}${more(c.O)}.`);
  else if (c.O && c.L) out.push(`${c.O.own + c.O.via === 1 ? "It is" : "All of them are"} ${sub}.`);
  else if (c.O) out.push(`${rows(c.O.own)} ${sub}${more(c.O)}.`);
  if (lf && lf.source && lf.shown != null && lf.text) out.push("Line: " + lf.text.trim());
  return out.join("\n");
}
// Built once and updated in place, so the stack button keeps keyboard focus through repaints.
function footEls(el) {
  if (!el.querySelector("#sfStack")) {
    el.innerHTML =
      `<span class="sf-pin" title="Selected: click elsewhere or press Esc to release" data-tip="help" hidden>` +
      (window.KIcons ? KIcons.svg("pin", { size: 12 }) : "pin") + `</span><span class="sf-n"></span>` +
      `<button type="button" class="sf-stack" id="sfStack" aria-haspopup="dialog" aria-expanded="false" data-tip="help">` +
      (window.KIcons ? KIcons.svg("layers", { size: 12 }) : "") + `<span class="sf-depth"></span></button>`;
  }
  return { pin: el.querySelector(".sf-pin"), n: el.querySelector(".sf-n"),
           btn: el.querySelector("#sfStack"), depth: el.querySelector(".sf-depth") };
}
function paintFoot() {
  const el = $("sassFootSrc");
  if (!el) return;
  const f = footEls(el);
  f.pin.hidden = !FOOT_PINNED;
  let depth = 0;
  const foot = $("sassFoot"), live = !!(DATA && FUNC);
  const ix = live ? stackIndexes() : null, w = live ? String(STACKIX.width) : "";
  if (foot && foot.style.getPropertyValue("--sf-w") !== w) {
    if (w) foot.style.setProperty("--sf-w", w); else foot.style.removeProperty("--sf-w");
  }
  const row = live && !!FOOT;
  // With library headers off, or in a build made with them off, a row with no line had its line in a library header
  // or none at all (SrcStack.withoutLibraries, pipeline_rows.drop_library_frames): either way no line of theirs.
  const depthOff = !!(row && (!libraryDepthOn() || DATA.library_depth === false));
  const none = depthOff ? "No line of your own files holds this row." : "No lineinfo for this row";
  if (!row || (!FOOT.op && !FOOT.line)) {
    f.n.className = "sf-n sf-idle"; f.n.dataset.tip = "help"; f.n.textContent = "– SASS";
    instructionTip(f.n, row ? (depthOff ? none : "No lineinfo for this row: no source line holds it")
                                     : "Hover or select a SASS row, a sub-expression or a source line");
  } else {
    const c = footFace(footCount(ix.line, FOOT.line), footCount(ix.part, FOOT.op));
    f.n.className = "sf-n"; f.n.dataset.tip = "info";
    f.n.innerHTML = c.html;
    instructionTip(f.n, footTip(ix, c));
    fitFoot(f.n);
    depth = FOOT.row != null ? stackIndex().depth(FOOT.row) : 0;
  }
  const frames = `${depth} frame${depth === 1 ? "" : "s"}`;
  f.btn.disabled = !depth;
  f.btn.setAttribute("aria-expanded", String(!!STACK));
  f.btn.setAttribute("aria-label", `Source stack, ${frames}`);
  instructionTip(f.btn, depth ? `Source stack: ${frames}, outermost first. Opens it and selects this row`
                              : row ? none : "Source stack: hover or select a SASS row");
  f.depth.textContent = String(depth);
}
{
  const host = $("sassFootSrc");
  if (host) host.addEventListener("click", (e) => {
    if (!e.target.closest("#sfStack") || !FOOT || FOOT.row == null) return;
    e.stopPropagation();
    if (STACK) { closeSourceStack(); return; }
    openSourceStack(FOOT.row);
  });
}

// `sass-row-hover` (docs/CHROME.md "SASS footer"): {row, listing, selected}, fired on any change, even while a
// selection freezes highlights (sassrange.js reads the pair). `listing` is "<kernel>/<function>#<rebuild n>".
let ROWEV = { row: null, selected: null, listing: null };
let LISTING_ROWS = null, LISTING_N = 0, LISTING_KEY = null;
function listingKey() {
  if (!DATA || !FUNC) return null;
  if (sassInsns !== LISTING_ROWS) {
    LISTING_ROWS = sassInsns;
    LISTING_KEY = `${DATA.kernel || ""}/${FUNC}#${++LISTING_N}`;
  }
  return LISTING_KEY;
}
function instructionRowAt(i) {
  return i != null && Number.isInteger(i) && sassInsns[i] && sassInsns[i].label == null ? i : null;
}
function emitRowHover(row, selected) {
  const listing = listingKey();
  if (listing == null) { row = null; selected = null; }
  if (row === ROWEV.row && selected === ROWEV.selected && listing === ROWEV.listing) return;
  ROWEV = { row, selected, listing };
  document.dispatchEvent(new CustomEvent("sass-row-hover", { detail: { row, listing, selected } }));
}
document.addEventListener("mouseover", (e) => {
  const t = e.target instanceof Element ? e.target : null;
  const r = t && t.closest("#sass .row[data-i]");
  const row = r ? instructionRowAt(+r.dataset.i) : null;
  if (row !== ROWEV.row) emitRowHover(row, ROWEV.selected);
});
document.addEventListener("mouseout", (e) => {
  if (!e.relatedTarget && ROWEV.row != null) emitRowHover(null, ROWEV.selected);
});
// Panes re-pins in two steps (release, then pin): read the selection once the call is over.
let rowEvQueued = false;
document.addEventListener("kscope:pin-changed", () => {
  if (rowEvQueued) return;
  rowEvQueued = true;
  queueMicrotask(() => {
    rowEvQueued = false;
    emitRowHover(ROWEV.row, instructionRowAt(pinnedRowIndex()));
    placeRowStack();
  });
});

// The stack button at the selected row's right end, placed on a pin change and on every windowed repaint.
let rowStackBtn = null;
function placeRowStack() {
  const pe = Panes.pinnedElement();
  const row = pe && pe.matches && pe.matches("#sass .row[data-i]") && pe.isConnected ? pe : null;
  const i = row ? instructionRowAt(+row.dataset.i) : null;
  const depth = i != null && DATA && FUNC ? stackIndex().depth(i) : 0;
  if (!depth) {
    if (rowStackBtn) { rowStackBtn.remove(); rowStackBtn = null; }
    return;
  }
  if (rowStackBtn && rowStackBtn.parentElement !== row) {
    rowStackBtn.remove();
    rowStackBtn = null;
  }
  let b = rowStackBtn || row.querySelector(":scope > .row-stack");
  if (!b) {
    b = document.createElement("button");
    b.type = "button"; b.className = "row-stack"; b.dataset.tip = "help";
    b.innerHTML = (window.KIcons ? KIcons.svg("layers", { size: 12 }) : "") + `<span class="rs-depth"></span>`;
    row.appendChild(b);
  }
  rowStackBtn = b;
  const frames = `${depth} frame${depth === 1 ? "" : "s"}`;
  // the digit is CSS content, so a text selection over the rows copies no "2"
  b.querySelector(".rs-depth").dataset.n = String(depth);
  b.setAttribute("aria-label", `Source stack, ${frames}`);
  b.setAttribute("aria-expanded", String(!!(STACK && STACK.row === i)));
  instructionTip(b, `Source stack: ${frames}, outermost first. Opens it for this row`);
}
if (window.RowWin) RowWin.onPaint(placeRowStack);
document.addEventListener("click", (e) => {
  const b = e.target instanceof Element ? e.target.closest("#sass .row-stack") : null;
  if (!b) return;
  const r = b.closest(".row[data-i]"), i = r ? instructionRowAt(+r.dataset.i) : null;
  // the button is not the row: no later document click handler may read it as a row click
  e.stopImmediatePropagation();
  if (i == null) return;
  if (STACK && STACK.row === i) closeSourceStack(); else { footRow(i); openSourceStack(i); }
  placeRowStack();
});

// The source stack panel: one level per frame, outermost first, each a `line` nav over an `op` nav (`← k/N →`
// through the rows sharing it). Every step pins the new row; STACK.by, the grouping last stepped, decides what
// lights. A KChrome.float anchored at its top; keepAt keeps the pressed arrow under the pointer.
let STACK = null;
let STACK_SELF = false;         // our own pin transitions (do not re-render)
const ssMarks = Panes.marks("ssgrp");
const stackLineIndex = () => stackIndexes().line;
const lineKeyOf = (f) => SrcStack.keyOf(f, "line");
// A click on a level in a listed library header opens it once the header's text is here (app_load.js libraryText), so
// the stack and the Source pane draw it once, and a refusal is said in the level (frameCodeHtml). go() runs at once for
// any other frame. A later stack action, a close or another kernel drops a late answer.
let stackAsk = 0;
function withFrameText(f, go) {
  const t = ++stackAsk, lib = f && f.source && f.source.library && f.source.orig_source == null ? f.source : null;
  if (!lib) { go(); return; }
  libraryText(lib).then(() => { if (t === stackAsk) go(); });
}
function closeSourceStack() {
  stackAsk++;
  if (!STACK) return;
  const hadFocus = STACK.el.contains(document.activeElement);
  removeEventListener("resize", STACK.onResize);
  STACK.fl.destroy();
  STACK.el.remove(); STACK = null;
  ssMarks.clear();
  placeRowStack();
  const b = $("sfStack");
  if (b) b.setAttribute("aria-expanded", "false");
  // A keyboard user lands back on the button, minus its focus tooltip, which would take the next Escape.
  if (hadFocus && b && !b.disabled) {
    b.focus({ preventScroll: true });
    if (window.KTooltips && KTooltips.hide) KTooltips.hide();
  }
}
// The box opens at once on the row's own level, and a level in a header not opened yet moves no pane (stackSelect):
// a click on that level opens the header.
function openSourceStack(i) {
  const ix = stackIndex();
  if (i == null || !ix.depth(i)) return;
  closeSourceStack();
  const el = document.createElement("div");
  el.className = "sass-source-stack"; el.tabIndex = -1;
  el.setAttribute("role", "dialog"); el.setAttribute("aria-label", "Source stack");
  // its tips open beside it, never over its next levels (tooltips.js)
  el.dataset.tipBeside = "";
  // the bar is built once and keeps its focus and drag; the body repaints per row
  el.innerHTML =
    `<div class="ss-bar">` +
    `<span class="ss-grip" tabindex="0" role="button" aria-label="Move the source stack: arrow keys move it, Home puts it back" ` +
    `title="Drag to move. Arrows move it (Shift: further); Home or double-click puts it back" data-tip="help">` +
    (window.KIcons ? KIcons.svg("grip", { size: 14 }) : "⠿") + `</span>` +
    `<b>source stack</b><span class="ss-dir">outermost → deepest</span>` +
    `<button type="button" class="ss-copy" data-copy>copy</button>` +
    `<button type="button" class="ss-x" data-close aria-label="Close source stack" title="Close (Esc)">` +
    (window.KIcons ? KIcons.svg("close", { size: 12 }) : "×") + `</button></div>` +
    `<div class="ss-body"></div>`;
  document.body.appendChild(el);
  const fl = KChrome.float(el, { handle: el.querySelector(".ss-bar"), grip: el.querySelector(".ss-grip"),
    setting: "sass.stackPos", start: stackStart, margin: 8, minVisible: 160,
    // the start spot's shortened height (stackStart) holds until the person moves the box
    maxHeight: () => (STACK && STACK.cap) || Infinity,
    // back at the start spot (Home, a double-click): show the row as an open does
    onMove: (how) => {
      if (!STACK) return;
      if (how === "reset") revealStackRow(STACK.row);
      else if (STACK.cap) { STACK.cap = null; fl.fit(); }
    } });
  // A shortened box (at its start spot until moved) is placed again for a resized window, so the spot and the cap
  // follow the new room and the cap goes once the box fits. It runs after the float's
  // own resize fit, which keeps the old spot. The start spot is worked out from the box's whole height as it stands
  // (scrollHeight), never by uncapping it, so the box keeps its scroll, and a band that did not change moves nothing
  //.
  const onResize = () => {
    if (!STACK || STACK.el !== el || !STACK.cap) return;
    const s = el.scrollTop;
    const p = stackStart({ width: el.offsetWidth, height: el.scrollHeight + el.offsetHeight - el.clientHeight });
    fl.moveTo(p.left, p.top);
    el.scrollTop = s;
  };
  addEventListener("resize", onResize);
  STACK = { el, body: el.querySelector(".ss-body"), row: i, key: ix.primaryKey(i), sel: -1, want: null,
            by: "op", fl, placed: false, cap: null, onResize };
  el.addEventListener("click", onStackClick);
  el.addEventListener("keydown", onStackKey);
  // a register of this row, or its chip, stays selected: the stack is about that row
  const cur = Panes.pinnedElement();
  const inRow = !!(cur && cur.closest && (cur.closest("#livebar") || pinnedRowIndex() === i)) &&
    !cur.matches("#sass .row[data-i]");
  if (inRow) { renderStack(); settleStack(); revealStackRow(i); } else stackSelect(i, STACK.key);
  if (!STACK) return;
  const b = $("sfStack");
  if (b) b.setAttribute("aria-expanded", "true");
  placeRowStack();
  el.focus({ preventScroll: true });
}
// Unmoved, the box starts at the footer's stack button, a quarter down the SASS list, never over the footer or
// above the list; when no scroll could clear the selected row, it starts just above or below it. A list too short
// for that puts it in the window's free band nearest that spot, a band that leaves the row and every opener of the
// box clear (the row's own stack button and the footer's), covering list
// rows or the SM Latency Model rather than an opener; where no band holds it whole, the tallest one does, the box
// shortened to it so it scrolls inside (STACK.cap).
function stackStart(size) {
  if (STACK) STACK.cap = null;
  const btn = ($("sfStack") || $("sassFoot") || document.body).getBoundingClientRect();
  const foot = $("sassFoot"), f = foot && foot.getClientRects().length ? foot.getBoundingClientRect() : null;
  const top0 = sassListTop(), bottom = f ? f.top : innerHeight - 8;
  let top = top0 + 0.25 * Math.max(0, bottom - top0);
  if (top + size.height > bottom - 6) top = Math.max(top0, bottom - 6 - size.height);
  const left = btn.left, row = STACK && sassRow(STACK.row);
  if (row) {
    const r = row.getBoundingClientRect();
    const at = (t) => ({ top: t, bottom: t + size.height, left, right: left + size.width });
    const hides = (b) => b.top < r.bottom && b.bottom > r.top && b.left < r.right && b.right > r.left;
    if (hides(at(top)) && !stackRowShift(row, at(top))) {
      const tries = [r.top - 6 - size.height, r.bottom + 6]
        .filter(t => t >= top0 && t + size.height <= bottom - 6);
      if (tries.length) top = tries.reduce((a, c) => (Math.abs(c - top) < Math.abs(a - top) ? c : a));
      else {
        const bands = stackBands(r, left, size.width);
        const whole = bands.filter(([t, u]) => u - t >= size.height);
        const near = (t, u) => Math.min(Math.max(top, t), u - size.height);
        if (whole.length) {
          top = whole.map(([t, u]) => near(t, u)).reduce((a, c) => (Math.abs(c - top) < Math.abs(a - top) ? c : a));
        } else if (bands.length) {
          // the tallest band over the list (it covers list rows), unless that leaves the box under STACK_MIN_PX;
          // then the tallest anywhere
          const tallest = (bs) => bs.reduce((a, c) => (c[1] - c[0] > a[1] - a[0] ? c : a));
          const inList = bands.filter(([t, u]) => t >= top0 && u - t >= STACK_MIN_PX);
          const [t, u] = tallest(inList.length ? inList : bands);
          top = t;
          if (STACK) STACK.cap = u - t;
        }
      }
    }
  }
  return { left, top };
}
// the shortest box a band may shorten the stack to while one over the list is preferred: its bar and about two levels
const STACK_MIN_PX = 96;
// The window's vertical bands a box at [left, left + width] may take without covering the row (box r) or an opener
// of the box beside it (the footer's stack button; the row's own is inside the row), 6 px from each. KChrome.float
// keeps 160 px of the box on screen, so a band starts no lower than that leaves.
function stackBands(r, left, width) {
  const m = 8, gap = 6, last = innerHeight - m - 160, right = left + width;
  const cut = [r];
  const foot = $("sfStack");
  if (foot && foot.getClientRects().length) cut.push(foot.getBoundingClientRect());
  const spans = cut.filter(b => b.left < right && b.right > left)
    .map(b => [b.top - gap, b.bottom + gap]).sort((a, b) => a[0] - b[0]);
  const bands = [];
  let y = m;
  for (const [a, b] of spans) { if (a > y) bands.push([y, a]); y = Math.max(y, b); }
  if (innerHeight - m > y) bands.push([y, innerHeight - m]);
  return bands.filter(([t]) => t <= last);
}
// in viewport pixels, under the pane's sticky title and column header
function sassListTop() {
  const pane = $("sassPane");
  if (!pane) return 8;
  let top = pane.getBoundingClientRect().top;
  for (const el of pane.querySelectorAll(":scope > h2, :scope > .sc-head")) {
    if (!el.getClientRects().length || getComputedStyle(el).position !== "sticky") continue;
    top = Math.max(top, el.getBoundingClientRect().bottom);
  }
  return top;
}
// The first repaint places the box; a step keeps its control where it was; others re-cap the height.
function settleStack(anchor) {
  if (!STACK) return;
  if (!STACK.placed) { STACK.fl.place(); STACK.placed = true; return; }
  const ctrl = anchor && anchor.find();
  if (ctrl) STACK.fl.keepAt(ctrl, anchor.y0); else STACK.fl.fit();
}

// Pin row i with the level `key` of its stack; the active grouping lights its source and marks its
// rows. o: {want (the depth to prefer), by (the grouping stepped), anchor ({y0, find}) for settleStack,
// focus (move the focus to the selected level's own button)}.
function stackSelect(i, key, o) {
  if (!STACK) return;
  stackAsk++;
  const opt = o || {};
  const list = $("sassPane"), keepTop = list ? list.scrollTop : 0;
  const st = stackIndex().stack(i), d = pickLevel(st, key, opt.want), e = d >= 0 ? st[d] : null;
  // a listed header without its text (not opened yet, or refused) moves no pane
  const f = e && e.f, mapped = !!(f && f.source && f.shown != null && f.source.orig_source != null);
  STACK_SELF = true;
  try {
    // Release the old pin before painting: a windowed list re-applies a pin on every paint.
    Panes.unpin();
    const row = sassRow(i) || Panes.rowFor($("sass"), i);
    if (!row) return;
    if (opt.by) STACK.by = opt.by;
    const by = stackBy(e), group = !e ? null : by === "op" ? e.key : lineKeyOf(f);
    const lit = !mapped ? null : by === "op" ? "part" : "line";
    STACK.row = i; STACK.key = e ? e.key : key; STACK.want = d >= 0 ? d : null;
    if (mapped) setActiveFile(f.source.path);
    // Only the first paint scrolls; repaints of a windowed list must not scroll back to the part.
    let scroll = true;
    Panes.pinAnchor({ el: row, resolveEl: () => sassRow(i), isPart: lit === "part",
      apply: () => {
        // a frame picked in the stack is an explicit go-to: it moves the source whatever nav.jumpSass says
        if (lit === "part")
          Panes.highlightPart(f.part, { force: true, scroll, jump: scroll, srcEl: sassRow(i), from: "sass",
                                        still: !scroll });
        else if (lit === "line" && window.SrcView) { SrcView.setLineHl(f.shown); if (scroll) SrcView.revealLine(f.shown); }
        scroll = false;
        applySassInstruction(i);
        markStackGroup(group, by);
      },
      // the line light is ours; the pin engine clears a part light itself
      unmark: () => { ssMarks.clear(); if (lit === "line" && window.SrcView) SrcView.setLineHl(null); } });
  } finally { STACK_SELF = false; }
  // The SASS list moves only for the stepped row, and only when it is not clear of the box.
  if (list && list.scrollTop !== keepTop) list.scrollTop = keepTop;
  renderStack();
  settleStack(opt.anchor);
  if (opt.focus && STACK) STACK.body.querySelector(`.ss-frame[data-depth="${STACK.sel}"] .ss-go`)?.focus({ preventScroll: true });
  if (!opt.anchor) revealStackLevel();
  revealStackRow(i);
}
// The selected level whole in the box's visible part, under its sticky bar: a shortened box scrolls to it (so
// ArrowDown never leaves the lower level under the box's edge). A step keeps its control instead.
function revealStackLevel() {
  if (!STACK) return;
  const box = STACK.el, lvl = STACK.body.querySelector(`.ss-frame[data-depth="${STACK.sel}"]`);
  if (!lvl) return;
  const b = box.getBoundingClientRect(), r = lvl.getBoundingClientRect(), bar = box.querySelector(".ss-bar");
  const top = Math.max(b.top, bar ? bar.getBoundingClientRect().bottom : b.top), bottom = b.top + box.clientHeight;
  if (r.bottom > bottom) box.scrollTop += Math.min(r.bottom - bottom, r.top - top);
  else if (r.top < top) box.scrollTop -= top - r.top;
}
// one key can sit at several depths: prefer `want`, else the outermost; -1 if none
function pickLevel(st, key, want) {
  if (want != null && st[want] && st[want].key === key) return want;
  return st.findIndex(x => x.key === key);
}
// the one last stepped, or the line when the level has no sub-expression
function stackBy(e) {
  return STACK && STACK.by === "op" && e && e.key.startsWith("p:") ? "op" : "line";
}
function markStackGroup(key, by) {
  ssMarks.clear();
  if (key == null) return;
  (by === "line" ? stackLineIndex() : stackIndex()).group(key).forEach(j => ssMarks.add(sassRow(j), "ss-grp"));
}
// Step level d to the previous/next row of its sub-expression ("op") or line ("line"). A line step
// lands on the new row's level on that line at the old depth when it can, else the outermost.
function stepStack(d, by, dir, anchor) {
  if (!STACK) return false;
  const ix = stackIndex(), i = STACK.row, e = ix.stack(i)[d];
  if (!e) return false;
  let j, key, want = d;
  if (by === "op") {
    if (!e.key.startsWith("p:")) return false;
    j = ix.step(i, e.key, dir); key = e.key;
  } else {
    const lk = lineKeyOf(e.f);
    j = stackLineIndex().step(i, lk, dir);
    if (j == null) return false;
    const nst = ix.stack(j), hits = [];
    nst.forEach((x, k) => { if (lineKeyOf(x.f) === lk) hits.push(k); });
    want = hits.length ? (hits.includes(d) ? d : hits[0]) : null;
    key = want != null ? nst[want].key : ix.primaryKey(j);
  }
  if (j == null) return false;
  STACK.moved = d;                // the stepped level: its focus follows it
  stackSelect(j, key, { by, want, anchor });
  if (STACK) STACK.moved = null;  // renderStack took it, unless nothing painted
  return true;
}
// When no scroll keeps the row clear of the box nothing moves: the box's instruction line names it.
function revealStackRow(i) {
  if (!STACK) return;
  const row = sassRow(i) || Panes.rowFor($("sass"), i);  // a windowed list paints it
  if (!row) return;
  const shift = stackRowShift(row, STACK.el.getBoundingClientRect());
  if (shift && shift.d) shift.sc.scrollTop -= shift.d;
}
// A clicked SASS row ends whole in view, clear of the pane's sticky title, column header and footer, by the least
// scroll: the click moves no other pane, so a row half under the footer stayed half hidden. The footer can grow
// with what the click selected, so the next frame checks again.
function revealPickedRow(i) {
  const fit = () => {
    const row = sassRow(i), pane = $("sassPane");
    if (!row || !pane || !pane.contains(row)) return;
    const r = row.getBoundingClientRect(), s = pane.getBoundingClientRect(), foot = $("sassFoot");
    const f = foot && pane.contains(foot) && foot.getClientRects().length ? foot.getBoundingClientRect() : null;
    const top = Math.max(s.top, sassListTop()), bottom = Math.min(s.top + pane.clientHeight, f ? f.top : Infinity);
    if (r.bottom > bottom + 0.5) pane.scrollTop += Math.min(r.bottom - bottom, r.top - top);
    else if (r.top < top - 0.5) pane.scrollTop -= top - r.top;
  };
  fit();
  requestAnimationFrame(fit);
}
// A box over the list leaves two free bands, beside it one. A row inside a band stays; otherwise it is
// centred in the largest band the scroll range reaches. Returns {sc, d} (px, + = down) or null.
function stackRowShift(row, b) {
  let sc = row.parentElement;
  while (sc && sc !== document.body) {
    const oy = getComputedStyle(sc).overflowY;
    if ((oy === "auto" || oy === "scroll") &&
        (sc.scrollHeight > sc.clientHeight || sc.classList.contains("pane"))) break;
    sc = sc.parentElement;
  }
  if (!sc || sc === document.body) return null;
  const r = row.getBoundingClientRect(), s = sc.getBoundingClientRect();
  const foot = $("sassFoot"), f = foot && sc.contains(foot) && foot.getClientRects().length
    ? foot.getBoundingClientRect() : null;
  const lo = Math.max(s.top, sc === $("sassPane") ? sassListTop() : s.top) + 4;
  const hi = Math.min(s.bottom, f ? f.top : s.bottom) - 4, GAP = 6;
  const over = b.left < s.right && b.right > s.left && b.top < hi && b.bottom > lo;
  const bands = (over ? [[lo, b.top - GAP], [b.bottom + GAP, hi]] : [[lo, hi]])
    .filter(([t, u]) => u - t >= r.height);
  if (bands.some(([t, u]) => r.top >= t && r.bottom <= u)) return { sc, d: 0 };
  const st = sc.scrollTop, max = Math.max(0, sc.scrollHeight - sc.clientHeight);
  for (const [t, u] of bands.sort((x, y) => (y[1] - y[0]) - (x[1] - x[0]))) {
    const d = Math.min(Math.max(t + (u - t - r.height) / 2 - r.top, st - max), st);
    if (r.top + d >= t - 0.5 && r.bottom + d <= u + 0.5) return { sc, d };
  }
  return null;
}

// A level's code line when it has none to show: why, in a few words, or "" for a listed header not opened yet (its
// file and line say where; its text comes when a person opens it).
function frameNoCode(f) {
  if (!f.source) return f.ambiguous ? "ambiguous file name: several loaded files share it"
    : libraryUnreadable(f.file) || "source not embedded";
  if (f.source.orig_source == null) return f.source.said || "";
  return f.shown == null ? "source mapping unavailable" : null;
}
const lineOffMemo = new WeakMap();
function frameCodeHtml(f) {
  const no = frameNoCode(f);
  if (no != null) return no && `<i>${esc(no)}</i>`;
  const lines = srcLinesOf(f.source), raw = lines[f.shown - 1] || "";
  const lead = raw.length - raw.trimStart().length, text = raw.trim();
  const part = f.part != null && DATA.parts[f.part];
  if (!part) return esc(text);
  let offs = lineOffMemo.get(f.source);
  if (!offs) {
    offs = [0];
    for (let k = 0; k < lines.length; k++) offs.push(offs[k] + lines[k].length + 1);
    lineOffMemo.set(f.source, offs);
  }
  const at = offs[f.shown - 1] + lead;
  const s = Math.max(0, part.start_off - at), e = Math.min(text.length, part.end_off - at);
  if (!(e > s)) return esc(text);
  return esc(text.slice(0, s)) + `<mark>${esc(text.slice(s, e))}</mark>` + esc(text.slice(e));
}
// A level's groups {key, rank, of}: its sub-expression's and its line's, each null when absent.
function levelGroups(i, e) {
  const lix = stackLineIndex(), lk = lineKeyOf(e.f), r = lix.rank(i, lk);
  const op = e.key.startsWith("p:") ? { key: e.key, rank: e.rank, of: e.of } : null;
  const line = r ? { key: lk, rank: r, of: lix.group(lk).length } : null;
  // same: the op's rows are the line's rows, so the level shows one nav
  let same = false;
  if (op && line && op.of === line.of && op.rank === line.rank) {
    const a = stackIndex().group(op.key), b = lix.group(lk);
    same = a.length === b.length && a.every((x, k) => x === b[k]);
  }
  return { op, line, same };
}
function shortPart(p, max) {
  const t = p != null ? partText(p) : "";
  return t.length > max ? t.slice(0, max - 1) + /* not a wait: an abbreviated value or static text. */ "…" : t;
}
function renderStack() {
  if (!STACK) return;
  const ix = stackIndex(), i = STACK.row, st = ix.stack(i), ins = sassInsns[i];
  if (!st.length || !ins) { closeSourceStack(); return; }
  const pk = ix.primaryKey(i);
  let sel = pickLevel(st, STACK.key, STACK.want);
  if (sel < 0) sel = st.findIndex(e => e.key === pk);
  if (sel < 0) sel = st.length - 1;
  const was = STACK.keys || [], moved = STACK.moved;
  STACK.moved = null;
  STACK.key = st[sel].key; STACK.sel = sel; STACK.want = sel; STACK.keys = st.map(e => e.key);
  // The focused control survives the repaint, following its level (when stepped) or its key to the new depth.
  const a = document.activeElement, inBody = a && STACK.body.contains(a) && a.matches("button");
  const depthOf = (d) => {
    if (moved != null && +d === moved) return sel;
    const nd = STACK.keys.indexOf(was[+d]);
    return nd >= 0 ? nd : +d;
  };
  const keep = inBody
    ? (a.dataset.step ? `[data-by="${a.dataset.by}"][data-step="${a.dataset.step}"][data-depth="${depthOf(a.dataset.depth)}"]`
       : a.dataset.go != null ? `[data-go="${depthOf(a.dataset.go)}"]` : null) : null;
  const num = KSettings.get("sass.instructionNumbers") ? "#" + stackOrdinal(i) : hex(ins.addr || 0);
  const levels = st.map(e => levelGroups(i, e));
  // one count width for the box, so the arrows form two straight columns
  let kw = 8;
  levels.forEach(g => [g.op, g.line].forEach(x => { if (x) kw = Math.max(kw, `${x.rank}/${x.of}`.length + 1); }));
  STACK.el.style.setProperty("--ss-kw", kw + "ch");
  const act = stackBy(st[sel]);
  const navRow = (e, d, by, g, both) => {
    const what = both ? "sub-expression and line" : by === "op" ? "sub-expression" : "line";
    if (!g) {
      const why = by === "op" ? "no sub-expression: this frame's line has none"
                              : "not counted: the line index stops before this row";
      return `<div class="ss-navrow ${by} ss-none" aria-hidden="true" title="${why}">` +
        `<span class="ss-nb"></span><span class="ss-k">–</span><span class="ss-nb"></span></div>`;
    }
    const ln = `line ${e.f.shown ?? e.f.line ?? "?"}`;
    const name = both ? `sub-expression ${shortPart(e.f.part, 60) || e.key}, the only one on ${ln}`
      : by === "op" ? `sub-expression ${shortPart(e.f.part, 60) || e.key}` : ln;
    const whose = by === "op" ? `this sub-expression${e.f.part != null && partText(e.f.part) ? " (" + shortPart(e.f.part, 120) + ")" : ""}`
                              : `this source line (${e.f.file}:${e.f.shown ?? e.f.line ?? "?"})`;
    const keys = by === "op" ? ["←", "→"] : ["Shift+←", "Shift+→"];
    const on = d === sel && (both || by === act);
    return `<div class="ss-navrow ${both ? "line op ss-both" : by}${on ? " ss-act" : ""}" role="group" aria-label="${esc(name)}: row ${g.rank} of ${g.of}">` +
      `<button type="button" data-by="${by}" data-step="-1" data-depth="${d}" data-key-repeats="stack-${d}-${by}-previous"${g.rank > 1 ? "" : " disabled"} ` +
      `aria-label="Previous row of this ${what}" title="Previous row of this ${what} (${keys[0]})" data-tip="help">←</button>` +
      `<span class="ss-k" title="${esc(`Row ${g.rank} of the ${g.of} SASS rows whose stack holds ${whose}`)}">` +
      `<span class="ss-kn">${g.rank}/${g.of}</span></span>` +
      `<button type="button" data-by="${by}" data-step="1" data-depth="${d}" data-key-repeats="stack-${d}-${by}-next"${g.rank < g.of ? "" : " disabled"} ` +
      `aria-label="Next row of this ${what}" title="Next row of this ${what} (${keys[1]})" data-tip="help">→</button></div>`;
  };
  STACK.body.innerHTML =
    `<div class="ss-ins" title="the selected SASS instruction (address ${hex(ins.addr || 0)})"><span class="ss-num">${num}</span>` +
    `<code>${esc(ins.sass || "")}</code>` +
    `<span class="ss-legend" aria-hidden="true" title="each level's two navs: its source line (line: Shift+← →) over its sub-expression (op: ← →); one nav when they step the same rows">` +
    `<span>line</span><span>op</span></span></div>` +
    st.map((e, d) => {
      const on = d === sel, loc = `${e.f.file}:${e.f.shown ?? e.f.line ?? "?"}`, g = levels[d];
      const kind = e.key.startsWith("p:") ? "sub-expression" : "source line";
      // the row's own attribution reads in the text's colour; hover and screen readers still say it
      const own = e.key === pk;
      // the selected level of a header not opened yet (the arrow keys select without opening) says how to open it,
      // except in a look, where the current build may read another copy and refuse it (app_load.js libraryText)
      const code = frameCodeHtml(e.f) || (on && !LOOK && e.f.source && e.f.source.orig_source == null
        ? "<i>A click or Enter opens this header.</i>" : "");
      return `<div class="ss-frame${on ? " ss-on" : ""}${own ? " ss-own" : ""}" data-depth="${d}">` +
        `<button type="button" class="ss-go" data-go="${d}" aria-pressed="${on}">` +
        `<span class="ss-loc"${own ? ` title="this row's own attribution: the ${kind} the SASS pane and the source highlight use"` : ""}>` +
        `${esc(loc)}${own ? `<span class="ss-sr">, this row's own attribution</span>` : ""}</span>` +
        `<code>${code}</code></button>` +
        // line over op; one nav (stepping by line) when both step the same rows
        `<div class="ss-nav2">${g.same ? navRow(e, d, "line", g.line, true)
          : navRow(e, d, "line", g.line) + navRow(e, d, "op", g.op)}</div></div>`;
    }).join("") +
    (ix.truncated || stackLineIndex().truncated
      ? `<div class="ss-note">the index stops at ${SrcStack.CAP} row frames: later rows are not counted</div>` : "");
  // an arrow that just reached its group's end is disabled: focus moves to the nav's other arrow
  let back = keep && STACK.body.querySelector(keep);
  if (back && back.disabled && back.dataset.step) {
    const other = STACK.body.querySelector(keep.replace(`[data-step="${back.dataset.step}"]`,
      `[data-step="${-back.dataset.step}"]`));
    if (other) back = other;
  }
  if (back && !back.disabled) back.focus({ preventScroll: true });
  else if (keep) STACK.el.focus({ preventScroll: true });
}
// The bar's `copy`: the instruction, then per level outermost first its counts, line and sub-expression.
function frameCodeText(f) {
  if (!f.source && f.ambiguous) return "(ambiguous file name)";
  const no = frameNoCode(f);
  if (no != null) return no && `(${no})`;
  return (srcLinesOf(f.source)[f.shown - 1] || "").trim();
}
function stackText() {
  if (!STACK) return "";
  const ix = stackIndex(), i = STACK.row, st = ix.stack(i), ins = sassInsns[i] || {};
  const addr = hex(ins.addr || 0);
  const head = KSettings.get("sass.instructionNumbers")
    ? `#${stackOrdinal(i)}  ${ins.sass || ""}  (${addr})` : `${addr}  ${ins.sass || ""}`;
  const count = (g) => (g ? `${g.rank}/${g.of}` : "–");
  return [head, ...st.map(e => {
    const loc = `${e.f.file}:${e.f.shown ?? e.f.line ?? "?"}`, g = levelGroups(i, e);
    const sub = e.f.part != null ? partText(e.f.part) : "";
    return `${loc}  ${g.same ? `line = op ${count(g.op)}` : `line ${count(g.line)} · op ${count(g.op)}`}  ${frameCodeText(e.f)}` +
      (sub ? `  [op: ${sub}]` : "");
  })].join("\n");
}
// its canonical twin's text, as provenance.py's `subexpr`
function partText(p) {
  const canon = SrcStack.canonParts(DATA), part = DATA && DATA.parts && DATA.parts[canon.has(p) ? canon.get(p) : p];
  return part && typeof part.text === "string" ? part.text.replace(/\s+/g, " ").trim() : "";
}
function stackOrdinal(i) {
  let n = 0;
  for (let k = 0; k <= i; k++) if (sassInsns[k] && sassInsns[k].label == null) n++;
  return n;
}
function onStackClick(e) {
  e.stopPropagation();            // nothing in the panel may reach the pin engine
  const b = e.target.closest("button");
  if (!b || !STACK) return;
  if (b.hasAttribute("data-close")) { closeSourceStack(); return; }
  if (b.hasAttribute("data-copy")) { KChrome.copyText(stackText(), b); return; }
  if (b.dataset.go != null) {
    const d = +b.dataset.go, row = STACK.row, f = stackIndex().stack(row)[d];
    if (f) withFrameText(f.f, () => { if (STACK && STACK.row === row) stackSelect(row, f.key, { want: d }); });
    return;
  }
  if (b.dataset.step) {
    // the anchor: this arrow on the stepped level at its new depth
    const sel = `[data-by="${b.dataset.by}"][data-step="${b.dataset.step}"]`;
    stepStack(+b.dataset.depth, b.dataset.by, +b.dataset.step, { y0: b.getBoundingClientRect().top,
      find: () => STACK && STACK.body.querySelector(`${sel}[data-depth="${STACK.sel}"]`) });
  }
}
// ↑/↓ select a level; ←/→ step its sub-expression (its line when it has none), Shift+←/→ its line.
function onStackKey(e) {
  // Alt, Ctrl and ⌘ with an arrow stay the browser's (Back, Forward, scroll)
  if (!STACK || e.altKey || e.ctrlKey || e.metaKey) return;
  const st = stackIndex().stack(STACK.row);
  let d = pickLevel(st, STACK.key, STACK.want);
  if (d < 0) d = st.length - 1;
  if (e.key === "ArrowUp" || e.key === "ArrowDown") {
    e.preventDefault(); e.stopPropagation();
    const nd = Math.max(0, Math.min(st.length - 1, d + (e.key === "ArrowUp" ? -1 : 1)));
    if (nd === d) return;
    // As in a list box, the focus in the box moves to the selected level's own button, which the reveal shows below
    // the title bar, so the focus and the shown level never disagree.
    // a level in a header not opened yet moves no pane; its button (a click, Enter) opens it
    const inBox = STACK.el.contains(document.activeElement);
    stackSelect(STACK.row, st[nd].key, { want: nd, focus: inBox });
  } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault(); e.stopPropagation();
    const by = e.shiftKey || !(st[d] && st[d].key.startsWith("p:")) ? "line" : "op";
    const lvl = STACK.body.querySelector(`.ss-frame[data-depth="${d}"]`);
    stepStack(d, by, e.key === "ArrowLeft" ? -1 : 1, lvl && { y0: lvl.getBoundingClientRect().top,
      find: () => STACK && STACK.body.querySelector(`.ss-frame[data-depth="${STACK.sel}"]`) });
  }
}
// What's new "Show me" (whatsnew.js): open the stack of the first row with the most frames.
window.KSourceStack = {
  canOpen: () => !!(DATA && FUNC && $("sassFootSrc")),
  open() {
    if (!DATA || !FUNC) return false;
    const ix = stackIndex();
    let best = -1;
    sassInsns.forEach((ins, k) => { if (ix.depth(k) > (best < 0 ? 0 : ix.depth(best))) best = k; });
    if (best < 0) return false;
    footRow(best);
    openSourceStack(best);
    return !!STACK;
  },
  isOpen: () => !!STACK,
  // tests stub the float's keepAt to prove the anchor checks can fail
  box: () => (STACK ? STACK.fl : null),
};
// the pinned row, or the row of a pinned register token
function pinnedRowIndex() {
  const el = Panes.pinnedElement();
  const row = el && el.closest ? el.closest("#sass .row[data-i]") : null;
  return row ? +row.dataset.i : null;
}
// The panel follows the selection: another SASS row re-targets it, a register chip keeps it, anything else closes it.
document.addEventListener("kscope:pin-changed", () => {
  FOOT_PINNED = Panes.pinActive();
  paintFoot();
  if (!STACK || STACK_SELF) return;
  // Panes re-pins in two steps; decide once the call is over, or row-to-row reads as "nothing selected".
  if (!pinFollowQueued) { pinFollowQueued = true; queueMicrotask(followPin); }
});
let pinFollowQueued = false;
function followPin() {
  pinFollowQueued = false;
  if (!STACK || STACK_SELF) return;
  const el = Panes.pinnedElement();
  if (!el) { closeSourceStack(); return; }
  if (el.closest && el.closest("#livebar")) return;
  const i = pinnedRowIndex();
  if (i == null) { closeSourceStack(); return; }
  if (i === STACK.row) return;
  if (!stackIndex().depth(i)) { closeSourceStack(); return; }
  STACK.row = i; STACK.key = stackIndex().primaryKey(i); STACK.want = null;
  ssMarks.clear();
  renderStack();
  settleStack();                  // no anchor: the box keeps its top-left
  placeRowStack();                // the new row's button shows the box open
}
// Esc closes the box only when it is the innermost thing open: not one inside another overlay, one a popover took
// (chrome.js listens first), or one that closed the Timeline's kept tips.
const OVER_STACK = "dialog[open], [role=dialog], [role=menu], .kf-float, .monaco-editor .editor-widget";
document.addEventListener("keydown", e => {
  if (e.key !== "Escape" || !STACK || e.defaultPrevented) return;
  const t = e.target instanceof Element ? e.target : null;
  if (t && !STACK.el.contains(t) && t.closest(OVER_STACK)) return;
  e.preventDefault(); e.stopImmediatePropagation();
  if (!e.ktTipsClosed) closeSourceStack();
}, true);
document.addEventListener("kscope:subject", () => { closeSourceStack(); setFoot(null); });
function instructionTip(el, text) {
  if (!el) return;
  if (text) {
    el.setAttribute(el.hasAttribute("data-kstip") ? "data-kstip" : "title", text);
  } else {
    el.removeAttribute("title"); el.removeAttribute("data-kstip");
  }
}
function annotateInlineInfo(root) {
  sassRowsIn(root).forEach(r => {
    const ins = sassInsns[+r.dataset.i];
    if (!ins || ins.label != null) return;
    const frames = inlineFrames(ins);
    const gutter = r.querySelector(".gutter");
    if (gutter && ins.file && ins.line != null) {
      // a quick build's plain row (pipeline_rows.py quick_rows) says why it names a statement line
      gutter.title = `address ${hex(ins.addr || 0)} · ` + rowSource(ins).where +
        (ins.plain ? " · statement line: the split changed this code" : "");
      gutter.dataset.tip = "row";
    }
    if (frames.length > 1) {
      if (gutter) gutter.title += ` · ${frames.length} source frames`;
      instructionTip(r, "");
      if (ins.deep_file != null) r.classList.add("ll-inl");
    }
    // a repaint keeps the opcode evidence a hover already fetched
    const c = instructionEvidence.get(ins);
    if (c && c.meta) applyOpcodeEvidence(r, ins, c.meta);
  });
}
// NCU evidence for an opcode is hover detail: asked on hover, never per paint.
function applyOpcodeEvidence(r, ins, meta) {
  if (!r.isConnected || sassInsns[+r.dataset.i] !== ins) return;
  const op = r.querySelector(".op-isa");
  const tip = [meta.text, op?.dataset.outputs].filter(Boolean).join("\n");
  instructionTip(op, tip);
  instructionTip(r, "");
}
function opcodeEvidence(r) {
  const ins = sassInsns[+r.dataset.i];
  if (!ins || ins.label != null || !window.SassInspect || !Panes.sassIsaBase()) return;
  const base = Panes.sassIsaBase(), arch = ins.arch || AppLive.arch();
  const key = base + arch;
  let cached = instructionEvidence.get(ins);
  if (cached && cached.key === key) {
    if (cached.meta) applyOpcodeEvidence(r, ins, cached.meta);
    return;
  }
  cached = {key, promise: SassInspect.inspect(base, arch, ins), meta: null};
  instructionEvidence.set(ins, cached);
  cached.promise.then(meta => {
    if (instructionEvidence.get(ins)?.key !== key) return;
    if (!meta || meta.unavailable) instructionEvidence.delete(ins);
    if (!meta) return;
    cached.meta = meta;
    applyOpcodeEvidence(r, ins, meta);
  });
}
document.addEventListener("pointerover", e => {
  const op = e.target && e.target.closest ? e.target.closest("#sass .op-isa") : null;
  const r = op ? op.closest(".row[data-i]") : null;
  if (r) opcodeEvidence(r);
}, true);
