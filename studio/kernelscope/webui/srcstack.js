"use strict";
// window.SrcStack: where a SASS row comes from, as a stack of source frames, and which rows share each frame
// (docs/SASS_PROVENANCE.md). lineinfo_split/provenance.py is the agent-side twin; tests/test_provenance_parity.py runs
// this under node to pin the two equal. Chains come from inline_frames (deepest first, nvdisasm -gi). The SASS footer
// shows the group of the row's primary frame (its own attribution, not always the deepest). Pure: no DOM, no app.js globals.
(function () {
  const CAP = 400000;                 // index entries (row x distinct frame)
  const baseOf = (p) => String(p || "").split("/").pop();

  // ctx = {files(), libfiles(), data(), plain(), anchor(key)}. The rule, in order (the Python twin copies it):
  // 1. the owner is the one loaded file the frame's file names: a project file by its basename, a library header by
  // its whole label (cub/block/block_scan.cuh, library_sources.py), so two headers named mma_sm50.h stay two files;
  // none keeps the frame's own line as shown; several, or a basename colliding with a library file, is ambiguous and
  // shows nothing.
  // 2. a project frame of a file the producer stamps line_numbers_unknown (a #line makes its numbers unplaceable) is
  // placed by no line, in plain mode too: no src_line, no part, shown null. Otherwise a project frame without src_line
  // maps its split line through #line directives and line_map; the row anchor overrides.
  // 3. a frame with no part field (an older producer) takes the part its split line names, never a synthetic one;
  // part: null is the producer's answer and is kept.
  // 4. a part fixes src_line to its first original line.
  // 5. shown = src_line, else the frame's own line for a library header or plain mode, else null.
  // An imported artifact (docs/IMPORT_BINARY.md §6) matches the exact display path, and every frame is plain.
  function makeResolver(ctx) {
    const lineMaps = new WeakMap(), partMaps = new WeakMap(), linesMemo = new WeakMap();
    const collideMemo = new WeakMap();
    const imported = () => { const d = ctx.data(); return !!d && d.origin === "import"; };
    // The loaded files by their match key, built once per file list: a megakernel's ~300 distinct frames each split
    // the path of every one of hundreds of library headers.
    let byKey = null;     // {files, libs, imported, map: key -> [file]}
    function owners(file) {
      const files = ctx.files(), libs = ctx.libfiles(), imp = imported();
      if (!byKey || byKey.files !== files || byKey.libs !== libs || byKey.imported !== imp) {
        const whole = (p) => String(p || ""), map = new Map();
        const add = (key) => (f) => { const k = key(f.path), a = map.get(k); if (a) a.push(f); else map.set(k, [f]); };
        files.forEach(add(imp ? whole : baseOf));
        libs.forEach(add(whole));
        byKey = { files, libs, imported: imp, map };
      }
      return (byKey.map.get(file) || []).slice();
    }
    // A basename cannot tell a project file from a library file of the same name, so the producer links neither
    // (pipeline _collect_library_files).
    function collides(data, file) {
      let set = collideMemo.get(data);
      if (!set) {
        const project = new Set(ctx.files().map(f => baseOf(f.path)));
        const index = Array.isArray(data.library_files_index) ? data.library_files_index : [];
        set = new Set(index.filter(e => e && project.has(e.path)).map(e => e.path));
        collideMemo.set(data, set);
      }
      return set.has(file);
    }
    function linesOf(source) {
      if (source.orig_source == null) return [""];     // a listed header whose text is not here yet (app_load.js)
      let lines = linesMemo.get(source);
      if (!lines) { lines = (source.orig_source || "").split("\n"); linesMemo.set(source, lines); }
      return lines;
    }
    function lineMapOf(source) {
      let map = lineMaps.get(source);
      if (map) return map;
      map = new Map();
      let logical = 1;
      (source.split_source || "").split("\n").forEach((text, i) => {
        const directive = text.match(/^\s*#\s*(?:line\s+)?(\d+)(?:\s|$)/);
        if (directive) { logical = +directive[1]; return; }
        if (!map.has(logical)) map.set(logical, {split_line: i + 1,
          src_line: source.line_map ? source.line_map[i]
            : (source.split_source === source.orig_source ? i + 1 : null)});
        logical++;
      });
      lineMaps.set(source, map);
      return map;
    }
    function partMapOf(data) {
      let parts = partMaps.get(data);
      if (parts) return parts;
      const main = (ctx.files()[0] || {}).path;
      // Never a synthetic part: inline-SASS glue holds no user expression (serve/inline_sass_build.py refuse_synthetic_part_rows).
      parts = new Map();
      (data.parts || []).forEach((p, i) => { if (p != null && !p.synthetic) parts.set((p.file || main) + ":" + p.out_line, i); });
      partMaps.set(data, parts);
      return parts;
    }
    function resolve(frame) {
      const f = Object.assign({}, frame);
      const data = ctx.data() || {};
      const own = owners(f.file);
      f.source = own.length === 1 && !collides(data, f.file) ? own[0] : null;
      if (!f.source) {
        if (!own.length) f.shown = f.line; else f.ambiguous = true;
        return f;
      }
      const plain = !!ctx.plain() || imported();
      // the producer's stamp (pipeline_rows.mark_unplaceable): a #line made this file's line-table numbers unplaceable,
      // in the split and the original compile alike
      if (!f.source.library && f.source.line_numbers_unknown) {
        f.src_line = null; f.part = null; f.shown = null; f.text = "source mapping unavailable";
        return f;
      }
      if (f.src_line == null && !f.source.library && !plain) {
        Object.assign(f, lineMapOf(f.source).get(f.line) || {});
        const anchor = ctx.anchor(f.file + ":" + f.line);
        if (anchor != null) f.src_line = anchor;
      }
      // A null part is the producer's verdict and stays; only a frame with no part field looks one up.
      if (f.part === undefined && !plain) f.part = partMapOf(data).get(f.source.path + ":" + (f.split_line || f.line));
      if (f.part == null) f.part = null;
      if (f.part != null && data.parts && data.parts[f.part]) f.src_line = data.parts[f.part].start_line;
      f.shown = f.src_line ?? (f.source.library || plain ? f.line : null);
      f.text = f.shown == null ? "source mapping unavailable" : linesOf(f.source)[f.shown - 1] || "";
      return f;
    }
    resolve.linesOf = linesOf;
    return resolve;
  }

  // The first row of each "file:line" key that carries a src_line (app.js lineAttrSrc).
  function anchorsOf(rows) {
    const out = new Map();
    (rows || []).forEach(ins => {
      if (!ins || ins.label != null || ins.file == null || ins.line == null) return;
      const k = ins.file + ":" + ins.line;
      if (ins.src_line != null && !out.has(k)) out.set(k, ins.src_line);
    });
    return out;
  }

  // a row's raw inline chain, DEEPEST first: `inline_frames`, or the legacy
  // `inline` pairs [file, line] when that is missing or empty. A frame marked `glue` (an Inline SASS marker twin's
  // marker loop calling a binder's lambda, serve/inline_sass_build.py mark_glue_call_frames) is the rewriter's
  // code, not the user's, so it is no frame of the row's source.
  const isGlue = (f) => !!(f && f.glue);
  function chainOf(ins) {
    const fr = ins.inline_frames;
    if (fr && fr.length) return Array.isArray(fr) && fr.some(isGlue) ? fr.filter((f) => !isGlue(f)) : fr;
    return (ins.inline || []).map(([file, line]) => ({file, line}));
  }
  // a row's frames, DEEPEST first: its inline chain, else its own lineinfo
  function framesOf(ins, resolve) {
    const raw = chainOf(ins);
    if (raw.length) return raw.map(resolve);
    const own = primaryOf(ins, resolve);
    return own ? [own] : [];
  }
  // Usually the deepest frame; when that is a header and the pipeline attributed the row project-first, the calling line.
  function primaryOf(ins, resolve) {
    if (ins.file == null || ins.line == null) return null;
    return resolve({file: ins.file, line: ins.line, src_line: ins.src_line, part: ins.part});
  }
  // The rows as a build with library depth off has them (pipeline_rows.drop_library_frames), for an artifact built with
  // it on: a row keeps the frames in the files `keep(file)` passes (one is no chain), and a row whose own line is in
  // another file moves to the deepest frame it keeps, or with none has no file and no line. A row with nothing to drop
  // stays the same object, and with none to drop the same array comes back.
  function withoutLibraries(rows, keep) {
    let moved = false;
    const out = rows.map(ins => {
      if (!ins || ins.label != null) return ins;
      const raw = chainOf(ins), kept = raw.filter(f => keep(f.file));
      const own = ins.file == null || keep(ins.file), deep = ins.deep_file == null || keep(ins.deep_file);
      if (own && deep && kept.length === raw.length) return ins;
      moved = true;
      const r = Object.assign({}, ins);
      delete r.inline;
      if (kept.length > 1) r.inline_frames = kept; else delete r.inline_frames;
      if (!deep) { delete r.deep_file; delete r.deep_line; }
      const f = own ? null : kept.find(f => f.line != null);
      if (f) {
        for (const k of ["file", "line", "src_line", "part", "split_line"]) {
          if (f[k] != null) r[k] = f[k]; else delete r[k];
        }
      } else if (!own) {
        r.file = r.line = null;
        delete r.src_line; delete r.split_line;
      }
      return r;
    });
    return moved ? out : rows;
  }

  // files[0] as app.js deriveFiles makes it; a part without file belongs to it.
  function mainOf(data) {
    return data.files && data.files.length ? (data.files[0] || {}).path
      : (data.kernel || "source") + ".cu";
  }
  // Span twins (two parts over one identical span) are one sub-expression: every part maps to the smallest id of its span.
  const canonMemo = new WeakMap();
  function canonParts(data) {
    if (!data) return new Map();
    let m = canonMemo.get(data);
    if (m) return m;
    m = new Map();
    const first = new Map(), main = mainOf(data);
    (data.parts || []).forEach((p, i) => {
      if (!p || !(p.end_off > p.start_off)) { m.set(i, i); return; }
      const k = (p.file || main) + "\u0000" + p.start_off + ":" + p.end_off;
      if (!first.has(k)) first.set(k, i);
      m.set(i, first.get(k));
    });
    canonMemo.set(data, m);
    return m;
  }
  // mode "part" groups by sub-expression, else by line; mode "line" always by line.
  // p:<part>
  // l:<path>:<line> (an original line)
  // r:<file>:<line> (the SASS-reported location, unmapped)
  function keyOf(f, mode, canon) {
    if (mode !== "line" && f.part != null) return "p:" + (canon && canon.has(f.part) ? canon.get(f.part) : f.part);
    if (f.source && f.shown != null) return "l:" + f.source.path + ":" + f.shown;
    return "r:" + f.file + ":" + f.line;
  }

  // A primary whose key no chain frame has joins as the deepest entry, so a row always belongs to its own group.
  function build(rows, frames, opts) {
    const o = opts || {};
    const mode = o.mode === "line" ? "line" : "part";
    const canon = canonParts(o.data);
    const stacks = new Map();            // i -> [{f, key}] outermost first
    const primaries = new Map();         // i -> the key of its own attribution
    const groups = new Map();            // key -> [i ascending]
    let entries = 0, truncated = false;
    for (let i = 0; i < rows.length; i++) {
      const ins = rows[i];
      if (!ins || ins.label != null) continue;
      const fr = frames(ins);            // deepest first
      const st = [], seen = new Set();
      for (let d = fr.length - 1; d >= 0; d--) {
        const key = keyOf(fr[d], mode, canon);
        st.push({f: fr[d], key});
        seen.add(key);
      }
      const pf = o.primary ? o.primary(ins) : null;
      const pk = pf ? keyOf(pf, mode, canon) : (st.length ? st[st.length - 1].key : null);
      if (pk != null && !seen.has(pk)) { st.push({f: pf, key: pk}); seen.add(pk); }
      if (entries + seen.size > CAP) { truncated = true; break; }
      entries += seen.size;
      stacks.set(i, st);
      if (pk != null) primaries.set(i, pk);
      seen.forEach(key => {
        const g = groups.get(key);
        if (g) g.push(i); else groups.set(key, [i]);
      });
    }
    function rank(i, key) {
      const g = groups.get(key);
      if (!g) return 0;
      let lo = 0, hi = g.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (g[mid] === i) return mid + 1;
        if (g[mid] < i) lo = mid + 1; else hi = mid - 1;
      }
      return 0;
    }
    function stack(i) {
      const st = stacks.get(i);
      if (!st) return [];
      return st.map((e, depth) => ({f: e.f, key: e.key, depth,
        rank: rank(i, e.key), of: (groups.get(e.key) || []).length}));
    }
    const primaryKey = (i) => primaries.has(i) ? primaries.get(i) : null;
    const ownMemo = new Map();
    function own(key) {
      if (ownMemo.has(key)) return ownMemo.get(key);
      let n = 0;
      (groups.get(key) || []).forEach(i => { if (primaries.get(i) === key) n++; });
      ownMemo.set(key, n);
      return n;
    }
    function step(i, key, dir) {
      const g = groups.get(key), r = rank(i, key);
      if (!g || !r) return null;
      const j = r - 1 + (dir < 0 ? -1 : 1);
      return j >= 0 && j < g.length ? g[j] : null;
    }
    return { mode, stack, group: (key) => groups.get(key) || [], primaryKey, own,
             step, rank, depth: (i) => (stacks.get(i) || []).length,
             keys: () => groups.keys(), truncated, entries };
  }

  const API = { makeResolver, chainOf, framesOf, primaryOf, withoutLibraries, anchorsOf, canonParts, keyOf, build,
                CAP };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof window !== "undefined") window.SrcStack = API;
})();
