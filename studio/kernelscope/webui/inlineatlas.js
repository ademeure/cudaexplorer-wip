"use strict";
// window.InlineAtlas: the ISA atlas in the CUDA pane for inline SASS (docs/SASS_VIEWER.md "The ISA atlas pane",
// docs/INLINE_SASS.md §18): a hover card per opcode, quiet Hint markers (src.atlasHints) on lines not read exactly
// (never "error": the build's refusals stay the authority), quick fixes (Ctrl+.), and a click or Alt+I opens the line
// in the atlas pane. Every answer comes from AtlasPane.resolve; with no ISA viewer nothing here shows. The pure half
// loads in node (tests/js_atlas_logic.mjs).
(function () {
  // Comments and literals blanked to spaces (same length and newlines): `__sass__` or a brace in a comment is not code.
  function codeMask(src) {
    const out = String(src || "").split("");
    const n = out.length;
    let i = 0;
    const blank = (a, b) => { for (let k = a; k < b; k++) if (out[k] !== "\n") out[k] = " "; };
    while (i < n) {
      const c = src[i], d = src[i + 1];
      let e = -1;
      if (c === "/" && d === "/") { e = src.indexOf("\n", i); if (e < 0) e = n; }
      else if (c === "/" && d === "*") { e = src.indexOf("*/", i + 2); e = e < 0 ? n : e + 2; }
      else if (c === '"' || c === "'") {
        e = i + 1;
        while (e < n && src[e] !== c && src[e] !== "\n") e += src[e] === "\\" ? 2 : 1;
        e = Math.min(n, e + 1);
      }
      if (e < 0) { i++; continue; }
      blank(i, e); i = e;
    }
    return out.join("");
  }

  // One body line's instruction, or null (blank, comment, label alone, span alone, directive). 0-based columns:
  // {start, end, text, guard, head, headStart, headEnd, mnemonic}
  const HEAD_RE = /^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*/;
  function lineInstr(line, masked) {
    line = String(line == null ? "" : line);
    const code = masked == null ? codeMask(line) : masked;
    let s = 0, e = code.length;
    while (e > s && /\s/.test(code[e - 1])) e--;
    while (s < e && /\s/.test(code[s])) s++;
    if (s >= e) return null;
    let body = code.slice(s, e);
    if (body[0] === ".") return null;                              // a directive
    const lab = /^[A-Za-z_.$][\w.$]*:(?!:)\s*/.exec(body);         // `skip:` (then maybe a row)
    if (lab) { s += lab[0].length; body = code.slice(s, e); if (!body.trim()) return null; }
    const span = /^\{[^{}]*\}\s*/.exec(body);                      // a leading control span
    if (span) { s += span[0].length; body = code.slice(s, e); if (!body.trim()) return null; }
    // the tail: `;` and/or a trailing span, which the atlas reads through
    let end = e;
    const tail = /\s*(?:\{[^{}]*\})?\s*;?\s*$/.exec(body);
    if (tail) end = s + tail.index;
    while (end > s && /\s/.test(code[end - 1])) end--;
    if (end <= s) return null;
    let instr = line.slice(s, end);
    // A comment inside the instruction is not part of it (`FA/**/DD` is FADD, as syntax.strip_comments reads it); raw[j]
    // maps kept characters back to line columns so the quick fix's splice stays the line's.
    const raw = [];
    let t = "";
    for (let k = s; k < end; k++) {
      if (line.startsWith("/*", k)) { const c = line.indexOf("*/", k + 2); k = c < 0 ? end : c + 1; continue; }
      if (line.startsWith("//", k)) break;
      raw.push(k); t += line[k];
    }
    const lead = t.length - t.replace(/^\s+/, "").length;
    instr = t.trim();
    const col = (j) => raw[lead + j];
    let guard = "", gl = 0;
    const g = /^@!?\S+\s+/.exec(instr);
    if (g) { guard = g[0].trim(); gl = g[0].length; }
    const h = HEAD_RE.exec(instr.slice(gl));
    if (!h) return null;
    const hs = col(gl), he = col(gl + h[0].length - 1) + 1;
    return { start: s, end, text: instr, guard, head: h[0], headStart: hs, headEnd: he,
             mnemonic: h[0].split(".")[0] };
  }

  // Every instruction line of every __sass__ block body, 1-based; an `else { ... }` after it is C++ and stays out. A row
  // under a preprocessor conditional is `governed`: the build may drop it.
  function sassLines(src) {
    src = String(src || "");
    const code = codeMask(src);
    const starts = [0];
    for (let i = 0; i < src.length; i++) if (src[i] === "\n") starts.push(i + 1);
    const lineOf = (off) => {
      let lo = 0, hi = starts.length - 1;
      while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= off) lo = mid; else hi = mid - 1; }
      return lo + 1;
    };
    const out = [];
    let i = 0, block = 0;
    for (;;) {
      const at = code.indexOf("__sass__", i);
      if (at < 0) break;
      i = at + 8;
      if (/[A-Za-z0-9_]/.test(code[at - 1] || "") || /[A-Za-z0-9_]/.test(code[at + 8] || "")) continue;
      const op = code.indexOf("(", i);
      if (op < 0 || code.slice(i, op).trim()) continue;
      let depth = 0, k = op;
      for (; k < code.length; k++) {
        if (code[k] === "(") depth++;
        else if (code[k] === ")" && --depth === 0) break;
      }
      if (depth !== 0) continue;
      const ob = code.indexOf("{", k);
      if (ob < 0 || code.slice(k + 1, ob).trim()) continue;
      let d2 = 0, ce = ob;
      for (; ce < code.length; ce++) {
        if (code[ce] === "{") d2++;
        else if (code[ce] === "}" && --d2 === 0) break;
      }
      if (d2 !== 0) continue;
      const l0 = lineOf(ob), l1 = lineOf(ce);
      let open = 0;                                                // #if levels around the line
      for (let ln = l0 + 1; ln < l1; ln++) {
        const a = starts[ln - 1], b = ln < starts.length ? starts[ln] - 1 : src.length;
        const d = /^\s*#\s*(if|ifdef|ifndef|endif)\b/.exec(code.slice(a, b));
        if (d) open += d[1] === "endif" ? -1 : 1;
        const ins = lineInstr(src.slice(a, b), code.slice(a, b));
        if (ins) out.push(Object.assign({ line: ln, block }, open > 0 && { governed: true }, ins));
      }
      block++;
      i = ce + 1;
    }
    return out;
  }

  // Indentation, label, spans, `;` and a trailing comment stay. null when the line holds no instruction.
  function spliceLine(oldLine, instr) {
    const e = lineInstr(oldLine);
    const t = String(instr == null ? "" : instr).trim().replace(/\s*;\s*$/, "");
    if (!e || !t || /[\r\n]/.test(t)) return null;
    return oldLine.slice(0, e.start) + t + oldLine.slice(e.end);
  }

  const TIER_WORD = { exact: "exact", reordered: "reordered", close: "close", guess: "guess",
                      op: "op only", none: "not on this SM" };
  // A tier this page does not know is named as it is and never taken for exact.
  const tierWord = (c) => TIER_WORD[c] || String(c == null ? "?" : c).slice(0, 24);
  const mdEsc = (s) => String(s == null ? "" : s).replace(/[\\`*_{}[\]()#+\-.!|<>]/g, "\\$&");
  const code = (s) => "`" + String(s == null ? "" : s).replace(/`/g, "'") + "`";
  function formLabel(vk) {
    const m = String(vk || "").match(/_([0-9A-Fa-f]{3,4})$/);
    return m ? "0x" + m[1].replace(/^0+(?=.)/, "").toLowerCase() : String(vk || "");
  }
  // What differs, minus where the reading came from: a head no compiled code prints says only that it is untested,
  // and a loose operand keeps the usual spelling without naming the corpus sample.
  function differText(d) {
    if (!d || typeof d.text !== "string") return "";
    if (d.kind === "hypothesis") {
      const m = d.text.match(/^no corpus row prints ([^\s;]+)( with this form)?/);
      return m ? m[1] + " is untested: no compiled code uses it" + (m[2] ? " in this form" : "") : d.text;
    }
    return d.text.replace(/; the form's corpus sample prints (.+) there$/, "; usually $1");
  }
  function differs(res, n) {
    return (Array.isArray(res && res.differs) ? res.differs : [])
      .map(differText).filter(Boolean).slice(0, n || 1);
  }
  // With register widths, so a binder's width shows; optional operands stay out.
  function operandsLine(t) {
    const ops = (Array.isArray(t && t.operands) ? t.operands : []).filter(o => o && !o.cond).slice(0, 8);
    if (!ops.length) return "";
    const one = (o) => {
      let n = 0;
      if (o.kind === "R" || o.kind === "UR")
        for (const e of Array.isArray(o.regs) ? o.regs : []) if (e && e.kind === o.kind) n = Math.max(n, +e.w || 0, +e.r || 0);
      const what = o.kind === "R" || o.kind === "UR" ? o.kind + (n > 1 ? " " + 32 * n + "-bit" : "")
        : String(o.kind_label || o.kind || "?");
      return String(o.slot || "?") + " (" + what + ")";
    };
    const w = ops.filter(o => o.dir === "w" || o.dir === "rw"), r = ops.filter(o => o.dir !== "w");
    return [w.length ? "writes " + w.map(one).join(", ") : "", r.length ? "reads " + r.map(one).join(", ") : ""]
      .filter(Boolean).join(" · ");
  }
  // Minus the obvious ("binders read as registers").
  function infoLines(res, n) {
    return (Array.isArray(res && res.info) ? res.info : [])
      .filter(x => x && typeof x.text === "string" && x.kind !== "binder").map(x => x.text).slice(0, n || 2);
  }
  // the head fix a line offers: only when the head alone changes
  function fixFor(res, written) {
    if (!res || res.ok !== true || !res.target || typeof res.target.head !== "string") return null;
    if (res.confidence !== "reordered" && res.confidence !== "close") return null;
    const head = res.target.head;
    if (!/^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*$/.test(head) || head === written) return null;
    return { head };
  }
  // The tier rides as the marker's source (Monaco prints it after the message, muted).
  function hintFor(res) {
    if (!res || res.ok !== true || typeof res.confidence !== "string" || !res.confidence
        || res.confidence === "exact") return null;
    const d = differs(res, 2);
    return { message: d.length ? d.join("; ") : "the ISA Atlas reads this line as " + tierWord(res.confidence),
             source: "ISA Atlas: " + tierWord(res.confidence) };
  }
  // cmds builds the command links; quiet leaves "what differs" to the hint marker shown right above the card.
  function hoverMarkdown(res, opts) {
    opts = opts || {};
    if (res === "loading") return "**ISA Atlas** · loading " + mdEsc(opts.arch || "") + /* not a wait: a tooltip, native option or abbreviated value. */ "…";
    if (!res) return null;
    if (res.ok !== true) return "**ISA Atlas** · " + mdEsc(res.error || "cannot read this line");
    const t = res.target, tier = tierWord(res.confidence);
    const lines = [];
    const head = t && t.head ? t.head : (opts.head || "");
    lines.push("**" + code(head || "?") + "** · " + mdEsc(tier) + " · " + mdEsc(res.arch || opts.arch || ""));
    if (res.confidence !== "exact" && !opts.quiet) differs(res, 3).forEach(d => lines.push(mdEsc(d)));
    if (t) {
      if (t.form) lines.push(mdEsc("form " + formLabel(t.form)
        + (opts.inline && t.form_from !== "bytes" ? " · may change once built" : "")));
      const ol = operandsLine(t);
      if (ol) lines.push(mdEsc(ol));
    }
    infoLines(res, 2).forEach(x => lines.push("_" + mdEsc(x) + "_"));
    const alts = (Array.isArray(res.alternatives) ? res.alternatives : [])
      .map(a => a && a.head).filter(h => typeof h === "string").slice(0, 3);
    if (alts.length && res.confidence !== "exact" && res.confidence !== "reordered")
      lines.push("also " + alts.map(code).join(" · "));
    const links = [];
    const fix = fixFor(res, opts.head);
    if (fix && opts.cmds && opts.cmds.fix) links.push("[Use " + mdEsc(fix.head) + "](" + opts.cmds.fix(fix.head) + ") (Ctrl+.)");
    if (res.confidence !== "none" && opts.cmds && opts.cmds.open) links.push("[Open in ISA Atlas](" + opts.cmds.open() + ") (Alt+I)");
    if (links.length) lines.push(links.join(" · "));
    return lines.join("  \n");
  }
  const commandUri = (id, args) => "command:" + id + "?" + encodeURIComponent(JSON.stringify([args]));

  const PURE = { codeMask, lineInstr, sassLines, spliceLine, fixFor, hintFor,
                 hoverMarkdown, commandUri, formLabel, operandsLine, differText };
  if (typeof document === "undefined" || typeof window === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = PURE;
    return;
  }

  // ================================================================= DOM half
  const get = (id) => (window.KSettings ? KSettings.get(id) : undefined);
  const HINT_OWNER = "isa-atlas";
  const HINT_MAX = 32;             // lines resolved per pass
  const HINT_MS = 400;             // after the last edit
  const HOVER_WAIT_MS = 1500;      // then the card says "loading"
  const STANDIN_MS = 300;          // a late reading by bytes: the text's stands in
  let editor = null, MO = null;
  const cache = { model: null, ver: -1, lines: [] };
  function linesOf(model) {
    if (!model) return [];
    const ver = model.getVersionId();
    if (cache.model !== model || cache.ver !== ver) {
      cache.model = model; cache.ver = ver; cache.lines = sassLines(model.getValue());
    }
    return cache.lines;
  }
  const entryAt = (model, line) => linesOf(model).find(e => e.line === line) || null;
  const arch = () => (window.AppLive && AppLive.arch ? AppLive.arch() : null);
  const atlasOn = () => !!(window.AtlasPane && AtlasPane.available() && !AtlasPane.resolveGone());

  // The built row's word, when certain: the text on screen is exactly what was built (app.js's register-map
  // conditions), exactly one emitted row came from this line, and one listing row prints its text. Then bytes decide the form.
  let INLINE = null;               // {file, patch_id, payload} | null
  document.addEventListener("kscope:inline-sass", (e) => {
    const d = (e && e.detail) || {};
    const pl = d.payload;
    INLINE = d.ok === true && pl && typeof pl === "object"
      ? { file: d.file || "", payload: pl,
          patch_id: pl.active_patch != null ? pl.active_patch : (pl.patch_id == null ? null : pl.patch_id) }
      : null;
  });
  // app.js's INLINE_SASS (the live reply, or after a reload the active patch's record), else the reply this file heard.
  function built() {
    /* global INLINE_SASS: app.js */
    const a = typeof INLINE_SASS !== "undefined" ? INLINE_SASS : null;
    if (a && a.payload && typeof a.payload === "object" && Array.isArray(a.payload.instances))
      return { file: a.file || "", patch_id: a.patch_id == null ? null : a.patch_id, payload: a.payload };
    return INLINE;
  }
  // Not the compile before it and not a history peek at another patch (sassmarks.js reads the same state).
  function patchOnScreen(B) {
    /* global ACTIVE_SASS_TARGET, SASS_BINARY_VIEW, PATCH_PEEK, prePatchOnScreen: app.js */
    try {
      if (B.patch_id == null) return false;
      if (typeof PATCH_PEEK !== "undefined" && PATCH_PEEK) return Number(PATCH_PEEK.patch_id) === Number(B.patch_id);
      if (typeof prePatchOnScreen === "function" && prePatchOnScreen()) return false;
      if (typeof SASS_BINARY_VIEW !== "undefined" && SASS_BINARY_VIEW !== "active") return false;
      return typeof ACTIVE_SASS_TARGET === "undefined" || ACTIVE_SASS_TARGET === B.patch_id;
    } catch (err) { return false; }
  }
  const normRow = (s) => String(s == null ? "" : s).replace(/\.reuse\b/g, "").replace(/\s*;\s*$/, "")
    .replace(/\s+/g, " ").replace(/\s*,\s*/g, ", ").trim();
  function builtIc(e) {
    try {
      const B = built();
      if (!B || (window.LiveEdit && LiveEdit.isDirty && LiveEdit.isDirty())) return null;
      /* global loadedFile, ACTIVE_SASS_TARGET, inlineSassPaintable, sassInsns: app.js */
      if (typeof loadedFile !== "undefined" && String(B.file) !== String(loadedFile || "")) return null;
      if (!patchOnScreen(B)) return null;
      if (typeof inlineSassPaintable !== "function" || !inlineSassPaintable()) return null;
      const rows = [];
      // The LDGSTS guard's rows carry their LDGSTS's line (docs/INLINE_SASS.md §21).
      (B.payload.instances || []).forEach(inst => (inst.rows || []).forEach(r => {
        if (r && r.source_line === e.line && r.note !== "ldgsts guard") rows.push(r);
      }));
      if (rows.length !== 1 || typeof rows[0].sass !== "string") return null;
      const want = normRow(rows[0].sass);
      const insns = typeof sassInsns !== "undefined" ? sassInsns : [];              // app.js
      const hits = insns.filter(ins => ins && ins.ic && normRow(ins.sass) === want);
      return hits.length === 1 ? hits[0].ic : null;
    } catch (err) { return null; }
  }
  // The body line a listing row was built from, by the build's payload, while that build's patch is on screen. A text
  // printed more often than emitted is decided by the row's own line; an edit of the row alone is replaced by the next build.
  function blockLineOf(ins) {
    try {
      const B = built();
      if (!B || !ins || typeof ins.sass !== "string") return null;
      if (typeof loadedFile !== "undefined" && String(B.file) !== String(loadedFile || "")) return null;
      if (!patchOnScreen(B)) return null;
      const want = normRow(ins.sass);
      const lines = new Set();
      let emitted = 0;
      (B.payload.instances || []).forEach(inst => (inst.rows || []).forEach(r => {
        if (!r || typeof r.sass !== "string" || !Number.isInteger(r.source_line) || r.source_line < 1 ||
            r.note === "ldgsts guard" || normRow(r.sass) !== want) return;
        lines.add(r.source_line); emitted++;
      }));
      if (!lines.size) return null;
      const insns = typeof sassInsns !== "undefined" ? sassInsns : [];              // app.js
      const listed = insns.filter(x => x && typeof x.sass === "string" && normRow(x.sass) === want).length;
      if (lines.size === 1 && listed <= emitted) return [...lines][0];
      return ins.line != null && lines.has(ins.line) ? ins.line : null;
    } catch (err) { return null; }
  }
  // app.js inlineSassPaintable: the build marked exactly one file and it is shown. label: its name.
  function blockFile() {
    /* global DATA: app.js */
    const files = typeof DATA !== "undefined" && DATA && DATA.inline_sass && DATA.inline_sass.files;
    const labels = files && typeof files === "object" ? Object.keys(files) : [];
    return { shown: typeof inlineSassPaintable === "function" && !!inlineSassPaintable(),
             label: labels.length === 1 ? String(labels[0]) : null };
  }
  // The model the pane opened in, on screen or not; asked on every edit (undo, redo, typing).
  function lineHolds(origin) {
    if (!editor || !origin || origin.kind !== "line") return true;
    const m = origin.key != null && window.SrcView && SrcView.modelOf ? SrcView.modelOf(origin.key) : editor.getModel();
    return !!m && origin.line >= 1 && origin.line <= m.getLineCount() && m.getLineContent(origin.line) === origin.expect;
  }
  function registerContext(model, e) {
    const source = model.getValue();
    const at = model.getOffsetAt({lineNumber:e.line, column:e.start + 1});
    const ctx = window.SrcIde && SrcIde.sassContextAt(source, at);
    const widths = {_32:1, _64:2, _128:4, _2x32:2, _4x32:4, _2x128:8};
    const head = ctx && ctx.binders || '';
    const rows = sassLines(source).filter(x => x.block === e.block);
    const lines = new Set(rows.map(x => x.line));
    const bindings = (ctx ? SrcIde.binderNames(head) : [])
      .map(b => ({name:b.name, width:widths[b.suffix] ?? builtWidth(b.name, lines)}));
    const used = rows.flatMap(x =>
      x.text.match(new RegExp(VregNames.TOKEN_START + "(?:(?:" + VregNames.VIRTUAL_ALT + ")\\d+|[!$](?:\\$)?[A-Za-z_]\\w*)(?:\\.(?:lo|hi|[xyzw0-7])(?!\\w))?", "g")) || []);
    // force relaxes the width rule (docs/INLINE_SASS.md §20), the block's own or the build's setting
    let buildForce = false;
    try { buildForce = !!(window.KSettings && KSettings.get && KSettings.get("edit.inlineSassForce")); } catch (err) { buildForce = false; }
    return {used:[...new Set(used)], bindings, force: buildForce || /(?:^|,)\s*force\s*(?=,|$)/.test(head)};
  }
  // A binder without a width suffix takes its variable's: the registers the last build of this file gave it in this
  // block (an instance whose rows sit on the block's lines), when every instance agrees (a template's may not), else
  // null and the build judges it.
  function builtWidth(name, lines) {
    try {
      const B = built();
      /* global loadedFile: app.js */
      if (!B || (typeof loadedFile !== "undefined" && String(B.file) !== String(loadedFile || ""))) return null;
      const seen = new Set();
      (B.payload.instances || []).forEach(inst => {
        if (!inst || !(inst.rows || []).some(r => r && lines.has(r.source_line))) return;
        const b = inst.binders && inst.binders["$" + name];
        if (b && Array.isArray(b.regs) && b.regs.length) seen.add(b.regs.length);
      });
      return seen.size === 1 ? [...seen][0] : null;
    } catch (err) { return null; }
  }
  function contextOf(origin) {
    const model = window.SrcView && SrcView.modelOf(origin.key);
    const entry = model && sassLines(model.getValue()).find(e => e.line === origin.line);
    return entry ? registerContext(model, entry) : null;
  }
  function lineRequest(model, e) {
    const key = window.SrcView && SrcView.currentKey ? SrcView.currentKey() : null;
    // A project with several files names the file in the pane's header.
    /* global FILES, activeFile: app.js */
    const many = typeof FILES !== "undefined" && Array.isArray(FILES) && FILES.length > 1;
    const file = many && typeof activeFile !== "undefined" && activeFile ? String(activeFile) : null;
    return {
      arch: arch(), text: e.text, context: "inline", ic: builtIc(e),
      inline: registerContext(model, e),
      origin: { kind: "line", key, line: e.line, expect: model.getLineContent(e.line), file },
    };
  }

  // ------------------------------------------------------------ open, replace
  function cursorLine() {
    if (!editor) return null;
    const m = editor.getModel(), p = editor.getPosition();
    return m && p ? entryAt(m, p.lineNumber) : null;
  }
  // `key`: the model the hover card was made for (the Editor pane shows the same models); else the source editor's.
  const modelFor = (key) => (key != null && window.SrcView && SrcView.modelOf ? SrcView.modelOf(key) : editor.getModel());
  function openLine(line, how, key) {
    if (!editor || !window.AtlasPane) return false;
    const m = modelFor(key);
    const e = m ? entryAt(m, line) : null;
    if (!e) return false;
    // The line moved since the build and this is another one.
    if (how && how.mnemonic && e.mnemonic.toUpperCase() !== String(how.mnemonic).toUpperCase()) return false;
    if (how && how.click) return AtlasPane.isVisible && AtlasPane.isVisible() && AtlasPane.clickOpen
      ? AtlasPane.clickOpen(lineRequest(m, e)) : false;
    return how && how.follow ? AtlasPane.follow(lineRequest(m, e)) : AtlasPane.open(lineRequest(m, e), how);
  }
  // A plain click anywhere on an inline instruction's line updates an open Atlas. Selection drags stay selections.
  function clickedInstr(ev) {
    const t = ev && ev.target, me = ev && ev.event;
    if (!editor || !MO || !t || !me || !me.leftButton) return null;
    if (me.ctrlKey || me.metaKey || me.altKey || me.shiftKey || (me.detail || 1) > 1) return null;
    if (![MO.editor.MouseTargetType.CONTENT_TEXT, MO.editor.MouseTargetType.CONTENT_EMPTY,
          MO.editor.MouseTargetType.GUTTER_LINE_NUMBERS, MO.editor.MouseTargetType.GUTTER_GLYPH_MARGIN,
          MO.editor.MouseTargetType.GUTTER_LINE_DECORATIONS].includes(t.type) || !t.position) return null;
    const sel = editor.getSelection();
    if (sel && !sel.isEmpty()) return null;
    const m = editor.getModel(), e = m ? entryAt(m, t.position.lineNumber) : null;
    return e;
  }
  function openAtCursor() {
    const e = cursorLine();
    return e ? openLine(e.line) : false;
  }
  // The line's own indentation, span, `;` and comment kept.
  function replaceLine(origin, instr) {
    if (!origin || origin.kind !== "line" || !window.SrcView || !SrcView.replaceSassLine)
      return { ok: false, reason: "This line is not in the source editor." };
    const text = spliceLine(origin.expect, instr);
    if (text == null) return { ok: false, reason: "The line no longer holds one SASS instruction; reopen it." };
    const r = SrcView.replaceSassLine({ key: origin.key, line: origin.line, expect: origin.expect, text });
    if (r && r.ok) scheduleHints();
    return r;
  }
  // One edit, one undo, only on the text the card was made for (ver).
  function fixHead(line, head, written, ver, key) {
    if (!editor) return false;
    const m = modelFor(key);
    if (!m) return false;
    const e = entryAt(m, line);
    if (!e || (written && e.head !== written)) return false;
    const range = new MO.Range(line, e.headStart + 1, line, e.headEnd + 1);
    // No version: the older command form, still only the press on this card.
    const when = ver != null ? { version: ver } : { now: true };
    if (!SrcView.writeIf(m.__lisKey, when, head, { range, source: "isa-atlas-fix" }).ok) return false;
    scheduleHints();
    return true;
  }

  // ------------------------------------------------------------ hover card
  function commandsFor(line, written, ver, key) {
    return {
      open: () => commandUri("kscope.atlas.openLine", { line, key }),
      fix: (head) => commandUri("kscope.atlas.fixHead", { line, head, written, ver, key }),
    };
  }
  function provideHover(model, pos) {
    // ui.inlineSassTips: the Tooltips box's "Inline SASS tooltips" switch
    if (get("src.hoverHelp") === false || get("ui.inlineSassTips") === false || !atlasOn() || !arch()) return null;
    const e = entryAt(model, pos.lineNumber);
    if (!e || pos.column - 1 < e.headStart || pos.column - 1 > e.headEnd) return null;
    const a = arch(), ic = builtIc(e);
    const range = new MO.Range(e.line, e.headStart + 1, e.line, e.headEnd + 1);
    const card = (res) => {
      // Monaco shows the hint right above the card: say what differs once.
      const quiet = MO.editor.getModelMarkers({ owner: HINT_OWNER, resource: model.uri })
        .some(mk => mk.startLineNumber === e.line);
      const value = hoverMarkdown(res, { arch: a, head: e.head, inline: true, quiet,
                                         cmds: commandsFor(e.line, e.head, model.getVersionId(), model.__lisKey) });
      return value ? { range, contents: [{ value, isTrusted: { enabledCommands: ["kscope.atlas.openLine", "kscope.atlas.fixHead"] } }] } : null;
    };
    const p = AtlasPane.resolve(a, e.text, "inline", ic);
    // A cold viewer answers bytes last (its word router starts seconds later): past STANDIN_MS the text reading stands in,
    // past HOVER_WAIT_MS with neither the card says loading. No answer is not kept: the next hover asks again.
    const byText = ic ? AtlasPane.peek(a, e.text, "inline", null) : null;
    const timers = [];
    const after = (ms, v) => new Promise(r => { timers.push(setTimeout(() => r(v), ms)); });
    const never = new Promise(() => {});
    const read = (t) => t && t.ok === true;
    const bytes = byText ? p.then(r => (r == null ? byText.then(t => (read(t) ? t : null)) : r)) : p;
    const standIn = byText ? after(STANDIN_MS, null).then(() => byText).then(t => (read(t) ? t : never)) : never;
    return Promise.race([bytes, standIn, after(HOVER_WAIT_MS, "loading")])
      .then(r => { timers.forEach(clearTimeout); return card(r); });
  }

  // ------------------------------------------------------------ hints
  let hintTimer = null;
  const HINTS = Panes.latest(), WARM = Panes.latest();   // the latest hints pass and prewarm pass win
  const lastHints = [];            // test hook: [{line, message}]
  function scheduleHints() {
    if (hintTimer) clearTimeout(hintTimer);
    hintTimer = setTimeout(() => { hintTimer = null; runHints(); }, HINT_MS);
  }
  function clearHints(model) {
    lastHints.length = 0;
    if (MO && model) MO.editor.setModelMarkers(model, HINT_OWNER, []);
  }
  async function runHints() {
    const ask = HINTS.begin();
    const model = editor && editor.getModel();
    if (!model) return;
    // a hint says what it says only on hover, so the Inline SASS tooltips switch (ui.inlineSassTips) takes it too
    if (get("src.atlasHints") === false || get("ui.inlineSassTips") === false || !atlasOn() || !arch()) {
      clearHints(model);
      return;
    }
    // no hint on a governed row: another branch's may be written for another arch
    const a = arch(), lines = linesOf(model).filter(e => !e.governed).slice(0, HINT_MAX), marks = [], rows = [];
    const ver = model.getVersionId();
    for (const e of lines) {
      // One in flight; most are cached.
      const res = await AtlasPane.resolve(a, e.text, "inline", builtIc(e));
      // An edit meanwhile moved the lines: marks from these would land on the wrong rows.
      if (!ask.live() || !editor || editor.getModel() !== model || model.getVersionId() !== ver) return;
      const h = hintFor(res);
      if (!h) continue;
      marks.push({ severity: MO.MarkerSeverity.Hint, message: h.message, source: h.source,
                   startLineNumber: e.line, startColumn: e.headStart + 1,
                   endLineNumber: e.line, endColumn: e.headEnd + 1 });
      rows.push({ line: e.line, message: h.message, tier: res.confidence });
    }
    if (!ask.live()) return;
    lastHints.length = 0; lastHints.push(...rows);
    MO.editor.setModelMarkers(model, HINT_OWNER, marks);
  }

  // The first hover waited on the viewer's cold start (2.5-4 s inputs, 5 s+ for the word router). At idle after a
  // listing renders, ask for each __sass__ line's reading by text, one at a time, so later hovers are quick. Warming the
  // router at the same time was measured slower on the GIL-bound viewer.
  const warmLog = [];              // test hook: the lines each prewarm asked for
  let warmQueued = false;
  let warmAsk = null;              // the prewarm's one request to the viewer, any pass's, while it waits
  // Before the editor is up: the shown file's text, by its path in the page's lists, never another file.
  function pageFileText() {
    /* global FILES, LIBFILES, EXTRAFILES, activeFile: app.js */
    try {
      const want = typeof activeFile !== "undefined" ? activeFile : null;
      if (want == null) return null;
      const lists = [typeof FILES !== "undefined" ? FILES : null,
                     typeof LIBFILES !== "undefined" ? LIBFILES : null,
                     typeof EXTRAFILES !== "undefined" ? EXTRAFILES : null];
      for (const list of lists) {
        const fd = Array.isArray(list) ? list.find(f => f && f.path === want) : null;
        if (fd) return typeof fd.orig_source === "string" ? fd.orig_source : null;
      }
    } catch (err) { /* app.js's lists are not there yet */ }
    return null;
  }
  // One leading BOM is not text: the serve keeps it, Monaco drops it, and the same file must read the same.
  const noBom = (t) => (typeof t === "string" && t.charCodeAt(0) === 0xFEFF ? t.slice(1) : t);
  let fileRows = { t: null, rows: null };        // keyed by the text as the page holds it
  function shownRows() {
    const m = editor && editor.getModel();
    if (m) return linesOf(m);
    const t = pageFileText();
    if (t == null) return null;
    if (t !== fileRows.t) fileRows = { t, rows: sassLines(noBom(t)) };   // the same string: at once
    return fileRows.rows;
  }
  // Kept while the same list: a step with nothing changed builds nothing.
  let rowSet = { rows: null, set: null };
  function rowTexts(rows) {
    if (rows !== rowSet.rows) rowSet = { rows, set: new Set(rows.map(x => x.text)) };
    return rowSet.set;
  }
  // Every call is a switch: the running pass stops at its next step; the next one waits for its in-flight question,
  // reads the new source and skips what is asked already.
  function schedulePrewarm() {
    WARM.cancel();
    if (warmQueued) return;
    warmQueued = true;
    const run = () => { warmQueued = false; prewarm(); };
    if (typeof requestIdleCallback === "function") requestIdleCallback(run, { timeout: 2000 });
    else setTimeout(run, 200);
  }
  // The editor's model and version mark the source a pass read; with no editor, re-read every step.
  const sourceMark = () => {
    const m = editor && editor.getModel();
    return m ? { m, v: m.getVersionId() } : { m: null, v: -1 };
  };
  async function prewarm() {
    if (get("src.hoverHelp") === false && get("src.atlasHints") === false) return;
    const a = arch();
    if (!atlasOn() || !a) return;
    const all = shownRows();
    if (!all) return;
    const lines = all.slice(0, HINT_MAX);
    const pass = WARM.begin(), asked = [];
    let mark = sourceMark(), shown = null;      // shown: the shown source's row texts, once it moved
    for (const e of lines) {
      // One request in flight across passes.
      while (warmAsk) await warmAsk;
      if (!pass.live()) return;                 // a switch since: the next pass owns the rest
      // A row the shown source no longer holds is not asked; no shown text stops the pass.
      const now = sourceMark();
      if (!now.m || now.m !== mark.m || now.v !== mark.v) {
        const cur = shownRows();
        if (!cur) return;
        shown = rowTexts(cur);
        mark = now;
      }
      if (shown && !shown.has(e.text)) continue;   // not a row of the shown source
      if (AtlasPane.peek(a, e.text, "inline", null)) continue;   // asked already: a hover, the hints, a pass
      asked.push(e.line);
      const ask = warmAsk = Promise.resolve(AtlasPane.resolve(a, e.text, "inline", null)).catch(() => null);
      const res = await ask;                    // the asker wakes first: the waiters see it cleared
      if (warmAsk === ask) warmAsk = null;
      // A busy viewer (503), a gone route, no connection: the hover and hints ask for themselves later.
      if (!res) break;
    }
    if (asked.length) { warmLog.push(asked); if (warmLog.length > 20) warmLog.shift(); }
  }

  // ------------------------------------------------------------ quick fixes
  function provideCodeActions(model, range) {
    const none = { actions: [], dispose() {} };
    if (!atlasOn() || !arch()) return none;
    const e = entryAt(model, range.startLineNumber);
    if (!e) return none;
    const a = arch(), ic = builtIc(e), ver = model.getVersionId();
    const cached = AtlasPane.peek(a, e.text, "inline", ic);
    const p = cached || AtlasPane.resolve(a, e.text, "inline", ic);
    return Promise.race([p, new Promise(r => setTimeout(() => r(null), HOVER_WAIT_MS))]).then(res => {
      // The line moved or changed: no action for text that is gone (ver also makes Monaco refuse the edit).
      if (model.isDisposed() || model.getVersionId() !== ver) return none;
      if (!res || res.ok !== true || res.confidence === "exact") return none;
      const diag = MO.editor.getModelMarkers({ owner: HINT_OWNER, resource: model.uri })
        .filter(mk => mk.startLineNumber === e.line);
      const actions = [];
      const fix = fixFor(res, e.head);
      if (fix) actions.push({
        title: "Use " + fix.head, kind: "quickfix", isPreferred: true, diagnostics: diag,
        edit: { edits: [{ resource: model.uri, versionId: ver,
                          textEdit: { range: new MO.Range(e.line, e.headStart + 1, e.line, e.headEnd + 1), text: fix.head } }] },
      });
      if (res.confidence !== "none") actions.push({
        title: "Open in ISA Atlas", kind: "quickfix", diagnostics: diag,
        command: { id: "kscope.atlas.openLine", title: "Open in ISA Atlas", arguments: [{ line: e.line }] },
      });
      return { actions, dispose() {} };
    });
  }

  // ------------------------------------------------------------ attach
  let followTimer = null;
  function cancelFollow() {
    if (followTimer) clearTimeout(followTimer);
    followTimer = null;
  }
  function attach() {
    editor = window.SrcView && SrcView._editor ? SrcView._editor() : null;
    MO = window.SrcView && SrcView._monaco ? SrcView._monaco() : null;
    if (!editor || !MO || attach.done) return;
    attach.done = true;
    MO.languages.registerHoverProvider("cuda", { provideHover: (m, p) => provideHover(m, p) });
    MO.languages.registerCodeActionProvider("cuda", { provideCodeActions: (m, r) => provideCodeActions(m, r) },
                                            { providedCodeActionKinds: ["quickfix"] });
    MO.editor.registerCommand("kscope.atlas.openLine", (_acc, arg) => openLine(arg && arg.line, undefined, arg && arg.key));
    MO.editor.registerCommand("kscope.atlas.fixHead", (_acc, arg) =>
      arg && fixHead(arg.line, arg.head, arg.written, arg.ver, arg.key));
    editor.addAction({
      id: "kscope.atlas.openAtCursor", label: "CUDA Explorer: Open the inline SASS line in the ISA Atlas",
      keybindings: [MO.KeyMod.Alt | MO.KeyCode.KeyI],
      run: () => {
        if (openAtCursor() || !window.AtlasPane) return;
        if (!AtlasPane.available()) { if (AtlasPane.showEmpty) AtlasPane.showEmpty(); return; }
        if (AtlasPane.toast) AtlasPane.toast("Alt+I in the source opens a line inside a __sass__ block in the ISA Atlas.");
      },
    });
    // The cursor on another inline line, or an edit of the line it reads, moves an open following pane
    // (AtlasPane.sourceChanged decides).
    const followCursor = () => {
      if (followTimer) clearTimeout(followTimer);
      followTimer = setTimeout(() => {
        followTimer = null;
        // Not following, the pane still hears it: unsaved changes that keep another line out say so.
        if (!window.AtlasPane) return;
        const e = cursorLine();
        if (e) openLine(e.line, { follow: true });
      }, 250);
    };
    editor.onDidChangeModelContent(() => {
      scheduleHints();
      if (window.AtlasPane && AtlasPane.sourceChanged && AtlasPane.sourceChanged()) followCursor();
    });
    editor.onDidChangeModel(() => { cache.model = null; scheduleHints(); });
    editor.onDidChangeCursorPosition(followCursor);
    editor.onMouseUp((ev) => {
      const e = window.AtlasPane && AtlasPane.available() ? clickedInstr(ev) : null;
      if (e) openLine(e.line, { click: true });
    });
    ["src.atlasHints", "ui.inlineSassTips", "links.isaBase"].forEach(id => KSettings.on(id, scheduleHints));
    document.addEventListener("kscope:isa-base", scheduleHints);
    window.addEventListener("kernelscope:active-sass", scheduleHints);
    scheduleHints();
  }
  if (window.SrcView && SrcView.onReady) SrcView.onReady(attach);
  // After every listing drawn and when the page learns its viewer; at idle, so never before the listing paints.
  if (window.SassCols && SassCols.onPlan) SassCols.onPlan(() => schedulePrewarm());
  if (window.KSettings && KSettings.on) KSettings.on("links.isaBase", schedulePrewarm);
  document.addEventListener("kscope:isa-base", schedulePrewarm);

  window.InlineAtlas = Object.assign({
    contextOf, lineInstr, openAtCursor, cursorLine, replaceLine, openLine, blockLineOf, blockFile, lineHolds,
    refresh: scheduleHints, cancelFollow,
    // test hooks
    _hints: () => lastHints.slice(), _entry: (line) => editor && entryAt(editor.getModel(), line),
    _hover: (m, p) => provideHover(m, p), _actions: (m, r) => provideCodeActions(m, r), _fixHead: fixHead,
    _warmLog: () => warmLog.slice(),
  }, PURE);
})();
