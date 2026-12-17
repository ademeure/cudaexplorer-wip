"use strict";
// The SASS pane's `comments` column (docs/SASS_COLUMNS.md "The comments column"), off by default: the comments a person
// wrote inside the listing's inline SASS blocks (`__sass__(...) { ... }`), right of the SASS text.
// - A body line is one instruction (docs/INLINE_SASS.md), so each of its rows is one instance of the block: a comment on
//   a line with SASS sits on each of that line's rows.
// - A comment on a line with no SASS (a comment of its own, a label, a directive, the text after the opening brace or
//   before the closing one) produces no instruction, so it gets an inert row with no SASS, hung just before each row of
//   the next block line that has SASS, or after each row of the block's last such line when none follows. It rides with
//   that instruction: when the scheduler reorders rows, it moves with them.
// - A listing with no commented inline SASS has no column and no entry in the columns menu (hideEmpty).
// The comments come from the user's own text (FILES[].orig_source) between the block spans the serve stamped
// (DATA.inline_sass.spans, which the viewer never re-derives from the text); a row's line is its src_line. SASS on a
// brace line counts as no body line's, as everywhere else in the page (app_lines.js inlineSassSpanHas).
(function () {
  if (typeof window === "undefined" || !window.SassCols) return;
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const ID = "comments";
  const MAX_AT = 64;            // the text column a comment starts after, in ch, at most: a longer row pushes only its own
  const ROWS = new WeakMap();   // flow -> the rows its listing draws (a row's own plan may not carry them: the blocks view)
  const NOTES = new WeakMap();  // rows -> their notes (notesOf)
  const BLOCKS = new WeakMap(); // rows -> their inline SASS blocks (blocksOf)

  // The app's globals, read when a listing draws (app_traces.js and app_lines.js load after this file).
  const appData = () => (typeof DATA !== "undefined" ? DATA : null);
  const projectFiles = () => (typeof FILES !== "undefined" && Array.isArray(FILES) ? FILES : []);
  const keyOf = (p) => (typeof fileKeyOf === "function" ? fileKeyOf(p) : String(p || "").split("/").pop());
  // two loaded files share the base name: whose text a row's line is in would be a guess, as app_lines.js says
  const ambiguous = (file) => typeof basenameAmbiguous === "function" && basenameAmbiguous(file);
  const base = (p) => String(p || "").split("/").pop();
  const textLen = (ins) => String(ins.sass != null ? ins.sass : ins.text || "").length;

  // One file's [open brace line, close brace line] pairs, under its label or its base name (app_lines.js does the same).
  function pairsOf(spans, file) {
    let pairs = spans[file];
    if (!Array.isArray(pairs))
      for (const label in spans) if (base(label) === file) { pairs = spans[label]; break; }
    return Array.isArray(pairs) ? pairs.filter((p) => Array.isArray(p) && p.length >= 2) : [];
  }
  function sourceOf(file) {
    const f = projectFiles().find((x) => keyOf(x.path) === file);
    return f && typeof f.orig_source === "string" ? f.orig_source : null;
  }

  // Whether the apostrophe at text[i] is a digit separator (1'000, 0xff'ff, 1'000.5'0, .5'0f): it is inside a number,
  // and a number begins with a digit, or with a dot and a digit. A character literal's prefix (L'/', u'a', U'a',
  // u8'a') begins with a letter, so the apostrophe after one opens the literal.
  function inNumber(text, i) {
    let k = i;
    while (k > 0 && /[\w'.]/.test(text[k - 1])) k--;
    return /\d/.test(text[k]) || (text[k] === "." && /\d/.test(text[k + 1] || ""));
  }
  // The comment pieces of one line, [start, end, text] with the markers dropped, and whether a /* */ runs on past its
  // end; open: one ran in from the line above. A quoted string (a binder's C++ in the header, a `.mark "name"`) is text.
  function scan(text, open) {
    const pieces = [];
    let i = 0, from = open ? 0 : -1, body = 0;
    while (i < text.length) {
      const ch = text[i];
      if (from >= 0) {
        if (ch === "*" && text[i + 1] === "/") { pieces.push([from, i + 2, text.slice(body, i)]); from = -1; i += 2; }
        else i++;
      } else if (ch === "/" && text[i + 1] === "/") {
        pieces.push([i, text.length, text.slice(i + 2)]); i = text.length;
      } else if (ch === "/" && text[i + 1] === "*") {
        from = i; body = i + 2; i += 2;
      } else if (ch === '"' || (ch === "'" && !inNumber(text, i))) {
        const raw = ch === '"' && text[i - 1] === "R" ? /^"([^()\\\s]{0,16})\(/.exec(text.slice(i)) : null;
        if (raw) {                                     // R"tag( ... )tag": no escapes, and it ends only at its tag
          const end = text.indexOf(")" + raw[1] + '"', i + raw[0].length);
          i = end < 0 ? text.length : end + raw[1].length + 2;
        } else {
          for (i++; i < text.length && text[i] !== ch; i++) if (text[i] === "\\") i++;
          i++;
        }
      } else i++;
    }
    if (from >= 0) pieces.push([from, text.length, text.slice(body)]);
    return { pieces, open: from >= 0 };
  }
  const inPiece = (pieces, k) => pieces.some(([a, b]) => k >= a && k < b);
  // The comment text of each line from the opening brace's line o to the closing brace's line c (1-based): on line o
  // only what follows the body's `{`, on line c only what comes before its `}`. A /* */ over several lines gives each
  // line its own part, without a leading `*`.
  function blockComments(lines, o, c) {
    const out = new Map();
    let open = false;
    for (let L = o; L <= c && L <= lines.length; L++) {
      const text = lines[L - 1], wasOpen = open, s = scan(text, open);
      open = s.open;
      let lo = 0, hi = text.length;
      if (L === o) { lo = text.length; for (let k = text.length - 1; k >= 0; k--) if (text[k] === "{" && !inPiece(s.pieces, k)) { lo = k + 1; break; } }
      if (L === c) { for (let k = 0; k < text.length; k++) if (text[k] === "}" && !inPiece(s.pieces, k)) { hi = k; break; } }
      const words = s.pieces.filter(([a]) => a >= lo && a < hi)
        .map(([a, , t]) => (a === 0 && wasOpen ? t.replace(/^\s*\*+(?!\/)/, "") : t).trim())
        .filter(Boolean);
      if (words.length) out.set(L, words.join("  "));
    }
    return out;
  }

  const add = (m, k, v) => (m.get(k) || m.set(k, []).get(k)).push(v);
  // The inline SASS blocks that have rows in one listing, each {file, o, c, lines, rowsAt}: o and c are its brace lines
  // (1-based), lines its file's text, and rowsAt(L) the rows of body line L in listing order, or null. A block whose
  // rows are all in another function's listing is left out. The block labels read them too (sasslabels.js).
  function blocksOf(rows) {
    const D = appData();
    const hit = BLOCKS.get(rows);
    if (hit && hit.data === D) return hit.blocks;
    const blocks = [];
    BLOCKS.set(rows, { data: D, blocks });
    const spans = D && D.inline_sass && D.inline_sass.spans;
    if (!spans || typeof spans !== "object") return blocks;
    const byLine = new Map();       // "file\nline" -> its rows, in listing order
    rows.forEach((ins, i) => {
      if (ins && ins.label == null && ins.file && ins.src_line != null) add(byLine, ins.file + "\n" + ins.src_line, i);
    });
    const files = new Set(rows.filter((x) => x && x.label == null && x.file).map((x) => x.file));
    for (const file of files) {
      const pairs = ambiguous(file) ? [] : pairsOf(spans, file), src = pairs.length ? sourceOf(file) : null;
      if (src == null) continue;
      const lines = src.split("\n");
      for (const [o, c] of pairs.map(([a, b]) => [+a, +b])) {
        const rowsAt = (L) => (L > o && L < c ? byLine.get(file + "\n" + L) || null : null);
        let has = false;
        for (let L = o + 1; L < c && !has; L++) has = !!rowsAt(L);
        if (has) blocks.push({ file, o, c, lines, rowsAt });
      }
    }
    return blocks;
  }

  // What the column draws for one listing: on (row -> note), before and after (row -> [note]: the inert rows), ats
  // (each commented block's text width in ch, by its number), first (the text width left of the leftmost comment, which
  // is a wide row's own where the only comments sit on rows past the cap) and any. A note is {file, line, text, place,
  // blk}: place "on", "before" or "after", blk its block's number.
  function notesOf(rows) {
    const D = appData();
    const hit = NOTES.get(rows);
    if (hit && hit.data === D) return hit;
    const res = { data: D, on: new Map(), before: new Map(), after: new Map(), ats: [], first: Infinity, any: false };
    NOTES.set(rows, res);
    for (const { file, o, c, lines, rowsAt } of blocksOf(rows)) {
      const comments = blockComments(lines, o, c);
      if (!comments.size) continue;
      // the rows of the nearest body line with SASS after and before each line of the block, one pass each way
      const next = [], prev = [];
      for (let L = c, seen = null; L >= o; L--) { next[L - o] = seen; seen = rowsAt(L) || seen; }
      for (let L = o, seen = null; L <= c; L++) { prev[L - o] = seen; seen = rowsAt(L) || seen; }
      res.any = true;
      const blk = res.ats.length;
      let at = 0;
      for (let L = o + 1; L < c; L++) for (const r of rowsAt(L) || []) at = Math.max(at, textLen(rows[r]));
      at = Math.min(at, MAX_AT);
      res.ats.push(at);
      for (const [L, text] of comments) {
        const own = rowsAt(L), after = prev[L - o], before = next[L - o];
        const note = { file, line: L, text, blk, place: own ? "on" : before ? "before" : "after" };
        if (own) for (const r of own) res.on.set(r, note);
        else for (const r of before || after || []) add(before ? res.before : res.after, r, note);
        res.first = Math.min(res.first, ...(own ? own.map((r) => Math.max(at, textLen(rows[r]))) : [at]));
      }
    }
    return res;
  }
  function rowsOf(flow, opts) {
    const rows = opts && Array.isArray(opts.insns) ? opts.insns : (flow ? ROWS.get(flow) : null);
    if (flow && rows && ROWS.get(flow) !== rows) ROWS.set(flow, rows);
    return rows || null;
  }
  const notesFor = (ctx) => { const rows = rowsOf(ctx.flow, ctx.opts); return rows ? notesOf(rows) : null; };

  // Each block's text gets GAP spare characters past its widest instruction, where its comments start: a width rule per
  // block (cm-b<k>); a row wider than the cap keeps its own width and the same gap (cm-long, sasscomments.css).
  const GAP = 3;
  let STYLE = null;
  function fit(n) {
    if (typeof document === "undefined") return;
    const css = n.ats.map((at, k) => `#sass .row.cm-b${k} > .code { width: ${at + GAP}ch; }`).join("\n");
    if (!STYLE) { STYLE = document.createElement("style"); STYLE.id = "scCommentsAt"; document.head.appendChild(STYLE); }
    if (STYLE.textContent !== css) STYLE.textContent = css;
  }
  const rowClassOf = (n, note, ins) => `cm-row cm-b${note.blk}` + (ins && textLen(ins) > n.ats[note.blk] ? " cm-long" : "");

  const PLACE = {
    on: "",
    before: "\nThis line has no SASS of its own, so it sits just before the next block line's SASS and moves with it " +
      "when the scheduler reorders rows.",
    after: "\nThis line has no SASS of its own and no block line with SASS follows it, so it sits just after the " +
      "block's last SASS and moves with it when the scheduler reorders rows.",
  };
  function cellHtml(note) {
    const tip = `${note.text}\n— your comment, line ${note.line} of ${note.file}, inside its __sass__ block.` + PLACE[note.place];
    return `<span class="sc-cell sc-comments${note.place === "on" ? "" : " cm-own"}" title="${esc(tip)}" ` +
      `data-tip="row">${esc(note.text)}</span>`;
  }

  SassCols.register({
    id: ID, label: "comments", order: 200, defaultOn: false, side: "end", hideEmpty: true, align: "left",
    title: "The comments you wrote inside this listing's inline SASS blocks, right of the SASS text; " +
      "a comment on a line with no SASS gets a row of its own",
    note: "your comments in inline SASS blocks",
    hint: "Comments written inside __sass__ blocks, beside the SASS they describe",
    available(flow, opts) {
      const rows = rowsOf(flow, opts);
      if (!rows) return false;
      const n = notesOf(rows);
      if (n.any && SassCols.isOn(ID)) fit(n);
      return n.any;
    },
    why: () => "no comments in this listing's inline SASS",
    // The header's label starts where the leftmost comments of the listing start. One place for the whole listing, so
    // the label does not move as blocks scroll by.
    labelCh(flow, opts) {
      const rows = rowsOf(flow, opts), n = rows ? notesOf(rows) : null;
      return n && n.any ? n.first + GAP : null;
    },
    cell(ctx) {
      const n = notesFor(ctx), note = n && n.on.get(ctx.i);
      return note ? cellHtml(note) : "";
    },
    rowClass(ctx) {
      const n = notesFor(ctx), note = n && n.on.get(ctx.i);
      return note ? rowClassOf(n, note, ctx.ins) : "";
    },
    around(rows, i) {
      const n = notesOf(rows), b = n.before.get(i), a = n.after.get(i);
      return b || a ? { before: b || [], after: a || [] } : null;
    },
    inertCell: cellHtml,
    inertClass: (note) => `cm-row cm-b${note.blk}`,
  });
  window.SassComments = { notes: (rows) => notesOf(rows), blocks: (rows) => blocksOf(rows), scan };
})();
