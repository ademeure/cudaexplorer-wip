"use strict";
// window.SassLabels: a SASS block's label by the name its author gave it in inline SASS (docs/SASS_VIEWER.md "Block
// labels from inline SASS"). nvdisasm names every branch target `.L_x_<n>`, and a label row `loop:` written inside a
// `__sass__(...) { ... }` block never reaches the cubin, so the page reads it from the author's own text
// (FILES[].orig_source between the spans the serve stamped, as the comments column does, sasscomments.js).
// - The branches say which label is where: a row whose line reads `BRA loop` and whose SASS goes to `.L_x_3` puts
//   `loop` at `.L_x_3`. A block takes a name only when every branch of its author's that goes to it says that name.
// - The block's own rows have to agree. A label stands on the next body line that has SASS. No other label stands
//   there, that line's instruction is in the block, only later lines of the same __sass__ block come before it there
//   (siblings the scheduler moved up), and no earlier line of that __sass__ block is in the block at all.
// - All of that reads each row's source line, which is exact in the apply of a build's __sass__ blocks. After a SASS
//   edit a row can be on its neighbour's line, and before the apply marker loops stand at the blocks' lines, so then
//   every block keeps nvdisasm's name (linesAreExact).
// The SASS text keeps nvdisasm's names (branches, copy, the diff and the editors read them), so a named label row shows
// both. names(rows, flow) -> Map(nvdisasm's label -> {name, file, line}); of(rows, flow, label) -> one or null.
/* global LOOK, PATCH_PEEK, ACTIVE_SASS_META, FUNC, functionSection, inlineSassBuild, versionRow */
(function () {
  if (typeof window === "undefined") return;
  const LABEL = /^([A-Za-z_.$][\w.$]*)\s*:$/;       // a label row is `name:` alone (inline_sass/syntax.py _LABEL_RE)
  // a branch ends with its label; its `;` and a control span may follow in either order (inline_sass/syntax.py)
  const GOES_TO = /[\s,]([a-z_]\w*)(?:\s|;|\{[^{}]*\})*$/;
  const TARGET = /`\(([^)]+)\)/;                    // nvdisasm's spelling of a branch target
  const CACHE = new WeakMap();                      // rows -> {flow, data, names}
  const NONE = new Map();

  const add = (m, k, v) => (m.get(k) || m.set(k, []).get(k)).push(v);

  // Whether each row of the listing that `flow` is of is on its own source line. The rows of an apply of the build's
  // __sass__ blocks are, as that has its own line map, and so are a build's where it holds the author's SASS already.
  // Elsewhere a build has marker loops in place of the blocks, at their lines. A SASS text edit or a reschedule keeps
  // the line table by address, so a row it adds, removes or moves leaves others on a neighbour's line
  // (docs/VERIFY_MODES.md). While the page waits for another version's rows, the old ones belong to no section. An
  // apply scoped to other kernels leaves this one's blocks as marker loops (`unpatched_functions`, docs/INLINE_SASS.md).
  function linesAreExact(flow) {
    const F = functionSection(FUNC);
    if (!F || F.flow !== flow || PATCH_PEEK) return false;      // PATCH_PEEK: a kept listing, such as a ktime shard's
    const look = LOOK ? versionRow(LOOK.vid) : null;
    if (LOOK && !look) return false;
    const made = look ? look.lineage || {} : F.active_binary ? ACTIVE_SASS_META?.record || {} : {};
    if (made.kind === "inline-sass") return appliedHere(made);
    return (look ? !!look.build : !F.active_binary) && !inlineSassBuild();
  }
  // Whether an inline SASS apply put this kernel's blocks in, as the serve judges it (serve/edit_base.py scope_of and
  // left_unpatched). One with no `function` covers the whole file. A scoped one names the kernels it left as marker
  // loops, and one recorded before that map existed knows only its own function, so every other kernel counts as left.
  // A short name the serve would match to a mangled symbol is not matched here: that kernel keeps nvdisasm's names.
  function appliedHere(made) {
    if (typeof made.function !== "string" || !made.function) return true;
    const left = made.unpatched_functions;
    if (!left || typeof left !== "object" || Array.isArray(left)) return made.function === FUNC;
    return !Object.prototype.hasOwnProperty.call(left, FUNC);
  }

  // One block's body lines without their comments: line -> trimmed text.
  function codeOf(block, scan) {
    const code = new Map();
    let open = false;
    for (let L = block.o; L < block.c; L++) {
      const text = block.lines[L - 1] || "", s = scan(text, open);
      open = s.open;
      let left = "", at = 0;
      for (const [a, b] of s.pieces) { left += text.slice(at, a); at = Math.max(at, b); }
      if (L > block.o) code.set(L, (left + text.slice(at)).trim());   // text on the brace line is no body line's
    }
    return code;
  }

  // One block's labels, each {name, line, target, block}: target is the next body line with SASS. A name is written
  // twice before one instruction only in the two arms of an `#if`, and then it is one label.
  function labelsOf(block, code) {
    const out = [];
    let waiting = [];
    for (const [line, text] of code) {
      const m = LABEL.exec(text);
      if (m) waiting = waiting.filter((w) => w.name !== m[1]).concat({ name: m[1], line });
      else if (block.rowsAt(line)) {
        for (const w of waiting) out.push({ ...w, target: line, block });
        waiting = [];
      }
    }
    return out;
  }

  function namesOf(rows, flow) {
    const S = window.SassComments;
    if (!S || !S.blocks || !Array.isArray(rows) || !flow || !Array.isArray(flow.blocks) || !linesAreExact(flow)) return NONE;
    const D = typeof DATA !== "undefined" ? DATA : null;
    const hit = CACHE.get(rows);
    if (hit && hit.flow === flow && hit.data === D) return hit.names;
    const names = new Map();
    CACHE.set(rows, { flow, data: D, names });
    const standing = new Map();              // a row -> the labels that stand on its instruction
    const branches = new Map();              // nvdisasm's label -> {block, name} of each author's branch to it
    for (const block of S.blocks(rows)) {
      const code = codeOf(block, S.scan);
      for (const lab of labelsOf(block, code)) for (const r of block.rowsAt(lab.target)) add(standing, r, lab);
      for (const [line, text] of code) for (const r of block.rowsAt(line) || []) {
        const to = TARGET.exec(rows[r].sass != null ? rows[r].sass : rows[r].text || "");
        if (to) add(branches, to[1], { block, name: (GOES_TO.exec(text) || [])[1] });
      }
    }
    if (!branches.size) return names;
    const arrOf = [];                        // flow index -> row
    rows.forEach((ins, i) => { if (ins && ins.label == null) arrOf.push(i); });
    for (const b of flow.blocks) {
      const said = b && b.label ? branches.get(String(b.label)) : null;
      if (!said || names.has(String(b.label))) continue;
      const own = arrOf.slice(b.first, b.last + 1);   // the block's rows in listing order
      if (own.some((r) => !rows[r].file || rows[r].src_line == null)) continue;
      const fit = new Set();                 // the labels this block starts at
      own.forEach((r, p) => {
        for (const lab of standing.get(r) || []) if (startsAt(rows, own, p, lab)) fit.add(lab);
      });
      if (fit.size !== 1) continue;
      const [lab] = fit;
      if (said.every((s) => s.block === lab.block && s.name === lab.name))
        names.set(String(b.label), { name: lab.name, file: lab.block.file, line: lab.line });
    }
    return names;
  }

  // Whether a block (its rows `own`) starts at the label whose instruction is own[p]: only later lines of the same
  // __sass__ block come before that instruction, and no earlier line of that block is anywhere in it (a label that no
  // branch reaches sits in the middle of a block).
  function startsAt(rows, own, p, { block, target }) {
    const body = (ins) => ins.file === block.file && +ins.src_line > block.o && +ins.src_line < block.c;
    return own.every((r, q) => {
      const ins = rows[r];
      if (q < p) return body(ins) && +ins.src_line > target;
      return !(body(ins) && +ins.src_line < target);
    });
  }

  // The words of a named label's hover: whose name it is, and what the SASS text calls the same place.
  function tip(named, label) {
    return `${named.name}: your label, line ${named.line} of ${named.file}, inside its __sass__ block.\n` +
      `nvdisasm calls this place ${label}, the name that branches in the SASS text and the tools use.`;
  }

  window.SassLabels = {
    names: namesOf,
    of: (rows, flow, label) => (label == null ? null : namesOf(rows, flow).get(String(label)) || null),
    tip,
  };
})();
