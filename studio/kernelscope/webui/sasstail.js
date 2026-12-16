"use strict";
// window.SassTail: the dead rows every kernel ends with, and the one rule that finds them (docs/SASS_VIEWER.md "The
// padding at the end of every kernel"). ptxas closes a function with a self-branch trap and NOP alignment padding;
// sass.showTail brings them back. Display only (never the artifact, the server or the SASS editor's text) and suffix only
// (every visible row keeps its position and flow idx, so no layer renumbers). Bottom up: the closing label, bare NOPs,
// `BRA `(.L)` to the label right above it, then an unguarded transfer that never falls through. The shape alone is never
// enough (`while (1);` compiles the same), so the region must be proved dead: no row outside names a label inside, and
// with a flow its CFG agrees; a trap with no label row (the diff page's rows) needs the CFG outright. Otherwise it refuses.
// show(); find(rows [, flow]) -> {arr, idx, insns}
// null; rows(); hidden(); visible() -> first hidden flow idx (the
// visible instruction count) or null; note(n); onChange(cb). tests/js_sasstail_logic.mjs runs this under node.

(function () {
  const SETTING = "sass.showTail";

  // A predicated or modified NOP is not padding.
  const NOP_RE = /^NOP$/;
  // Modifiers allowed, a predicate not: a guarded branch falls through.
  const TRAP_RE = /^BRA(?:\.[A-Z0-9_]+)*\s+`\(([^)]+)\)$/;
  // Otherwise the padding is reachable and is not padding.
  const NOFALL_RE = /^(?:EXIT|RET|RETURN|BRA|BRX|BRXU|JMP|JMX|JMXU|TRAP|KILL|BPT|RTT)\b/;

  const text = (r) => String(r && r.sass != null ? r.sass : "")
    .replace(/;\s*$/, "").trim();
  const isLabel = (r) => !!(r && r.label != null);

  // Branch targets in nvdisasm's text: `BRA `(.L_x_0)`, `CALL.ABS.NOINC `(fn)`.
  const TARGET_RE = /`\(([^)]+)\)/g;

  // A branch target always carries a label in the listing, so this needs no CFG.
  function nothingBranchesIn(rows, arr) {
    const inside = new Set();
    for (let k = arr; k < rows.length; k++)
      if (isLabel(rows[k])) inside.add(String(rows[k].label));
    if (!inside.size) return true;
    for (let k = 0; k < arr; k++) {
      const t = text(rows[k]);
      let m;
      TARGET_RE.lastIndex = 0;
      while ((m = TARGET_RE.exec(t))) if (inside.has(m[1])) return false;
    }
    return true;
  }

  // Blocks and edges in flow-idx space.
  function flowSaysDead(flow, idx) {
    const blocks = flow && flow.blocks;
    if (!Array.isArray(blocks) || !blocks.length) return true;   // no proof asked
    for (const b of blocks)
      if (b.first < idx && b.last >= idx) return false;          // straddles the cut
    const inside = (id) => {
      const b = blocks[id];
      return !!b && b.first >= idx;
    };
    for (const e of (flow.edges || [])) {
      const u = e[0], v = e[1];
      if (inside(v) && !inside(u)) return false;                 // something jumps in
    }
    return true;
  }

  // arr: the first hidden row's position (labels included); idx: the first hidden instruction's flow idx; insns: how many hidden.
  function find(rows, flow) {
    if (!Array.isArray(rows) || rows.length < 2) return null;
    let i = rows.length - 1;

    // 1. the label that closes the function
    while (i >= 0 && isLabel(rows[i])) i--;

    // 2. the NOP pad
    let nops = 0;
    while (i >= 0 && !isLabel(rows[i]) && NOP_RE.test(text(rows[i]))) { nops++; i--; }

    // 3. the trap and the label right above it. Streams without label records keep a bare trap only when a NOP pad follows.
    let trap = false, bare = false;
    if (i >= 1 && !isLabel(rows[i])) {
      const m = TRAP_RE.exec(text(rows[i]));
      if (m && isLabel(rows[i - 1]) && String(rows[i - 1].label) === m[1]) {
        trap = true; i -= 2;
      } else if (m && nops > 0 && !isLabel(rows[i - 1])) {
        trap = true; bare = true; i -= 1;
      }
    }
    if (!trap && nops === 0) return null;

    // 4. what stays must end in an unguarded transfer that never falls through; never hide it all.
    if (i < 0 || isLabel(rows[i])) return null;
    const last = text(rows[i]);
    if (last.charAt(0) === "@" || !NOFALL_RE.test(last)) return null;

    const arr = i + 1;
    let insns = 0;
    for (let k = arr; k < rows.length; k++) if (!isLabel(rows[k])) insns++;
    if (!insns) return null;
    let idx = 0;
    for (let k = 0; k < arr; k++) if (!isLabel(rows[k])) idx++;

    // 5. prove the region dead: the shape is not evidence.
    const cfg = !!(flow && Array.isArray(flow.blocks) && flow.blocks.length);
    if (cfg && !flowSaysDead(flow, idx)) return null;
    // A bare trap has no label row for the textual proof: the CFG is the only evidence.
    if (!cfg && bare) return null;
    if (!nothingBranchesIn(rows, arr)) return null;
    return { arr, idx, insns };
  }

  // buildIndexMaps and the diff model cache on array identity: always the same shorter copy.
  const findCache = new WeakMap();
  const cutCache = new WeakMap();

  function findMemo(rows, flow) {
    if (!Array.isArray(rows) || !rows.length) return null;
    let e = findCache.get(rows);
    if (e === undefined || e.flow !== (flow || null)) {
      e = { flow: flow || null, t: find(rows, flow) };
      findCache.set(rows, e);
      cutCache.delete(rows);
    }
    return e.t;
  }

  function show() {
    try { return !!(window.KSettings && KSettings.get(SETTING)); }
    catch (e) { return false; }
  }

  // rows itself when nothing is hidden, so a caller can test rows(x) === x.
  function visibleRows(rows, flow) {
    if (show() || !Array.isArray(rows) || !rows.length) return rows;
    const t = findMemo(rows, flow);
    if (!t) return rows;
    let cut = cutCache.get(rows);
    if (!cut) { cut = rows.slice(0, t.arr); cutCache.set(rows, cut); }
    return cut;
  }

  function hidden(rows, flow) {
    if (show()) return 0;
    const t = findMemo(rows, flow);
    return t ? t.insns : 0;
  }

  // Also how many stay; every idx-keyed layer filters on this.
  function visibleCount(rows, flow) {
    if (show()) return null;
    const t = findMemo(rows, flow);
    return t ? t.idx : null;
  }

  function note(n) {
    if (!n) return "";
    return "\n\n" + n + " row" + (n === 1 ? " is" : "s are") + " hidden at the " +
      "end: a branch to itself and NOP alignment padding, which nothing " +
      "reaches. Settings → SASS pane → “Show the dead padding at the end " +
      "of each kernel” shows them.";
  }

  const API = { find, rows: visibleRows, hidden, visible: visibleCount,
                show, note, SETTING };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof window === "undefined") return;
  API.onChange = (cb) => { if (window.KSettings) KSettings.on(SETTING, cb); };
  window.SassTail = API;
})();
