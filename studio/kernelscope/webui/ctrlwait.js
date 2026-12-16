"use strict";
// ctrlwait.js — the ONE spelling of the control word's compact cells: the
// ctrl column's wait cell (docs/SASS_COLUMNS.md, "The ctrl column's wait
// cell") and the S/Y column's cell (stallCellHtml, "The S/Y column").
// Pure: no DOM.
//
// The cell is at most 4 characters, so the ctrl column is narrow, and it
// always names its scoreboards, because a bare `w` hid which one:
//   one scoreboard (the typical case)   `w2`
//   two or three scoreboards            `w03` `w025`
//   four scoreboards (all but two)      `¬25`    (the two left out: the digits
//                                                  would be 5 chars)
//   all but one (very rare)             `¬2`     (the one left out)
//   all six                             `wALL`
// A malformed list (a repeat, a number outside 0-5) is spelled raw, so it
// reads visibly odd instead of being normalised into one of the forms above.
// sassflow.js ctrlCellHtml and sassedit.js ctrlCellFromFields both call it;
// tests/js_ctrlwait_logic.mjs is its contract.
//
// The S/Y cell: the stall count alone, right-aligned in 2
// characters (`5`, `13`: no `S`), then the yield in a 1-character column of
// its own (`Y` or blank), both in the count's stall-tier colour. The cell's
// tooltip spells the whole word out. sassflow.js stallCellHtml and the
// repaired rows of sassedit.js draw it here.
(function () {
  const N = 6;                              // scoreboards 0..5
  /** The scoreboards a 6-bit wait mask names, in order. */
  function bitsOfMask(mask) {
    const out = [];
    for (let k = 0; k < N; k++) if ((mask >> k) & 1) out.push(k);
    return out;
  }
  // a well-formed list: distinct integers 0..5 (any order); else null
  function normal(list) {
    const l = Array.isArray(list) ? list : [];
    if (!l.every((k) => Number.isInteger(k) && k >= 0 && k < N)) return null;
    const s = Array.from(new Set(l)).sort((a, b) => a - b);
    return s.length === l.length ? s : null;
  }
  const left = (s) => bitsOfMask(63 & ~s.reduce((m, k) => m | (1 << k), 0));
  /** The cell text (at most 4 characters for a well-formed list). */
  function text(list) {
    const l = Array.isArray(list) ? list : [];
    if (!l.length) return "";
    const s = normal(l);
    if (!s) return "w" + l.join("");
    if (s.length === N) return "wALL";
    if (s.length >= N - 2) return "¬" + left(s).join("");     // all but one or two
    return "w" + s.join("");
  }
  const and = (a) => (a.length > 1 ? a.slice(0, -1).join(", ") + " and " + a[a.length - 1] : String(a[0]));
  /** The tooltip: every scoreboard, spelled out ("" for no wait). */
  function title(list) {
    const l = Array.isArray(list) ? list : [];
    if (!l.length) return "";
    const s = normal(l);
    if (!s) return "waits for scoreboards " + l.join(", ") + " (malformed list)";
    if (s.length === N) return "waits for all six scoreboards";
    if (s.length >= N - 2) return "waits for every scoreboard except " + and(left(s)) + " (" + and(s) + ")";
    return (s.length === 1 ? "waits for scoreboard " : "waits for scoreboards ") + and(s);
  }
  // ---- the S/Y cell
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const STALL_CHARS = 2;                    // 0..15
  const isStall = (n) => typeof n === "number" && Number.isInteger(n) && n >= 0;
  /** The count, right-aligned in 2 characters; a non-count reads `?`. */
  function stallText(n) {
    const t = isStall(n) ? String(n) : "?";
    return " ".repeat(Math.max(0, STALL_CHARS - t.length)) + t;
  }
  /** The yield column: `Y`, or one blank so the column keeps its place. */
  const yieldText = (y) => (y ? "Y" : " ");
  /** The stall tier class: <=1 back to back, 2-5, 6+ slow. */
  const stallTier = (n) => (n >= 6 ? "cg-slow" : n <= 1 ? "cg-fast" : "cg-mid");
  /** The tooltip: the whole word. */
  function stallTitle(n, y) {
    const c = isStall(n) ? n + (n === 1 ? " cycle" : " cycles") : "? cycles";
    return "stall: " + c + " before this warp's next instruction may issue; " +
      (y ? "Y: the warp yields" : "no yield");
  }
  /** The tooltip of a cell whose word differs from the reference row's `ref`
   *  ([stall, yield, ...]) in diff-vs-ref mode. */
  const stallDiffTitle = (n, y, ref) => stallTitle(n, y) + " · the reference: stall " +
    stallText(ref[0]).trim() + (ref[1] ? ", Y" : ", no yield");
  /** The whole cell. `o.extra`: more classes; `o.title`: the tooltip (default:
   *  stallTitle). */
  function stallCellHtml(n, y, o) {
    const opt = o || {};
    const t = opt.title != null ? opt.title : stallTitle(n, y);
    return `<span class="sc-stall sc-cell cgs ${stallTier(n)}${opt.extra ? " " + esc(opt.extra) : ""}"` +
      ` title="${esc(t)}"${opt.title != null ? "" : ' data-tip="row"'}><span class="sc-num">${stallText(n)}</span>` +
      `<span class="sc-y">${yieldText(y)}</span></span>`;
  }
  /** A row's control word [stall, yield, write barrier, read barrier, wait mask, reuse]: the flow's (`fallback`, a
   *  non-empty array), else decoded from the row's 128-bit encoding (`ins.ic`, 32 hex digits; the yield bit is
   *  active-low), else null. The copy dialog and an agent's listing write it; the pane's columns read the flow's. */
  function control(ins, fallback) {
    if (Array.isArray(fallback) && fallback.length) return fallback;
    const ic = ins && typeof ins.ic === "string" ? ins.ic : "";
    if (!/^(?:0x)?[0-9a-f]{32}$/i.test(ic)) return null;
    const word = BigInt("0x" + ic.replace(/^0x/i, ""));
    return [Number((word >> 105n) & 15n), 1 - Number((word >> 109n) & 1n),
      Number((word >> 110n) & 7n), Number((word >> 113n) & 7n),
      Number((word >> 116n) & 63n), Number((word >> 122n) & 15n)];
  }
  const api = { text, title, bitsOfMask, CELL_CHARS: 4, control,
                stallText, yieldText, stallTier, stallTitle, stallDiffTitle, stallCellHtml, STALL_CHARS };
  if (typeof window !== "undefined") window.CtrlWait = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
