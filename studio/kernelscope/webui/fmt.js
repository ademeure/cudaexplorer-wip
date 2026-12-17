// Shared value formatting and string escaping, so the same traced value or
// source string renders the same way in every pane. Loads FIRST on every page,
// so everything here is a plain global the other scripts alias.
// A part or subexpr MAY carry a `dtype`. When it names a float type, a whole
// value still prints with a decimal ("3.0", never "3"). An unknown dtype
// formats as before.
function isFloatDtype(dt) {
  return typeof dt === "string" && !isPtrDtype(dt) &&
    /float|double|half|bfloat|\bf(16|32|64)\b/i.test(dt);
}
// A pointer part ("const float *") holds an ADDRESS: it prints in hex, never
// as a float of its element type (87978211016960.0, E1-19).
function isPtrDtype(dt) {
  return typeof dt === "string" && dt.indexOf("*") >= 0;
}
// The second argument vFmt takes for a part of dtype `dt`.
function valKind(dt) {
  return isPtrDtype(dt) ? "ptr" : isFloatDtype(dt);
}
// THE shared getElementById shorthand. Modules with a standalone/node contract
// (history, outputpane, refcompare, launchpane, sassdiff, sasseditor) keep
// their own copy: they must load with no fmt.js.
const $ = (id) => document.getElementById(id);
// THE shared content HTML escaper (panes.js re-exports it as Panes.esc).
// Quotes are escaped too, so the same function is safe inside a quoted
// attribute at the many shared renderer call sites.
function escHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}
// Attribute-safe escaper for `="${...}"` interpolations of source-derived text
// (sub-expression text, SASS rows). A `"` inside a split sub-expression breaks
// out of a title attribute if only [&<>] are escaped.
function escAttr(s) {
  return String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Data contract: emitted trace/tdiff JSON writes non-finite floats as the
// STRINGS "NaN"/"Infinity"/"-Infinity", because JSON has no literal for them.
// Coerce them back to numbers at load time. Plain numbers pass through.
const NONFIN = { NaN: NaN, Infinity: Infinity, "-Infinity": -Infinity };
// A vector value (f32x4 and the like) is a list of lanes: each lane coerces.
const coerceNum = (v) => Array.isArray(v) ? v.map(coerceNum)
  : (typeof v === "string" && Object.prototype.hasOwnProperty.call(NONFIN, v)) ? NONFIN[v] : v;
// NaN or an infinity, in a number or in any lane of a vector.
function isBadValue(v) {
  return Array.isArray(v) ? v.some(isBadValue) : typeof v === "number" && !Number.isFinite(v);
}
function coerceTrace(t) {
  if (t && Array.isArray(t.records))
    for (const r of t.records) {
      if (r && "value" in r) r.value = coerceNum(r.value);
      // an old tracer wrote a warp as a numeric string: it reads as the number it names
      if (r && typeof r.warp === "string" && /^\d{1,9}$/.test(r.warp)) r.warp = Number(r.warp);
    }
  return t;
}

// Binary units, one decimal under 10 and none above. Non-numbers pass through.
function fmtBytes(n) {
  if (typeof n !== "number" || !Number.isFinite(n) || n < 0) return String(n);
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return (i === 0 ? String(v) : v >= 10 ? v.toFixed(0) : v.toFixed(1)) +
    " " + u[i];
}

// THE compact time stamp (the compare menu, the SASS build chip, bookmarks), in numbers so it reads as the tail of
// History's full "2026-10-16 04:49:05". The server writes local-naive, UTC-Z and epoch-second stamps, and all of
// them read in the reader's clock, so one moment never shows two times. Null for nothing or junk.
function whenDate(v) {
  if (v instanceof Date) return isNaN(v) ? null : v;
  // epoch seconds, or milliseconds past 1e11 (as seconds that would be the year 5138)
  if (typeof v === "number") return Number.isFinite(v) && v > 0 ? new Date(v > 1e11 ? v : v * 1000) : null;
  const s = String(v == null ? "" : v).trim();
  // a bare day is that day on the reader's calendar: parsed as UTC midnight it reads as the day before west of UTC
  const day = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  if (day) {
    const d = new Date(+day[1], +day[2] - 1, +day[3]);   // a day that rolls over ("2026-02-30") is junk
    return d.getMonth() === +day[2] - 1 && d.getDate() === +day[3] ? d : null;
  }
  const ms = s ? Date.parse(s.replace(" ", "T")) : NaN;
  return Number.isFinite(ms) ? new Date(ms) : null;
}
// A stamp's moment in milliseconds, 0 for nothing or junk. Newest-first orders compare these, never the strings,
// because a UTC stamp and an older zone-less one sort wrong as text.
function whenMs(v) {
  const d = whenDate(v);
  return d ? d.getTime() : 0;
}
// "2026-10-16 04:49:05": the full stamp a compact one keeps in its hover. "" for nothing or junk.
function fmtWhenFull(v) {
  const d = whenDate(v), two = (n) => String(n).padStart(2, "0");
  return d ? d.getFullYear() + "-" + two(d.getMonth() + 1) + "-" + two(d.getDate()) + " " +
    two(d.getHours()) + ":" + two(d.getMinutes()) + ":" + two(d.getSeconds()) : "";
}
// "04:49" today, "10-16 04:49" this year, "2025-10-16" before. "" for nothing or junk.
function fmtWhenShort(v, now) {
  const d = whenDate(v);
  if (!d) return "";
  const full = fmtWhenFull(d);
  now = now instanceof Date ? now : new Date();
  if (d.toDateString() === now.toDateString()) return full.slice(11, 16);
  return d.getFullYear() === now.getFullYear() ? full.slice(5, 16) : full.slice(0, 10);
}

function vFmt(v, isFloat) {
  if (Array.isArray(v)) return "[" + v.map(x => vFmt(x, isFloat)).join(", ") + "]";
  if (typeof v !== "number") return String(v);
  if (isFloat === "ptr")
    return Number.isInteger(v) && v >= 0 ? "0x" + v.toString(16) : String(v);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "+∞" : "−∞";
  // An integer past 2**53 - 1 reached this page as a JSON number, so it is
  // the nearest double, not the value: say so ("≈"), never print it as
  // exact. (An exact decimal string, the MCP rule, prints verbatim above.)
  if (Number.isInteger(v) && !isFloat && Math.abs(v) > Number.MAX_SAFE_INTEGER)
    return "≈" + String(v);
  if (Number.isInteger(v)) return isFloat ? v.toFixed(1) : String(v);
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(2)
    : v.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
}
