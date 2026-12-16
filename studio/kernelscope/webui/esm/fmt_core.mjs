// Shared pure formatting and string-escaping helpers as a dual-usable ES module.
// Mirrors webui/fmt.js so Node unit tests and browser ES module callers share exact semantics.

export const NONFIN = Object.freeze({ NaN, Infinity, "-Infinity": -Infinity });

export function isPtrDtype(dt) {
  return typeof dt === "string" && dt.indexOf("*") >= 0;
}

export function isFloatDtype(dt) {
  return typeof dt === "string" && !isPtrDtype(dt) &&
    /float|double|half|bfloat|\bf(16|32|64)\b/i.test(dt);
}

export function valKind(dt) {
  return isPtrDtype(dt) ? "ptr" : isFloatDtype(dt);
}

export function escHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

export function escAttr(s) {
  return String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export function coerceNum(v) {
  if (Array.isArray(v)) return v.map(coerceNum);
  return (typeof v === "string" && Object.prototype.hasOwnProperty.call(NONFIN, v)) ? NONFIN[v] : v;
}

export function isBadValue(v) {
  return Array.isArray(v) ? v.some(isBadValue) : typeof v === "number" && !Number.isFinite(v);
}

export function coerceTrace(t) {
  if (t && Array.isArray(t.records)) {
    for (const r of t.records) {
      if (r && "value" in r) r.value = coerceNum(r.value);
      // an old tracer wrote a warp as a numeric string: it reads as the number it names
      if (r && typeof r.warp === "string" && /^\d{1,9}$/.test(r.warp)) r.warp = Number(r.warp);
    }
  }
  return t;
}

export function fmtBytes(n) {
  if (typeof n !== "number" || !Number.isFinite(n) || n < 0) return String(n);
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return (i === 0 ? String(v) : v >= 10 ? v.toFixed(0) : v.toFixed(1)) + " " + u[i];
}

export function whenDate(v) {
  if (v instanceof Date) return isNaN(v) ? null : v;
  if (typeof v === "number") return Number.isFinite(v) && v > 0 ? new Date(v > 1e11 ? v : v * 1000) : null;
  const s = String(v == null ? "" : v).trim();
  const day = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  if (day) {
    const d = new Date(+day[1], +day[2] - 1, +day[3]);
    return d.getMonth() === +day[2] - 1 && d.getDate() === +day[3] ? d : null;
  }
  const ms = s ? Date.parse(s.replace(" ", "T")) : NaN;
  return Number.isFinite(ms) ? new Date(ms) : null;
}

export function whenMs(v) {
  const d = whenDate(v);
  return d ? d.getTime() : 0;
}

export function fmtWhenFull(v) {
  const d = whenDate(v), two = (n) => String(n).padStart(2, "0");
  return d ? d.getFullYear() + "-" + two(d.getMonth() + 1) + "-" + two(d.getDate()) + " " +
    two(d.getHours()) + ":" + two(d.getMinutes()) + ":" + two(d.getSeconds()) : "";
}

export function fmtWhenShort(v, now) {
  const d = whenDate(v);
  if (!d) return "";
  const full = fmtWhenFull(d);
  now = now instanceof Date ? now : new Date();
  if (d.toDateString() === now.toDateString()) return full.slice(11, 16);
  return d.getFullYear() === now.getFullYear() ? full.slice(5, 16) : full.slice(0, 10);
}

export function vFmt(v, isFloat) {
  if (Array.isArray(v)) return "[" + v.map(x => vFmt(x, isFloat)).join(", ") + "]";
  if (typeof v !== "number") return String(v);
  if (isFloat === "ptr")
    return Number.isInteger(v) && v >= 0 ? "0x" + v.toString(16) : String(v);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "+∞" : "−∞";
  if (Number.isInteger(v) && !isFloat && Math.abs(v) > Number.MAX_SAFE_INTEGER)
    return "≈" + String(v);
  if (Number.isInteger(v)) return isFloat ? v.toFixed(1) : String(v);
  const a = Math.abs(v);
  return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(2)
    : v.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
}
