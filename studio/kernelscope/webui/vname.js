"use strict";
// window.KVName: how a version id reads on screen (docs/EXPERIMENT_TREE.md "Version names"): like git's short hashes,
// the shortest prefix unique among every id this page knows (the vindex), at least MIN_HEX hex digits (v_3d7e). Built
// once per vindex load; with no vindex a name keeps FALLBACK_HEX digits. Display only: storage, the API, MCP and links
// keep the full id, and every display puts it in the hover and copy. resolve() is the page's side of the server's
// versions.resolve_prefix. Pure helpers export through CJS.

(function () {
  const MIN_HEX = 4;
  const FALLBACK_HEX = 8;
  const FULL = /^v_[0-9a-f]+$/;
  // a typed token: v_ and up to 23 hex digits, either case (git takes either)
  const PARTIAL = /^v_[0-9a-fA-F]{0,23}$/;

  // hex digits two ids share after "v_"
  function common(a, b) {
    let i = 2;
    const n = Math.min(a.length, b.length);
    while (i < n && a.charCodeAt(i) === b.charCodeAt(i)) i++;
    return i - 2;
  }
  // first index in sorted `ids` whose id is >= `v`
  function lowerBound(ids, v) {
    let lo = 0, hi = ids.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ids[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
  }
  /** PURE: the sorted, de-duplicated version ids of a list. */
  function sortIds(ids) {
    return Array.from(new Set((ids || []).filter((v) => typeof v === "string" && FULL.test(v))))
      .sort();
  }
  // One digit past what it shares with its nearest neighbours, at least MIN_HEX. Not a version id: as is.
  function shortIn(ids, vid) {
    if (typeof vid !== "string" || !FULL.test(vid)) return vid == null ? "" : String(vid);
    if (!ids.length) return vid.slice(0, 2 + FALLBACK_HEX);
    const at = lowerBound(ids, vid);
    let need = 0;
    const prev = at - 1, next = ids[at] === vid ? at + 1 : at;
    if (prev >= 0) need = Math.max(need, common(ids[prev], vid));
    if (next < ids.length) need = Math.max(need, common(ids[next], vid));
    const hex = Math.min(vid.length - 2, Math.max(MIN_HEX, need + 1));
    return vid.slice(0, 2 + hex);
  }
  /** PURE: every id's short name -> Map(id -> name). */
  function shortest(ids) {
    const s = sortIds(ids);
    const out = new Map();
    s.forEach((v) => out.set(v, shortIn(s, v)));
    return out;
  }
  // -> {id}, {short: true} (fewer than MIN_HEX digits), {ambiguous: [ids]} or {unknown: true}. Never a guess.
  function resolveIn(ids, token) {
    if (typeof token !== "string" || !PARTIAL.test(token)) return { id: token };
    if (token.length - 2 < MIN_HEX) return { short: true };
    token = token.toLowerCase();
    const at = lowerBound(ids, token);
    const hits = [];
    for (let i = at; i < ids.length && ids[i].startsWith(token) && hits.length < 6; i++)
      hits.push(ids[i]);
    if (hits.length === 1) return { id: hits[0] };
    return hits.length ? { ambiguous: hits } : { unknown: true };
  }

  // The full id when text is exactly a short form of the containing element's data-vid, else null. A bookmark labelled
  // "v_dead" is never rewritten.
  function copyText(text, ctxVid) {
    const t = String(text == null ? "" : text).trim();
    if (!ctxVid || !FULL.test(ctxVid) || !/^v_[0-9a-f]{4,23}$/.test(t)) return null;
    return ctxVid.startsWith(t) ? ctxVid : null;
  }

  const API = { MIN_HEX, FALLBACK_HEX, sortIds, shortIn, shortest, resolveIn, copyText };

  // ---- the page's table (and the node default: no vindex) ---------------
  let IDS = [];
  let NAMES = new Map();
  // A new table can lengthen a name on screen: surfaces repaint on "kscope:vnames".
  API.index = (ids) => {
    const before = NAMES;
    IDS = sortIds(ids); NAMES = shortest(IDS);
    let moved = before.size !== NAMES.size;
    if (!moved) for (const [k, v] of NAMES) if (before.get(k) !== v) { moved = true; break; }
    if (moved && typeof document !== "undefined" && typeof CustomEvent === "function")
      document.dispatchEvent(new CustomEvent("kscope:vnames"));
  };
  API.short = (vid) => NAMES.get(vid) || shortIn(IDS, vid);
  API.resolve = (token) => resolveIn(IDS, token);
  API.size = () => IDS.length;

  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof window !== "undefined") window.KVName = API;
  // One copy handler: a selection that is exactly an element's short name copies its full id.
  if (typeof document !== "undefined" && document.addEventListener)
    document.addEventListener("copy", (e) => {
      try {
        const sel = window.getSelection ? window.getSelection() : null;
        if (!sel || !e.clipboardData) return;
        const n = sel.anchorNode;
        const el = n && (n.nodeType === 1 ? n : n.parentElement);
        const host = el && el.closest ? el.closest("[data-vid]") : null;
        const full = copyText(sel.toString(), host ? host.dataset.vid : null);
        if (!full) return;
        e.clipboardData.setData("text/plain", full);
        e.preventDefault();
      } catch (err) { /* the browser's own copy */ }
    });
})();
