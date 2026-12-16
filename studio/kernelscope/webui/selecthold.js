"use strict";
// window.KHold: an open <select> list is never repainted under the reader (docs/CHROME.md "Open lists hold
// repaints"). A repaint that replaces, re-fills, disables or re-values a select while its list is open closes the
// list and drops the pick: every browser closes it when the element goes, Chrome when it is disabled, and Chrome on
// macOS (a native menu) on any change to its options. A painter that runs on a timer, a probe or an event asks
// KHold.defer(root, key, paint) first: with an open list inside root it keeps the newest paint per key, runs it once
// the list closes and returns true; otherwise it returns false and the painter paints now.
(function () {
  const pending = new Map();         // key -> the newest deferred paint
  let held = null, timer = 0;
  // :open is exact (Chrome 133+). Without it, a focused select is open from a press or a key on it until its change,
  // a key that shuts a list (Escape, Enter, Tab) or the pointer moving over the page: an open native list takes the
  // moves, so the page sees one only once it closed (a menu that ate the Escape).
  let opened = null, at = null;
  const SHUT = new Set(["Escape", "Enter", "Tab"]);
  const isSel = (el) => !!el && el.tagName === "SELECT";
  document.addEventListener("change", (e) => { if (e.target === opened) opened = null; }, true);
  document.addEventListener("mousedown", (e) => {
    opened = isSel(e.target) ? e.target : null; at = [e.clientX, e.clientY]; }, true);
  document.addEventListener("keydown", (e) => {
    if (isSel(e.target)) { opened = SHUT.has(e.key) ? null : e.target; at = null; } }, true);
  // a press's own jitter is not a move; after a key, any move is
  document.addEventListener("mousemove", (e) => {
    if (opened && (!at || Math.abs(e.clientX - at[0]) + Math.abs(e.clientY - at[1]) > 4)) opened = null; }, true);
  function isOpen(sel) {
    try { return sel.matches(":open"); } catch (e) { return document.activeElement === sel && opened === sel; }
  }
  // root: an element or a list of them (a painter that draws in two places)
  function openIn(root) {
    const a = document.activeElement;
    if (!a || a.tagName !== "SELECT") return null;
    const roots = Array.isArray(root) ? root : [root];
    if (!roots.some((r) => r && r.contains(a))) return null;
    return isOpen(a) ? a : null;
  }
  // A closed list fires nothing (Esc, a press outside), so the hold looks a few times a second while it lasts.
  function flush() {
    if (held && held.isConnected && isOpen(held)) return;
    clearInterval(timer);
    timer = 0; held = null;
    const paints = [...pending.values()];
    pending.clear();
    for (const paint of paints) {
      try { paint(); } catch (e) { console.error(e); }
    }
  }
  function defer(root, key, paint) {
    const sel = openIn(root);
    // painting now supersedes a held paint of the same key (it could be about an older state)
    if (!sel) { pending.delete(key); return false; }
    pending.set(key, paint);
    held = sel;
    if (!timer) timer = setInterval(flush, 120);
    return true;
  }
  window.KHold = { defer, openIn, pending: () => pending.size };
})();
