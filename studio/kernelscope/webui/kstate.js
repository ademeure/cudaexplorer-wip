// Copyright (c) 2026 Aroun Demeure
"use strict";
// window.KState: CSP-safe reactive signals, rAF-coalesced scheduler, KHold-aware keyed DOM reconciler,
// and delegated data-ks-act event dispatcher.
(function () {
  const root = typeof window !== "undefined" ? window : globalThis;
  const TRACK = [];
  const PENDING = new Map();
  let rafId = 0;

  function schedule(key, fn) {
    PENDING.set(key, fn);
    if (rafId) return;
    const run = () => {
      rafId = 0;
      const jobs = [...PENDING.values()];
      PENDING.clear();
      for (const job of jobs) job();
    };
    if (typeof requestAnimationFrame === "function") rafId = requestAnimationFrame(run);
    else {
      rafId = 1;
      queueMicrotask(run);
    }
  }

  function flush() {
    if (rafId && typeof cancelAnimationFrame === "function") cancelAnimationFrame(rafId);
    rafId = 0;
    const jobs = [...PENDING.values()];
    PENDING.clear();
    for (const job of jobs) job();
  }

  function signal(initial, eq) {
    let val = initial;
    const same = eq || Object.is;
    const subs = new Set();
    const read = () => {
      const top = TRACK[TRACK.length - 1];
      if (top) top.add(read);
      return val;
    };
    read.peek = () => val;
    read.set = (next) => {
      const v = typeof next === "function" ? next(val) : next;
      if (same(val, v)) return false;
      val = v;
      for (const fn of [...subs]) fn(val);
      return true;
    };
    read.on = (fn) => {
      subs.add(fn);
      return () => subs.delete(fn);
    };
    read._subs = subs;
    return read;
  }

  function computed(fn, eq) {
    const out = signal(undefined, eq);
    let unsubs = [];
    const recompute = () => {
      unsubs.forEach((u) => u());
      const deps = new Set();
      TRACK.push(deps);
      try { out.set(fn()); } finally { TRACK.pop(); }
      unsubs = [...deps].map((d) => d.on(recompute));
    };
    recompute();
    out.dispose = () => { unsubs.forEach((u) => u()); unsubs = []; };
    return out;
  }

  function effect(fn) {
    let dead = false, unsubs = [];
    const run = () => {
      if (dead) return;
      unsubs.forEach((u) => u());
      const deps = new Set();
      TRACK.push(deps);
      try { fn(); } finally { TRACK.pop(); }
      unsubs = [...deps].map((d) => d.on(() => schedule(run, run)));
    };
    run();
    return () => { dead = true; unsubs.forEach((u) => u()); unsubs = []; };
  }

  function holdCheck(container, opts) {
    const H = root.KHold;
    const hr = (opts && opts.holdRoot) || container;
    if (!H || typeof H.openIn !== "function" || !H.openIn(hr)) return false;
    H.defer(hr, (opts && opts.holdKey) || container, opts.retry);
    return true;
  }

  function reconcile(container, items, opts) {
    if (!container) return false;
    if (holdCheck(container, { holdRoot: opts.holdRoot, holdKey: opts.holdKey,
        retry: () => reconcile(container, items, opts) })) return false;
    const keyFn = opts.key || ((it, i) => (it && it.key != null ? String(it.key) : String(i)));
    const prev = new Map();
    for (const child of [...container.children]) {
      const k = child.dataset && child.dataset.ksKey;
      if (k != null) prev.set(k, child);
      else child.remove();
    }
    if (!items.length) {
      for (const el of prev.values()) el.remove();
      if (opts.emptyHtml != null) container.innerHTML = opts.emptyHtml;
      return true;
    }
    const used = new Set();
    let cursor = container.firstElementChild;
    for (let i = 0; i < items.length; i++) {
      const item = items[i], k = String(keyFn(item, i));
      used.add(k);
      let el = prev.get(k);
      if (!el) {
        el = opts.create(item, i);
        if (el && el.dataset) el.dataset.ksKey = k;
      } else if (opts.update) {
        opts.update(el, item, i);
      }
      if (!el) continue;
      if (el !== cursor) container.insertBefore(el, cursor);
      else cursor = cursor.nextElementSibling;
    }
    for (const [k, el] of prev) if (!used.has(k)) el.remove();
    return true;
  }

  function syncAttrs(cur, next) {
    for (const a of [...cur.attributes]) {
      if (!next.hasAttribute(a.name)) cur.removeAttribute(a.name);
    }
    for (const a of [...next.attributes]) {
      if (cur.getAttribute(a.name) !== a.value) cur.setAttribute(a.name, a.value);
    }
    if (cur.tagName === "INPUT" || cur.tagName === "TEXTAREA") {
      if (typeof document === "undefined" || document.activeElement !== cur) {
        if ("checked" in next && cur.checked !== next.checked) cur.checked = next.checked;
        if ("value" in next && cur.value !== next.value) cur.value = next.value;
      }
    }
  }

  function patchNode(cur, next) {
    if (!cur || !next || cur.tagName !== next.tagName) return false;
    syncAttrs(cur, next);
    if (cur.tagName === "SELECT") {
      if (root.KHold && root.KHold.openIn && root.KHold.openIn(cur)) return true;
      const curOpts = new Map([...cur.children].map((o, i) => [o.tagName + ":" + (o.value ?? i), o]));
      let cursor = cur.firstElementChild;
      const used = new Set();
      [...next.children].forEach((nOpt, i) => {
        const k = nOpt.tagName + ":" + (nOpt.value ?? i);
        used.add(k);
        let el = curOpts.get(k);
        if (!el) el = nOpt.cloneNode(true);
        else { syncAttrs(el, nOpt); if (el.textContent !== nOpt.textContent) el.textContent = nOpt.textContent; }
        if (el !== cursor) cur.insertBefore(el, cursor);
        else cursor = cursor.nextElementSibling;
      });
      for (const [k, el] of curOpts) if (!used.has(k)) el.remove();
      if (cur.value !== next.value) cur.value = next.value;
      return true;
    }
    const nextHtml = next.innerHTML;
    if (cur.innerHTML !== nextHtml) patchChildren(cur, next);
    return true;
  }

  const nodeKey = (el, idx) => (el.dataset && el.dataset.ksKey) || el.id || (el.tagName + "#" + idx);

  // The markup of an element or of patchHtml's template fragment, which has no innerHTML of its own: reading it
  // there gave `undefined`, and an emptied container then showed the word "undefined".
  function htmlOf(node) {
    if (node.innerHTML !== undefined) return node.innerHTML;
    const tpl = document.createElement("template");
    tpl.content.appendChild(node.cloneNode(true));
    return tpl.innerHTML;
  }

  function patchChildren(curParent, nextParent) {
    const prev = new Map();
    [...curParent.children].forEach((el, i) => prev.set(nodeKey(el, i), el));
    const hasKeys = [...nextParent.children].some((el) => el.id || (el.dataset && el.dataset.ksKey));
    if (!hasKeys && !curParent.querySelector("select")) {
      const html = htmlOf(nextParent);
      if (curParent.innerHTML !== html) curParent.innerHTML = html;
      return;
    }
    let cursor = curParent.firstElementChild;
    const used = new Set();
    [...nextParent.children].forEach((nEl, i) => {
      const k = nodeKey(nEl, i);
      used.add(k);
      let cEl = prev.get(k);
      if (!cEl || !patchNode(cEl, nEl)) {
        const rep = nEl.cloneNode(true);
        curParent.insertBefore(rep, cursor);
        if (cEl && cEl.parentNode === curParent) cEl.remove();
      } else {
        if (cEl !== cursor) curParent.insertBefore(cEl, cursor);
        else cursor = cursor.nextElementSibling;
      }
    });
    for (const [k, el] of prev) if (!used.has(k)) el.remove();
  }

  function patchHtml(container, html, opts) {
    if (!container) return false;
    if (holdCheck(container, { holdRoot: opts && opts.holdRoot, holdKey: opts && opts.holdKey,
        retry: () => patchHtml(container, html, opts) })) return false;
    if (typeof document === "undefined" || typeof document.createElement !== "function") {
      container.innerHTML = html;
      return true;
    }
    const tpl = document.createElement("template");
    tpl.innerHTML = String(html || "");
    if (!tpl.content) { container.innerHTML = String(html || ""); return true; }
    patchChildren(container, tpl.content);
    return true;
  }

  const WIRED = new WeakMap();
  function delegate(el, handlers, events) {
    if (!el || !el.addEventListener) return;
    let seen = WIRED.get(el);
    if (!seen) WIRED.set(el, (seen = new Set()));
    for (const ev of events || ["click", "change"]) {
      if (seen.has(ev)) continue;
      seen.add(ev);
      el.addEventListener(ev, (e) => {
        const t = e.target && e.target.closest ? e.target.closest("[data-ks-act]") : null;
        if (!t || !el.contains(t)) return;
        const fn = handlers[t.dataset.ksAct];
        if (typeof fn === "function") fn(t, e);
      });
    }
  }

  const KState = { signal, computed, effect, schedule, flush, reconcile, patchHtml, delegate };
  root.KState = KState;
  if (typeof module === "object" && module.exports) module.exports = KState;
})();
