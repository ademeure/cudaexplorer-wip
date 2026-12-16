// A windowed row list for the instruction panes: a 26,000-row SASS pane painted whole is 64,000 DOM nodes and a 400 ms
// task. Only rows near the scrollport paint, between spacers, so the scrollbar measures the whole list. Heights are
// measured, never assumed (a guessed height breaks follow-scroll): unpainted rows use their kind's mean. Callers needing
// facts about a row read the data model, never the DOM. Lists of FULL_MAX rows or fewer paint whole.
(function () {
  "use strict";

  const PAD = 1;         // screens of overscan above and below the viewport
  const GUESS = 19;      // px per row until one of that kind is measured
  const BOOT = 120;      // rows in the first paint, before we can measure
  const FULL_MAX = 600;  // lists this short are painted whole
  const MEMO_MAX = 8000; // row-HTML strings kept

  const wins = new Map();      // host element -> window
  const paintCbs = [];

  function scrollBoxOf(el) {
    let b = el;
    while (b && b !== document.body && b.scrollHeight <= b.clientHeight)
      b = b.parentElement;
    return (!b || b === document.body) ? null : b;
  }

  function make(host, o) {
    const W = {
      host, o,
      count: o.count | 0,
      memo: new Map(),
      h: null,             // measured height per row (0 = not yet painted)
      off: null,           // prefix sums; off[i] = px above row i
      kindH: new Map(),    // kind -> {sum, n}
      dirty: true,
      lo: 0, hi: 0,
      full: false,
      box: null,
      onScroll: null, ro: null, raf: 0,
      sized: null,         // the host's border box when our last paint ended
    };
    W.h = new Float64Array(W.count);
    W.off = new Float64Array(W.count + 1);
    return W;
  }

  function kindOf(W, i) { return W.o.kind ? W.o.kind(i) : "row"; }

  function meanH(W, k) {
    const a = W.kindH.get(k);
    return a && a.n ? a.sum / a.n : GUESS;
  }
  function hOf(W, i) { return W.h[i] || meanH(W, kindOf(W, i)); }

  function layout(W) {
    if (!W.dirty) return;
    W.dirty = false;
    let s = 0;
    for (let i = 0; i < W.count; i++) { W.off[i] = s; s += hOf(W, i); }
    W.off[W.count] = s;
  }

  // first row whose band contains y (clamped to the list)
  function indexAt(W, y) {
    layout(W);
    if (y <= 0) return 0;
    if (y >= W.off[W.count]) return Math.max(0, W.count - 1);
    let lo = 0, hi = W.count - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (W.off[mid] <= y) lo = mid; else hi = mid - 1;
    }
    return lo;
  }

  function rowHtml(W, i) {
    let s = W.memo.get(i);
    if (s === undefined) {
      s = W.o.html(i);
      if (W.memo.size >= MEMO_MAX) W.memo.clear();
      W.memo.set(i, s);
    }
    return s;
  }

  // offsetTop deltas, not bounding heights: a margin belongs to the row that carries it. A re-measured row replaces its
  // old sample, so a font change re-teaches the unseen rows.
  function measure(W, els) {
    let moved = false;
    for (let k = 0; k < els.length; k++) {
      const i = W.lo + k;
      const next = els[k + 1];
      const px = next ? next.offsetTop - els[k].offsetTop : els[k].offsetHeight;
      if (!(px > 0)) continue;          // a hidden pane lays nothing out
      if (Math.abs(px - hOf(W, i)) > 0.5) moved = true;
      const old = W.h[i];
      if (old !== px) {
        const key = kindOf(W, i);
        const a = W.kindH.get(key) || { sum: 0, n: 0 };
        if (old) a.sum -= old; else a.n++;
        a.sum += px; W.kindH.set(key, a);
      }
      W.h[i] = px;
    }
    if (moved) W.dirty = true;
  }

  function pads(W) {
    const a = W.host.firstElementChild, b = W.host.lastElementChild;
    return [a && a.classList.contains("rw-pad") ? a : null,
            b && b !== a && b.classList.contains("rw-pad") ? b : null];
  }

  // The reader's place, which a repaint puts back; null when no row is on screen.
  function onScreen(W) {
    if (W.full || !W.box) return null;
    const bt = W.box.getBoundingClientRect().top;
    let k = W.lo;
    for (let n = W.host.firstElementChild; n; n = n.nextElementSibling) {
      if (n.classList.contains("rw-pad")) continue;
      const r = n.getBoundingClientRect();
      if (r.bottom > bt) return r.height > 0 ? { i: k, y: r.top - bt } : null;
      k++;
    }
    return null;
  }

  function paint(W, lo, hi) {
    layout(W);
    const seen = onScreen(W);
    W.lo = lo; W.hi = hi;
    const was = W.off[lo];              // where this band started, before we
    const wasEnd = W.box &&             // measured what the browser laid out
      W.box.scrollTop + W.box.clientHeight >= W.box.scrollHeight - 2;
    let html = W.full ? "" : `<div class="rw-pad" style="height:${was}px"></div>`;
    for (let i = lo; i < hi; i++) html += rowHtml(W, i);
    if (!W.full)
      html += `<div class="rw-pad" style="height:` +
        `${Math.max(0, W.off[W.count] - W.off[hi])}px"></div>`;
    W.host.innerHTML = html;
    const els = [];
    for (let n = W.host.firstElementChild; n; n = n.nextElementSibling)
      if (!n.classList.contains("rw-pad")) els.push(n);
    measure(W, els);
    // Estimates differ from real rows (19, 20 and 24 px in one pane), so rewrite the spacers from corrected offsets and
    // shift the scroll by the same amount: the rows on screen do not move, and a reader at the end stays there.
    if (!W.full && W.dirty) {
      layout(W);
      const [a, b] = pads(W);
      if (a) a.style.height = W.off[lo] + "px";
      if (b) b.style.height = Math.max(0, W.off[W.count] - W.off[hi]) + "px";
      if (W.box) {
        if (wasEnd) W.box.scrollTop = W.box.scrollHeight - W.box.clientHeight;
        else if (!putBack(W, seen, els, lo, hi) && W.off[lo] !== was)
          W.box.scrollTop += W.off[lo] - was;
      }
    }
    for (const cb of paintCbs) {
      try { cb(W.host, lo, hi); } catch (e) { /* one pane's pass failed */ }
    }
    const r = W.host.getBoundingClientRect();
    W.sized = { w: r.width, h: r.height };
  }

  // Rows between the band's start and the seen row may be re-measured too, so anchor on the seen row itself.
  function putBack(W, seen, els, lo, hi) {
    if (!seen || seen.i < lo || seen.i >= hi) return false;
    const el = els[seen.i - lo];
    if (!el) return false;
    const dy = el.getBoundingClientRect().top - W.box.getBoundingClientRect().top - seen.y;
    if (Math.abs(dy) >= 0.5) W.box.scrollTop += dy;
    return true;
  }

  // The band the scrollport needs right now.
  function want(W) {
    const box = W.box || (W.box = scrollBoxOf(W.host));
    if (!box) return [0, Math.min(W.count, BOOT)];
    const hr = W.host.getBoundingClientRect(), br = box.getBoundingClientRect();
    const top = br.top - hr.top;            // viewport top, host-relative
    const vh = box.clientHeight || 400;
    const lo = indexAt(W, top - vh * PAD);
    const hi = Math.min(W.count, indexAt(W, top + vh * (1 + PAD)) + 2);
    return [lo, hi];
  }

  // A view replacing #sass wholesale leaves this window on a box it no longer owns. The pads are the ownership mark.
  function owns(W) {
    if (W.full || !W.host.firstElementChild) return true;
    const [a, b] = pads(W);
    return !!(a && b);
  }

  function sync(W, force) {
    if (W.full) { if (force) paint(W, 0, W.count); return; }
    if (!owns(W)) { unwire(W); wins.delete(W.host); return; }
    // A pane hidden at mount had no scroll box and measured nothing: look again on every sync.
    if (!W.onScroll) { wire(W); force = W.onScroll || force; }
    const [lo, hi] = want(W);
    if (!force && lo >= W.lo && hi <= W.hi) return;
    paint(W, lo, hi);
  }

  // A resize is the only notice of a reveal or a code-font change, and both need a paint even with the band unchanged.
  function schedule(W, force) {
    if (force) W.forced = true;
    if (W.raf) return;
    W.raf = requestAnimationFrame(() => {
      W.raf = 0;
      const f = W.forced; W.forced = false;
      sync(W, f);
    });
  }

  function wire(W) {
    // Observed even with no scroll box: its resize is how a reveal arrives.
    if (!W.ro && window.ResizeObserver) {
      // Our own paint's size is not news: repainting for it chased the observer every frame at the end of a long listing.
      W.ro = new ResizeObserver((entries) => {
        const ours = entries.every((e) => {
          const b = e.target === W.host && e.borderBoxSize && e.borderBoxSize[0];
          return !!(b && W.sized && Math.abs(b.inlineSize - W.sized.w) < 0.5 &&
                    Math.abs(b.blockSize - W.sized.h) < 0.5);
        });
        if (!ours) schedule(W, true);
      });
      W.ro.observe(W.host, { box: "border-box" });
    }
    W.box = scrollBoxOf(W.host);
    if (!W.box || W.onScroll) return;
    W.onScroll = () => schedule(W);
    W.box.addEventListener("scroll", W.onScroll, { passive: true });
    if (W.ro) W.ro.observe(W.box);
  }

  function unwire(W) {
    if (W.onScroll && W.box) W.box.removeEventListener("scroll", W.onScroll);
    if (W.ro) W.ro.disconnect();
    if (W.raf) cancelAnimationFrame(W.raf);
    W.onScroll = W.ro = null; W.raf = 0;
  }

  // ------------------------------------------------------------- controller
  function ctl(W) {
    return {
      get count() { return W.count; },
      get windowed() { return !W.full; },
      rendered: () => [W.lo, W.hi],
      top: (i) => { layout(W); return W.off[Math.max(0, Math.min(i, W.count))]; },
      height: () => { layout(W); return W.off[W.count]; },
      // The element for row i.  `reveal` paints the band that holds it first.
      at(i, reveal) {
        if (!(i >= 0 && i < W.count)) return null;
        if (reveal && (i < W.lo || i >= W.hi)) {
          const vh = (W.box && W.box.clientHeight) || 400;
          layout(W);
          const lo = indexAt(W, W.off[i] - vh * PAD);
          const hi = Math.min(W.count, indexAt(W, W.off[i] + vh * (1 + PAD)) + 2);
          paint(W, lo, hi);
        }
        if (i < W.lo || i >= W.hi) return null;
        let n = W.host.firstElementChild, k = W.lo;
        for (; n; n = n.nextElementSibling) {
          if (n.classList.contains("rw-pad")) continue;
          if (k === i) return n;
          k++;
        }
        return null;
      },
      // Unlike a [data-i] query it also finds a label row.
      atRow(k, reveal) {
        const i = W.o.itemOf ? W.o.itemOf(k) : k;
        return i >= 0 ? this.at(i, reveal) : null;
      },
      // An item index and a data-i index differ where label rows exist; itemOf maps between them.
      reveal(k) {
        const i = W.o.itemOf ? W.o.itemOf(k) : k;
        if (i >= 0) this.at(i, true);
      },
      // Drop the cached HTML of row i (or of every row) and repaint.
      invalidate(i) {
        if (i == null) W.memo.clear(); else W.memo.delete(i);
        sync(W, true);
      },
      // Drop the cached HTML and leave the rows on screen alone: their caller updated them in place, and a repaint
      // would rebuild them (a frame with no rows). Rows scrolled in later are drawn afresh.
      forget(i) {
        if (i == null) W.memo.clear(); else W.memo.delete(i);
      },
      refresh: () => sync(W, true),
      destroy() { unwire(W); wins.delete(W.host); },
    };
  }

  // keep (default true) restores the scroll. Measured heights carry over (they belong to the layout), or the same
  // scrollTop lands on another row and the pane twitches on every apply; row HTML does not.
  function mount(host, o) {
    const old = wins.get(host);
    const keep = old && o.keep !== false;
    const keepTop = keep && old.box ? old.box.scrollTop : null;
    if (old) unwire(old);
    const W = make(host, o);
    if (keep) {
      W.kindH = old.kindH;
      if (old.count === W.count) { W.h = old.h; W.dirty = true; }
    }
    wins.set(host, W);
    W.full = W.count <= FULL_MAX;
    if (W.full) { paint(W, 0, W.count); return ctl(W); }
    paint(W, 0, Math.min(W.count, BOOT));    // bootstrap: learn a row height
    wire(W);
    // keep:false must start at the top: the scroll box is an ancestor and would hold the old function's position.
    if (W.box) W.box.scrollTop = keepTop != null ? keepTop : 0;
    sync(W, true);
    return ctl(W);
  }

  function of(host) {
    const W = wins.get(host);
    return W ? ctl(W) : null;
  }

  // An off-window row cannot be lit, and follow-scroll needs a target. skip: the pane under the mouse, never yanked.
  function revealPart(p, skip) {
    wins.forEach((W) => {
      if (W.full || !W.o.locate) return;
      if (skip && (W.host === skip || skip.contains(W.host))) return;
      const i = W.o.locate(p);
      if (i >= 0 && (i < W.lo || i >= W.hi)) ctl(W).at(i, true);
    });
  }

  // A new font size or line height makes every measured height stale: drop them, repaint and learn again. Row HTML stays.
  function remeasure(host, i) {
    const W = wins.get(host);
    if (!W) return null;
    if (!W.full) {
      W.h = new Float64Array(W.count);
      W.kindH = new Map();
      W.dirty = true;
      if (i != null && i >= 0 && i < W.count) {
        const vh = (W.box && W.box.clientHeight) || 400;
        layout(W);
        const lo = indexAt(W, W.off[i] - vh * PAD);
        const hi = Math.min(W.count, indexAt(W, W.off[i] + vh * (1 + PAD)) + 2);
        paint(W, lo, hi);
      } else sync(W, true);
    }
    return ctl(W);
  }
  // every window but those in `skip` (a Set of hosts the caller re-anchored)
  function remeasureAll(skip) { wins.forEach((W, host) => { if (!skip || !skip.has(host)) remeasure(host); }); }

  // A window that keeps listening paints over whatever replaced its rows.
  function release(host) {
    const W = wins.get(host);
    if (W) { unwire(W); wins.delete(host); }
  }

  // A view painting its own rows (sassblocks.js) runs the same subscribers, or a re-render leaves a selection on rows that no longer show it.
  function painted(host) {
    for (const cb of paintCbs) {
      try { cb(host); } catch (e) { /* one pane's pass failed */ }
    }
  }

  window.RowWin = {
    mount, of, release, revealPart, scrollBoxOf, remeasure, remeasureAll,
    onPaint: (cb) => { paintCbs.push(cb); },
    painted,
    // tests + console: which panes are windowed, and how much they hold
    state: () => [...wins.entries()].map(([h, W]) =>
      ({ id: h.id, count: W.count, lo: W.lo, hi: W.hi, full: W.full })),
  };
})();
