"use strict";
// Operations own monotonic starts. Every visible wait uses wait(), including its first paint.
(function () {
  const listeners = new Set(), clocks = new Map(), starts = new WeakMap(), firstPaint = new WeakMap();
  const loadingObservers = new WeakMap();
  let timer = null;
  const now = () => performance.now();
  const format = ms => (Math.floor(Math.max(0, Number(ms) || 0) / 100) / 10).toFixed(1) + " s";
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
  function idle() {
    if (!listeners.size && !clocks.size && timer != null) { clearInterval(timer); timer = null; }
  }
  function releaseFirstPaint(el) {
    if (!firstPaint.has(el)) return;
    cancelAnimationFrame(firstPaint.get(el)); firstPaint.delete(el);
  }
  function keepFirstReading(el) {
    releaseFirstPaint(el);
    if (typeof requestAnimationFrame !== "function") return;
    const id = requestAnimationFrame(() => { if (firstPaint.get(el) === id) firstPaint.delete(el); });
    firstPaint.set(el, id);
  }
  function update() {
    const at = now();
    clocks.forEach((start, el) => {
      if (!el.isConnected) { clocks.delete(el); releaseFirstPaint(el); return; }
      if (firstPaint.has(el)) return;
      const text = format(at - start);
      if (el.textContent !== text) el.textContent = text;
    });
    listeners.forEach(fn => fn());
    idle();
  }
  function wake() { if (timer == null) timer = setInterval(update, 100); }
  function subscribe(fn) { listeners.add(fn); wake(); return () => { listeners.delete(fn); idle(); }; }
  function stop(el) { clocks.delete(el); releaseFirstPaint(el); idle(); }
  function register(el, start, preserveInitial) {
    if (!el) return;
    el.classList.add("ks-elapsed"); clocks.set(el, start);
    if (!preserveInitial) el.textContent = format(now() - start);
    // A busy render may delay observation past a timer tick. Paint the emitted
    // reading once, then catch up from the original start without restarting it.
    keepFirstReading(el); wake();
  }
  function bind(el, start = now()) { register(el, start, false); }
  // Labels are HTML, as in the pane renderers. Dynamic plain text is escaped by the caller.
  // A one-shot wait starts here; owners that repaint or change steps pass their operation's start.
  function start(owner) {
    if (!starts.has(owner)) starts.set(owner, now());
    return starts.get(owner);
  }
  function wait(label, start = now(), options = {}) {
    if (options.clockHost) {
      if (options.labelHost && options.labelHost.textContent !== label) options.labelHost.textContent = label;
      if (clocks.get(options.clockHost) !== start) bind(options.clockHost, start);
      return;
    }
    return '<span class="ks-wait ' + (options.className || '') + '" data-wait-start="' + start + '"' +
      (options.title ? ' title="' + esc(options.title) + '"' : '') + '>' +
      (options.spinner === false ? '' : '<span class="ed-spin" aria-hidden="true"></span>') +
      '<span class="ks-wait-label ' + (options.labelClass || '') + '">' + label + '</span> ' +
      '<span class="ks-elapsed ' + (options.clockClass || '') + '" aria-hidden="true">' +
      (options.clockText ?? format(now() - start)) + '</span>' + (options.after || '') + '</span>';
  }
  // The same renderer for a persistent DOM slot. Its clock survives label changes and stops with ready content.
  function message(label, busy, start, options) { return busy ? wait(label, start, options) : label; }
  // A frame receives plain text and the host's monotonic timeline, then renders its own wait.
  function status(text, startedAt = now(), title) {
    return {text, kind: "busy", startedAt, timeOrigin: performance.timeOrigin, title};
  }
  function show(host, label, busy = false, start, options) {
    if (!host) return;
    const previous = host.querySelector?.(":scope > .ks-wait");
    const at = start ?? (previous ? Number(previous.dataset.waitStart) : now());
    if (label == null) {
      if (!busy) return;
      const template = document.createElement("template"); template.innerHTML = wait("", at, options);
      const wrapper = template.content.firstElementChild;
      wrapper.querySelector(".ks-wait-label").append(...host.childNodes);
      host.replaceChildren(wrapper);
    } else if (!busy && !/[&<>]/.test(label)) host.textContent = label;
    else host.innerHTML = busy && !label.includes('class="ks-wait ') ? wait(label, at, options) : label;
  }
  function loading(host, busy, label, start) {
    if (!host) return;
    const head = host.querySelector(":scope > h2");
    if (!head) return;
    let line = head.querySelector(".ks-progress-slot");
    if (!line && busy) {
      line = document.createElement("span"); line.className = "ks-progress-slot"; head.appendChild(line);
    }
    if (!line) return;
    line.classList.toggle("ks-loading-progress", !!busy);
    line.style.visibility = busy ? "visible" : "hidden";
    show(line, busy ? esc(label) + "…" : "", busy, start);
    if (host.id === "sassPane") {
      loadingObservers.get(head)?.disconnect(); loadingObservers.delete(head);
      if (busy) {
        const place = () => {
          const box = head.getBoundingClientRect();
          const title = head.querySelector(".pane-title").getBoundingClientRect();
          const core = head.querySelector(".tb-core")?.getBoundingClientRect();
          // the header's right end: the reference door (find is now one of the row's controls, not an end), the
          // settings gear and the window buttons
          const ends = [...head.querySelectorAll(":scope > .pane-help, .tb-more, .pane-winbtns")].filter(e => {
            const r = e.getBoundingClientRect(); return r.width > 0 && r.top < title.bottom && r.bottom > title.top; });
          const endOf = (list) => list.reduce((x, e) => Math.min(x, e.getBoundingClientRect().left), box.right - 8) - 6;
          let end = endOf(ends);
          const wait = line.querySelector(".ks-wait");
          const need = [...wait.children].reduce((width, e) => width + e.scrollWidth, 0) + 24;
          // a pane too narrow for the line before the door lays it over the door and the gear too, whole (a sliver of
          // the gear stayed at 800 px), since both belong to the listing that is loading; the window buttons stay
          if (end - title.right - 6 < need) {
            const win = ends.filter(e => e.matches(".pane-winbtns"));
            end = Math.max(endOf(win), ...ends.filter(e => !win.includes(e)).map(e => e.getBoundingClientRect().right));
          }
          const arch = head.querySelector("#sassArch")?.getBoundingClientRect();
          if (arch?.width && arch.left - title.right - 12 >= need) end = Math.min(end, arch.left - 6);
          // with room after the row the line stands there and covers no control
          const after = !!core && end - core.right - 6 >= need;
          // laid over the row, it stops before find, the row's last control, wherever it fits before it, so find
          // works while the listing loads (find is not in the header while it is in the drawer)
          const find = after ? null : head.querySelector("#sassFindSlot")?.getBoundingClientRect();
          if (find?.width && find.left - title.right - 12 >= need) end = Math.min(end, find.left - 6);
          const left = after ? core.right + 6 : title.right + 6;
          line.style.left = Math.max(0, left - box.left) + "px";
          line.style.right = Math.max(0, box.right - end) + "px";
          line.style.top = Math.max(0, (title.top + title.bottom) / 2 - box.top - head.clientTop - 12) + "px";
          line.style.bottom = "auto"; line.style.height = "24px";
        };
        place();
        if (typeof ResizeObserver !== "undefined") {
          const observer = new ResizeObserver(place); observer.observe(head); loadingObservers.set(head, observer);
        }
      }
    }
  }
  // Observe only clocks emitted by wait(). There is no spinner guessing or adoption of an unrelated operation.
  function scan(root) {
    if (!root.querySelectorAll) return;
    const nodes = [...root.querySelectorAll(".ks-wait")];
    if (root.matches?.(".ks-wait")) nodes.push(root);
    nodes.forEach(host => {
      const el = host.querySelector(":scope > .ks-elapsed"), start = Number(host.dataset.waitStart);
      if (el && clocks.get(el) !== start) register(el, start, true);
    });
  }
  if (typeof document !== "undefined" && typeof MutationObserver !== "undefined") {
    new MutationObserver(records => {
      const roots = new Set();
      records.forEach(r => { if (r.target.nodeType === 1 && !r.target.classList.contains("ks-elapsed")) roots.add(r.target); });
      roots.forEach(scan);
    }).observe(document.documentElement, { childList: true, subtree: true });
    scan(document);
  }
  const api = { now, start, format, subscribe, bind, stop, wait, show, loading, message, status, escape: esc };
  if (typeof window !== "undefined") window.KElapsed = api;
  else if (typeof globalThis !== "undefined") globalThis.KElapsed = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})();
