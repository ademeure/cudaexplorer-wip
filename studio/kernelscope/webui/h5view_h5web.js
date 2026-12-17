"use strict";
// Sandboxed H5Web frame lifecycle: bundle fetch, Matrix settings sync, theme propagation, and seamless frame handoff.
(function () {
  let FILE, DS, TAB, VIEWS, esc, base, fetchRaw, followH5Web, focusBack, getLastFocus, getFocusAt;

  /**
   * Binds shared H5View state and callbacks into the H5Web frame part.
   * @param {Object} h Shared state snapshot and orchestrator callbacks.
   * @returns {void}
   */
  function bind(h) {
    ({ FILE, DS, TAB, VIEWS, esc, base, fetchRaw, followH5Web, focusBack, getLastFocus, getFocusAt } = h);
  }

  // @h5web/app, parsed by h5wasm, from torchgraph's local bundle only: the page's CSP runs no third-party script, so
  // there is no CDN to fall back on. The bundle builds code with Function() and compiles WebAssembly, which this page's
  // policy forbids, so it runs in the serve's H5Web frame (serve/csp.py H5WEB_FRAME): sandboxed in an opaque origin,
  // it reaches none of this page's storage or keys, and it fetches and loads nothing. The page
  // fetches the bundle and the file's bytes (GET /api/h5_raw) and hands both over by message; the frame says back which dataset is
  // selected (h5webSelection). The frame may save H5Web's exports and snapshots, copy a path and go full screen.
  // rec is the record of the frame on screen (h5webFrame), which takes each next row's open by message (mountH5Web).
  // next is a re-run's frame drawing under the one on screen (swapH5Web); vis is the visualization on screen. view is
  // the reader's view the frame on screen last told (its storage, dimension mapping and sliders, sidebar, Display or
  // Inspect, Matrix scroll, heatmap zoom and pan: csp.py H5WEB_FRAME_HTML). Every new frame opens with it, and it
  // outlives the frame, so a re-run or another file keeps the reader's settings the way H5Web's own storage would.
  const H5W = { libs: null, frame: null, rec: null, sel: null, vis: null, view: null, next: null, buf: null,
                bufFor: null };
  // H5Web's worker never deletes a file it opened (closing one only closes its HDF5 handle), so each file a frame
  // opens stays in that frame's memory until the frame goes. A frame that would hold more than this is replaced.
  const H5W_FRAME_BYTES = 256 * 1024 * 1024;
  // A re-run's frame that is drawing takes a newer view only in what a mounted H5Web follows: the visualization, mode,
  // sidebar, scroll and zoom. It reads its settings in storage and its dimension mapping and slider positions once,
  // as it opens (a slider keeps the position it mounted with), so a change in those rebuilds it (handoffH5Web). The
  // visualization picked is handed over by its tab, whose click stores it in that frame, so it alone never rebuilds.
  const viewKey = (v) => JSON.stringify(v || null);
  // the Matrix a frame shows (fr), or the one the reader has now (null), as {notation, width}
  const matrixKey = (fr) => {
    const m = fr ? fr.matrix : matrixFor();
    return m ? JSON.stringify([m.notation, m.width]) : "";
  };
  // the page writes the Matrix entry as each frame opens (matrixFor), so it never decides a rebuild either
  const openKey = (v) => {
    const st = Object.assign({}, v && v.storage);
    delete st["h5web:preferredVis"];
    delete st["h5web:matrix"];
    return JSON.stringify([st, (v && v.dims) || null]);
  };
  const H5W_FRAME = "h5web_frame.html";
  // H5Web's Matrix opens with the reader's notation and cell width, kept in two hidden settings (h5.h5webNotation,
  // h5.h5webCellWidth); the rest of H5Web's storage carries within the session in H5W.view. Numbers show exact until
  // the reader picks another notation. Exact writes a float32 as the double it widens to ("0.1" is
  // 0.10000000149011612), up to 25 characters ("-0.0000012345677760094986"), which H5Web's 120 px cells cut on both
  // sides, so while the notation is Exact and the reader has set no width the cells are EXACT_CELL_PX wide: 25
  // characters of H5Web's monospace cell font measure 271 px at the 18 px it uses maximised (241 px docked, at
  // 16 px), and 290 leaves about 10 px a side. The page writes H5Web's Matrix entry (h5web:matrix) as each frame
  // opens; H5Web throws away an entry of another version, so the version is read from the bundle the frame runs.
  const NOTATIONS = ["Auto", "Scientific", "Exact"];
  const EXACT_CELL_PX = 290;
  const parsed = (s) => { try { return JSON.parse(s); } catch (e) { return null; } };
  const setting = (id, dflt) => { try { return window.KSettings ? KSettings.get(id) : dflt; } catch (e) { return dflt; } };
  function matrixVersion(libs) {
    const m = libs && typeof libs.js === "string" ? /name:"h5web:matrix",version:(\d+)/.exec(libs.js) : null;
    return m ? +m[1] : null;
  }

  /**
   * Computes the Matrix notation and column width to open a new H5Web frame with.
   * @returns {{notation: string, width: (number|undefined), own: boolean, exact: number}}
   */
  function matrixFor() {
    const n = setting("h5.h5webNotation", ""), w = +setting("h5.h5webCellWidth", 0);
    const notation = NOTATIONS.includes(n) ? n : "Exact";
    return { notation, width: w > 0 ? w : notation === "Exact" ? EXACT_CELL_PX : undefined, own: !(w > 0),
             exact: EXACT_CELL_PX };
  }
  // A frame's report saves the notation if the reader changed it in that frame since it opened or last reported, so a
  // report that changed nothing (a scroll, a zoom) never writes, a reset is never undone, and between tabs the last
  // real change wins. It never saves the width: the frame changes that itself with the notation while the width is
  // the page's, and says on its own when the reader's hand set it (cellWidth).
  function matrixReport(fr, v) {
    const o = parsed(v.storage && v.storage["h5web:matrix"]);
    if (!fr.matrix || !o || !o.state || typeof o.state !== "object") return;
    const was = fr.matrix, n = NOTATIONS.includes(o.state.notation) ? o.state.notation : was.notation;
    fr.matrix = Object.assign({}, was, { notation: n });
    if (H5W.frame !== fr.f || !window.KSettings || n === was.notation) return;
    try { KSettings.set("h5.h5webNotation", n, "h5web"); } catch (e) { /* a page without the settings */ }
  }
  // The width the reader typed into H5Web's Cell width box, or null for its Reset (csp.py kscope-h5web-cellwidth):
  // their width, 0 after a reset, which leaves the width to the page again.
  function cellWidth(fr, w) {
    const width = Number.isFinite(w) && w > 0 ? w : 0;
    if (H5W.frame !== fr.f || !window.KSettings) return;
    try { KSettings.set("h5.h5webCellWidth", width, "h5web"); } catch (e) { /* a page without the settings */ }
  }

  /**
   * Fetches and caches the local @h5web/app JS and CSS bundle.
   * @returns {Promise<{js: string, css: string}>}
   */
  async function h5webLibs() {
    if (!H5W.libs) {
      const get = async (url) => {
        const r = await fetch(url);
        if (!r.ok) {
          let msg = "HTTP " + r.status;
          try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
          throw new Error(msg);
        }
        return r.text();
      };
      const p = H5W.libs = Promise.all([get("api/h5web/bundle.js"), get("api/h5web/bundle.css")])
        .then(([js, css]) => ({ js, css }));
      p.catch(() => { if (H5W.libs === p) H5W.libs = null; });
    }
    return H5W.libs;
  }

  // H5Web's dark mode, its stylesheet's prefers-color-scheme: dark block (an invert that keeps the colour maps' and
  // canvases' own colours), reads the frame's media, which follows the browser rather than the page. The page's theme
  // turns it on or off instead.
  function h5webCss(css) {
    const light = window.KSettings && KSettings.effectiveTone && KSettings.effectiveTone() === "light";
    return String(css).replace(/@media\s*\(\s*prefers-color-scheme\s*:\s*dark\s*\)/g,
                               light ? "@media not all" : "@media all");
  }
  // The pane's one theme signal: a theme or colour change, or a system one under the "system" theme. It hands every
  // open H5Web frame (the one on screen and a re-run's drawing under it) the stylesheet in the new theme, so each
  // changes in place and keeps its view, settings and focus (csp.py theme), and draws the Diff tab's error plots again
  // in the new colours (AccView.redraw). A frame not yet open takes the theme with its open.
  const retheme = () => {
    if (window.AccView && AccView.redraw) AccView.redraw();
    const libs = H5W.libs;
    if (!libs) return;
    libs.then((l) => {
      const css = h5webCss(l.css);
      [H5W.frame, H5W.next && H5W.next.f].forEach((f) => {
        if (f && f.isConnected && f.contentWindow) f.contentWindow.postMessage({ type: "theme", css }, "*");
      });
    }, () => {});
  };
  if (window.KSettings && KSettings.on) ["ui.theme", "ui.colors"].forEach(id => KSettings.on(id, retheme));
  const systemLight = window.matchMedia ? matchMedia("(prefers-color-scheme: light)") : null;
  if (systemLight && systemLight.addEventListener)
    systemLight.addEventListener("change", () => { if (KSettings.get("ui.theme") === "system") retheme(); });

  // Sends a frame the open it waits for (fr.want). Only the frame's first open carries the bundle, and only an open of
  // a file the frame does not hold carries bytes, a copy so the caller's buf stays whole.
  function sendOpen(fr, libs) {
    const { buf, filename, key, path, opts } = fr.want, first = !fr.buf;
    fr.want = null;
    const copy = buf === fr.buf ? null : buf.slice(0), version = matrixVersion(libs);
    if (copy) { fr.buf = buf; fr.held += copy.byteLength; }
    let view = opts.view, matrix = null;
    if (version != null) {
      matrix = matrixFor();
      fr.matrix = { notation: matrix.notation, width: matrix.width };
      const state = { notation: matrix.notation };
      if (matrix.width !== undefined) state.customCellWidth = matrix.width;
      view = Object.assign({}, view);
      view.storage = Object.assign({}, view.storage, { "h5web:matrix": JSON.stringify({ state, version }) });
    }
    fr.open = opts.seq;
    fr.f.contentWindow.postMessage(Object.assign({ type: "open", css: h5webCss(libs.css), filename: String(filename),
                                                   key: String(key), path: String(path) },
                                                 first ? { js: libs.js } : null, copy ? { buffer: copy } : null,
                                                 opts, { view, matrix }), "*", copy ? [copy] : []);
  }
  // A new H5Web frame for buf, an .h5 file's bytes, opened at path with the open's extra fields (opts). A frame that
  // cannot show the file says why in its own view. Its selection and view land on the returned record (sel, vis, view),
  // and fr.said(m) hears its other messages. A message naming an earlier open (csp.py H5WEB_FRAME_HTML) is the App
  // before this one speaking, so it is not heard.
  function h5webFrame(libs, buf, filename, key, path, opts, said) {
    const f = document.createElement("iframe");
    f.setAttribute("sandbox", "allow-scripts allow-downloads");
    // clipboard-write only where the browser lists it as a policy feature: Firefox does not gate it, and warns on the name
    f.setAttribute("allow", document.featurePolicy?.features().includes("clipboard-write") ? "clipboard-write; fullscreen"
                                                                                            : "fullscreen");
    f.setAttribute("aria-label", "H5Web");      // a title would show its tooltip under the pointer after each swap
    const fr = { f, sel: null, vis: null, view: null, off: null, done: null, matrix: null, said, buf: null, held: 0,
                 open: null, ready: false, failed: false, want: { buf, filename, key, path, opts } };
    const on = (ev) => {
      const m = ev.data;
      if (ev.source !== f.contentWindow || !m || typeof m !== "object") return;
      if (m.open !== undefined && m.open !== fr.open) return;
      if (m.type === "kscope-h5web-ready" && !fr.ready) {
        fr.ready = true;
        sendOpen(fr, libs);
      } else if (m.type === "kscope-h5web-unfocus") {
        // the frame gave back focus it took while opening: to where the reader was, or the control they pressed
        // when a repaint replaced it, else to the page
        const lastFocus = getLastFocus(), focusAt = getFocusAt();
        if (document.activeElement === f) {
          if (lastFocus && lastFocus.isConnected) lastFocus.focus({ preventScroll: true });
          else if (focusAt) focusBack(focusAt);
          if (document.activeElement === f) f.blur();
        }
      } else if (m.type === "kscope-h5web-selection") {
        fr.sel = typeof m.path === "string" ? m.path : null;
        fr.vis = typeof m.vis === "string" ? m.vis : null;
        // a dataset picked inside H5Web moves the header, the switch and the rows; a swap hands the frame drawing
        // underneath the newest view (handoffH5Web)
        if (H5W.frame === f) { H5W.sel = fr.sel; H5W.vis = fr.vis; followH5Web(fr.sel); }
      } else if (m.type === "kscope-h5web-cellwidth") {
        cellWidth(fr, m.width);
      } else if (m.type === "kscope-h5web-view") {
        const v = m.view && typeof m.view === "object" ? m.view : null;
        if (v) { fr.view = v; matrixReport(fr, v); }
        if (H5W.frame !== f) return;
        if (v) H5W.view = v;
        if (m.asked === true) handoffH5Web();       // its answer before a handoff
      } else fr.said(m);
    };
    window.addEventListener("message", on);
    fr.off = () => window.removeEventListener("message", on);
    f.src = H5W_FRAME;
    return fr;
  }
  // Readies the frame on screen in el for its next open: it stays out of sight over a wait line, and anything its App
  // says until that open is not heard. Answers false when there is no such frame to keep.
  function holdH5Web(el) {
    const fr = H5W.rec, f = H5W.frame;
    if (!fr || fr.failed || !f.isConnected || !el.contains(f)) return false;
    dropNextH5Web();
    fr.open = null;
    fr.sel = fr.vis = H5W.sel = H5W.vis = null;
    f.classList.add("h5w-hold");
    if (!f.parentElement.querySelector(".h5w-wait"))
      f.parentElement.insertAdjacentHTML("afterbegin", `<div class="h5-empty h5w-wait">${KElapsed.wait("loading H5Web…")}</div>`);
    return true;
  }

  /**
   * Mounts or reuses the sandboxed H5Web iframe in `el` for the given HDF5 buffer and dataset path.
   * @param {HTMLElement} el Host container element.
   * @param {{js: string, css: string}} libs Loaded H5Web bundle assets.
   * @param {ArrayBuffer} buf Raw HDF5 file bytes.
   * @param {string} filename Display filename.
   * @param {string} key Unique cache key for this file and dataset.
   * @param {string} initialPath Dataset path inside the HDF5 file.
   * @returns {void}
   */
  function mountH5Web(el, libs, buf, filename, key, initialPath) {
    let fr = H5W.rec && holdH5Web(el) && (H5W.rec.buf === buf || H5W.rec.held + buf.byteLength <= H5W_FRAME_BYTES)
      ? H5W.rec : null;
    const seq = fr ? fr.seq + 1 : 1, opts = { view: H5W.view, drawn: true, seq };
    const show = () => {
      clearTimeout(fr.timer);
      fr.f.classList.remove("h5w-hold");
      const wt = fr.f.parentElement && fr.f.parentElement.querySelector(".h5w-wait");
      if (wt) wt.remove();
    };
    const said = (m) => {
      if (m.type !== "kscope-h5web-drawn" || m.seq !== fr.seq) return;
      fr.failed = m.ok !== true;
      show();
    };
    if (fr) {
      fr.want = { buf, filename, key, path: initialPath, opts };
      fr.said = said;
      if (fr.ready) sendOpen(fr, libs);
    } else {
      const w = el.querySelector(".ks-wait"), start = w ? Number(w.dataset.waitStart) : undefined;
      unmountH5Web();
      el.innerHTML = `<div class="h5w-host"><div class="h5-empty h5w-wait">${KElapsed.wait("loading H5Web…", start)}` +
        `</div></div>`;
      fr = h5webFrame(libs, buf, filename, key, initialPath, opts, said);
      fr.f.classList.add("h5w-hold");
      H5W.frame = fr.f;
      H5W.rec = fr;
      el.querySelector(".h5w-host").appendChild(fr.f);
    }
    fr.seq = seq;
    clearTimeout(fr.timer);
    fr.timer = setTimeout(show, 5000);
  }

  /**
   * Renders a re-run's HDF5 buffer in a hidden background frame and swaps it in seamlessly once drawn.
   * @param {{js: string, css: string}} libs Loaded H5Web bundle assets.
   * @param {ArrayBuffer} buf Raw HDF5 file bytes.
   * @param {string} filename Display filename.
   * @param {string} key Unique cache key for this file and dataset.
   * @param {function((string|null)): string} pick Resolves the target dataset path from the current selection.
   * @param {function(): boolean} live Guard returning whether the request is still current.
   * @returns {Promise<boolean>}
   */
  function swapH5Web(libs, buf, filename, key, pick, live) {
    const host = H5W.frame && H5W.frame.isConnected ? H5W.frame.parentElement : null;
    dropNextH5Web();
    if (!host) return Promise.resolve(false);
    return new Promise((resolve) => {
      const start = (at, vis, view) => {
        const fr = h5webFrame(libs, buf, filename, key, at, { drawn: true, vis, view, seq: 1 }, (m) => {
          if (m.type !== "kscope-h5web-drawn" || H5W.next !== fr || m.seq !== fr.seq) return;
          if (m.ok !== true || !live()) { dropNextH5Web(); return; }
          // the frame on screen says its view now, so a change the reader made since its last word is kept: its
          // answer swaps this frame in or hands it the newer view first (handoffH5Web)
          fr.drawn = true;
          clearTimeout(fr.timer);
          // a frame that never answers is taken at the view it last reported
          fr.timer = setTimeout(() => { if (H5W.next === fr) handoffH5Web(); }, 1000);
          H5W.frame.contentWindow.postMessage({ type: "view?" }, "*");
        });
        fr.swap = () => {
          if (!live()) { dropNextH5Web(); return; }
          clearTimeout(fr.timer);
          H5W.next = null;
          if (H5W.rec) { clearTimeout(H5W.rec.timer); H5W.rec.off(); }
          if (H5W.frame) H5W.frame.remove();
          const wt = host.querySelector(".h5w-wait");      // a mounted frame still held (mountH5Web)
          if (wt) wt.remove();
          fr.f.classList.remove("h5w-next");
          H5W.frame = fr.f; H5W.rec = fr; H5W.sel = fr.sel; H5W.vis = fr.vis;
          resolve(true);
        };
        Object.assign(fr, { done: resolve, again: start, pick, at, vis, seq: 1, opened: openKey(view),
                            asked: viewKey(view) });
        dropLater(fr);
        fr.f.classList.add("h5w-next");
        H5W.next = fr;
        host.appendChild(fr.f);
      };
      start(pick(H5W.sel), H5W.vis || "", H5W.view);
    });
  }
  // The frame on screen answered before a handoff, so H5W.sel, vis and view are the reader's now. A re-run's frame
  // that drew another dataset, other settings or another mapping or slider position starts again (openKey); one that
  // drew another place it can still move to (scroll, zoom, sidebar, mode, visualization) is handed the newer view and
  // draws it; one that drew this view takes the old one's place.
  function handoffH5Web() {
    const n = H5W.next;
    if (!n || !n.drawn) return;
    const at = n.pick(H5W.sel), vis = H5W.vis || "", view = H5W.view;
    if (at !== n.at || openKey(view) !== n.opened) {
      H5W.next = null;
      clearTimeout(n.timer);
      n.off();
      n.f.remove();
      n.again(at, vis, view);
    } else if (vis !== n.vis || viewKey(view) !== n.asked || (n.matrix && matrixKey(n) !== matrixKey(null))) {
      // the Matrix as the reader has it now, which the frame sets in place (a change made while this frame drew)
      const matrix = matrixFor();
      n.matrix = { notation: matrix.notation, width: matrix.width };
      Object.assign(n, { drawn: false, seq: n.seq + 1, vis, asked: viewKey(view) });
      dropLater(n);
      n.f.contentWindow.postMessage({ type: "view", drawn: true, seq: n.seq, vis, view, matrix }, "*");
    } else n.swap();
  }
  // A re-run's frame that has not drawn after 60 s in view is dropped. A hidden page draws nothing (its frames get no
  // animation frames and late timers), so a run that lands there swaps in once the reader comes back.
  let SEEN_AT = 0;
  document.addEventListener("visibilitychange", () => { if (!document.hidden) SEEN_AT = performance.now(); });
  function dropLater(n) {
    clearTimeout(n.timer);
    const drop = () => {
      if (H5W.next !== n) return;
      const left = document.hidden ? 60000 : SEEN_AT + 60000 - performance.now();
      if (left > 0) n.timer = setTimeout(drop, left); else dropNextH5Web();
    };
    n.timer = setTimeout(drop, 60000);
  }
  function dropNextH5Web() {
    const n = H5W.next;
    if (!n) return;
    H5W.next = null;
    clearTimeout(n.timer);
    n.off();
    n.f.remove();
    n.done(false);
  }
  function unmountH5Web() {
    dropNextH5Web();
    if (H5W.rec) { clearTimeout(H5W.rec.timer); H5W.rec.off(); }
    if (H5W.frame) H5W.frame.remove();
    H5W.frame = H5W.rec = H5W.sel = H5W.vis = null;
  }

  /**
   * Loads the H5Web bundle and raw HDF5 bytes and mounts the viewer in `el`.
   * @param {HTMLElement} el View container element.
   * @returns {Promise<void>}
   */
  async function renderH5Web(el) {
    const v = VIEWS.begin(), file = FILE, ds = DS;
    // another tab, file or dataset picked meanwhile owns the view, so a late answer here paints nothing
    const gone = () => !v.live() || TAB !== "h5web" || file !== FILE || ds !== DS;
    if (!holdH5Web(el)) el.innerHTML = `<div class="h5-empty">${KElapsed.wait("loading H5Web…")}</div>`;
    let libs;
    try {
      libs = await h5webLibs();
    } catch (e) {
      if (gone()) return;
      el.innerHTML = `<div class="h5-empty">H5Web unavailable — this serve has no local ` +
          `bundle (torchgraph/torch_graph/h5web_bundle): ` +
          `${esc(String(e && e.message || e))}</div>`;
      return;
    }
    if (gone()) return;
    let buf = (H5W.bufFor === file) ? H5W.buf : null;
    if (!buf) {
      const d = await fetchRaw(file);
      if (gone()) return;
      if (!d.ok) { el.innerHTML = `<div class="h5-empty">Could not read this file: ${esc(d.error)}</div>`; return; }
      buf = d.buf;
      H5W.buf = buf;
      H5W.bufFor = file;
    }
    if (gone()) return;
    mountH5Web(el, libs, buf, base(file), file + ":" + ds, "/" + (ds || ""));
  }

  /**
   * Returns the dataset path currently selected inside the active H5Web frame, or null.
   * @returns {string|null}
   */
  function h5webSelection() {
    const p = H5W.frame && H5W.frame.isConnected && H5W.sel ? H5W.sel.replace(/^\//, "") : "";
    return p || null;
  }

  window.H5ViewH5Web = {
    bind, H5W, matrixVersion, matrixFor, matrixReport, cellWidth, h5webLibs, h5webCss,
    sendOpen, h5webFrame, holdH5Web, mountH5Web, swapH5Web, handoffH5Web, dropLater,
    dropNextH5Web, unmountH5Web, renderH5Web, h5webSelection,
  };
})();
