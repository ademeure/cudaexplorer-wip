"""The Content-Security-Policy on every serve response (byo-modal, "Page hardening").

The page runs only scripts this serve sent as files: no inline script, no inline handler, no eval, and it talks only to
itself and to ``https://*.modal.run`` (the person's KernelBox). Styles may be inline, because Monaco
writes its own ``<style>`` elements and the page's markup strings carry ``style`` attributes; a style
cannot run code. The ISA viewer this serve advertises (``KSCOPE_ISA_VIEWER_URL``) may be framed and
asked, because the atlas pane embeds it. A serve that advertises none admits, for a page it serves on a loopback
host, the viewer's own default address on that computer (``LOCAL_VIEWER``), which the page looks for there
(``webui/panes_sass.js``).

Two kinds of document are not the app:

- An HTML report under ``/data/`` or ``/reports/`` (numscope writes them with inline scripts) runs in a
  sandbox with an opaque origin, so its scripts work but never reach this origin's storage or its API. The
  path is matched as the routes read it (decoded, with ``//`` and ``.`` folded), so no other spelling of a
  report's path gets the app's policy instead.
- The report frame (``REPORT_FRAME_PATH``) is where a page shows a report it holds as HTML: a ``srcdoc``
  frame would take the app's policy and run none of the report's scripts, so the page loads this frame,
  which has the report policy (and may be framed by this origin), and hands it the report's HTML by message.
- The H5Web frame (``H5WEB_FRAME_PATH``) is where the page shows an .h5 file in H5Web (``webui/h5view.js:mountH5Web``).
  H5Web's bundle builds code with ``Function()`` and compiles WebAssembly, which the app's policy forbids, so it runs
  here instead, under ``H5WEB_FRAME``: sandboxed in an opaque origin, so it reaches none of the page's storage, keys or
  My Modal GPU link, and allowed to fetch or load nothing, so the page hands it the bundle and the file's bytes by
  message. A navigation of the frame is held to the page's own ``frame-src``, so it can only reach this serve, which
  answers it into the same sandbox. It may save a download (H5Web's exports and snapshots). Its one inline script,
  the bootstrap, is named by its sha256.
- The page shell's own scripts run from packs (``shellpack.py``), most as code of the pack itself and those that
  declare global names each as an inline ``<script>`` the pack puts in, and an inline script after each pack's tag
  puts the files in one by one should the pack not run to its end (``shellpack.FALLBACK``),
  so the shell's policy names each one by its sha256 and still runs nothing else.

The app's policy runs any script this serve sends with a script type, so no file under ``/data/`` or ``/reports/``
goes out as one: a pack import lays a project's files as the pack holds them, and a report folder holds what a
capture wrote. :func:`download_only` names those files, the stylesheets there with them (the app takes a stylesheet
the same way, and no page of the studio links one from there), and a project's pages (HTML and every XML type), and
the static routes send each as ``application/octet-stream`` with ``Content-Disposition: attachment``
(handler.py:send_head). A report's own page and an item's pages keep their types and run under the report policy
above.
"""
from __future__ import annotations

import base64
import hashlib
import re
import posixpath
from typing import Iterable
from urllib.parse import unquote, urlsplit

from .principal import LOOPBACK_HOSTS, host_of

_APP = ("default-src 'self'; script-src 'self'{hashes}; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; font-src 'self' data:; media-src 'self'; worker-src 'self' blob:; "
        "connect-src 'self' https://*.modal.run{viewer}; frame-src 'self'{viewer}; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
REPORT = ("sandbox allow-scripts allow-popups allow-downloads; default-src 'none'; script-src 'unsafe-inline'; "
          "style-src 'unsafe-inline'; img-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'; "
          "frame-ancestors 'none'")
_REPORT_DIRS = ("/data", "/reports")
REPORT_FRAME_PATH = "/report_frame.html"
REPORT_FRAME = REPORT.replace("frame-ancestors 'none'", "frame-ancestors 'self'")
# The frame takes one message from the page that framed it, the report's HTML, and becomes that document; its own
# policy (REPORT_FRAME) stays, so the report's inline scripts run in its opaque origin.
REPORT_FRAME_HTML = b"""<!doctype html><html><head><meta charset="utf-8"><title>Report</title></head><body><script>
var done = false;
addEventListener("message", function (e) {
  if (done || e.source !== parent || typeof e.data !== "string") return;
  done = true;
  document.open(); document.write(e.data); document.close();
});
parent.postMessage("kscope-report-frame-ready", "*");
</script></body></html>
"""
_INLINE_SCRIPT = re.compile(rb"<script>(.*?)</script>", re.S)
H5WEB_FRAME_PATH = "/h5web_frame.html"
# The frame takes an open message from the page that framed it, {type: "open", js, css, buffer, filename, key, path,
# view}: it runs the bundle's text, shows the file's bytes from the buffer, and from then on tells the page which
# dataset is selected and which visualization shows it ({type: "kscope-h5web-selection", path, vis}). It takes later
# opens too, so following one H5 row to the next costs no new bundle evaluation or WebAssembly compile
# (h5view.js:mountH5Web). A later open leaves out js, and leaves out buffer when the file is the one the frame holds, so
# H5Web keeps that file parsed and only its App starts again. Each message after an open names that open's seq, as
# open, so the page can tell what the App before it said. An open that also
# says {drawn: true, vis, seq} picks that visualization and says {type: "kscope-h5web-drawn", ok: true, seq} once the
# dataset is drawn at the view and nothing loads, so the page can put this frame in place of the one before it
# (h5view.js:swapH5Web), or ok: false when H5Web could not start. Until then the page may send it a newer view of the
# same dataset at the same settings and mapping ({type: "view", drawn: true, vis, view, seq}). It takes what a mounted
# H5Web follows (the visualization, mode, sidebar, scroll and camera), leaves its storage and dims as they opened, and
# says drawn again with that seq.
#
# view is the reader's view in the frame before, as that frame told it ({type: "kscope-h5web-view", view}, sent once
# the frame has drawn and 50 ms after each change, and at once, with asked: true, when the page asks {type: "view?"}
# before a handoff): the frame opens with it before it says it is drawn.
# A {type: "theme", css} message replaces the stylesheet the open brought (the page's theme picks H5Web's dark mode in
# it, h5view.js h5webCss), so the viewer changes theme in place, keeping its view, settings and focus.
# - storage: H5Web keeps its visualization settings (color map, scale, domain, grid, notation) and the visualization
#   last picked in localStorage, which this opaque origin has none of. The frame keeps them in memory from the copy
#   the page hands it, so the page's own storage stays out of reach, and reports each write.
# - dims: the dimension mapping and slider positions, which H5Web keeps in a store of its own that no prop or storage
#   reaches. The frame finds it among the React root's fibers (the context value holding dims, axesCount,
#   lockedDimsCount and mapping) and sets it at the first DOM change that shows it, before any slider mounts, and
#   H5Web uses it for a dataset of the same shape. A slider keeps the position it mounted with, so a store set after
#   one has would draw one slice under another's slider. An H5Web without that store, or whose sliders mounted first,
#   draws its default mapping, and the frame stops looking once the dataset is drawn.
# - camera: a heatmap's or a line's zoom and pan, which live in its three.js camera. three.js announces each renderer
#   it makes to a devtools hook (the frame keeps one that is there already), so the frame wraps that renderer's render:
#   it learns the camera the canvas on screen draws with, hears each zoom or pan as a draw, and sets a carried camera
#   before the frame says it is drawn, again each time H5Web's own settling moves it, until it has drawn unmoved for
#   CAM_HOLD_MS or the person wheels, presses or types in the frame (their view is theirs then). A hidden page
#   renders nothing, so the frame waits until it is shown, and lets the camera go only after 3 s in view without a
#   render.
# - matrix (in the open and in each view message, beside view): the Matrix's notation and cell width the page wants,
#   {notation, width, own, exact}. The frame sets them in H5Web's Matrix store, and while own (the width is the page's,
#   not the reader's) a notation the reader picks takes its width in the same store change: exact for Exact, else
#   H5Web's own. A width is the reader's only when their own hand on H5Web's Cell width control set it, and the frame
#   says so as {type: "kscope-h5web-cellwidth", width}: the width they typed, or null for its Reset.
# - sidebar (open or not; closed until the reader opens it, because the H5 Explorer lists the datasets beside the
#   viewer), inspect (Display or Inspect) and scroll (the Matrix's, for the same dataset).
# A frame that has just opened takes no focus from the page: for its first 2 s, unless a press or a key inside it
# asked, focus() does nothing (H5Web focuses its tree as it mounts, which also scrolled a short docked pane to the
# frame). Native focus entering from the page is allowed: its Tab keydown belongs to the page, so the frame
# cannot require an earlier keydown inside itself before accepting the reader.
H5WEB_FRAME_HTML = b"""<!doctype html><html><head><meta charset="utf-8"><title>H5Web</title>
<style>html, body { margin: 0; height: 100%; } #root { height: 100%; }
/* H5Web 16.0.1's toolbar measures its controls' width to decide what goes behind "More controls", and showing that
   button takes the width of its slot from the width it measured, so in a band of widths both layouts held and the
   toolbar flipped every frame for good on a busy page. The button and its separator now always have their slot, so
   the width is one. The slot is the separator (.5rem of margin and 1px of border) and the button, 3.3125rem + 1px
   at every font size measured (54px at 16px); the separator then sits its own .25rem margin into that slot. */
[class*="_toolbar_"] > [class*="_controls_"] { margin-right: calc(3.3125rem + 1px); }
[class*="_toolbar_"] > [class*="_sep_"]:has(+ button[aria-label="More controls"]) { margin-left: calc(-3.0625rem - 1px); }</style></head><body><div id="root"></div><script>
(function () {
  var shown = false, here = "", sel, vis, mem = {}, dimStore = null, live = false, viewSaid = "", viewTimer = 0;
  var restoring = 0, drawnWith = null, draws = 0, dimsWanted = null, openedAt = 0, asked = false, sheet = null;
  // how long a carried camera must draw unmoved before the frame lets it go (restore): past three.js-fiber's 200 ms
  // resize debounce, after which H5Web's own layout moves no camera
  var CAM_HOLD_MS = 500;
  // a person's own wheel, press or key in the frame: from then on their view is theirs, and no carried camera is held
  // over it (restore)
  var touched = 0;
  ["wheel", "pointerdown", "keydown"].forEach(function (t) {
    addEventListener(t, function (e) { if (e.isTrusted) touched++; }, true); });
  var mxStore = null, mxWanted = null, mxOwn = false, mxExact = 0, mxNote, mxSetting = false, mxHand = null;
  var file = null, tree = null, watching = false, openSeq, leaving = null, rootEl = document.getElementById("root");
  function say(m) { m.open = openSeq; parent.postMessage(m, "*"); }
  // A later open's App replaces the one on screen when React next commits. Until then the page hears nothing of the
  // old App, and the stores found among the fibers are not yet the new App's.
  function replacing() {
    if (leaving && !leaving.isConnected) leaving = null;
    return !!leaving;
  }
  addEventListener("pointerdown", function () { asked = true; }, true);
  addEventListener("keydown", function () { asked = true; }, true);
  // The reader's own hand on H5Web's Cell width control (a trusted event, which a script cannot make): typing into
  // its box ("set", which H5Web passes on to its store 150 ms later) or pressing the Reset beside it ("reset"). Only
  // the store change that follows such an event makes a width the reader's (matrixChanged).
  addEventListener("input", function (e) {
    if (e.isTrusted && e.target && e.target.id === "h5w-cell-width") mxHand = "set";
  }, true);
  addEventListener("click", function (e) {
    var b = e.isTrusted && e.target && e.target.closest ? e.target.closest("button") : null;
    var box = document.getElementById("h5w-cell-width");
    if (b && box && box.parentElement && box.parentElement.contains(b)) mxHand = "reset";
  }, true);
  function opening() { return !asked && openedAt && Date.now() - openedAt <= 2000; }
  var focus = HTMLElement.prototype.focus;
  HTMLElement.prototype.focus = function () { if (!opening()) return focus.apply(this, arguments); };
  // focus() is guarded above, so native focus entering from the page is the reader arriving with Tab.
  addEventListener("focusin", function () { asked = true; }, true);
  function visTabs() { return document.querySelectorAll('[class*="_mainArea_"] [role="tab"]'); }
  function visOn() {
    var t = document.querySelector('[class*="_mainArea_"] [role="tab"][aria-selected="true"]');
    return t ? t.textContent : null;
  }
  function modeOn() {
    var t = document.querySelector('[role="tablist"][aria-label="Viewer mode"] [aria-checked="true"]');
    return t ? t.textContent : null;
  }
  function grid() { return document.querySelector('[class*="_mainArea_"] [role="grid"][aria-rowcount]'); }
  function sidebar() { return document.querySelector('button[aria-label="Toggle sidebar"]'); }
  function selected() {
    if (replacing()) return;
    placeDims();
    if (mxWanted) wantMatrix(mxWanted);
    var b = document.querySelector('button[role="treeitem"][aria-selected="true"][data-path]');
    var p = b ? String(b.getAttribute("data-path")) : null, v = visOn();
    if (p !== sel || v !== vis) { sel = p; vis = v; say({ type: "kscope-h5web-selection", path: p, vis: v }); }
    changed();
  }
  var storage = {
    getItem: function (k) { k = String(k); return Object.prototype.hasOwnProperty.call(mem, k) ? mem[k] : null; },
    setItem: function (k, v) { mem[String(k)] = String(v); changed(); },
    removeItem: function (k) { delete mem[String(k)]; changed(); },
    clear: function () { Object.keys(mem).forEach(function (k) { delete mem[k]; }); changed(); },
    key: function (i) { var k = Object.keys(mem); return i < k.length ? k[i] : null; },
    get length() { return Object.keys(mem).length; }
  };
  var devtools = window.__THREE_DEVTOOLS__ || (window.__THREE_DEVTOOLS__ = new EventTarget());
  devtools.addEventListener("observe", function (e) {
    var gl = e.detail;
    if (!gl || gl.isWebGLRenderer !== true || typeof gl.render !== "function") return;
    var render = gl.render;
    gl.render = function (scene, camera) {
      var out = render.apply(this, arguments);
      drawnWith = { gl: gl, scene: scene, camera: camera };
      draws++;
      changed();
      return out;
    };
  });
  function canvas() {
    var d = drawnWith;
    return d && d.camera && d.camera.scale && d.camera.position && d.gl.domElement && d.gl.domElement.isConnected
      ? d : null;
  }
  // a camera set from outside draws through r3f, whose store hangs on each object it made, so H5Web's axes follow
  function redraw(d) {
    var made = (d.scene && d.scene.children || []).filter(function (o) {
      return o.__r3f && o.__r3f.root && typeof o.__r3f.root.getState === "function"; })[0];
    if (made) made.__r3f.root.getState().invalidate(); else d.gl.render(d.scene, d.camera);
  }
  // null while not found yet, false once it is known there is none
  function dims() {
    if (replacing()) return null;
    if (dimStore !== null) return dimStore || null;
    try {
      var root = rootEl;
      var key = Object.keys(root).filter(function (k) { return k.indexOf("__reactContainer$") === 0; })[0];
      var c = key ? root[key] : null;
      var stack = c ? [c.stateNode && c.stateNode.current || c] : [];       // the tree on screen, not its first draft
      while (stack.length) {
        var f = stack.pop(), v = f && f.memoizedProps && f.memoizedProps.value, st = null;
        if (v && typeof v.getState === "function" && typeof v.setState === "function" &&
            typeof v.subscribe === "function") st = v.getState();
        if (st && typeof st === "object" && Array.isArray(st.dims) && Array.isArray(st.mapping) &&
            typeof st.axesCount === "number" && typeof st.lockedDimsCount === "number") {
          dimStore = v;
          v.subscribe(changed);
          return v;
        }
        if (f && f.sibling) stack.push(f.sibling);
        if (f && f.child) stack.push(f.child);
      }
    } catch (no) { dimStore = false; }
    return null;
  }
  // H5Web's Matrix store (h5web:matrix: notation, customCellWidth), found among the React root's fibers like the dims
  // store: null while not found yet. The page says the Matrix it wants ({notation, width, own, exact}) as the frame
  // opens and in each view message, and own says the width is the page's, not one the reader set. While the width is
  // the page's, a notation the reader picks takes its width in the same store change, so the Matrix draws once:
  // exact (the page's width for Exact, which fits every digit) or H5Web's own. A width the reader types is theirs,
  // and their Reset makes it the page's again. The first column on screen stays the first column.
  function matrix() {
    if (replacing()) return null;
    if (mxStore) return mxStore;
    try {
      var root = rootEl;
      var key = Object.keys(root).filter(function (k) { return k.indexOf("__reactContainer$") === 0; })[0];
      var c = key ? root[key] : null;
      var stack = c ? [c.stateNode && c.stateNode.current || c] : [];
      while (stack.length) {
        var f = stack.pop(), v = f && f.memoizedProps && f.memoizedProps.value, st = null;
        if (v && typeof v.getState === "function" && typeof v.subscribe === "function") st = v.getState();
        if (st && typeof st === "object" && typeof st.setCustomCellWidth === "function" &&
            typeof st.setNotation === "function" && "notation" in st) {
          mxStore = v;
          mxNote = st.notation;
          v.subscribe(matrixChanged);
          if (mxWanted) wantMatrix(mxWanted);
          return v;
        }
        if (f && f.sibling) stack.push(f.sibling);
        if (f && f.child) stack.push(f.child);
      }
    } catch (no) { mxStore = null; }
    return null;
  }
  function wantMatrix(w) {
    mxWanted = w;
    var s = matrix();
    if (!s) return;
    mxWanted = null;
    mxOwn = w.own === true;
    mxExact = typeof w.exact === "number" && w.exact > 0 ? w.exact : 0;
    var st = s.getState(), width = typeof w.width === "number" && w.width > 0 ? w.width : undefined;
    mxSetting = true;
    try {
      if (typeof w.notation === "string" && st.notation !== w.notation) st.setNotation(w.notation);
      if (s.getState().customCellWidth !== width) setWidth(width);
    } finally { mxSetting = false; }
    mxNote = s.getState().notation;
  }
  // A width the frame sets itself, through the store alone, so nothing of H5Web's waits to set it again later. React
  // draws a store change before the next microtask, which puts the first column on screen back in the same paint
  // and has H5Web's Cell width box, which keeps its own copy of the value, take the new one the way it does when the
  // reader leaves it (its blur handler); not while the reader is in it.
  function setWidth(w) {
    var g = grid(), cell = g && g.querySelector('[role="gridcell"]');
    var was = cell ? cell.getBoundingClientRect().width : 0, col = was > 0 ? g.scrollLeft / was : 0;
    mxStore.getState().setCustomCellWidth(w);
    Promise.resolve().then(function () {
      var c = col && g.isConnected ? g.querySelector('[role="gridcell"]') : null;
      var now = c ? c.getBoundingClientRect().width : 0;
      if (now > 0) g.scrollLeft = col * now;
      var box = document.getElementById("h5w-cell-width");
      if (box && document.activeElement !== box) {
        // relatedTarget inside the box, so a menu the box sits in (a docked toolbar's) stays open
        box.dispatchEvent(new FocusEvent("focusout", { bubbles: true, relatedTarget: box }));
      }
    });
  }
  // A store change. A notation the reader picks takes the page's width for it while the width is the page's. A width
  // change that follows the reader's hand on the Cell width control is theirs, and said to the page (a cleared box is
  // a reset); any other drift of a width that is the page's is set back, so a late change never sticks.
  function matrixChanged() {
    if (mxSetting || !mxStore) return;
    var st = mxStore.getState(), n = st.notation, w = st.customCellWidth;
    if (n !== mxNote) mxNote = n;
    else if (mxHand) {
      mxOwn = mxHand === "reset" || w === undefined;
      mxHand = null;
      say({ type: "kscope-h5web-cellwidth", width: mxOwn ? null : w });
    }
    var want = n === "Exact" && mxExact ? mxExact : undefined;
    if (mxOwn && w !== want) {
      mxSetting = true;
      try { setWidth(want); } finally { mxSetting = false; }
    }
    changed();
  }
  // The dims a restore wants are set at the first DOM change that shows H5Web's store. A slider keeps the position it
  // mounted with, so they are set before any slider has mounted, or not at all.
  function placeDims() {
    var d = dimsWanted && dims();
    if (!d) return false;
    var dm = dimsWanted;
    dimsWanted = null;
    if (document.querySelector('[class*="_mapper_"] [role="slider"]')) return false;
    d.setState(dm);
    return true;
  }
  function okDims(d) {
    return !!d && typeof d === "object" && Array.isArray(d.dims) && Array.isArray(d.mapping) && d.dims.length > 0 &&
      d.dims.length === d.mapping.length && typeof d.axesCount === "number" && typeof d.lockedDimsCount === "number";
  }
  function okCamera(c, path) {
    var num = function (a) { return Array.isArray(a) && a.length === 2 && a.every(function (x) {
      return typeof x === "number" && isFinite(x); }); };
    return !!c && typeof c === "object" && c.path === path && typeof c.vis === "string" && num(c.scale) &&
      num(c.position) && c.scale[0] > 0 && c.scale[1] > 0;
  }
  function viewNow() {
    var side = sidebar(), mode = modeOn(), g = grid(), d = dims(), c = canvas(), st = null;
    try { st = d ? d.getState() : null; } catch (no) { st = null; }
    return { storage: Object.assign({}, mem),
             sidebar: side ? side.getAttribute("aria-pressed") === "true" : null,
             inspect: mode ? mode === "Inspect" : null,
             dims: st && st.dims && st.dims.length ? { dims: st.dims, axesCount: st.axesCount,
                                                       lockedDimsCount: st.lockedDimsCount, mapping: st.mapping } : null,
             scroll: g && vis === "Matrix" && mode !== "Inspect" ? { path: sel, top: g.scrollTop, left: g.scrollLeft }
               : null,
             camera: c && vis && mode !== "Inspect" ? { path: sel, vis: vis, scale: [c.camera.scale.x, c.camera.scale.y],
                                                       position: [c.camera.position.x, c.camera.position.y] } : null };
  }
  // asked: the page wants the view now, before a handoff; a frame that has not drawn its own yet answers null
  function sayView(asked) {
    clearTimeout(viewTimer);
    viewTimer = 0;
    var v = live ? viewNow() : null, s = JSON.stringify(v);
    if (live && s !== viewSaid) { viewSaid = s; if (!asked) say({ type: "kscope-h5web-view", view: v }); }
    if (asked) say({ type: "kscope-h5web-view", view: v, asked: true });
  }
  function changed() { if (live && !viewTimer) viewTimer = setTimeout(sayView, 50); }
  // Puts the view m names back, a piece per tick, then tells the page it is drawn (m.drawn). A newer call takes over.
  // A mounted H5Web (a view message) keeps its dims: its sliders hold the positions they mounted with.
  function restore(path, m, mounted) {
    var gen = ++restoring, w = m.view && typeof m.view === "object" ? m.view : {}, want = m.vis ? String(m.vis) : "";
    var mode = typeof w.inspect === "boolean" ? (w.inspect ? "Inspect" : "Display") : "";
    var side = typeof w.sidebar === "boolean" ? w.sidebar : null;
    if (!mounted) dimsWanted = okDims(w.dims) ? w.dims : null;
    var sc = w.scroll && w.scroll.path === path && typeof w.scroll.top === "number" ? w.scroll : null;
    var cm = okCamera(w.camera, path) ? w.camera : null;
    var camAt = -1, camHeld = 0, touchedAt = touched, calm = 0, n = 0, since = 0, item = 'button[role="treeitem"][aria-selected="true"][data-path="' +
      path.replace(/["\\\\]/g, "\\\\$&") + '"]';
    // what never applies is let go: the dims store once the dataset is drawn without one or a slider has mounted, the
    // rest after 3 s in view since the dataset showed
    function step(shows, late) {
      var moved = false;
      if (mode) {
        var b = null;
        document.querySelectorAll('[role="tablist"][aria-label="Viewer mode"] [role="tab"]').forEach(function (x) {
          if (x.textContent === mode) b = x; });
        if (b && b.getAttribute("aria-checked") !== "true") { b.click(); moved = true; }
        else if (b || late) mode = "";
      }
      if (side !== null) {
        var t = sidebar();
        if (t && (t.getAttribute("aria-pressed") === "true") !== side) { t.click(); moved = true; }
        else if (t || late) side = null;
      }
      if (dimsWanted) {
        if (placeDims()) moved = true;
        else if (shows) dimsWanted = null;
      }
      var tab = null;
      if (want && modeOn() !== "Inspect") visTabs().forEach(function (x) { if (x.textContent === want) tab = x; });
      if (tab && tab.getAttribute("aria-selected") !== "true") { tab.click(); moved = true; }
      var g = sc && !mode && !dimsWanted && visOn() === "Matrix" ? grid() : null;
      if (g) { g.scrollTop = sc.top; g.scrollLeft = sc.left; sc = null; moved = true; }
      else if (late) sc = null;
      // The carried camera is held, set again whenever it moved, until it has drawn unmoved for CAM_HOLD_MS: H5Web
      // moves the pan itself as its own layout settles (a mapping change re-centres the camera on the centre it last
      // recorded, which can be the one from before the carry), and a camera set once was then said drawn, panned back.
      if (touched !== touchedAt) cm = null;
      var c = cm && !mode && !dimsWanted && visOn() === cm.vis ? canvas() : null;
      if (c) {
        var k = c.camera;
        if (k.scale.x !== cm.scale[0] || k.scale.y !== cm.scale[1] || k.position.x !== cm.position[0] ||
            k.position.y !== cm.position[1]) {
          k.scale.x = cm.scale[0]; k.scale.y = cm.scale[1]; k.position.x = cm.position[0]; k.position.y = cm.position[1];
          k.updateMatrixWorld();
          camAt = draws;
          camHeld = 0;
          redraw(c);
          moved = true;
        } else if (draws > camAt) {
          if (!camHeld) camHeld = Date.now();
          else if (Date.now() - camHeld > CAM_HOLD_MS) cm = null;
        }
        if (late) cm = null;
      } else if (late) cm = null;
      return moved;
    }
    (function look() {
      if (gen !== restoring) return;
      if (replacing()) { setTimeout(look, 30); return; }
      var shows = !!document.querySelector(item) && !document.querySelector('[data-testid^="Loading"]');
      if (!shows || document.hidden) since = 0; else if (!since) since = Date.now();
      var late = !!since && Date.now() - since > 3000, moved;
      if (shows && !dims()) dimStore = false;          // the store mounts with the App, before any dataset draws
      try { moved = step(shows, late); }
      catch (no) { mode = ""; side = null; dimsWanted = sc = cm = null; moved = true; }
      calm = !moved && !mode && side === null && !dimsWanted && !sc && !cm && (draws > camAt || late) && shows
        ? calm + 1 : 0;
      // the limit counts only polls while shown: a tab left hidden for an hour still lands its re-run on return
      if (calm >= 3 || (!document.hidden && ++n > 2000)) {
        live = true;
        sayView();
        if (m.drawn === true && calm >= 3) say({ type: "kscope-h5web-drawn", ok: true, seq: m.seq });
      } else setTimeout(look, 30);
    })();
  }
  addEventListener("message", function (e) {
    var m = e.data;
    if (e.source !== parent || !m || typeof m !== "object") return;
    if (m.type === "view?") { if (shown) sayView(true); return; }
    if (m.type === "view") {
      if (!shown) return;
      if (m.matrix && typeof m.matrix === "object") wantMatrix(m.matrix);
      restore(here, m, true);
      return;
    }
    if (m.type === "theme") { if (sheet) sheet.textContent = String(m.css); return; }
    if (m.type !== "open") return;
    if (m.buffer instanceof ArrayBuffer) file = m.buffer;
    if (!file) return;
    // what the frame learned of the App on screen goes with it
    leaving = rootEl.firstElementChild;
    shown = true;
    openSeq = m.seq;
    here = String(m.path);
    openedAt = Date.now();
    clearTimeout(viewTimer);
    sel = vis = undefined;
    live = asked = false;
    viewSaid = "";
    viewTimer = draws = 0;
    dimStore = mxStore = mxWanted = mxHand = drawnWith = null;
    try {
      var w = m.view && typeof m.view === "object" ? m.view : {}, seed = w.storage || {};
      Object.keys(seed).forEach(function (k) { if (typeof seed[k] === "string") mem[k] = seed[k]; });
      // a browser that refuses the copy leaves H5Web its own refusal, so its settings start fresh in each frame
      try { Object.defineProperty(window, "localStorage", { value: storage, configurable: true }); } catch (no) {}
      if (!sheet) sheet = document.head.appendChild(document.createElement("style"));
      sheet.textContent = String(m.css);
      if (!window.__h5bundle) (0, eval)(String(m.js));
      var b = window.__h5bundle, R = b.React;
      // the seq in the key starts a new App at each open, under a provider that keeps a file it already holds parsed
      (tree || (tree = b.createRoot(rootEl))).render(R.createElement(b.H5WasmBufferProvider,
        { buffer: file, filename: String(m.filename) },
        R.createElement(b.App, { key: m.key + ":" + m.seq, initialPath: here, sidebarOpen: w.sidebar === true })));
      if (!watching) {
        watching = true;
        new MutationObserver(selected).observe(document.body,
          { subtree: true, childList: true, attributes: true, attributeFilter: ["aria-selected", "aria-checked",
                                                                               "aria-pressed"] });
        addEventListener("scroll", changed, true);
      }
      if (m.matrix && typeof m.matrix === "object") wantMatrix(m.matrix);
      restore(here, m);
    } catch (err) {
      rootEl.textContent = "H5Web could not start: " + err;
      if (m.drawn === true) say({ type: "kscope-h5web-drawn", ok: false, seq: m.seq });
    }
  });
  say({ type: "kscope-h5web-ready" });
})();
</script></body></html>
"""


def _h5web_frame_policy() -> str:
    boot = " ".join(f"'sha256-{h}'" for h in inline_script_hashes(H5WEB_FRAME_HTML))
    return ("sandbox allow-scripts allow-downloads; default-src 'none'; "
            f"script-src {boot} 'unsafe-eval' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; "
            "img-src data: blob:; font-src data:; worker-src blob:; base-uri 'none'; form-action 'none'; "
            "frame-ancestors 'self'")


#: Where `sass-isa/viewer/run.sh` serves the ISA viewer by default, under both names a page on this computer may
#: use; the page's copy is `webui/isa_links.js:LOCAL_VIEWER`.
LOCAL_VIEWER = ("http://127.0.0.1:8765", "http://localhost:8765")


# What a proxy adds to a request it forwards. studio/gateway rewrites Host to 127.0.0.1:<port> and adds the
# X-Forwarded ones, so a request that carries any of them came from a browser on another computer.
_FORWARDED = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Prefix", "X-Forwarded-Proto")


def page_host(headers) -> str | None:
    """The Host a page was asked for on, as :func:`policy` reads it: None for a request a proxy forwarded."""
    if headers is None or any(headers.get(h) is not None for h in _FORWARDED):
        return None
    return headers.get("Host")


def _loopback(host: str | None) -> bool:
    """A Host header that names this computer: the page runs in a browser on the serve's own machine (or behind a
    tunnel to it), so the browser's 127.0.0.1 is where a local viewer would be."""
    return host_of(host) in LOOPBACK_HOSTS


def _viewer_origin(host: str | None = None) -> str:
    from .status import isa_viewer_url       # the status module imports most of the serve: read it late
    url = isa_viewer_url()
    if not url:
        return "".join(" " + o for o in LOCAL_VIEWER) if _loopback(host) else ""
    parts = urlsplit(url)
    return f" {parts.scheme}://{parts.netloc}" if parts.scheme in ("http", "https") and parts.netloc else ""


def _routed(path: str) -> str:
    """``path`` (the request path, query and all) as the routes read it: decoded, with ``//`` and ``.`` folded."""
    clean = (path or "/").split("?", 1)[0].split("#", 1)[0]
    return posixpath.normpath("/" + unquote(clean).lstrip("/"))


def _under(routed: str, *tops: str) -> bool:
    return any(routed == top or routed.startswith(top + "/") for top in tops)


def policy(path: str, script_hashes: Iterable[str] = (), host: str | None = None) -> str:
    """The policy for a response to ``path`` (the request path, query and all), asked for on ``host`` (the
    request's Host header)."""
    routed = _routed(path)
    if routed == REPORT_FRAME_PATH:
        return REPORT_FRAME
    if routed == H5WEB_FRAME_PATH:
        return H5WEB_FRAME
    if _under(routed, *_REPORT_DIRS):
        return REPORT
    hashes = "".join(f" 'sha256-{h}'" for h in script_hashes)
    return _APP.format(hashes=hashes, viewer=_viewer_origin(host))


#: the types a document runs as a script, classic or module: every JavaScript MIME type the HTML standard lists
_SCRIPT_TYPES = frozenset((
    "text/javascript", "application/javascript", "application/x-javascript", "text/ecmascript",
    "application/ecmascript", "application/x-ecmascript", "text/x-javascript", "text/x-ecmascript",
    "text/jscript", "text/livescript", "text/javascript1.0", "text/javascript1.1", "text/javascript1.2",
    "text/javascript1.3", "text/javascript1.4", "text/javascript1.5"))
#: the type a document takes as its stylesheet. No report loads one (REPORT allows inline styles only), and the app's
#: own stylesheets live outside /data and /reports.
_SHEET_TYPES = frozenset(("text/css",))
#: the types a browser shows as a page of the studio's origin: HTML, and XML, whose root may be XHTML; every type
#: ending in "+xml" (XHTML, SVG, Atom and the rest) is shown as XML too (download_only)
_PAGE_TYPES = frozenset(("text/html", "text/xml", "application/xml", "text/xsl"))


def download_only(path: str, ctype: str) -> bool:
    """Whether the static file answering ``path`` (the request path, query and all), whose guessed type is ``ctype``,
    goes out only as a download: a script or a stylesheet under ``/data/`` or ``/reports/``, where a pack import lays
    an item's files and a project's under any name, and a page (HTML, or any XML type) under ``/data/projects/``,
    where it lays a project's files as the pack holds them. An item's pages keep their types, because a numscope
    report is one. The path is matched as :func:`policy` matches it."""
    essence = (ctype or "").split(";", 1)[0].strip().lower()
    routed = _routed(path)
    if essence in _SCRIPT_TYPES or essence in _SHEET_TYPES:
        return _under(routed, *_REPORT_DIRS)
    return (essence in _PAGE_TYPES or essence.endswith("+xml")) and _under(routed, "/data/projects")


def sandboxed(path: str) -> bool:
    """Whether the policy for ``path`` (the request path, query and all) runs its page in a sandbox with an opaque
    origin, a report's and the two frames', so no page there acts as this origin. Matched as :func:`policy` matches."""
    routed = _routed(path)
    return routed in (REPORT_FRAME_PATH, H5WEB_FRAME_PATH) or _under(routed, *_REPORT_DIRS)


def inline_script_hashes(html: bytes) -> tuple:
    """The sha256 of each attribute-less inline ``<script>`` in ``html``, as a CSP hash source wants it. The
    HTML parser turns CR LF and a lone CR into LF before the script's text exists, so the hash is taken
    after the same change."""
    out = [script_hash(body.replace(b"\r\n", b"\n").replace(b"\r", b"\n")) for body in _INLINE_SCRIPT.findall(html)]
    return tuple(dict.fromkeys(out))


def script_hash(text: bytes) -> str:
    """The CSP hash source value of an inline script whose text, as UTF-8, is ``text``."""
    return base64.b64encode(hashlib.sha256(text).digest()).decode()


H5WEB_FRAME = _h5web_frame_policy()
