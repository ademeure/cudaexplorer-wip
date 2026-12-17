"use strict";
// Part highlighting across panes: its view preferences, the highlight engine and paint sets, follow-scroll,
// click-to-pin, and the source and instruction renders whose rows carry data-part.
(function () {
  const { esc, hex } = window.PanesBase;
  const { addressCellHtml, instructionNumber, opcodeIsaWrap, pipelineCellHtml, registerRolesHtml, sassCodeHtml
      } = window.PanesSass;
  // View preferences (KSettings owns values and defaults). src.hoverHighlight is "hover" | "sass-only" (default) |
  // "off" | "plain"; app.js applies the joins, here it only gates source-origin hovers.
  let origHover = KSettings.get("src.hoverHighlight");
  let sassFollow = KSettings.get("sass.follow");  // src/split hover scrolls SASS
  // nav.jumpSource and nav.jumpSass, one per pane: what a hover or click in that pane does to the
  // other one. "hover" (a hover joins the panes and scrolls the other), "select" (a hover joins nothing across panes,
  // a click still does), "never" (a click still lights the other pane, but a highlight scrolls no pane unless its
  // caller asks with opts.jump, as an explicit link does). A reader names the pane the hover or click came from
  // ("source" or "sass"). The SASS pane's choice covers what shows SASS rows: the SASS pane and the SASS trace, ktime
  // and latency tables. Every other part-bearing view (split source, PTX, the CUDA trace grid, variables) shows code
  // or values the SASS was compiled from, so it follows the Source pane's choice, as it did before the split.
  // The SASS trace has its own (trace.jumpSource, its toolbar's button): a caller passes "trace".
  const JUMP_IDS = { source: "nav.jumpSource", sass: "nav.jumpSass", trace: "trace.jumpSource" };
  const jumpMode = { source: KSettings.get(JUMP_IDS.source), sass: KSettings.get(JUMP_IDS.sass),
                     trace: KSettings.get(JUMP_IDS.trace) };
  // Per-group dependency toggles, off by default; the sass one is real SASS def-use gating part-hover producer rows.
  const depHl = {
    split: KSettings.get("deps.split"),
    orig: KSettings.get("deps.orig"),
    sass: KSettings.get("deps.sass"),
  };
  const DEP_IDS = { split: "deps.split", orig: "deps.orig", sass: "deps.sass" };
  let fusHl = KSettings.get("src.fusions");       // fused-into / fused-from roles
  const settingsCbs = [];
  function notifySettings() { settingsCbs.forEach(f => { try { f(); } catch (e) { /* cb error */ } }); }
  Object.keys(DEP_IDS).forEach(group => KSettings.on(DEP_IDS[group], (v) => {
    depHl[group] = !!v;
    rehighlight();
    notifySettings();
  }));
  KSettings.on("src.hoverHighlight", (v) => {
    origHover = v;
    if (origHover === "off") highlightPart(null);
    notifySettings();
  });
  KSettings.on("sass.follow", (v) => { sassFollow = !!v; notifySettings(); });
  Object.keys(JUMP_IDS).forEach((pane) => KSettings.on(JUMP_IDS[pane], (v) => {
    jumpMode[pane] = v;
    if (v !== "hover") highlightPart(null);  // a lit hover goes; a pin stays (highlightPart ignores it unforced)
    notifySettings();
  }));
  KSettings.on("src.fusions", (v) => { fusHl = !!v; rehighlight(); notifySettings(); });
  const origHoverEnabled = () => origHover !== "off";
  const origHoverMode = () => origHover;
  const sassFollowEnabled = () => sassFollow;
  // `from`: "source" for the Source pane's choice, "trace" for the SASS trace's, anything else the SASS pane's
  const jumpOf = (from) => jumpMode[from === "source" || from === "trace" ? from : "sass"];
  const jumpOnHover = (from) => jumpOf(from) === "hover";
  // whether a join may scroll another pane (a pane's own reveal is its own business)
  const jumpFollows = (from) => jumpOf(from) !== "never";
  // whose choice a hover container's (or a lit element's) joins follow: the SASS pane's rows, else source-side. A
  // detached element (a windowed pane repaints by replacing its rows) has no pane to ask, so it answers null and the
  // caller decides; a pin decides its pane when it is made and closes over it, never from its element later.
  const jumpPaneOf = (el) => (!el || !el.closest || !el.isConnected ? null
    : el.closest("#sassPane") ? "sass" : "source");
  // no group -> "any on"
  const depHighlightEnabled = (group) =>
    group ? !!depHl[group] : !!(depHl.split || depHl.orig || depHl.sass);
  const fusedHighlightEnabled = () => fusHl;
  const onSettingsChange = (cb) => settingsCbs.push(cb);
  // the current highlight's opts.origin and pane (`from`), for a view that re-runs its own callback for it
  const highlightOrigin = () => curOrigin;
  const highlightFrom = () => curFrom;
  function rehighlight() {
    // While pinned, the pin owns the paint: re-run its apply(), or a stale part paints over a register or line pin.
    if (pinState) {
      if (pinState.apply) { try { pinState.apply(); } catch (e) { /* anchor gone */ } }
      return;
    }
    if (curPart != null)
      highlightPart(curPart, { force: true, scroll: false, srcEl: curSrc, origin: curOrigin, from: curFrom });
  }
  let PARTS = null, ORIG = "", charPart = null;   // charPart[off] = smallest part idx, or -1
  let bindingCse = new Map();
  let spanTwinsMap = null;          // partIdx -> other painted parts with the identical span
  const hlCbs = [];
  // curFrom: the current highlight's pane, decided once, so a repaint over a detached curSrc keeps it
  let curPart = null, curSrc = null, curOrigin = null, curFrom = null, hoverBox = null;
  // Monaco hovers are not wire-hover containers: clearing the stale hoverBox lets them follow-scroll every pane.
  const clearHoverBox = () => { hoverBox = null; };
  let pinState = null;              // click-to-pin freeze: see the pin section

  function setParts(parts, origSource, opts) {
    opts = opts || {};
    const paint = opts.paint || null;   // (i)=>bool: which parts map onto ORIG (per-file)
    if (parts !== PARTS) bindingCse = new Map();
    PARTS = parts; ORIG = origSource || "";
    charPart = new Int32Array(ORIG.length).fill(-1);
    // Big spans first so the smallest wins every char; only the active file's parts paint, indices stay global.
    const order = parts.map((_, i) => i)
      .filter(i => parts[i].end_off > parts[i].start_off && (!paint || paint(i)))
      .sort((a, b) => (parts[b].end_off - parts[b].start_off) - (parts[a].end_off - parts[a].start_off));
    for (const i of order) {
      const s = Math.max(0, parts[i].start_off), e = Math.min(ORIG.length, parts[i].end_off);
      if (e > s) charPart.fill(i, s, e);
    }
    // Span twins: painted parts with the identical span (a condition's value part and its `if` wrapper). charPart
    // gives each char to one, so the engine treats twins as one hover target.
    spanTwinsMap = new Map();
    const bySpan = new Map();
    for (const i of order) {
      const k = parts[i].start_off + ":" + parts[i].end_off;
      const g = bySpan.get(k);
      if (g) g.push(i); else bySpan.set(k, [i]);
    }
    for (const g of bySpan.values())
      if (g.length > 1)
        for (const i of g) spanTwinsMap.set(i, g.filter(j => j !== i));
  }

  function sameSpanParts(i) {
    return (spanTwinsMap && spanTwinsMap.get(i)) || [];
  }

  function smallestPartAt(off) {
    if (!charPart || off < 0 || off >= charPart.length) return null;
    const i = charPart[off];
    return i < 0 ? null : i;
  }

  function onHighlight(cb) { hlCbs.push(cb); }

  // A paint set remembers what it marked: the hover path runs per mouse move, and a class query costs ~1 ms on 30k nodes.
  function paintSet() {
    const m = [];
    return {
      add(el, ...cls) { if (el) { el.classList.add(...cls); m.push([el, cls]); } return el; },
      clear() { for (const [el, cls] of m) el.classList.remove(...cls); m.length = 0; },
      get size() { return m.length; },
    };
  }
  // by name, so one view can clear what another painted (register marks: app.js and sassflow.js)
  const namedSets = new Map();
  function marks(name) {
    let s = namedSets.get(name);
    if (!s) { s = paintSet(); namedSets.set(name, s); }
    return s;
  }

  // Index a container's rows by an attribute; a MutationObserver marks it stale and takeRecords() drains synchronously,
  // so a render then a read in one task reads fresh. One row or null; a duplicate key's first row wins.
  function rowIndex(hostSel, rowSel, attr) {
    let host = null, map = null, obs = null;
    return function (v) {
      const h = document.querySelector(hostSel);
      if (h !== host) {
        host = h; map = null;
        if (obs) { obs.disconnect(); obs = null; }
        if (h) {
          obs = new MutationObserver(() => { map = null; });
          obs.observe(h, { childList: true, subtree: true });
        }
      }
      if (!host) return null;
      if (obs && obs.takeRecords().length) map = null;
      if (!map) {
        map = new Map();
        host.querySelectorAll(rowSel).forEach(e => {
          const k = e.getAttribute(attr);
          if (!map.has(k)) map.set(k, e);
        });
      }
      return map.get(String(v)) || null;
    };
  }

  const roleMarks = paintSet();
  const specMarks = [];      // elements carrying our speculative tooltip

  // Views outside this file paint through here so the next highlight clears their marks without a query.
  function markRole(el, cls, title) {
    if (!el) return el;
    roleMarks.add(el, cls);
    if (title != null) {
      el.setAttribute("title", title);
      el.dataset.tip = "row";
      el.dataset.lpSpec = "1";
      specMarks.push(el);
    }
    return el;
  }
  function clearRoleMarks() {
    roleMarks.clear();
    // tooltips.js: clearing a title mid-hover must clear data-kstip too
    for (const el of specMarks) {
      el.removeAttribute("title"); el.removeAttribute("data-kstip");
      delete el.dataset.tip; delete el.dataset.lpSpec;
    }
    specMarks.length = 0;
  }

  // an element's registered pane's depGroup; elements outside any pane follow 'split'
  function depGroupOf(el) {
    const p = el.closest && el.closest("[data-depgroup]");
    return (p && p.dataset.depgroup) || "split";
  }
  const SPEC_TITLE = "Speculative: likely fused with the hovered line, not proven";
  const CSE_TITLE = "Speculative: likely reuses an earlier identical load (CSE), " +
    "not proven";

  function setPartBindings(bindings, parts) {
    bindingCse = new Map();
    bindings.forEach((binding, i) => {
      if (parts[i] != null && binding.cse_of != null && !bindingCse.has(parts[i]))
        bindingCse.set(parts[i], binding.cse_of);
    });
  }
  function partRoles(p, prefix = "lp") {
    const part = PARTS && PARTS[p], fused = {}, deps = {}, cse = {};
    if (part) {
      (part.reads || []).forEach(i => { deps[i] = prefix + "-read"; });
      (part.read_by || []).forEach(i => { if (!deps[i]) deps[i] = prefix + "-readby"; });
      if (fusHl) {
        if (part.fused_into != null) fused[part.fused_into] = prefix + "-fi";
        (part.fused_from || []).forEach(i => { fused[i] = prefix + "-ff"; });
        const reused = part.cse_of ?? bindingCse.get(p);
        if (reused != null) cse[reused] = prefix + "-cse";
      }
    }
    return { fused, deps, cse };
  }

  // Every element of the document that carries `attr`, by the attribute's text: index(value) gives those elements, in
  // document order. A hover asks for a few values, and the index saves a query of the whole document for each. The
  // page changes under the index all the time (tooltips, the editor), so the observer drops the map
  // only for a change that can add to an answer or move an element between answers: the attribute set, changed or
  // removed, or a node added that carries it or holds an element that does. takeRecords() drains what is pending
  // before every read, so a render and then a read in one task reads fresh. A removal drops nothing, because an
  // answer leaves out every element that is no longer in the document or no longer carries the value.
  function attrIndex(attr) {
    const sel = "[" + attr + "]";
    let map = null, obs = null;
    const holds = (n) => n.nodeType === 1 && (n.matches(sel) || !!n.querySelector(sel));
    const stale = (records) => records.some(r => r.type === "attributes" || [...r.addedNodes].some(holds));
    return function (value) {
      if (!obs && typeof MutationObserver === "function") {
        obs = new MutationObserver((records) => { if (map && stale(records)) map = null; });
        obs.observe(document, { childList: true, subtree: true, attributes: true, attributeFilter: [attr] });
      }
      // Where nothing watches the document, or the watcher cannot be drained (a test's stand-in), each read builds
      // the map again.
      if (!obs || !obs.takeRecords || stale(obs.takeRecords())) map = null;
      if (!map) {
        map = new Map();
        document.querySelectorAll(sel).forEach(e => {
          const k = e.getAttribute(attr), list = map.get(k);
          if (list) list.push(e); else map.set(k, [e]);
        });
      }
      // An element the map holds may have left the document since, or lost the value while it was out (nothing
      // watches a detached node), so the answer keeps those in this document that still carry the value.
      // (A test's stand-in document has no contains.)
      const key = String(value);
      return (map.get(key) || []).filter(e => e.getAttribute(attr) === key
        && (document.contains ? document.contains(e) : e.isConnected !== false));
    };
  }
  // every element of a source part, in every pane (highlightPart here, and the plain-lineinfo joins of app_sass.js)
  const partEls = attrIndex("data-part");

  function highlightPart(p, opts) {
    opts = opts || {};
    // While pinned the hub ignores hover input; a forced null (re-render, switch) releases the pin, a forced part repaints.
    if (pinState) {
      if (!opts.force) return;
      if (p == null) clearPinMarks();
    }
    const srcEl = opts.srcEl || null;
    // `origin`: "source" when the Source pane asked (the views light only the part's rows then, no registers)
    const origin = opts.origin || null;
    if (p === curPart && srcEl === curSrc && origin === curOrigin && !opts.force) return;
    curPart = p; curSrc = srcEl; curOrigin = origin;
    // `still`: a re-run of a highlight already made (a pin re-applied over repainted rows), which
    // moves no pane, reveals nothing and switches no tab whatever the jump settings say.
    // `from`: the pane whose jump choice gates this highlight's scrolls: the caller's, else "source" for the Source
    // pane's own highlights (origin "source"), else the pane of the element that asked (jumpPaneOf), else "sass" (a
    // highlight with no element comes from a SASS-row view: the SASS trace, the stack, a pin's re-apply)
    const from = opts.from || (origin === "source" ? "source" : jumpPaneOf(srcEl) || "sass");
    curFrom = from;
    const scroll = opts.scroll !== false && !opts.still && (jumpFollows(from) || !!opts.jump);
    // `stay`: the pane that never scrolls, the one a click landed in (a pin's first apply), else the hovered one
    const stay = opts.stay || hoverBox;
    clearRoleMarks();
    if (p != null) {
      const part = PARTS ? PARTS[p] : null;
      // Fused/CSE roles apply everywhere and split-semantics dep roles per pane group, never to 'sass', whose toggle
      // drives real def-use (app.js). Precedence per element: fused > deps > CSE.
      const { fused: fusedRoles, deps: depRoles, cse: cseRoles } = partRoles(p);
      // A windowed pane may not have painted the row: reveal it first, but never under the mouse or on a repaint.
      if (scroll && window.RowWin) RowWin.revealPart(p, stay);
      const twins = new Set(sameSpanParts(p));
      // so does a pane that fills its rows near the scrollport (the SASS blocks view), when it may scroll
      if (scroll && sassFollow) partRevealers.forEach((fn, el) => {
        if (!stay || (el !== stay && !stay.contains(el))) { fn(p); twins.forEach(fn); }
      });
      const hiEls = [];
      const hiParts = new Set([p, ...twins]);
      hiParts.forEach(q => {
        partEls(q).forEach(e => { roleMarks.add(e, "lp-hi"); hiEls.push(e); });
      });
      const roleParts = new Set([
        ...Object.keys(fusedRoles),
        ...Object.keys(depRoles),
        ...Object.keys(cseRoles),
      ].map(Number));
      roleParts.forEach(q => {
        if (hiParts.has(q)) return;
        partEls(q).forEach(e => {
          // No role leaves the element alone: dimming everything else on each hover made nearby code harder to read.
          let role = fusedRoles[q];
          if (!role && depRoles[q]) {
            // read the pane group only when a dep role is in play: this loop visits only role-bearing elements
            const g = depGroupOf(e);
            if (g !== "sass" && depHl[g]) role = depRoles[q];
          }
          if (!role) role = cseRoles[q];
          if (!role) return;
          markRole(e, role, (role === "lp-fi" || role === "lp-ff" || role === "lp-cse")
            ? (role === "lp-cse" ? CSE_TITLE : SPEC_TITLE) : null);
        });
      });
      if (srcEl) {
        roleMarks.add(srcEl, "lp-cur");
        roleMarks.add(srcEl.closest(".lp-follow"), "lp-origin");
      }
      if (scroll) {
        // group what was lit (the part and its span twins) by pane, to scroll each cluster
        const byBox = new Map();
        for (const e of hiEls) {
          const c = e.closest(".lp-follow");
          if (!c || c === stay) continue;                   // never yank the pane under the mouse
          // "sass follow" off stops source/split hovers scrolling SASS; the reverse is untouched
          if (!sassFollow && depGroupOf(c) === "sass") continue;
          const a = byBox.get(c); if (a) a.push(e); else byBox.set(c, [e]);
        }
        byBox.forEach((list, c) => scrollIntoBand(c, list));
      }
    }
    const part = (p != null && PARTS) ? PARTS[p] : null;
    // `repaint`: the same highlight over freshly painted rows; `scroll`: whether a pane may move (pins and repaints say no,
    // and so does no jump); `jump`: the caller's explicit link, which moves panes whatever the jump settings say;
    // `pick`: a click or a selected row rather than a hover (only those open a folded source line);
    // `origin`: the caller's opts.origin; `from`: the pane whose jump choice applies; `still`: moves nothing (above);
    // `stay`: the pane that never scrolls (above), which a callback re-issuing the highlight passes on.
    const how = { repaint: !!opts.repaint, scroll, jump: !!opts.jump, pick: !!opts.pick, origin, from,
                  still: !!opts.still, stay: stay || null };
    hlCbs.forEach(f => { try { f(p, part, how); } catch (e) { /* view callback error */ } });
  }

  // Follow-scroll, vertical only and never to an edge: a target in the pane's middle 50% does not scroll, so small
  // moves never twitch it. Otherwise the cluster of lit rows is centred if it fits, else its first row goes to the
  // band's top; the first row always lands inside the band.
  const BAND_LO = 0.25, BAND_HI = 0.75;
  const FOOT = 8;                        // breathing room at the foot

  // the pane, not the <pre> inside it
  function scrollBoxOf(el) {
    let box = el;
    while (box && box !== document.body && box.scrollHeight <= box.clientHeight)
      box = box.parentElement;
    return (!box || box === document.body) ? null : box;
  }
  function headOverlap(box) {
    const h = box.firstElementChild;
    return (h && h.tagName === "H2") ? h.getBoundingClientRect().height : 0;
  }

  // A sticky footer (the SASS footer, up to half the pane) shortens the band as the sticky <h2> does at the top.
  function scrollIntoBand(el, targets) {
    const box = el && scrollBoxOf(el);
    if (!box || !targets || !targets.length) return;
    const br = box.getBoundingClientRect();
    let bot = br.bottom - FOOT;
    for (let c = box.lastElementChild, n = 0; c && n < 4 && typeof getComputedStyle === "function";
         c = c.previousElementSibling, n++) {
      const cs = getComputedStyle(c);
      if (cs.position !== "sticky" || cs.bottom === "auto") continue;
      const fr = c.getBoundingClientRect();
      if (fr.height > 0 && fr.top > br.top) bot = Math.min(bot, fr.top - FOOT);
      break;
    }
    const top = br.top + headOverlap(box);
    const H = bot - top;
    if (H <= 0) return;
    let y0 = Infinity, y1 = -Infinity, h0 = 0;
    for (let i = 0; i < targets.length; i++) {
      const r = targets[i].getBoundingClientRect();
      if (!r.height && !r.width) continue;             // display:none
      if (r.top < y0) { y0 = r.top; h0 = r.height; }
      if (r.bottom > y1) y1 = r.bottom;
    }
    if (y0 === Infinity) return;
    const bandTop = top + H * BAND_LO, bandBot = top + H * BAND_HI;
    if (y0 >= bandTop && y0 + h0 <= bandBot) return;   // already comfortable
    const span = y1 - y0;
    const want = span <= H ? top + (H - span) / 2      // fits: centre it
                           : bandTop;                  // taller: first row up top
    const place = Math.max(bandTop, Math.min(want, bandBot - h0));
    // clamp here rather than lean on the DOM setter, so the rule means the same wherever it runs
    box.scrollTop = Math.max(0, Math.min(box.scrollTop + (y0 - place),
                                         box.scrollHeight - box.clientHeight));
  }

  function wireHover(el, opts) {
    if (el.dataset.lpWired) return;
    el.dataset.lpWired = "1";
    el.classList.add("lp-follow");
    // A pin holds against these hovers in highlightPart itself, which refuses an unforced call while pinned: that one
    // guard covers every wireHover pane (docs/SOURCE_IDE.md "Jump").
    el.addEventListener("mouseover", e => {
      const from = jumpPaneOf(el);
      if (!jumpOnHover(from) || (opts && opts.enabled && !opts.enabled())) return;
      hoverBox = el;
      const t = e.target.closest("[data-part]");
      // a split-source or PTX hover is a source-side join, so its scroll follows the Source pane's choice (`from`,
      // not `origin`, which would also stop it marking registers)
      if (t && el.contains(t)) highlightPart(+t.dataset.part, { srcEl: t, from });
    });
    el.addEventListener("mouseleave", () => { hoverBox = null; highlightPart(null); });
  }

  // Click-to-pin freezes the highlight through mouse moves and scrolling; clicking elsewhere or Escape unpins, another
  // anchor re-pins, the pinned one toggles off (.lp-pin, body.lp-pinned). Views register resolvers for non-part anchors:
  // {el, apply(), mark()/unmark() for non-DOM markers, resolveEl() for a repainted row} or null. apply() paints first.
  // The pin's first run is apply(true), the click (pick), which may jump; every later one (a repaint, a settings
  // change) is apply() with nothing, and an apply that moves panes passes `still` for it, so a re-apply never moves
  // a pane the reader left.
  const pinResolvers = [];
  function registerPinResolver(fn) { pinResolvers.push(fn); }
  // The anchor a click on target pins: the first view resolver's, else its part's (partPinHit, below), else null. A
  // widget that pins on its own terms asks for it too (sassflow.js: a register token's second click pins its ordinary
  // selection).
  function pinHitAt(target) {
    for (const r of pinResolvers) { const hit = r(target); if (hit) return hit; }
    return partPinHit(target);
  }
  function pinActive() { return !!pinState; }
  function pinnedElement() { return pinState?.el || null; }
  // Where the pin lives, for a pane's hide or maximise to release it (panes.js): its element, else the host an
  // anchor with no element of its own names (a Warp timeline pin's tab panel, outputpane_ktime.js holdKtimePagePin).
  function pinnedHost() { return pinState ? pinState.el || pinState.host || null : null; }
  // Whether the pin lights its own view only (an anchor made with `local`, such as a register's def-use rows and
  // lifetime in SASS), so a maximise of another code view releases it instead of carrying it over (panes.js focusPane).
  function pinIsLocal() { return !!(pinState && pinState.local); }
  function notifyPinChanged() {
    document.dispatchEvent(new CustomEvent("kscope:pin-changed"));
  }
  // Every pane's hover layer, cleared in one place whenever a pin is set, re-pinned or released (docs/SOURCE_IDE.md
  // "Jump"): before the new pin draws, and after the old one's marks go. So no light a hover made before a pin
  // outlives it, whichever path made it, and under a pin a pane's guard only has to skip lighting. A pane registers
  // the function that empties its own hover layer (never its pin's) with onHoverReset.
  const hoverResets = [];
  function onHoverReset(fn) { if (typeof fn === "function") hoverResets.push(fn); }
  function resetHoverLayers() {
    hoverBox = null;
    if (window.KHoverIntent && KHoverIntent.reset) KHoverIntent.reset();   // a queued hover never fires under the pin
    hoverResets.forEach(f => { try { f(); } catch (e) { /* a pane's reset failed: the others still run */ } });
  }

  function clearPinMarks() {
    if (!pinState) return;
    const s = pinState;
    pinState = null;
    if (s.el) s.el.classList.remove("lp-pin");
    if (s.unmark) { try { s.unmark(); } catch (e) { /* marker gone */ } }
    document.body.classList.remove("lp-pinned");
    resetHoverLayers();
    notifyPinChanged();
  }
  function unpin() {
    if (!pinState) return;
    clearPinMarks();
    highlightPart(null, { force: true, scroll: false });
  }
  function pinAnchor(hit) {         // {el?, host?, apply?, mark?, unmark?, isPart?, local?}
    // re-pin drops the previous marker first (which resets the hover layers); a first pin resets them here
    if (pinState) clearPinMarks(); else resetHoverLayers();
    // a non-part anchor owns the paint alone: clear the part highlight first, or rehighlight() resurrects it
    if (!hit.isPart) highlightPart(null, { scroll: false });
    // paint via the normal hover path (unpinned). apply(true) is the click itself; the pin's later re-runs (a repaint
    // while scrolling, a setting change) call apply() with nothing, so only the click opens a folded source line.
    if (hit.apply) hit.apply(true);
    pinState = { el: hit.el || null, host: hit.host || null, unmark: hit.unmark || null,
                 apply: hit.apply || null, resolveEl: hit.resolveEl || null, local: !!hit.local };
    if (pinState.el) pinState.el.classList.add("lp-pin");
    if (hit.mark) { try { hit.mark(); } catch (e) { /* marker failed */ } }
    document.body.classList.add("lp-pinned");
    notifyPinChanged();
  }

  // A repainted row (a paged waveform) carries `data-pin-key`, so the pin finds its replacement and a click on it unpins.
  function partPinHit(target) {
    const t = target && target.closest ? target.closest("[data-part]") : null;
    if (!t) return null;
    const key = t.dataset.pinKey, host = key != null ? t.closest(".lp-follow") : null;
    // the pane is decided now: a re-apply after a windowed repaint holds a detached t
    const from = jumpPaneOf(t) || "sass";
    // the clicked row's own pane stays where the reader has it; the other panes scroll to the part
    const stay = t.closest(".lp-follow");
    return { el: t, isPart: true,
      // the click (pick) scrolls as its pane's jump allows (Split Source with select jump reveals the SASS rows);
      // a re-run moves nothing
      apply: (pick) => highlightPart(+t.dataset.part,
        { srcEl: t, force: true, from, stay, pick: !!pick, still: !pick }),
      // the same part and instance: a key alone names another part's row once another warp shows
      resolveEl: host ? () => host.querySelector(
        `[data-part="${t.dataset.part}"][data-pin-key="${key}"]`) : null };
  }
  // controls never pin; Monaco pins via its own mousedown and tap hooks (srcview.js). A Warp timeline's pinned tip
  // (kttips.js pinTip) is the pin's own panel: a click in it, or the end of its drag, releases nothing. Nor does a
  // click on the SASS block card or the column key, which take the pointer in the Tooltips "fade" mode only (a
  // press there pins the card).
  const PIN_SKIP = "button, select, input, textarea, option, label, summary, a, " +
    ".pane-bar, .pane-divider, .pane-row-divider, .pane-menu, " +
    ".sbhead, #mon, .kt-pintip, .sbpc, .sc-key";
  document.addEventListener("click", (e) => {
    // a widget acted on this click itself (a Warp timeline band, strip row or card row, ktwire.js; a register
    // token's first click, sassflow.js) and pinned through pinAnchor
    if (e.kscopeOwnClick || e.target.closest(PIN_SKIP)) return;
    const sel = window.getSelection && window.getSelection();
    if (sel && sel.type === "Range") return;      // text selection, not a pin
    const hit = pinHitAt(e.target);
    if (!hit) { unpin(); return; }
    if (pinState && pinState.el && pinState.el === hit.el) { unpin(); return; }  // toggle off
    pinAnchor(hit);
  });
  // char-precise <span data-part> wrapping, innermost wins
  function renderOriginal(el, parts, origSource) {
    if (parts) setParts(parts, origSource);
    const lines = ORIG.split("\n");
    let off = 0, html = "";
    for (let i = 0; i < lines.length; i++) {
      const text = lines[i];
      let code = "", j = 0;
      while (j < text.length) {
        const p = smallestPartAt(off + j);
        let k = j + 1;
        while (k < text.length && smallestPartAt(off + k) === p) k++;
        const seg = esc(text.slice(j, k));
        code += (p == null) ? seg
          : `<span class="lp-orig" data-part="${p}">${seg}</span>`;
        j = k;
      }
      html += `<div class="row"><span class="gutter">${i + 1}</span><span class="code">${code || " "}</span></div>`;
      off += text.length + 1;
    }
    el.innerHTML = html;
    wireHover(el, { enabled: origHoverEnabled });
  }

  // one row per physical line, data-part via out_line
  function renderSplitSource(el, splitSource, parts, opts) {
    parts = parts || PARTS; opts = opts || {};
    const partIn = opts.partIn || null;   // (i)=>bool: restrict l2p to one file's parts
    // out_line is per-file, so two files can collide; data-part stays the global index
    const l2p = {};
    parts.forEach((p, i) => { if (!partIn || partIn(i)) l2p[p.out_line] = i; });
    const lines = splitSource.split("\n");
    let html = "";
    for (let i = 0; i < lines.length; i++) {
      const ln = i + 1, p = l2p[ln], text = esc(lines[i]) || " ";
      const cnt = opts.counts ? `<span class="cnt">${(p != null && opts.counts[p]) || ""}</span>` : "";
      html += (p != null)
        ? `<div class="row" data-part="${p}"><span class="gutter">${ln}</span>${cnt}<span class="tick"></span><span class="code">${text}</span></div>`
        : `<div class="row lp-untracked"><span class="gutter">${ln}</span>${cnt}<span class="tick"></span><span class="code">${text}</span></div>`;
    }
    el.classList.add("lp-rows");
    el.innerHTML = html;
    wireHover(el);
  }

  // The blocks view's render bound (Panes.INSN_CAP): its cards and rails cannot be windowed, so it shows INSN_CAP rows
  // (5,000; "show more" and "show all" lift it). A test may set it lower.
  let INSN_CAP = 5000;
  const insnCap = { get: () => INSN_CAP, set: (v) => { INSN_CAP = v; } };
  // The line wraps (style.css .row.lp-cap): in a narrow pane "show all" went past the card's edge, which clips it.
  function capRowHtml(shown, total) {
    return `<div class="row lp-cap"><span class="code">showing first ` +
      `${shown.toLocaleString()} of ${total.toLocaleString()} rows — ` +
      `<button type="button" class="lp-more" data-more="step">show ` +
      `${Math.min(INSN_CAP, total - shown).toLocaleString()} more</button> ` +
      `<button type="button" class="lp-more" data-more="all">show all</button></span></div>`;
  }
  function wireCapRow(el, rerender) {
    el.querySelectorAll(".lp-more").forEach((b) => {
      b.onclick = () => rerender(b.dataset.more);
    });
  }

  // One instruction row; {label} records render as gutter-less jump targets. opts.wrap gets escaped text.
  function insnRowHtml(ins, i, parts, opts) {
    if (ins.label != null)
      return `<div class="row lp-label"><span class="code">${esc(ins.label)}:</span></div>`;
    let text = esc(ins.sass != null ? ins.sass : (ins.ptx != null ? ins.ptx : (ins.text || "")));
    if (ins.sass != null) text = sassCodeHtml(ins, opts.wrap);
    else if (opts.wrap) text = opts.wrap(text, ins);
    text = opcodeIsaWrap(text, ins);   // opt-in SASS ISA opcode link (SASS rows only)
    if (ins.sass != null) text = registerRolesHtml(text, ins);
    const gm = opts.gutter || (ins.addr != null ? "addr" : "idx");
    // an index gutter counts from 1, as the SASS and Source panes do
    const g = gm === "addr" ? hex(ins.addr || 0) : gm === "idx" ? esc(String((ins.idx != null ? ins.idx : i) + 1)) : "";
    const gcls = gm === "addr" ? "gutter g-addr" : "gutter";
    const address = ins.sass != null && gm === "addr" ? addressCellHtml(ins, instructionNumber(opts.insns, i)) : null;
    const di = opts.dataI === false ? "" : ` data-i="${i}"`;
    // line 0 is the compiler's "no source line", so such a row names none
    const lt = ins.line > 0 ? ` title="line ${ins.line}" data-tip="row"` : "";
    // a quick build's plain row (pipeline_rows.py quick_rows) is on nvcc's statement line: its gutter is marked
    const kn = (ins.ktime_new ? " kt-ins" : "") + (ins.plain ? " lp-plain" : "");
    // `lineKeyOf` (the PTX pane, app_sass.js ptxRowKey): a row with no part joins its source line as a SASS row does
    // (applyLineHl), by the same file:line key, so a line lights its PTX rows and a PTX row lights its line
    const lkey = opts.lineKeyOf ? opts.lineKeyOf(ins) : null;
    const lk = lkey ? ` data-lk="${esc(lkey)}"` : "";
    return (ins.part != null && parts && parts[ins.part])
      ? `<div class="row${kn}" data-part="${ins.part}"${di}>${address || `<span class="${gcls}"${lt}>${g}</span>`}<span class="tick"></span>${pipelineCellHtml(ins)}<span class="code">${text}</span></div>`
      : `<div class="row ${lk ? "ll-live" : "lp-untracked"}${kn}"${di}${lk}>${address || `<span class="${gcls}"${lt}>${g}</span>`}<span class="tick"></span>${pipelineCellHtml(ins)}<span class="code">${text}</span></div>`;
  }

  // part index -> its first row, built on demand when a highlight must reach an unpainted row
  function firstRowOfPart(insns) {
    let m = null;
    return (p) => {
      if (!m) {
        m = new Map();
        for (let i = 0; i < insns.length; i++) {
          const q = insns[i].part;
          if (q != null && !m.has(q)) m.set(q, i);
        }
      }
      const i = m.get(p);
      return i == null ? -1 : i;
    };
  }

  // Windowed (rowwin.js): only rows near the scrollport are painted, yet every row is reachable.
  function renderInsns(el, insns, opts) {
    opts = {...opts, insns};
    const parts = opts.parts || PARTS;
    el.classList.add("lp-rows");
    RowWin.mount(el, {
      count: insns.length,
      keep: opts.keep,
      kind: (i) => (insns[i].label != null ? "label" : "row"),
      locate: firstRowOfPart(insns),
      html: (i) => insnRowHtml(insns[i], i, parts, opts),
    });
    wireHover(el);
  }

  // A row by data-i, painting its window band first (reveal === false accepts a miss); holders register revealers.
  // `part`, when given, paints every row of a part, so a hover elsewhere can light and follow them.
  const revealers = new WeakMap();
  const partRevealers = new Map();
  function registerReveal(el, fn, part) {
    if (!el) return;
    if (fn) revealers.set(el, fn); else revealers.delete(el);
    if (fn && part) partRevealers.set(el, part); else partRevealers.delete(el);
  }

  function rowFor(host, i, reveal) {
    const el = typeof host === "string" ? document.querySelector(host) : host;
    if (!el) return null;
    if (reveal !== false) {
      const w = window.RowWin && RowWin.of(el);
      if (w) w.reveal(i);
      else { const r = revealers.get(el); if (r) r(i); }
    }
    return el.querySelector(`.row[data-i="${i}"]`);
  }

  // Rows painted while scrolling lost their marks: repaint the highlight over them so a pin survives scrolling.
  let markBusy = false;
  function repaintMarks() {
    if (markBusy) return;
    markBusy = true;
    try {
      if (pinState) {
        const s = pinState;
        if (!s.apply) return;
        pinState = null;                    // let the paint path run
        try { s.apply(); } finally { pinState = s; }
        if (s.resolveEl) s.el = s.resolveEl() || s.el;
        if (s.el && s.el.isConnected) s.el.classList.add("lp-pin");
      } else if (curPart != null) {
        // a repaint, so the source editor is not re-decorated per frame
        const p = curPart; curPart = null;  // defeat the "same part" no-op
        highlightPart(p, { srcEl: curSrc, scroll: false, repaint: true, origin: curOrigin, from: curFrom });
      }
    } finally { markBusy = false; }
  }
  if (window.RowWin) RowWin.onPaint(repaintMarks);

  // The pin's click again, for a pane maximised in place of the pin's own (panes.js focusPane): it was hidden when the
  // pin lit it, and a hidden pane scrolls nowhere, so it now scrolls to the lit rows as its jump setting allows.
  function repick() {
    const s = pinState;
    if (!s || !s.apply) return;
    pinState = null;                        // let the paint path run, as repaintMarks does
    try { s.apply(true); } finally { pinState = s; }
    if (s.resolveEl) s.el = s.resolveEl() || s.el;
    if (s.el && s.el.isConnected) s.el.classList.add("lp-pin");
  }

  window.PanesHighlight = { notifySettings, origHoverEnabled, origHoverMode, sassFollowEnabled, jumpOnHover, jumpFollows,
      depHighlightEnabled, fusedHighlightEnabled, onSettingsChange, clearHoverBox, setParts, sameSpanParts,
      smallestPartAt, onHighlight, marks, rowIndex, attrIndex, partEls, markRole, setPartBindings, partRoles, highlightPart, highlightOrigin,
      highlightFrom, jumpPaneOf,
      scrollBoxOf, scrollIntoBand, wireHover, registerPinResolver, pinHitAt, pinActive, pinnedElement, pinnedHost,
      pinIsLocal, unpin,
      pinAnchor,
      onHoverReset, renderOriginal, renderSplitSource, insnCap, capRowHtml, wireCapRow, renderInsns, registerReveal, rowFor,
      repaintMarks, repick };
})();
