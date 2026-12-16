"use strict";
// Shared pane layout: the work lane and dock, registration and headers, saved layouts with undo, the pane bar and
// resizing, persisted per page. panes_base/sass/highlight.js load first; window.Panes is the face of all four.

(function () {
  const { esc, hex, LS, lsGet, lsSet, lsDel, httpJson, httpPost, op, latest, withCancelId, cancelledReply, statusSync, onStatus, allowRun, preview,
      probeStatus, refreshStatus, execAvailable, cpuOnly, cpuOnlyNow, fetchPatches, fetchModeDiff, readChanged, sharedRead,
      sharedPost, benchLedger, injectCss, onFirstReveal, paintWhenShown, flushShown, ensureEl } = window.PanesBase;
  const { sassIsaBase, noteIsaBase, sassCodeHtml, instructionNumber, addressCellHtml, registerRolesHtml,
      opcodeIsaWrap, PIPE_RETRY_MS, pipelineKnown, pipeLabel, pipeLabelTip, primePipesFor, primePipes,
      pipelineCellHtml, pipeOfRow, pipeArch, unitLabels, fitPipeColumn, pipesGen, pipesPending } = window.PanesSass;
  const { notifySettings, origHoverEnabled, origHoverMode, sassFollowEnabled, jumpOnHover, jumpFollows, depHighlightEnabled,
      fusedHighlightEnabled, onSettingsChange, clearHoverBox, setParts, sameSpanParts, smallestPartAt,
      onHighlight, marks, rowIndex, attrIndex, partEls, markRole, setPartBindings, partRoles, highlightPart,
      highlightOrigin, highlightFrom, jumpPaneOf, scrollBoxOf,
      scrollIntoBand, wireHover, registerPinResolver, pinHitAt, pinActive, pinnedElement, pinnedHost, pinIsLocal, unpin,
      pinAnchor, onHoverReset, renderOriginal, renderSplitSource, insnCap, capRowHtml, wireCapRow, renderInsns,
      registerReveal, rowFor, repaintMarks, repick } = window.PanesHighlight;
  // GET /api/ops, read once: the serve's operation policy, and each op's request keys (operationKeys: op -> Set).
  let operationPolicy = null, operationKeys = new Map(), operationPolicyRead = null;
  function probeOperationPolicy() {
    if (!operationPolicyRead) operationPolicyRead = httpJson("api/ops").then(reply => {
      const policy = reply?.ok && reply.parsed && reply.json?.policy;
      if (policy?.schema === "kernelscope/op-policy@1" && policy.verb_ops &&
          Object.values(policy.verb_ops).every(ops => Array.isArray(ops) && ops.every(op => typeof op === "string")))
        operationPolicy = Object.freeze(policy);
      const ops = reply?.ok && reply.parsed && Array.isArray(reply.json?.ops) ? reply.json.ops : [];
      for (const op of ops)
        if (op && typeof op.name === "string" && op.request && typeof op.request === "object")
          operationKeys.set(op.name, new Set(Object.keys(op.request)));
      return operationPolicy;
    });
    return operationPolicyRead;
  }
  // Whether this serve's `op` takes the request key `key`, by its own schema: a promise of a bool, false when the
  // schema could not be read, so a key a serve may refuse goes only where it says it takes it.
  async function opTakes(op, key) {
    await probeOperationPolicy();
    return !!operationKeys.get(op)?.has(key);
  }

  // 'split' is default-hidden now; re-derive it once so an old persisted split:true stops overriding that.
  (function migrateSplitDefault() {
    if (lsGet(LS("panesv2"), false)) return;
    const saved = lsGet(LS("panes"), {});
    if (saved && typeof saved === "object" && !Array.isArray(saved)
        && "split" in saved) {
      delete saved.split;
      lsSet(LS("panes"), saved);
    }
    lsSet(LS("panesv2"), true);
  })();

  // A deliberately small docking model: one main lane plus one wide bottom lane, so timelines and waveforms get room
  // without a full IDE split-tree. All state is path-scoped.
  const ZONES = ["main", "bottom"];
  const DEFAULT_DOCK_RATIO = 0.38;
  const MIN_DOCK_RATIO = 0.12, MAX_DOCK_RATIO = 0.82;
  const MIN_MAIN_HEIGHT = 120, MIN_BOTTOM_HEIGHT = 96;
  // The window-sized first-run layout (layoutdefault.js, docs/LAYOUT_DEFAULTS.md), or null; it decides only for a
  // profile with no saved layout (FRESH_LAYOUT), so the window never reshuffles the user's.
  const winLayout = () => (window.KLayout && KLayout.current && KLayout.current()) || null;
  const managedBy = (al, id) => !!al && KLayout.MANAGED.indexOf(id) >= 0;
  const lsUsed = (k) => { const v = lsGet(LS(k), null); return !!v && typeof v === "object" && Object.keys(v).length > 0; };
  const FRESH_LAYOUT = winLayout() ? (!lsUsed("panes") && !lsUsed("weights") && !lsUsed("order") &&
    lsGet(LS("dockratio"), null) == null) : false;
  // what a reset returns to: this window's layout, or the registered statics
  function resetVisible(p) {
    const al = winLayout();
    return managedBy(al, p.id) ? al.visible.indexOf(p.id) >= 0 : p.defaultVisible;
  }
  function resetWeight(p) {
    const al = winLayout();
    return (managedBy(al, p.id) && al.weights[p.id] > 0) ? al.weights[p.id] : p.defaultWeight;
  }
  function resetOrder(p) {
    const al = winLayout();
    return al && typeof al.orders?.[p.id] === "number" ? al.orders[p.id] : p.defaultOrder;
  }
  function resetDock() { const al = winLayout(); return al ? al.dockRatio : DEFAULT_DOCK_RATIO; }
  const panes = [];              // registered pane descriptors
  const zones = {};              // main/bottom -> .pane-zone
  let grid = null, bar = null, barPills = null, advMenu = null,
      layChipsHost = null, layUndoBtn = null, layRedoBtn = null,
      layCloseBtn = null, rowDivider = null;
  let focusedPane = null, draggingPane = null;
  // The maximised pane also takes the whole page (the header and the bars above the panes hide). Never stored, and
  // off whenever no pane is maximised, so a reload or an Esc never leaves the page without its header.
  let fullPage = false;
  // histLock guards compound operations (pill cycle, drop, restore) so one user action is one undo step.
  let savedLayouts = [];
  const LAYHIST = { past: [], future: [] };
  const LAYHIST_MAX = 64;
  let histLock = false;
  let lastHistPush = { t: 0, kind: null };
  // Custom pill order keeps the pills' own persisted order; otherwise they mirror the lane and a dropped pill moves its pane.
  let pillCustom = KSettings.get("layout.pillCustom");
  let pillOrder = lsGet(LS("pillorder"), []);
  let draggingLayout = null;       // saved-layout index being drag-reordered
  const FIRST_DOCK = FRESH_LAYOUT ? resetDock() : DEFAULT_DOCK_RATIO;
  let dockRatio = Math.max(MIN_DOCK_RATIO, Math.min(MAX_DOCK_RATIO,
    Number(lsGet(LS("dockratio"), FIRST_DOCK)) || FIRST_DOCK));
  const shownDock = () => dockRatio;
  let initialWeights = null;
  let liveRegion = null;

  function announce(text) {
    if (!liveRegion) return;
    liveRegion.textContent = "";
    requestAnimationFrame(() => { liveRegion.textContent = text; });
  }

  // Older layouts persisted pixel widths as `fr` values: normalize once, or a 400-ish weight crushes a new pane.
  function loadInitialWeights() {
    if (initialWeights) return initialWeights;
    initialWeights = lsGet(LS("weights"), {});
    const legacy = Object.entries(initialWeights)
      .filter(([, v]) => typeof v === "number" && Number.isFinite(v) && v > 20);
    if (legacy.length) {
      const mean = legacy.reduce((sum, [, v]) => sum + v, 0) / legacy.length;
      legacy.forEach(([id, v]) => { initialWeights[id] = v / mean; });
      lsSet(LS("weights"), initialWeights);
    }
    return initialWeights;
  }

  function normalizeWeights(list) {
    const sum = list.reduce((n, p) => n + (Number.isFinite(p.weight) ? p.weight : 0), 0);
    if (!list.length || sum <= 0) return;
    const scale = list.length / sum;             // mean weight = 1; ratios unchanged
    list.forEach(p => { p.weight = Math.max(0.04, p.weight * scale); });
  }

  function positionFloatingPop(anchor, pop) {
    if (!anchor || !pop) return;
    const a = anchor.getBoundingClientRect();
    const r = pop.getBoundingClientRect();
    const pad = 8, gap = 6;
    const left = Math.max(pad, Math.min(a.right - r.width, innerWidth - r.width - pad));
    const top = innerHeight - a.bottom >= r.height + gap + pad
      ? a.bottom + gap : Math.max(pad, a.top - r.height - gap);
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }

  // A popover that must escape its clipping header: fixed under its anchor, flipped above without room, inside the
  // viewport. Placed ones are remembered so a scale step or resize re-places the open ones.
  const PLACED = new Set();
  function placePop(anchor, pop, opts) {
    if (!anchor || !pop) return;
    const o = opts || {};
    pop._ksPlaced = { anchor, opts: o };
    PLACED.add(pop);
    pop.style.position = "fixed";
    const a = anchor.getBoundingClientRect();
    const pad = 8, gap = o.gap != null ? o.gap : 6;
    // Scroll a tall fold menu below its button so the first row stays beside the button. Allow 80 px for
    // a heading and a row so the menu flips above if even those would not fit.
    if (o.below) pop.style.maxHeight = Math.max(80, Math.floor(innerHeight - a.bottom - gap - pad)) + "px";
    const r = pop.getBoundingClientRect();
    let left = o.align === "center" ? a.left + (a.width - r.width) / 2
      : o.align === "end" ? a.right - r.width : a.left;
    left = Math.max(pad, Math.min(left, innerWidth - r.width - pad));
    const top = innerHeight - a.bottom >= r.height + gap + pad
      ? a.bottom + gap : Math.max(pad, a.top - r.height - gap);
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  }

  function replaceOpenPops() {
    PLACED.forEach((pop) => {
      const p = pop._ksPlaced;
      if (!p || !pop.isConnected || !p.anchor.isConnected) { PLACED.delete(pop); return; }
      if (pop.hidden || !pop.getClientRects().length) return;      // closed: placed on its next open
      placePop(p.anchor, pop, p.opts);
    });
  }
  if (window.KSettings && KSettings.sizeWatch)
    KSettings.sizeWatch(() => () => {
      replaceOpenPops();
      // a pane's reflow (Monaco, a row window) can land a frame late
      requestAnimationFrame(replaceOpenPops);
    });
  addEventListener("resize", replaceOpenPops);

  const FLOATING_DETAILS = ".pane-menu, .pb-layout-menu, .pb-adv-menu";
  function closeFloatingMenus(except) {
    document.querySelectorAll(".pane-menu[open], .pb-layout-menu[open], .pb-adv-menu[open]")
      .forEach(d => { if (d !== except) d.open = false; });
  }
  document.addEventListener("kscope:palette-open", () => closeFloatingMenus(null));

  // A snapshot is everything the dockboard remembers; saved layouts and undo/redo both use it.
  function layoutSnapshot() {
    const byId = {};
    panes.forEach(p => {
      byId[p.id] = { zone: p.zone, order: p.order, visible: p.visible,
                     weight: p.weight };
    });
    return { dockRatio, focused: focusedPane, panes: byId };
  }

  function applyLayoutSnapshot(s) {
    if (!s || typeof s !== "object") return;
    const byId = s.panes || {};
    panes.forEach(p => {
      const v = byId[p.id];
      // a pane the layout predates (the IR ladder) takes its default visibility; zone, order and size stay
      if (!v || typeof v !== "object") { p.visible = !!p.defaultVisible; return; }
      if (ZONES.includes(v.zone)) p.zone = v.zone;
      if (typeof v.order === "number" && Number.isFinite(v.order)) p.order = v.order;
      if (typeof v.weight === "number" && v.weight > 0) p.weight = v.weight;
      p.visible = !!v.visible;
    });
    dockRatio = Math.max(MIN_DOCK_RATIO, Math.min(MAX_DOCK_RATIO,
      Number(s.dockRatio) || DEFAULT_DOCK_RATIO));
    const f = s.focused;
    focusedPane = (f && panes.some(p => p.id === f && p.visible)) ? f : null;
    // a pin in a pane that just became hidden must release, as on direct edits
    const pinned = pinnedHost();
    if (pinned) {
      const host = panes.find(p => p.el.contains(pinned));
      if (!host || !host.visible || (focusedPane && focusedPane !== host.id))
        unpin();
    }
    // merged into what is saved: a pane not registered yet keeps its saved state across a restore or undo
    const sv = lsGet(LS("panes"), {}), ords = lsGet(LS("order"), {}),
          zns = lsGet(LS("zones"), {});
    const wts = lsGet(LS("weights"), {});
    panes.forEach(p => {
      sv[p.id] = p.visible; ords[p.id] = p.order; zns[p.id] = p.zone;
      wts[p.id] = p.weight;
    });
    lsSet(LS("panes"), sv);
    lsSet(LS("order"), ords);
    lsSet(LS("zones"), zns);
    lsSet(LS("weights"), wts);
    initialWeights = wts;
    persistDockRatio();
    applyPanes();
  }

  // Capture state before a mutation; same-kind pushes within 600ms coalesce, and a push equal to the top is dropped.
  function pushLayoutHistory(kind) {
    if (histLock) return;
    const now = Date.now();
    if (kind && kind === lastHistPush.kind && now - lastHistPush.t < 600) {
      lastHistPush.t = now;
      return;
    }
    lastHistPush = { t: now, kind: kind || null };
    const snap = layoutSnapshot();
    const top = LAYHIST.past[LAYHIST.past.length - 1];
    if (top && JSON.stringify(top) === JSON.stringify(snap)) return;
    LAYHIST.past.push(snap);
    if (LAYHIST.past.length > LAYHIST_MAX) LAYHIST.past.shift();
    LAYHIST.future.length = 0;
    paintLayoutHistBtns();
  }

  function layoutUndo() {
    const cur = layoutSnapshot();
    while (LAYHIST.past.length && JSON.stringify(
        LAYHIST.past[LAYHIST.past.length - 1]) === JSON.stringify(cur))
      LAYHIST.past.pop();                        // collapse no-op captures
    if (!LAYHIST.past.length) { paintLayoutHistBtns(); return; }
    LAYHIST.future.push(cur);
    applyLayoutSnapshot(LAYHIST.past.pop());
    paintLayoutHistBtns();
    announce("Layout change undone");
  }

  function layoutRedo() {
    if (!LAYHIST.future.length) return;
    LAYHIST.past.push(layoutSnapshot());
    if (LAYHIST.past.length > LAYHIST_MAX) LAYHIST.past.shift();
    applyLayoutSnapshot(LAYHIST.future.pop());
    paintLayoutHistBtns();
    announce("Layout change redone");
  }

  function paintLayoutHistBtns() {
    if (layUndoBtn) layUndoBtn.disabled = !LAYHIST.past.length;
    if (layRedoBtn) layRedoBtn.disabled = !LAYHIST.future.length;
    // The last step disables the button under the focus. It rests on the menu, because the other button's next Enter
    // would take the step back.
    const at = document.activeElement;
    if (at && at.disabled && (at === layUndoBtn || at === layRedoBtn)) KFocus.rest(at.parentElement);
  }

  function sanitizeLayouts(v) {
    if (!Array.isArray(v)) return [];
    return v.filter(L => L && typeof L === "object"
        && typeof L.name === "string" && L.snap && typeof L.snap === "object")
      .slice(0, 24)
      .map(L => Object.assign({ name: String(L.name).slice(0, 40), show: !!L.show,
                                snap: L.snap },
                              typeof L.builtin === "string" ? { builtin: L.builtin } : {}));
  }
  function persistLayouts() {
    lsSet(LS("layouts"), savedLayouts);
    renderLayoutChips();
    renderLayoutList();
  }
  function snapOfDef(d) {
    const visible = new Set((d && d.visible) || []);
    const weights = (d && d.weights) || {};
    const zones0 = (d && d.zones) || {};
    const byId = {};
    panes.forEach(p => {
      byId[p.id] = {
        zone: ZONES.includes(zones0[p.id]) ? zones0[p.id] : p.defaultZone,
        order: p.defaultOrder,
        visible: visible.has(p.id),
        weight: (typeof weights[p.id] === "number" && weights[p.id] > 0)
          ? weights[p.id] : p.defaultWeight,
      };
    });
    return { dockRatio: Number(d && d.dockRatio) || DEFAULT_DOCK_RATIO,
             focused: null, panes: byId };
  }
  // A built-in layout is worked out for its window (layoutdefault.js builtinLayout). Replaced with the current
  // workspace, it becomes the user's.
  const BUILTINS = new Map();
  let layoutsInstalled = false;      // installDefaultLayouts ran: a pane registering later redoes the chips' tips
  function snapOfLayout(L) {
    const d = L && L.builtin ? BUILTINS.get(L.builtin) : null;
    if (!d || typeof d.at !== "function") return L.snap;
    let v = null;
    try { v = d.at(innerWidth, innerHeight); } catch (e) { v = null; }
    if (!v) return L.snap;
    const snap = snapOfDef(Object.assign({ dockRatio: L.snap && L.snap.dockRatio }, v));
    // a pane the seed predates keeps its zone, order and size, as with any saved layout
    const had = (L.snap && L.snap.panes) || {};
    for (const id of Object.keys(snap.panes)) if (!(id in had)) delete snap.panes[id];
    return snap;
  }
  const seedOf = (d, i) => Object.assign({
    name: String((d && d.name) || ("layout " + (i + 1))).slice(0, 40),
    show: !d || d.show !== false,
    snap: snapOfDef(d && typeof d.at === "function"
      ? Object.assign({ dockRatio: d.dockRatio }, d.at(innerWidth, innerHeight)) : d),
  }, d && typeof d.id === "string" ? { builtin: d.id } : {});
  // Seed product layouts once. [] in localStorage means the user deleted every layout: never resurrect.
  // A `retired` built-in is never seeded; a saved copy of it (or an unchanged legacy copy) becomes its `fallback`
  // built-in, or goes when the list already holds that one. A copy the user replaced is the user's and stays.
  function installDefaultLayouts(defs) {
    if (!Array.isArray(defs)) return;
    layoutsInstalled = true;
    const live = defs.filter(d => d && !d.retired);
    live.forEach(d => { if (typeof d.id === "string") BUILTINS.set(d.id, d); });
    let absent = false;
    try { absent = localStorage.getItem(LS("layouts")) == null; }
    catch (e) { return; }
    if (!absent) {
      // A profile seeded before built-ins had ids holds plain copies. One still exactly as the seed stored it becomes
      // the built-in: its panes, each at its registered dock, place and width, the dock at its default and no pane
      // maximised. A copy the user moved a pane in, resized or replaced differs in one of those and stays theirs.
      let adopted = false;
      savedLayouts.forEach(L => {
        if (L.builtin) return;
        const d = defs.find(x => x && x.id && Array.isArray(x.legacy) &&
          (x.legacyNames || [x.name]).includes(L.name));
        if (!d || !L.snap || !L.snap.panes) return;
        const P = L.snap.panes;
        const vis = Object.keys(P).filter(id => P[id] && P[id].visible);
        const asSeeded = (id) => {
          const p = panes.find(q => q.id === id), w = (d.legacyWeights || {})[id];
          return !p || (P[id].zone === p.defaultZone && P[id].order === p.defaultOrder &&
                        (w == null || P[id].weight === w));
        };
        if (vis.length === d.legacy.length && d.legacy.every(id => vis.includes(id)) && vis.every(asSeeded) &&
            L.snap.dockRatio === DEFAULT_DOCK_RATIO && !L.snap.focused) {
          L.builtin = d.id; adopted = true;
        }
      });
      defs.filter(d => d && d.retired).forEach(r => {
        savedLayouts = savedLayouts.map((L) => {
          if (L.builtin !== r.id) return L;
          adopted = true;
          const fb = live.find(d => d.id === r.fallback);
          return fb && !savedLayouts.some(x => x.builtin === fb.id || x.name === fb.name) ? seedOf(fb, 0) : null;
        }).filter(Boolean);
      });
      // The bar drew the chips before any pane registered, so their tips named no pane: they say what they open now.
      if (adopted) persistLayouts(); else describeLayoutChips();
      return;
    }
    savedLayouts = live.map(seedOf);
    persistLayouts();
  }
  function saveCurrentLayout() {
    const dflt = "layout " + (savedLayouts.length + 1);
    const name = window.prompt("Name this layout:", dflt);
    if (name == null) return;                           // cancelled
    savedLayouts.push({ name: (String(name).trim() || dflt).slice(0, 40),
                        show: true, snap: layoutSnapshot() });
    persistLayouts();
    announce("Layout saved");
  }
  function restoreSavedLayout(i) {
    const L = savedLayouts[i];
    if (!L) return;
    pushLayoutHistory("restore-" + i);
    applyLayoutSnapshot(snapOfLayout(L));
    announce(`Layout ${L.name} restored`);
  }
  function renameLayout(i) {
    const L = savedLayouts[i];
    if (!L) return;
    const name = window.prompt("Rename layout:", L.name);
    if (name == null || !String(name).trim()) return;
    L.name = String(name).trim().slice(0, 40);
    persistLayouts();
  }
  function replaceLayout(i) {
    const L = savedLayouts[i];
    if (!L || !window.confirm(`Replace the layout “${L.name}” with the current workspace?`))
      return;
    L.snap = layoutSnapshot();
    delete L.builtin;                       // the user's own now
    persistLayouts();
    announce(`Layout ${L.name} updated`);
  }
  function deleteLayout(i) {
    const L = savedLayouts[i];
    if (!L) return;
    if (!window.confirm(`Delete the layout “${L.name}”?`)) return;
    savedLayouts.splice(i, 1);
    persistLayouts();
  }
  // the bar's chips and the popover's rows share one array order
  function moveLayout(from, beforeIdx) {
    if (from == null || !savedLayouts[from]) return;
    const L = savedLayouts.splice(from, 1)[0];
    let at = beforeIdx == null ? savedLayouts.length
      : (from < beforeIdx ? beforeIdx - 1 : beforeIdx);
    at = Math.max(0, Math.min(at, savedLayouts.length));
    savedLayouts.splice(at, 0, L);
    persistLayouts();
    announce(`Layout ${L.name} moved`);
  }
  function clearLayMarks() {
    if (!bar) return;
    bar.querySelectorAll(".lay-drop-before, .lay-drop-after").forEach(el =>
      el.classList.remove("lay-drop-before", "lay-drop-after"));
  }
  function wireLayoutDrag(el, i) {
    el.draggable = true;
    el.addEventListener("dragstart", e => {
      draggingLayout = i;
      if (e.dataTransfer) {
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/x-kernelscope-layout", String(i));
        e.dataTransfer.setData("text/plain",
          savedLayouts[i] ? savedLayouts[i].name : "");
      }
    });
    el.addEventListener("dragend", () => {
      draggingLayout = null;
      clearLayMarks();
    });
  }
  // chips row = horizontal, popover list = vertical
  function wireLayoutDropHost(host, horizontal, sel) {
    const targetBefore = (e) => {
      const items = [...host.querySelectorAll(sel)]
        .filter(el => +el.dataset.i !== draggingLayout);
      return { items, before: items.find(el => {
        const r = el.getBoundingClientRect();
        return horizontal ? e.clientX < r.left + r.width / 2
                          : e.clientY < r.top + r.height / 2;
      }) };
    };
    host.addEventListener("dragover", e => {
      if (draggingLayout == null) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "move";
      clearLayMarks();
      const { items, before } = targetBefore(e);
      if (before) before.classList.add("lay-drop-before");
      else if (items.length)
        items[items.length - 1].classList.add("lay-drop-after");
    });
    host.addEventListener("drop", e => {
      if (draggingLayout == null) return;
      e.preventDefault();
      const { before } = targetBefore(e);
      clearLayMarks();
      moveLayout(draggingLayout, before ? +before.dataset.i : null);
      draggingLayout = null;
    });
    host.addEventListener("dragleave", e => {
      if (!host.contains(e.relatedTarget)) clearLayMarks();
    });
  }
  // What a saved layout opens, the work lane and the bottom dock apart, in the panes' order: "Top:
  // Source and SASS. Bottom: closed. " A name like "+ptx+issue" never said what it arranged.
  function layoutOpens(snap) {
    const P = (snap && snap.panes) || {};
    // a layout saved with a pane maximised opens that pane alone (applyLayoutSnapshot)
    const f = panes.find(p => p.id === (snap && snap.focused) && P[p.id] && P[p.id].visible);
    if (f) return "Opens " + f.title + " maximised. ";
    const words = (zone) => {
      const t = panes.filter(p => P[p.id] && P[p.id].visible && (P[p.id].zone || p.defaultZone) === zone)
        .sort((a, b) => (P[a.id].order ?? a.defaultOrder) - (P[b.id].order ?? b.defaultOrder)).map(p => p.title);
      return t.length > 1 ? t.slice(0, -1).join(", ") + " and " + t[t.length - 1] : t[0] || "";
    };
    return "Top: " + (words("main") || "closed") + ". Bottom: " + (words("bottom") || "closed") + ". ";
  }
  // Each chip's tip worked out again, with no chip drawn anew (a press or the keyboard on one stays): once the
  // built-ins are installed, and when a pane registers after them (the IR ladder of an import).
  function describeLayoutChips() {
    if (!layChipsHost) return;
    layChipsHost.querySelectorAll(".pb-laychip").forEach((c) => {
      const L = savedLayouts[+c.dataset.i];
      if (L) chipWhat.set(c, layoutOpens(snapOfLayout(L)) + "Drag to reorder.");
    });
    titleLayoutChips();
  }
  // quick chips: every show-enabled saved layout, right of the PANES control
  function renderLayoutChips() {
    if (!layChipsHost) return;
    layChipsHost.textContent = "";
    savedLayouts.forEach((L, i) => {
      if (!L.show) return;
      const c = document.createElement("button");
      c.type = "button"; c.className = "pb-laychip";
      c.dataset.i = i;
      if (window.KIcons) c.insertAdjacentHTML("afterbegin", KIcons.svg("layout", { size: 12 }));
      const name = document.createElement("span");
      name.className = "pb-laychip-name";
      name.textContent = L.name;
      c.append(name);
      c.onclick = () => restoreSavedLayout(i);
      wireLayoutDrag(c, i);
      layChipsHost.appendChild(c);
    });
    layChipsHost.hidden = !layChipsHost.childElementCount;
    describeLayoutChips();
  }
  // A long name stops at .pb-laychip-name's max-width (a 38-character name made a 287 px chip that pushed the pane
  // bar onto a second row). Only a chip whose name the page measures as cut names it whole in its hover, at the tier
  // that help tips off does not hide; a chip showing its whole name keeps the help hover, which never repeats it. The
  // host's size changes whenever a chip's cut can (shown from hidden, a font landing), so its observer measures again.
  const chipWhat = new WeakMap();
  function titleLayoutChips() {
    if (!layChipsHost) return;
    layChipsHost.querySelectorAll(".pb-laychip").forEach((c) => {
      const n = c.querySelector(".pb-laychip-name"), what = chipWhat.get(c) || "";
      const cut = n.scrollWidth > n.clientWidth + 1;
      c.title = cut ? "\u201c" + n.textContent + "\u201d. " + what : what;
      if (cut) delete c.dataset.tip; else c.dataset.tip = "help";
    });
  }
  function renderLayoutList() {
    const list = bar && bar.querySelector("#pbLayList");
    if (!list) return;
    // a redraw under the keyboard keeps it on the same control of the same row, so a rename never drops the focus to
    // <body>. A delete rests it on the list: the row below's × or Save would act on the next Enter. A later redraw (the
    // menu's toggle, a settings echo) finds it on the list, which the redraw keeps, so it stays there.
    const had = list.contains(document.activeElement) ? document.activeElement : null;
    const rows = list.querySelectorAll(".pb-lay-row").length;
    const refocus = () => {
      if (!had || had === list) return;
      if (savedLayouts.length < rows) { window.KFocus?.rest(list); return; }
      const n = Math.min(+had.dataset.i, savedLayouts.length - 1);
      const to = list.querySelector(`.${had.classList[0]}[data-i="${n}"]`) ||
        bar.querySelector('.pb-layout-pop [data-layout-action="save"]');
      if (to) to.focus();
    };
    list.textContent = "";
    if (!savedLayouts.length) {
      const d = document.createElement("div");
      d.className = "pb-lay-empty";
      d.textContent = "no saved layouts yet — “Save current layout” " +
        "snapshots pane visibility, order, docking and sizes.";
      list.appendChild(d);
      refocus();
      return;
    }
    savedLayouts.forEach((L, i) => {
      const row = document.createElement("div");
      row.className = "pb-lay-row";
      row.dataset.i = i;
      row.title = "Drag to reorder";
      row.dataset.tip = "help";
      wireLayoutDrag(row, i);
      const go = document.createElement("button");
      go.type = "button"; go.className = "pb-lay-go"; go.dataset.i = i;
      go.textContent = L.name;
      // the list clips long names, so the title carries the full one
      go.title = "Restore “" + L.name + "”";
      const show = document.createElement("input");
      show.type = "checkbox"; show.className = "pb-lay-show"; show.dataset.i = i;
      show.checked = !!L.show;
      show.title = "Show this layout as a quick chip in the bar";
      show.dataset.tip = "help";
      show.setAttribute("aria-label", "Show as a quick chip");
      if (show.dataset) show.dataset.notSetting = "part of a saved layout";
      const upd = document.createElement("button");
      upd.type = "button"; upd.className = "pb-lay-upd"; upd.dataset.i = i;
      upd.textContent = "↻"; upd.title = "Replace this layout with the current workspace";
      upd.dataset.tip = "help";
      upd.setAttribute("aria-label", "Replace with current workspace");
      const ren = document.createElement("button");
      ren.type = "button"; ren.className = "pb-lay-ren"; ren.dataset.i = i;
      ren.textContent = "✎"; ren.title = "Rename this layout";
      ren.dataset.tip = "help";
      ren.setAttribute("aria-label", "Rename layout");
      const del = document.createElement("button");
      del.type = "button"; del.className = "pb-lay-del"; del.dataset.i = i;
      del.textContent = "×"; del.title = "Delete this layout (asks first)";
      del.dataset.tip = "help";
      del.setAttribute("aria-label", "Delete layout");
      // a 24 px label: a 13 px box is hard to hit
      const showHit = document.createElement("label");
      showHit.className = "pb-lay-showhit";
      showHit.append(show);
      row.append(go, showHit, upd, ren, del);
      list.appendChild(row);
    });
    refocus();
  }

  // With a pane maximised over others, close the others and keep it; otherwise close everything. One undo step.
  function closeAllPanes() {
    pushLayoutHistory("closeall");
    histLock = true;
    try {
      const keep = focusedPane;
      const others = keep ? panes.some(p => p.id !== keep && p.visible) : false;
      if (keep && others) {
        panes.forEach(p => { p.visible = (p.id === keep); });   // keep focused
      } else {
        panes.forEach(p => { p.visible = false; });             // close all
        focusedPane = null;
      }
      const pinned = pinnedHost();
      if (pinned) {
        const host = panes.find(p => p.el.contains(pinned));
        const displayed = host &&
          (focusedPane ? focusedPane === host.id : host.visible);
        if (!displayed) unpin();
      }
      // merged: an unregistered pane's saved state stays
      const saved = lsGet(LS("panes"), {});
      panes.forEach(p => { saved[p.id] = p.visible; });
      lsSet(LS("panes"), saved);
      applyPanes();
      announce((keep && others)
        ? "Closed the background panes; kept the maximised one"
        : "Closed all panes");
    } finally { histLock = false; }
  }

  function resetLayout() {
    pushLayoutHistory("reset");
    if (pinActive()) unpin();
    focusedPane = null;
    dockRatio = resetDock();
    panes.forEach(p => {
      p.visible = resetVisible(p);
      p.weight = resetWeight(p);
      p.order = resetOrder(p);
      const al = winLayout();
      p.zone = al && al.zones && al.zones[p.id] || p.defaultZone;
    });
    lsSet(LS("panes"), {});
    lsSet(LS("weights"), {});
    initialWeights = {};
    lsSet(LS("order"), {});
    // a pane whose default zone moved keeps its new zone on record, as registerPane records it
    const zns = {};
    panes.forEach(p => { if (p.priorZone) zns[p.id] = p.zone; });
    lsSet(LS("zones"), zns);
    // a window-sized default is recorded as nothing, so the next load works it out again
    if (winLayout()) lsDel(LS("dockratio")); else lsSet(LS("dockratio"), dockRatio);
    applyPanes();
    announce("Workspace layout reset");
  }

  function ensureBar(gridEl) {
    if (bar) return;
    bar = document.createElement("div");
    bar.className = "pane-bar";
  // "PANES" is itself the layout control: Dockboard help, the saved layouts and the workspace reset.
    const panesMenu = document.createElement("details");
    panesMenu.className = "pb-layout-menu";
    panesMenu.innerHTML =
       `<summary title="Save, restore, reset and arrange the workspace" data-tip="help">Workspace</summary>
       <div class="pb-layout-pop">
         <div class="pb-layout-title">Workspace layouts</div>
         <button type="button" data-layout-action="reset" class="pb-lay-reset" title="Back to the default panes, widths and dock for this window" data-tip="help">↺ Reset workspace</button>
         <details class="pb-layout-help"><summary>Arrange panes</summary>
           <p>Click a pane tab to show or hide it. Double-click to focus it. Drag a pane grip or tab to move it; drag a divider to resize.</p>
         </details>
         <label class="pb-lay-opt" title="Tabs keep their own order: a drop on the tab list reorders the list, not the panes" data-tip="help"><input type="checkbox" id="pbPillCustom"> Reorder tabs independently</label>
         <button type="button" data-layout-action="save">Save current layout${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>
         <div class="pb-lay-list" id="pbLayList"></div>
       </div>`;
    const panesSummary = panesMenu.querySelector("summary");
    const panesPop = panesMenu.querySelector(".pb-layout-pop");
    panesPop.addEventListener("click", (e) => {
      const b = e.target.closest(
        "[data-layout-action], .pb-lay-go, .pb-lay-upd, .pb-lay-ren, .pb-lay-del");
      if (!b) return;
      if (b.dataset.layoutAction === "reset") {
        panesMenu.open = false;
        resetLayout();
        panesSummary.focus();
        return;
      }
      if (b.dataset.layoutAction === "save") { saveCurrentLayout(); return; }
      const i = +b.dataset.i;
      if (b.classList.contains("pb-lay-go")) {
        panesMenu.open = false;
        restoreSavedLayout(i);
        panesSummary.focus();
      } else if (b.classList.contains("pb-lay-upd")) replaceLayout(i);
      else if (b.classList.contains("pb-lay-ren")) renameLayout(i);
      else if (b.classList.contains("pb-lay-del")) deleteLayout(i);
    });
    panesPop.addEventListener("change", (e) => {
      const cb = e.target.closest(".pb-lay-show");
      if (!cb) return;
      const L = savedLayouts[+cb.dataset.i];
      if (L) { L.show = !!cb.checked; persistLayouts(); }
    });
    panesMenu.addEventListener("toggle", () => {
      if (panesMenu.open) {
        closeFloatingMenus(panesMenu);
        // toggle fires a task after the press, so the keyboard may already be inside the menu
        panesMenu._paneOpener = panesPop.contains(document.activeElement) ? panesSummary : document.activeElement;
        renderLayoutList();
        positionFloatingPop(panesSummary, panesPop);
      }
    });
    const pillCustomCb = panesPop.querySelector("#pbPillCustom");
    KSettings.bind("layout.pillCustom", pillCustomCb);
    // Switching it on saves no order: the list then takes its own default (LIST_FIRST) or the order the person
    // dropped before. It once saved the lanes' order here so that nothing jumped, and that saved order replaced the
    // default for good after one off and on.
    KSettings.on("layout.pillCustom", (v) => {
      pillCustom = !!v;
      applyPanes();
    });
    wireLayoutDropHost(panesPop.querySelector("#pbLayList"), false,
                       ".pb-lay-row");
    bar.appendChild(panesMenu);
    layUndoBtn = document.createElement("button");
    layUndoBtn.type = "button"; layUndoBtn.className = "pb-histbtn";
    layUndoBtn.id = "pbLayoutUndo"; layUndoBtn.textContent = "Undo layout change";
    layUndoBtn.setAttribute("aria-label", "Undo layout change");
    layUndoBtn.onclick = layoutUndo;
    layRedoBtn = document.createElement("button");
    layRedoBtn.type = "button"; layRedoBtn.className = "pb-histbtn";
    layRedoBtn.id = "pbLayoutRedo"; layRedoBtn.textContent = "Redo layout change";
    layRedoBtn.setAttribute("aria-label", "Redo layout change");
    layRedoBtn.onclick = layoutRedo;
    panesPop.appendChild(layUndoBtn);
    panesPop.appendChild(layRedoBtn);
    layCloseBtn = document.createElement("button");
    layCloseBtn.type = "button"; layCloseBtn.className = "pb-histbtn pb-closeall";
    layCloseBtn.id = "pbCloseAll"; layCloseBtn.textContent = "Close all panes";
    layCloseBtn.title = "Keeps the maximised pane, if one is open";
    layCloseBtn.dataset.tip = "help";
    layCloseBtn.setAttribute("aria-label", "Close all panes");
    layCloseBtn.onclick = closeAllPanes;
    panesPop.appendChild(layCloseBtn);
    layChipsHost = document.createElement("span");
    layChipsHost.className = "pb-pills pb-layouts";
    layChipsHost.id = "pbLayoutChips";
    layChipsHost.hidden = true;
    wireLayoutDropHost(layChipsHost, true, ".pb-laychip");
    if (window.ResizeObserver) new ResizeObserver(titleLayoutChips).observe(layChipsHost);
    bar.appendChild(layChipsHost);
    const sep0 = document.createElement("span");
    sep0.className = "pb-sep pb-sep-pills"; bar.appendChild(sep0);
    barPills = document.createElement("span");
    barPills.className = "pb-pills"; bar.appendChild(barPills);
    // a named group, so a focus rested here after a pane closes reads "Panes", not every pill's label in one run
    barPills.setAttribute("role", "group"); barPills.setAttribute("aria-label", "Panes");
    // The pill list takes pane drags too: linked mode moves the pane, custom pill order reorders only the list.
    const pillDropTarget = (e) => {
      const wraps = [...barPills.querySelectorAll(".pill-wrap[data-pane]")]
        .filter(w => !w.hidden && (!draggingPane || w.dataset.pane !== draggingPane.id));
      return { wraps, before: wraps.find(w => {
        const r = w.getBoundingClientRect();
        return e.clientX < r.left + r.width / 2;
      }) };
    };
    barPills.addEventListener("dragover", e => {
      if (!draggingPane) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "move";
      clearPillDropMarks();
      const { wraps, before } = pillDropTarget(e);
      if (before) before.classList.add("pill-drop-before");
      else if (wraps.length)
        wraps[wraps.length - 1].classList.add("pill-drop-after");
    });
    barPills.addEventListener("drop", e => {
      if (!draggingPane) return;
      e.preventDefault();
      const { wraps, before } = pillDropTarget(e);
      clearPillDropMarks();
      const p = draggingPane;
      const beforeId = before ? before.dataset.pane : null;
      if (pillCustom) {
        reorderPillList(p.id, beforeId);           // list-only reorder
        return;
      }
      const anchor = before || wraps[wraps.length - 1] || null;
      const t = anchor && panes.find(x => x.id === anchor.dataset.pane);
      pushLayoutHistory("pilldrop");
      histLock = true;                             // one undo step
      try {
        if (!p.visible) {
          p.visible = true;
          const saved = lsGet(LS("panes"), {});
          saved[p.id] = true; lsSet(LS("panes"), saved);
        }
        setPaneZone(p.id, t ? t.zone : "main", beforeId);
      } finally { histLock = false; }
    });
    barPills.addEventListener("dragleave", e => {
      if (!barPills.contains(e.relatedTarget)) clearPillDropMarks();
    });
    ensureAdvMenu();
    const focusChip = document.createElement("button");
    focusChip.type = "button"; focusChip.className = "pb-focus-chip";
    focusChip.hidden = true;
    focusChip.onclick = () => {
      const p = panes.find(x => x.id === focusedPane);
      focusPane(null);
      if (p) focusDoor(p);
    };
    bar.appendChild(focusChip);
    // no Settings button: the header gear and Ctrl/⌘+, are the doors (docs/CHROME.md)
    liveRegion = document.createElement("span");
    liveRegion.className = "pane-live-region";
    liveRegion.setAttribute("aria-live", "polite");
    savedLayouts = sanitizeLayouts(lsGet(LS("layouts"), []));
    renderLayoutChips();
    paintLayoutHistBtns();
    gridEl.parentNode.insertBefore(bar, gridEl);
    // beside the bar, not in it: the whole page hides the bar, and a region under display:none says nothing
    gridEl.parentNode.insertBefore(liveRegion, gridEl);
  }

  // Where the keyboard goes when a pane leaves by a control other than its pill. An Advanced pane's pill leaves the bar
  // with it, so the Advanced menu takes the focus, whose Enter only opens the menu. A pill still in the bar would show,
  // hide or maximise the pane on the next Enter, so the focus rests on the bar around it instead (the focus rule).
  function focusDoor(p) {
    // the whole page hides the bar, so the keyboard goes to the shown pane's own window button instead, or rests on
    // the pane itself when it has no standard header
    const shown = fullPage && panes.find(x => x.id === focusedPane);
    if (shown) {
      const btn = shown.btnFull && shown.btnFull.isConnected ? shown.btnFull : shown.btnMax;
      if (btn) btn.focus();
      if (!btn || document.activeElement !== btn) KFocus.rest(shown.el);
      return;
    }
    if (p.pill.checkVisibility() || !advMenu) KFocus.rest(barPills);
    else advMenu.querySelector("summary").focus();
  }

  // Advanced panes leave the tab row for one menu after it; an open one keeps its tab so it can be found and closed.
  function ensureAdvMenu() {
    advMenu = document.createElement("details");
    advMenu.className = "pb-adv-menu";
    advMenu.hidden = true;                 // until an advanced pane registers
    advMenu.innerHTML =
      `<summary title="Panes most work does not need" data-tip="help">Advanced<span class="pb-adv-n"></span></summary>
       <div class="pb-adv-pop" role="menu" aria-label="Advanced panes"></div>`;
    const sum = advMenu.querySelector("summary");
    const pop = advMenu.querySelector(".pb-adv-pop");
    const items = () => [...pop.querySelectorAll("button[data-pane]")];
    advMenu.addEventListener("toggle", () => {
      if (!advMenu.open) return;
      closeFloatingMenus(advMenu);
      advMenu._paneOpener = sum;
      renderAdvMenu();
      positionFloatingPop(sum, pop);
      const first = items()[0];
      if (first) first.focus();
    });
    pop.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-pane]");
      const p = b && panes.find(x => x.id === b.dataset.pane);
      if (!p) return;
      advMenu.open = false;
      if (p.pill.onclick) p.pill.onclick();       // exactly the tab's click
      sum.focus();
    });
    // Escape goes through the shared floating-menu handler
    pop.addEventListener("keydown", menuKeys(items));
    bar.appendChild(advMenu);
  }
  // Arrows and Home/End move the focus between a menu's items.
  function menuKeys(items) {
    return (e) => {
      const list = items(), i = list.indexOf(document.activeElement);
      let j = -1;
      if (e.key === "ArrowDown") j = (i + 1) % list.length;
      else if (e.key === "ArrowUp") j = (i - 1 + list.length) % list.length;
      else if (e.key === "Home") j = 0;
      else if (e.key === "End") j = list.length - 1;
      if (j < 0 || !list.length) return;
      e.preventDefault();
      list[j].focus();
    };
  }
  // The boot renders the menu once per pane it lays out (24 times on a guest's first load), and each render read every
  // advanced pane's computed accent, which forced a style pass each time (about 25 ms of the load, lane PAGE-LOAD-GB's
  // profile). A closed menu shows none of its items, so it rebuilds them only when one would change, with the accents
  // it read before; opening it rebuilds them with each accent read afresh, as always.
  let advItems = null;
  const advAccents = new Map();
  function renderAdvMenu() {
    if (!advMenu) return;
    const adv = pillOrdered().filter(p => p.advanced);
    const isOn = (p) => focusedPane ? focusedPane === p.id : p.visible;
    advMenu.hidden = !adv.length;
    const open = adv.filter(isOn).length;
    // the face is "Advanced" alone: an open advanced pane shows its own pill state, not a count on the door
    advMenu.querySelector(".pb-adv-n").textContent = "";
    advMenu.querySelector("summary").setAttribute("aria-label",
      "Advanced panes" + (open ? ", " + open + " open" : ""));
    const items = adv.map(p => [p.id, p.title, isOn(p)].join("\t")).join("\n");
    if (!advMenu.open && items === advItems) return;
    advItems = items;
    const pop = advMenu.querySelector(".pb-adv-pop");
    const had = document.activeElement && pop.contains(document.activeElement)
      ? document.activeElement.dataset.pane : null;
    pop.innerHTML = "";
    // Keep the Project section last even when the tabs have a custom order.
    const project = adv.find(p => p.id === "proj");
    const rows = project ? [...adv.filter(p => p !== project), project] : adv;
    rows.forEach(p => {
      const on = isOn(p);
      if (advMenu.open || !advAccents.has(p.id))
        advAccents.set(p.id, getComputedStyle(p.wrap).getPropertyValue("--pane-accent") || "");
      const b = document.createElement("button");
      b.type = "button"; b.dataset.pane = p.id;
      b.className = "pb-adv-item" + (on ? " on" : "");
      b.setAttribute("role", "menuitemcheckbox");
      b.setAttribute("aria-checked", String(on));
      if (b.dataset) b.dataset.setting = paneRowId(p.id);
      b.style.setProperty("--pane-accent", advAccents.get(p.id));
      b.innerHTML = `<span class="pb-adv-name"></span><span class="pb-adv-state"></span>`;
      b.querySelector(".pb-adv-name").textContent = p.title;
      b.querySelector(".pb-adv-state").textContent = on ? "open" : "";
      if (p === project) {
        // The pane toggle is the section's only action. Its visible name labels the group too.
        const group = document.createElement("div");
        group.className = "pb-adv-project";
        group.setAttribute("role", "group");
        group.setAttribute("aria-labelledby", "pb-adv-project-name");
        b.querySelector(".pb-adv-name").id = "pb-adv-project-name";
        group.appendChild(b);
        pop.appendChild(group);
      } else pop.appendChild(b);
    });
    if (had) { const b = pop.querySelector(`button[data-pane="${had}"]`); if (b) b.focus(); }
  }

  function ensureWorkspace(gridEl) {
    gridEl.classList.add("pane-grid", "pane-workspace");
    // hide the predeclared pane nodes until registration, or the first registerPane exposes every later pane
    const initial = [...gridEl.children].filter(el => el.classList.contains("pane"));
    initial.forEach(el => { el.style.display = "none"; });
    for (const name of ZONES) {
      const z = document.createElement("section");
      z.className = "pane-zone pane-zone-" + name;
      z.dataset.zone = name;
      z.setAttribute("aria-label", name === "main" ? "Work panes" : "Bottom dock panes");
      z.addEventListener("dragover", e => dragOverZone(name, e));
      z.addEventListener("drop", e => dropInZone(name, e));
      z.addEventListener("dragleave", e => {
        if (!z.contains(e.relatedTarget)) clearDropPreview();
      });
      zones[name] = z;
      gridEl.appendChild(z);
    }
    // renderers hold the original pane elements; park them in the work lane until registration
    initial.forEach(el => zones.main.appendChild(el));
    rowDivider = document.createElement("div");
    rowDivider.className = "pane-row-divider";
    rowDivider.tabIndex = 0;
    rowDivider.setAttribute("role", "separator");
    rowDivider.setAttribute("aria-orientation", "horizontal");
    rowDivider.setAttribute("aria-label", "Resize bottom pane dock");
    rowDivider.setAttribute("aria-valuemin", String(Math.round(MIN_DOCK_RATIO * 100)));
    rowDivider.setAttribute("aria-valuemax", String(Math.round(MAX_DOCK_RATIO * 100)));
    rowDivider.title = "Drag to resize the bottom dock · double-click to reset";
    rowDivider.dataset.tip = "help";
    rowDivider.addEventListener("pointerdown", startRowDrag);
    rowDivider.addEventListener("dblclick", () => {
      pushLayoutHistory("rowreset");
      dockRatio = resetDock();
      // on an untouched profile the window's ratio is recorded as nothing, or the next load reads it as the user's
      if (winLayout() && !lsUsed("panes") && !lsUsed("weights") && !lsUsed("order")) lsDel(LS("dockratio"));
      else persistDockRatio();
      applyWorkspaceRows();
    });
    rowDivider.addEventListener("keydown", e => {
      if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
      e.preventDefault();
      pushLayoutHistory("rowkey");
      const step = e.shiftKey ? 72 : 24;
      resizeRowsBy(e.key === "ArrowDown" ? step : -step);
      persistDockRatio();
    });
    gridEl.insertBefore(rowDivider, zones.bottom);
    // toolbar wrapping and viewport changes alter the lanes' room: recompute the short-window minima
    window.addEventListener("resize", applyWorkspaceRows);
    window.addEventListener("resize", scheduleRelayoutColumns);
    if (window.ResizeObserver) {
      gridEl._paneResizeObserver = new ResizeObserver(() => {
        applyWorkspaceRows(); scheduleRelayout();
        // A size step can finish the pane's geometry after the earlier scale callbacks.
        replaceOpenPops();
      });
      gridEl._paneResizeObserver.observe(gridEl);
    }
  }

  // a late-registering pane (the IR ladder) announces it, so an early #pane= link can land then
  function announceRegistered(id) {
    try { document.dispatchEvent(new CustomEvent("kscope:pane-registered", { detail: { id } })); }
    catch (e) { /* a listener threw; the pane is registered */ }
  }
  // The share of its floor a pane keeps in its lane: 1 while every shown floor fits, less on a narrow window, so a
  // lane never runs past it (a 420 px atlas on a 390 px phone hid its close button).
  function laneFit(p) {
    const z = zones[p.zone], room = z ? z.clientWidth : 0;
    const vis = visiblePanes(p.zone, true);
    if (!room || !vis.includes(p)) return 1;
    const need = vis.reduce((sum, q) => sum + q.baseMinWidth, 0), gaps = 7 * (vis.length - 1);
    return need + gaps <= room ? 1 : Math.max(0, room - gaps) / need;
  }
  // Pane floors are px at 100 %: the UI scale moves them with the rest (docs/SETTINGS.md "One scale").
  const boxK = () => (window.KSettings ? (Number(KSettings.get("ui.scale")) || 100) / 100 : 1);
  // at once, so the size step's own popover re-place (sizeWatch, next frame) sees the columns where they end up
  if (window.KSettings) KSettings.on("ui.scale", () => {
    for (const zone of ZONES) if (zones[zone]) setZoneColumns(zone, visiblePanes(zone, true));
  });
  function wantedMin(p, vis) {
    let want = p.baseMinWidth;
    if (p.minBeside) for (const id in p.minBeside) {
      const px = +p.minBeside[id] * boxK();
      if (px > want && vis.some(q => q.id === id && q !== p)) want = px;
    }
    return want;
  }
  // Does `p`, shown, fit its lane beside the others at their floors? Unknown counts as yes.
  function fitsLane(p) {
    const z = zones[p.zone], room = z ? z.clientWidth : 0;
    if (!room) return true;
    const vis = visiblePanes(p.zone).filter(q => q !== p).concat(p);
    const need = vis.reduce((sum, q) => sum + wantedMin(q, vis), 0);
    return need + 7 * (vis.length - 1) <= room;
  }
  function besideMin(p) {
    const fit = laneFit(p);
    if (fit < 1) return Math.floor(p.baseMinWidth * fit);
    const base = p.baseMinWidth;
    let want = base;
    if (p.minBeside) for (const id in p.minBeside) {
      const q = panes.find(x => x.id === id);
      const px = +p.minBeside[id] * boxK();
      if (q && q !== p && q.visible && q.zone === p.zone && px > want) want = px;
    }
    if (want <= base) return base;
    // never more than the lane's room once the others keep their floors: a narrow window must not scroll sideways
    const z = zones[p.zone], room = z ? z.clientWidth : 0;
    if (!room) return want;                     // not laid out yet
    const others = panes.filter(q => q !== p && q.visible && q.zone === p.zone);
    const need = others.reduce((sum, q) => sum + q.baseMinWidth + 7, 0);
    return Math.max(base, Math.min(want, room - need));
  }
  function registerPane(id, opts) {
    const { title = id, el, defaultVisible = true, weight = 1, order,
            depGroup = "split", zone = "main", minWidth = 140,
            settings = null, settingsTitle = "", priorZone = null,
            minBeside = null, advanced = false } = opts || {};
    if (!el) throw new Error(`registerPane(${id}): missing el`);
    if (!grid) {
      grid = el.parentElement;
      ensureWorkspace(grid);
      ensureBar(grid);
    }
    el.dataset.depgroup = depGroup;      // read by depGroupOf on every hover
    const saved = lsGet(LS("panes"), {});
    const weights = loadInitialWeights();
    const orders = lsGet(LS("order"), {});
    const savedZones = lsGet(LS("zones"), {});
    // Older releases wrote the closed Atlas's main lane automatically. An opened Atlas owns its saved lane.
    if (id === "atlas" && winLayout() && saved.atlas !== true && savedZones[id] === "main" && typeof orders[id] !== "number") {
      delete savedZones[id];
      lsSet(LS("zones"), savedZones);
    }
    const defOrder = (typeof order === "number") ? order : panes.length;
    const defZone = ZONES.includes(zone) ? zone : "main";
    const al = FRESH_LAYOUT ? winLayout() : null;
    const autoZone = managedBy(al, id) && al.zones && ZONES.includes(al.zones[id]) ? al.zones[id] : defZone;
    // `priorZone`: the default zone before it moved. A layout saved under that default keeps the pane there; only a
    // fresh or reset layout gets the new default, and a saved layout is never rewritten.
    const known = (id in saved) || typeof orders[id] === "number" || typeof weights[id] === "number";
    const startZone = FRESH_LAYOUT ? autoZone : ZONES.includes(savedZones[id]) ? savedZones[id]
      : (known && ZONES.includes(priorZone) ? priorZone : defZone);
    // the answer is saved: a later reorder saves the order, not the zone, and must not read as an old layout
    if (!FRESH_LAYOUT && ZONES.includes(priorZone) && !ZONES.includes(savedZones[id])) {
      savedZones[id] = startZone;
      lsSet(LS("zones"), savedZones);
    }
    const startVisible = managedBy(al, id) ? al.visible.indexOf(id) >= 0 : !!defaultVisible;
    const startWeight = (managedBy(al, id) && al.weights[id] > 0) ? al.weights[id] : weight;
    // a work pane's real floor (layoutdefault.js)
    const floor = window.KLayout && KLayout.paneMin ? KLayout.paneMin(id) : 0;
    const p = {
      id, title, el, depGroup, minBase: Math.max(120, minWidth, floor), workFloor: floor > 0,
      get baseMinWidth() { return Math.round(this.minBase * boxK()); },
      // `minBeside` {paneId: px}: a larger floor while one of those panes shows in the same lane
      minBeside: minBeside && typeof minBeside === "object" ? minBeside : null,
      get minWidth() { return besideMin(this); },
      settings, settingsTitle,
      advanced: !!advanced,
      defaultWeight: weight, defaultOrder: defOrder, defaultVisible: !!defaultVisible,
      defaultZone: defZone, priorZone: ZONES.includes(priorZone) ? priorZone : null,
      weight: (typeof weights[id] === "number" && weights[id] > 0) ? weights[id] : startWeight,
      order: (typeof orders[id] === "number") ? orders[id]
        : typeof al?.orders?.[id] === "number" ? al.orders[id] : defOrder,
      zone: startZone,
      visible: (id in saved) ? !!saved[id] : startVisible,
    };
    // one tab per pane: click toggles visibility, double-click focuses, dragging reorders or docks
    p.wrap = document.createElement("span");
    p.wrap.className = "pill-wrap"; p.wrap.dataset.pane = id;
    p.pill = document.createElement("button");
    p.pill.type = "button"; p.pill.className = "pane-pill"; p.pill.dataset.pane = id;
    p.pill.textContent = title;
    p.pill.setAttribute("aria-pressed", String(p.visible));
    p.pill.setAttribute("aria-controls", el.id);
    p.pill.draggable = true;
    p.pill.onfocus = () => p.pill.scrollIntoView({block: "nearest", inline: "nearest"});
    p.pill.addEventListener("dragstart", e => beginPaneDrag(p, e));
    p.pill.addEventListener("dragend", endPaneDrag);
    p.pill.onclick = () => {
      if (p.lastDrag && Date.now() - p.lastDrag < 250) return;
      if (isMobile()) {
        // Phone: one maximised pane at a time, so the pills switch panes; no history entry for a phone-era focus.
        if (focusedPane === id) return;
        mobileAutoFocused = true;   // still a mobile-era focus: undone on exit
        mobilePick = "user";
        histLock = true;
        try { focusPane(id); } finally { histLock = false; }
        return;
      }
      if (focusedPane) {
        // Maximised: the focused pill restores the workspace; any other pill moves the maximise to it.
        if (focusedPane === id) {
          // an Advanced pane the workspace does not show takes its pill with it, so the Advanced menu takes the keys
          const held = document.activeElement === p.pill;
          focusPane(null);
          if (held && !p.pill.checkVisibility()) focusDoor(p);
          return;
        }
        pushLayoutHistory("switchmax-" + id);
        histLock = true;
        try { focusPane(id); }     // the previous one reverts to its own state
        finally { histLock = false; }
        return;
      }
      // Not maximised: a click shows or hides, deferred so a double click does not reflow hide -> show -> maximise.
      if (p._clickT) { clearTimeout(p._clickT); p._clickT = null; return; }
      p._clickT = setTimeout(() => {
        p._clickT = null;
        const held = document.activeElement === p.pill;
        setPaneVisible(id, !p.visible);
        // a pill that stays in the bar keeps the keyboard, since its next Enter is the same toggle
        if (held && !p.pill.checkVisibility()) focusDoor(p);
      }, 200);
    };
    p.pill.ondblclick = () => {
      if (p._clickT) { clearTimeout(p._clickT); p._clickT = null; }
      if (p.lastDrag && Date.now() - p.lastDrag < 250) return;
      maximisePane(id);                           // maximise, open or not
    };
    p.wrap.appendChild(p.pill);
    barPills.appendChild(p.wrap);
    panes.push(p);
    definePaneRow(p);
    enhancePaneHeader(p);
    applyPanes();
    scheduleMobileApply();
    if (layoutsInstalled) describeLayoutChips();
    announceRegistered(id);
  }

  // An Advanced pane's pill goes when its pane closes: the menu that brings the pane back takes the keyboard.
  // Whether a pane is open is a view setting the agent can change: one pane row per pane, whose set is the pill's own
  // show or hide (setPaneVisible). Maximise is not one: Esc ends it and a reload drops it.
  function paneRowId(id) { return "layout.pane." + id; }
  function definePaneRow(p) {
    if (p.pill.dataset) p.pill.dataset.setting = paneRowId(p.id);
    if (!window.KSettings || !KSettings.define) return;
    KSettings.define({ id: paneRowId(p.id), cat: "layout", label: p.title + " pane", type: "bool", page: "index",
      default: p.defaultVisible, help: "Show the " + p.title + " pane",
      pane: { get: () => !!(panes.find(x => x.id === p.id) || {}).visible, set: (v) => { setPaneVisible(p.id, !!v); } } });
  }
  // A person's show or hide, a layout restore or a reset reaches the table's readers (the agent's state).
  function notifyPaneRows() {
    if (!window.KSettings || !KSettings.paneChanged) return;
    panes.forEach((p) => KSettings.paneChanged(paneRowId(p.id)));
  }

  // One settings button per pane after its name, opening the dialog at its `settings: "<category>"`; none without
  // one, as a gear landing on somebody else's options is worse than none.
  // A header with a toolbar (Source, SASS) has its own gear, which opens the drawer, and the drawer's last button
  // opens the dialog (toolbar.js): two gears in one header were two doors to one thing.
  function mountPaneSettings(p, h, grip) {
    if (!p.settings || !window.KSettings || h.querySelector(".tb-core")) return;
    const cat = (KSettings.CATEGORIES || []).find((c) => c.id === p.settings);
    if (!cat) return;                       // an unknown section: say nothing
    const b = document.createElement("button");
    b.type = "button";
    b.className = "pane-setbtn";
    b.innerHTML = window.KIcons ? KIcons.svg("gear", { size: 15 })
      : '<span aria-hidden="true">&#9881;</span>';
    // This OS's key, as the header gear spells it (chrome.js): "Ctrl+," or "⌘,"; "Ctrl/⌘+," read as two keys.
    const mac = /Mac|iPhone|iPad/.test((navigator.platform || "") + " " + (navigator.userAgent || ""));
    const name = p.settingsTitle || cat.label + " settings";
    b.title = name + " (" + (mac ? "⌘," : "Ctrl+,") + ")";
    b.dataset.tip = "help";
    b.setAttribute("aria-label", name);
    b.onclick = () => { if (window.KSettingsDialog) KSettingsDialog.open(cat.id); };
    const title = h.querySelector(".pane-title");
    (title || grip).insertAdjacentElement("afterend", b);
  }

  function enhancePaneHeader(p) {
    // the first direct h2: Bindings has a second one, and async helpers can insert a panel first
    const h = p.el.querySelector(":scope > h2");
    if (!h) return;
    h.classList.add("pane-head");
    // a concise accessible name, not every grip/menu/control label concatenated
    h.setAttribute("aria-label", p.title);
    const grip = document.createElement("button");
    grip.type = "button"; grip.className = "pane-grip";
    if (window.KIcons) grip.innerHTML = KIcons.svg("grip", { size: 16 });
    else grip.textContent = "⠿";
    grip.draggable = true;
    grip.title = "Drag to move · click for layout actions · double-click to focus";
    grip.dataset.tip = "help";
    grip.setAttribute("aria-label", "Open " + p.title + " pane layout actions");
    grip.setAttribute("aria-haspopup", "true");
    grip.setAttribute("aria-expanded", "false");
    grip.addEventListener("dragstart", e => beginPaneDrag(p, e));
    grip.addEventListener("dragend", endPaneDrag);
    h.insertBefore(grip, h.firstChild);
    mountPaneSettings(p, h, grip);

    // window-style controls at the right edge: minimise (hide), maximise (focus), then the ⋯ menu
    const btnClose = document.createElement("button");
    btnClose.type = "button"; btnClose.className = "pane-winbtn pane-winclose";
    if (window.KIcons) btnClose.innerHTML = KIcons.svg("close", { size: 14 });
    else btnClose.textContent = "✕";
    btnClose.title = "Hide this pane; its tab in the pane bar brings it back";
    btnClose.dataset.tip = "help";
    btnClose.setAttribute("aria-label", "Close " + p.title + " pane");
    btnClose.onclick = () => {
      // closing the maximised pane un-maximises it too, so the workspace returns to its pre-focus panes
      pushLayoutHistory("close-" + p.id);
      histLock = true;
      try {
        if (focusedPane === p.id) focusPane(null);
        setPaneVisible(p.id, false);
      } finally { histLock = false; }
      focusDoor(p);
      announce(`${p.title} pane closed`);   // the focus rests on the bar, which says nothing of the close itself
    };
    const btnMax = document.createElement("button");
    btnMax.type = "button"; btnMax.className = "pane-winbtn pane-winmax";
    if (btnMax.dataset) btnMax.dataset.notSetting = "a momentary view: Esc restores";
    // a phone shows one pane at a time and has no workspace to restore (the button is not drawn there)
    btnMax.onclick = () => { if (!(isMobile() && focusedPane === p.id)) focusPane(focusedPane === p.id ? null : p.id); };
    p.btnMax = btnMax;
    // the second maximise, drawn only while this pane is maximised: the pane takes the whole page;
    // its own header stays, so this button, or Esc, brings the page back
    const btnFull = document.createElement("button");
    btnFull.type = "button"; btnFull.className = "pane-winbtn pane-winfull";
    if (btnFull.dataset) btnFull.dataset.notSetting = "a momentary view: Esc restores";
    btnFull.onclick = () => setFullPage(!fullPage);
    p.btnFull = btnFull;
    const menu = document.createElement("details");
    menu.className = "pane-menu";
    menu.innerHTML =
      `<summary title="${esc(p.title)} pane layout actions" data-tip="help" aria-label="${esc(p.title)} pane layout actions">⋮</summary>
       <div class="pane-menu-pop">
         <button type="button" data-pane-action="left">← Move left</button>
         <button type="button" data-pane-action="right">Move right →</button>
         <button type="button" data-pane-action="dock"></button>
       </div>`;
    menu.addEventListener("click", e => {
      const b = e.target.closest("[data-pane-action]");
      if (!b) return;
      const act = b.dataset.paneAction;
      if (act === "left") movePane(p.id, -1);
      else if (act === "right") movePane(p.id, 1);
      else if (act === "dock") setPaneZone(p.id, p.zone === "main" ? "bottom" : "main");
      menu.open = false;
      grip.focus();
    });
    p.menu = menu;
    p.menuLeft = menu.querySelector('[data-pane-action="left"]');
    p.menuRight = menu.querySelector('[data-pane-action="right"]');
    p.menuDock = menu.querySelector('[data-pane-action="dock"]');
    menu.addEventListener("toggle", () => {
      grip.setAttribute("aria-expanded", String(menu.open));
      // the header's stacking context caps the menu's z-index: raise it while open, so a menu that opens upward is
      // drawn over the pane above
      h.classList.toggle("pane-menu-open", menu.open);
      if (menu.open) {
        closeFloatingMenus(menu);
        // a key's open already moved the focus into the menu: keep the grip
        if (!menu.contains(document.activeElement)) menu._paneOpener = document.activeElement;
        // under the grip, the menu's one door (chrome.css hides the ⋮)
        placePop(grip, menu.querySelector(".pane-menu-pop"), { align: "start" });
      }
    });
    grip.addEventListener("click", (e) => {
      if (p.lastDrag && Date.now() - p.lastDrag < 250) return;
      menu.open = !menu.open;
      // opened by a key (detail 0): the focus goes to the first item; Escape gives it back to the grip
      if (menu.open && e.detail === 0) {
        menu._paneOpener = grip;
        const first = menuItems()[0];
        if (first) first.focus();
      }
    });
    const menuItems = () => [...menu.querySelectorAll(".pane-menu-pop button:not(:disabled)")];
    menu.querySelector(".pane-menu-pop").addEventListener("keydown", menuKeys(menuItems));
    grip.addEventListener("dblclick", () => {
      menu.open = false;              // the two preceding clicks must not leave a popover behind
      focusPane(p.id);
    });
    const box = document.createElement("span");
    box.className = "pane-winbtns";
    box.appendChild(menu);         // ••• menu (left); while maximised, ⛶ the whole page comes next (updatePaneControls)
    box.appendChild(btnMax);       // ▢ maximise (middle)
    box.appendChild(btnClose);     // ✕ close (right)
    h.appendChild(box);
  }

  // A double-click on a pill maximises its pane, open or not; on the maximised pane it restores the workspace.
  function maximisePane(id) {
    const p = panes.find(x => x.id === id);
    if (!p) return;
    // a phone's tap already showed the pane, and a phone has no workspace to restore, so a double tap does no more
    if (isMobile()) return;
    pushLayoutHistory("maximise-" + id);
    histLock = true;                 // show + focus is one undo step
    try {
      if (focusedPane === id) focusPane(null);
      else focusPane(id);   // display it; persistent visibility is untouched
    } finally { histLock = false; }
  }

  // renamed panes: `wave` became the output pane's waveform tab
  const PANE_ALIAS = { wave: "output" };
  const paneId = (id) => (panes.some(x => x.id === id) ? id : (PANE_ALIAS[id] || id));
  function setPaneVisible(id, visible) {
    id = paneId(id);
    const p = panes.find(x => x.id === id);
    if (!p || p.visible === !!visible) return;
    pushLayoutHistory("vis-" + id);
    // A work-lane pane that does not fit beside the others' floors opens in the dock, so the source is never squeezed
    // to a strip (the atlas once left it 70-140 px); the source and SASS panes never leave the lane.
    if (visible && p.zone === "main" && !p.workFloor && !isMobile() && !fitsLane(p)) {
      p.zone = "bottom";
      p.order = orderedIn("bottom").reduce((m, q) => q === p ? m : Math.max(m, q.order + 1), 0);
      const savedZones = lsGet(LS("zones"), {});
      savedZones[id] = "bottom"; lsSet(LS("zones"), savedZones);
      persistOrder();
      announce(`${p.title} opened in the bottom dock: the work lane has no room for it`);
    }
    p.visible = !!visible;
    const pinned = pinnedHost();
    if (!p.visible && pinned && p.el.contains(pinned)) unpin();
    if (!p.visible && focusedPane === id) focusedPane = null;
    persistWorkspace();
    applyPanes();
  }

  // A door to a pane already on screen still answers: the pane's edge lights for a moment (no motion, so it shows
  // under reduced motion too).
  function flashPane(id) {
    const p = panes.find(x => x.id === paneId(id));
    if (!p || !p.el) return;
    clearTimeout(p.flashT);
    p.el.classList.add("pane-flash");
    p.flashT = setTimeout(() => p.el.classList.remove("pane-flash"), 900);
  }

  function orderedIn(zone) {
    return panes.filter(p => p.zone === zone)
      .sort((a, b) => a.order - b.order || panes.indexOf(a) - panes.indexOf(b));
  }
  function orderedPanes() { return ZONES.flatMap(orderedIn); }
  // The list of panes has its own order (Execution first, then Source, SASS, Diff and Editor), which says nothing
  // about where a pane is drawn: these five lead, and every other pane follows as the
  // lanes order them. It is the default only: a person's own order (a pill dropped on the list) replaces it.
  const LIST_FIRST = ["output", "orig", "sass", "diff", "editor"];
  // pill order: the list's own (the person's once it names a pane of this page, panes it does not name appended), or
  // lane order while the tabs follow the panes (layout.pillCustom off)
  function pillOrdered() {
    const ord = orderedPanes();
    if (!pillCustom) return ord;
    const byId = {};
    ord.forEach(p => { byId[p.id] = p; });
    const out = [], own = Array.isArray(pillOrder) ? pillOrder.filter(id => byId[id]) : [];
    (own.length ? own : LIST_FIRST).forEach(id => {
      if (byId[id]) { out.push(byId[id]); delete byId[id]; }
    });
    ord.forEach(p => { if (byId[p.id]) out.push(p); });
    return out;
  }
  function reorderPillList(id, beforeId) {
    const ids = pillOrdered().map(p => p.id).filter(x => x !== id);
    let at = beforeId ? ids.indexOf(beforeId) : -1;
    if (at < 0) at = ids.length;
    ids.splice(at, 0, id);
    pillOrder = ids;
    lsSet(LS("pillorder"), pillOrder);
    applyPanes();
    const p = panes.find(x => x.id === id);
    if (p) announce(`${p.title} pill reordered (list only)`);
  }
  function visiblePanes(zone, forDisplay) {
    // focus mode displays only the focused pane, even a persistently hidden one
    if (forDisplay && focusedPane) {
      const f = panes.find(p => p.id === focusedPane && p.zone === zone);
      return f ? [f] : [];
    }
    return orderedIn(zone).filter(p => p.visible);
  }

  function persistOrder() {
    persistWorkspace();
  }

  function movePane(id, dir) {
    const p = panes.find(x => x.id === id);
    if (!p) return;
    // a visible pane moves against visible neighbours, so an action never appears to do nothing
    const peers = orderedIn(p.zone).filter(x => !p.visible || x.visible);
    const i = peers.indexOf(p), j = i + dir;
    if (i < 0 || j < 0 || j >= peers.length) return;
    pushLayoutHistory("move-" + id);
    const other = peers[j], old = p.order;
    p.order = other.order; other.order = old;
    persistOrder();
    applyPanes();
    announce(`${p.title} moved ${dir < 0 ? "left" : "right"}`);
  }

  function setPaneZone(id, zone, beforeId) {
    const p = panes.find(x => x.id === id);
    if (!p || !ZONES.includes(zone)) return;
    pushLayoutHistory("zone-" + id);
    p.zone = zone;
    const target = orderedIn(zone).filter(x => x !== p);
    let at = beforeId ? target.findIndex(x => x.id === beforeId) : -1;
    if (at < 0) at = target.length;
    target.splice(at, 0, p);
    target.forEach((x, i) => { x.order = i; });
    for (const other of ZONES) if (other !== zone)
      orderedIn(other).forEach((x, i) => { x.order = i; });
    const savedZones = lsGet(LS("zones"), {});
    savedZones[id] = zone; lsSet(LS("zones"), savedZones);
    persistOrder();
    applyPanes();
    announce(`${p.title} moved to ${zone === "bottom" ? "bottom dock" : "work lane"}`);
  }

  // Mobile (≤700px): tiles are unusable, so one pane is auto-focused and the pills switch it; focus is never
  // persisted, so a phone visit cannot corrupt a desktop layout.
  const MOBILE_MQ = typeof window.matchMedia === "function"
    ? window.matchMedia("(max-width: 700px)") : null;
  function isMobile() { return !!(MOBILE_MQ && MOBILE_MQ.matches); }
  let mobileApplyT = null, mobileAutoFocused = false;
  // What picked the mobile focus: "final" (the source pane or its stand-in), "fallback" (the source is not
  // registered yet; app.js registers it after its fetch) or "user" (a pill tap).
  let mobilePick = null, mobileFallbackT = null;
  function mobileFocus(id, pick) {
    if (!id) return;
    mobileAutoFocused = true;
    mobilePick = pick;
    histLock = true;
    try { focusPane(id); } finally { histLock = false; }
  }
  function applyMobileMode() {
    document.body.classList.toggle("ks-mobile", isMobile());
    if (!grid) return;
    // a window narrowed to a phone's width, or a phone turned upright, ends the whole-page state, which a phone lacks
    if (fullPage && isMobile()) setFullPage(false);
    // the full-page button is offered off a phone only, and a maximised pane returns below without a fresh layout
    const shown = focusedPane && panes.find(x => x.id === focusedPane);
    if (shown) updatePaneControls(shown);
    if (isMobile()) {
      const vis = orderedPanes().filter(p => p.visible);
      const orig = panes.find(p => p.id === "orig");
      if (focusedPane) {
        if (mobilePick === "fallback" && orig && orig.visible)
          mobileFocus("orig", "final");
        return;
      }
      if (orig) {
        // a hidden pane can be focused, so an all-hidden layout still gets the source pane
        mobileFocus(orig.visible || !vis.length ? "orig"
                    : vis[0].id, "final");
      } else if (!mobileFallbackT) {
        mobileFallbackT = setTimeout(() => {
          mobileFallbackT = null;
          if (!isMobile() || focusedPane) return;
          const v = orderedPanes().filter(p => p.visible);
          const pick = v[0] || panes[0];
          if (pick) mobileFocus(pick.id, "fallback");
        }, 1500);
      }
    } else if (mobileAutoFocused && focusedPane) {
      mobileAutoFocused = false; mobilePick = null;
      histLock = true;
      try { focusPane(null); } finally { histLock = false; }
    }
  }
  // deferred one tick: the source registers last (app.js), so a boot-time pick would land on a hidden pane
  function scheduleMobileApply() {
    if (mobileApplyT) return;
    mobileApplyT = setTimeout(() => { mobileApplyT = null; applyMobileMode(); }, 0);
  }
  if (MOBILE_MQ) {
    const onMq = () => scheduleMobileApply();
    if (MOBILE_MQ.addEventListener) MOBILE_MQ.addEventListener("change", onMq);
    else if (MOBILE_MQ.addListener) MOBILE_MQ.addListener(onMq);
  }

  // The code views share one selection, so a pin made in one of them follows the maximise to another, which shows
  // the lit line scrolled into view (it used to be lost on the way from SASS to Source).
  const CODE_VIEWS = ["orig", "sass", "ptx", "split"];
  function focusPane(id) {
    // maximise displays a hidden pane without changing its persistent visibility
    if (id) id = paneId(id);
    // a phone shows one pane at a time and has no workspace to restore, so a restore (H5 ending its expand, say) keeps
    // the pane on screen rather than drawing every pane in slivers; with none yet, applyMobileMode picks one
    if (!id && isMobile() && grid && focusedPane) id = focusedPane;
    const p = id && panes.find(x => x.id === id);
    const was = panes.find(x => x.id === focusedPane);
    if ((p ? p.id : null) !== focusedPane) pushLayoutHistory("focus");
    // Any other pin whose pane the focus is about to hide would freeze all hover input with no visible release, so it
    // goes. A pin that follows is released as any pin is, by Escape or a click. A pin that lights its own view only
    // (a register's, pinIsLocal) would light nothing in the other one, so it goes too.
    const pinned = pinnedHost();
    const home = pinned && panes.find(x => x.el.contains(pinned));
    const follows = !!(p && home && p !== home && CODE_VIEWS.includes(p.id) && CODE_VIEWS.includes(home.id)
      && !pinIsLocal());
    if (pinActive() && !follows && (!p || !pinned || !p.el.contains(pinned))) unpin();
    // read before applyPanes, which removes the full-page button and so may drop the keyboard onto the body
    const hadKeys = !!(was && was.el.contains(document.activeElement));
    focusedPane = p ? p.id : null;
    applyPanes();
    // the pane now shown was hidden when the pin lit it; once it has its size, it scrolls to the lit rows
    if (follows) requestAnimationFrame(() => requestAnimationFrame(repick));
    // a pane the workspace does not show goes away here, and the keyboard with it, unless its door takes the focus
    const held = document.activeElement;
    if (was && was !== p && hadKeys && !(was.el.contains(held) && held.checkVisibility())) focusDoor(was);
    // a phone keeps its one pane on Escape, so it has no workspace to send the person back to; a pin the pane keeps
    // takes an Escape before the workspace does (the keydown handler below), and a pinned tip may take one before it
    announce(!p ? "Workspace restored" : isMobile() ? `${p.title} shown`
      : pinActive() ? `${p.title} focused. Escape releases the pin before it restores the workspace.`
      : `${p.title} focused. Press Escape to restore the workspace.`);
  }

  let colRaf = 0;
  function scheduleRelayoutColumns() {
    if (colRaf) return;
    colRaf = requestAnimationFrame(() => {
      colRaf = 0;
      for (const zone of ZONES) setZoneColumns(zone, visiblePanes(zone, true));
    });
  }
  function setZoneColumns(zone, vis) {
    const weightSum = vis.reduce((sum, p) => sum + p.weight, 0);
    // CSS Grid leaves space unused when the flex factors sum below one: scale the rendered factors only
    const flexScale = weightSum > 0 && weightSum < 1 ? 1 / weightSum : 1;
    zones[zone].style.gridTemplateColumns = vis.length
      ? vis.map(p => `minmax(${p.minWidth}px, ${p.weight * flexScale}fr)`).join(" 7px ")
      : "minmax(0, 1fr)";
  }

  // A pane offered but not working yet (the atlas without a viewer): a dashed pill with the reason; "" clears it.
  function setPillNote(id, note) {
    const p = panes.find(x => x.id === paneId(id));
    if (!p) return;
    p.pillNote = String(note || "");
    updatePaneControls(p);
  }

  function updatePaneControls(p) {
    const peers = orderedIn(p.zone).filter(x => !p.visible || x.visible);
    const i = peers.indexOf(p);
    p.wrap.dataset.zone = p.zone;
    p.pill.setAttribute("aria-pressed",
      String(focusedPane ? focusedPane === p.id : p.visible));
    const dockText = p.zone === "bottom" ? "bottom dock" : "work lane";
    // a dock pill's ↓ (chrome_panes.css) is said in its tip, which stays within a help tip's 90 characters
    p.pill.title = (focusedPane
      ? (focusedPane === p.id
          ? "Maximised: click to restore the workspace"
          : "Click to maximise this pane instead")
      : p.zone === "bottom" ? "↓ bottom dock · click to show or hide · double-click to maximise"
      : "Click to show or hide · double-click to maximise") +
      (!focusedPane && p.zone === "bottom" ? " · drag to move" : " · drag to reorder or dock");
    p.pill.dataset.tip = "help";
    p.pill.setAttribute("aria-label", `${p.title} pane; opens in ${dockText}`);
    p.pill.classList.toggle("pill-setup", !!p.pillNote);
    // an info tip: the reader needs the reason with help tips off
    if (p.pillNote) {
      p.pill.title = p.pillNote;
      delete p.pill.dataset.tip;
      p.pill.setAttribute("aria-label", `${p.title} pane; needs setup`);
    }
    // a pane may have no standard header; its pill and drag/drop still work
    if (p.menuLeft) p.menuLeft.disabled = i <= 0;
    if (p.menuRight) p.menuRight.disabled = i < 0 || i >= peers.length - 1;
    if (p.menuDock) p.menuDock.textContent = p.zone === "main"
      ? "↓ Move to bottom dock" : "↑ Move to work lane";
    if (p.btnMax) {
      const on = focusedPane === p.id;
      if (window.KIcons) p.btnMax.innerHTML = KIcons.svg(on ? "restore" : "maximize", { size: 14 });
      else p.btnMax.textContent = on ? "❐" : "▢";
      p.btnMax.title = on
        ? "Restore the workspace (Esc)"
        : "Maximise this pane; the others hide until restored";
      p.btnMax.dataset.tip = "help";
      p.btnMax.setAttribute("aria-label",
        on ? "Restore workspace" : "Maximise " + p.title + " pane");
      p.btnMax.setAttribute("aria-pressed", String(on));
    }
    if (p.btnFull) {
      const on = fullPage && focusedPane === p.id;
      // in the header only while it is offered, so a pane that is not maximised has the buttons it always had
      const offered = focusedPane === p.id && !isMobile();
      if (offered && !p.btnFull.isConnected) p.btnMax.before(p.btnFull);
      else if (!offered && p.btnFull.isConnected) {
        if (document.activeElement === p.btnFull) {
          p.btnMax.focus();
          // a phone hides the maximise button, so there the keyboard goes to the pane's door
          if (document.activeElement !== p.btnMax) focusDoor(p);
        }
        p.btnFull.remove();
      }
      if (window.KIcons) p.btnFull.innerHTML = KIcons.svg(on ? "fullscreen-exit" : "fullscreen", { size: 14 });
      else p.btnFull.textContent = "⛶";
      p.btnFull.title = on ? "Show the page header and bars again (Esc restores the workspace)"
        : "Fill the whole page: hide the header and the bars above the panes";
      p.btnFull.dataset.tip = "help";
      p.btnFull.setAttribute("aria-label", on ? "Show the page header again" : "Fill the whole page with " + p.title);
      p.btnFull.setAttribute("aria-pressed", String(on));
    }
  }

  // The whole page for the maximised pane, or back; with no pane maximised it is always off.
  function setFullPage(on) {
    fullPage = !!on && !!focusedPane && !isMobile();
    applyPanes();
    announce(fullPage ? "The pane fills the page. Press Escape to restore the workspace." : "Page header shown");
  }

  // Monaco's automaticLayout fires a frame late and can miss a maximise: relayout embeds on every geometry change.
  function relayoutEmbeds() {
    const mo = window.monaco;
    if (!mo || !mo.editor) return;
    try {
      if (mo.editor.getEditors) mo.editor.getEditors().forEach(e => e.layout());
      if (mo.editor.getDiffEditors)
        mo.editor.getDiffEditors().forEach(e => e.layout());
    } catch (_) { /* an editor mid-teardown; the next pass retries */ }
  }
  // some browsers apply the grid change a frame later: run once more on the next frame, coalesced
  let _relayoutRaf = 0;
  function scheduleRelayout() {
    if (_relayoutRaf || !window.requestAnimationFrame) { relayoutEmbeds(); return; }
    _relayoutRaf = requestAnimationFrame(() => { _relayoutRaf = 0; relayoutEmbeds(); });
  }

  // Which panes are on screen changed, so chrome that belongs to one pane can follow it.
  function applyPanes() {
    applyPanesNow();
    // Close all panes has nothing to close once every pane is shut; a press that shut them rests on the menu
    if (layCloseBtn) {
      layCloseBtn.disabled = !panes.some(p => p.visible);
      if (layCloseBtn.disabled && document.activeElement === layCloseBtn) KFocus.rest(layCloseBtn.parentElement);
    }
    notifyPaneRows();
    flushShown();         // a pane shown now paints before its listeners hear of it
    try { document.dispatchEvent(new CustomEvent("kscope:panes-applied")); }
    catch (e) { /* a listener threw; the layout still stands */ }
  }

  function applyPanesNow() {
    const ord = orderedPanes();
    // the down-arrow suffix on bottom-lane pills marks the pane's home even while hidden
    // A pill moved in the DOM loses the keyboard, so the row is only touched when its order changed.
    const wraps = pillOrdered().map(p => p.wrap), kids = barPills.children;
    if (wraps.some((w, i) => kids[kids.length - wraps.length + i] !== w)) wraps.forEach(w => barPills.appendChild(w));
    // whatever ended the maximise (Esc, the restore button, a closed pane, an undo) ends the whole page with it
    if (fullPage && (!focusedPane || isMobile())) fullPage = false;
    document.body.classList.toggle("ks-fullpage", fullPage);
    ord.forEach(p => {
      const shown = focusedPane ? (focusedPane === p.id) : p.visible;
      p.el.style.display = shown ? "" : "none";
      p.pill.classList.toggle("on", shown);
      p.pill.classList.toggle("off", !shown);
      p.pill.classList.toggle("focused", focusedPane === p.id);
      if (p.advanced) p.wrap.hidden = !(p.visible || focusedPane === p.id);
      p.el.classList.toggle("pane-focused", focusedPane === p.id);
      p.el.dataset.paneId = p.id;
      p.el.dataset.zone = p.zone;
      updatePaneControls(p);
    });
    renderAdvMenu();
    if (!grid) return;
    grid.classList.toggle("pane-focus-mode", !!focusedPane);
    for (const zone of ZONES) {
      const z = zones[zone];
      z.querySelectorAll(":scope > .pane-divider").forEach(d => d.remove());
      const zoneOrd = orderedIn(zone);
      // move panes only when out of place: a moved element loses its scroll (the SASS listing jumped to top)
      const tail = Array.from(z.children).slice(-zoneOrd.length);
      if (tail.length !== zoneOrd.length || zoneOrd.some((p, i) => tail[i] !== p.el))
        zoneOrd.forEach(p => z.appendChild(p.el));
      const vis = visiblePanes(zone, true);
      for (let i = 1; i < vis.length; i++) {
        const d = makeColumnDivider(zone, i);
        z.insertBefore(d, vis[i].el);
      }
      const exposeEmpty = !!draggingPane && !focusedPane;
      z.hidden = vis.length === 0 && !exposeEmpty;
      z.classList.toggle("pane-zone-empty", vis.length === 0);
      setZoneColumns(zone, vis);
    }
    const fc = bar && bar.querySelector(".pb-focus-chip");
    if (fc) {
      const p = panes.find(x => x.id === focusedPane);
      fc.hidden = !p;
      fc.textContent = p ? "↩ restore" : "";
      fc.title = p ? "Restore all workspace panes (Esc)" : "";
      fc.dataset.tip = "help";
    }
    applyWorkspaceRows();
    relayoutEmbeds();
    scheduleRelayout();
  }

  function makeColumnDivider(zone, i) {
    const vis = visiblePanes(zone, true);
    const d = document.createElement("div");
    d.className = "pane-divider";
    d.title = "Drag to resize · arrow keys resize · double-click resets widths";
    d.dataset.tip = "help";
    d.dataset.i = i; d.dataset.zone = zone; d.tabIndex = 0;
    d.setAttribute("role", "separator");
    d.setAttribute("aria-orientation", "vertical");
    d.setAttribute("aria-label", vis[i - 1] && vis[i]
      ? `Resize ${vis[i - 1].title} and ${vis[i].title} panes`
      : `Resize panes in ${zone === "bottom" ? "bottom dock" : "work lane"}`);
    d.setAttribute("aria-valuemin", "0");
    d.setAttribute("aria-valuemax", "100");
    updateColumnDividerValue(d, vis, i);
    d.addEventListener("pointerdown", e => startColumnDrag(d, e));
    d.addEventListener("dblclick", resetWidths);
    d.addEventListener("keydown", e => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      pushLayoutHistory("colkey");
      resizeColumns(zone, i, (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 72 : 24));
      persistWeights();
    });
    return d;
  }

  function persistWeights() {
    persistWorkspace();
  }

  function updateColumnDividerValue(div, vis, i) {
    if (!div || !vis[i - 1] || !vis[i]) return;
    const pair = vis[i - 1].weight + vis[i].weight;
    const pct = pair > 0 ? Math.round(100 * vis[i - 1].weight / pair) : 50;
    div.setAttribute("aria-valuenow", String(pct));
    div.setAttribute("aria-valuetext", `${vis[i - 1].title} ${pct} percent, ${vis[i].title} ${100 - pct} percent`);
  }

  function updateColumnDividerValues(zone, vis) {
    zones[zone].querySelectorAll(":scope > .pane-divider").forEach(div =>
      updateColumnDividerValue(div, vis, +div.dataset.i));
  }

  function resetWidths() {
    pushLayoutHistory("wreset");
    panes.forEach(p => { p.weight = resetWeight(p); });
    // as with the dock: the window's own widths are recorded as nothing
    if (winLayout() && !lsUsed("panes") && !lsUsed("order") && lsGet(LS("dockratio"), null) == null) {
      lsDel(LS("weights")); initialWeights = {};
    } else persistWeights();
    for (const zone of ZONES) {
      const vis = visiblePanes(zone, true);
      setZoneColumns(zone, vis);
      updateColumnDividerValues(zone, vis);
    }
  }

  function resizeColumns(zone, i, dx, initialWidths) {
    const vis = visiblePanes(zone, true);
    if (!vis[i - 1] || !vis[i]) return;
    const widths = initialWidths || vis.map(p => p.el.getBoundingClientRect().width);
    // the shrinking side gives from the pane by the sash first, then beyond, so a floored neighbour never locks it
    const slack = (k) => Math.max(0, widths[k] - vis[k].minWidth);
    const side = dx > 0 ? vis.map((_, k) => k).filter(k => k >= i)
      : vis.map((_, k) => k).filter(k => k <= i - 1).reverse();
    dx = Math.sign(dx) * Math.min(Math.abs(dx), side.reduce((sum, k) => sum + slack(k), 0));
    vis.forEach((p, k) => { p.weight = widths[k]; });
    let need = Math.abs(dx);
    for (const k of side) {
      const take = Math.min(need, slack(k));
      vis[k].weight -= take; need -= take;
    }
    vis[dx > 0 ? i - 1 : i].weight += Math.abs(dx);
    normalizeWeights(vis);
    setZoneColumns(zone, vis);
    updateColumnDividerValues(zone, vis);
  }

  // Cascade drag: the left pane shrinks with the mouse, and PAD px past its floor the next pane left is consumed
  // (pinned at min). A ratchet: dragging back regrows the active pane only; PAD stops accidental cascades.
  function cascadeResize(zone, i, st, mouseX, orig, PAD) {
    const vis = visiblePanes(zone, true);
    const a = st.active;
    if (!vis[i] || !vis[a]) return;
    const dx = mouseX - st.baseX;                   // < 0 dragging left
    const aMin = vis[a].minWidth;
    let consumedFreed = 0;                           // width freed by pinned panes
    for (let k = a + 1; k <= i - 1; k++)
      consumedFreed += orig[k] - vis[k].minWidth;
    // a cascaded pane never grows past its base; the un-cascaded neighbour grows until vis[i] hits its min
    const grownCap = (a === i - 1)
      ? orig[a] + (orig[i] - vis[i].minWidth) : st.baseW;
    const aW = Math.max(aMin, Math.min(grownCap, st.baseW + dx));
    const freed = consumedFreed + (orig[a] - aW);    // total handed to vis[i]
    vis.forEach((p, k) => {
      p.weight = (k < a) ? orig[k]
        : (k === a) ? aW
        : (k <= i - 1) ? vis[k].minWidth
        : (k === i) ? orig[k] + freed
        : orig[k];
    });
    normalizeWeights(vis);
    setZoneColumns(zone, vis);
    updateColumnDividerValues(zone, vis);
    if (dx < 0 && a > 0 && (aMin - (st.baseW + dx)) > PAD) {
      st.active = a - 1;
      st.baseW = orig[a - 1];        // its untouched current width
      st.baseX = mouseX;             // it starts from here: the dead-zone is spent
    }
  }

  function startColumnDrag(div, e) {
    if (e.button !== 0) return;
    e.preventDefault();
    const zone = div.dataset.zone;
    const vis = visiblePanes(zone, true);
    const i = +div.dataset.i;                       // between vis[i-1] and vis[i]
    if (!vis[i - 1] || !vis[i]) return;
    pushLayoutHistory("coldrag");                   // one undo step per gesture
    // freeze every visible pane at its pixel width (fr = px keeps proportions exact)
    const widths = vis.map(p => p.el.getBoundingClientRect().width);
    const CASCADE_PAD = 46;
    const st = { active: i - 1, baseX: e.clientX, baseW: widths[i - 1] };
    dragSash(div, e, "pane-resizing", (ev) => cascadeResize(zone, i, st, ev.clientX, widths, CASCADE_PAD), () => {
      persistWeights();
      relayoutEmbeds();     // snap embedded Monaco editors to the final widths
    });
  }

  // A sash drag under pointer capture: `move` follows the pointer, `end` runs once on release, cancel or blur.
  function dragSash(el, e, bodyClass, move, end) {
    try { el.setPointerCapture(e.pointerId); } catch (_err) { /* optional */ }
    el.classList.add("dragging");
    document.body.classList.add(bodyClass);
    const up = () => {
      document.removeEventListener("pointermove", move);
      document.removeEventListener("pointerup", up);
      document.removeEventListener("pointercancel", up);
      window.removeEventListener("blur", up);
      el.removeEventListener("lostpointercapture", up);
      try {
        if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
      } catch (_err) { /* pointer already gone */ }
      el.classList.remove("dragging");
      document.body.classList.remove(bodyClass);
      end();
    };
    document.addEventListener("pointermove", move);
    document.addEventListener("pointerup", up);
    document.addEventListener("pointercancel", up);
    window.addEventListener("blur", up);
    el.addEventListener("lostpointercapture", up);
  }

  // The first edit saves the complete layout on screen, including defaults the profile never stored.
  // Merge records because a lazily registered pane may already have a saved choice.
  function persistWorkspace() {
    for (const [key, field] of [["panes", "visible"], ["weights", "weight"], ["order", "order"], ["zones", "zone"]]) {
      const saved = lsGet(LS(key), {});
      panes.forEach(p => { saved[p.id] = p[field]; });
      lsSet(LS(key), saved);
      if (key === "weights") initialWeights = saved;
    }
    lsSet(LS("dockratio"), dockRatio);
  }
  function persistDockRatio() { persistWorkspace(); }

  function workspaceRowMins() {
    const avail = Math.max(0, grid.getBoundingClientRect().height - 8);
    const total = MIN_MAIN_HEIGHT + MIN_BOTTOM_HEIGHT;
    if (avail >= total) return { main: MIN_MAIN_HEIGHT, bottom: MIN_BOTTOM_HEIGHT };
    // at very short heights scale both minima rather than overflow the workspace
    const main = Math.floor(avail * MIN_MAIN_HEIGHT / total);
    return { main, bottom: Math.max(0, avail - main) };
  }

  // The dock's share is of the room under the header and the pane bar, so a strip that comes or goes between them
  // (a notice, the state bar, a banner, the register view at the top) takes its height from the work lane only and
  // the dock keeps its pixels.
  function dockRoom() {
    const head = document.querySelector("body > header"), g = grid.getBoundingClientRect();
    const top = (head ? head.getBoundingClientRect().bottom : g.top) + (bar ? bar.getBoundingClientRect().height : 0);
    return Math.max(1, g.bottom - top - 8);
  }

  function applyWorkspaceRows() {
    if (!grid) return;
    const both = !zones.main.hidden && !zones.bottom.hidden && !focusedPane;
    rowDivider.hidden = !both;
    if (both) {
      const r = shownDock(), mins = workspaceRowMins();
      const avail = Math.max(0, grid.getBoundingClientRect().height - 8);
      const bottom = Math.max(mins.bottom, Math.min(avail - mins.main, r * dockRoom()));
      grid.style.gridTemplateRows = `minmax(0, 1fr) 8px ${bottom}px`;
      rowDivider.setAttribute("aria-valuenow", String(Math.round(r * 100)));
    } else {
      grid.style.gridTemplateRows = "minmax(0, 1fr)";
    }
  }

  function resizeRowsBy(dy, start) {
    if (rowDivider.hidden) return;
    const top0 = start ? start.top : zones.main.getBoundingClientRect().height;
    const bot0 = start ? start.bottom : zones.bottom.getBoundingClientRect().height;
    const mins = workspaceRowMins();
    dy = Math.max(-(top0 - mins.main), Math.min(bot0 - mins.bottom, dy));
    dockRatio = Math.max(MIN_DOCK_RATIO, Math.min(MAX_DOCK_RATIO, (bot0 - dy) / dockRoom()));
    applyWorkspaceRows();
  }

  function startRowDrag(e) {
    if (e.button !== 0 || rowDivider.hidden) return;
    e.preventDefault();
    pushLayoutHistory("rowdrag");                   // one step per drag gesture
    const y0 = e.clientY;
    const start = {
      top: zones.main.getBoundingClientRect().height,
      bottom: zones.bottom.getBoundingClientRect().height,
    };
    dragSash(rowDivider, e, "pane-row-resizing", ev => resizeRowsBy(ev.clientY - y0, start), persistDockRatio);
  }

  function beginPaneDrag(p, e) {
    draggingPane = p;
    p.lastDrag = Date.now();
    if (e.dataTransfer) {
      e.dataTransfer.effectAllowed = "move";
      e.dataTransfer.setData("text/x-kernelscope-pane", p.id);
      e.dataTransfer.setData("text/plain", p.id);
    }
    document.body.classList.add("pane-dragging");
    p.el.classList.add("pane-drag-source");
    applyPanes();                              // expose an empty target lane
  }

  function clearPillDropMarks() {
    if (!barPills) return;
    barPills.querySelectorAll(".pill-drop-before, .pill-drop-after")
      .forEach(w => w.classList.remove("pill-drop-before", "pill-drop-after"));
  }

  function endPaneDrag() {
    if (draggingPane) draggingPane.lastDrag = Date.now();
    draggingPane = null;
    document.body.classList.remove("pane-dragging");
    panes.forEach(p => p.el.classList.remove("pane-drag-source"));
    clearDropPreview();
    clearPillDropMarks();
    applyPanes();
  }

  function clearDropPreview() {
    ZONES.forEach(name => zones[name] && zones[name].classList.remove("pane-drop-target", "pane-drop-end"));
    panes.forEach(p => p.el.classList.remove("pane-drop-before"));
  }

  function dragOverZone(zone, e) {
    if (!draggingPane || focusedPane) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "move";
    clearDropPreview();
    const z = zones[zone];
    z.classList.add("pane-drop-target");
    const candidates = visiblePanes(zone, false).filter(p => p !== draggingPane);
    const before = candidates.find(p => {
      const r = p.el.getBoundingClientRect();
      return e.clientX < r.left + r.width / 2;
    });
    if (before) before.el.classList.add("pane-drop-before");
    else z.classList.add("pane-drop-end");
  }

  function dropInZone(zone, e) {
    if (!draggingPane || focusedPane) return;
    e.preventDefault();
    pushLayoutHistory("drop");
    const before = panes.find(p => p.el.classList.contains("pane-drop-before"));
    const p = draggingPane;
    histLock = true;                 // the whole drop is one undo step
    try {
      if (!p.visible) {
        p.visible = true;
        const saved = lsGet(LS("panes"), {});
        saved[p.id] = true; lsSet(LS("panes"), saved);
      }
      clearDropPreview();
      setPaneZone(p.id, zone, before && before.id);
    } finally { histLock = false; }
  }

  // Details used as popovers: a click or the keyboard's focus elsewhere dismisses them (focus left under an open menu
  // would ring a control the menu covers), and Escape closes the topmost first.
  const keepOpenFor = (e) => {
    const t = e.target instanceof Element ? e.target : null;
    if (!t) return null;
    // the grip is a second trigger for its sibling <details>: inside, so a click can toggle an open menu closed
    const grip = t.closest(".pane-grip");
    return grip ? grip.parentElement.querySelector(".pane-menu") : t.closest(FLOATING_DETAILS);
  };
  document.addEventListener("pointerdown", (e) => closeFloatingMenus(keepOpenFor(e)));
  document.addEventListener("focusin", (e) => closeFloatingMenus(keepOpenFor(e)));
  // In a narrow pane the History, Project and SM Latency Timeline heads scroll their controls sideways (style.css). The
  // browser leaves a control the keyboard reaches part-way past the strip's edge where it is, so the strip moves
  // just enough to show it whole, or its start when it is wider than the strip (where a select's words begin). Only
  // the strip scrolls, and by its own px (a UI scale makes screen px differ).
  document.addEventListener("focusin", (e) => {
    const t = e.target instanceof Element ? e.target : null;
    const strip = t?.closest(":is(#historyPane, #projPane, #latPane) > .pane-head > .sassctl");
    if (!strip || strip.scrollWidth <= strip.clientWidth) return;
    const r = t.getBoundingClientRect(), s = strip.getBoundingClientRect(), k = s.width / strip.offsetWidth || 1;
    const by = r.left < s.left || r.width > s.width ? r.left - s.left : Math.max(0, r.right - s.right);
    if (by) strip.scrollLeft += by / k;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    const open = [...document.querySelectorAll(".pane-menu[open], .pb-layout-menu[open], .pb-adv-menu[open]")].pop();
    if (open) {
      e.preventDefault();
      const opener = open._paneOpener;
      open.open = false;
      if (opener && opener.isConnected) opener.focus();
      return;
    }
    // an Escape inside a dialog or menu closes that, not the pin or maximised pane
    const t = e.target instanceof Element ? e.target : null;
    if (t && t.closest("dialog[open], [role=dialog], [role=alertdialog], [role=menu], [aria-modal=true]")) return;
    if (pinActive()) unpin();
    else if (focusedPane && !isMobile()) focusPane(null);
  });

  // the earlier parts call back into later ones
  PanesBase.bind({ noteIsaBase });
  PanesSass.bind({ notifySettings });

  window.Panes = {
    placePop,
    // for a view that repaints its own rows without rowwin.js
    repaintMarks,
    registerPane, setPaneVisible, setPaneZone, focusPane, flashPane, resetLayout, setPillNote,
    installDefaultLayouts,
    // cmdk.js: every pane with its title and visibility, in the list's order (the palette's pane rows read as the tabs)
    paneList: () => pillOrdered().map(p => ({ id: p.id, title: p.title, visible: p.visible,
                                               advanced: p.advanced })),
    layouts: () => savedLayouts.map(L => ({ name: L.name, show: L.show !== false })),
    restoreLayout: (i) => restoreSavedLayout(i),
    relayout: () => { relayoutEmbeds(); scheduleRelayout(); },
    layout: () => ({
      focused: focusedPane, dockRatio,
      panes: orderedPanes().map(p => ({
        id: p.id, zone: p.zone, order: p.order, visible: p.visible,
        weight: p.weight,
      })),
    }),
    setParts, setPartBindings, partRoles, smallestPartAt, sameSpanParts, highlightPart, highlightOrigin, highlightFrom,
    onHighlight,
    renderOriginal, renderSplitSource, renderInsns, wireHover,
    markRole, marks, rowIndex, attrIndex, partEls,
    rowFor, registerReveal,
    scrollIntoBand, scrollBoxOf,
    get INSN_CAP() { return insnCap.get(); },
    set INSN_CAP(v) { insnCap.set(v); },
    capRowHtml, wireCapRow,
    origHoverEnabled, origHoverMode, sassFollowEnabled, clearHoverBox, depHighlightEnabled,
    fusedHighlightEnabled,
    // nav.jumpSource / nav.jumpSass, by the pane a hover or click came from ("source", else the SASS pane's): whether
    // a hover joins the panes, and whether a join may scroll another pane; jumpPaneOf(el): the pane an element's
    // joins follow ("sass" inside #sassPane, else "source"; null once detached)
    jumpOnHover, jumpFollows, jumpPaneOf,
    pinActive, pinnedElement, unpin, pinAnchor, registerPinResolver, pinHitAt,
    // a pane's hover layer, emptied when a pin is set or released (panes_highlight.js resetHoverLayers)
    onHoverReset,
    // a view that repainted the pinned anchor's element points the pin at the new one
    repaintPin: repaintMarks,
    onSettingsChange,
    sassIsaBase, opcodeIsaWrap, pipelineCellHtml, pipeOfRow, pipeArch, unitLabels, fitPipeColumn, pipesGen, pipeLabel,
    pipeLabelTip, primePipes, primePipesFor, pipesPending,
    // the lost-ask back-off (ms per retry, its length caps retries): tests shorten it
    pipeRetryMs: PIPE_RETRY_MS,
    pipelineKnown, sassCodeHtml, registerRolesHtml, addressCellHtml, instructionNumber,
    // lsKey namespaces pane-internal splitter keys (project.js) like this module's own
    esc, hex, lsGet, lsSet, lsKey: LS,
    httpJson, httpPost, op, latest,
    withCancelId, cancelledReply, probeOperationPolicy, operationPolicy: () => operationPolicy, opTakes,
    sharedRead, sharedPost, readChanged,
    // every bench_ledger read: "not yet" while the kernel's verify upgrade is outstanding (panes_base.js)
    benchLedger,
    probeStatus, refreshStatus, fetchPatches, fetchModeDiff, execAvailable, cpuOnly, cpuOnlyNow, injectCss, ensureEl,
    onFirstReveal, paintWhenShown, flushShown,
    statusSync, onStatus, allowRun, preview,
  };
})();
