/* ISA atlas: one SASS instruction at a time. The document comes from GET /api/atlas (tools/isa_atlas.py
   says what each field claims); the atlas only draws and infers no ISA fact. Seen combinations (nvdisasm
   printed them) and declared ones (schema hypotheses) are drawn apart; POST /api/modcombo_synth settles one.
   mountAtlas(host, opts) -> {show(arch, op, state), showMap(arch), destroy()}; show() of the op on screen
   with no state is a no-op. opts: navigate, onState, openLab | classicHref, crossHref, follow, timingHref, viewerHref. */
import { Lifetime } from './lifecycle.mjs';
import { ALL_PATHS_KEY, EMBED_CARDS, EMBED_FOLD_KEY, HOVER_GRACE_MS, NONE_COLOR, SCALES, SIZINGS, el, fmtN,
  fmtPct, foldedOf, hoverIntent, hoverKey, hoverLatch, mix, prefOf, prettyOperand, regCells, regCount,
  regWidthLabel, regWidthRange, sectionAt, store, widestN, widthWords } from './atlas/base.js';
import { declaredNote, mmaInTip, pipeParts, timingParts, timingTip } from './atlas/timing.js';
import { agreedBits, commonDotPrefix, compatibleChoices, ellipsize, jointCurrent, longReuse, omCandidates, omClashes,
  omDetect, omDetectAll, omNeeds, omResolveEncodings, omValueClash, omWrites, packLines, spellOperand,
  suffixAt, writeWindows } from './atlas/modsolve.js';
import { alignRows, axisOrtho, bridgeFocus, bridgeHot, bridgeRoute, bridgeStep, coincident, flowCrossings,
  flowEdges, flowLanes, flowStack, litValues, openValues, orderWeight, pinBlockers, productOf, ptxFilter,
  ptxOrder, ptxPick, regNamer, ribbonWidth, stackCrossings } from './atlas/graph.js';
import { CHECK_TIMEOUT_MS, COPY_STYLES, INLINE_HINT, REG_MODES, RESOLVE_TIMEOUT_MS, certainRw, evidenceOf,
  buildRoute, hostOf, inlineCopy, parseRoute, placeholderToken, relatedHeads, rowsText, scratchClassOf } from './atlas/route.js';
import { applyRepair, checkOf, composeLine, concreteLine, echoDiff, labelSentinels, layWrites, legalStall,
  parseWord, repairLines, settleLine, trialValue, valueWhy, verdictOf, widthNotes, wordCopyText, wordHex } from './atlas/compose.js';
import { WAIT_PAGE_MS, carryReg, checkPart, editParts, fillOf, floatFits, floatFormat, guardChoices,
  hiddenOf, immField, layerEdits, leftOutFields, leftOutParts, operandIn, regField, slotKinds, slotsDiff, spellParts,
  spellsExactly, splitEdit,
  urSays } from './atlas/fields.js';
import { AtlasState } from './atlas/state.js';
import { AtlasHead } from './atlas/head.js';
import { AtlasEdit } from './atlas/edit.js';
import { AtlasRead } from './atlas/read.js';
import { AtlasFlow } from './atlas/flow.js';
import { AtlasViews } from './atlas/views.js';
export { parseRoute, buildRoute } from './atlas/route.js';

// a data attribute set to a value, or removed when there is none
function setOrDrop(node, key, value) {
  if (value) node.dataset[key] = value; else delete node.dataset[key];
}

export function mountAtlas(host, opts = {}) {
  return new Atlas(host, opts);
}

class Atlas {
  constructor(host, opts) {
    const lifecycle = this.lifecycle = new Lifetime(host, opts.parent || null);
    lifecycle.own(() => this.release());
    this.host = host;
    this.opts = opts;
    this.api = opts.api ?? '';
    this.docCache = new Map();
    this.indexCache = new Map();
    this.sizingPref = prefOf(store('atlas.sizing'), SIZINGS, 'all');
    this.sizing = this.sizingPref;
    this.scale = prefOf(store('atlas.scale'), SCALES, 'balanced');
    // Off by default; the viewer's page remembers its own, an embed's host keeps it (atlas-embed@1 prefs).
    this.allPaths = !opts.embed && store(ALL_PATHS_KEY) === '1';
    this.ptxMode = null;
    this.asks = new Map();
    this.fs = null;
    // A line read through the resolver ("Jump to…" or a host's `open`) and the operands it carries by slot.
    this.readLine = null;
    this.readError = null;
    this.readSeq = 0;
    this.reading = 0;
    this.jumpSeq = 0;
    this.navSeq = 0;
    this.pageSeq = 0;
    this.regsMode = prefOf(store('atlas.copy.regs'), REG_MODES, 'binders');
    this.copyStyle = prefOf(store('atlas.copy.style'), COPY_STYLES, 'line');
    this.copyOpen = false;
    this.folded = opts.embed ? foldedOf(store(EMBED_FOLD_KEY)) : new Set();
    this.ptxFell = null;
    this.ptxPinMode = null;
    // The reader's own operands and guard (slot -> text; guard null keeps the line's, '' removes it), a
    // flipped word that holds while nothing else changes, and words per source (wordSource).
    this.edits = new Map();
    this.guardEdit = null;
    this.flip = null;
    this.words = new Map();
    this.pendingEdit = null;
    this.flipSeq = 0;
    this.editing = null;
    this.checks = new Map();
    this.assembled = new Map();
    host.classList.add('atlas');
    if (opts.embed) {
      host.classList.add('embed');
      // A jump's own scroll keeps its chip lit, as does the pressed chip at the page's end. A scroll that
      // stops ends like scrollend where a browser has none (older Safari).
      this._scrollEnd = () => {
        lifecycle.cancelTimeout(this.secIdle);
        const end = this.atEnd();
        const held = this.secHold;
        this.secHold = null;
        if (!held || !end) this.paintSecBar();
      };
      this._scroll = () => {
        lifecycle.cancelTimeout(this.secIdle);
        this.secIdle = lifecycle.timeout(this._scrollEnd, 180);
        if (!this.secHold) this.paintSecBar();
      };
      lifecycle.listen(window, 'scroll', this._scroll, { passive: true });
      lifecycle.listen(window, 'scrollend', this._scrollEnd);
    }
    this.setTheme(opts.theme);
    this.root = el('div', { class: 'atlas-root' });
    host.replaceChildren(this.root);
    this.tipEl = el('div', { class: 'at-tip' });
    document.body.append(this.tipEl);
    this.hotLatch = hoverIntent(s => this.paintHot(s), { warms: false });
    this.tipLatch = hoverIntent(v => this.paintTip(v), { keyOf: v => v.html, follow: true });
    this._key = e => this.onKey(e);
    this._down = e => this.onDown(e);
    // A redraw waits for a held pointer to come up (scheduleRedraw).
    this._ptrDown = () => { this.pointerHeld = true; };
    this._ptrUp = () => {
      this.pointerHeld = false;
      // The page is drawn once the click a press started has landed.
      if (this.redrawPending) lifecycle.timeout(() => { if (this.redrawPending) this.update(); }, 0);
      if (this.repairWaits && !this.editing) this.scheduleRedraw();
    };
    // A release outside the window sends no pointerup here.
    this._ptrMove = e => { if (this.pointerHeld && !e.buttons) this._ptrUp(); };
    lifecycle.listen(document, 'keydown', this._key);
    lifecycle.listen(document, 'mousedown', this._down, true);
    lifecycle.listen(document, 'pointerdown', this._ptrDown, true);
    lifecycle.listen(document, 'pointerup', this._ptrUp, true);
    lifecycle.listen(document, 'pointercancel', this._ptrUp, true);
    lifecycle.listen(document, 'pointermove', this._ptrMove, true);
    lifecycle.listen(window, 'blur', this._ptrUp);
    lifecycle.listen(document, 'visibilitychange', () => { if (!document.hidden) this.forgetPreviewRefusal(); });
    let w = 0;
    // Redrawing a card can change the height of the observed parent. Wait for
    // the next frame so the browser can finish delivering this batch of sizes.
    const resize = entries => {
      for (const en of entries) {
        if (en.target === this.root) {
          const nw = this.root.clientWidth;
          if (Math.abs(nw - w) > 4) { w = nw; this.relayout(); }
        } else if (en.target === this.cards?.flow?.wrap && this.op && this.doc && !this.folded.has('flow')) {
          // A breakpoint can resize the flow even on a 1 px change to the page.
          const svg = en.target.querySelector('.fl-svg');
          if (svg && en.target.clientWidth !== +svg.dataset.wide) this.keepScroll(() => this.renderFlowCard());
        } else if (this.fs && en.target === this.fs.overlay) {
          const fs = this.fs, fw = fs.overlay.clientWidth, fh = fs.overlay.clientHeight;
          // A host that hides the atlas hides the overlay too: end the full screen, or the page cannot scroll.
          if (!fw && !fh) { this.closeFullscreen(false); continue; }
          if (Math.abs(fw - fs.w) <= 4 && (fs.key !== 'flow' || Math.abs(fh - fs.h) <= 24)) continue;
          const first = !fs.w;
          fs.w = fw; fs.h = fh;
          if (!first) this.keepScroll(() => this.renderCard(fs.key));
        }
      }
    };
    this.ro = new ResizeObserver(lifecycle.guard(entries => lifecycle.frame(() => resize(entries))));
    this.ro.observe(this.root);
  }
  // Turning it on is for this instruction only; the remembered choice is the reader's click.
  get hyp() { return this.sizing === 'all'; }
  set hyp(on) {
    if (on) { if (this.canAll()) this.sizing = 'all'; }
    else if (this.sizing === 'all') this.sizing = this.sizingPref === 'all' ? 'corpus' : this.sizingPref;
  }
  // A declared set past DECLARED_DOC_CAP is counted, not listed.
  canAll() {
    return !!(this.doc && this.doc.declared && this.doc.declared.listed !== false);
  }
  // View controls are moves (a jump still being read yields). Show All Paths draws every combination as if
  // nothing were pinned, the pinned paths marked; a value the pins rule out stays drawn but cannot be picked
  // until that pin goes. Kept across instructions, SMs and reloads; `quiet`: the host set it.
  setAllPaths(on, quiet = false) {
    on = !!on;
    if (on === this.allPaths) return;
    this.allPaths = on;
    if (!quiet) {
      this.moved();
      if (!this.opts.embed) store(ALL_PATHS_KEY, on ? '1' : '0');
      else if (this.onEmbedPrefs) this.onEmbedPrefs({ allPaths: on });
    }
    if (this.op && this.doc && this.cards && this.cards.flow && !this.folded.has('flow')) {
      this.renderFilters();
      this.keepScroll(() => this.renderFlowCard());
    }
  }
  lifted() {
    return !!(this.allPaths && this.pins.size && !this.menu);
  }
  // Whether the pins rule value t of axis j out, for every control that pins: no combination a pick would
  // draw holds it and every pin of another axis. A hidden hypothesis is judged among the declared ones; a
  // pinned value never is (picking it unpins it).
  pinRuled(j, t) {
    if (!this.lifted() || this.pins.get(j) === t || !this.doc) return false;
    const wide = this.pickWide(j, t), key = wide ? 'wide' : 'free';
    this._open = this._open || {};
    if (!this._open[key]) this._open[key] = openValues(this.pickPool(wide).map(c => c.vals), this.pins);
    return !this._open[key].has(j + ':' + t);
  }
  pickWide(j, t) {
    const v = this.doc.axes[j].values.find(x => x.tok === t);
    return !!v && !v.seen && !this.hyp;
  }
  pickPool(wide) {
    return this.doc.combos.concat(this.decl).filter(c => (wide ? c.reach : c.free));
  }
  setScale(k) {
    if (this.scale === k) return;
    this.moved();
    this.scale = k;
    store('atlas.scale', k);
    this.renderFlowCard();
  }
  setGridAxes(ra, ca) {
    const g = this.gridAxes || [];
    if (g[0] === ra && g[1] === ca) return;
    this.moved();
    this.gridAxes = [ra, ca];
    this.renderFlowCard();
  }
  bindColorBy(target, axis) { this.lifecycle.listen(target, 'click', () => this.setColorBy(axis)); }
  bindPtxQuery(target) { this.lifecycle.listen(target, 'input', () => this.setPtxQuery(target.value)); }
  setColorBy(j) {
    if (this.colorBy === j) return;
    this.moved();
    this.colorBy = j;
    this.renderFlowCard();
  }
  showAll(key, on) {
    const redraw = { combosAll: () => this.renderFlowCard(), ptxListAll: () => this.renderPtx(),
      formsAll: () => this.renderOperands() }[key];
    if (!redraw || !!this[key] === on) return;
    this.moved();
    this[key] = on;
    redraw();
  }
  toggleFx(key) {
    this.moved();
    if (this.fxOpen.has(key)) this.fxOpen.delete(key); else this.fxOpen.add(key);
    this.renderFlowCard();
  }
  setPtxQuery(q) {
    if ((this.ptxQuery || '') === q) return;
    this.moved();
    this.ptxQuery = q;
    this.renderPtxMain();
  }
  setSizing(k) {
    if (k === 'all' && !this.canAll()) return;
    this.moved();
    // Keep the sentence's existing selection even when this drawing hides it.
    this.sizing = this.sizingPref = k;
    store('atlas.sizing', k);
    // Sizing changes the drawing, so the instruction and its pins stay as chosen.
    this.update();
  }
  destroy() { this.lifecycle.close(); }
  release() {
    this.endFullscreen();
    this.hotLatch.now();
    this.tipLatch.now();
    this.ro.disconnect();
    this.tipEl.remove();
    this.host.replaceChildren();
  }
  // `early`: a promise of the response to this request, started before the atlas (earlyDoc); a null answer
  // asks the server again. `signal` aborts the request (a caller's timeout).
  async getJSON(path, early = null, signal = undefined) {
    const lifecycle = this.lifecycle;
    const adopted = early && await Promise.resolve(early).catch(() => null);
    const r = adopted || await lifecycle.fetch(this.api + path, { headers: { Accept: 'application/json' }, signal });
    if (!lifecycle.alive) return;
    if (!r.ok) {
      // a refusal says why in its body (the memory limit's 503 says when to try again)
      const body = await r.json().catch(() => null);
      if (!lifecycle.alive) return;
      throw new Error(body && typeof body.error === 'string' ? body.error : `${r.status} ${r.statusText}`);
    }
    return r.json();
  }
  fetchDoc(arch, op) {
    const lifecycle = this.lifecycle;
    const k = arch + '/' + op;
    if (!this.docCache.has(k)) {
      // a page that opens the Encoding lab in place asks the server to warm it (its index and engine)
      const lab = this.opts.openLab ? '&lab=1' : '';
      const path = `/api/atlas?arch=${encodeURIComponent(arch)}&op=${encodeURIComponent(op)}${lab}`;
      const p = this.getJSON(path, this.earlyDoc(path));
      p.catch(lifecycle.guard(() => this.docCache.delete(k)));
      this.docCache.set(k, p);
      if (this.docCache.size > 40) this.docCache.delete(this.docCache.keys().next().value);
    }
    return this.docCache.get(k);
  }
  // index.html starts an instruction link's first /api/atlas request with the page (window.__viewerAtlas). The
  // atlas's first document request takes it and adopts its response only when it asks for that very URL, so a
  // reader who moved on meanwhile, or another page, fetches as before.
  earlyDoc(path) {
    const win = this.lifecycle.window, early = win.__viewerAtlas;
    if (!early) return null;
    win.__viewerAtlas = null;
    // Before the manifest arrives the preload requests lab warmup. A reference server ignores that flag.
    const url = this.api + path;
    return early.url === url || (this.opts?.referenceOnly && early.url === url + '&lab=1') ? early.response : null;
  }
  fetchIndex(arch) {
    const lifecycle = this.lifecycle;
    if (!this.indexCache.has(arch)) {
      const p = this.getJSON(`/api/atlas_index?arch=${encodeURIComponent(arch)}`);
      p.catch(lifecycle.guard(() => this.indexCache.delete(arch)));
      this.indexCache.set(arch, p);
    }
    return this.indexCache.get(arch);
  }
  navigate(route) {
    this.moved();
    this.pageSeq++;
    if (this.opts.navigate) this.opts.navigate(route);
  }
  // The reader moved the atlas (a new page, a pick, a zoom, Reset, Escape, a full screen, a popover, a view
  // control, a question to nvdisasm, a link followed in place, the Encoding lab). A typed line still being
  // read would land on top of it, so it goes nowhere.
  moved() {
    this.navSeq++;
  }
  // Settles once the next page is on screen or failed (at most WAIT_PAGE_MS): a reset through the host's
  // router has no promise of its own.
  nextPage() {
    const lifecycle = this.lifecycle;
    return new Promise(res => {
      const w = () => { lifecycle.cancelTimeout(t); res(); };
      const t = lifecycle.timeout(() => { this.pageWaiters = (this.pageWaiters || []).filter(x => x !== w); res(); }, WAIT_PAGE_MS);
      if (t && t.unref) t.unref();
      (this.pageWaiters || (this.pageWaiters = [])).push(w);
    });
  }
  pageShown() {
    const ws = this.pageWaiters || [];
    this.pageWaiters = [];
    ws.forEach(w => w());
  }
  // A jump landing later would change the page the reader comes back to.
  toLab(sel) {
    this.moved();
    return this.opts.openLab(sel);
  }
  // GET /api/atlas_resolve (sass-isa/atlas-resolve@1): the closest target of one line; rejects with an actionable reason.
  async resolveLine(text, { arch = this.arch, context = 'listing', ic = null } = {}) {
    const lifecycle = this.lifecycle;
    const q = `/api/atlas_resolve?arch=${encodeURIComponent(arch || '')}&text=${encodeURIComponent(text)}` +
      `&context=${encodeURIComponent(context)}` + (ic ? `&ic=${encodeURIComponent(ic)}` : '');
    let r;
    try {
      r = await lifecycle.fetch(this.api + q, { headers: { Accept: 'application/json' }, signal: AbortSignal.timeout(RESOLVE_TIMEOUT_MS) });
    if (!lifecycle.alive) return;
    } catch (e) {
    if (!lifecycle.alive) return;
      throw new Error(e && e.name === 'TimeoutError' ? `the viewer did not answer within ${RESOLVE_TIMEOUT_MS / 1000} s`
        : `the viewer did not answer (${e.message})`);
    }
    if (r.status === 404) throw new Error('this ISA Viewer has no line resolver yet (an older build)');
    if (r.status === 503) {
      // a refusal at the memory limit says so in its body; a full heavy slot has none
      const body = await r.json().catch(() => null);
      if (!lifecycle.alive) return;
      throw new Error(body && body.code === 'memory_limit' ? body.error : 'the viewer is busy: try again in a moment');
    }
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    const j = await r.json();
    if (!lifecycle.alive) return;
    if (!j.ok) throw new Error(j.error || 'the resolver refused this line');
    const { ok, ...res } = j;
    return res;
  }
  // Opens the line's target with every pick set; its operands stand in the sentence and the copy. A refusal
  // shows in the banner and rejects; `none` opens the SM's map; `o.regs` quietly sets the copy's register
  // mode. No embed state goes out while a line is read. `o.typed` (jumpTo): any move the reader makes
  // meanwhile wins, and the line opens nothing, not even its error. `o.offline`: the line's checks never run
  // nvdisasm (asmBody).
  async openLine(text, o = {}) {
    this.editPending = false;
    const lifecycle = this.lifecycle;
    if (!this.lifecycle.alive) return;
    const seq = ++this.readSeq, nav = this.navSeq, page = this.pageSeq;
    // A host's line yields only to a new page: a pick or Escape on the same page does not undo it.
    // The static checker can also close or change its draft during a lookup.
    const overtaken = () => (!!o.typed && this.navSeq !== nav) || (o.current && !o.current());
    this.reading = seq;
    if (REG_MODES.some(([x]) => x === o.regs)) this.regsMode = o.regs;
    const context = o.context === 'inline' || o.context === 'listing' ? o.context : (INLINE_HINT.test(text) ? 'inline' : 'listing');
    let r;
    try {
      r = await this.resolveLine(text, { arch: o.arch || this.arch, context, ic: o.ic || null });
    if (!lifecycle.alive) return;
    } catch (e) {
    if (!lifecycle.alive) return;
      if (seq === this.readSeq) {
        this.reading = 0;
        this.editPending = false;
        if (overtaken()) throw e;
        if (this.pageSeq !== page) {
          // The reader went to another page meanwhile: what they do there stays.
          this.readLine = null;
          this.dropComp();
          this.showReadError(text, e.message);
          if (!this.loadingKey) this.emitState();
          throw e;
        }
        // The old line no longer stands for what the host asked, nor does what was typed or flipped on it.
        this.readLine = null;
        this.dropComp();
        this.endEdit();
        this.edits = new Map();
        this.guardEdit = null;
        this.flip = null;
        ++this.flipSeq;
        this.showReadError(text, e.message);
        if (this.op && this.doc && this.cards) this.update();
        this.emitState();
      }
      throw e;
    }
    if (seq !== this.readSeq) return r;
    this.reading = 0;
    this.editPending = false;
    this.editIntent = null;
    if (overtaken()) return r;
    this.readError = null;
    // A host's line read while the reader went elsewhere stays the read line (the banner and Reset go back
    // to it) but is not shown: opening it here put the instruction back under the reader's click.
    const away = this.pageSeq !== page;
    this.readLine = { r, text, context, base: o.base || null, origin: o.origin || null, offline: o.offline === true, inline: context === 'inline' && o.origin?.kind === 'line' ? o.inline || {used:[],bindings:[]} : null, host: hostOf(r, context), shown: away, away,
      ops: new Set([r.target && r.target.op, ...(r.alternatives || []).map(a => a.op)].filter(Boolean)) };
    this.dropComp();
    if (away) {
      this.renderRead();
      if (!this.loadingKey) this.emitState();
      return r;
    }
    this.openRoute(r.route);
    return r;
  }
  // The host echoes this composition when it accepts the edit. Carry it with
  // the event, since the reader can edit again before acknowledgement arrives.
  // Nothing currently under the reader's hand is used as the accepted base.
  editSnapshot(state, base) {
    const rl = this.readLine, c = this.composed();
    if (!rl || !base || base.id !== rl.base?.id || !c || c.line !== state.line) return;
    const slots = c.operands.map((x, i) => ({ i, slot: x.slot, text: x.text }));
    const host = { context: rl.context, guard: c.guard || '', written: slots.map(s => s.text), slots };
    // A selected combination need not have pins, so derive the reset route from
    // its actual axis values and form, rather than the filter controls.
    const route = { ...this.route(), pins: this.cur.vals.map((v, j) => `x${j}=${v}`),
      form: this.form.vk, ptx: null, head: null };
    const r = { ...rl.r, input: c.line, canonical: c.line, route: buildRoute(route),
      confidence: this.cur.decl ? 'guess' : 'exact', differs: [], info: [],
      written: { guard: host.guard, operands: host.written },
      target: { ...rl.r.target, op: this.op, head: this.cur.head, form: this.form.vk,
        combo: this.cur.id, seen: !this.cur.decl, rows: this.cur.rows, form_from: 'shapes',
        slots, defaults: null, defaults_error: null } };
    return { base: { ...base }, text: c.line, host, r, revision: this.editRevision };
  }
  editDelta(intent) {
    const rl = this.readLine, c = this.composed(), ic = inlineCopy();
    if (!rl || !c || !ic?.editDelta) return null;
    const original = this.comboById?.[rl.r.target?.combo];
    if (typeof intent?.head === 'string' && intent.axes?.length) {
      const picked = Object.values(this.comboById).find(x => x.head === intent.head);
      if (!picked) return null;
      intent = {...intent, head:this.headOf(picked.vals.map((v,j) => intent.axes.includes(j) ? intent.axisValues[j] : v))};
    }
    return ic.editDelta(rl.text, rl.r, {head:this.cur.head, form:this.form.vk,
      guard:c.guard || '', operands:c.operands}, intent,
      {before:original?.vals,after:this.cur.vals});
  }
  // Acknowledge an auto apply without navigating or touching the active field.
  acceptLine(m) {
    const rl = this.readLine, base = rl && rl.base;
    if (!base || this.reading || base.id !== m.previous?.id || base.text !== m.previous?.source
        || typeof m.source !== 'string') return false;
    const sent = m.composition;
    if (!sent || sent.base?.id !== base.id || sent.base?.text !== base.text || sent.text !== m.text
        || !sent.host || !sent.r) return false;
    const pending = this.composed();
    const unchanged = !this.editIntent || (Number.isInteger(sent.revision)
      ? this.editRevision === sent.revision : pending?.line === sent.text || pending?.line === sent.display);
    rl.base = { id: m.id, text: m.source };
    rl.text = sent.text;
    rl.host = sent.host;
    rl.r = sent.r;
    rl.inline = m.inline || rl.inline;
    let redraw = false;
    if (unchanged) {
      this.edits.clear();
      this.guardEdit = null;
      this.editIntent = null;
      // The verified delta can retain tokens that the displayed draft omitted.
      // Read the accepted selection without replacing a field being typed into.
      if (this.cur?.head !== sent.r.target?.head || this.form?.vk !== sent.r.target?.form) {
        const combo = this.comboById?.[sent.r.target?.combo], read = this.readBase();
        if (combo && read) {
          this.sel = combo.id;
          this.pins = new Map(read.pins);
          this.formSel = read.form;
          this.derive();
          redraw = true;
        }
      }
    } else {
      // Rebase the person's record, never the view that a filter happened to derive.
      const intent = this.editIntent;
      const picked = typeof intent.head === 'string' && Object.values(this.comboById).find(c => c.head === intent.head);
      if (picked) picked.vals.forEach((v, j) => this.pins.set(j, v));
      for (const j of intent.axes || []) this.pins.set(j, intent.axisValues[j]);
      if (intent.formValue) this.formSel = this.doc.forms.find(f => f.vk === intent.formValue)?.id || null;
      this.derive();
      if (intent.guard || intent.all) this.guardEdit = intent.guardValue === sent.host.guard ? null : intent.guardValue;
      for (const o of this.form.operands) {
        const value = intent.values?.[o.label];
        if (value !== undefined) this.putOperand(o, value);
      }
      this.editPending = {base: {...rl.base}, intent};
    }
    this.dropComp();
    this.renderRead();
    if (redraw) { this.composed(); this.scheduleRedraw(); }
    return true;
  }
  openRoute(route) {
    if (!this.lifecycle.alive) return;
    const p = parseRoute(route);
    if (!p.arch) return;
    this.navigate({ arch: p.arch, op: p.op, pins: p.pins, ops: p.ops, form: p.form, ptx: p.ptx, head: p.head, hyp: p.hyp });
  }
  // The host's reset and the banner's Reset. For the embed's reset id: {kind: 'reading'} (it resets again
  // once the line lands), {kind: 'none'}, or {kind: 'opened', done} settling once the target is on screen.
  // The embed opens the target itself, not through the hash, so it knows when that happened.
  resetRead() {
    this.editPending = false;
    this.editIntent = null;
    const lifecycle = this.lifecycle;
    if (this.reading) return { kind: 'reading' };
    if (!this.readLine) return { kind: 'none' };
    this.readLine.away = false;
    this.dropComp();
    if (!(this.opts && this.opts.embed)) {
      // A page without nextPage (a test's stub) keeps the old no-promise answer.
      const done = typeof this.nextPage === 'function' ? this.nextPage() : null;
      this.openRoute(this.readLine.r.route);
      return { kind: 'opened', done };
    }
    const p = parseRoute(this.readLine.r.route);
    if (!p.arch) return { kind: 'none' };
    this.moved();
    this.pageSeq++;
    // In a frame the page's address is replaced, not pushed: a Reset is no Back step of the host's.
    const done = p.op ? this.show(p.arch, p.op, { pins: p.pins, ops: p.ops, form: p.form, ptx: p.ptx, head: p.head, hyp: p.hyp })
      : Promise.resolve(this.showMap(p.arch)).then(lifecycle.guard(() => { if (this.opts.onState && this.arch === p.arch && !this.op) this.opts.onState(this.route()); }));
    return { kind: 'opened', done: Promise.resolve(done).catch(lifecycle.guard(() => {})) };
  }
  clearRead() {
    this.moved();
    this.readLine = null;
    this.readError = null;
    this.dropComp();
    if (this.op && this.doc && this.cards) this.update(); else this.renderRead();
    this.emitState();
  }
  showReadError(text, error) {
    this.readError = { text, error };
    this.renderRead();
  }
  // t is the look, light or dark; palette, from a host with more themes (KernelScope's paper, dusk, ember and high
  // contrast), names that theme's colours over the look (atlas.css .atlas[data-palette]). Dark and light are the looks'
  // own colours, so they set no palette.
  setTheme(t, palette) {
    if (t !== 'light' && t !== 'dark') return;
    const was = this.theme || 'dark';
    this.theme = t;
    this.host.dataset.theme = t;
    const pal = typeof palette === 'string' && /^[a-z]+$/.test(palette) && palette !== 'dark' && palette !== 'light'
      ? palette : '';
    setOrDrop(this.host, 'palette', pal);
    if (this.opts.embed || this.opts.standalone) {
      document.documentElement.dataset.atlasTheme = t;
      setOrDrop(document.documentElement, 'atlasPalette', pal);
    }
    if (was !== t && this.op && this.doc && this.cards) this.keepScroll(() => this.renderFlowCard());
  }
  // The dark theme's slate is a heavy block on white.
  noneColor() { return this.theme === 'light' ? '#c3cad6' : NONE_COLOR; }
  setRegs(k, quiet = false) {
    if (!REG_MODES.some(([x]) => x === k)) return;
    if (!quiet && k !== this.regsMode) this.moved();
    this.regsMode = k;
    if (!quiet) store('atlas.copy.regs', k);
    this.refreshCopy();
  }
  setCopyStyle(k) {
    if (!COPY_STYLES.some(([x]) => x === k)) return;
    if (k !== this.copyStyle) this.moved();
    this.copyStyle = k;
    store('atlas.copy.style', k);
    this.refreshCopy();
  }
  // null when no read line applies here (another mnemonic, the map).
  composed() {
    const rl = this.readLine;
    if (!rl || rl.away) return this.dropComp();
    const ic = inlineCopy();
    if (!ic || !this.op || !rl.ops.has(this.op) || !this.cur || !this.form || !this.doc) return this.dropComp();
    // The document on hand is another page's (this op still loading).
    if (this.doc.mnemonic !== this.op || (this.arch && this.doc.arch !== this.arch)) return this.dropComp();
    const key = `${this.doc.arch}/${this.doc.mnemonic}|${this.cur.id}|${this.cur.head}|${this.form.id}|${[...this.omSel].join(',')}` +
      `|${JSON.stringify([...this.edits])}|${this.guardEdit}`;
    if (this._comp && this._comp.rl === rl && this._comp.key === key) return this._comp.v;
    this.dropComp();
    const ev = evidenceOf(this.cur.head, this.cur.examples, this.form, ic, relatedHeads(this.doc.combos, this.cur, this.form));
    // The reader's typed operands replace what the line wrote, then their modifier choices respell them.
    const host = this.hostChosen(layerEdits(rl.host, this.edits, this.guardEdit));
    const v = composeLine(host, this.form, this.cur.head, ic, ev, this.headReads(), this.headWidths());
    v.guard = host.guard;
    v.bySlot = new Map(v.operands.map(x => [x.slot, x]));
    v.ev = ev;
    v.labelFixed = labelSentinels(this.cur.head, this.cur.examples, this.doc.forms, ic);
    // An inline line has binders, not registers: KernelScope's build judges it.
    v.check = v.unfinished ? { verdict: 'unfinished', why: this.unfinishedWhy(v) }
      : rl.context === 'inline' ? { verdict: 'unchecked', why: 'an inline line is checked when CUDA Explorer builds it' }
      : null;
    if (!this.edits.size && !this.omSel.size && this.guardEdit == null && host.defaults && host.defaults.error
      && host.defaults.head === this.cur.head && host.defaults.form === this.form.vk)
      v.check = { verdict: host.defaults.kind || 'unchecked', why: host.defaults.error };
    v.settled = rl.context === 'inline';
    this._comp = { rl, key, v };
    return v;
  }
  // By the head's register reading: a slot the form marks written may be read by this head (IADD3.X's Pd2).
  headReads() {
    const f = this.form, rw = f ? this.rwFor(this.cur, f) : null, out = new Set();
    if (f && rw && Array.isArray(rw.ops)) {
      f.operands.forEach((o, i) => { if ((rw.ops[i] || []).some(x => x && x.r > 0)) out.add(o.label); });
    }
    return out;
  }
  // For the slots wider than one register.
  headWidths() {
    const f = this.form, rw = f ? this.rwFor(this.cur, f) : null, out = new Map();
    if (f && rw && Array.isArray(rw.ops)) {
      f.operands.forEach((o, i) => {
        const file = o.kind === 'UR' ? 'UR' : o.kind === 'R' ? 'R' : null;
        const n = file ? (rw.ops[i] || []).filter(x => x && x.kind === file).reduce((a, x) => a + Math.max(x.w || 0, x.r || 0), 0) : 0;
        if (n > 1) out.set(o.label, n);
      });
    }
    return out;
  }
  // A late verdict belongs to a page that is gone. Returns null.
  dropComp() {
    const c = this._comp;
    if (c) {
      this._comp = null;
      if (c.ac) c.ac.abort();
    }
    return null;
  }
  // R4 with −x picked prints -R4, and .reuse goes after the register; the host's text stays for every
  // modifier the reader left alone. Without this, a choice changed the bits and nothing else.
  hostChosen(host) {
    const f = this.form;
    if (!f || !this.omSel.size) return host;
    const spell = s => {
      const o = f.operands.find(x => x.label === s.slot);
      const active = md => this.omChosen(o, md) && this.omWaiting(o, md) == null;
      if (!o || !(o.mods || []).some(active)) return s;
      const text = spellOperand(s.text, o.mods, md => (active(md) ? this.omPick(o, md) : null));
      return text === s.text ? s : Object.assign({}, s, { text });
    };
    const slots = host.slots.map(spell);
    const defaults = host.defaults && host.defaults.head === this.cur.head && host.defaults.form === f.vk
      ? { ...host.defaults, slots: host.defaults.slots.map(spell) } : host.defaults;
    return Object.assign({}, host, { slots }, defaults ? { defaults } : {});
  }
  unfinishedWhy(v) {
    return v.filled.filter(f => f.placeholder).map(f => `${f.slot}: ${f.why}`).join('; ');
  }
  // The line and the repairs to try, or null. An unfinished line is asked about with each placeholder given
  // a trial value, so the page can say whether filling it in builds.
  checkPlan() {
    const v = this.composed(), ic = inlineCopy();
    if (!v || v.settled || !this.doc || !this.readLine) return null;
    const guard = v.guard || '', head = this.cur.head;
    let t = v;
    if (v.unfinished) {
      const ops = this.form.operands.filter(o => !o.never);
      const operands = v.operands.map(x => {
        if (x.from !== 'placeholder') return x;
        const f = v.filled.find(q => q.slot === x.slot);
        const val = trialValue(ops.find(o => o.label === x.slot), f && f.example, ic);
        return val == null ? null : { ...x, text: val };
      });
      if (operands.some(x => x == null)) return null;
      t = { ...v, operands, line: [guard, head, operands.map(x => x.text).join(', ')].filter(Boolean).join(' ') };
    }
    return { arch: this.doc.arch, line: t.line, unfinished: !!v.unfinished,
      repairs: repairLines(t, this.form, v.ev, guard, head, ic) };
  }
  // A line read with `offline` (the SASS lines panel's: no nvdisasm there) is checked by our own assembler
  // only (POST /api/assemble offline). The key keeps the two apart, so an offline acceptance never stands in
  // for a verified one.
  asmKey(arch, text) { return (this.readLine?.offline ? 'offline\u0000' : '') + arch + '\u0000' + text; }
  // The assembler knows the reuse flag only as .reuse, so a row that spells it .r is sent spelled out.
  asmBody(arch, text) {
    const sass = longReuse(text);
    return this.readLine?.offline ? { sass, arch, offline: true } : { sass, arch };
  }
  // Kept per line with the answer (buildWord reads it). No answer, or one naming no kind, is `unchecked`
  // and not kept. `signal` cuts the request off.
  async assembleLine(arch, text, signal = null) {
    const lifecycle = this.lifecycle;
    const k = this.asmKey(arch, text);
    if (this.checks.has(k)) return this.checks.get(k);
    let j;
    try {
      const own = AbortSignal.timeout(CHECK_TIMEOUT_MS);
      const sig = signal && typeof AbortSignal.any === 'function' ? AbortSignal.any([signal, own]) : signal || own;
      const r = await lifecycle.fetch(this.api + '/api/assemble', { method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(this.asmBody(arch, text)), signal: sig });
    if (!lifecycle.alive) return;
      if (!r.ok) return { verdict: 'unchecked', why: `the viewer's assembler answered ${r.status} ${r.statusText}` };
      j = await r.json();
    if (!lifecycle.alive) return;
    } catch (e) {
    if (!lifecycle.alive) return;
      return { verdict: 'unchecked', why: e && e.name === 'TimeoutError' ? `the viewer's assembler did not answer within ${CHECK_TIMEOUT_MS / 1000} s`
        : e && e.name === 'AbortError' ? 'the check was cut off (the page moved on, or its time ran out)'
          : `the viewer's assembler did not answer (${e && e.message})` };
    }
    const v = verdictOf(j);
    if (v.verdict !== 'unchecked') {
      this.checks.set(k, v);
      if (j && j.ok) this.assembled.set(k, j);
      for (const m of [this.checks, this.assembled]) if (m.size > 400) m.delete(m.keys().next().value);
    }
    return v;
  }
  // `pending` at once and the verdict when it lands; the whole check gets CHECK_TIMEOUT_MS. A newer pick, a
  // newer line or another page drops it (dropComp aborts the requests).
  settle() {
    const lifecycle = this.lifecycle;
    const plan = this.checkPlan();
    if (!plan) return;
    const c = this._comp;
    if (c.pending) return;
    c.pending = true;
    const ac = c.ac = new AbortController();
    const timer = lifecycle.timeout(() => ac.abort(), CHECK_TIMEOUT_MS);
    const live = () => !ac.signal.aborted && this._comp === c;
    settleLine(plan, t => this.assembleLine(plan.arch, t, ac.signal), live)
      .catch(lifecycle.guard(e => ({ check: { verdict: 'unchecked', why: String((e && e.message) || e) } })))
      .then(lifecycle.guard(res => this.settled(c, plan, res)))
      .catch(lifecycle.guard(e => { if (typeof console !== 'undefined') console.warn('atlas: a line check could not land', e); }))
      .finally(lifecycle.guard(() => lifecycle.cancelTimeout(timer)));
  }
  settled(c, plan, res0) {
    let res = res0;
    c.pending = false;
    if (this._comp !== c || !this.cur || !this.form) return;
    // A page still loading: doc, cur and form may be the old page's.
    if (this.loadingKey || !this.doc || this.doc.mnemonic !== this.op || this.composed() !== c.v) return;
    let v = c.v;
    // A flip that landed on this line stands on the repaired line too, with its undo.
    const flip = this.flip && this.flip.key === this.baseKey() ? this.flip : null;
    if (res.repair) {
      v = applyRepair(v, res.repair, this.form, this.cur.head, v.guard || '', res.check.was || '');
      v.guard = c.v.guard;
      v.ev = c.v.ev;
      v.bySlot = new Map(v.operands.map(x => [x.slot, x]));
      c.v = v;
    }
    // An operand the assembler put in, or reads otherwise, in a slot the head reads is a value nobody chose,
    // so the slot is the reader's (IADD.X's carry-in read back as PT); a write-only one changes nothing.
    let echo = null;
    if (res.check.verdict === 'assembles' && !v.unfinished && res.check.sass) {
      const reads = new Set(v.readSlots || []);
      const canonical = String(res.check.sass).replace(/\s*;\s*$/, '');
      const d = echoDiff(Object.fromEntries(v.operands.map(x => [x.slot, x.text])), canonical, this.form, inlineCopy());
      // Or anywhere once the assembler took the others a slot off (moved).
      const hand = d.added.filter(x => reads.has(x.slot) || d.moved.length);
      if (hand.length) {
        v = applyRepair(v, { sub: [], drop: [], show: hand.map(x => ({ slot: x.slot, text: placeholderToken(x.slot), trial: x.text, as: 'echo' })) },
          this.form, this.cur.head, v.guard || '');
        v.guard = c.v.guard;
        v.ev = c.v.ev;
        v.labelFixed = c.v.labelFixed;
        v.bySlot = new Map(v.operands.map(x => [x.slot, x]));
        c.v = v;
      }
      // No slot can be handed back: the line does not stand as composed.
      const otherwise = !hand.length && (d.moved.length || (!d.fits && d.extra))
        ? (d.moved.length ? `the assembler reads ${d.moved.map(x => `${x.slot} as ${x.text}, not ${x.was}`).join('; ')}: ${canonical}`
          : `the assembler reads it with an operand this form does not show: ${canonical}`) : null;
      if (d.added.length || d.moved.length || !d.fits) echo = { canonical, handed: hand.map(x => x.slot), otherwise };
    }
    v.settled = true;
    v.check = checkOf(v, plan, res, this.unfinishedWhy(v));
    // The ur_range advisory reads a group's first register only: a pair or quad past silicon's URs is refused here.
    const past = v.check.verdict === 'assembles' ? this.urOverrun(new Map(v.operands.map(x => [x.slot, x.text]))) : null;
    if (past) v.check = { verdict: 'refused', why: past, class: 'UrRange' };
    if (echo) {
      v.check = echo.otherwise ? { verdict: 'fails', why: echo.otherwise, canonical: echo.canonical }
        : { ...v.check, canonical: echo.canonical, ...(echo.handed.length ? { fillable: true } : {}) };
    }
    if (flip) flip.key = this.baseKey();
    if (echo && echo.handed.length) res = { ...res, repair: res.repair || { sub: [], show: [], drop: [] } };
    this.paintCheck();
    this.emitState();
    // Redrawn once the reader's hand is out of the way.
    if (res.repair) this.scheduleRedraw();
  }
  checkPending() {
    const c = this.composed() && this._comp;
    return !!(c && c.pending);
  }
}

// The class body lives in atlas/*.js parts; their methods join Atlas.prototype as if written here.
for (const part of [AtlasState, AtlasHead, AtlasEdit, AtlasRead, AtlasFlow, AtlasViews]) {
  const { constructor, ...methods } = Object.getOwnPropertyDescriptors(part.prototype);
  Object.defineProperties(Atlas.prototype, methods);
}

// For tests/js_atlas_logic.mjs (the class too, for its methods on a stub).
export const _internals = { Atlas, timingParts, pipeParts, timingTip, declaredNote, mmaInTip, composeLine, scratchClassOf, evidenceOf, relatedHeads, repairLines, applyRepair, valueWhy, echoDiff, labelSentinels, verdictOf, settleLine, trialValue, checkOf, widthNotes, hostOf, certainRw, rowsText, regNamer,
  wordHex, wordCopyText, parseWord, legalStall, layWrites, concreteLine, editParts, leftOutFields, leftOutParts, operandIn, spellParts, checkPart, guardChoices, hiddenOf, fillOf, slotKinds, carryReg, regField, urSays, immField, floatFormat, floatFits, spellsExactly, layerEdits, slotsDiff, splitEdit, regCount, regCells, regWidthLabel, widthWords, regWidthRange, spellOperand, omDetect, omDetectAll, suffixAt, jointCurrent, omCandidates, omNeeds, omClashes, omValueClash, omResolveEncodings, compatibleChoices, agreedBits, omWrites, writeWindows, commonDotPrefix, prettyOperand, fmtN, fmtPct, mix,
  hoverLatch, hoverIntent, hoverKey, HOVER_GRACE_MS, widestN, ptxFilter, ptxPick, ptxOrder, alignRows, ellipsize, packLines, bridgeHot, bridgeFocus, bridgeStep, bridgeRoute,
  ribbonWidth, orderWeight, flowEdges, flowCrossings, flowLanes, flowStack, stackCrossings, productOf, axisOrtho, coincident, litValues, openValues, pinBlockers, prefOf, SIZINGS, SCALES,
  EMBED_CARDS, EMBED_FOLD_KEY, foldedOf, sectionAt };
