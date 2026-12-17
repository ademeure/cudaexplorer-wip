// Atlas methods (atlas.js mixes them in): showing a page, its state and route, pins, keys.
import { AXIS_COLORS, NONE_COLOR, SIZINGS, VALUE_COLORS, el, mapDiff, regCount } from './base.js';
import { bridgeRoute } from './graph.js';
import { RESOLVE_TIMEOUT_MS, ROW_RW_MAX, RW_PENDING, RW_RETRY_MS, RW_TRIES, buildRoute, certainRw,
  inlineCopy, nextFrame, parseRoute, placeholderToken } from './route.js';
import { widthNotes } from './compose.js';
import { TRIAL_SETS, carryReg, makeEl, slotKinds, subsetsOf } from './fields.js';

export class AtlasState {
  // Not under the reader's hand: a field being typed in waits for endEdit, a held pointer for its click,
  // then the next frame. Only on the composition the repair was for.
  scheduleRedraw() {
    if (this.editing || this.pointerHeld) { this.repairWaits = true; return; }
    this.repairWaits = false;
    const c = this._comp;
    nextFrame(() => {
      if (!c || this._comp !== c) return;
      if (this.editing || this.pointerHeld) { this.repairWaits = true; return; }
      this.redrawLine();
    });
  }
  // The banner's verdict, the sentence and copy bar, the Operands and Encoding cards, the word. Focus stays
  // on the same slot's token and the scroll where it was.
  redrawLine() {
    if (!this.op || !this.doc || !this.cards || this.loadingKey || this.doc.mnemonic !== this.op) return;
    const a = typeof document !== 'undefined' ? document.activeElement : null;
    const inSent = a && this.sentEl && this.sentEl.contains(a) && a.dataset;
    // A slot's token by its slot; other controls (the copy bar's buttons) by their place.
    const FOCUSABLE = 'button, [tabindex], input, select, a[href]';
    const focus = !inSent ? null : a.dataset.slot ? `[data-slot="${CSS.escape(a.dataset.slot)}"]` : a.dataset.guard != null ? '[data-guard]'
      : [...this.sentEl.querySelectorAll(FOCUSABLE)].indexOf(a);
    const open = k => this.cards[k] && !(this.folded && this.folded.has(k));
    const hadWord = open('encoding') && !!this.wordNow();
    this.keepScroll(() => {
      this.renderSentence();
      if (open('operands')) this.renderOperands();
      if (open('encoding')) this.renderEncoding();
    });
    if (hadWord) this.wordNow(true);
    this.paintCheck();
    if (focus != null && focus !== -1 && this.sentEl) {
      const t = typeof focus === 'number' ? this.sentEl.querySelectorAll(FOCUSABLE)[focus] : this.sentEl.querySelector(focus);
      if (t) t.focus({ preventScroll: true });
    }
    this.pushState();
    this.emitState();
  }
  // Only where the register reading is certain on both sides (same mnemonic).
  changeNotes() {
    const rl = this.readLine, t = rl && rl.r.target, d = this.doc, c = this.cur, f = this.form;
    if (!t || !d || !c || !f || t.op !== d.mnemonic) return [];
    const f0 = d.forms.find(x => x.vk === t.form);
    const c0 = this.comboById && this.comboById[t.combo];
    const rw0 = f0 && this.rwFor(c0 && !c0.decl ? c0 : null, f0), rw1 = this.rwFor(c, f);
    if (!certainRw(rw0) || !certainRw(rw1)) return [];
    const side = (form, rw) => Object.fromEntries(form.operands.filter(o => !o.never)
      .map(o => [o.label, { dir: o.dir, regs: (rw.ops || [])[form.operands.indexOf(o)] || [] }]));
    return widthNotes(side(f0, rw0), side(f, rw1));
  }
  copyNow() {
    const ic = inlineCopy(), c = this.cur, f = this.form, d = this.doc;
    if (!ic || !c || !f || !d) return null;
    const pick = { head: c.head, combo: c.decl ? null : c.id, form: f.vk, hyp: !!c.decl };
    const comp = this.composed();
    if (comp) {
      pick.host = { context: this.readLine.context, guard: this.shownGuard(),
        operands: comp.operands.map(x => ({ slot: x.slot, text: x.text })) };
    } else {
      pick.shown = this.shownTexts || {};
      pick.regsBySlot = this.shownRegs || {};
      pick.edited = {};
      for (const o of f.operands) { const t = o.never ? null : this.editText(o); if (t != null) pick.edited[o.label] = t; }
      if (this.guardEdit) pick.guard = this.guardEdit;
    }
    const opts = { regs: this.regsMode, style: this.copyStyle };
    // Control-word bits the reader flipped ride the copy as its span.
    const w = this.flipNow();
    if (w && w.ctl && !w.error && !w.pending) opts.control = ic.controlOf(w.hex);
    // The widths are the row's own reading (/api/atlas_rw); until it lands the bar copies nothing: the form's
    // sample could differ (an operand modifier, a masked .256 load), and a copy is used unchecked.
    if (opts.regs !== 'literal' && typeof ic.rowText === 'function') {
      const text = ic.rowText(d, pick);
      if (text) {
        const got = this.rowReading(d.arch || this.arch, text);
        if (got.pending) return { ok: false, pending: true, code: 'pending', refused: RW_PENDING };
        pick.rowRw = got.rw;
      }
    }
    return ic.format(d, pick, opts);
  }
  // {rw} once the viewer answered ({ok: false, error} when it could not: InlineCopy.format refuses all but a
  // certain reading), else {pending: true}. A failure on the way is asked again after RW_RETRY_MS, at most RW_TRIES times.
  rowReading(arch, text) {
    const lifecycle = this.lifecycle;
    if (!this.rowRws) this.rowRws = new Map();
    const k = (arch || '') + '\u0000' + text;
    const hit = this.rowRws.get(k);
    if (hit && !(hit.retry && Date.now() - hit.at >= RW_RETRY_MS)) return hit;
    const tries = (hit ? hit.tries : 0) + 1;
    const ent = { pending: true, tries };
    this.rowRws.set(k, ent);
    if (this.rowRws.size > ROW_RW_MAX) this.rowRws.delete(this.rowRws.keys().next().value);
    const failed = (why, again) => ({ rw: { ok: false, error: why }, tries, at: Date.now(), retry: again && tries < RW_TRIES });
    const land = v => {
      if (this.rowRws.get(k) !== ent) return;
      this.rowRws.set(k, v);
      this.rowReadingLanded();
      if (v.retry) {
        const t = lifecycle.timeout(() => this.rowReadingLanded(), RW_RETRY_MS + 50);
        if (t && typeof t.unref === 'function') t.unref();
      }
    };
    const q = `/api/atlas_rw?arch=${encodeURIComponent(arch || '')}&text=${encodeURIComponent(text)}`;
    (async () => {
      let r;
      try {
        r = await lifecycle.fetch(this.api + q, { headers: { Accept: 'application/json' }, signal: AbortSignal.timeout(RESOLVE_TIMEOUT_MS) });
    if (!lifecycle.alive) return;
      } catch (e) {
        return land(failed(e && e.name === 'TimeoutError' ? `no answer within ${RESOLVE_TIMEOUT_MS / 1000} s`
          : `no answer: ${e && e.message}`, true));
      }
      if (r.status === 404) return land(failed('this ISA Viewer cannot read a row (an older build)', false));
      if (r.status === 503) return land(failed('the viewer is busy', true));
      if (!r.ok) return land(failed(`${r.status} ${r.statusText}`, true));
      let j;
      try { j = await r.json();
    if (!lifecycle.alive) return; } catch (_) { return land(failed('an answer that is not JSON', true)); }
      return land({ rw: j });
    })().catch(lifecycle.guard(e => { if (typeof console !== 'undefined') console.warn('atlas: a row reading could not land', e); }));
    return ent;
  }
  rowReadingLanded() {
    if (this.copyEl && this.copyEl.isConnected) this.refreshCopy();
    else this.emitState();
  }
  // sass-isa/atlas-embed@1 `state`, after every change.
  embedState() {
    // While another op's page loads (or failed to), cur and form are the old page's.
    const pageOk = !!(this.op && this.doc && this.doc.mnemonic === this.op && (!this.arch || this.doc.arch === this.arch)
      && !this.loadingKey);
    const rl = this.readLine, c = pageOk ? this.cur : null, f = pageOk ? this.form : null;
    const comp = this.composed();
    const t = rl && rl.r.target;
    const cp = c ? this.copyNow() : null;
    const w = c ? this.wordNow() : null;
    const pending = !!(this._comp && this._comp.pending);
    let ck = !comp ? null : comp.check ? { ...comp.check, ...(pending ? { pending: true } : {}) }
      : pending ? { verdict: 'pending', why: "the viewer's assembler is checking this line" }
        : { verdict: 'unchecked', why: 'not checked yet' };
    // What the line leaves out of what the reader wrote, whatever the verdict.
    if (ck && comp.dropped.length) ck = { ...ck, dropped: comp.dropped.map(d => ({ slot: d.slot, text: d.text, why: d.why })) };
    return {
      arch: this.arch || null, op: this.op || null, head: c ? c.head : null, form: f ? f.vk : null,
      route: !this.arch ? null : pageOk || !this.op ? buildRoute(this.route()) : buildRoute({ arch: this.arch, op: this.op }),
      seen: !!(c && !c.decl), hyp: !!(c && c.decl),
      line: comp ? comp.line : null,
      changed: !!(t && (rl.away || !c || !f || c.head !== t.head || f.vk !== t.form)),
      dropped: comp ? comp.dropped : [], filled: comp ? comp.filled : [],
      placeholders: comp ? comp.filled.filter(x => x.placeholder).map(x => x.slot) : [],
      // null: nobody judged it here (an inline line, no answer), so the host's own check decides.
      check: ck, ready: comp && comp.unfinished ? false : !ck ? null : ck.verdict === 'assembles' ? true : ck.verdict === 'unchecked' || ck.verdict === 'pending' ? null : false,
      inline: !cp ? { refused: 'no instruction on screen', code: 'no_target' } : cp.ok ? { line: cp.line, block: cp.block, notes: cp.notes }
        : { refused: cp.refused, code: cp.code, ...(cp.pending ? { pending: true } : {}) },
      regs: this.regsMode,
      notes: comp ? this.changeNotes() : [],
      // Additive: the reader typed an operand or the guard, or flipped a bit.
      edited: !!(c && (this.edits.size || this.guardEdit != null || this.flipNow())),
      word: w && w.hex != null && !w.pending ? Object.assign({ ic: w.hex, from: w.from }, w.error ? { error: w.error } : {}) : null,
    };
  }
  emitState() {
    if (!this.onEmbedState) return;
    if (this.reading || (this.readLine && !this.readLine.shown)) return;
    // A loading page's own state goes out once it stands.
    if (this.loadingKey) return;
    // A line not yet judged goes to the viewer: this state says `pending` and the verdict follows.
    this.settle();
    const state = this.embedState();
    // Only an explicit instruction edit creates this event. Reads, checks and
    // repairs can send state again without ever acquiring edit intent.
    if (this.editPending) {
      const { base, intent } = this.editPending;
      this.editPending = false;
      if (this.onEmbedEdit) this.onEmbedEdit(state, base, this.editSnapshot(state, base), this.editDelta(intent));
    } else this.onEmbedState(state);
  }
  route() {
    return {
      arch: this.arch, op: this.op,
      formVk: this.op && this.form ? this.form.vk : null,
      pins: this.op ? [...this.pins].map(([j, t]) => `x${j}=${t}`) : [],
      ops: this.op ? [...this.opPins].map(([s, k]) => `${s}=${k}`)
        .concat([...this.omSel].map(([k, v]) => `${k}=${v}`)) : [],
      form: this.op && this.formSel ? this.formById[this.formSel]?.vk : null,
      // When the view shows hypotheses the reader's own sizing would not.
      hyp: !!(this.op && this.hyp && ((this.cur && this.cur.decl) || this.sizing !== this.sizingPref)),
      ptx: this.op && this.ptxPin ? (this.ptxModeEff() === 'corpus' ? '~' : '') + this.ptxPin : null,
      head: this.op && this.ptxHead && this.comboById[this.ptxHead] ? this.comboById[this.ptxHead].mods : null,
    };
  }
  // `moved` false: only the word landed.
  pushState(moved = true) {
    if (!this.opts.onState) return;
    // `word`: what both views show; `ic`: the same, where the rest of the route does not give it back, once read (the bits
    // may be another instruction's); `held`: a word from elsewhere has still to land.
    const word = this.pageWord(), f = this.flipNow();
    if (!f || !f.pending) this.routeIc = this.edits.size || this.guardEdit != null || f ? word : null;
    this.opts.onState({ ...this.route(), formVk: this.wordVk(), word, ic: this.routeIc, held: !!(this.heldNow() || (f && f.by && f.pending)) }, moved);
  }
  pageStands() {
    return !!(this.op && this.doc && !this.loadingKey && this.doc.arch === this.arch && this.doc.mnemonic === this.op);
  }
  // The variant of the word's bits: the one they were set on until they are read.
  wordVk() {
    const f = this.heldNow() || this.flipNow();
    return (f && f.vk) || (this.op && this.form ? this.form.vk : null);
  }
  // The Encoding card's word, unless it is the form's witness in place of a line nothing could encode.
  pageWord() {
    const w = this.pageStands() ? this.wordNow() : null;
    return w && w.hex != null && w.from !== 'witness' ? w.hex : null;
  }
  // The current form and the combination's instruction-level tokens in print order. `opWrites`: every
  // operand modifier as the sentence shows it, as [[[start, len], ...], value] spread LSB-first
  // (tools/modcombo.py `_write`), so the lab prints what the atlas does. `opChosen`: the reader picked one.
  // `opDropped`: values the head rules out, which write nothing. `ic`: the word on the page (or about to land), `wait`
  // while it is being built, `noWord` why there is none; `built`: the text of one the builder made, whose operands are
  // not the sentence's. null while no instruction stands.
  labSelection() {
    if (!this.pageStands()) return null;
    const held = this.heldNow(), w = held ? null : this.wordNow(true), ic = held ? held.hex : this.pageWord();
    const c = this.cur;
    return {
      arch: this.arch, op: this.op, vk: this.wordVk(),
      head: c ? c.head : this.op,
      mods: c ? c.vals.filter(Boolean).flatMap(t => t.split('.')) : [],
      decl: !!(c && c.decl),
      opWrites: this.opWrites(),
      opChosen: ((this.form && this.form.operands) || []).some(o => (o.mods || []).some(md => this.omChosen(o, md))),
      opDropped: this.omDropped(),
      ic,
      wait: w && w.pending ? w.built : null,
      noWord: w && !w.pending && ic == null ? (w.refused ? `${w.refused} refuses it` : 'it could not be encoded') + (w.why.length ? ` (${w.why.join('; ')})` : '') : null,
      built: w && w.from === 'builder' ? w.text : null,
    };
  }
  // `word`: the page's instruction ({hex, by}), landed on the page once it stands.
  async show(arch, op, st = null, word = null) {
    const lifecycle = this.lifecycle;
    if (!this.lifecycle.alive) return;
    // Its own word, and bits built for a line of its that has none, land nowhere.
    if (word && (!word.by || (word.untouched && !word.seed))) word = null;
    // A host re-render must not reset the reader's choices, nor race a deep link's pins while it loads.
    if (!st && this.arch === arch && this.op === op && (this.loadingKey === arch + '/' + op
        || (this.doc && this.doc.arch === arch && this.doc.mnemonic === op))) {
      if (word) this.holdWord(word);
      // Once the host has written the history entry of the view it opens.
      await null;
      if (!lifecycle.alive || this.loadingKey) return;
      if (!word) this.pushState(false);
      else if (this.heldWord === word) this.landWord(word);
      return;
    }
    this.holdWord(word);
    // The first page is the page's own boot, not a move: the embed's first open is read meanwhile.
    if (this.arch != null) { this.moved(); this.pageSeq++; }
    st = st || {};
    // The reader moving elsewhere ends a read line (an embed keeps it for its host until the next open).
    if (this.readLine && !this.opts.embed && !this.readLine.ops.has(op)) this.readLine = null;
    this.readError = null;
    // While the new document loads, doc, cur and form are still the old page's.
    if (this.arch !== arch || this.op !== op) this.dropComp();
    this.arch = arch;
    this.op = op;
    this.closePop();
    // A new instruction starts at its title, except on a history step (st.keepScroll, the page's Back or Forward),
    // which keeps the place the browser restored.
    if (!this.doc || this.doc.mnemonic !== op || this.doc.arch !== arch) this.renderLoading(!st.keepScroll);
    let doc;
    const key = arch + '/' + op;
    this.loadingKey = key;
    const turn = this.showTurn = {};
    try {
      doc = await this.fetchDoc(arch, op);
    if (!lifecycle.alive) return;
    } catch (e) {
    if (!lifecycle.alive) return;
      if (this.loadingKey === key) this.loadingKey = null;
      if (this.arch === arch && this.op === op) { this.renderError(`Could not load ${op}: ${e.message}`); this.emitState(); this.pageShown(); }
      return;
    } finally {
      if (this.loadingKey === key) this.loadingKey = null;
    }
    // A newer address of the same page, opened while this one loaded, is the one to show.
    if (this.arch !== arch || this.op !== op || this.showTurn !== turn) return;
    if (!doc.ok) { this.renderError(doc.error || `${op} is not available on ${arch}`); this.emitState(); this.pageShown(); return; }
    const same = this.doc === doc;
    this.doc = doc;
    if (!same) this.prepare(doc);
    this.applyRouteState(st);
    this.renderOp();
    this.pageShown();
    this.landWord(this.heldWord);
    // A late index for another SM must not replace the jump list.
    this.fetchIndex(arch).then(lifecycle.guard(ix => { if (this.arch === arch && ix && ix.ok) { this.index = ix; this.fillJump(); } })).catch(lifecycle.guard(() => {}));
  }
  async showMap(arch, q = '') {
    const lifecycle = this.lifecycle;
    if (!this.lifecycle.alive) return;
    // A host repainting the map it shows is no move of the reader's, nor is atlas.html's first route: a
    // jump or the host's first open still lands.
    if (this.arch != null && (this.op != null || this.arch !== arch)) { this.moved(); this.pageSeq++; }
    if (this.readLine && !this.opts.embed && this.readLine.r.target) this.readLine = null;
    this.readError = null;
    this.arch = arch;
    this.op = null;
    this.doc = null;
    this.heldWord = null;
    this.closePop();
    this.resetTransient();
    // A cold server takes seconds over the index.
    this.root.replaceChildren(el('div', { class: 'at-skel at-skel-note', style: { height: '140px' } },
      `Loading the ${arch} instructions…`),
      el('div', { class: 'at-skel', style: { height: '520px' } }));
    this.paintHostActs(false);
    let ix;
    try { ix = await this.fetchIndex(arch);
    if (!lifecycle.alive) return; } catch (e) {
    if (!lifecycle.alive) return;
      if (this.arch === arch && !this.op) { this.renderError(`Could not load the ${arch} index: ${e.message}`); this.pageShown(); }
      return;
    }
    if (this.arch !== arch || this.op) return;
    if (!ix.ok) { this.renderError(ix.error || 'index unavailable'); this.pageShown(); return; }
    this.index = ix;
    this.renderMap(ix, q);
    this.pageShown();
  }
  resetTransient() {
    if (this.cards?.flow?.wrap) this.ro.unobserve(this.cards.flow.wrap);
    this.endFullscreen();
    this.hotLatch.now();
    this.tipLatch.now();
  }
  renderLoading(toTop = false) {
    this.resetTransient();
    // A new instruction starts at its title: the page kept the last page's scroll, so a map tile below the fold, a
    // SASS row or the Jump box opened the instruction part way down, with its name out of view.
    const above = toTop ? this.root.getBoundingClientRect().top : 0;
    if (above < 0) scrollBy({ top: above, behavior: 'instant' });
    this.root.replaceChildren(
      el('div', { class: 'at-skel', style: { height: '150px' } }),
      el('div', { class: 'at-skel', style: { height: '150px' } }),
      el('div', { class: 'at-grid' },
        el('div', { class: 'at-skel', style: { height: '460px' } }),
        el('div', { class: 'at-skel', style: { height: '460px' } })));
    this.paintHostActs(false);
  }
  // Without a document the Encoding lab still opens on the opcode's own variant.
  renderError(msg) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    this.resetTransient();
    const lab = this.op && this.opts.openLab
      ? el('button', { class: 'at-btn at-lab', title: 'the bit-level encoding editor for this opcode',
        onclick: () => this.toLab({ arch: this.arch, op: this.op, vk: null, head: this.op, mods: [], decl: false, opWrites: [] }) }, '▤ Encoding lab')
      : null;
    this.root.replaceChildren(el('div', { class: 'at-err' }, msg,
      ' ', el('button', { class: 'at-btn', onclick: () => this.navigate({ arch: this.arch }) }, 'All instructions'),
      lab ? ' ' : null, lab));
    this.paintHostActs(false);
  }
  prepare(d) {
    this.formById = Object.fromEntries(d.forms.map(f => [f.id, f]));
    d.axes.forEach((ax, j) => {
      ax.j = j;
      ax.color = AXIS_COLORS[j % AXIS_COLORS.length];
      ax.valueColor = {};
      let k = 0;
      for (const v of ax.values) ax.valueColor[v.tok] = v.tok ? VALUE_COLORS[k++ % VALUE_COLORS.length] : NONE_COLOR;
    });
    for (const c of d.combos) { c.decl = false; c.formIds = Object.keys(c.forms); }
    const listed = (d.declared && d.declared.combos) || [];
    this.decl = listed.map((c, i) => {
      const forms = Object.fromEntries(c.forms.map(f => [f, 0]));
      return { id: 'd' + i, vals: c.vals, forms, formIds: c.forms, rows: 0, decl: true,
        head: this.headOf(c.vals), mods: c.vals.filter(Boolean).join('.'), ptx: null, examples: [], archs: [] };
    });
    this.nListed = this.decl.length;
    // A head only other forms printed is a hypothesis for this form: its twin is a declared combination
    // drawn (in "all encodings") only while the head's own forms are out of view.
    d.combos.forEach((c, i) => {
      const only = (c.decl_forms || []).filter(f => !(f in c.forms));
      if (only.length) {
        this.decl.push({ id: 't' + i, twinOf: c.id, vals: c.vals, forms: Object.fromEntries(only.map(f => [f, 0])), formIds: only,
          rows: 0, decl: true, head: c.head, mods: c.mods, ptx: null, examples: [], archs: [] });
      }
    });
    this.comboById = Object.fromEntries(d.combos.concat(this.decl).map(c => [c.id, c]));
    this.formSlots = {};
    for (const f of d.forms) {
      const m = {};
      for (const o of f.operands) if (!o.never) m[o.label] = o.kind;
      this.formSlots[f.id] = m;
    }
    this.seenVar = d.axes.map((_, j) => d.combos.some(c => c.vals[j]));
    this.flowOrderKey = null;
    this.ptxListAll = false;
    this.ptxQuery = '';
    this.formsAll = false;
    this.combosAll = false;
    this.fxOpen = new Set();
  }
  headOf(vals) {
    const t = vals.filter(Boolean);
    return this.doc.mnemonic + (t.length ? '.' + t.join('.') : '');
  }
  // `land`: a flip landing on this page in place; else a pending flip or undo lands once the page is its own.
  applyRouteState(st, land = null) {
    const d = this.doc;
    this.endEdit();
    // Typed operands, guard and flipped word belong to the page they were made on.
    this.editPending = false;
    this.edits = new Map();
    this.guardEdit = null;
    this.flip = null;
    this.pins = new Map();
    this.opPins = new Map();
    this.sel = null;
    this.formSel = null;
    this.formUnset = false;
    this.ptxPin = null; this.ptxPinMode = null;
    this.focusAxis = null;
    this.flowView = null;
    // With nothing seen the declared paths are the only ones; a set too large to list cannot be drawn.
    this.sizing = this.sizingPref === 'all' && !this.canAll() ? 'corpus' : this.sizingPref;
    if (!d.combos.length && this.decl.length) this.sizing = 'all';
    this.colorBy = null;
    for (const p of st.pins || []) {
      const m = /^x(\d+)=(.*)$/.exec(p);
      if (m && d.axes[+m[1]] && d.axes[+m[1]].values.some(v => v.tok === m[2])) {
        this.pins.set(+m[1], m[2]);
        if (!d.axes[+m[1]].values.find(v => v.tok === m[2]).seen) this.hyp = true;
      }
    }
    this.omSel = new Map();
    for (const p0 of st.ops || []) {
      let p = p0;
      try { p = decodeURIComponent(p0); } catch (e) { /* already plain */ }
      const om = /^([A-Za-z]+\d*):([^=]+)=(.*)$/.exec(p);
      if (om) { this.omSel.set(om[1] + ':' + om[2], om[3]); continue; }
      const m = /^([A-Za-z]+\d*)=(.+)$/.exec(p);
      if (m) this.opPins.set(m[1], m[2]);
    }
    if (st.form) {
      const f = d.forms.find(x => x.vk === st.form || x.id === st.form);
      if (f) this.formSel = f.id;
    }
    if (st.hyp) this.hyp = true;
    this.ptxHead = null;
    this.applyBridgeRoute(st);
    // The reader moving meanwhile drops a landing.
    const pe = land || (this.pendingEdit && this.navSeq <= this.pendingEdit.nav + 2 ? this.pendingEdit : null);
    const left = this.pendingEdit;
    this.pendingEdit = null;
    if (pe && pe.arch === this.arch && pe.op === d.mnemonic) this.applyLand(pe);
    // A landing that goes nowhere takes back the mnemonic it gave the read line.
    else if (left && left.added && left.rl) left.rl.ops.delete(left.added);
  }
  applyBridgeRoute(st) {
    const r = bridgeRoute(this.doc, this.decl, st, this.canAll());
    if (!r) return;
    if (r.sel) {
      this.sel = r.sel;
      this.ptxHead = r.head;
      if (this.formSel && !(this.formSel in this.comboById[r.sel].forms)) this.formSel = null;
    } else if (r.pins) {
      this.pins = new Map(r.pins);
      this.hyp = true;
    } else if (r.ptx) {
      if (r.mode !== (this.ptxMode || r.def)) this.ptxMode = r.mode;
      this.ptxPin = r.ptx;
    }
  }
  // Framed by another app (the embed), it opens in a new tab, as the Encoding lab does.
  crossLink(r, label) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const href = this.opts.crossHref ? this.opts.crossHref(Object.assign({ arch: this.arch }, r)) : null;
    if (!href) return null;
    const what = r.head != null ? r.head : r.ptx;
    const tab = !!this.opts.embed;
    const title = `open ${what} in PTX ↔ SASS` + (tab ? ', in a new tab' : '');
    return el('a', { class: 'at-xref', href, title, 'aria-label': title, target: tab ? '_blank' : null, rel: tab ? 'noopener' : null,
      onclick: e => {
        e.stopPropagation();
        if (!tab && e.button === 0 && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && this.opts.follow) { e.preventDefault(); this.moved(); this.opts.follow(href); }
      } }, label || '↗');
  }
  compatForms(opPins, skip) {
    const out = new Set();
    for (const f of this.doc.forms) {
      const slots = this.formSlots[f.id];
      let ok = true;
      for (const [s, k] of opPins) if (s !== skip && slots[s] !== k) { ok = false; break; }
      if (ok) out.add(f.id);
    }
    return out;
  }
  ptxLinked(c, p) {
    if (!c.ptx) return false;
    const mode = this.ptxModeEff();
    return (mode === 'exact' ? c.ptx.oracle : c.ptx.corpus).some(x => x.ptx === p);
  }
  matches(c, pins, skipAxis) {
    for (const [j, t] of pins) if (j !== skipAxis && c.vals[j] !== t) return false;
    return true;
  }
  pool() {
    return this.hyp ? this.doc.combos.concat(this.decl) : this.doc.combos;
  }
  derive() {
    const d = this.doc;
    const F = this.compatForms(this.opPins);
    this.F = F;
    this._coin = new Map();
    this._open = {};
    const act = [];
    const choices = [];
    let total = 0;
    for (const c of d.combos.concat(this.decl)) {
      let r = 0, ok = false;
      for (const f of c.formIds) if (F.has(f)) { ok = true; r += c.forms[f] || 0; }
      c.eff = r;
      // `reach`: in the forms and PTX in view; `free`: drawn by this sizing with the modifier pins lifted.
      c.reach = ok;
      const inView = c.reach && (!this.ptxPin || this.ptxLinked(c, this.ptxPin)) && (!c.decl || this.hyp);
      c.free = inView && !(c.twinOf && this.comboById[c.twinOf].free);
      c.on = inView && this.matches(c, this.pins) && !(c.twinOf && this.comboById[c.twinOf].on);
      if (c.reach && (!c.decl || this.hyp) && this.matches(c, this.pins)) choices.push(c);
      if (c.on) { act.push(c); if (!c.decl) total += r; }
    }
    act.sort((a, b) => (a.decl - b.decl) || (b.eff - a.eff) || (!!b.twinOf - !!a.twinOf));
    choices.sort((a, b) => (a.decl - b.decl) || (b.eff - a.eff) || (!!b.twinOf - !!a.twinOf));
    this.act = act;
    this.total = total;
    const selected = this.sel && this.comboById[this.sel];
    let cur = selected || null;
    if (!cur) cur = choices[0] || null;
    // Compose mode: nothing seen and the declared set too large to list; the pins spell a draft to test.
    this.menu = !d.combos.length && !this.decl.length && d.axes.length > 0;
    if (!cur && this.menu) {
      const vals = d.axes.map((_, j) => this.pins.get(j) || '');
      cur = { id: 'draft', vals, decl: true, draft: true, rows: 0, eff: 0, ptx: null, examples: [], archs: [],
        forms: Object.fromEntries([...F].map(f => [f, 0])), formIds: [...F],
        head: this.headOf(vals), mods: vals.filter(Boolean).join('.') };
    }
    if (this.formSel && cur && !(this.formSel in cur.forms)) {
      const alt = choices.find(c => this.formSel in c.forms);
      if (alt) cur = alt; else this.formSel = null;
    }
    // A head focused in the bridge lasts while it is the selected combination.
    if (this.ptxHead && (this.sel !== this.ptxHead || !cur || cur.id !== this.ptxHead)) this.ptxHead = null;
    this.cur = cur;
    let form = this.formSel ? this.formById[this.formSel] : null;
    if (!form && cur) {
      let best = null, br = -1;
      for (const f of cur.formIds) if (F.has(f) && (cur.forms[f] || 0) > br) { best = f; br = cur.forms[f] || 0; }
      form = best ? this.formById[best] : null;
    }
    if (!form) {
      const fs = d.forms.filter(f => F.has(f.id)).sort((a, b) => b.rows - a.rows);
      form = fs[0] || d.forms[0];
    }
    this.form = form;
  }
  // Every instruction choice finishes here, including quiet field commits. Capture the
  // displayed line's identity now; the bridge must never retag it with a later open.
  setEdit(intent, quiet = false) {
    const base = this.readLine && this.readLine.base;
    const previous = intent?.all ? null : this.editIntent;
    // Capture choices while handling the pick. Later view derivations cannot rewrite them.
    let composed = null;
    if (base && this.readLine.host) {
      this.derive();
      composed = this.composed();
    }
    const values = { ...previous?.values, ...intent?.values };
    const slots = intent?.all ? composed?.operands.map(x => x.slot) || [] : intent?.slots || [];
    for (const slot of slots) {
      delete values[slot];
      const value = intent?.values?.[slot] ?? composed?.operands.find(x => x.slot === slot)?.text;
      if (value != null) values[slot] = value;
    }
    const axisValues = { ...(intent?.head ? {} : previous?.axisValues) };
    for (const j of intent?.axes || []) axisValues[j] = this.cur?.vals?.[j];
    this.editIntent = { ...previous, ...intent,
      values, axisValues,
      ...(intent?.form || intent?.all ? { formValue: this.form?.vk } : {}),
      ...(intent?.all ? {head: this.cur?.head, guardValue: composed?.guard || ''} : {}),
      axes: [...new Set([...(intent?.head ? [] : previous?.axes || []), ...(intent?.axes || [])])],
      slots: [...new Set([...(previous?.slots || []), ...(intent?.slots || [])])] };
    this.editRevision = (this.editRevision || 0) + 1;
    this.editPending = { base: base ? { ...base } : {}, intent: this.editIntent };
    if (!quiet) this.update();
  }
  update(opts = {}) {
    this.redrawPending = false;
    if (this.editing) this.flushEdit();
    const keep = this.bridgeFocusSel();
    this.derive();
    // A flip that just landed holds for its page until anything changes.
    if (this.flip && this.flip.key == null) this.flip.key = this.baseKey();
    this.renderHeadDyn();
    this.renderSentence();
    // Folded embed cards draw when they unfold (setFold), not into a hidden body.
    const on = k => this.cards[k] && !this.folded.has(k);
    if (!this.folded.has('flow')) this.renderFilters();
    if (!on('ptx')) this.ptxFell = null;
    this.keepScroll(() => {
      if (!this.folded.has('flow')) this.renderFlowCard(opts);
      if (on('ptx')) this.renderPtx();
      if (on('operands')) this.renderOperands();
      if (on('dataflow')) this.renderDataflow();
      if (on('encoding')) this.renderEncoding();
      if (on('examples')) this.renderExamples();
    });
    if (this.hotLatch.value) this.paintHot(this.hotLatch.value);
    if (keep && !this.refocusBridge(keep)) this.hot(null);
    this.settle();
    this.paintCheck();
    this.pushState(!opts.landed);
    this.emitState();
    if (this.reopen) this.reopenEdit();
  }
  bridgeFocusSel() {
    const a = document.activeElement, body = this.cards && this.cards.ptx && this.cards.ptx.body;
    if (!a || !body || !body.contains(a) || !a.classList || !a.classList.contains('px-node')) return null;
    return a.dataset.p ? `.px-node[data-p="${CSS.escape(a.dataset.p)}"]` : `.px-node[data-c="${CSS.escape(a.dataset.c)}"]`;
  }
  refocusBridge(sel) {
    const body = this.cards.ptx && this.cards.ptx.body, again = body && body.querySelector(sel);
    if (!again) return false;
    if (document.activeElement !== again) {
      for (const x of body.querySelectorAll('.px-node[tabindex="0"]')) x.setAttribute('tabindex', '-1');
      again.setAttribute('tabindex', '0');
      again.focus({ preventScroll: true });
    }
    return true;
  }
  pin(j, tok) {
    // Under Show All Paths a ruled-out value is never pinned; off, the older pins give way (relaxPins).
    if (tok !== undefined && this.pinRuled(j, tok)) return;
    this.moved();
    if (tok === undefined || (this.pins.get(j) === tok)) this.pins.delete(j);
    else {
      this.pins.delete(j);
      this.pins.set(j, tok);
      const v = this.doc.axes[j].values.find(x => x.tok === tok);
      if (v && !v.seen) this.hyp = true;
    }
    this.sel = null;
    this.relaxPins(j);
    this.setEdit({ axes: [j] });
  }
  pinPair(ra, a, ca, b, declared = false) {
    this.moved();
    const pinned = this.pins.get(ra) === a && this.pins.get(ca) === b;
    this.pins.delete(ra); this.pins.delete(ca);
    if (!pinned) {
      this.pins.set(ra, a); this.pins.set(ca, b);
      if (declared) this.hyp = true;
      this.relaxPins(ca);
    }
    this.sel = null;
    this.setEdit({ axes: [ra, ca] });
  }
  relaxPins(keep) {
    if (this.menu) return;
    const alive = () => this.pool().some(c => this.matches(c, this.pins)
      && c.formIds.some(f => this.compatForms(this.opPins).has(f)));
    if (alive()) return;
    for (const j of [...this.pins.keys()]) {
      if (j === keep) continue;
      this.pins.delete(j);
      if (alive()) return;
    }
    if (!alive()) this.opPins.clear();
  }
  // A head's own forms and, with "all encodings", the forms that only declare it. [{combo, forms}].
  headForms(c) {
    const fam = [c];
    if (c.twinOf && this.comboById[c.twinOf]) fam.unshift(this.comboById[c.twinOf]);
    if (this.hyp) for (const x of this.decl || []) if (x.twinOf === (c.twinOf || c.id) && !fam.includes(x)) fam.push(x);
    return fam.map(x => ({ combo: x, forms: x.formIds || [] }));
  }
  // Why slot `slot` cannot take `kind` beside the other kind pins (C = UR rules out B = UR on IMAD): null
  // when one form holds them all. No picker asks it; kindTrial's verdicts are tested against it.
  kindPinWhy(slot, kind, forms = null, head = null) {
    const all = forms || ((this.doc && this.doc.forms) || []).map(f => f.id);
    const fs = this.formSlots || {};
    const has = f => fs[f] && fs[f][slot] === kind;
    const kinds = (f, skip) => [...(this.opPins || [])].every(([s, kk]) => s === slot || s === skip || (fs[f] && fs[f][s] === kk));
    if (all.some(f => has(f) && kinds(f)) || !all.some(has)) return null;
    const kname = (s, kk) => `${s} = ${(slotKinds(this.doc, s).find(x => x.kind === kk) || { short: kk }).short}`;
    const one = [...this.opPins].filter(([s]) => s !== slot && all.some(f => has(f) && kinds(f, s)));
    const way = one.length ? one : [...this.opPins].filter(([s]) => s !== slot);
    const who = way.length === 1 ? 'it stands' : one.length ? 'either stands' : 'they stand';
    const short = (slotKinds(this.doc, slot).find(x => x.kind === kind) || { short: kind }).short;
    return `${slot}: ${head || this.op} has no form with ${short} there beside ${way.map(([s, kk]) => kname(s, kk)).join(' and ')}: ${who} in the way`;
  }
  // Each candidate starts from fresh() (the page's own state, pin maps copied); the restoring derive at the
  // end brings back every flag and the page's own objects, so a drawing in progress keeps what it holds.
  tryState(fn) {
    const keys = ['pins', 'opPins', 'sel', 'formSel', 'formUnset', 'ptxPin', 'ptxHead', 'sizing',
      'cur', 'form', 'F', 'act', 'total', 'menu', '_coin', '_open'];
    const keep = Object.fromEntries(keys.map(k => [k, this[k]]));
    const fresh = () => Object.assign(this, keep, { pins: new Map(keep.pins), opPins: new Map(keep.opPins) });
    try { return fn(fresh); } finally { Object.assign(this, keep); this.derive(); Object.assign(this, keep); }
  }
  // `combo` (the type list) keeps that head on screen; without one it is pinOperand's move, whose modifier
  // pins give way unless Show All Paths holds them.
  kindMove(st, slot, kind, combo = null) {
    st.opPins.set(slot, kind);
    st.formSel = null;
    st.formUnset = false;
    if (combo) { if (!combo.draft) st.sel = combo.id; return; }
    st.sel = null;
    if (!st.lifted() && !st.pool().some(c => st.matches(c, st.pins) && c.formIds.some(f => st.compatForms(st.opPins).has(f)))) st.pins.clear();
  }
  // Every kind pick is decided by drawing it through the page's derive, and lands only when a combination
  // stays in view whose form holds `kind` in `slot` (mode 'head': the head on screen). {ok, combo} or
  // {ok: false, why}, why naming what stands in the way.
  kindTrial(slot, kind, mode = 'pin') {
    const c0 = this.cur, k = slotKinds(this.doc, slot).find(x => x.kind === kind);
    if (!k) return { ok: false, why: `${slot}: no form of ${this.op} takes ${kind} there` };
    if (mode === 'head' && !c0) return { ok: false, why: `${slot}: no head on screen to take ${k.short}` };
    const lead = `${slot}: ${mode === 'head' ? c0.head : this.op} has no form with ${k.short} there`;
    const sizeName = (SIZINGS.find(([key]) => key === this.sizing) || [0, this.sizing])[1];
    const has = f => (this.formSlots[f] || {})[slot] === kind;
    const withKind = this.pool().filter(x => (x.formIds || []).some(has));
    // In the order named: modifier pins Show All Paths holds, each other kind pin, the PTX pin, a sizing
    // that leaves the declared forms out.
    const blocks = mode === 'head' || !this.lifted() ? [] : [...this.pins].map(([j, t]) => ({
      name: `the pin ${t ? '.' + t : `${(this.doc.axes[j] || {}).label || 'axis ' + j} = none`}`,
      undo: st => st.pins.delete(j) }));
    for (const [s, kk] of this.opPins) if (s !== slot) blocks.push({
      name: `${s} = ${(slotKinds(this.doc, s).find(x => x.kind === kk) || { short: kk }).short}`,
      undo: st => st.opPins.delete(s) });
    if (this.ptxPin) blocks.push({ name: `the PTX pin ${this.ptxPin}`, undo: st => { st.ptxPin = null; st.ptxHead = null; } });
    if (!this.hyp && this.canAll()) blocks.push({ name: `the “${sizeName}” sizing (only a declared form has it)`, undo: st => { st.sizing = 'all'; } });
    return this.tryState(fresh => {
      const holds = st => !!(st.cur && st.cur.reach && st.form && (st.formSlots[st.form.id] || {})[slot] === kind);
      const attempt = (extra = null) => {
        const st = fresh();
        if (extra) extra(st);
        if (mode !== 'head') { st.kindMove(st, slot, kind); st.derive(); return holds(st) ? st.cur : null; }
        const want = c0.vals.join('.'), base = { opPins: st.opPins, sel: st.sel, formSel: st.formSel, formUnset: st.formUnset, ptxHead: st.ptxHead };
        for (const { combo } of st.headForms(c0)) {
          Object.assign(st, base, { opPins: new Map(base.opPins) });
          st.kindMove(st, slot, kind, combo); st.derive();
          if (holds(st) && st.cur.vals.join('.') === want) return st.cur;
        }
        return null;
      };
      const hit = attempt();
      if (hit) return { ok: true, combo: hit };
      // Those that each alone let the pick land (either stands); else the first fewest set that does
      // (every set of that size is tried, up to TRIAL_SETS); else the head's own modifiers.
      let named = blocks.filter(x => attempt(x.undo)), solo = true, tries = 0;
      for (let n = 2; !named.length && n <= blocks.length && tries < TRIAL_SETS; n++) {
        for (const set of subsetsOf(blocks, n)) {
          if (++tries > TRIAL_SETS) break;
          if (attempt(st => set.forEach(x => x.undo(st)))) { named = set; solo = false; break; }
        }
      }
      for (let n = 2; !named.length && n <= blocks.length; n++) {
        if (attempt(st => blocks.slice(0, n).forEach(x => x.undo(st)))) { named = blocks.slice(0, n); solo = false; }
      }
      if (named.length) {
        const ns = named.map(x => x.name), list = ns.length < 3 ? ns.join(' and ') : `${ns.slice(0, -1).join(', ')} and ${ns[ns.length - 1]}`;
        return { ok: false, why: `${lead} beside ${list}: ${named.length < 2 ? 'it stands' : solo ? 'either stands' : 'they stand'} in the way` };
      }
      const way = mode === 'head' ? c0.vals.filter(t => t && !withKind.some(x => x.vals.includes(t))) : [];
      return { ok: false, why: lead + (way.length
        ? `: ${way.map(t => '.' + t).join(', ')} ${way.length > 1 ? 'stand' : 'stands'} in the way`
        : `; ${withKind.length ? `${withKind[0].head} has one` : 'no head does'}`) };
    });
  }
  // The operand editor's type list: on the head on screen, refused (naming the modifiers in the way) where
  // no form has that kind, never a silent change of width or meaning. Keeps register number `n` where the
  // new field holds it (carryReg); else with a read line the slot is the reader's. `stay`: the field opens
  // again; `quiet`: no redraw; `box`: the number behind a zero register's button. Returns why it cannot, or null.
  retype(o, kind, n, quiet = false, stay = false, box = undefined) {
    const slot = o.label;
    if (!this.cur) return `${slot}: no form of ${this.op} takes ${kind} there`;
    const trial = this.kindTrial(slot, kind, 'head');
    if (!trial.ok) return trial.why;
    const c = trial.combo;
    this.endEdit();
    this.kindMove(this, slot, kind, c);
    this.derive();
    this.edits.delete(slot);
    const no = this.form && this.form.operands.find(x => x.label === slot && !x.never);
    if (n === null && box != null && /^\d+$/.test(String(box))) { const key = this.zeroKey(o, 0); this.zeroMemo.set(key, +box); }
    if (no && no.kind === kind) {
      const rw = this.rwFor(this.cur, this.form), regs = (rw && rw.ops && rw.ops[this.form.operands.indexOf(no)]) || no.regs || [];
      const us = (this.doc || {}).ur_silicon;
      const text = carryReg(n, no, regCount(regs.filter(e => e.kind === kind)), us && us.max != null ? us.max : null);
      if (text) this.putOperand(no, text);
      else if (this.readApplies()) this.edits.set(slot, placeholderToken(slot));
    }
    this.setEdit({ slots: [slot], form: true }, true);
    if (quiet) return null;
    this.moved();
    this.update();
    const t = stay && this.sentEl && this.sentEl.querySelector(`.at-line .at-tok.opnd[data-slot="${CSS.escape(slot)}"]`);
    if (t) this.startEdit(t);
    return null;
  }
  // A kind that would leave no combination in view is refused (kindTrial): the pickers grey it and say why.
  pinOperand(slot, kind) {
    if (kind !== undefined && this.opPins.get(slot) !== kind && !this.kindTrial(slot, kind, 'pin').ok) return;
    this.moved();
    if (kind !== undefined && this.opPins.get(slot) !== kind) this.kindMove(this, slot, kind);
    else {
      this.opPins.delete(slot);
      this.formSel = null;
      this.formUnset = false;
      this.sel = null;
      if (!this.pool().some(c => this.matches(c, this.pins) && c.formIds.some(f => this.compatForms(this.opPins).has(f)))) this.pins.clear();
    }
    this.setEdit({ slots: [slot], form: true });
  }
  selectCombo(id) {
    if (this.sel === id) { this.update(); return; }
    const c = this.comboById[id];
    if (!c) return;
    this.moved();
    this.sel = id;
    this.setEdit({ head: c.head });
  }
  selectForm(id) {
    this.moved();
    this.formSel = this.formSel === id ? null : id;
    this.formUnset = this.formSel == null;
    this.setEdit({ form: true });
  }
  // PTX pins and modes filter the view. Only choosing a head edits the instruction.
  pinPtx(p, mode = null) {
    this.moved();
    if (mode) this.ptxMode = mode;
    // A pin taken where the embed's bridge fell back to shared lines keeps that mode while it lasts, and is
    // no choice of the reader's (C23).
    const onShared = this.ptxFell || (this.ptxPin && this.ptxPinMode === 'corpus');
    this.ptxPinMode = onShared && !this.ptxMode ? 'corpus' : null;
    this.ptxPin = this.ptxPin === p ? null : p;
    if (!this.ptxPin) this.ptxPinMode = null;
    this.ptxHead = null;
    this.update();
  }
  setPtxMode(mode) {
    this.moved();
    this.ptxMode = mode;
    this.ptxPin = null;
    this.ptxPinMode = null;
    this.update();
  }
  unfocusHead() {
    this.moved();
    this.ptxHead = null;
    this.update();
  }
  pickHead(id) {
    this.moved();
    const c = this.comboById[id];
    if (!c) return;
    this.ptxHead = id;
    this.ptxPin = null;
    if (this.sel === id) { this.update(); return; }
    this.sel = id;
    if (this.formSel && !(this.formSel in c.forms)) this.formSel = null;
    this.setEdit({ head: c.head });
  }
  // Every modifier pin at once, a read line's too (↺ Reset goes back to the line). Operand kinds and the
  // PTX pin keep their own ×: dropping a KernelScope row's operand kind moved its form.
  removeAll() {
    if (!this.pins.size) return;
    this.moved();
    const axes = [...this.pins.keys()];
    this.pins = new Map();
    this.sel = null;
    this.setEdit({ axes });
  }
  // The read line's route on this page: the baseline the reset (↺ Reset, clearAll) goes back to.
  readBase() {
    const rl = this.readLine, t = rl && rl.r.target, d = this.doc;
    if (!t || rl.away || !d || t.op !== this.op) return null;
    const p = parseRoute(rl.r.route);
    if (p.arch && p.arch !== this.arch) return null;
    const pins = new Map(), opPins = new Map(), om = new Map();
    for (const x of p.pins || []) {
      const m = /^x(\d+)=(.*)$/.exec(x), ax = m && d.axes[+m[1]];
      if (ax && (ax.values || []).some(v => v.tok === m[2])) pins.set(+m[1], m[2]);
    }
    for (const x0 of p.ops || []) {
      let x = x0;
      try { x = decodeURIComponent(x0); } catch (e) { /* already plain */ }
      const o = /^([A-Za-z]+\d*):([^=]+)=(.*)$/.exec(x);
      if (o) { om.set(o[1] + ':' + o[2], o[3]); continue; }
      const m = /^([A-Za-z]+\d*)=(.+)$/.exec(x);
      if (m) opPins.set(m[1], m[2]);
    }
    const f = p.form ? (d.forms || []).find(x => x.vk === p.form || x.id === p.form) : null;
    return { pins, opPins, om, form: f ? f.id : null };
  }
  readPins() { const b = this.readBase(); return b ? b.pins : null; }
  modChoices() {
    const b = this.readBase();
    return mapDiff(this.omSel, b && b.om) + mapDiff(this.pins, b && b.pins);
  }
  clearAll() {
    this.moved();
    this.endEdit();
    this.editPending = false;
    this.editIntent = null;
    const b = this.readBase();
    this.pins = b ? new Map(b.pins) : new Map();
    this.opPins = b ? new Map(b.opPins) : new Map();
    this.formSel = b ? b.form : null;
    this.formUnset = false;
    this.omSel = b ? new Map(b.om) : new Map();
    this.sel = null; this.ptxPin = null; this.ptxHead = null;
    this.edits.clear(); this.guardEdit = null; this.flip = null; ++this.flipSeq;
    this.update();
  }
  // atlas-embed@1 `ui`: the atlas sizes in px, so the page zooms as a whole, 0.5 to 2.
  setUiScale(scale) {
    const v = Number(scale);
    if (!this.opts.embed || !(v >= 0.5 && v <= 2)) return;
    document.documentElement.style.zoom = v === 1 ? '' : String(v);
    this.relayout();
  }
  hasChoices() {
    // What differs from the read line's own route, not what its route set.
    const b = this.readBase();
    // A form the page dropped (corpus-only sizing) is no choice; one the reader let go of is.
    const bf = b ? b.form : null;
    const form = this.formSel != null ? this.formSel !== bf : !!(this.formUnset && bf != null);
    return !!(this.modChoices() || mapDiff(this.opPins, b && b.opPins) || form
      || this.sel || this.ptxPin
      || this.edits.size || this.guardEdit != null || this.flipNow());
  }
  onKey(e) {
    if (!this.root.getClientRects().length) return;
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) {
      if (e.key === 'Escape') {
        this.moved();
        if (this.fs && this.fs.overlay.contains(e.target)) this.fs.overlay.focus(); else e.target.blur();
      }
      return;
    }
    if (e.key === '/' && !e.metaKey && !e.ctrlKey) {
      const s = this.fs ? this.fs.overlay.querySelector('input') : this.root.querySelector('.mp-search input, .at-jump input');
      if (s) { e.preventDefault(); s.focus(); s.select(); }
    } else if (e.key === 'Escape') {
      this.moved();
      if (this.editing) this.endEdit();
      else if (this.popEl) this.closePop();
      else if (this.op && this.focusAxis != null && (!this.fs || this.fs.key === 'flow')) { this.focusAxis = null; this.update(); }
      else if (this.fs) this.closeFullscreen();
      else if (this.op && this.doc && this.hasChoices()) this.clearAll();
    } else if (this.op && e.key === 'h' && !e.metaKey && !e.ctrlKey && !e.altKey && this.doc && this.doc.axes.length && !this.menu) {
      const ks = SIZINGS.map(([k]) => k).filter(k => k !== 'all' || this.canAll());
      this.setSizing(ks[(ks.indexOf(this.sizing) + 1) % ks.length]);
    } else if (e.key === 'm' && this.op) {
      this.navigate({ arch: this.arch });
    }
  }
}
