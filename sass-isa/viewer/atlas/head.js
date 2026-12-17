// Atlas methods (atlas.js mixes them in): tips, popovers, the section bar, cards, full screen, the header.
import { EMBED_CARDS, EMBED_FOLD_KEY, el, fmtFull, fmtPct, lockScroll, regCount, sectionAt, store, uiZoom } from './base.js';
import { declaredNote, pipeParts, timingParts } from './timing.js';
import { bridgeHot, litValues, regNamer } from './graph.js';
import { COPY_STYLES, INLINE_HINT, REG_MODES, TIER_TIP, inlineCopy, parseRoute, placeholderToken, rowsText } from './route.js';
import { hiddenOf, makeEl, selectText } from './fields.js';

export class AtlasHead {
  // tip(ev, null) hides after the hover grace; a new tip inside it replaces the old one in place.
  tip(ev, html) {
    this.tipLatch.set(html ? { x: ev.clientX, y: ev.clientY, html } : null);
  }
  tipOff() {
    this.tipLatch.now();
  }
  paintTip(v) {
    const t = this.tipEl;
    if (!v) { t.classList.remove('on'); return; }
    if (t._html !== v.html) { t.innerHTML = v.html; t._html = v.html; }
    t.classList.add('on');
    // clientX and the window are in screen px; the tip's left and size in the page's (setUiScale).
    const z = uiZoom(), pad = 14, vx = v.x / z, vy = v.y / z;
    const w = t.offsetWidth, h = t.offsetHeight;
    let x = vx + pad, y = vy + pad;
    if (x + w > innerWidth / z - 8) x = vx - w - pad;
    if (y + h > innerHeight / z - 8) y = vy - h - pad;
    t.style.left = x + 'px';
    t.style.top = y + 'px';
  }
  closePop() {
    if (this.popEl) { this.popEl.remove(); this.popEl = null; }
  }
  onDown(e) {
    if (this.popEl && !this.popEl.contains(e.target)) { this.moved(); this.closePop(); }
  }
  openPop(anchor, build) {
    this.moved();
    this.closePop();
    const p = el('div', { class: 'at-pop' });
    build(p);
    this.root.append(p);
    const z = uiZoom(), rr = this.root.getBoundingClientRect(), ar = anchor.getBoundingClientRect();
    let x = (ar.left - rr.left) / z, y = (ar.bottom - rr.top) / z + 6;
    const w = p.offsetWidth, rw = rr.width / z;
    if (x + w > rw - 8) x = Math.max(8, rw - w - 8);
    p.style.left = x + 'px';
    p.style.top = y + 'px';
    this.popEl = p;
  }
  // One transient highlight across every panel; hot(null) clears after the hover grace, so moving from
  // mark to mark never paints the page undimmed in between.
  hot(spec) {
    this.hotLatch.set(spec);
  }
  paintHot(spec) {
    const lifecycle = this.lifecycle;
    this._hot = spec;
    if (this._hotRaf) return;
    this._hotRaf = lifecycle.frame(() => {
      this._hotRaf = 0;
      const s = this._hot || {};
      const combos = s.combos || null;
      const r = this.root;
      const svg = r.querySelector('.fl-svg');
      if (svg) {
        svg.classList.toggle('has-hot', !!combos);
        for (const p of svg.querySelectorAll('.fl-rib')) p.classList.toggle('hot', !!combos && combos.has(p.dataset.c));
        const lit = combos && litValues(combos, this.comboById);
        for (const g of svg.querySelectorAll('.fl-node')) {
          g.classList.toggle('hotax', s.axis != null && +g.dataset.ax === s.axis);
          g.classList.toggle('nocoin', !!s.coin && +g.dataset.ax !== s.coin.axis && !s.coin.keys.has(g.dataset.key));
          // Show All Paths' ruled grey says more than the white of a lit path.
          g.classList.toggle('lit', !!lit && lit.has(g.dataset.key) && !g.classList.contains('ruled'));
        }
      }
      for (const h of r.querySelectorAll('.fl-head')) h.classList.toggle('hot', s.axis != null && +h.dataset.ax === s.axis);
      for (const row of r.querySelectorAll('.cb-row')) row.classList.toggle('hot', !!combos && combos.has(row.dataset.c));
      const gr = r.querySelector('.gr-table');
      if (gr) {
        gr.classList.toggle('has-hot', !!combos);
        for (const cell of gr.querySelectorAll('.gr-cell[data-cs]')) {
          cell.classList.toggle('hot', !!combos && cell.dataset.cs.split(' ').some(id => combos.has(id)));
        }
      }
      const px = r.querySelector('.px-svg');
      if (px) {
        const els = [...px.querySelectorAll('.px-link')];
        const lit = bridgeHot(els.map(l => ({ c: l.dataset.c, p: l.dataset.p })), s);
        px.classList.toggle('has-hot', !!(combos || s.ptx));
        els.forEach((l, i) => l.classList.toggle('hot', lit.links.has(i)));
        for (const n of px.querySelectorAll('.px-node')) {
          n.classList.toggle('hot', n.dataset.c ? lit.heads.has(n.dataset.c) : lit.ptx.has(n.dataset.p));
        }
      }
      const en = r.querySelector('.en-rows');
      if (en) {
        const fields = this.hotFields(s);
        en.classList.toggle('has-hot', !!fields);
        for (const b of en.querySelectorAll('.en-bit')) b.classList.toggle('hot', !!fields && b.dataset.f !== undefined && fields.has(+b.dataset.f));
      }
      for (const t of r.querySelectorAll('.at-tok')) {
        t.classList.toggle('hot', !!((s.axis != null && +t.dataset.ax === s.axis) || (s.slot && t.dataset.slot === s.slot)));
      }
      for (const df of r.querySelectorAll('.df-svg')) {
        let any = false;
        for (const t of df.querySelectorAll('.df-op')) {
          const on = !!s.slot && t.dataset.slot === s.slot;
          t.classList.toggle('hot', on);
          any = any || on;
        }
        df.classList.toggle('has-hot', any);
      }
      for (const t of r.querySelectorAll('.om-op')) t.classList.toggle('hot', !!s.slot && t.dataset.slot === s.slot);
    });
  }
  hotFields(s) {
    if (!this.encFields) return null;
    const out = new Set();
    this.encFields.forEach((f, i) => {
      if (s.axis != null && f.role === 'modifier' && (f.axes || []).includes('x' + s.axis)) out.add(i);
      if (s.axes && f.role === 'modifier' && (f.axes || []).some(a => s.axes.has(a))) out.add(i);
      if (s.slot && (f.role === 'operand' || f.role === 'opmod' || f.role === 'reuse') && this.opLabelOf(f.op) === s.slot) out.add(i);
      if (s.field === i || (s.fields && s.fields.has(i))) out.add(i);
    });
    return out.size ? out : null;
  }
  opLabelOf(i) {
    const o = this.form && this.form.operands.find(x => x.i === i);
    return o ? o.label : null;
  }
  comboAxes(c) {
    return new Set(c.vals.map((t, j) => (t ? 'x' + j : null)).filter(Boolean));
  }
  renderOp() {
    const d = this.doc;
    this.resetTransient();
    this.cards = {};
    const r = this.root;
    r.replaceChildren();
    this.derive();
    if (this.readLine && this.readLine.ops.has(this.op)) this.readLine.shown = true;
    r.append(this.buildRead(), this.buildHead(), this.buildSentence());
    if (this.opts.embed) { this.renderOpEmbed(r); return; }
    const left = el('div', { class: 'at-col' }, this.buildFlowCard(),
      this.card('operands', 'Operands', 'every form, one grid'), this.card('encoding', 'Encoding', '128 bits'));
    const right = el('div', { class: 'at-col' }, this.card('ptx', 'PTX bridge', 'what compiles to it'),
      this.card('dataflow', 'Registers', 'what it reads and writes'), this.card('examples', 'Example lines', 'PTX and SASS'),
      this.buildEvidence());
    r.append(el('div', { class: 'at-grid' }, left, right));
    this.update();
  }
  // The embed's page (KernelScope's narrow atlas pane): the sentence, then every card in one column under
  // a sticky section bar. No provenance card: the viewer's own page keeps it.
  renderOpEmbed(r) {
    const sub = { flow: null, dataflow: 'what it reads and writes', encoding: '128 bits', operands: 'every form, one grid',
      ptx: 'what compiles to it', examples: 'PTX and SASS' };
    const col = el('div', { class: 'at-col' },
      EMBED_CARDS.map(([k, title]) => (k === 'flow' ? this.buildFlowCard() : this.card(k, title, sub[k]))));
    r.prepend(this.buildSecBar());
    r.append(el('div', { class: 'at-grid single' }, col));
    this.update();
    this.fitSecBar();
    this.paintSecBar();
  }
  // A chip only scrolls (no move of the reader's); a folded card opens when its chip is pressed. Every
  // instruction leads the bar: the way out of the page, not a section.
  buildSecBar() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const chip = (k, label, title) => el('button', { type: 'button', class: 'at-sec', dataset: { sec: k }, title,
      onclick: () => this.goSection(k) }, label);
    this.secBar = el('nav', { class: 'at-secbar', 'aria-label': 'sections of this page' },
      this.everyButton(),
      chip('top', 'Top', 'the line and its sentence'),
      EMBED_CARDS.map(([k, title, label]) => chip(k, label, `jump to ${title}`)));
    return this.secBar;
  }
  // One row where it can (a second row in KernelScope's 420 px pane is vertical space lost): what leads it
  // shows its icon alone when the row lacks room. Measured, since fonts differ from host to host.
  fitSecBar() {
    const bar = this.secBar;
    if (!bar || !bar.isConnected || !bar.offsetWidth) return;
    bar.classList.remove('tight', 'tighter');
    const kids = [...bar.children].filter(k => !k.hidden && k.offsetWidth);
    const wraps = () => kids.length > 1 && kids[kids.length - 1].offsetTop > kids[0].offsetTop + 2;
    if (wraps()) bar.classList.add('tight');
    if (wraps()) bar.classList.add('tighter');
  }
  // A pixel's slack.
  atEnd() {
    return Math.ceil(scrollY + innerHeight) >= document.documentElement.scrollHeight - 1;
  }
  goSection(k) {
    const lifecycle = this.lifecycle;
    const card = this.cards && this.cards[k];
    if (k !== 'top' && !card) return;
    if (card && this.folded.has(k)) this.setFold(k, false);
    const smooth = !(typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches);
    const before = scrollY;
    // Just under the bar, whatever its height (it wraps in a narrow pane).
    const top = card ? scrollY + card.el.getBoundingClientRect().top - this.secBar.getBoundingClientRect().bottom - 6 : 0;
    scrollTo({ top: Math.max(0, top), behavior: smooth ? 'smooth' : 'auto' });
    // The pressed chip stays lit through its scroll (the last cards may never reach the top).
    this.secHold = k;
    this.paintSecBar(k);
    lifecycle.cancelTimeout(this.secHoldTimer);
    this.secHoldTimer = lifecycle.timeout(() => { if (scrollY === before) this.secHold = null; }, 120);
  }
  paintSecBar(lit) {
    const bar = this.secBar;
    if (!bar || !bar.isConnected || !this.cards || (lit === undefined && !bar.offsetWidth)) return;
    if (lit === undefined) {
      const foot = bar.getBoundingClientRect().bottom;
      const i = sectionAt(EMBED_CARDS.map(([k]) => (this.cards[k] ? this.cards[k].el.getBoundingClientRect().top : null)), foot + 12,
        scrollY > 0 && this.atEnd());
      lit = i < 0 ? 'top' : EMBED_CARDS[i][0];
    }
    for (const b of bar.querySelectorAll('.at-sec')) {
      b.classList.toggle('on', b.dataset.sec === lit);
      b.classList.toggle('folded', this.folded.has(b.dataset.sec));
    }
  }
  // Remembered; unfolding draws the card at its width again.
  setFold(key, folded) {
    const card = this.cards && this.cards[key];
    if (!card || !card.foldBtn || this.isFull(key)) return;
    if (folded) this.folded.add(key); else this.folded.delete(key);
    store(EMBED_FOLD_KEY, JSON.stringify(EMBED_CARDS.map(([k]) => k).filter(k => this.folded.has(k))));
    this.paintFold(card, folded);
    if (!folded) this.renderCard(key);
    this.paintSecBar();
  }
  paintFold(card, folded) {
    card.el.classList.toggle('folded', folded);
    card.body.hidden = folded;
    card.foldBtn.setAttribute('aria-expanded', String(!folded));
    card.foldBtn.title = folded ? `show ${card.title}` : `fold ${card.title} away`;
  }
  relayout() {
    // A frame hidden while it rendered (KernelScope's pane until it shows) measured every card at 0.
    this.fitSecBar();
    if (!this.secHold) this.paintSecBar();
    this.fitHead();
    if (!this.op || !this.doc || !this.cards) return;
    const on = k => this.cards[k] && !this.folded.has(k);
    this.keepScroll(() => {
      if (!this.folded.has('flow')) this.renderFlowCard();
      if (on('ptx')) this.renderPtx();
      if (on('dataflow')) this.renderDataflow();
    });
  }
  card(key, title, sub, tools) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const body = el('div', { class: 'body' });
    const subEl = el('span', { class: 'at-sub' }, sub);
    const fsBtn = el('button', { class: 'at-btn at-fs-btn', onclick: () => (this.isFull(key) ? this.closeFullscreen() : this.openFullscreen(key)) });
    const foldBtn = this.opts.embed ? el('button', { type: 'button', class: 'at-card-t', 'aria-controls': `at-body-${key}` },
      el('span', { class: 'car', 'aria-hidden': 'true' }), title) : null;
    const head = el('div', { class: 'at-card-h' }, el('h3', null, foldBtn || title), subEl, tools ? el('div', { class: 'tools' }, tools) : null, fsBtn);
    const c = el('section', { class: 'at-card', dataset: { card: key } }, head, body);
    this.cards[key] = { el: c, body, sub: subEl, title, fsBtn, foldBtn };
    this.fsButtonState(this.cards[key], false);
    if (foldBtn) {
      body.id = `at-body-${key}`;
      lifecycle.listen(head, 'click', e => {
        const hit = e.target.closest && e.target.closest('button, a, input, select, label, .at-ortho, .tools');
        if ((hit && hit !== foldBtn) || this.isFull(key)) return;
        this.moved();
        this.setFold(key, !this.folded.has(key));
      });
      this.paintFold(this.cards[key], this.folded.has(key));
    }
    return c;
  }
  renderCard(key) {
    const draw = { flow: () => { this.renderFilters(); this.renderFlowCard(); }, ptx: () => this.renderPtx(),
      operands: () => this.renderOperands(), dataflow: () => this.renderDataflow(),
      encoding: () => this.renderEncoding(), examples: () => this.renderExamples() }[key];
    if (draw && this.cards[key]) draw();
  }
  // Full screen: the card moves into an overlay inside the root (so hover links keep working), re-renders at
  // the overlay's size and moves back on close. Never in the hash; any whole-page render ends it.
  isFull(key) {
    return !!this.fs && this.fs.key === key;
  }
  fsButtonState(card, on) {
    const b = card.fsBtn;
    b.textContent = on ? '✕' : '⤢';
    b.title = on ? 'back to the page (Esc)' : 'full screen';
    b.setAttribute('aria-label', on ? `close the full-screen ${card.title}` : `${card.title} full screen`);
    // The embed's fold does nothing over the whole viewport: out of the tab order, and said so.
    if (card.foldBtn) { card.foldBtn.tabIndex = on ? -1 : 0; card.foldBtn.setAttribute('aria-disabled', String(on)); }
  }
  openFullscreen(key) {
    const lifecycle = this.lifecycle;
    const card = this.cards[key];
    if (!card || this.isFull(key)) return;
    this.moved();
    this.closeFullscreen();
    this.closePop();
    this.hotLatch.now();
    this.tipLatch.now();
    const back = document.activeElement;
    const ph = el('div', { class: 'at-fs-ph', style: { height: card.el.offsetHeight + 'px' } });
    card.el.replaceWith(ph);
    const overlay = el('div', { class: 'at-fs', role: 'dialog', 'aria-modal': 'true', 'aria-label': `${card.title}, full screen`, tabindex: '-1' });
    lifecycle.listen(overlay, 'keydown', e => this.fsKey(e));
    let down = false;
    lifecycle.listen(overlay, 'mousedown', e => { down = e.target === overlay; });
    lifecycle.listen(overlay, 'mouseup', e => { if (e.target !== overlay) down = false; });
    lifecycle.listen(overlay, 'click', e => {
      if (down && e.target === overlay) this.closeFullscreen();
      else queueMicrotask(this.lifecycle.guard(() => this.fsRefocus()));
    });
    overlay.append(card.el);
    this.root.append(overlay);
    this.fs = { key, ph, overlay, back, w: 0, h: 0, locked: lockScroll(this.host) };
    card.el.classList.add('full');
    this.fsButtonState(card, true);
    this.renderCard(key);
    this.ro.observe(overlay);
    card.fsBtn.focus({ preventScroll: true });
  }
  // `reader`: the reader closed it, a move; the resize observer's close (the host hid the atlas) is none.
  closeFullscreen(reader = true) {
    const fs = this.fs;
    if (!fs) return;
    if (reader) this.moved();
    const card = this.cards[fs.key];
    const home = card && card.el.parentNode === fs.overlay && fs.ph.isConnected;
    if (home) fs.ph.replaceWith(card.el);
    this.endFullscreen();
    if (!home) return;
    this.renderCard(fs.key);
    (fs.back && fs.back.isConnected ? fs.back : card.fsBtn).focus({ preventScroll: true });
  }
  // A whole-page render replaces the card anyway.
  endFullscreen() {
    const fs = this.fs;
    if (!fs) return;
    this.fs = null;
    this.hotLatch.now();
    this.tipLatch.now();
    this.ro.unobserve(fs.overlay);
    fs.overlay.remove();
    fs.ph.remove();
    for (const [e, v] of fs.locked) e.style.overflow = v;
    const card = this.cards && this.cards[fs.key];
    if (card) {
      card.el.classList.remove('full');
      this.fsButtonState(card, false);
    }
  }
  // Tab stays in the overlay; the page behind (and a host's shortcuts) never sees these keys.
  fsKey(e) {
    if (e.key === 'Tab') {
      const f = [...this.fs.overlay.querySelectorAll('button, [href], input, select, textarea, summary, [tabindex]:not([tabindex="-1"])')]
        .filter(x => !x.disabled && x.getClientRects().length);
      const i = f.indexOf(document.activeElement);
      if (f.length && e.shiftKey && i <= 0) { e.preventDefault(); f[f.length - 1].focus(); }
      else if (f.length && !e.shiftKey && (i < 0 || i === f.length - 1)) { e.preventDefault(); f[0].focus(); }
    } else {
      this.onKey(e);
      this.fsRefocus();
    }
    e.stopPropagation();
  }
  // A redraw can remove the focused control: focus goes back to the overlay so keys keep reaching it.
  fsRefocus() {
    if (this.fs && !this.fs.overlay.contains(document.activeElement)) this.fs.overlay.focus({ preventScroll: true });
  }
  keepScroll(fn) {
    const b = this.fs && this.cards[this.fs.key] ? this.cards[this.fs.key].body : null;
    const top = b ? b.scrollTop : 0;
    fn();
    if (b) { b.scrollTop = top; this.fsRefocus(); }
  }
  // In a full-screen card the content above the clicked mark can change height.
  keepAnchor(mark, sel, fn) {
    const b = this.fs && this.cards[this.fs.key] ? this.cards[this.fs.key].body : null;
    const y0 = mark.getBoundingClientRect().top;
    fn();
    const again = b && b.querySelector(sel);
    if (again) b.scrollTop += (again.getBoundingClientRect().top - y0) / uiZoom();
  }
  // compact (the embed's one-line header) shows the pipe alone. Hover a number for its provenance.
  timingStats(compact) {
    this.timingEl = el('span', { class: 'at-timing' }, this.timingBits(compact));
    this.timingCompact = compact;
    return [this.timingEl];
  }
  // The head's timing where it differs from the opcode's (IMAD.WIDE).
  timingOf() {
    const d = this.doc, h = this.cur && this.cur.head;
    return (h && d.timing_heads && d.timing_heads[h]) || d.timing;
  }
  renderTiming() {
    if (this.timingEl && this.doc) this.timingEl.replaceChildren(...this.timingBits(this.timingCompact));
  }
  timingBits(compact) {
    const d = this.doc, t = this.timingOf();
    let parts;
    if (t && t.error) {
      parts = pipeParts(d.pipe, d.arch) || { pipe: [], lat: [], tags: [] };
      parts.lat = [{ text: 'timing unavailable', tip: `the timing law could not be read: ${t.error}`, est: true }];
    } else parts = t ? timingParts(t, d.arch) : pipeParts(d.pipe, d.arch);
    declaredNote(parts, t || { form: d.mnemonic }, this.cur);
    if (!parts) return [];
    // Compact: the words saying the pipe is not a measurement move into its hover; the dimming stays.
    const rateTags = parts.rateTags || [];
    if (compact && parts.tags.length && parts.pipe[0]) parts.pipe[0].tip = parts.tags.join('; ') + '\n\n' + parts.pipe[0].tip;
    if (compact && rateTags.length && parts.pipe[1]) parts.pipe[1].tip = rateTags.join('; ') + '\n\n' + parts.pipe[1].tip;
    // A 420 px pane fits both chips on one row; the hover keeps every word.
    const short = t => (compact ? t.replace(/ across domains$/, ' across') : t);
    const bit = x => el(x.bold ? 'b' : 'span', { class: (x.bold ? '' : 'faint') + (x.est ? ' at-est' : ''), title: x.tip }, short(x.text));
    const out = [];
    if (parts.pipe.length) {
      const [p0, ...rest] = parts.pipe;
      out.push(el('span', { class: 'at-stat pipe' }, bit(p0), compact ? null : 'pipe',
        !compact && parts.tags.length ? el('span', { class: 'faint at-est-tag' }, `(${parts.tags.join(', ')})`) : null,
        rest.map(x => [el('span', { class: 'faint' }, '·'), bit(x)]),
        !compact && rateTags.length ? el('span', { class: 'faint at-est-tag' }, rateTags.join(', ')) : null));
    }
    // Every part is a measurement (timingParts): none measured, no latency chip.
    const all = this.timingAllLink(t);
    if (parts.lat.length) {
      const latTags = parts.latTags || [];
      out.push(el('span', { class: 'at-stat lat' }, 'Latency:', parts.lat.map((x, i) => [i ? el('span', { class: 'faint' }, '·') : null,
        bit(i === 0 && !x.est ? Object.assign({}, x, { bold: !latTags.length }) : x)]),
        latTags.length ? el('span', { class: 'faint at-est-tag' }, latTags.join(', ')) : null, all));
    } else if (all && out.length) out[out.length - 1].append(all);
    else if (all) out.push(el('span', { class: 'at-stat lat' }, all));
    return out;
  }
  // On the host's Timing law page; only where the arch has a law. Framed (the embed), a new tab.
  timingAllLink(t) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const d = this.doc;
    if (!this.opts.timingHref || !t || t.error || !t.has_timing) return null;
    const href = this.opts.timingHref(d.arch, d.mnemonic);
    if (!href) return null;
    const tab = !!this.opts.embed;
    const title = `every value of the ${d.arch} timing law that names ${d.mnemonic}: timing values and units`
      + (tab ? ' (a new tab)' : '');
    return el('a', { class: 'at-timing-all', href, title, 'aria-label': title, target: tab ? '_blank' : null, rel: tab ? 'noopener' : null,
      onclick: e => {
        e.stopPropagation();
        if (!tab && e.button === 0 && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && this.opts.follow) {
          e.preventDefault(); this.moved(); this.opts.follow(href);
        }
      } }, 'all values');
  }
  // Counts the cards below say again (forms, combinations) are theirs, not here.
  buildHead() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const d = this.doc;
    const name = el('span', { class: 'at-name', title: d.summary || null }, d.title || '');
    const jump = el('div', { class: 'at-jump' },
      el('input', { list: 'at-jump-list', placeholder: 'Jump to…  /', spellcheck: 'false', autocomplete: 'off',
        'aria-label': 'Jump to a mnemonic, or read a whole SASS line',
        title: 'a mnemonic, or a whole SASS line (IMAD.U32.WIDE R2, R3, 0x10, R4): read to its closest form',
        onkeydown: e => { if (e.key === 'Enter') this.jumpTo(e.target.value); } }),
      el('datalist', { id: 'at-jump-list' }));
    this.jumpEl = jump;
    const embed = !!this.opts.embed;
    // Framed, the lab opens in a new tab; on the viewer's page it takes the current selection.
    const lab = embed ? (this.opts.classicHref ? el('a', { class: 'at-btn at-lab', target: '_blank', rel: 'noopener', 'aria-label': 'Encoding lab (a new tab)',
      title: 'the Encoding lab: the bit-level encoding editor, in a new tab',
      onclick: e => { e.currentTarget.href = this.opts.classicHref(this.arch, d.mnemonic, this.form && this.form.vk, this.pageWord()); } },
    el('span', { class: 'w' }, 'Encoding '), 'lab ↗') : null)
      : this.opts.openLab
        ? el('button', { class: 'at-btn at-lab', title: 'the bit-level encoding editor: the current form, with bits that print the current combination',
          onclick: e => {
            if (this.redrawPending) this.update();     // a commit under this click, or its redraw would end the hand-over
            const b = e.currentTarget, p = this.toLab(this.labSelection());
            if (p && p.finally) { b.classList.add('busy'); p.finally(lifecycle.guard(() => b.classList.remove('busy'))); }
          } }, '▤ Encoding lab')
        : this.opts.classicHref ? el('a', { class: 'at-btn at-lab', target: '_self', title: 'the bit-level encoding editor for the current form',
          onclick: e => { this.moved(); e.currentTarget.href = this.opts.classicHref(this.arch, d.mnemonic, this.form && this.form.vk, this.pageWord()); } },
        'Encoding lab ↗') : null;
    // Jump to… and the lab end the timing's line; fitStats keeps them there when it wraps.
    this.actsEl = el('div', { class: 'at-actions' }, jump, lab);
    this.statsEl = el('div', { class: 'at-stats' }, this.timingStats(embed), this.actsEl);
    if (embed) {
      // No SM strip in the embed; Every instruction leads its section bar.
      if (d.formula) name.title = [d.formula, d.summary].filter(Boolean).join('\n');
      return el('div', { class: 'at-head compact' },
        el('div', { class: 'at-title' }, el('span', { class: 'at-mnem' }, d.mnemonic), name), this.statsEl);
    }
    this.smStrip = el('div', { class: 'at-sms' });
    // Every instruction at the top left, as it leads the embed's section bar.
    this.titleEl = el('div', { class: 'at-title' }, this.everyButton(),
      el('span', { class: 'at-mnem' }, d.mnemonic), name,
      d.formula ? el('span', { class: 'at-f' }, d.formula) : null);
    return el('div', { class: 'at-head op' }, this.titleEl, this.smStrip, this.statsEl);
  }
  // Where the timing and the ways out do not fit one line, the ways out stay on the pipe's line and the
  // latency takes the next; the embed's narrow pane also closes them up. Measured, like the section bar.
  fitHead() {
    this.fitTitle();
    this.fitStats();
  }
  // Every instruction shows its icon alone when that keeps the title (the formula) a line shorter.
  fitTitle() {
    const t = this.titleEl;
    if (!t || !t.isConnected || !t.offsetWidth) return;
    t.classList.remove('tight');
    const h = t.offsetHeight;
    t.classList.add('tight');
    if (t.offsetHeight > h - 4) t.classList.remove('tight');
  }
  fitStats() {
    const s = this.statsEl, a = this.actsEl, box = this.jumpEl && this.jumpEl.querySelector('input');
    if (!s || !a || !s.isConnected || !s.offsetWidth) return;
    s.classList.remove('split', 'tight');
    if (box) box.style.width = '';
    const pipe = s.querySelector('.at-stat.pipe'), lat = s.querySelector('.at-stat.lat');
    const beside = () => a.offsetTop <= pipe.offsetTop + 2;
    if (!pipe || beside()) return;
    if (lat) { s.classList.add('split'); if (beside()) return; }
    if (this.opts.embed && box) {
      // "Jump to…" shows whole between 64 and 104 px.
      s.classList.add('tight');
      const lab = a.querySelector('.at-lab'), gap = parseFloat(getComputedStyle(s).columnGap) || 6;
      box.style.width = Math.max(64, Math.min(104, s.clientWidth - pipe.offsetWidth - (lab ? lab.offsetWidth + gap : 0) - gap - 1)) + 'px';
      if (beside()) return;
      box.style.width = '';
    }
    s.classList.remove('split', 'tight');
  }
  // Its words show where there is room; the name and hover keep them where only the icon does.
  everyButton() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    return el('button', { type: 'button', class: 'at-btn at-every', 'aria-label': 'Every instruction',
      title: 'every instruction of this SM (shortcut: m)', onclick: () => this.navigate({ arch: this.arch }) },
    el('span', { class: 'ic', 'aria-hidden': 'true' }, '▦'), el('span', { class: 'w' }, 'Every instruction'));
  }
  fillJump() {
    if (!this.jumpEl || !this.index) return;
    const dl = this.jumpEl.querySelector('datalist');
    if (dl.childElementCount) return;
    for (const o of this.index.ops) dl.append(el('option', { value: o.mnemonic }, o.title || ''));
  }
  // A mnemonic (or its start) opens it; anything else is read by the resolver and opens its closest form
  // with a banner. In an embed the read line is the host's: a typed line only moves the atlas.
  jumpTo(v) {
    if (!this.lifecycle.alive) return;
    const t = String(v || '').trim();
    if (!t) return null;
    if (/^[A-Za-z][A-Za-z0-9_]*$/.test(t)) {
      const q = t.toUpperCase();
      const ops = (this.index && this.index.ops) || [];
      const hit = ops.find(o => o.mnemonic === q) || ops.find(o => o.mnemonic.startsWith(q));
      if (hit) { this.navigate({ arch: this.arch, op: hit.mnemonic }); return null; }
    }
    return this.readTyped(t);
  }
  // Any move of the reader's while a typed line is read wins.
  readTyped(t) {
    const lifecycle = this.lifecycle;
    return (this.opts.embed ? this.exploreLine(t) : this.openLine(t, { typed: true })).catch(lifecycle.guard(() => { /* the banner says why */ }));
  }
  // In an embed: an exploration, never the host's line. On the host line's own mnemonic the typed head
  // opens with the host line's form and operand picks, so the sentence, copy and `state.line` keep the
  // host's operands and only the opcode's modifiers move; Reset goes back to the host's reading. Anything
  // newer (a host line, a newer jump, any move) wins over a jump still being read.
  async exploreLine(text) {
    const lifecycle = this.lifecycle;
    const mine = ++this.jumpSeq, rl = this.readLine, read = this.readSeq, nav = this.navSeq;
    const stale = () => mine !== this.jumpSeq || this.readLine !== rl || this.readSeq !== read || this.navSeq !== nav;
    const context = INLINE_HINT.test(text) ? 'inline' : 'listing';
    let r;
    try {
      r = await this.resolveLine(text, { arch: this.arch || (rl && rl.r.arch), context });
    if (!lifecycle.alive) return;
    } catch (e) {
    if (!lifecycle.alive) return;
      if (!stale()) this.showReadError(text, e.message);
      throw e;
    }
    if (stale()) return r;
    // A line that reads as nothing says so where it was typed; the atlas stays.
    if (!r.target) { this.showReadError(text, TIER_TIP.none); return r; }
    const p = parseRoute(r.route);
    if (!p.arch) return r;
    const own = rl ? parseRoute(rl.r.route) : null;
    const keep = !!(own && p.op && own.arch === p.arch && own.op === p.op);
    this.navigate({ arch: p.arch, op: p.op, pins: p.pins, ops: keep ? own.ops : p.ops,
      form: keep ? own.form : p.form, ptx: p.ptx, head: p.head, hyp: p.hyp });
    return r;
  }
  renderHeadDyn() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const d = this.doc;
    this.renderTiming();
    const s = this.smStrip;
    if (!s) { this.fitHead(); return; }
    s.replaceChildren();
    const maxRows = Math.max(1, ...d.archs.map(a => a.rows || 0));
    const cur = this.cur;
    for (const a of d.archs) {
      const has = cur && !cur.decl ? (cur.archs || []).includes(a.arch) : null;
      const cls = ['at-sm', a.arch === d.arch ? 'cur' : '', a.present ? 'present' : a.present === false ? 'absent' : '',
        a.present && cur && !cur.decl ? (has ? 'has' : 'hasnot') : ''].join(' ');
      const title = a.present == null ? `${a.arch}: no attestation available`
        : !a.present ? `${a.arch}: no ${d.mnemonic}`
          : `${a.arch} · ${a.variants} forms · ${fmtFull(a.rows)} historical observations · ${a.combos} combinations`
            + (cur && !cur.decl ? `\n${cur.head} ${has ? 'printed' : 'never printed'} on ${a.arch}` : '');
      s.append(el('button', { class: cls, title, onclick: () => { if (a.present && a.arch !== d.arch) this.navigate({ arch: a.arch, op: d.mnemonic }); } },
        a.arch.replace(/^sm_/, ''),
        el('span', { class: 'bar' }, el('i', { style: { width: `${a.rows ? Math.max(6, 100 * Math.sqrt(a.rows / maxRows)) : 0}%` } })),
        el('span', { class: 'dot' })));
    }
    this.fitHead();
  }
  buildSentence() {
    this.sentEl = el('section', { class: 'at-sentence' });
    return this.sentEl;
  }
  renderSentence() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const d = this.doc, c = this.cur, f = this.form;
    const s = this.sentEl;
    s.replaceChildren();
    const pinnedN = this.pins.size + this.opPins.size;
    // One row above the line: printed or not (and how often), the form, the exact PTX lowerings and the copy
    // toggle. What picked this combination is the pill's hover; only a draft or no match says it in words.
    const why = c ? (c.draft ? 'compose' : this.sel ? 'selected combination' : pinnedN ? 'most common match' : 'most common combination') : 'no match';
    // "Show Inline SASS" leads the row, the pills' size; it shows the panel, whose own button copies (a chip named
    // "Copy as inline SASS" copied nothing).
    const copyTg = c && inlineCopy() ? el('button', { type: 'button', class: 'at-chip btn at-copy-tg' + (this.copyOpen ? ' on' : ''), 'aria-expanded': String(this.copyOpen),
      title: this.opts?.referenceOnly ? 'show a CUDA Explorer __sass__ example to copy as a line or block'
        : 'show this instruction as a CUDA Explorer __sass__ line or block, and its raw bits as a .word row, with a Copy button',
      onclick: () => this.setCopyOpen(!this.copyOpen) }, 'Show Inline SASS') : null;
    const kicker = el('div', { class: 'kicker' }, copyTg,
      !c || c.draft ? el('span', { class: 'kw' }, why) : null,
      c ? (c.decl ? el('span', { class: 'at-pill decl', title: why + ': ' + (c.twinOf
          ? `the forms in view declare this combination but never printed it; other forms did (${fmtFull(this.comboById[c.twinOf].rows)} rows)`
          : 'the schema declares this combination but the historical sample contains no observations') }, 'hypothesis')
        : el('span', { class: 'at-pill seen', title: `For this ${why}, nvdisasm printed the selected head in ${fmtPct(c.eff, d.rows)} of the historical ${d.mnemonic} observations. Corpus Search counts matches in a separate collection.` },
          `historical · ${rowsText(c.eff)}`)) : null,
      f ? el('span', { class: 'at-pill', title: f.vk }, `form ${f.opcode_hex || f.vk}`) : null);
    s.append(kicker);
    if (!c) {
      s.append(el('div', { class: 'at-explain' }, 'Nothing matches these choices. ',
        el('button', { type: 'button', class: 'at-btn', title: 'drop your choices (Esc)', onclick: () => this.clearAll() }, '↺ Reset')));
      return;
    }
    const line = el('div', { class: 'at-line' });
    // A read line's guard and operands stand slot by slot; the reader's own stand over both.
    const comp = this.composed();
    const guardNow = this.shownGuard(), guardEd = this.guardEdit != null;
    // No guard is a guard field holding PT (UPT for a uniform instruction): it always runs, and nvdisasm prints none.
    const gz = `@${f && f.guard === 'UP' ? 'UP' : 'P'}T`;
    const gt = guardNow ? this.tok('guard host' + (guardEd ? ' edited' : ''), guardNow, 'guard',
      { guard: true, title: `guard: runs only where ${guardNow.replace(/^@/, '')} holds${guardEd ? ' · yours' : ''} — click to edit` })
      : this.tok('guard' + (guardEd ? ' edited' : ''), gz, 'guard', { guard: true, title: (guardEd ? 'no guard: you removed the line\'s · ' : '')
        + `no guard: its field holds ${gz.slice(1)}, so the instruction always runs, and nvdisasm prints no ${gz} — click to set one` });
    line.append(gt);
    line.append(el('span', { class: 'at-tok sp' }));
    line.append(this.tok('mn', d.mnemonic, ''));
    // In print order; an empty axis with live alternatives shows a ghost.
    d.axes.forEach((ax, j) => {
      const t = c.vals[j];
      const alts = this.axisAlternatives(j);
      if (t) {
        const info = d.tokens[t] || {};
        const e = this.tok('mod', '.' + t, ax.label, { ax: j, title: `${ax.label}: .${t}${info.text ? ' — ' + info.text : ''} — click for the choices` });
        e.style.setProperty('--ax', ax.color);
        if (this.pins.has(j)) e.classList.add('pinned');
        s.dataset.x = '';
        line.append(e);
      } else if (alts > 1 && (this.hyp || this.seenVar[j])) {
        // An embed keeps each empty axis to a "+" so a head with many (LDG's eight) does not push the operands down.
        const e = this.tok('ghost', this.opts.embed ? '+' : ax.label.toLowerCase(), '', { ax: j, title: `${ax.label}: not printed here — click for the choices` });
        if (this.opts.embed) e.setAttribute('aria-label', `${ax.label}: not printed here`);
        e.style.setProperty('--ax', ax.color);
        line.append(e);
      }
    });
    line.append(el('span', { class: 'at-tok sp' }));
    const rw = this.rwFor(c, f);
    const ops = f ? f.operands.filter(o => !o.never) : [];
    const namer = regNamer(), toks = this.headToks();
    this.shownTexts = {};
    this.shownRegs = {};
    ops.forEach((o, i) => {
      const regs = this.omRegs(o, (rw && rw.ops && rw.ops[f.operands.indexOf(o)]) || o.regs || []);
      const dir = o.kind === 'P' || o.kind === 'UP' ? 'p' : (o.dir === 'w' || o.dir === 'rw') ? 'w' : 'r';
      // Named even when edited, so the others keep their names.
      const own = namer(this.omText(o), regs);
      const ed = comp ? null : this.editText(o);
      // A type change that carried no value handed the slot back: a placeholder, not their value.
      const mine = this.edits.has(o.label) && this.edits.get(o.label) !== placeholderToken(o.label) && (comp ? true : ed != null);
      const hx = comp ? comp.bySlot.get(o.label) : null;
      // An operand of the reader's the line leaves out shows struck through, never the form's own text.
      const gone = comp && !hx ? comp.dropped.find(d => d.slot === o.label) : null;
      // A left-out optional operand shows what its field holds (PT, !PT), or ? where the schema does not say.
      const hid = (comp ? !hx && !gone : ed == null) ? hiddenOf(o, toks) : null;
      const htext = hid ? (hid.value != null ? hid.value : '?') : null;
      this.shownTexts[o.label] = ed != null ? ed : hid ? htext : own;
      this.shownRegs[o.label] = regs;
      const text = hx ? hx.text : gone ? gone.text : ed != null ? ed : hid ? htext : own;
      const fill = hx && hx.from !== 'host' ? (comp.filled.find(x => x.slot === o.label) || {}).why : null;
      const waits = !comp && this.edits.has(o.label) && ed == null;
      const holds = !hid ? '' : hid.value == null
        ? (hid.by === 'value' && hid.code != null ? `its field holds ${hid.code}, a code the schema does not name` : 'what its field holds is not known here')
        : hid.by === 'value' ? `so its field holds ${hid.value}`
        : hid.by === 'modifier' ? `the assembler writes ${hid.value} there, and nvdisasm prints the line the same whatever it holds`
        : `the assembler writes ${hid.value} there`;
      const title = `${o.label}: ${o.kind_label}${hid ? ` · not printed (${hid.why}): ${holds}` : o.cond ? ' (optional: printed only when used)' : ''}` +
        (gone ? ` · yours, left out: ${gone.why}` : mine && (!hx || hx.from === 'host') ? ' · yours' : hx ? (hx.from === 'host' ? ((comp.filled.find(x => x.slot === o.label && x.moved) || {}).moved ? ` · as written, moved: ${comp.filled.find(x => x.slot === o.label && x.moved).why}` : ' · as written') : ` · filled in: ${fill}`) : comp ? ' · not in the line' : '') +
        (waits ? ` · your ${this.edits.get(o.label)} waits: it does not fit this form` : '') +
        ` — click to edit; click ${o.label} below for the kinds this slot takes`;
      const e = this.tok('opnd ' + dir + (o.cond && !mine || (comp && !hx) ? ' cond' : '') + (hid ? ' hid' : '') + (hx ? ' host ' + hx.from : '') + (gone ? ' dropped' : '') + (mine ? ' edited' : ''),
        text, o.label, { slot: o.label, title });
      const n = regCount(regs);
      const cells = el('span', { class: 'cells' + (n ? '' : ' none'), title: n ? `${n} × 32-bit register${n === 1 ? '' : 's'}` : null });
      for (let k = 0; k < Math.max(1, n); k++) cells.append(el('i'));
      e.append(cells);
      if (this.opPins.has(o.label)) e.classList.add('pinned');
      line.append(e);
      if (i < ops.length - 1) line.append(this.tok('comma', ',', ''));
    });
    // Struck-through operands with no slot in this form go last.
    for (const d of comp ? comp.dropped.filter(x => !x.slot || !ops.some(o => o.label === x.slot)) : []) {
      if (line.querySelector('.at-tok.opnd')) line.append(this.tok('comma', ',', ''));
      line.append(this.tok('opnd dropped', d.text, d.slot || '', { title: `yours, left out: ${d.why}` }));
    }
    s.append(line);
    const om = this.renderOpMods(ops, rw);
    if (om) s.append(om);
    // The PTX that becomes it, or the hypothesis's question.
    const chips = kicker;
    if (!c.decl) {
      const ex1 = (c.ptx && c.ptx.oracle || []).slice(0, 3);
      for (const x of ex1) {
        chips.append(el('span', { class: 'at-chip ptx exact', title: `ptxas lowers “${x.text}” to ${x.n_sass} SASS instruction${x.n_sass === 1 ? '' : 's'}, including ${x.sass}`,
          onclick: () => this.pinPtx(x.ptx, 'exact') }, x.ptx, this.crossLink({ ptx: x.ptx })));
      }
      if (!ex1.length && c.ptx && c.ptx.corpus && c.ptx.corpus[0]) {
        const x = c.ptx.corpus[0];
        chips.append(el('span', { class: 'at-chip ptx', title: `shares source lines with ${x.ptx} (${fmtPct(x.share, 1)} of this head's rows) — co-attribution, not a lowering` }, '~ ' + x.ptx, this.crossLink({ ptx: x.ptx })));
      }
    } else if (!this.opts?.referenceOnly) chips.append(this.verifyButton('chip'));
    s.append(el('div', { class: 'at-verify-slot' }));
    this.paintAsk();
    this.copyEl = this.buildCopyBar();
    if (this.copyEl) s.append(this.copyEl);
    // An operand's name under it lists the kinds its slot takes.
    lifecycle.listen(line, 'click', e => {
      const t = e.target.closest('.at-tok');
      if (!t || e.target.closest('.at-ed, .at-edit-hint')) return;
      if (t.dataset.ax !== undefined) this.axisPopover(t, +t.dataset.ax);
      else if (t.dataset.slot && e.target.closest('.lb')) this.slotPopover(t, t.dataset.slot);
      else if (t.dataset.slot || t.dataset.guard) this.startEdit(t);
    });
    lifecycle.listen(line, 'keydown', e => {
      const t = e.target.closest('.at-tok');
      if (!t || e.target.closest('.at-ed') || (e.key !== 'Enter' && e.key !== 'F2')) return;
      if (t.dataset.slot || t.dataset.guard) { e.preventDefault(); this.startEdit(t); }
      else if (t.dataset.ax !== undefined && e.key === 'Enter') { e.preventDefault(); this.axisPopover(t, +t.dataset.ax); }
    });
    lifecycle.listen(line, 'mouseover', e => {
      const t = e.target.closest('.at-tok');
      if (!t) return;
      if (t.dataset.ax !== undefined) {
        const j = +t.dataset.ax;
        this.hot({ axis: j, combos: new Set(this.act.filter(x => x.vals[j] === c.vals[j]).map(x => x.id)) });
      } else if (t.dataset.slot) this.hot({ slot: t.dataset.slot });
    });
    lifecycle.listen(line, 'mouseleave', () => this.hot(null));
  }
  // Folded until Show Inline SASS opens it (for the page's life, not stored): the head and operands as a
  // KernelScope __sass__ line or block (inline_copy.js), and the Encoding card's word as a `.word` row
  // (INLINE_SASS_RAW.md). A read line's operands are copied as written.
  setCopyOpen(on) {
    on = !!on;
    if (on === !!this.copyOpen) return;
    this.moved();
    this.copyOpen = on;
    const tg = this.sentEl && this.sentEl.querySelector('.at-copy-tg');
    if (tg) {
      tg.classList.toggle('on', on);
      tg.setAttribute('aria-expanded', String(on));
    }
    if (this.copyEl) this.copyEl.remove();
    this.copyEl = this.copyWordEl = null;
    if (on && this.sentEl && this.op && this.doc) {
      this.copyEl = this.buildCopyBar();
      if (this.copyEl) this.sentEl.append(this.copyEl);
    }
  }
  buildCopyBar() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    this.copyWordEl = null;
    if (!this.copyOpen) return null;
    const res = this.copyNow();
    if (!res) return null;
    const seg = (opts, cur, set, label) => el('div', { class: 'at-seg sm', role: 'group', 'aria-label': label },
      opts.map(([k, lab]) => el('button', { class: cur === k ? 'on' : '', 'aria-pressed': String(cur === k), onclick: () => set(k) }, lab)));
    const pre = el('pre', { class: 'cb-text' + (res.ok ? '' : res.pending ? ' pending' : ' refused'), tabindex: '0',
      'aria-label': res.ok ? 'inline SASS to copy' : res.pending ? 'reading the row' : 'why this cannot be copied' }, res.ok ? res.text : res.refused);
    lifecycle.listen(pre, 'focus', () => selectText(pre));
    // An operand set at this click's press is in the line (the bar is drawn after).
    const btn = el('button', { class: 'at-btn cb-copy', disabled: !res.ok,
      onclick: e => { const now = this.copyNow(); if (now && now.ok) this.copyText(now.text, e.currentTarget, pre); else this.copyFlash(e.currentTarget, 'nothing to copy'); } }, '❐ Copy');
    const notes = res.ok ? res.notes.slice() : [];
    const comp = this.composed();
    // "Ps = !PT (printed only with .X)"
    const toks = this.headToks();
    const left = ((this.form && this.form.operands) || [])
      .filter(o => !o.never && o.cond && !(comp ? comp.bySlot.has(o.label) : this.editText(o) != null))
      .map(o => { const h = hiddenOf(o, toks); return `${o.label}${h && h.value != null ? ' = ' + h.value : ''} (${h ? h.why : 'printed only when used'})`; });
    if (res.ok && left.length) notes.push(`not printed: ${left.join(', ')}`);
    if (this.opts?.referenceOnly) {
      notes.push('This example is unchecked. Build it in CUDA Explorer to verify the encoding.');
    } else {
      this.copyWordEl = el('div', { class: 'cb-body cb-word' });
      this.paintCopyWord();
    }
    return el('div', { class: 'at-copy' },
      el('div', { class: 'cb-h' },
        el('span', { class: 'cb-k' }, 'Copy as inline SASS'),
        el('span', { class: 'cb-sp' }),
        el('span', { class: 'cb-l' }, 'regs'), seg(REG_MODES, this.regsMode, k => this.setRegs(k), 'registers as'),
        seg(COPY_STYLES, this.copyStyle, k => this.setCopyStyle(k), 'copy a line or a block')),
      el('div', { class: 'cb-body' }, pre, btn),
      this.copyWordEl,
      notes.length ? el('ul', { class: 'cb-notes' }, notes.map(n => el('li', null, n))) : null);
  }
}
