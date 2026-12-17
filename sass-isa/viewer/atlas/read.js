import '../elapsed.js';
// Atlas methods (atlas.js mixes them in): the read banner, the host's acts, operand-modifier chips and popovers.
import { el, fmtFull, fmtN, regCells, widthWords } from './base.js';
import { omCandidates, omClashes, omDetectAll, omNamesOf, omNeeds, omResolveEncodings, omValueClash,
  omWrites, spellOperand } from './modsolve.js';
import { axisOrtho, coincident, productOf } from './graph.js';
import { TIER_TEXT, TIER_TIP, rowsText, sameLine } from './route.js';
import { makeEl } from './fields.js';

export class AtlasRead {
  // "read IMAD.U32.WIDE … as IMAD.WIDE.U32 · reordered", what differs and what was read through; or why it could not be read.
  buildRead() {
    this.readEl = el('div', { class: 'at-read-slot' });
    this.renderRead();
    return this.readEl;
  }
  renderRead() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const box = this.readEl;
    if (!box) return;
    box.replaceChildren();
    box.hidden = false;
    this.readRow = null;
    const x = this.opts.embed ? null : el('button', { class: 'at-btn at-read-x', 'aria-label': 'dismiss', onclick: () => this.clearRead() }, '✕');
    if (this.readError) {
      box.append(el('div', { class: 'at-read err', role: 'status' }, el('div', { class: 'rl' },
        el('span', { class: 'k' }, 'could not read'), el('code', { class: 'in' }, this.readError.text),
        el('span', { class: 'why' }, this.readError.error), el('span', { class: 'sp' }), x)));
      this.paintReset();
      return;
    }
    const rl = this.readLine;
    if (!rl || (this.op ? !rl.ops.has(this.op) : !!rl.r.target)) { this.paintReset(); return; }
    const r = rl.r, t = r.target;
    // One row: the line, its head and how sure. Whether the head was seen and how the form was chosen are
    // the tier's hover.
    const o = rl.origin;
    const from = o && o.kind === 'row' && o.addr != null ? 'row ' + (typeof o.addr === 'number' ? '0x' + o.addr.toString(16).padStart(4, '0') : String(o.addr))
      : o && o.kind === 'line' && o.line != null ? `line ${o.line}` : '';
    const how = [TIER_TIP[r.confidence] || '', from,
      t ? (t.seen ? `seen · ${rowsText(t.rows)}` : t.combo ? 'a hypothesis' : 'no combination') : '',
      t && t.form_from === 'bytes' ? 'the form from the bytes' : t && r.context === 'inline' ? 'the form by operand shapes: no bytes came with this line, build to confirm' : '']
      .filter(Boolean).join(' · ');
    const sp = el('span', { class: 'sp' }), act = el('span', { class: 'at-read-act' });
    // The tier and the reset wrap as one, so the reset stays next to it.
    const head = el('div', { class: 'rl' },
      el('span', { class: 'k' }, 'read'),
      el('code', { class: 'in' }, r.input),
      t ? [el('span', { class: 'as' }, 'as'),
        el('button', { class: 'tg', title: 'open it with its picks again', onclick: () => this.resetRead() }, t.head)] : null,
      el('span', { class: 'at-read-tg' }, el('span', { class: 'at-tier ' + r.confidence, title: how }, TIER_TEXT[r.confidence] || r.confidence), act),
      sp, x);
    const items = r.differs.map(dd => el('li', { class: 'd ' + dd.kind }, dd.text))
      .concat(r.info.map(i => el('li', { class: 'i' }, i.text)));
    // No alternatives list: the Modifiers card already offers every head.
    this.checkEl = el('div', { class: 'ck' });
    this.readRow = { head, sp, act, quiet: !items.length && r.confidence === 'exact' && !!t };
    const banner = el('div', { class: 'at-read ' + r.confidence, role: 'status' }, head,
      items.length ? el('ul', { class: 'rd' }, items) : null, this.checkEl);
    this.readRow.banner = banner;
    box.append(banner);
    this.paintCheck();
  }
  // The composed line and the viewer's verdict. A line with a placeholder is unfinished; an assembler
  // guard's refusal reads as the assembler's, in its words, never as the atlas failing. Then the reset.
  paintCheck() {
    this.paintVerdict();
    this.paintReset();
  }
  paintVerdict() {
    const box = this.checkEl;
    if (!box || !box.isConnected) return;
    const v = this.composed();
    box.replaceChildren();
    box.hidden = !v;
    const rr = this.readRow;
    if (rr) rr.banner.hidden = false;
    if (rr && this.readEl) this.readEl.hidden = false;
    if (!v) return;
    const c = v.check || { verdict: this._comp && this._comp.pending ? 'pending' : 'unchecked', why: '' };
    // The assembler builds a UR past silicon's registers; the refusal is silicon's, said as such.
    const label = c.verdict === 'refused' && c.class === 'UrRange' ? 'refused: past the uniform registers silicon has'
      : c.verdict === 'assembles' && c.unread ? '✓ assembles (not read back through nvdisasm)'
      : { assembles: '✓ assembles', refused: 'refused by the assembler', fails: '✗ does not assemble',
        unfinished: 'unfinished', unchecked: 'not checked', pending: 'checking…' }[c.verdict] || c.verdict;
    const why = c.verdict === 'assembles'
      ? v.filled.filter(f => f.head).map(f => `${f.slot} ${f.text}: ${f.why}`).join('; ')
      : c.why || '';
    // "left out: B = R2 (this form has no B)"
    const spelt = c.canonical && c.verdict === 'assembles' ? el('span', { class: 'vw' }, `the assembler spells it ${c.canonical}`) : null;
    const moves = v.filled.filter(f => f.moved);
    const moved = moves.length ? el('span', { class: 'vl' }, 'moved: ' + moves.map(f => `${f.text} ${f.moved} → ${f.slot}`).join(', ')
      + ' (this form names its sources otherwise; they keep their order)') : null;
    const left = v.dropped.length ? el('span', { class: 'vl' }, 'left out: ' +
      v.dropped.map(d => `${d.slot ? d.slot + ' = ' : ''}${d.text} (${d.why})`).join('; ')) : null;
    // An unfinished line says whether it would build or be refused once filled in.
    const also = c.verdict === 'unfinished' && c.filledIn
      ? el('span', { class: 'vd ' + c.filledIn, title: c.class ? `the assembler's ${c.class}` : null },
        c.filledIn === 'refused' ? 'refused by the assembler once filled in' : '✗ does not assemble once filled in')
      : c.verdict === 'unfinished' && c.fillable === true ? el('span', { class: 'vd assembles' }, 'assembles once filled in') : null;
    // The line as read, unchanged and with nothing to add: the verdict joins the read row. In an embed an
    // exact reading that builds is what the host's header says already, so the banner steps aside.
    const same = rr && sameLine(v.line, this.readLine.r.input) && !why && !spelt && !moved && !left && !also
      && ['assembles', 'pending', 'unchecked'].includes(c.verdict);
    if (rr) {
      box.classList.toggle('same', !!same);
      if (same) rr.head.insertBefore(box, rr.sp); else if (box.parentNode !== rr.banner) rr.banner.append(box);
      rr.banner.hidden = !!(same && rr.quiet && this.opts.embed);
      if (this.readEl) this.readEl.hidden = rr.banner.hidden;
    }
    if (same) {
      if (c.verdict !== 'unchecked') box.append(el('span', { class: 'vd ' + c.verdict }, label));
      return;
    }
    // DOM append writes a null as the text "null".
    box.append(...[el('span', { class: 'k' }, 'line'), el('code', { class: 'ln', title: v.line }, v.line),
      el('span', { class: 'vd ' + c.verdict, title: c.verdict === 'unfinished' ? null : c.class ? `the assembler's ${c.class}` : null }, label),
      also, why ? el('span', { class: 'vw' }, why) : null, spelt, moved, left].filter(Boolean));
  }
  // The reset: back to what the page started from. One button: on the read banner's row
  // while it shows (disabled with nothing to reset), else in the page's top line while there is something.
  // It goes back to the read line where its banner shows (in an embed, the host's line), else ''.
  resetBase() {
    const rl = this.readLine;
    if (!rl || this.reading || !(this.opts.embed || this.bannerShown())) return '';
    return this.opts.embed && rl.origin && rl.origin.kind === 'row' ? 'row' : 'line';
  }
  bannerShown() {
    const rr = this.readRow;
    return !!(rr && rr.head.isConnected && !rr.banner.hidden && this.readEl && !this.readEl.hidden);
  }
  // Off the read line's own reading the reset opens it again (resetRead); on it, it drops the choices (clearAll).
  resetOff() { return !!this.resetBase() && !this.readBase(); }
  canReset() { return this.resetOff() || this.hasChoices(); }
  // The button hides or disables under the keyboard, so the sentence's first control takes the focus.
  resetToBase() {
    const b = this.resetBtn, had = !!(b && b.ownerDocument && b.ownerDocument.activeElement === b);
    const keep = () => {
      if (!had) return;
      const doc = b.ownerDocument, at = doc.activeElement;
      const usable = b.isConnected && !b.disabled && b.getClientRects().length;
      if (at === b && usable) return;
      // The reader went elsewhere meanwhile (a page rebuilt under the button leaves <body>).
      if (at && at !== b && at !== doc.body && at !== doc.documentElement) return;
      const t = this.sentEl && this.sentEl.isConnected && this.sentEl.querySelector('.at-line [tabindex="0"]');
      if (t) t.focus({ preventScroll: true });
      else if (usable) b.focus({ preventScroll: true });
    };
    if (this.resetOff()) {
      const r = this.resetRead();
      if (r && r.done) r.done.then(keep);
    } else { this.clearAll(); keep(); }
  }
  paintReset() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const b = this.resetBtn || (this.resetBtn = el('button', { type: 'button', class: 'at-btn at-reset', onclick: () => this.hostActs?.autoApply?.acting === true ? this.hostAct('undo') : this.resetToBase() },
      el('span', { class: 'ic', 'aria-hidden': 'true' }, '↺'), el('span', { class: 'w' })));
    const d = this.doc, page = !!(this.op && d && this.cards && d.mnemonic === this.op);
    const banner = page && this.bannerShown(), can = page && this.canReset();
    const top = this.opts.embed ? this.secBar : this.titleEl;
    const auto = this.hostActs?.autoApply;
    b.classList.toggle('at-inline-reset', !!auto);
    const automatic = auto?.acting === true, awaiting = auto?.acting === null;
    // Inline Source always reserves this slot, including a settled line with no picks.
    const where = banner ? this.readRow.act : (auto?.enabled || automatic || can) && top && top.isConnected ? top : null;
    const was = b.parentNode;
    if (!where) b.remove();
    else {
      const base = this.resetBase(), words = awaiting ? '' : automatic ? 'Undo' : base ? `Reset to ${base}` : 'Reset';
      b.style.visibility = awaiting ? 'hidden' : '';
      b.classList.toggle('at-auto-undo', !!automatic);
      b.querySelector('.w').textContent = words;
      b.setAttribute('aria-label', words);
      b.disabled = awaiting || (automatic ? !this.hostActs.acts.some(x => x.act === 'undo' && x.on) : !can);
      b.title = automatic ? "Undo the last Atlas edit in Source" : !can ? `nothing to reset${base ? `: this is the ${base} as read` : ''}`
        : this.resetOff() ? `back to the ${base} as read: ${this.readLine.r.target ? this.readLine.r.target.head : 'its page'}, with its picks`
          : `back to ${base ? `the ${base} as read` : `${d.mnemonic}'s most common combination`}: drops the modifier pins, form, operand kinds, `
            + 'operand modifiers, PTX focus, typed operands, guard and flipped bits you chose (Esc)';
      if (b.parentNode !== where) where.append(b);
    }
    this.paintHostActs(banner);
    // Its words take room in the top line: the bar or the title fits again.
    if (b.parentNode !== was) {
      if (was === this.secBar || where === this.secBar) this.fitSecBar();
      if (was === this.titleEl || where === this.titleEl) this.fitTitle();
    }
  }
  // An embed's host names its own actions (atlas-embed@1 `acts`: KernelScope's Apply to row, Copy), drawn
  // after the reset on the read banner's row with the host's few words at its foot. A press
  // goes back as `act`. With no banner they stay away unless the host has something to say or a live
  // action besides Copy. A press under way holds new buttons back until its click lands: a button disabled
  // under the pointer would swallow the click.
  setHostActs(a) {
    const next = a && (a.acts.length || a.status.length) ? a : null;
    // Kept aside: any redraw meanwhile draws the buttons the press began on.
    if (this.hostHeld) { this.hostNext = { a: next }; return; }
    this.hostActs = next;
    this.paintReset();
  }
  holdHostActs() {
    const lifecycle = this.lifecycle;
    this.hostHeld = true;
    const up = () => {
      lifecycle.unlisten(window, 'pointerup', up, true);
      lifecycle.unlisten(window, 'pointercancel', up, true);
      // After the click (dispatched right after pointerup), never before it.
      lifecycle.timeout(() => {
        this.hostHeld = false;
        const n = this.hostNext;
        this.hostNext = null;
        if (n) this.setHostActs(n.a);
      }, 0);
    };
    lifecycle.listen(window, 'pointerup', up, true);
    lifecycle.listen(window, 'pointercancel', up, true);
  }
  paintHostActs(banner) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const a = this.hostActs;
    if (!a && !this.hostBox) return;
    if (!this.hostBox) {
      this.hostBox = el('span', { class: 'at-hostacts' });
      lifecycle.listen(this.hostBox, 'pointerdown', e => { if (e.target.closest('button')) this.holdHostActs(); });
      // A page redrawn under the focused button takes the box out with no focus event.
      lifecycle.listen(this.hostBox, 'focusin', e => { this.hostFocus = e.target.dataset ? e.target.dataset.act : null; });
      lifecycle.listen(this.hostBox, 'focusout', () => {
        // A focus that went elsewhere is forgotten; one the box took out with it is put back.
        const f = this.hostFocus;
        lifecycle.timeout(() => {
          if (this.hostFocus === f && this.hostBox.isConnected && !this.hostBox.contains(this.hostBox.ownerDocument.activeElement)) this.hostFocus = null;
        }, 0);
      });
    }
    const box = this.hostBox;
    const msg = this.hostMsg || (this.hostMsg = el('div', { class: 'at-hostmsg', role: 'status', 'aria-live': 'polite' }));
    const row = this.hostRow || (this.hostRow = el('div', { class: 'at-hostrow' }));
    const doc = box.ownerDocument, act = doc.activeElement;
    const lost = !act || act === doc.body ? this.hostFocus : null;
    const had = box.contains(act) ? act : lost ? [...box.children].find(b => b.dataset.act === lost) || null : null;
    // Kept by act, so a redraw keeps focus and a press under way.
    const have = new Map([...box.children].map(b => [b.dataset.act, b]));
    // A host's reset only where the page has none of its own: never two.
    const own = !!(this.resetBtn && this.resetBtn.isConnected);
    const automatic = a?.autoApply?.acting === true;
    const acts = a ? a.acts.filter(x => !(x.act === 'reset' && own) && !(x.act === 'undo' && automatic && own)) : [];
    acts.forEach((x, i) => {
      let b = have.get(x.act);
      have.delete(x.act);
      if (!b) b = el('button', { type: 'button', class: 'at-btn at-hact', 'data-act': x.act, onclick: () => this.hostAct(x.act) });
      if (b.textContent !== x.label) b.textContent = x.label;
      b.disabled = !x.on;
      b.classList.toggle('primary', x.primary);
      if (x.title) b.title = x.title; else b.removeAttribute('title');
      if (box.children[i] !== b) box.insertBefore(b, box.children[i] || null);
    });
    for (const b of have.values()) b.remove();
    // A live region, written only when its words change.
    const words = JSON.stringify(a ? a.status : []);
    if (msg.dataset.words !== words) {
      msg.dataset.words = words;
      msg.replaceChildren(...(a ? a.status : []).map(s => {
        const host = el('span', { class: 'hm' + (s.kind ? ' ' + s.kind : ''), title: s.title || null });
        KElapsed.show(host, KElapsed.escape(s.text), s.kind === 'busy', s.startedAt);
        return host;
      }));
    }
    const loud = !!a && (a.status.length > 0 || acts.some(x => x.on && x.act !== 'copy'));
    if (a && banner) {
      if (this.resetBtn?.isConnected) {
        if (box.parentNode !== this.readRow.act || box.previousSibling !== this.resetBtn) this.resetBtn.after(box);
      } else if (box.parentNode !== this.readRow.act) this.readRow.act.append(box);
      if (msg.parentNode !== this.readRow.banner) this.readRow.banner.append(msg);
      row.remove();
    } else if (loud && this.readEl && this.readEl.isConnected) {
      if (box.parentNode !== row) row.append(box);
      if (msg.parentNode !== row) row.append(msg);
      if (row.previousSibling !== this.readEl) this.readEl.after(row);
    } else if (loud && this.root && this.root.isConnected) {
      // No read slot (loading, failed): the top of the page.
      if (box.parentNode !== row) row.append(box);
      if (msg.parentNode !== row) row.append(msg);
      if (this.root.firstChild !== row) this.root.prepend(row);
    } else { box.remove(); msg.remove(); row.remove(); }
    if (had && had.isConnected && !had.disabled && had.getClientRects().length && doc.activeElement !== had)
      had.focus({ preventScroll: true });
    // A button that took the focus away: the next live one, else the reset, else the sentence, never <body>.
    if (had && (!had.isConnected || had.disabled || !had.getClientRects().length)) {
      const t = [...box.children].find(b => !b.disabled && b.isConnected && b.getClientRects().length)
        || (this.resetBtn && this.resetBtn.isConnected && !this.resetBtn.disabled ? this.resetBtn : null)
        || (this.sentEl && this.sentEl.querySelector('.at-line [tabindex="0"]'));
      if (t) t.focus({ preventScroll: true });
    }
  }
  // A field open in the sentence is set first, so the host acts on the line it brings (`open`: one stays
  // open refused, and the host acts on nothing). Copy is the page's own: the press's activation is here.
  async hostAct(act) {
    const lifecycle = this.lifecycle;
    if (!this.onEmbedAct) return;
    if (this.syncEdit()) { this.onEmbedAct({ act, open: true }); return; }
    if (act !== 'copy') { this.onEmbedAct({ act }); return; }
    const rl = this.readLine, s = this.embedState();
    const read = rl ? rl.r.input : null;
    const text = s.line != null && !(read != null && sameLine(s.line, read)) ? s.line : read != null ? read : s.line || '';
    let ok = false;
    if (text) {
      try { await navigator.clipboard.writeText(text);
    if (!lifecycle.alive) return; ok = true; } catch (_) {
    if (!lifecycle.alive) return;
        // A frame without clipboard-write: the old command, on a field of its own.
        try {
          const ta = el('textarea', { readonly: '', style: { position: 'fixed', opacity: '0' } });
          ta.value = text;
          document.body.append(ta);
          ta.select();
          ok = document.execCommand('copy');
          ta.remove();
        } catch (__) {
    if (!lifecycle.alive) return; ok = false; }
      }
    }
    this.onEmbedAct({ act: 'copy', text, ok });
  }
  // Operand modifiers (FFMA2's B: .F32x2.HI_LO / .LO_HI / .F32, -, |x|, .reuse). The default is what the
  // form's sample prints; a choice rides the hash, respells the operand, changes its registers where the
  // classifier reads it differently (by_mod) and writes its bits.
  omKey(o, md) { return o.label + ':' + md.label; }
  // The text drops the sample's sign, |abs| and ! (the instance's, not the form's); over a read line the
  // host's operand is the text (-R1 prints neg on). null: unknown.
  omPrinted(o, md) {
    const i = (o.mods || []).indexOf(md), h = this.hostSlotText(o);
    const hv = h != null ? omDetectAll(h, o.mods)[i] : null;
    if (hv != null) return hv;
    const v = omDetectAll(o.text, o.mods)[i];
    return v != null ? v : md.sampled != null ? md.sampled : null;
  }
  hostSlotText(o) {
    const rl = this.readLine;
    if (!rl || rl.away || !rl.host || !this.op || !rl.ops.has(this.op)) return null;
    const s = (rl.host.slots || []).find(x => x.slot === o.label);
    return s ? s.text : null;
  }
  hostKey() {
    const rl = this.readLine;
    return rl && !rl.away && this.op && rl.ops.has(this.op) ? rl.text + '|' + rl.context : '';
  }
  // The text is one sample's and the head is the current combination: a value the head rules out yields to the first that fits.
  omDefault(o, md) {
    const p = this.omPrinted(o, md);
    if (p == null || this.omFits(o, md, p) !== false) return p;
    const alt = this.omNames(md).find(n => this.omFits(o, md, n) === true);
    return alt !== undefined ? alt : p;
  }
  headToks() {
    const c = this.cur;
    return c ? new Set(String(c.head || '').split('.').slice(1).filter(Boolean)) : null;
  }
  omCands(o, md, name) { return omCandidates(md, name, this.headToks()); }
  // null: the head cannot say.
  omFits(o, md, name) { const c = this.omCands(o, md, name); return c == null ? null : c.length > 0; }
  omChosen(o, md) {
    const k = this.omKey(o, md);
    return this.omSel.has(k) && (md.choices || []).some(c => c.name === this.omSel.get(k));
  }
  // A choice the current head rules out waits (kept) and the default prints.
  omPick(o, md) {
    const key = this.omKey(o, md), res = this.omResolved();
    if (this.omChosen(o, md)) {
      const v = this.omSel.get(key);
      if (this.omFits(o, md, v) !== false && !this.omClashWait(o, md, v) && !res.dropped.has(key)) return v;
    }
    const r = res.get(key);
    return r && r.forced ? r.name : this.omDefault(o, md);
  }
  omWaiting(o, md) {
    if (!this.omChosen(o, md)) return null;
    const key = this.omKey(o, md), v = this.omSel.get(key);
    return this.omFits(o, md, v) === false || this.omClashWait(o, md, v) || this.omResolved().dropped.has(key) ? v : null;
  }
  // A choice (say, restored from a link) clashing with one made after it on another modifier waits.
  omClashWait(o, md, v) {
    const keys = [...this.omSel.keys()], at = keys.indexOf(this.omKey(o, md));
    for (const P of md.pairs || []) {
      const oo = ((this.form && this.form.operands) || []).find(x => x.i === P.op);
      const omd = oo && (oo.mods || []).find(m => m.label === P.label);
      if (!omd) continue;
      const k = this.omKey(oo, omd);
      if (!this.omSel.has(k) || keys.indexOf(k) < at) continue;
      const w = this.omSel.get(k);
      if (this.omFits(oo, omd, w) !== false && omValueClash(P, md, v, omd, w)) return { o: oo, md: omd, name: w };
    }
    return null;
  }
  omActive(o, md) { return this.omChosen(o, md) && this.omWaiting(o, md) == null; }
  omPickOf(op, label) {
    const oo = ((this.form && this.form.operands) || []).find(x => x.i === op);
    const md = oo && (oo.mods || []).find(m => m.label === label);
    return md ? { o: oo, md, name: this.omPick(oo, md) } : null;
  }
  omSet(o, md, name) {
    this.moved();
    const values = {...this.editIntent?.values};
    const record = (op, modifier, value) => {
      const text = values[op.label] ?? this.shownOperand(op).text;
      values[op.label] = spellOperand(text, [modifier], () => value);
    };
    record(o, md, name);
    const k = this.omKey(o, md);
    this.omSel.delete(k);
    // Over a read line the default is a choice too: the host may print otherwise (|R16| with abs none).
    const host = !!(this.readLine && this.readLine.host);
    if (host || name !== this.omDefault(o, md)) this.omSel.set(k, name);
    for (const x of omClashes(md, name, (op, label) => this.omPickOf(op, label))) {
      const other = this.omPickOf(x.op, x.label);
      if (!other || !(other.md.choices || []).some(c => c.name === '')) continue;
      const kk = this.omKey(other.o, other.md);
      record(other.o, other.md, '');
      this.omSel.delete(kk);
      if (host || this.omDefault(other.o, other.md) !== '') this.omSel.set(kk, '');
    }
    this.setEdit({ slots: Object.keys(values), values });
  }
  omText(o) { return spellOperand(o.text, o.mods, md => this.omPick(o, md)); }
  omNames(md) { return omNamesOf(md); }
  // The first encoding that fits the head (several can print the same, F2FP's two .H1); null when none or unknown.
  omChoice(o, md) { const r = this.omResolved().get(this.omKey(o, md)); return r ? r.pick : null; }
  // Taken together so two that share bits never contradict.
  omResolved() {
    const f = this.form;
    const memo = `${f ? f.id : ''}|${this.cur ? this.cur.id : ''}|${[...this.omSel].join(',')}|${this.hostKey()}`;
    if (this._omRes && this._omRes.doc === this.doc && this._omRes.memo === memo) return this._omRes.map;
    const items = [], keys = [...this.omSel.keys()];
    for (const o of (f && f.operands) || []) {
      for (const md of o.mods || []) {
        if (this.omNames(md).length < 2) continue;
        const key = this.omKey(o, md), v = this.omSel.get(key);
        // Unless the head rules it out or a later printing value clashes with it.
        const active = this.omChosen(o, md) && this.omFits(o, md, v) !== false && !this.omClashWait(o, md, v);
        const dflt = this.omDefault(o, md);
        let allowed = new Set();
        for (const n of this.omNames(md)) {
          const c = this.omCands(o, md, n);
          if (c == null) { allowed = null; break; }
          for (const x of c) allowed.add(x);
        }
        items.push({ key, md, active, rank: keys.indexOf(key), name: active ? v : dflt,
          cands: this.omCands(o, md, active ? v : dflt), dflt, dfltCands: this.omCands(o, md, dflt), allowed });
      }
    }
    const map = omResolveEncodings(items);
    this._omRes = { doc: this.doc, memo, map };
    return map;
  }
  omRegs(o, base) {
    let regs = base;
    for (const md of o.mods || []) {
      const name = this.omPick(o, md);
      if (name == null || name === this.omPrinted(o, md)) continue;
      const alt = (o.by_mod || []).find(x => x.mod === md.label && x.value === name);
      if (alt) regs = alt.regs;
    }
    return regs;
  }
  // What the Encoding lab applies on top of an encoding of the chosen combination.
  opWrites() { return omWrites(this.form && this.form.operands, (o, md) => this.omChoice(o, md), (o, md) => this.omActive(o, md)); }
  omDropped() {
    const out = [];
    for (const o of (this.form && this.form.operands) || []) {
      for (const md of o.mods || []) {
        if (this.omNames(md).length < 2) continue;
        const waiting = this.omWaiting(o, md), name = this.omPick(o, md), head = this.cur ? this.cur.head : 'this head';
        if (waiting != null) out.push(`${o.label} ${this.omChoiceLabel(md, waiting)} (${this.omWaitReason(o, md, waiting).replace(/:.*$/, '')})`);
        else if (name != null && this.omFits(o, md, name) === false) out.push(`${o.label} ${this.omChoiceLabel(md, name)} (not with ${head})`);
        else if (name != null && this.omActive(o, md) && this.omFits(o, md, name) === null)
          out.push(`${o.label} ${this.omChoiceLabel(md, name)} (not checked against ${head})`);
      }
    }
    return out;
  }
  // MEMBAR gives a read scoreboard with .CTA only.
  schedFor(f) {
    const c = this.cur;
    return (c && f.sched_by_combo && f.sched_by_combo[c.id]) || f.sched;
  }
  // Its by_mod choices, and the sample's own reading once a choice replaced it.
  omAlts(o, base, side) {
    const cur = this.omRegs(o, base);
    const alts = (o.by_mod || []).map(m => ({ m, regs: m.regs }));
    if (cur !== base) alts.push({ m: { sample: true }, regs: base });
    return alts.filter(a => a.regs !== cur).map(a => ({ m: a.m, cells: regCells(a.regs, side) }));
  }
  // .reuse: the operand's reuse bit.
  omField(o, md) {
    const enc = this.form.encoding || [];
    if (md.label === 'reuse') return enc.findIndex(x => x.role === 'reuse' && x.op === o.i);
    return enc.findIndex(x => x.role === 'opmod' && x.op === o.i && String(x.label).slice(String(x.label).indexOf(':') + 1) === md.label);
  }
  omGlyph(md) {
    return md.punct === '-' ? '−x' : md.punct === '|' ? '|x|' : md.punct === '~' ? '~x' : md.punct === '!' ? '!p' : '.' + md.values[0];
  }
  omMeaning(md, name) {
    if (md.punct) return { '-': 'negate', '|': 'absolute value', '~': 'bitwise invert', '!': 'invert the predicate' }[md.punct];
    if (!name) return 'no suffix printed';
    const t = this.doc.tokens[name];
    return (t && t.text) || (name === 'reuse' ? 'keep this source in the operand reuse cache for the next instruction' : '');
  }
  renderOpMods(ops, rw) {
    const lifecycle = this.lifecycle;
    const groups = [];
    for (const o of ops) {
      const mods = (o.mods || []).filter(md => this.omNames(md).length > 1);
      // An operand the head's print leaves out (UIMAD's Ps without .X) prints no modifier either.
      if (!mods.length || (o.cond && (this.hiddenNow(o) || {}).by === 'modifier')) continue;
      const dir = o.kind === 'P' || o.kind === 'UP' ? 'p' : (o.dir === 'w' || o.dir === 'rw') ? 'w' : 'r';
      const g = el('span', { class: 'om-op ' + dir }, el('b', null, o.label));
      g.dataset.slot = o.label;
      const base = (rw && rw.ops && rw.ops[this.form.operands.indexOf(o)]) || o.regs || [];
      for (const md of mods) g.append(this.omChip(o, md, base));
      groups.push(g);
    }
    if (!groups.length) return null;
    const box = el('div', { class: 'at-omods' },
      el('span', { class: 'om-k', title: 'each operand\'s own modifiers: pick one to respell the operand, see what it reads and which bits it sets' }, 'operand modifiers'),
      ...groups);
    lifecycle.listen(box, 'mouseover', e => {
      const c = e.target.closest('.om-chip'), g = e.target.closest('.om-op');
      if (!g) return;
      this.hot({ slot: g.dataset.slot, field: c && c.dataset.f !== undefined ? +c.dataset.f : undefined });
    });
    lifecycle.listen(box, 'mouseleave', () => this.hot(null));
    return box;
  }
  omWaitReason(o, md, v) {
    if (this.omFits(o, md, v) === false) return this.omRuledOut(md, v);
    const c = this.omClashWait(o, md, v);
    if (c) return `it cannot go with ${c.o.label} ${this.omChoiceLabel(c.md, c.name)}, chosen after it`;
    return this.omResolved().dropped.has(this.omKey(o, md)) ? 'no encoding of it goes with the choices made after it' : '';
  }
  // ' · turns off B .H1'
  omClearsNote(md, name) {
    const xs = omClashes(md, name, (op, label) => this.omPickOf(op, label))
      .map(x => this.omPickOf(x.op, x.label)).filter(Boolean)
      .map(x => `${x.o.label} ${this.omChoiceLabel(x.md, x.name)}`);
    return xs.length ? ` (turns off ${xs.join(', ')})` : '';
  }
  omRuledOut(md, name) {
    const needs = omNeeds(md, name);
    return `not with ${this.cur ? this.cur.head : 'this head'}: the bits it sets also choose the instruction's ` +
      (needs.length ? `modifiers (it goes with ${needs.slice(0, 4).join(', ')}${needs.length > 4 ? ', …' : ''})` : 'modifiers');
  }
  omChip(o, md, base) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const name = this.omPick(o, md), printed = this.omPrinted(o, md);
    const changed = this.omActive(o, md), waiting = this.omWaiting(o, md);
    const fits = waiting != null ? false : this.omFits(o, md, name);
    const res = this.omResolved().get(this.omKey(o, md));
    const waitNote = waiting != null ? ` · your ${this.omChoiceLabel(md, waiting)} waits: ${this.omWaitReason(o, md, waiting)}`
      : res && res.forced ? ' · set by the bits your other choices write' : '';
    const fi = this.omField(o, md);
    let c;
    if (md.kind === 'flag') {
      const on = !!name;
      const onName = (md.choices.find(x => x.name) || {}).name;
      const other = on ? '' : onName, otherFits = this.omFits(o, md, other);
      c = el('button', { class: 'om-chip flag' + (on ? ' on' : '') + (changed ? ' chg' : '') + (fits === false ? ' bad' : '') + (otherFits === false ? ' off' : ''),
        title: `${o.label} · ${this.omMeaning(md, onName)}: ${on ? 'on' : 'off'}${md.sampled === onName ? ' (on in the sample)' : ''}` +
          (waitNote || (fits === false ? ` · ${this.omRuledOut(md, name)}` : '')) +
          (otherFits === false ? ` · turning it ${on ? 'off' : 'on'} is ${this.omRuledOut(md, other)}` : ` — click to turn ${on ? 'off' : 'on'}${this.omClearsNote(md, other)}`),
        onclick: () => { if (otherFits !== false) this.omSet(o, md, other); } }, this.omGlyph(md));
    } else {
      const alt = name === printed ? null : (o.by_mod || []).find(x => x.mod === md.label && x.value === name);
      const w = regCells(alt ? alt.regs : base, o.dir === 'w' ? 'w' : 'r');
      const cands = this.omCands(o, md, name);
      c = el('button', { class: 'om-chip grp' + (changed ? ' chg' : '') + (fits === false ? ' bad' : ''),
        title: `${o.label} · ${name == null ? 'not printed by the sample' : this.omMeaning(md, name) || md.label}${w.length ? ' · ' + widthWords(w) : ''}` +
          (waitNote || (fits === false ? ` · ${this.omRuledOut(md, name)}` : cands && cands.length > 1 ? ` · ${cands.length} encodings print this; the Encoding lab gets the first` : '')) +
          ' — click for the choices',
        onclick: e => this.omPopover(e.currentTarget, o, md, base) }, name == null ? 'choose' : name ? '.' + name : 'none', el('span', { class: 'car' }, '▾'));
    }
    if (fi >= 0) c.dataset.f = fi;
    return c;
  }
  omPopover(anchor, o, md, base) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const cur = this.omPick(o, md), printed = this.omPrinted(o, md);
    const side = o.dir === 'w' ? 'w' : 'r';
    this.openPop(anchor, p => {
      p.append(el('h4', null, `${o.label} — ${md.label.replace(/^gen1_|_\d+$/g, '').replace(/_/g, ' ')}`));
      for (const name of this.omNames(md)) {
        const alt = name === printed ? null : (o.by_mod || []).find(x => x.mod === md.label && x.value === name);
        const w = regCells(alt ? alt.regs : base, side);
        const fits = this.omFits(o, md, name), cands = this.omCands(o, md, name);
        const k = cands ? cands.length : md.choices.filter(c => c.name === name).length;
        const needs = fits === false ? omNeeds(md, name) : [];
        p.append(el('div', { class: 'opt' + (name === cur ? ' cur' : '') + (fits === false ? ' off' : ''),
          title: fits === false ? this.omRuledOut(md, name) : null,
          onclick: () => { if (fits === false) return; this.closePop(); this.omSet(o, md, name); } },
          el('span', { class: 'k' }, name ? '.' + name : 'none'),
          el('span', { class: 'n' }, [name === md.sampled ? 'in the sample' : name === printed ? 'as printed' : '',
            fits === false ? `needs ${needs.slice(0, 2).join(' or ') || 'another head'}` : k > 1 ? `${k} encodings` : '',
            fits === false ? '' : this.omClearsNote(md, name).replace(/^ \(|\)$/g, '')].filter(Boolean).join(' · ')),
          el('span', { class: 'd' }, [this.omMeaning(md, name), w.length ? widthWords(w) : ''].filter(Boolean).join(' · '))));
      }
    });
  }
  tok(kind, text, label, data = {}) {
    const e = el('span', { class: 'at-tok ' + kind, title: data.title || null }, el('span', { class: 'tx' }, text), el('span', { class: 'lb' }, label || ''));
    if (data.ax !== undefined) e.dataset.ax = data.ax;
    if (data.slot) e.dataset.slot = data.slot;
    if (data.guard) e.dataset.guard = '1';
    if (data.ax !== undefined || data.slot || data.guard) e.tabIndex = 0;
    return e;
  }
  axisAlternatives(j) {
    if (this.menu) return this.doc.axes[j].values.length + 1;
    const vals = new Set();
    for (const c of this.pool()) {
      if (!this.matches(c, this.pins, j)) continue;
      if (!c.formIds.some(f => this.F.has(f))) continue;
      vals.add(c.vals[j]);
    }
    return vals.size;
  }
  axisPopover(anchor, j) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const d = this.doc, ax = d.axes[j];
    const counts = new Map(), live = new Map();
    for (const c of d.combos.concat(this.decl)) {
      if (!this.matches(c, this.pins, j) || !c.formIds.some(f => this.F.has(f))) continue;
      const t = c.vals[j];
      live.set(t, (live.get(t) || 0) + 1);
      if (!c.decl) counts.set(t, (counts.get(t) || 0) + c.eff);
    }
    const max = Math.max(1, ...counts.values());
    const curTok = this.cur ? this.cur.vals[j] : undefined;
    this.openPop(anchor, p => {
      p.style.setProperty('--ax', ax.color);
      const cls = d.classes[ax.class] || {};
      p.append(el('h4', null, ax.label + (cls.text ? ' — ' + cls.text : '')));
      if (this.pins.has(j)) p.append(el('div', { class: 'opt', onclick: () => { this.closePop(); this.pin(j); } },
        el('span', { class: 'k' }, 'any'), el('span', { class: 'n' }, 'unpin')));
      let vals = [...ax.values].sort((a, b) => (a.tok === '' ? -1 : b.tok === '' ? 1 : 0) || (counts.get(b.tok) || 0) - (counts.get(a.tok) || 0));
      if (this.menu && !vals.some(v => v.tok === '')) vals = [{ tok: '', seen: false }, ...vals];
      for (const v of vals) {
        const n = counts.get(v.tok) || 0;
        const info = v.tok ? (d.tokens[v.tok] || {}) : { text: `no ${ax.label.toLowerCase()} modifier printed` };
        // Under Show All Paths a ruled-out value is greyed and cannot be picked; off, picking it relaxes the pins.
        const ruled = this.pinRuled(j, v.tok);
        const off = ruled || (!this.menu && !live.has(v.tok));
        const o = el('div', { class: 'opt' + (v.tok === curTok ? ' cur' : '') + (!v.seen ? ' decl' : '') + (off ? ' off' : '') + (ruled ? ' ruled' : ''),
          title: ruled ? this.ruledWhy(j, v.tok) : off ? 'not with your other choices (picking it relaxes them)' : '',
          'aria-disabled': ruled ? 'true' : null,
          onclick: () => { if (ruled) return; this.closePop(); this.pin(j, v.tok); } },
        el('span', { class: 'k', style: { color: v.tok ? ax.valueColor[v.tok] : 'var(--a-fg-2)' } }, v.tok || 'none'),
        el('span', { class: 'n' }, v.seen ? (n ? fmtN(n) + ' rows' : '') : 'hypothesis'),
        info.text ? el('span', { class: 'd' }, info.text) : null,
        v.seen ? el('span', { class: 'bar' }, el('i', { style: { width: `${100 * n / max}%`, background: ax.valueColor[v.tok] } })) : null);
        p.append(o);
      }
    });
  }
  slotPopover(anchor, slot) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const d = this.doc;
    const F = this.compatForms(this.opPins, slot);
    const kinds = new Map();
    for (const f of d.forms) {
      const k = this.formSlots[f.id][slot];
      if (!k) continue;
      const rec = kinds.get(k) || { rows: 0, forms: 0, live: false, label: '' };
      rec.forms++;
      rec.rows += f.rows;
      if (F.has(f.id)) rec.live = true;
      const o = f.operands.find(x => x.label === slot);
      rec.label = o ? o.kind_label : k;
      kinds.set(k, rec);
    }
    const max = Math.max(1, ...[...kinds.values()].map(r => r.rows));
    const curKind = this.form && this.formSlots[this.form.id][slot];
    this.openPop(anchor, p => {
      p.append(el('h4', null, `${slot} — what can go here`));
      if (this.opPins.has(slot)) p.append(el('div', { class: 'opt', onclick: () => { this.closePop(); this.pinOperand(slot); } },
        el('span', { class: 'k' }, 'any'), el('span', { class: 'n' }, 'unpin')));
      for (const [k, rec] of [...kinds].sort((a, b) => b[1].rows - a[1].rows)) {
        const tr = k === curKind ? null : this.kindTrial(slot, k, 'pin'), why = tr && !tr.ok ? tr.why : null;
        p.append(el('div', { class: 'opt' + (k === curKind ? ' cur' : '') + (rec.live ? '' : ' off') + (why ? ' ruled' : ''), title: why,
          'aria-disabled': why ? 'true' : null, onclick: () => { if (why) return; this.closePop(); this.pinOperand(slot, k); } },
          el('span', { class: 'k' }, k), el('span', { class: 'n' }, rec.rows ? fmtN(rec.rows) + ' rows' : 'never seen'),
          el('span', { class: 'd' }, `${rec.label} · ${rec.forms} form${rec.forms === 1 ? '' : 's'}`),
          el('span', { class: 'bar' }, el('i', { style: { width: `${100 * rec.rows / max}%` } }))));
      }
    });
  }
  rwFor(c, f) {
    if (!f) return null;
    return (c && f.rw_by_combo && f.rw_by_combo[c.id]) || f.rw;
  }
  // One question per SM, form and combination: POST /api/modcombo_synth builds an encoding printing the
  // combination's modifiers and nvdisasm says what it prints. Answers are kept per question, so a redraw
  // keeps them and a stale reply lands under its own question.
  askKey() {
    const c = this.cur, f = this.form;
    return c && f && this.arch ? `${this.arch}|${f.vk}|${c.vals.filter(Boolean).join('.')}` : null;
  }
  // A head with no modifier asks for the bare head: every carrier quiet, and nvdisasm must print none.
  askWhyNot() {
    if (this.opts?.referenceOnly) return this.opts.referenceOnly;
    if (this.readLine?.offline) return 'this line is checked without nvdisasm';
    return this.askKey() ? null : 'nothing to ask: no combination matches your choices';
  }
  verifyButton(kind) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    return el('button', { type: 'button', class: (kind === 'chip' ? 'at-chip btn' : 'at-btn') + ' at-ask',
      title: 'build an encoding of this form printing these modifiers and ask nvdisasm (CUDA 13.4) what it says',
      onclick: () => this.verify() }, '⚡ ask nvdisasm');
  }
  paintAsk() {
    const k = this.askKey(), st = k ? this.asks.get(k) : null, busy = !!(st && st.pending), why = this.askWhyNot();
    for (const b of this.root.querySelectorAll('.at-ask')) {
      b.hidden = !!this.readLine?.offline;    // a line read offline (the SASS Checker's) never asks nvdisasm
      b.classList.toggle('busy', busy);
      b.disabled = !!why;
      b.setAttribute('aria-busy', String(busy));
      b.title = why || (busy ? 'asking nvdisasm…' : `build an encoding of ${this.form.vk} printing ${this.cur.head} and ask nvdisasm (CUDA 13.4) what it says`);
    }
    for (const out of this.root.querySelectorAll('.at-verify-slot')) {
      if (out._st !== st || out._pending !== busy) { out.replaceChildren(...(st ? [this.verifyBox(st)] : [])); out._st = st; out._pending = busy; }
    }
  }
  async verify() {
    const lifecycle = this.lifecycle;
    const c = this.cur, f = this.form, key = this.askKey();
    if (this.askWhyNot() || (this.asks.get(key) || {}).pending) return;
    this.moved();
    const st = { pending: true, head: c.head, vk: f.vk, seenRows: c.decl ? 0 : (c.forms || {})[f.id] || 0 };
    this.asks.delete(key);
    this.asks.set(key, st);
    if (this.asks.size > 64) this.asks.delete(this.asks.keys().next().value);
    this.paintAsk();
    try {
      const resp = await lifecycle.fetch(this.api + '/api/modcombo_synth', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ arch: this.arch, vk: f.vk, mods: c.vals.filter(Boolean).join(','), oracle: true }),
      });
    if (!lifecycle.alive) return;
      st.r = await resp.json();
    if (!lifecycle.alive) return;
    } catch (err) {
    if (!lifecycle.alive) return;
      st.err = err.message;
    }
    st.pending = false;
    if (this.asks.get(key) === st) this.paintAsk();
  }
  verifyBox(st) {
    if (st.pending) return el('div', { class: 'at-verify pending' }, `building an encoding of ${st.head} (${st.vk}) and asking nvdisasm…`);
    if (st.err) return el('div', { class: 'at-verify bad' }, 'unreachable: ' + st.err);
    const r = st.r || {};
    if (!r.ok) return el('div', { class: 'at-verify bad' }, 'refused: ' + (r.error || 'unknown'));
    if (r.verdict !== 'routed') {
      // A head the corpus printed that the schema's carriers cannot spell (IMAD_0224 lists no silent type or
      // carry value, so its words print .U32.X): a gap in the schema, not in the hardware.
      const printed = ((r.attempts || []).find(a => a.text) || {}).text;
      if (st.seenRows) {
        return el('div', { class: 'at-verify note' },
          el('div', { class: 'v' }, `The schema cannot spell ${st.head} on ${st.vk} (${r.verdict})`),
          printed ? el('div', { class: 'l' }, el('span', { class: 'faint' }, 'builds   '), el('code', null, printed.replace(/;\s*$/, ''))) : null,
          el('div', { class: 'l' }, el('span', { class: 'faint' }, 'corpus   '), `nvdisasm printed it for ${fmtFull(st.seenRows)} rows of this form`));
      }
      return el('div', { class: 'at-verify bad' }, `${r.verdict}${r.reason ? ': ' + r.reason : ''}`);
    }
    // A shared studio keeps nvdisasm off: nothing was compared, and its sentence says so.
    if (typeof r.off_note === 'string') {
      return el('div', { class: 'at-verify note' },
        el('div', { class: 'v' }, r.off_note),
        el('div', { class: 'l' }, el('span', { class: 'faint' }, 'bytes    '), el('code', null, r.ic_hex || '')));
    }
    // An offline copy has no nvdisasm: nothing was compared, so nothing is said to differ.
    if (r.oracle === 'unavailable') {
      return el('div', { class: 'at-verify note' },
        el('div', { class: 'v' }, 'not compared: nvdisasm is not available here'),
        el('div', { class: 'l' }, el('span', { class: 'faint' }, 'why      '), r.oracle_error || 'no nvdisasm'),
        el('div', { class: 'l' }, el('span', { class: 'faint' }, 'bytes    '), el('code', null, r.ic_hex || '')));
    }
    const good = r.oracle === 'ok' || r.combo === 'oracle-confirmed';
    const word = r.oracle === 'ok' ? 'nvdisasm prints exactly this' : r.oracle === 'illegal' ? 'nvdisasm refuses these bytes'
      : r.combo === 'oracle-confirmed' ? 'nvdisasm prints the whole combination (operands render differently)' : 'nvdisasm renders it differently';
    return el('div', { class: 'at-verify ' + (good ? 'good' : 'bad') },
      el('div', { class: 'v' }, good ? '✓ ' : '✗ ', word),
      el('div', { class: 'l' }, el('span', { class: 'faint' }, 'nvdisasm '), el('code', null, r.oracle_text || '—')),
      el('div', { class: 'l' }, el('span', { class: 'faint' }, 'bytes    '), el('code', null, r.ic_hex || '')));
  }
  // The pin line: Show All Paths, Remove All, a chip per pin. It shows whenever there are paths to draw, so
  // a first pin does not push the flow down.
  renderFilters() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const bar = this.filtersEl;
    if (!bar) return;
    bar.replaceChildren();
    const d = this.doc, chips = [];
    for (const [j, t] of this.pins) {
      const ax = d.axes[j];
      chips.push(el('span', { class: 'at-filter', style: { '--ax': ax.color } },
        el('span', { class: 'faint' }, ax.label), el('span', { class: 'k' }, t || '—'),
        el('button', { 'data-atlas-pick': 'modifier', 'aria-label': 'unpin', onclick: () => this.pin(j) }, '×')));
    }
    for (const [s, k] of this.opPins) {
      chips.push(el('span', { class: 'at-filter', style: { '--ax': '#6cb8ff' } },
        el('span', { class: 'faint' }, s), el('span', { class: 'k' }, k),
        el('button', { 'data-atlas-pick': 'operand', 'aria-label': 'unpin', onclick: () => this.pinOperand(s) }, '×')));
    }
    if (this.ptxPin) {
      chips.push(el('span', { class: 'at-filter', style: { '--ax': '#3fe0d0' } },
        el('span', { class: 'faint' }, this.ptxModeEff() === 'exact' ? 'compiles from' : 'shares lines with'), el('span', { class: 'k' }, this.ptxPin),
        this.crossLink({ ptx: this.ptxPin }),
        el('button', { 'aria-label': 'unpin', onclick: () => this.pinPtx(this.ptxPin) }, '×')));
    }
    const paths = d.axes.length > 0 && !this.menu;
    if (paths) {
      bar.append(el('button', { type: 'button', class: 'at-allpaths' + (this.allPaths ? ' on' : ''), 'aria-pressed': String(this.allPaths),
        title: this.allPaths ? 'on: every path stays drawn whatever you pin, your pins marking theirs; a value your pins rule out cannot be picked until you unpin what rules it out'
          : 'off: a pin keeps only its paths. On: every path stays drawn, your pins marking theirs',
        onclick: () => this.setAllPaths(!this.allPaths) }, el('span', { class: 'box', 'aria-hidden': 'true' }), 'Show All Paths'));
    }
    if (d.axes.length) {
      const n = this.pins.size;
      bar.append(el('button', { type: 'button', class: 'at-rmall', 'data-atlas-pick': 'modifiers', disabled: !n, onclick: () => this.removeAll(),
        title: !n ? 'no modifier pinned'
          : `remove ${n === 1 ? 'the modifier pin' : `all ${n} modifier pins`}, whatever pinned ${n === 1 ? 'it' : 'them'}; operand kinds and the PTX pin keep their own ×` }, 'Remove All'));
    }
    bar.append(...chips);
    if (this.cur && !this.cur.on) bar.append(el('span', {class:'at-selected-hidden', role:'status'},
      `${this.cur.head}: selected, hidden by this filter`));
    bar.hidden = !bar.childElementCount;
  }
  // Every combination the forms in view can encode, seen or declared, whatever the sizing draws. `whole`:
  // known complete (every form's declared product listed, none past DECLARED_CAP; with a subset of forms,
  // each seen head's decl_forms too). `placed`: every declared pick fits the columns. `loose`: value pairs
  // the picks that do not fit put together.
  encodable() {
    const d = this.doc, F = this.F;
    const key = [...F].sort().join(',');
    if (this._enc && this._enc.doc === d && this._enc.key === key) return this._enc;
    const forms = d.forms.filter(f => F.has(f.id));
    const tuples = [];
    for (const c of d.combos.concat(this.decl)) if (c.formIds.some(f => F.has(f))) tuples.push(c.vals);
    const allForms = forms.length === d.forms.length;
    const whole = this.canAll() && forms.length > 0 && forms.every(f => f.declared_listed === true)
      && (allForms || d.combos.every(c => Array.isArray(c.decl_forms)));
    this._enc = { doc: d, key, tuples, whole, allForms, nForms: forms.length,
      placed: forms.every(f => !f.declared_unplaced), loose: forms.flatMap(f => f.declared_loose || []) };
    return this._enc;
  }
  // Every pick of one value per axis is encodable, known from the whole set. Pins and the PTX filter do not
  // narrow it; operand kinds do.
  orthogonal() {
    if (!this.doc.axes.length || this.menu) return null;
    const e = this.encodable();
    if (!e.whole || !e.placed) return null;
    const p = productOf(e.tuples);
    return p.full ? { ...p, allForms: e.allForms, nForms: e.nForms } : null;
  }
  // null when the set is not known whole.
  axisOrthoNow() {
    if (!this.doc.axes.length || this.menu) return null;
    const e = this.encodable();
    if (!e.whole || !e.placed) return null;
    if (!this._aorth || this._aorth.e !== e) this._aorth = { e, r: axisOrtho(e.tuples) };
    return this._aorth.r;
  }
  // Given the other pins (none under Show All Paths); null when the set is not known whole (nothing greys).
  coinFor(j, tok, pins = this.pins) {
    const e = this.encodable();
    if (!e.whole) return null;
    const key = (pins === this.pins ? '' : '*') + j + ':' + tok;
    if (!this._coin.has(key)) this._coin.set(key, coincident(e.tuples, j, tok, pins, e.loose));
    return this._coin.get(key);
  }
}
