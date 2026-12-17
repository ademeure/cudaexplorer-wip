// Atlas methods (atlas.js mixes them in): copy as inline SASS, operand edits, the word's bit flips.
import { el, regCount } from './base.js';
import { spellOperand, writeWindows } from './modsolve.js';
import { SENTINEL_RE, inlineCopy, parseRoute } from './route.js';
import { concreteLine, layWrites, parseWord, verdictOf, wordCopyText, wordHex, wordSource } from './compose.js';
import { BINDER_WIDTH_HELP, checkPart, editParts, firstReg, guardChoices, hexOf, hiddenOf, leftOut, leftOutFields, leftOutParts, makeEl,
  operandIn, partnerAtTop, printsReg, selectText, slotKinds, slotsDiff, spellParts, splitEdit, registerChoices, urSays } from './fields.js';

// The code of a studio door's refusal of a visitor on its preview (studio/cloud door_preview.py SIGN_IN_CODE). There a
// visitor may decode and assemble, but the builder (POST /api/modcombo_synth) is kept for people who sign in.
const PREVIEW_SIGN_IN = 'preview_sign_in';
// What the Encoding card says of a word that refusal kept from a visitor, in the words KernelScope's page uses for a read
// its preview does not hold (webui/preview.js QUIET). A status code or "did not answer" would read as a fault.
const NOT_IN_PREVIEW = 'not part of the preview';

export class AtlasEdit {
  // `.word 0x<32 hex>`, bit 127 first, as the Encoding card's Copy bits; as a block, in a __sass__ block that
  // names its SM (a raw row's bits mean nothing on another).
  paintCopyWord() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const box = this.copyWordEl;
    if (!box) return;
    const w = this.wordNow(true);
    const word = w && w.hex != null ? parseWord(w.hex) : null;
    const hex = word != null ? wordCopyText(word) : null;
    const text = hex == null ? null : this.copyStyle === 'block' ? `__sass__(arch(${this.arch})) {\n    .word ${hex}\n}` : `.word ${hex}`;
    const src = w ? wordSource(w, this.cur, this.form) : null;
    const pre = el('pre', { class: 'cb-wtext' + (text ? '' : ' pending'), tabindex: '0',
      'aria-label': text ? 'the raw bits to copy' : 'no bits yet', title: src ? src[1] : null },
    text || (w && w.error ? `no bits for ${this.cur.head}: ${w.error}` : 'building the bits…'));
    if (text) lifecycle.listen(pre, 'focus', () => selectText(pre));
    const btn = el('button', { class: 'at-btn cb-wcopy', disabled: !text,
      title: text ? `a __sass__ row of exactly these 128 bits: ${src ? src[0] : ''}` : null,
      onclick: e => {
        // A line changed at this click's press has its own word, maybe not built yet.
        const n = this.wordNow(true), wd = n && n.hex != null && !n.pending ? parseWord(n.hex) : null;
        if (wd == null) { this.copyFlash(e.currentTarget, 'building the bits…'); return; }
        const h = wordCopyText(wd);
        this.copyText(this.copyStyle === 'block' ? `__sass__(arch(${this.arch})) {\n    .word ${h}\n}` : `.word ${h}`, e.currentTarget, pre);
      } }, '❐ Copy bits');
    // Bits not assembled from the line on screen say whose they are.
    const note = src && w.from !== 'assembled' ? el('div', { class: 'cb-wnote' }, `bits: ${src[0]}${w.from === 'builder' ? ' (the builder\'s operands, not the line\'s)' : ''}`) : null;
    // An offline copy has no nvdisasm to read the assembled bits back, and a shared studio keeps it off (its own note).
    const unread = w && w.unread ? el('div', { class: 'cb-wnote' }, w.unreadNote || 'not read back through nvdisasm, which this copy does not have, so these bits are checked against our own decode only') : null;
    box.replaceChildren(el('div', { class: 'cb-wrow' }, pre, btn), note || '', unread || '');
  }
  refreshCopy() {
    if (this.copyEl && this.copyEl.isConnected) {
      const n = this.buildCopyBar();
      if (n) { this.copyEl.replaceWith(n); this.copyEl = n; }
    }
    this.emitState();
  }
  copyFlash(btn, words) {
    const lifecycle = this.lifecycle;
    const was = btn.textContent;
    btn.textContent = words;
    lifecycle.cancelTimeout(btn._t);
    btn._t = lifecycle.timeout(() => { btn.textContent = was; }, 1600);
  }
  async copyText(text, btn, pre) {
    const lifecycle = this.lifecycle;
    let ok = false;
    try { await navigator.clipboard.writeText(text);
    if (!lifecycle.alive) return; ok = true; } catch (_) {
    if (!lifecycle.alive) return;
      // A frame without clipboard-write: the selected text and the old command.
      try { selectText(pre); ok = document.execCommand('copy'); } catch (__) {
    if (!lifecycle.alive) return; ok = false; }
    }
    const was = btn.textContent;
    btn.textContent = ok ? '✓ Copied' : 'Select it and press Ctrl+C';
    btn.classList.toggle('done', ok);
    if (!ok) selectText(pre);
    lifecycle.cancelTimeout(btn._t);
    btn._t = lifecycle.timeout(() => { btn.textContent = was; btn.classList.remove('done'); }, 1600);
  }
  // Edits in place: per slot (the guard apart), under the operand-modifier choices. composed() layers them
  // on a read line before hostChosen; without one the sentence shows them (editText), so the copy, the host's
  // line and the word follow. Reset, Esc and any new page drop them.
  readApplies() {
    const rl = this.readLine;
    return !!(rl && !rl.away && this.op && rl.ops.has(this.op));
  }
  shownGuard() {
    if (this.guardEdit != null) return this.guardEdit;
    return this.readApplies() ? this.readLine.host.guard || '' : '';
  }
  // With no read line: the typed text under the reader's modifier choices; null when it does not fit the slot.
  editText(o) {
    const t = this.edits.get(o.label), ic = inlineCopy();
    if (t == null || !ic || !ic.tokenFits(t.replace(/\.reuse\b/g, ''), o.kind)) return null;
    return spellOperand(t, o.mods, md => (this.omActive(o, md) ? this.omPick(o, md) : null));
  }
  hiddenNow(o) {
    const comp = this.composed();
    if (comp ? comp.bySlot.has(o.label) || comp.dropped.some(d => d.slot === o.label) : this.editText(o) != null) return null;
    return hiddenOf(o, this.headToks());
  }
  // As if the reader had not set this operand, so choosing the value its field holds when left out takes the edit out again.
  hiddenBare(o) {
    const h = this.hiddenNow(o);
    if (h || !this.edits || !this.edits.has(o.label)) return h;
    if (this.readApplies() && this.readLine.host.slots.some(s => s.slot === o.label)) return null;
    return hiddenOf(o, this.headToks());
  }
  shownOperand(o) {
    const comp = this.composed(), hx = comp ? comp.bySlot.get(o.label) : null;
    return hx ? { text: hx.text, filled: hx.from === 'placeholder' } : { text: (this.shownTexts || {})[o.label] ?? '', filled: false };
  }
  // Modifier values the text prints become the chips' choices. Typing what already shows records nothing;
  // empty drops the edit. `quiet`: record only (the redraw under way draws it).
  setOperand(o, text, quiet = false) {
    const slot = o.label;
    if (!text) {
      if (!this.edits.has(slot)) return;
      this.edits.delete(slot);
    } else {
      const now = this.shownOperand(o);
      if (!this.edits.has(slot) && !now.filled && text === now.text) return;
      this.putOperand(o, text);
    }
    const value = text || this.readLine?.host?.slots.find(s => s.slot === slot)?.text;
    this.setEdit({ slots: [slot], values:{[slot]:value} }, true);
    if (quiet) return;
    this.moved();
    this.update();
  }
  putOperand(o, text) {
    const mods = (o.mods || []).filter(md => this.omNames(md).length > 1);
    const sp = splitEdit(text, mods, md => this.omDefault(o, md));
    this.edits.set(o.label, sp.base);
    for (const [md, v] of sp.picks) {
      const k = this.omKey(o, md);
      this.omSel.delete(k);
      if (v !== this.omDefault(o, md)) this.omSel.set(k, v);
    }
  }
  setGuard(g, quiet = false) {
    const base = this.readApplies() ? this.readLine.host.guard || '' : '';
    const next = g === base ? null : g;
    if (next === this.guardEdit) return;
    this.guardEdit = next;
    this.setEdit({ guard: true, guardValue:g }, true);
    if (quiet) return;
    this.moved();
    this.update();
  }
  // Click (or Enter / F2): the operand's parts in place, each a control (editParts). Enter or a click
  // elsewhere sets them once each checks; a value that does not fit says why and the field stays open until
  // it fits or Esc. The zero register remembers the number it replaced (zeroMemo). An operand with nothing a
  // field names (a binder) says so instead of opening. The token's own hover is off while it is open.
  // `whole`: the operand's text with the registers it leaves out (leftOutText), which opens a field over them too.
  startEdit(t, seed = null, whole = '') {
    const lifecycle = this.lifecycle;
    // The arrow keys only step a list (Chromium fires change on each ↑/↓ of a closed select); a pointer pick
    // or Enter sets it. On macOS ↓ opens the menu and changes nothing, so the mark lasts one event.
    const pickSets = (sel, set) => {
      let stepped = false;
      lifecycle.listen(sel, 'keydown', e => {
        if (!/^(Arrow|Page)|^(Home|End)$/.test(e.key)) return;
        stepped = true;
        lifecycle.timeout(() => { stepped = false; }, 0);
      });
      lifecycle.listen(sel, 'change', () => { if (!stepped) set(); });
    };
    const guard = !!t.dataset.guard, slot = t.dataset.slot;
    if (!guard && !(slot && this.form && this.form.operands.some(x => x.label === slot && !x.never))) return;
    const again = () => this.sentEl && this.sentEl.querySelector(guard ? '.at-line .at-tok[data-guard]' : `.at-line .at-tok.opnd[data-slot="${CSS.escape(slot)}"]`);
    // A field open elsewhere is set first; a refused one stays, with why.
    if (this.editing && !seed) {
      const ed = this.editing;
      if (ed.t === t) return;
      if (!ed.commit()) { ed.first.focus({ preventScroll: true }); return; }
    }
    // A field set at this click's press is drawn first, then this opens.
    if (this.redrawPending && !seed) this.update();
    if (!t.isConnected && !(t = again())) return;
    const o = slot && this.form ? this.form.operands.find(x => x.label === slot && !x.never) : null;
    if (!guard && !o) return;
    this.moved();
    this.closePop();
    this.tipOff();
    const tx = t.querySelector('.tx'), was = tx.textContent;
    const box = el('span', { class: 'at-ed', role: 'group', 'aria-label': guard ? 'the guard predicate' : `operand ${slot}` });
    const ctls = [], memo = [], regs = [], sets = [], boxes = [];
    const inline = this.readApplies() ? this.readLine.inline : null;
    let ep = null, say, first, sel = null, kindSel = null, ask = null, over = null, lead = null, text = '';
    if (guard) {
      const cur = this.shownGuard();
      const choices = guardChoices(cur, this.form && this.form.guard, inline);
      if (inline) {
        sel = el('input', {class:'at-edit at-inline-register', type:'text', value:cur,
          list:'at-guard', spellcheck:'false', 'aria-label':'the guard predicate'});
        box.append(sel, el('datalist', {id:'at-guard'}, choices.map(g => el('option', {value:g}))));
      } else {
        sel = el('select', { class: 'at-edit', 'aria-label': 'the guard predicate' },
          choices.map(g => el('option', { value: g, selected: g === cur }, g || 'none')));
        box.append(sel);
        pickSets(sel, () => commit(false, true));
      }
      first = sel;
      say = 'guard · pick one, or ↑↓ then Enter or a click elsewhere · Esc leaves it';
    } else {
      const now = this.shownOperand(o);
      // A left-out operand whose value the schema does not say starts from the form's spelling, values empty.
      const unsaid = !now.filled && (this.hiddenNow(o) || {}).value === null;
      const { ep: own, counts, ur } = this.partsOf(o, now.text, now.filled || unsaid);
      ep = this.shareParts(o, own, now.text);
      text = now.text;
      if (ep.editable && !now.filled && !unsaid && !inline) {
        if (seed) whole = seed.text === text ? seed.whole : '';
        over = w => leftOutParts(editParts(o, w, false, counts, this.headToks(), ur).parts, text);
        const parts = whole ? over(whole) : null;
        if (parts) {
          const at = ep.parts.find(p => p.t !== 'text');
          lead = parts.find(p => ['t', 'bank', 'n', 'v', 'zero'].every(k => p[k] === at[k]) && !leftOut(p));
          ep = this.reopenedParts(o, ep, parts, text);
        } else if (!whole && !seed) ask = this.leftOutText(o, text);
      }
      // The kinds this slot takes across the forms, never another; a pick moves the form (retype).
      const kinds = slotKinds(this.doc, slot);
      if (kinds.length > 1) {
        kindSel = el('select', { class: 'at-edit at-ed-kind', 'aria-label': `${o.label}: its type, one of the ${kinds.length} its forms take` },
          kinds.map(k => el('option', { value: k.kind, selected: k.kind === o.kind }, k.short)));
        pickSets(kindSel, () => commit(false, true));
      }
      if (!ep.editable && !kindSel) {
        const note = el('span', { class: 'at-edit-hint bad', role: 'status' }, ep.why);
        t.append(note);
        lifecycle.timeout(() => note.remove(), 2600);
        return;
      }
      if (!ep.editable) ep = { parts: [{ t: 'text', s: now.text }], editable: false, why: ep.why };
      // A lone register of the slot's own kind shows the list where its bank is (R ▾ 5).
      const lone = ep.parts.filter(p => p.t === 'reg').length === 1 && ep.parts.filter(p => p.t !== 'text').length === 1;
      // An operand of several register fields may open without those its text leaves out, so its parts go by bank.
      const many = (o.subs || []).filter(s => /^U?R$/.test(s.kind)).length > 1, nth = {};
      let k = 0, placed = false;
      // The focus goes to the first part, over left-out registers to the one that was first without them.
      const start = (p, e) => { if (!first && (!lead || p === lead)) first = e; };
      for (const p of ep.parts) {
        if (p.t === 'text') { box.append(el('span', { class: 'at-ed-t' }, p.s)); continue; }
        if (p.t === 'reg' && p.inline) {
          const id = `at-register-${slot}-${k++}`;
          const value = p.raw ?? (p.zero ? p.field.zero : p.n == null ? '' : p.bank + p.n);
          const input = el('input', {class:'at-edit at-inline-register', type:'text', value,
            list:id, spellcheck:'false', autocomplete:'off', 'aria-label':`${o.label}: ${p.bank} register`, title:BINDER_WIDTH_HELP});
          const choices = registerChoices(p, p.inline);
          const list = el('datalist', {id}, choices.map(v => el('option', {value:v})));
          box.append(input, list);
          ctls.push(() => input.value);
          regs.push(() => {
            const raw = input.value.trim();
            if (raw === p.field.zero) return null;
            const physical = new RegExp('^' + p.bank + '(\\d+)$').exec(raw);
            return physical ? +physical[1] : undefined;
          });
          sets.push(v => {input.value = v;});
          memo.push({key:this.zeroKey(o,k-1), box:()=>input.value});
          start(p, input);
        } else if (p.t === 'reg') {
          const f = p.field, key = this.zeroKey(o, many ? p.bank + (nth[p.bank] = (nth[p.bank] ?? -1) + 1) : k++);
          // On the zero register, the box holds the number it replaced.
          const back = p.zero ? this.zeroMemo.get(key) : null;
          const num = el('input', { class: 'at-edit num', type: 'number', min: String(firstReg(f)), max: String(f.max), step: '1', inputmode: 'numeric',
            value: p.zero ? (back != null ? String(back) : '') : p.n == null ? '' : String(p.n), disabled: !!p.zero,
            style: { width: `${String(f.max).length + 1}ch` }, 'aria-label': `${o.label}: ${p.bank} register number, ${firstReg(f)} to ${f.max}` });
          // A field whose all ones has no name (nozero) has no zero register to press.
          const z = f.zero ? el('button', { type: 'button', class: 'at-ed-z' + (p.zero ? ' on' : ''), 'aria-pressed': String(!!p.zero),
            'aria-label': `${f.zero}, the zero register` }, f.zero) : null, pressed = () => !!z && z.getAttribute('aria-pressed') === 'true';
          if (z) lifecycle.listen(z, 'click', () => {
            const on = !pressed();
            z.setAttribute('aria-pressed', String(on));
            z.classList.toggle('on', on);
            if (on) z.focus({ preventScroll: true });
            num.disabled = on;
            if (!on) num.focus({ preventScroll: true });
            if (hint.classList.contains('bad')) { hint.classList.remove('bad'); hint.textContent = say; place(); }
          });
          const here = kindSel && lone && p.bank === o.kind && !placed;
          if (here) placed = true;
          const bank = here ? kindSel : el('span', { class: 'bank' }, p.bank);
          box.append(el('span', { class: 'at-ed-reg', ...(leftOut(p) ? { title: `not printed while it is ${f.zero}` } : {}) }, bank, num, z));
          ctls.push(() => (pressed() ? f.zero : num.value));
          sets.push(v => {
            const on = !!z && v === f.zero;
            if (z) { z.setAttribute('aria-pressed', String(on)); z.classList.toggle('on', on); }
            num.disabled = on;
            if (!on) num.value = v;
          });
          memo.push({ key, box: () => num.value });
          boxes.push({ out: leftOut(p), get: () => num.value, set: v => { num.value = v; } });
          if (!leftOut(p)) {
            regs.push(() => (pressed() ? null : /^\d+$/.test(num.value.trim()) ? +num.value : undefined));
            start(p, p.zero ? z : num);
          }
        } else if (p.t === 'imm' || p.t === 'float') {
          const f = p.field;
          if (p.sep) box.append(el('span', { class: 'at-ed-t' }, '+'));
          const inp = el('input', { class: 'at-edit num', spellcheck: 'false', autocomplete: 'off', inputmode: p.t === 'imm' ? 'numeric' : 'decimal',
            value: p.t === 'float' ? p.s : p.v == null ? '' : hexOf(p.v),
            'aria-label': p.t === 'imm' ? `${o.label}: a whole number, ${hexOf(f.lo)} to ${hexOf(f.hi)}` : `${o.label}: a number` });
          const fit = () => { inp.style.width = `${Math.max(3, inp.value.length) + 1}ch`; };
          fit();
          lifecycle.listen(inp, 'input', fit);
          box.append(inp);
          ctls.push(() => inp.value);
          sets.push(v => { inp.value = v; fit(); });
          start(p, inp);
        } else if (p.t === 'enum') {
          const es = el('select', { class: 'at-edit', 'aria-label': `${o.label}: one of its ${p.values.length} values` },
            p.name == null ? el('option', { value: '', selected: true, disabled: true }, 'pick one…') : null,
            p.values.map(v => el('option', { value: v, selected: v === p.name }, v)));
          box.append(es);
          ctls.push(() => es.value);
          sets.push(v => { es.value = v; });
          start(p, es);
          // A table is the operand's one part: a pick sets it.
          pickSets(es, () => commit(false, true));
        }
      }
      if (kindSel && !placed) box.prepend(kindSel);
      first = first || kindSel;
      say = `${o.label} · ${o.kind_label || o.kind}${ep.editable ? '' : `: ${ep.why}`}${ep.moves ? ` · ${ep.moves} moves with it` : ''}${ep.kept ? ` · ${ep.kept}` : ''}`
        + `${kindSel ? ' · the list changes its type' : ''} · Enter or a click elsewhere sets it · Esc leaves it`
        + (ep.parts.some(p => p.t === 'reg') ? ' · ↑↓ step a register' : '');
    }
    const hint = el('span', { class: 'at-edit-hint', role: 'status' }, say);
    let untouched = () => false;
    const place = () => {
      hint.style.left = '';
      const b = this.sentEl.getBoundingClientRect(), r = hint.getBoundingClientRect();
      if (r.right > b.right - 8) hint.style.left = `${Math.min(0, b.right - 8 - r.right)}px`;
    };
    // true once set (or unchanged) and closed, false when refused. `quiet`: record only, for a redraw under
    // way. `stay`: the reader is still in the field, so a type change opens it again on the new form.
    const commit = (quiet = false, stay = false) => {
      if (this.editing !== ed) return true;
      if (untouched()) { this.endEdit(); return true; }
      if (guard) {
        const v = sel.value.trim();
        if (inline && v) {
          const bank = this.form?.guard === 'UP' ? 'UP' : 'P';
          const cls = bank === 'UP' ? 'UVP' : 'VP';
          if (!new RegExp(`^@!?(?:${bank}[0-6T]|${cls}\\d+|${cls}${globalThis.VregNames.REG_NAME})$`).test(v)) {
            hint.textContent = `Pick a ${bank} or ${cls} guard, or leave it empty`;
            hint.classList.add('bad'); place(); return false;
          }
        }
        this.endEdit();
        this.setGuard(v, quiet);
        return true;
      }
      // Another type: the form moves, a lone register's number with it where it fits.
      if (kindSel && kindSel.value !== o.kind) {
        const own = boxes.filter(b => !b.out);
        const why = this.retype(o, kindSel.value, regs.length === 1 ? regs[0]() : undefined, quiet, stay,
          own.length === 1 ? own[0].get() : undefined);
        if (!why) return true;
        hint.textContent = why;
        hint.classList.add('bad');
        place();
        return false;
      }
      if (!ep.editable) { this.endEdit(); return true; }
      const why = this.commitParts(o, ep.parts, ctls.map(read => read()), memo, quiet);
      if (!why) return true;
      hint.textContent = why;
      hint.classList.add('bad');
      place();
      return false;
    };
    // The token's hover would only repeat the hint.
    const title = t.getAttribute('title') ?? t.getAttribute('data-kstip');
    t.removeAttribute('title');
    t.removeAttribute('data-kstip');
    if (typeof window !== 'undefined' && window.KTooltips) window.KTooltips.hide();
    tx.replaceChildren(box);
    t.classList.add('editing');
    t.append(hint);
    // Which controls are of registers the text leaves out (`out`).
    const gone = ep ? ep.parts.filter(p => p.t !== 'text').map(leftOut) : [], out = gone.some(Boolean);
    const ed = this.editing = { t, tx, was, box, hint, title, first, commit,
      // What a redraw keeps of a refused field: its values as typed, the numbers behind zero registers, and why.
      seed: () => ({ arch: this.arch, op: this.op, slot, kind: o && o.kind, text, whole: out ? whole : '', why: hint.textContent,
        raw: ctls.map((read, i) => ({ out: !!gone[i], v: read() })), boxes: boxes.map(b => ({ out: b.out, v: b.get() })) }) };
    if (this.onEmbedEditing) this.onEmbedEditing(true);
    lifecycle.listen(box, 'input', () => {
      if (hint.classList.contains('bad')) { hint.classList.remove('bad'); hint.textContent = say; place(); }
    });
    lifecycle.listen(box, 'mousedown', e => { if (!e.target.closest('input, select, button')) e.preventDefault(); });
    lifecycle.listen(box, 'keydown', e => {
      if (e.key === 'Enter') {
        e.preventDefault();
        e.stopPropagation();
        commit(false, true);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        this.moved();
        this.endEdit();
        t.focus({ preventScroll: true });
      }
    });
    // A click elsewhere sets it, at the press before any click handler runs: without a redraw (the pressed
    // element stays, so its click lands and Copy reads the new line), drawn at pointerup or by the click.
    lifecycle.listen(box, 'focusout', e => {
      if (this.editing !== ed || (e.relatedTarget && box.contains(e.relatedTarget))) return;
      if (!this.pointerHeld) { commit(); return; }
      const was = this.baseKey();
      // The layout under the pointer must not move between press and release, or the click lands elsewhere.
      this.keepEditDom = true;
      let set;
      try { set = commit(true); } finally { this.keepEditDom = false; }
      if (!set) return;
      this.redrawPending = true;
      if (this.baseKey() !== was) {
        this.moved();
        this.emitState();
      }
    });
    // Over the left-out registers too once they are read, unless the reader has begun.
    if (ask) {
      let begun = false;
      for (const ev of ['pointerdown', 'click', 'keydown', 'input']) lifecycle.listen(box, ev, () => { begun = true; });
      ask.then(lifecycle.guard(w => {
        if (!w || begun || this.editing !== ed || this.pointerHeld || document.activeElement !== first || !over(w)) return;
        this.endEdit();
        this.startEdit(t, null, w);
      }), () => {});
    }
    // A refused field a redraw closed opens again as it was, not focused (the click went elsewhere); over another text it keeps
    // only what is printed.
    if (seed) {
      const raw = seed.raw.filter(x => out || !x.out), backs = seed.boxes.filter(x => out || !x.out);
      if (seed.kind === o.kind && raw.length === sets.length) {
        backs.forEach((x, i) => { if (boxes[i]) boxes[i].set(x.v); });
        raw.forEach((x, i) => sets[i](x.v));
      }
      hint.textContent = seed.why;
      hint.classList.add('bad');
      place();
      return;
    }
    const raw0 = JSON.stringify([kindSel ? kindSel.value : null, guard ? sel.value : ctls.map(read => read())]);
    untouched = () => JSON.stringify([kindSel ? kindSel.value : null, guard ? sel.value : ctls.map(read => read())]) === raw0;
    first.focus({ preventScroll: true });
    if (first.select) first.select();
    place();
  }
  // About to be drawn over: set without a redraw of its own. A refused value is never dropped: the field
  // reopens on the redrawn sentence (reopenEdit) until it fits or Esc.
  flushEdit() {
    const ed = this.editing;
    if (!ed || ed.commit(true)) return;
    this.reopen = ed.seed();
    this.endEdit();
  }
  reopenEdit() {
    const r = this.reopen;
    this.reopen = null;
    if (!r || r.arch !== this.arch || r.op !== this.op || !this.sentEl) return;
    const t = this.sentEl.querySelector(`.at-line .at-tok.opnd[data-slot="${CSS.escape(r.slot)}"]`);
    if (t) this.startEdit(t, r);
  }
  endEdit() {
    const e = this.editing;
    if (!e) return;
    this.editing = null;
    e.hint.remove();
    if (!this.keepEditDom) {
      e.tx.textContent = e.was;
      e.t.classList.remove('editing');
    }
    if (e.title != null && !e.t.hasAttribute('title')) e.t.setAttribute('title', e.title);
    // After the closing commit has sent its state: a host's Apply waits for both.
    if (this.onEmbedEditing) queueMicrotask(this.lifecycle.guard(() => { if (!this.editing && this.onEmbedEditing) this.onEmbedEditing(false); }));
    // A repair that landed while the field was open redraws once it closed (unless one opens next or the pointer is down).
    if (this.repairWaits) this.scheduleRedraw();
  }
  // Per page, operand and register part, whatever its file (by bank where the form has several): RZ on then
  // off gives R7 back, even after reopening the field; across a type change URZ off gives UR7.
  zeroKey(o, k) {
    if (!this.zeroMemo) this.zeroMemo = new Map();
    return `${this.arch}|${this.op}|${o.label}|${k}`;
  }
  // The host's Escape (embed `escape`): ends a refused operand field as the page's own Escape does, and
  // nothing more. True when one was open.
  hostEscape() {
    if (!this.editing) return false;
    this.moved();
    this.endEdit();
    return true;
  }
  // The inline line's binders and scratch, with what the width rule asks of the field: the head being edited, the
  // arch's mnemonics (an "or use DMUL" names one only where it exists) and the line's text (its scratch names).
  inlineContext() {
    const ctx = this.readLine.inline;
    return ctx && { ...ctx, opcode: this.cur ? String(this.cur.head || '') : '', row: this.readLine.text || '',
      roots: new Set(((this.index && this.index.ops) || []).map(o => String(o.mnemonic || '').split('.')[0])) };
  }
  syncEdit() {
    if (this.editing) this.editing.commit();
    if (this.redrawPending) this.update();
    return !!this.editing;
  }
  // `raw`: one value per control. Returns why they cannot stand (the field stays open), or null once set.
  // `memo`: per register part, its zeroKey and number box. `quiet`: no redraw (flushEdit).
  commitParts(o, parts, raw, memo = [], quiet = false) {
    const out = [];
    let k = 0, r0 = 0;
    for (const p of parts) {
      if (p.t === 'text') { out.push(p); continue; }
      const r = checkPart(p, raw[k++], o.label);
      if (!r.ok) return r.why;
      out.push(r.part);
    }
    const text = spellParts(out);
    const lock = this.lockstepEdit(o, out);
    if (lock && lock.why) return lock.why;
    // A left-out operand: the value its field holds keeps it out; one only a modifier prints is refused, naming the modifier.
    const hid = o.cond ? this.hiddenBare(o) : null;
    if (hid && hid.value != null && text === hid.value) {
      this.endEdit();
      if (lock) this.setOperand(lock.o, lock.text, true);
      this.setOperand(o, '', quiet);
      return null;
    }
    if (hid && hid.by === 'modifier') {
      const need = hid.need.split(' or ').map(t => t.replace(/^\./, ''));
      const ax = ((this.doc && this.doc.axes) || []).find(a => a.values.some(v => need.includes(v.tok)));
      const act = hid.off ? `take .${need.join(' and .')} off` : `pick ${hid.need}${ax ? ` (${ax.label})` : ''}`;
      return `${o.label}: ${this.cur.head} prints ${o.label} only ${hid.off ? 'without' : 'with'} ${hid.need}`
        + `${hid.value != null ? `, and holds ${hid.value} ${hid.off ? 'with' : 'without'} it` : ''}: ${act} to set it`;
    }
    // A modifier the head rules out would only wait behind its chip: say so instead.
    const mods = (o.mods || []).filter(md => this.omNames(md).length > 1);
    for (const [md, v] of splitEdit(text, mods, md => this.omDefault(o, md)).picks) {
      if (v !== this.omDefault(o, md) && this.omFits(o, md, v) === false) return `${o.label} ${this.omChoiceLabel(md, v)} is ${this.omRuledOut(md, v)}`;
    }
    for (const [i, p] of parts.entries()) {
      if (p.t !== 'reg') continue;
      const m = memo[r0++];
      if (!m || !out[i].zero) continue;
      const typed = m.box ? String(m.box() ?? '').trim() : '';
      const r = typed ? checkPart(p, typed, o.label) : null;
      const n = r && r.ok && !r.part.zero ? r.part.n : p.zero ? null : p.n;
      if (n != null) this.zeroMemo.set(m.key, n);
    }
    this.endEdit();
    if (lock) this.setOperand(lock.o, lock.text, true);
    this.setOperand(o, text, quiet);
    return null;
  }
  // The operand's parts as the sentence prints `text` (editParts), with its registers per bank as the sentence reads
  // it (with its modifiers) and the URs silicon has.
  partsOf(o, text, blank = false) {
    const rr = (this.shownRegs || {})[o.label] || o.regs || [];
    const counts = Object.fromEntries(['R', 'UR'].map(k => [k, regCount(rr.filter(e => e.kind === k))]));
    const us = (this.doc || {}).ur_silicon;
    const ur = us && us.max != null ? { max: us.max, says: urSays(us, this.arch) } : null;
    return { ep: editParts(o, text, blank, counts, this.headToks(), ur, this.readApplies() ? this.inlineContext() : null), counts, ur };
  }
  // The register of operand q that reads o's field (`lockstep`): {ep, at} where q prints it as a part this editor
  // types; false where q prints it otherwise (a pair whose field has no zero register, `???255`, a placeholder), or
  // may have left it out as its zero register (`top`, from partnerAtTop); null where q prints none (LDGSTS_1DAE's
  // direct form).
  partnerPart(q, o, top) {
    const qf = q.lockstep && q.lockstep.op === o.i ? q : (q.subs || []).find(s => s.lockstep && s.lockstep.op === o.i);
    // q is not on the line: no text, or left out by the form (a modifier, or other bits: LDGSTS_1DAE's desc operand on
    // sm_75 to sm_89, whose text is then its fill). Left out by its own field, the window they share, it prints once o
    // moves; and a q that reads the window but keeps that field as text (its own table, or fixed) is not set here.
    const now = this.shownOperand(q), gone = this.hiddenNow(q);
    if (!now.text || (gone && (gone.by === 'modifier' || (gone.by === 'other' && !(q.hidden || {}).self)))) return null;
    if (!qf || gone || now.filled) return false;
    const ep = this.partsOf(q, now.text).ep;
    const at = ep.editable && ep.parts.find(p => p.t === 'reg' && p.field.lockstep && p.field.lockstep.op === o.i);
    if (at) return { ep, at };
    // no such register on the line, where the line's word says q prints it only under a bit that is not so (`when`:
    // LDGSTS_1DAE's desc bank, which its direct form leaves out)
    const when = qf.lockstep.when;
    if (when && this.wordBit(when.bit) === 1 - when.value) return null;
    return top || (qf.nozero && now.text.includes('???')) || printsReg(qf.kind, now.text) ? false : null;
  }
  shareWhy(o, q) {
    return `${o.label} shares its field with ${q.label}: flip its bits in the Encoding card`;
  }
  // Bit b of the line's own word (assembled from it, or the Encoding card's bits), 0 or 1; null while it is not known,
  // and for the builder's or a witness's word, which may not be the line's.
  wordBit(b) {
    const w = this.wordNow(), own = w && !w.pending && !w.error && (w.from === 'assembled' || w.from === 'bits');
    const word = own ? parseWord(w.hex) : null;
    return word == null ? null : Number((word >> BigInt(b)) & 1n);
  }
  // A line read as inline SASS (binders such as UV0), from KernelScope or typed, which KernelScope's build judges.
  inlineLine() {
    return this.readApplies() && this.readLine.context === 'inline';
  }
  // A register whose field another operand prints too is set with it (lockstepEdit), and the hint names that operand
  // (`moves`). Where either cannot be typed here, that register stays text and the hint says why (`kept`: B shares its
  // field with A), or an operand left with nothing to set says so instead of opening. An inline line is set as typed:
  // KernelScope's build judges it.
  shareParts(o, ep, text) {
    const lf = o.lockstep ? o : (o.subs || []).find(s => s.lockstep);
    const q = lf && !this.inlineLine() && this.form.operands.find(x => x.i === lf.lockstep.op && !x.never);
    if (!q) return ep;
    const mine = ep.editable && ep.parts.find(p => p.t === 'reg' && p.field.lockstep);
    const theirs = mine ? this.partnerPart(q, o, partnerAtTop(mine)) : null;
    if (mine && theirs !== false) return theirs ? { ...ep, moves: q.label } : ep;
    if (!mine && !(lf.nozero && text.includes('???')) && !printsReg(lf.kind, text)) return ep;
    if (mine) Object.assign(mine, { t: 'text', s: mine.src });
    const why = this.shareWhy(o, q);
    return ep.editable && ep.parts.some(p => p.t !== 'text') ? { ...ep, kept: why } : { parts: [{ t: 'text', s: text }], editable: false, why };
  }
  // An operand reopened over the registers its text leaves out: the hint names the operand that moves with a left-out
  // register too (`[0x2]` beside B's URZ: B moves with it). Read on copies, so the boxes stay as they are.
  reopenedParts(o, ep, parts, text) {
    const back = this.shareParts(o, { parts: parts.map(p => ({ ...p })), editable: true }, text);
    return { parts, editable: true, moves: back.moves, kept: ep.kept };
  }
  // The other operand a set register shares its field with, set to match: {o, text}; {why} when its register cannot
  // take that value, or this editor cannot set it (shareParts); null when it prints none, or the register is as it was.
  lockstepEdit(o, parts) {
    const p = !this.inlineLine() && parts.find(x => x.t === 'reg' && x.field.lockstep);
    const q = p && (p.zero || p.n != null) && this.form.operands.find(x => x.i === p.field.lockstep.op && !x.never);
    if (!q) return null;
    // o's register as it was; none where o is a placeholder or left out, so that whatever it is set to is a change
    const own = this.shownOperand(o), off = own.filled || !!this.hiddenNow(o);
    const was = off ? null : this.partsOf(o, own.text).ep.parts.find(x => x.t === 'reg' && x.field.lockstep);
    if (!off && (was ? (p.zero ? was.zero : !was.zero && p.n === was.n) : p.zero)) return null;
    const pp = this.partnerPart(q, o, partnerAtTop(was));
    if (pp === false) return { why: this.shareWhy(o, q) };
    if (!pp) return null;
    const { ep, at } = pp, top = at.field.fieldMax + 1, n = p.zero ? top : p.n + p.field.lockstep.delta;
    // A number that puts the other at all ones, which the decoder prints as its zero register: the assembler refuses that
    // line (UR62 in sm_90a's 6-bit window, under desc's UR n+1), so those bits are the Encoding card's.
    if (!p.zero && n >= top) return { why: this.shareWhy(o, q) };
    const r = checkPart(at, p.zero && at.field.zero ? at.field.zero : String(n), q.label);
    if (!r.ok) return { why: `${o.label}: ${p.zero ? p.field.zero : p.bank + p.n} would set ${q.label} to ${at.bank}${n}, because they share a field, and ${r.why.slice(q.label.length + 2)}` };
    return { o: q, text: spellParts(ep.parts.map(x => (x === at ? r.part : x))) };
  }
  // The operand's text as it prints with register 0 in place of each RZ or URZ it leaves out (an address may leave out both),
  // '' where it leaves none out: the page's word decoded as it is and with those fields at 0.
  async leftOutText(o, text) {
    const lifecycle = this.lifecycle;
    if ((o.subs || []).length < 2) return '';
    let w = this.wordNow();
    if (w && w.pending) await w.built;
    if (!lifecycle.alive) return '';
    w = this.wordNow();
    const word = w && !w.pending && !w.error ? parseWord(w.hex) : null, fields = word == null ? [] : leftOutFields(o, text, word);
    if (!fields.length) return '';
    const hex = [w.hex, wordHex(fields.reduce((x, s) => writeWindows(x, s.bits, 0n), word))];
    const d = await this.postJSON('/api/decode_batch', { arch: this.arch, hex });
    if (!lifecycle.alive) return '';
    const [a, b] = (d && d.results) || [];
    return (a && b && a.sass && b.sass && operandIn(a.sass, b.sass, text)) || '';
  }
  // The Encoding card's word: assembled from the line when every slot is concrete, else the builder's word
  // for the combination with the operand-modifier writes laid on, else the form's certified witness with
  // them. A word the reader flipped stands instead while nothing else changes.
  baseKey() {
    const comp = this._comp && this._comp.v;
    return JSON.stringify([this.arch, this.op, this.form && this.form.vk, this.cur && this.cur.id, [...this.omSel],
      [...this.edits], this.guardEdit, this.readApplies() ? `${this.readSeq}|${this.readLine.text}` : null,
      comp && comp.settled && comp.check && comp.check.repaired ? comp.line : null]);
  }
  flipNow() {
    return this.flip && this.op && this.form && this.flip.key === this.baseKey() ? this.flip : null;
  }
  // With no read line, as nvdisasm would print it: an optional operand only when the reader typed it.
  atlasLine() {
    const f = this.form, c = this.cur, ic = inlineCopy();
    if (!f || !c || !ic) return null;
    const printed = ic.samplePrinted(f), out = [];
    f.operands.filter(o => !o.never).forEach((o, j) => {
      const e = this.editText(o), p = printed ? printed[j] : null;
      if (e == null && (o.cond || (printed && p == null))) return;
      out.push(e != null ? e : p != null && SENTINEL_RE.test(p.trim()) ? p.trim() : (this.shownTexts || {})[o.label] ?? '');
    });
    return [this.guardEdit || '', c.head, out.join(', ')].filter(Boolean).join(' ');
  }
  // The composed line's, else the sentence's.
  slotTexts() {
    const comp = this.composed(), out = new Map();
    if (comp) { for (const x of comp.operands) out.set(x.slot, x.text); return out; }
    for (const o of (this.form && this.form.operands) || []) {
      if (o.never) continue;
      const e = this.editText(o);
      if (e == null && o.cond) continue;
      const t = e != null ? e : (this.shownTexts || {})[o.label];
      if (t) out.set(o.label, t);
    }
    return out;
  }
  // Words for a UR group whose last register is past ur_silicon, else null. The assembler's ur_range
  // advisory reads only a group's first register, so a UR79 pair (UIMAD.WIDE.U32.X's D) passes there.
  urOverrun(texts) {
    const max = ((this.doc || {}).ur_silicon || {}).max;
    if (max == null || !this.form) return null;
    for (const o of this.form.operands) {
      const t = texts.get(o.label);
      if (!t) continue;
      const toks = [...String(t).matchAll(/(?<![\w$])UR(\d+)(?![\w])/g)];
      // Several URs in one slot (an address) are one register each; one UR spans the slot's count.
      const n = toks.length === 1 ? Math.max(1, regCount(((this.shownRegs || {})[o.label] || o.regs || []).filter(e => e.kind === 'UR'))) : 1;
      for (const m of toks) {
        const last = +m[1] + n - 1;
        if (last > max) {
          const u = urSays(this.doc.ur_silicon, this.arch);
          return `${o.label}: UR${m[1]}${n > 1 ? ` to UR${last}` : ''} runs past UR${max}, the last uniform register ${u.who}${u.where}: ${u.tail}`;
        }
      }
    }
    return null;
  }
  wordSource() {
    const comp = this.composed();
    const line = comp ? (comp.operands.some(x => x.from === 'placeholder') ? null : comp.line) : this.atlasLine();
    const src = { line: concreteLine(line, this.inlineLine()) ? line : null, mods: this.cur.vals.filter(Boolean).join(','), writes: this.opWrites() };
    src.urPast = src.line ? this.urOverrun(this.slotTexts()) : null;
    src.key = JSON.stringify([this.arch, this.form.vk, src.line, src.mods, src.writes]);
    return src;
  }
  // `build` starts building one: only a drawn Encoding card asks, so a folded embed card costs no request.
  wordNow(build = false) {
    if (this.opts?.referenceOnly || !this.op || !this.doc || !this.form || !this.cur) return null;
    const fl = this.flipNow();
    if (fl) return fl;
    const src = this.wordSource();
    return this.words.get(src.key) || (build ? this.buildWord(src) : null);
  }
  // The reader may have signed in elsewhere (another tab) since the builder refused them as a visitor, so back on this
  // tab the refusal and the refused lines it left without a word are forgotten, and the next card drawn asks the
  // builder again. A line the form's witness gave a word keeps it, since its card shows those bits and flips them.
  // Nothing is asked here, so a visitor's tab that comes back costs the door nothing.
  forgetPreviewRefusal() {
    if (!this.builderNeedsSignIn) return;
    this.builderNeedsSignIn = false;
    for (const [key, rec] of this.words) {
      if (rec.hex == null && rec.why && rec.why.includes(NOT_IN_PREVIEW)) this.words.delete(key);
    }
  }
  async postJSON(path, body) {
    const lifecycle = this.lifecycle;
    const r = await lifecycle.fetch(this.api + path, { method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body), signal: AbortSignal.timeout(15000) });
    if (!lifecycle.alive) return;
    if (!r.ok) {
      // A refusal that names itself carries its `code` on, so the caller tells it apart by that and not by the status
      // (a gateway with a Basic login sends the door's 401 on as a 403, with the same body).
      const said = await r.json().catch(() => null);
      if (!lifecycle.alive) return;
      throw Object.assign(new Error(`${r.status} ${r.statusText}`), { code: said && typeof said.code === 'string' ? said.code : null });
    }
    return r.json();
  }
  buildWord(src) {
    const lifecycle = this.lifecycle;
    const rec = { pending: true };
    this.words.set(src.key, rec);
    if (this.words.size > 48) this.words.delete(this.words.keys().next().value);
    const arch = this.arch, f = this.form;
    const fail = (e, what) => `${what} did not answer (${(e && e.message) || e})`;
    const refuse = (why, by) => {
      Object.assign(rec, { error: `the line is refused: ${why}`, refused: by, pending: false, why: [why] });
      if (this.words.get(src.key) === rec) this.wordLanded(src.key);
    };
    rec.built = (async () => {
      const why = [];
      let got = null;
      if (src.urPast) return refuse(src.urPast, 'the atlas');
      if (src.line) {
        try {
          // The line check may have asked already (assembleLine).
          const r = this.assembled.get(this.asmKey(arch, src.line)) || await this.postJSON('/api/assemble', this.asmBody(arch, src.line));
    if (!lifecycle.alive) return;
          // A line the check refuses (an assembler guard, a UR past silicon) has no word, nor another in its place.
          const refused = r && r.ok && r.ur_range ? verdictOf(r).why : r && !r.ok && r.kind === 'refused' ? verdictOf(r).why : null;
          if (refused) return refuse(refused, r.ok ? 'the atlas' : 'the assembler');
          const w = r && r.ok ? parseWord(r.ic_hex) : null;
          // A word of another form would be drawn on this form's fields.
          if (w != null && r.vk === f.vk) got = { hex: wordHex(w), from: 'assembled', text: r.sass || null,
            unread: r.oracle_checked === false, unreadNote: r.off_note || null };
          // A shared studio keeps nvdisasm off ({off: true}): its sentence, not a refusal of the line.
          else why.push(r && r.ok ? `the line assembles to ${r.vk}` : r && r.off === true ? r.error
            : `the assembler refuses the line: ${(r && r.error) || 'no reason given'}`);
        } catch (e) { why.push(fail(e, 'the assembler')); }
      }
      // On a studio's preview the door refuses a visitor the builder (PREVIEW_SIGN_IN), so the card says the word is not
      // part of the preview, never "the builder did not answer (401 Unauthorized)". The refusal holds until the tab is
      // shown again (forgetPreviewRefusal), so the builder is not asked again meanwhile and the browser logs one 401,
      // not one per line: the first cannot be foreseen, because nothing tells the viewer's page whether its reader
      // signed in.
      if (!got && this.builderNeedsSignIn) {
        await null;               // lands once the card that asked is drawn, as an answer would, never inside its drawing
        if (!lifecycle.alive) return;
        why.push(NOT_IN_PREVIEW);
      } else if (!got) {
        try {
          const r = await this.postJSON('/api/modcombo_synth', { arch, vk: f.vk, mods: src.mods, oracle: false });
    if (!lifecycle.alive) return;
          const w = r && r.ok && r.verdict === 'routed' ? parseWord(r.ic_hex) : null;
          if (w != null) got = { hex: wordHex(layWrites(w, src.writes)), from: 'builder', text: r.text || null };
          else why.push(`the builder cannot encode it: ${!r || !r.ok ? (r && r.error) || 'refused' : r.verdict + (r.reason ? ', ' + r.reason : '')}`);
        } catch (e) {
          if (e && e.code === PREVIEW_SIGN_IN) {
            this.builderNeedsSignIn = true;
            why.push(NOT_IN_PREVIEW);
          } else why.push(fail(e, 'the builder'));
        }
      }
      // The form's certified witness is a true word of the form, named as such under the card, so it stands in for the
      // builder's word on a preview as it does when the builder fails.
      if (!got && parseWord(f.witness_hex) != null) got = { hex: wordHex(layWrites(parseWord(f.witness_hex), src.writes)), from: 'witness' };
      Object.assign(rec, got || { error: why.join('; ') || 'no word for this form' }, { pending: false, why });
      if (this.words.get(src.key) === rec) this.wordLanded(src.key);
    })();
    return rec;
  }
  wordLanded(key) {
    if (!this.op || !this.form || !this.cur || this.flipNow() || this.wordSource().key !== key) return;
    if (this.cards && this.cards.encoding) this.keepScroll(() => this.renderEncoding());
    if (this.copyWordEl && this.copyWordEl.isConnected) this.paintCopyWord();
    // While another page loads, the form and the picks are still the old one's.
    if (this.pageStands()) this.pushState(false);
    this.emitState();
  }
  snapshot() {
    const fl = this.flipNow();
    return { arch: this.arch, op: this.op, pins: new Map(this.pins), opPins: new Map(this.opPins), omSel: new Map(this.omSel),
      sel: this.sel, formSel: this.formSel, formUnset: this.formUnset, ptxPin: this.ptxPin, ptxPinMode: this.ptxPinMode, ptxHead: this.ptxHead, sizing: this.sizing,
      edits: new Map(this.edits), guardEdit: this.guardEdit, flip: fl && !fl.pending ? fl : null,
      rl: this.readLine, readOps: this.readLine ? new Set(this.readLine.ops) : null };
  }
  async flipBit(b) {
    const w = this.wordNow();
    if (!w || w.hex == null || w.pending || !(b >= 0 && b < 128)) return;
    // A check pending may still repair the line under the word.
    if (this.checkPending()) return;
    this.moved();
    return this.setBits(wordHex(parseWord(w.hex) ^ (1n << BigInt(b))), w, { bit: b });
  }
  // The page's word set elsewhere (`by`: the Encoding lab, the address), unless the page already shows it, which a word
  // still being built may turn out to do; the reader moving on drops it. Bits no reader set (`untouched`) leave alone a
  // line that has no word of its own.
  landWord(word) {
    if (!word) return;
    const w = this.wordNow(), has = w && w.hex != null;
    if (w && w.pending && !has) {
      this.holdWord(word, this.baseKey());
      w.built.then(this.lifecycle.guard(() => {
        if (this.heldWord !== word) return;
        if (this.wordNow() === w) this.landWord(word); else this.dropWord();
      }));
      return;
    }
    this.holdWord(null);
    if (has ? w.hex === word.hex || (word.untouched && w.from === 'witness') : word.untouched) this.dropWord();
    else this.setBits(word.hex, has ? w : null, { by: word.by, vk: word.vk });
  }
  holdWord(word, key = null) {
    this.heldWord = word;
    this.heldKey = key;
  }
  // The word waiting to land; a pick of the reader's lets it go.
  heldNow() {
    if (this.heldKey != null && this.heldKey !== this.baseKey()) this.holdWord(null);
    return this.heldWord;
  }
  dropWord() {
    this.holdWord(null);
    this.pushState(false);
  }
  // Decodes the new word beside the old one `w` (/api/decode_batch). If it decodes, both are read with their bytes
  // (the bytes choose the form) and the atlas follows the new one; operands it prints differently take its text, so
  // the host's line follows. If not, the card says so and the word stays. The last one can be undone.
  setBits(hex, w, how) {
    const own = w && w.from === 'bits';
    const f = this.flip = { key: this.baseKey(), hex, from: 'bits', ...how, pending: true, base: own ? w.base : w && w.hex,
      ctl: !w || (parseWord(hex) ^ parseWord(w.hex)) >> 105n !== 0n || !!(own && w.ctl), undo: this.snapshot() };
    f.built = this.readBits(f, w, ++this.flipSeq);
    this.paintWord();
    this.pushState(!how.by);
    return f.built;
  }
  async readBits(f, w, seq) {
    const lifecycle = this.lifecycle;
    // A newer flip, an undo, the reset or any change of pick or page lets the flip go (a popover does not).
    const arch = this.arch, stale = () => {
      const gone = seq !== this.flipSeq || this.flip !== f || f.key !== this.baseKey();
      if (gone && this.flip === f) this.flip = null;
      return gone;
    };
    const bad = why => { f.pending = false; f.error = why; this.paintWord(); this.pushState(false); this.emitState(); };
    // Against the word the flips started from when the old word decodes to nothing, so a host's binders
    // never all count as changed.
    const baseHex = w && w.from === 'bits' && w.base && w.base !== w.hex ? w.base : null;
    try {
      const d = await this.postJSON('/api/decode_batch', { arch, hex: [w && w.hex, f.hex, baseHex].filter(Boolean) });
    if (!lifecycle.alive) return;
      if (stale()) return;
      const [ra, rb, rc] = [...(w ? [] : [null]), ...((d && d.results) || [])];
      if (!rb || !rb.ok || !rb.matched || !rb.sass) { bad(rb && rb.error ? rb.error : `no instruction of ${arch} has these bits`); return; }
      f.text = rb.sass.replace(/\s*;\s*$/, '');
      f.same = !!(ra && ra.matched && ra.sass === rb.sass);
      const was = ra && ra.matched && ra.sass ? [ra.sass, w.hex] : rc && rc.matched && rc.sass ? [rc.sass, baseHex] : null;
      const [A, B] = await Promise.all([was ? this.resolveLine(was[0], { arch, ic: was[1] }).catch(lifecycle.guard(() => null)) : null,
        this.resolveLine(rb.sass, { arch, ic: f.hex })]);
    if (!lifecycle.alive) return;
      if (stale()) return;
      if (!B.target) { bad(`they print ${f.text}, which the atlas cannot open`); return; }
      f.pending = false;
      f.vk = null;
      this.landFlip(f, A, B);
    } catch (e) {
    if (!lifecycle.alive) return;
      if (!stale()) bad(`could not read them: ${e.message}`);
    }
  }
  // In place on the same instruction, else through a navigation that lands it (pendingEdit).
  landFlip(f, A, B) {
    const t = B.target, p = parseRoute(B.route), read = this.readApplies();
    const gB = (B.written && B.written.guard) || '', gA = A ? (A.written && A.written.guard) || '' : null;
    const land = { arch: p.arch, op: p.op, flip: f, om: new Map(this.omSel),
      // With a read line only what the bits changed moves.
      edits: read && A ? slotsDiff(A.target, t) : slotsDiff(null, t),
      prev: read ? new Map(this.edits) : new Map(),
      guard: read ? (A && gA === gB ? this.guardEdit : gB) : gB || null };
      // show keeps a line only on its own mnemonic; undo takes it back.
    if (read && !this.readLine.ops.has(t.op)) {
      this.readLine.ops.add(t.op);
      Object.assign(land, { rl: this.readLine, added: t.op });
    }
    if (p.arch === this.arch && p.op === this.op) {
      // In place, the Modifiers card keeps how the reader looks at it.
      const view = { flowView: this.flowView, focusAxis: this.focusAxis, colorBy: this.colorBy, sizing: this.sizing };
      this.applyRouteState({ pins: p.pins, ops: p.ops, form: p.form, hyp: p.hyp }, land);
      if (p.hyp) delete view.sizing;
      Object.assign(this, view);
      this.update({ landed: true });
    } else {
      this.pendingEdit = Object.assign(land, { nav: this.navSeq });
      // Bits set elsewhere never were this instruction's, so the page they open takes its place in the history.
      this.navigate({ arch: p.arch, op: p.op, pins: p.pins, ops: p.ops, form: p.form, hyp: p.hyp, replace: !!f.by });
    }
  }
  applyLand(pe) {
    // A decoded bit change (or its Undo) is a completed instruction edit too.
    // Set this on landing, including a landing on another mnemonic's page.
    if (pe.restore) {
      const s = pe.restore;
      Object.assign(this, { pins: new Map(s.pins), opPins: new Map(s.opPins), omSel: new Map(s.omSel), sel: s.sel, formSel: s.formSel, formUnset: !!s.formUnset,
        ptxPin: s.ptxPin, ptxPinMode: s.ptxPinMode || null, ptxHead: s.ptxHead, sizing: s.sizing, edits: new Map(s.edits), guardEdit: s.guardEdit, flip: s.flip });
      if (s.rl && s.rl === this.readLine) this.readLine.ops = new Set(s.readOps);
      this.setEdit({ all: true }, true);
      return;
    }
    this.derive();
    const labels = new Set(this.form.operands.filter(o => !o.never).map(o => o.label));
    const slotOf = k => k.slice(0, k.indexOf(':'));
    // The reader's modifier choices stay, except on the operands the new bits print.
    for (const [k, v] of pe.om) if (labels.has(slotOf(k)) && !pe.edits.has(slotOf(k))) this.omSel.set(k, v);
    for (const [s, t] of pe.prev) if (labels.has(s)) this.edits.set(s, t);
    for (const [slot, text] of pe.edits) {
      const o = this.form.operands.find(x => x.label === slot && !x.never);
      if (o) this.putOperand(o, text);
    }
    this.guardEdit = pe.guard;
    pe.flip.key = null;
    this.flip = pe.flip;
    this.setEdit({ all: true }, true);
  }
  undoFlip() {
    const f = this.flipNow(), s = f && f.undo;
    if (!s) return;
    this.moved();
    ++this.flipSeq;
    if (s.arch === this.arch && s.op === this.op) {
      this.applyLand({ restore: s });
      this.update();
    } else {
      this.pendingEdit = { arch: s.arch, op: s.op, restore: s, nav: this.navSeq };
      this.navigate({ arch: s.arch, op: s.op });
    }
  }
  paintWord() {
    if (this.cards && this.cards.encoding) this.keepScroll(() => this.renderEncoding());
    this.paintReset();
  }
}
