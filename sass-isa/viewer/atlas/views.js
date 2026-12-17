// Atlas methods (atlas.js mixes them in): the PTX, Registers, Encoding and Examples cards, and the map.
import { CONTROL_ORDER, CONTROL_SHORT, CTL_OPEN_KEY, DF_SIDES_MIN, DIR_COLORS, GROUP_HUES, NO_GROUP_HUE, ROLE_COLORS,
  ROLE_RANK, clamp, ctlColor, el, esc, fmtFull, fmtN, fmtPct, mix, prettyOperand, regCells, regCount,
  regWidthRange, store, sv, widthWords } from './base.js';
import { ASK_TIMEOUT_MS, NO_CATEGORY, NO_PIPE, askPipes, compareGroups, forgetFailedPipes, groupOf, pipesArrived,
  pipesNote, pipesNow } from '../app/groups.js';
import { agreedBits, commonDotPrefix, ellipsize, packLines } from './modsolve.js';
import { alignRows, bridgeFocus, bridgeStep, ptxFilter, ptxOrder, ptxPick, textMeasurer } from './graph.js';
import { parseWord, wordCopyText, wordSource } from './compose.js';
import { makeEl } from './fields.js';

// The map's grouping, its own and apart from the viewer's list: 'nvidia' (the default) or 'pipe'. Read from storage once
// per page and kept in memory after, so a pick holds where storage refuses writes, and another tab's pick cannot turn
// a map that waits for its pipes.
const MAP_GROUP_KEY = 'atlas.mapGroup';
let mapGroupNow = null;
const mapGroup = () => (mapGroupNow ??= store(MAP_GROUP_KEY) === 'pipe' ? 'pipe' : 'nvidia');

export class AtlasViews {
  ptxModeEff() {
    if (this.ptxMode) return this.ptxMode;
    if (this.ptxPin && this.ptxPinMode) return this.ptxPinMode;
    if (this.ptxFell && !this.ptxPin) return 'corpus';
    const anyExact = this.doc.combos.some(c => c.ptx && c.ptx.oracle && c.ptx.oracle.length);
    return anyExact ? 'exact' : 'corpus';
  }
  // Embed: where "compiles to it" would draw nothing and "shares source lines" has links, the bridge opens
  // on those at once with a sentence saying why (a narrow pane's reader would miss the switch). null once
  // the reader chose a mode or pinned a PTX. renderPtx sets this.ptxFell at the card's own threshold.
  ptxFallback() {
    if (!this.opts.embed || this.ptxMode || this.ptxPin || !this.doc) return null;
    if (!this.doc.combos.some(c => c.ptx && c.ptx.oracle && c.ptx.oracle.length)) return null;
    const full = this.isFull('ptx');
    const fc = this.ptxHead ? this.comboById[this.ptxHead] : null;
    // As renderPtxMain: a focused head draws when it has links, the heads in view when any has.
    const draws = mode => {
      const { linked } = this.ptxBridge(mode, full ? 0 : 0.02, fc && fc.id);
      return fc ? linked.includes(fc) : linked.length > 0;
    };
    if (draws('exact') || !draws('corpus')) return null;
    const seen = this.act.filter(c => !c.decl);
    const who = fc ? fc.head : seen.length === 1 ? seen[0].head : 'these heads';
    return `No single PTX instruction lowers to ${who} in the ptxas oracle.`;
  }
  // Per head, its oracle lowerings (the shortest per PTX) or its corpus links at least `floor` strong (all
  // for the focused head `keep`). A head with no link in this mode is listed apart (`bare`).
  ptxBridge(mode, floor, keep = null) {
    const linked = [], bare = [], links = [];
    let weak = 0;
    for (const c of this.act) {
      if (c.decl || !c.ptx) continue;
      const own = [];
      if (mode === 'exact') {
        const best = new Map();
        for (const x of c.ptx.oracle || []) if (!best.has(x.ptx) || best.get(x.ptx).n_sass > x.n_sass) best.set(x.ptx, x);
        for (const x of best.values()) own.push({ c: c.id, p: x.ptx, s: 1 / x.n_sass, x });
      } else {
        for (const x of c.ptx.corpus || []) {
          if (x.strength >= floor || c.id === keep) own.push({ c: c.id, p: x.ptx, s: x.strength, x });
          else weak++;
        }
      }
      (own.length ? linked : bare).push(c);
      links.push(...own);
    }
    return { linked, bare, links, weak };
  }
  // Compact: the nine most common heads and the twelve PTX that matter most to them. Full screen: every
  // head and PTX, a filter, and the current head's whole list beside the graph.
  renderPtx() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const card = this.cards.ptx;
    const body = card.body;
    const full = this.isFull('ptx');
    // A resize redraws twice in one tick: the filter field comes back, caret and all, after the last.
    const old = body.querySelector('.px-q');
    if (old && document.activeElement === old) this.ptxTyping = [old.selectionStart, old.selectionEnd];
    body.replaceChildren();
    this.ptxFell = this.folded.has('ptx') ? null : this.ptxFallback();
    const mode = this.ptxModeEff();
    const bar = el('div', { class: 'px-bar' }, el('div', { class: 'at-seg' },
      [['exact', 'compiles to it'], ['corpus', 'shares source lines']].map(([k, label]) =>
        el('button', { class: mode === k ? 'on' : '', title: k === 'exact' ? 'ptxas lowerings of single PTX instructions (exact)' : 'Historical compiler line mappings. Several instructions can share the same line.',
          onclick: () => this.setPtxMode(k) }, label))));
    if (full) {
      const q = el('input', { class: 'px-q', type: 'search', placeholder: 'filter PTX or heads…', value: this.ptxQuery || '',
        spellcheck: 'false', autocomplete: 'off', 'aria-label': 'filter PTX or heads' });
      this.bindPtxQuery(q);
      bar.append(q);
      if (this.ptxTyping) {
        queueMicrotask(this.lifecycle.guard(() => {
          const now = this.ptxTyping && this.cards.ptx && this.cards.ptx.body.querySelector('.px-q');
          if (now) { now.focus({ preventScroll: true }); now.setSelectionRange(...this.ptxTyping); }
          this.ptxTyping = null;
        }));
      }
    }
    const chip = this.ptxFocusChip(mode);
    if (chip) bar.append(chip);
    body.append(bar);
    // The embed fell back to shared lines by itself: the empty mode's sentence says why.
    if (this.ptxFell && mode === 'corpus') {
      body.append(el('div', { class: 'px-fell', role: 'note' }, el('b', null, this.ptxFell),
        ' So this shows the PTX on the same source lines instead: co-attribution, not a lowering.'));
    }
    card.sub.textContent = mode === 'exact' ? 'ptxas lowerings · exact' : 'lineinfo co-attribution · noisy';
    this.ptxMain = el('div', { class: 'px-main' + (full ? ' full' : '') });
    body.append(this.ptxMain);
    this.renderPtxMain();
  }
  // A PTX pin (the filter bar shows it too) or a head, with the way back out.
  ptxFocusChip(mode) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const c = this.ptxHead ? this.comboById[this.ptxHead] : null;
    if (!this.ptxPin && !c) return null;
    const [what, name, color, off] = this.ptxPin
      ? [mode === 'exact' ? 'compiles from' : 'shares lines with', this.ptxPin, '#3fe0d0', () => this.pinPtx(this.ptxPin)]
      : [mode === 'exact' ? 'compiles to' : 'shares lines with', c.head, '#76ff03', () => this.unfocusHead()];
    return el('span', { class: 'at-filter px-focus', style: { '--ax': color } },
      el('span', { class: 'faint' }, what), el('span', { class: 'k' }, name),
      this.crossLink(this.ptxPin ? { ptx: this.ptxPin } : { head: c.head }),
      el('button', { 'aria-label': `${this.ptxPin ? 'unpin' : 'stop focusing on'} ${name}`, onclick: off }, '×'));
  }
  renderPtxMain() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const d = this.doc, main = this.ptxMain, full = this.isFull('ptx');
    if (!main) return;
    main.replaceChildren();
    const mode = this.ptxModeEff();
    // A focused head keeps the bridge to it, its PTX (weak ones too) and the heads those PTX become.
    const fc = this.ptxHead ? this.comboById[this.ptxHead] : null;
    const { linked, bare, links, weak } = this.ptxBridge(mode, full ? 0 : 0.02, fc && fc.id);
    const focus = fc ? bridgeFocus(linked.map(c => c.id), links, fc.id, full ? Infinity : 12, full ? Infinity : 9) : null;
    let heads, L, ptxs, nPtx, nHeads;
    if (fc) {
      const keepH = new Set(focus ? focus.heads : []), keepP0 = new Set(focus ? focus.ptxs : []);
      heads = linked.filter(c => keepH.has(c.id));
      L = links.filter(l => keepH.has(l.c) && keepP0.has(l.p));
      ptxs = focus ? focus.ptxs : [];
      nPtx = focus ? focus.nPtx : 0;
      nHeads = focus ? focus.nHeads : 0;
    } else {
      heads = full ? linked : linked.slice(0, 9);
      if (!full && this.cur && linked.includes(this.cur) && !heads.includes(this.cur)) heads = [...heads.slice(0, 8), this.cur];
      const hs0 = new Set(heads.map(c => c.id));
      L = links.filter(l => hs0.has(l.c));
      const ptxW = new Map();
      for (const l of L) ptxW.set(l.p, (ptxW.get(l.p) || 0) + l.s);
      nPtx = ptxW.size;
      nHeads = linked.length;
      ptxs = full ? [...ptxW.keys()] : ptxPick(heads.map(c => c.id), L, 12);
    }
    // For each head's tooltip: what its evidence holds, drawn or not.
    const nOf = new Map(heads.map(c => [c.id, mode === 'exact'
      ? new Set((c.ptx.oracle || []).map(x => x.ptx)).size : (c.ptx.corpus || []).length]));
    const q = full ? (this.ptxQuery || '').trim() : '';
    if (q) L = ptxFilter(L, id => this.comboById[id].head, q);
    const keepP = new Set(ptxs);
    L = L.filter(l => keepP.has(l.p));
    const hs = new Set(L.map(l => l.c));
    heads = heads.filter(c => hs.has(c.id));
    const usedP = new Set(L.map(l => l.p));
    ptxs = ptxOrder(ptxs.filter(p => usedP.has(p)), L, new Map(heads.map((c, i) => [c.id, i])));
    const side = full && main.clientWidth >= 1000;
    main.classList.toggle('side', side);
    const gcol = el('div', { class: 'px-gcol' }), dcol = el('div', { class: 'px-dcol' });
    if (full && !side) main.append(dcol, gcol);
    else main.append(gcol, dcol);
    if (full) {
      gcol.append(el('div', { class: 'px-count' }, q
        ? `${heads.length} of ${nHeads} heads · ${ptxs.length} of ${nPtx} PTX match “${q}”`
        : `${heads.length} head${heads.length === 1 ? '' : 's'} · ${ptxs.length} PTX · ${L.length} link${L.length === 1 ? '' : 's'}`));
    }
    if (!heads.length || !L.length) {
      gcol.append(el('div', { class: 'empty' }, q ? `Nothing here matches “${q}”.` : fc
        ? (mode === 'exact' ? `No single PTX instruction lowers to ${fc.head} in the ptxas oracle. Try “shares source lines”.`
          : `No corpus co-attribution for ${fc.head}${!full && weak ? ' strong enough to draw here' : ''}.`)
        : mode === 'exact'
          ? 'No single PTX instruction lowers to these heads in the ptxas oracle. Try “shares source lines”.'
          : 'No corpus co-attribution for these heads.'));
    } else {
      gcol.append(this.ptxGraph(heads, ptxs, L, gcol.clientWidth || main.clientWidth, mode, nOf));
    }
    if (!full) {
      const more = [];
      if (nHeads > heads.length) more.push(`${heads.length} of ${nHeads} heads`);
      if (nPtx > ptxs.length) more.push(`${ptxs.length} of ${nPtx} PTX`);
      if (weak && !fc) more.push(`${weak} weak link${weak === 1 ? '' : 's'} left out`);
      if (more.length) {
        gcol.append(el('div', { class: 'px-more' }, el('span', null, more.join(' · ')),
          el('button', { class: 'at-btn', title: fc ? `every PTX of ${fc.head} and every head they become, full screen` : 'every head in view and every PTX, full screen',
            onclick: () => this.openFullscreen('ptx') }, 'see all ⤢')));
      }
    } else if (bare.length && !q && !fc) {
      gcol.append(el('div', { class: 'px-bare' },
        el('span', { class: 'faint' }, mode === 'exact' ? 'no single-instruction lowering in the oracle: ' : 'no corpus co-attribution: '),
        bare.map(c => el('button', { 'data-atlas-pick': 'head', class: 'px-chip' + (this.cur && this.cur.id === c.id ? ' cur' : ''), dataset: { c: c.id },
          onclick: e => this.keepAnchor(e.currentTarget, `.px-chip[data-c="${CSS.escape(c.id)}"]`, () => this.selectCombo(c.id)) }, c.head))));
    }
    this.ptxDetail(dcol, mode, full);
  }
  ptxDetail(host, mode, full) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const c = this.cur;
    if (!c || c.decl || !c.ptx) return;
    const rows = (mode === 'exact' ? c.ptx.oracle : c.ptx.corpus) || [];
    const all = full || this.ptxListAll || rows.length <= 7;
    const shown = all ? rows : rows.slice(0, 6);
    const list = el('div', { class: 'px-list' });
    if (mode === 'exact') {
      list.append(el('div', { class: 'px-sec' }, `${c.head} — ${rows.length ? `${rows.length === 1 ? 'the one PTX instruction that lowers' : `${rows.length} PTX instructions that each lower`} to it` : 'no single-instruction lowering in the oracle'}`,
        this.crossLink({ head: c.head }, 'PTX ↔ SASS ↗')));
      for (const x of shown) {
        list.append(el('div', { class: 'px-row' },
          el('span', { class: 'p' }, x.text, el('span', { class: 'px-tag ' + (x.n_sass === 1 ? 'exact' : 'seq') }, x.n_sass === 1 ? 'direct' : `${x.n_sass} instr`), this.crossLink({ ptx: x.ptx })),
          el('span', { class: 'v' }, x.family || ''),
          el('span', { class: 's' }, x.sass)));
      }
    } else {
      list.append(el('div', { class: 'px-sec' }, `${c.head} — ${rows.length} PTX on the same source lines (${fmtFull(c.ptx.corpus_total)} attributions)`,
        this.crossLink({ head: c.head }, 'PTX ↔ SASS ↗')));
      for (const x of shown) {
        list.append(el('div', { class: 'px-row', title: `P(ptx | head) ${fmtPct(x.share, 1)} · P(head | ptx) ${fmtPct(x.reverse, 1)}` },
          el('span', { class: 'p' }, x.ptx, this.crossLink({ ptx: x.ptx })), el('span', { class: 'v' }, `${fmtPct(x.share, 1)} · ${fmtPct(x.reverse, 1)} back`),
          el('span', { class: 'bar' }, el('i', { style: { width: `${Math.max(2, 100 * x.strength)}%` } }))));
      }
      if ((c.ptx.corpus_n || 0) > rows.length) {
        list.append(el('div', { class: 'at-note' }, `the ${rows.length} most frequent of the ${fmtFull(c.ptx.corpus_n)} the corpus correlation records`));
      }
    }
    if (!full && rows.length > shown.length) {
      list.append(el('button', { class: 'at-more', onclick: () => this.showAll('ptxListAll', true) },
        `show all ${rows.length} ${mode === 'exact' ? 'lowerings' : 'PTX'}`));
    } else if (!full && this.ptxListAll && rows.length > 7) {
      list.append(el('button', { class: 'at-more', onclick: () => this.showAll('ptxListAll', false) }, 'show fewer'));
    }
    host.append(list);
  }
  // PTX on the left, heads on the right, one link per lowering. Hover or focus lights what a node links to;
  // a click (Enter, Space) makes it the bridge's focus. `nOf` counts each head's links in this mode.
  ptxGraph(heads, ptxs, L, W, mode, nOf = new Map()) {
    const lifecycle = this.lifecycle;
    const d = this.doc;
    W = Math.max(260, W);
    const rowH = this.isFull('ptx') ? 22 : 24;
    const pre = commonDotPrefix(ptxs);
    const top = pre ? 18 : 0;
    const H = Math.max(ptxs.length, heads.length) * rowH + 8 + top;
    const svg = sv('svg', { class: 'px-svg', width: W, height: H, viewBox: `0 0 ${W} ${H}` });
    const lx = 8, rx = W - 8, CH = 7.1;
    const shortP = p => (pre ? '…' + p.slice(pre.length - 1) : p);
    const longL = Math.max(...ptxs.map(p => shortP(p).length)), longR = Math.max(...heads.map(c => c.head.length));
    const narrow = W < 520;
    const capR = W * (narrow ? 0.42 : 0.5);
    const colR = Math.min(longR * CH + 16, capR);
    const capL = Math.max(W * 0.3, W - colR - (narrow ? 64 : 120));
    const colL = Math.min(longL * CH + 16, capL);
    const budgetL = colL < capL ? longL : Math.floor((capL - 16) / CH);
    const budgetR = colR < capR ? longR : Math.floor((capR - 16) / CH);
    const cut = (t, n) => (t.length > n ? t.slice(0, Math.max(3, n - 1)) + '…' : t);
    // The longer column evenly spaced; each node of the shorter beside its links' strength-weighted mean.
    const lo = top + 4 + rowH / 2, hi = H - 4 - rowH / 2;
    const even = keys => new Map(keys.map((k, i) => [k, lo + rowH * i]));
    const beside = (keys, own, other, fixed) => {
      const want = keys.map(k => {
        let a = 0, n = 0;
        for (const l of L) if (l[own] === k) { a += fixed.get(l[other]) * l.s; n += l.s; }
        return n ? a / n : NaN;
      });
      const ys = alignRows(want, rowH, lo, hi);
      return new Map(keys.map((k, i) => [k, ys[i]]));
    };
    const ids = heads.map(c => c.id);
    let yL, yR;
    if (ptxs.length >= heads.length) { yL = even(ptxs); yR = beside(ids, 'c', 'p', yL); }
    else { yR = even(ids); yL = beside(ptxs, 'p', 'c', yR); }
    const x0 = lx + colL, x1 = rx - colR;
    if (pre) svg.append(sv('text', { class: 'px-pre', x: x0 - 8, y: 10, 'text-anchor': 'end' }, pre + '*'));
    const g = sv('g');
    for (const l of L) {
      const ya = yL.get(l.p), yb = yR.get(l.c), mx = (x0 + x1) / 2;
      const wdt = mode === 'exact' ? 1 + 2.6 * l.s : 0.8 + 9 * l.s;
      const p = sv('path', { class: 'px-link ' + (mode === 'exact' ? 'oracle' : 'corpus'),
        d: `M${x0 + 6},${ya}C${mx},${ya} ${mx},${yb} ${x1 - 6},${yb}`,
        'stroke-width': wdt.toFixed(2), opacity: mode === 'exact' ? (0.35 + 0.5 * l.s).toFixed(2) : (0.25 + 1.8 * l.s).toFixed(2) });
      p.dataset.c = l.c;
      p.dataset.p = l.p;
      g.append(p);
    }
    svg.append(g);
    const verb = mode === 'exact' ? 'compiles to' : 'shares lines with';
    const nb = new Map();
    for (const l of L) {
      if (!nb.has(l.p)) nb.set(l.p, new Set());
      if (!nb.has(l.c)) nb.set(l.c, new Set());
      nb.get(l.p).add(l.c);
      nb.get(l.c).add(l.p);
    }
    for (const p of ptxs) {
      const on = this.ptxPin === p;
      const n = sv('g', { class: 'px-node ptx' + (on ? ' pin' : ''), role: 'button', 'aria-pressed': String(on),
        'aria-label': `${p}: ${on ? 'pinned; press to unpin' : `keep only the heads it ${verb}`}` },
        sv('rect', { x: x0 - 1, y: yL.get(p) - 7, width: 5, height: 14, fill: mode === 'exact' ? '#76ff03' : '#3fe0d0' }),
        sv('text', { x: x0 - 8, y: yL.get(p), 'text-anchor': 'end', 'dominant-baseline': 'middle' }, cut(shortP(p), budgetL)));
      n.dataset.p = p;
      n.dataset.y = yL.get(p);
      svg.append(n);
    }
    for (const c of heads) {
      const on = this.ptxHead === c.id;
      const n = sv('g', { class: 'px-node sass' + (on ? ' pin' : '') + (this.cur && this.cur.id === c.id ? ' cur' : ''), role: 'button', 'aria-pressed': String(on),
        'aria-label': `${c.head}: ${on ? 'focused; press to show every head again' : `choose this head and show the PTX that ${mode === 'exact' ? 'compile to it' : 'share its lines'}`}` },
        sv('rect', { x: x1 - 4, y: yR.get(c.id) - 7, width: 5, height: 14, fill: '#9fb0c8' }),
        sv('text', { x: x1 + 8, y: yR.get(c.id), 'dominant-baseline': 'middle' },
          sv('tspan', { class: 'mn', fill: '#76ff03' }, d.mnemonic), cut(c.mods ? '.' + c.mods : '', budgetR - d.mnemonic.length)));
      n.dataset.c = c.id;
      n.dataset.y = yR.get(c.id);
      svg.append(n);
    }
    // One tab stop (the focus, else the current head, else the first node); arrows move within the graph.
    const nodes = [...svg.querySelectorAll('.px-node')];
    const stop = nodes.find(n => n.classList.contains('pin')) || nodes.find(n => n.classList.contains('cur')) || nodes.find(n => n.dataset.c) || nodes[0];
    for (const n of nodes) n.setAttribute('tabindex', n === stop ? '0' : '-1');
    const spec = n => (n.dataset.p ? { ptx: n.dataset.p, combos: new Set(nb.get(n.dataset.p) || []) } : { combos: new Set([n.dataset.c]) });
    // When the pointer leaves, a node with keyboard focus keeps its highlight.
    const kept = () => {
      const f = document.activeElement;
      return f && svg.contains(f) && f.classList.contains('px-node') ? spec(f) : null;
    };
    const xref = this.opts.crossHref ? '<div class="r faint">↗ beside the focus opens it in PTX ↔ SASS</div>' : '';
    const tipOf = n => {
      if (n.dataset.p) {
        return `<div class="h">${esc(n.dataset.p)}</div><div class="r">click: ${this.ptxPin === n.dataset.p ? 'unpin' : `keep only the heads it ${verb}`}</div>${xref}`;
      }
      const c = this.comboById[n.dataset.c], k = nOf.get(c.id) || 0;
      const count = mode === 'exact' ? `${k} PTX instruction${k === 1 ? '' : 's'} lower${k === 1 ? 's' : ''} to it` : `${k} PTX share${k === 1 ? 's' : ''} its source lines`;
      return `<div class="h"><span class="m">${esc(d.mnemonic)}</span>${esc(c.mods ? '.' + c.mods : '')}</div><div class="r">${count}</div>`
        + `<div class="r">click: ${this.ptxHead === c.id ? 'show every head again' : `choose this head and show ${k === 1 ? 'that PTX' : 'those PTX'}`}</div>${xref}`;
    };
    const act = (n, keyboard) => {
      this.tipOff();
      const sel = n.dataset.p ? `.px-node[data-p="${CSS.escape(n.dataset.p)}"]` : `.px-node[data-c="${CSS.escape(n.dataset.c)}"]`;
      this.keepAnchor(n, sel, () => {
        if (n.dataset.p) this.pinPtx(n.dataset.p); else if (this.ptxHead === n.dataset.c) this.unfocusHead(); else this.pickHead(n.dataset.c);
      });
      if (!keyboard) return;
      const body = this.cards.ptx && this.cards.ptx.body;
      const again = body && (body.querySelector(sel) || body.querySelector('.px-node[tabindex="0"]'));
      if (again) {
        for (const x of body.querySelectorAll('.px-node[tabindex="0"]')) x.setAttribute('tabindex', '-1');
        again.setAttribute('tabindex', '0');
        again.focus({ preventScroll: true });
      }
    };
    lifecycle.listen(svg, 'keydown', e => {
      const n = e.target.closest && e.target.closest('.px-node');
      if (!n || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); act(n, true); return; }
      if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
      e.preventDefault();
      const all = [...svg.querySelectorAll('.px-node')];
      const geo = all.map(x => ({ col: x.dataset.p ? 0 : 1, y: +x.dataset.y, k: x.dataset.p || x.dataset.c, nb: nb.get(x.dataset.p || x.dataset.c) }));
      const to = all[bridgeStep(geo, all.indexOf(n), e.key)];
      if (to && to !== n) {
        n.setAttribute('tabindex', '-1');
        to.setAttribute('tabindex', '0');
        to.focus({ preventScroll: false });
      }
    });
    // On the nodes, not the svg: Chrome makes an SVG element with focus listeners a tab stop of its own.
    for (const n of nodes) {
      lifecycle.listen(n, 'focus', () => this.hot(spec(n)));
      lifecycle.listen(n, 'blur', () => this.hot(null));
    }
    lifecycle.listen(svg, 'mousemove', e => {
      const n = e.target.closest('.px-node');
      const l = e.target.closest('.px-link');
      if (n) {
        this.hot(spec(n));
        this.tip(e, tipOf(n));
      } else if (l) {
        const x = L.find(q => q.c === l.dataset.c && q.p === l.dataset.p);
        this.hot({ combos: new Set([l.dataset.c]), ptx: l.dataset.p });
        if (x) {
          this.tip(e, mode === 'exact'
            ? `<div class="h">${esc(x.x.text)}</div><div class="r">→ ${x.x.n_sass} SASS instruction${x.x.n_sass === 1 ? '' : 's'}, including</div><div class="h">${esc(x.x.sass)}</div>`
            : `<div class="h">${esc(x.p)} ~ ${esc(this.comboById[x.c].head)}</div><div class="r">${fmtPct(x.x.share, 1)} of the head's rows share a line with it · ${fmtPct(x.x.reverse, 1)} of its rows share a line with the head</div>`);
        }
      } else { this.hot(kept()); this.tip(e, null); }
    });
    lifecycle.listen(svg, 'mouseleave', e => { this.hot(kept()); this.tip(e, null); });
    // A press does not move keyboard focus onto a node (the click still acts).
    lifecycle.listen(svg, 'mousedown', e => { if (e.target.closest('.px-node')) e.preventDefault(); });
    lifecycle.listen(svg, 'click', e => {
      const n = e.target.closest('.px-node');
      if (n) act(n, false);
    });
    return svg;
  }
  renderOperands() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const card = this.cards.operands;
    const d = this.doc;
    const body = card.body;
    body.replaceChildren();
    const slots = d.slots;
    if (!slots.length) { body.append(el('div', { class: 'empty' }, `${d.mnemonic} takes no operands.`)); return; }
    const kinds = [];
    for (const s of slots) for (const k of s.kinds) if (!kinds.includes(k.kind)) kinds.push(k.kind);
    card.sub.textContent = `${d.forms.length} form${d.forms.length === 1 ? '' : 's'} · ${slots.length} slots · click a cell to choose`;
    const grid = el('div', { class: 'op-grid', style: { gridTemplateColumns: `74px repeat(${kinds.length}, minmax(44px, 1fr))` } });
    grid.append(el('span'));
    for (const k of kinds) grid.append(el('span', { class: 'h', title: k.length > 12 ? k : null }, el('b', null, k.length > 12 ? k.slice(0, 11) + '…' : k), el('span', null, this.kindLabel(k))));
    const curSlots = this.form ? this.formSlots[this.form.id] : {};
    for (const s of slots) {
      const dir = s.kinds.every(k => k.kind === 'P' || k.kind === 'UP') ? 'p' : s.dir === 'w' || s.dir === 'rw' ? 'w' : 'r';
      grid.append(el('span', { class: 'slot ' + dir }, s.label, el('span', { class: 'dir' }, s.dir === 'w' ? 'writes' : s.dir === 'rw' ? 'r+w' : 'reads')));
      const F = this.compatForms(this.opPins, s.label);
      let maxRows = 1;
      const rowsBy = {};
      for (const k of s.kinds) {
        const r = k.forms.filter(f => F.has(f)).reduce((a, f) => a + this.formById[f].rows, 0);
        rowsBy[k.kind] = r;
        maxRows = Math.max(maxRows, r);
      }
      for (const k of kinds) {
        const ent = s.kinds.find(x => x.kind === k);
        if (!ent) { grid.append(el('span', { class: 'op-cell' }, '·')); continue; }
        const live = ent.forms.some(f => F.has(f));
        const r = rowsBy[k] || 0;
        const u = r ? 0.25 + 0.75 * Math.sqrt(r / maxRows) : 0.08;
        // A kind whose pick would leave nothing in view: no pick, and what stands in the way named.
        const tr = this.opPins.get(s.label) === k ? null : this.kindTrial(s.label, k, 'pin'), why = tr && !tr.ok ? tr.why : null;
        const cell = el('span', { class: 'op-cell avail' + (curSlots[s.label] === k ? ' cur' : '') + (live ? '' : ' na') + (why ? ' ruled' : '') + (this.opPins.get(s.label) === k ? ' pinned' : ''),
          style: { '--c': DIR_COLORS[dir], '--u': u }, 'aria-disabled': why ? 'true' : null,
          title: why || `${s.label} as ${ent.label}: ${ent.forms.length} form${ent.forms.length === 1 ? '' : 's'} · ${fmtFull(r)} rows${live ? '' : ' (not with your other choices)'}`,
          onclick: () => this.pinOperand(s.label, k) }, r ? fmtN(r) : '0');
        lifecycle.listen(cell, 'mouseenter', () => this.hot({ slot: s.label }));
        lifecycle.listen(cell, 'mouseleave', () => this.hot(null));
        grid.append(cell);
      }
    }
    body.append(grid);
    const fl = el('div', { class: 'fm-list' });
    const maxF = Math.max(1, ...d.forms.map(f => f.rows));
    // Variants a reader cannot tell apart (same opcode and operand kinds) share one row.
    const groups = new Map();
    for (const f of d.forms) {
      const key = (f.opcode_hex || f.vk) + '|' + f.operands.filter(o => !o.never).map(o => `${o.label}:${o.kind}${o.cond ? '?' : ''}`).join(' ');
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(f);
    }
    const rowsOf = g => g.reduce((a, f) => a + f.rows, 0);
    const glist = [...groups.values()].map(g => g.sort((a, b) => b.rows - a.rows)).sort((a, b) => rowsOf(b) - rowsOf(a));
    const shown = this.formsAll || this.isFull('operands') ? glist : glist.slice(0, 64);
    for (const g of shown) {
      const f = (this.form && g.includes(this.form)) ? this.form : g[0];
      const grows = rowsOf(g);
      const sig = el('span', { class: 'sig' });
      const rw = this.rwFor(this.cur, f);
      f.operands.forEach((o, i) => {
        if (o.never) return;
        const n = regCount((rw && rw.ops && rw.ops[i]) || []);
        const cls = (o.kind === 'P' || o.kind === 'UP') ? 'p' : (o.dir === 'w' || o.dir === 'rw') ? 'w' : '';
        sig.append(el('span', { class: cls + (o.cond ? ' cond' : ''), title: `${o.label}: ${o.kind_label}${o.cond ? ' (optional)' : ''}${n > 1 ? ` · ${n} registers` : ''}` },
          `${o.label}:${o.kind}`, n > 1 ? el('sub', null, '×' + n) : null));
      });
      const live = g.some(x => this.F.has(x.id));
      const ill = g.reduce((a, x) => a + ((x.legality && x.legality.n_illegal) || 0), 0);
      const tested = g.reduce((a, x) => a + ((x.legality && x.legality.n_tested) || 0), 0);
      const row = el('div', { class: 'fm-row' + (this.form && g.includes(this.form) ? ' cur' : '') + (live ? '' : ' off'),
        title: g.map(x => `${x.vk}  ${fmtFull(x.rows)} rows\n  ${x.sample}`).join('\n'),
        onclick: () => { const i = g.indexOf(this.form); this.selectForm(g[(i + 1) % g.length].id === this.formSel && g.length === 1 ? f.id : g[i >= 0 ? (i + 1) % g.length : 0].id); } },
      el('span', { class: 'oc' }, f.opcode_hex || f.id, g.length > 1 ? el('span', { class: 'nv', title: `${g.length} schema variants look the same here` }, `×${g.length}`) : null),
      sig,
      el('span', { class: 'u' }, grows ? fmtN(grows) : el('span', { class: 'faint' }, 'never seen'),
        el('span', { class: 'bar' }, el('i', { style: { width: `${100 * grows / maxF}%` } })),
        ill ? el('span', { class: 'bad', title: 'Encodings that trap on this hardware' }, `${ill}/${tested} trap`) : null));
      fl.append(row);
    }
    if (glist.length > shown.length) {
      fl.append(el('button', { class: 'at-more', onclick: () => this.showAll('formsAll', true) },
        `show all ${glist.length} forms (+${glist.length - shown.length} rarer)`));
    }
    body.append(fl);
  }
  kindLabel(k) {
    for (const s of this.doc.slots) for (const x of s.kinds) if (x.kind === k) return x.label;
    return k;
  }
  renderDataflow() {
    const lifecycle = this.lifecycle;
    const card = this.cards.dataflow;
    const body = card.body;
    body.replaceChildren();
    const f = this.form, c = this.cur, d = this.doc;
    if (!f) return;
    const rw = this.rwFor(c, f);
    if (!rw || !rw.ops) {
      card.sub.textContent = 'no dependency model';
      body.append(el('div', { class: 'empty' }, 'The dependency model has no reading for this form.'));
      return;
    }
    card.sub.textContent = `form ${f.opcode_hex || f.vk} · ${rw.tier || '?'} tier`;
    const ins = [], outs = [];
    f.operands.forEach((o, i) => {
      if (o.never) return;
      const base = rw.ops[i] || [], regs = this.omRegs(o, base);
      const w = regCells(regs, 'w'), r = regCells(regs, 'r');
      if (w.length) outs.push({ o, regs: w, base });
      if (r.length) ins.push({ o, regs: r, base });
      if (!w.length && !r.length) {
        if (regs.length) ins.push({ o, regs: [], unmodelled: true });
        else if (o.kind !== 'P') ins.push({ o, regs: [], lit: true });
      }
    });
    const W = Math.max(260, body.clientWidth - 32);
    const headTxt = c ? c.head : d.mnemonic;
    const svg = sv('svg', { class: 'df-svg' });
    body.append(svg);
    const measure = textMeasurer(svg);
    if (W < DF_SIDES_MIN) this.dataflowColumn(svg, measure, ins, outs, W, headTxt);
    else this.dataflowSides(svg, measure, ins, outs, W, headTxt);
    measure.done();
    lifecycle.listen(svg, 'mouseover', e => { const g = e.target.closest('.df-op'); this.hot(g ? { slot: g.dataset.slot } : null); });
    lifecycle.listen(svg, 'mouseleave', () => this.hot(null));
    const tier = rw.tier || 'unknown';
    const tcol = { rule: '#76ff03', synth: '#3fe0d0', learned: '#ffd166', guess: '#ff5d73' }[tier] || '#8893a6';
    body.append(el('div', { class: 'at-note' },
      el('span', { class: 'df-tier' }, el('i', { style: { background: tcol } }), `sass_rw ${tier} tier`),
      rw.bank ? el('span', { class: 'df-tier', style: { marginLeft: '10px' }, title: 'the predicates the mask selects (analyze_deps.bank_move_rw, the model regflow and the scheduler use); shown with a mask that selects all seven' }, 'mask-selected predicates') : null,
      rw.guessed ? el('span', { class: 'df-tier', style: { color: '#ffb400', marginLeft: '10px' } }, 'guessed') : null,
      rw.spelled === false ? el('span', { class: 'df-tier', style: { color: '#ffb400', marginLeft: '10px' }, title: 'no printed sample of this form fits its operands, so each operand was spelled from its kind; sass_rw reads syntax, so treat this reading as a guess' }, 'no fitting sample') : null,
      rw.barrier ? el('span', { class: 'df-tier', style: { marginLeft: '10px' } }, 'barrier op') : null,
      el('span', { class: 'faint', style: { marginLeft: '10px' } }, 'each cell is one register: 32 bits, or one predicate')));
  }
  // Drawn at y = 0: the name and kind (flags while they fit), then the cells, `perRow` to a row, with the
  // register file and width. Each line is cut to fit; the <title> keeps it all. Returns the height and exit.
  dfOperand(e, side, x, anchor, lim, measure) {
    const pred = k => k === 'P' || k === 'UP';
    const dir = (e.regs.length ? e.regs.every(pred) : pred(e.o.kind)) ? 'p' : side === 'out' ? 'w' : 'r';
    const col = DIR_COLORS[dir];
    const g = sv('g', { class: 'df-op' + (e.o.cond ? ' opt' : '') + (e.unmodelled ? ' unmod' : '') });
    g.dataset.slot = e.o.label;
    g.dataset.side = side;
    const end = anchor === 'end';
    const cellW = 12, cellH = 10, pitch = cellW + 2, rowGap = 3, cy = 16;
    const text = e.lit || e.unmodelled;
    // Operand-modifier choices that read or write a different width here.
    const alts = text ? [] : this.omAlts(e.o, e.base || [], side === 'out' ? 'w' : 'r')
      .filter(a => a.cells.length !== e.regs.length);
    const chosen = e.base && this.omRegs(e.o, e.base) !== e.base;
    const flags = [e.unmodelled ? 'not modelled' : '', e.o.cond ? 'optional' : ''].filter(Boolean);
    const regs = text ? prettyOperand(e.o.text) : [...new Set(e.regs)].join('+');
    const width = text ? '' : regWidthRange(e.regs, alts.map(a => a.cells)).replace(/^ · /, '');
    let tip = [e.o.label, e.o.kind_label, text ? regs : widthWords(e.regs), ...flags].join(' · ');
    if (alts.length) {
      tip += `\n${e.o.label} is ${widthWords(e.regs)} ${chosen ? 'with the chosen modifiers' : 'as the sample spells it'}; ` +
        alts.map(a => `${a.m.sample ? 'as the sample spells it' : a.m.value ? '.' + a.m.value : 'with no ' + a.m.mod + ' suffix'}: ${widthWords(a.cells)}`).join(', ');
    }
    g.append(sv('title', null, tip));
    const room1 = lim.line - measure(e.o.label, 'nm') - 6;
    const kindW = s => measure(s, 'nm lbl');
    const withFlags = [e.o.kind_label, ...flags].join(' · ');
    const kind = kindW(withFlags) <= room1 ? withFlags : ellipsize(e.o.kind_label, room1, kindW);
    g.append(sv('text', { class: 'nm', x, y: 11, 'text-anchor': anchor, fill: col }, e.o.label,
      kind ? sv('tspan', { class: 'lbl', dx: 6 }, kind) : null));
    // Balanced rows that leave room for the register file beside them.
    const cls2 = text ? 'lit' : 'lbl';
    const w2 = s => measure(s, cls2);
    const n = text ? 0 : Math.max(1, e.regs.length, ...alts.map(a => a.cells.length));
    const rows = Math.max(1, Math.ceil(n / clamp(Math.floor((lim.block - 10 - (n ? w2(regs) : 0)) / pitch), 2, 16)));
    const perRow = Math.max(1, Math.ceil(n / rows));
    const rowW = n ? Math.min(n, perRow) * pitch - 2 : 0;
    const xl = end ? x - rowW : x;
    for (let k = 0; k < n; k++) {
      const cx = xl + (k % perRow) * pitch, ry = cy + Math.floor(k / perRow) * (cellH + rowGap);
      g.append(k < e.regs.length
        ? sv('rect', { x: cx, y: ry, width: cellW, height: cellH, rx: 2.5, fill: col, opacity: 0.85 })
        : sv('rect', { class: 'alt', x: cx + 0.5, y: ry + 0.5, width: cellW - 1, height: cellH - 1, rx: 2.5, stroke: col }));
    }
    const room2 = lim.block - rowW - (n ? 4 : 0) - 6;
    const full2 = [regs, width].filter(Boolean).join(' · ');
    const line2 = w2(full2) <= room2 ? full2 : ellipsize(regs, room2, w2);
    const tx = n ? (end ? xl - 4 : xl + rowW + 4) : x;
    if (line2) g.append(sv('text', { class: cls2, x: tx, y: cy + cellH - 1, 'text-anchor': anchor }, line2));
    const reach = line2 ? w2(line2) + 5 : 3;
    return { g, col, h: cy + rows * (cellH + rowGap) - rowGap + 2, fx: end ? tx - reach : tx + reach, fy: cy + cellH / 2,
      need: Math.max(measure(e.o.label, 'nm') + 6 + kindW(withFlags), rowW + (n ? 4 : 0) + w2(full2) + 6) };
  }
  // The head broken at its dots and the formula at its spaces (three lines at most, the last cut).
  dfUnitWidth(measure, headTxt) {
    const f = this.doc.formula || '';
    return Math.max(measure(headTxt, 'unit-t'), f ? measure(f, 'lbl') : 0) + 26;
  }
  dfUnit(measure, headTxt, w) {
    const f = this.doc.formula || '';
    const hw = s => measure(s, 'unit-t'), fw = s => measure(s, 'lbl');
    const head = packLines(headTxt.split(/(?=\.)/), w - 16, hw, '', 3);
    const formula = f ? packLines(f.split(' '), w - 16, fw, ' ', 3) : [];
    return { w, head, formula, h: head.length * 16 + (formula.length ? 5 + formula.length * 13 : 0) };
  }
  dfUnitDraw(svg, u, cx, cy, headTxt) {
    const g = sv('g', null, sv('title', null, headTxt + (this.doc.formula ? '\n' + this.doc.formula : '')));
    let y = cy - u.h / 2;
    for (const line of u.head) { g.append(sv('text', { class: 'unit-t', x: cx, y: y + 12, 'text-anchor': 'middle' }, line)); y += 16; }
    if (u.formula.length) y += 5;
    for (const line of u.formula) { g.append(sv('text', { class: 'lbl', x: cx, y: y + 10, 'text-anchor': 'middle' }, line)); y += 13; }
    svg.append(g);
  }
  // From DF_SIDES_MIN wide: the sides get the width their operands need (a probe pass), the unit what is
  // left; what still does not fit is cut, so nothing crosses the unit.
  dataflowSides(svg, measure, ins, outs, W, headTxt) {
    const pad = 4, gap = 18, vgap = 8;
    const probe = { line: W / 2, block: W / 2 };
    const need = Math.max(0, ...ins.map(e => this.dfOperand(e, 'in', 0, 'start', probe, measure).need),
      ...outs.map(e => this.dfOperand(e, 'out', 0, 'end', probe, measure).need));
    const uw = clamp(Math.min(this.dfUnitWidth(measure, headTxt), W - 2 * (pad + gap + need)), Math.min(84, W * 0.3), W * 0.5);
    const u = this.dfUnit(measure, headTxt, uw);
    const ux = (W - u.w) / 2;
    const lim = { line: ux - pad - 6, block: ux - pad - gap };
    const left = ins.map(e => this.dfOperand(e, 'in', pad, 'start', lim, measure));
    const right = outs.map(e => this.dfOperand(e, 'out', W - pad, 'end', lim, measure));
    const stack = list => list.reduce((a, b) => a + b.h, 0) + vgap * Math.max(0, list.length - 1);
    const H = Math.max(stack(left), stack(right), u.h + 16, 52) + 24;
    const uy = 12, uh = H - 24;
    svg.setAttribute('width', W);
    svg.setAttribute('height', H);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const place = (list, isIn) => {
      const free = (uh - stack(list)) / Math.max(1, list.length);
      let y = uy + free / 2;
      for (const b of list) {
        b.g.setAttribute('transform', `translate(0 ${y.toFixed(1)})`);
        const ax = isIn ? ux : ux + u.w, fy = b.fy, uyy = clamp(y + fy, uy + 14, uy + uh - 14) - y, mx = (b.fx + ax) / 2;
        b.g.append(sv('path', { class: 'flow', stroke: b.col, d: isIn
          ? `M${b.fx},${fy}C${mx},${fy} ${mx},${uyy} ${ax},${uyy}`
          : `M${ax},${uyy}C${mx},${uyy} ${mx},${fy} ${b.fx},${fy}` }));
        svg.append(b.g);
        y += b.h + vgap + free;
      }
    };
    place(left, true);
    place(right, false);
    svg.append(sv('rect', { class: 'unit', x: ux, y: uy, width: u.w, height: uh, rx: 12 }));
    this.dfUnitDraw(svg, u, ux + u.w / 2, uy + uh / 2, headTxt);
  }
  dataflowColumn(svg, measure, ins, outs, W, headTxt) {
    const x0 = 30, spine = 14, vgap = 6;
    const lim = { line: W - x0 - 4, block: W - x0 - 4 };
    const u = this.dfUnit(measure, headTxt, W - 24);
    const uh = Math.max(40, u.h + 18);
    const put = (list, side, top) => {
      let y = top;
      return list.map(e => {
        const b = this.dfOperand(e, side, x0, 'start', lim, measure);
        b.y = y;
        y += b.h + vgap;
        return b;
      });
    };
    const reads = put(ins, 'in', 8);
    const unitY = reads.length ? reads.at(-1).y + reads.at(-1).h + 12 : 8;
    const writes = put(outs, 'out', unitY + uh + 14);
    const H = (writes.length ? writes.at(-1).y + writes.at(-1).h : unitY + uh) + 6;
    svg.classList.add('col');
    svg.setAttribute('width', W);
    svg.setAttribute('height', H);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    if (reads.length) svg.append(sv('path', { class: 'spine', d: `M${spine},${reads[0].y + reads[0].fy}V${unitY}` }));
    if (writes.length) svg.append(sv('path', { class: 'spine', d: `M${spine},${unitY + uh}V${writes.at(-1).y + writes.at(-1).fy}` }));
    for (const b of reads.concat(writes)) {
      b.g.setAttribute('transform', `translate(0 ${b.y})`);
      b.g.append(sv('path', { class: 'flow', stroke: b.col, d: `M${spine},${b.fy}H${x0 - 5}` }));
      svg.append(b.g);
    }
    svg.append(sv('rect', { class: 'unit', x: 4, y: unitY, width: W - 8, height: uh, rx: 12 }));
    this.dfUnitDraw(svg, u, W / 2, unitY + uh / 2, headTxt);
  }
  renderEncoding() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const card = this.cards.encoding;
    const body = card.body;
    body.replaceChildren();
    if (!this.opts?.referenceOnly && !card.ask) {
      card.ask = this.verifyButton('header');
      card.sub.after(card.ask);
      card.el.classList.add('has-ask');
    }
    // "Copy bits": 0x + 32 hex, bit 127 first, as the rest of the viewer takes a word.
    if (!this.opts?.referenceOnly && !card.copyBits) {
      card.copyBits = el('button', { type: 'button', class: 'at-btn en-copy',
        onclick: e => {
          // A line changed at this click's press has its own word, maybe not built yet.
          const w = this.wordNow();
          if (w && w.hex != null && !w.pending) this.copyText(wordCopyText(parseWord(w.hex)), e.currentTarget, this.wordCodeEl || e.currentTarget);
          else this.copyFlash(e.currentTarget, 'building the bits…');
        } },
      '❐ Copy bits');
      card.fsBtn.before(card.copyBits);
    }
    body.append(el('div', { class: 'at-verify-slot' }));
    this.paintAsk();
    const f = this.form, d = this.doc;
    const w = this.wordNow(true);
    const word = w && w.hex != null ? parseWord(w.hex) : null;
    const base = word != null && w.from === 'bits' ? parseWord(w.base) : null;
    if (card.copyBits) {
      card.copyBits.disabled = word == null;
      card.copyBits.title = word != null ? `copy ${wordCopyText(word)}: the lab's hex box, Decode and X-ray read it as one 128-bit number`
        : w && w.error ? `no word to copy: ${w.error}` : 'no word to copy yet: building one…';
    }
    if (!f || !f.encoding) return;
    // Bits kept on another variant than the card's: its fields do not name them.
    if (w && w.vk && w.vk !== f.vk) { card.sub.textContent = w.vk; body.append(this.wordLine(w, word)); return; }
    card.sub.textContent = `${f.vk} · opcode ${f.opcode_hex || '?'}`;
    const fields = f.encoding;
    this.encFields = fields;
    const owner = new Array(128).fill(-1);
    const order = fields.map((x, i) => i).sort((a, b) => (ROLE_RANK[fields[a].role] ?? 9) - (ROLE_RANK[fields[b].role] ?? 9));
    for (const i of order) for (const [s, n] of fields[i].bits || []) for (let b = s; b < s + n && b < 128; b++) if (owner[b] < 0) owner[b] = i;
    const opColor = i => {
      const o = f.operands.find(x => x.i === i);
      if (!o) return '#8893a6';
      const dir = (o.kind === 'P' || o.kind === 'UP') ? 'p' : (o.dir === 'w' || o.dir === 'rw') ? 'w' : 'r';
      const base = DIR_COLORS[dir];
      const idx = f.operands.filter(x => x.dir === o.dir).indexOf(o);
      return mix(base, 1 - 0.18 * (idx % 3), '#0f141c');
    };
    const colorOf = i => {
      const x = fields[i];
      if (x.role === 'operand') return opColor(x.op);
      if (x.role === 'modifier') {
        const a = (x.axes || [])[0];
        return a ? d.axes[+a.slice(1)].color : '#9aa5b8';
      }
      if (x.role === 'control' && x.ctl) return ctlColor(x.ctl);
      return ROLE_COLORS[x.role] || '#556070';
    };
    const { val, why, dflt } = this.fixedBits(fields);
    // A 1 is a short bar at the foot of its cell.
    const bitOf = (x, b) => (x != null ? Number((x >> BigInt(b)) & 1n) : null);
    const live = word != null && !w.pending;
    const rows = el('div', { class: 'en-rows' + (live ? ' live' : '') + (w && w.pending && word != null ? ' busy' : '') });
    for (let r = 0; r < 4; r++) {
      const row = el('div', { class: 'en-row' }, el('span', { class: 'ix' }, String(r * 32)));
      for (let k = 0; k < 32; k++) {
        const b = r * 32 + k, o = owner[b];
        const mark = val[b] == null ? '' : dflt[b] ? ' vs' : val[b] === 1 ? ' v1' : ' v0';
        const bit = el('span', { class: 'en-bit' + (o < 0 ? ' free' : '') + mark + (bitOf(word, b) ? ' b1' : '')
          + (base != null && bitOf(word, b) !== bitOf(base, b) ? ' flip' : '') });
        if (o >= 0) {
          bit.style.background = colorOf(o);
          bit.dataset.f = o;
          if (k === 0 || owner[b - 1] !== o) bit.classList.add('l');
          if (k === 31 || owner[b + 1] !== o) bit.classList.add('r');
          if (fields[o].role === 'reserved' || fields[o].role === 'control') bit.style.opacity = 0.75;
        }
        bit.dataset.b = b;
        row.append(bit);
      }
      rows.append(row);
    }
    const info = el('div', { class: 'en-info' }, el('span', { class: 'faint' }, 'hover a bit'));
    const describe = (i, b) => {
      const x = fields[i];
      const bits = (x.bits || []).map(([s, n]) => (n === 1 ? `${s}` : `${s}–${s + n - 1}`)).join(', ');
      let what = x.label;
      if (x.role === 'operand' || x.role === 'opmod' || x.role === 'reuse') {
        const o = f.operands.find(q => q.i === x.op);
        if (o) what = `${x.role === 'operand' ? 'operand' : x.role === 'reuse' ? 'reuse flag of' : 'modifier of'} ${o.label} (${o.kind_label})${x.role === 'opmod' ? ' ' + x.label.replace(/^(flag|opgrp):/, '') : ''}`;
      } else if (x.role === 'modifier') {
        const labs = (x.axes || []).map(a => d.axes[+a.slice(1)].label);
        what = `modifier field → ${labs.join(' + ') || 'unnamed values'}${x.n != null ? ` · ${x.n} value${x.n === 1 ? '' : 's'}` : ''}`;
      } else if (x.role === 'opcode') what = `${x.label} = ${x.value != null ? '0x' + x.value.toString(16) : '?'}`;
      else if (x.role === 'control' && x.ctl && d.control && d.control[x.ctl]) what = `${x.label}: ${d.control[x.ctl].text}`;
      const known = b != null && val[b] != null ? ` · bit ${b} = ${val[b]} (${why[b]})` : '';
      return `bits ${bits} · ${what}${known}`;
    };
    const tail = b => (word == null ? '' : ` · is ${bitOf(word, b)}` + (live ? ', click to flip' : ''));
    lifecycle.listen(rows, 'mouseover', e => {
      const b = e.target.closest('.en-bit');
      if (!b) return;
      if (b.dataset.f === undefined) { info.textContent = `bit ${b.dataset.b} · not described by this form${tail(+b.dataset.b)}`; this.hot(null); return; }
      const i = +b.dataset.f;
      info.textContent = describe(i, +b.dataset.b) + tail(+b.dataset.b);
      const x = fields[i];
      const s = { field: i };
      if (x.role === 'modifier' && x.axes && x.axes.length) s.axes = new Set(x.axes);
      if (x.op != null) s.slot = this.opLabelOf(x.op);
      this.hot(s);
    });
    lifecycle.listen(rows, 'mouseleave', () => { info.replaceChildren(el('span', { class: 'faint' }, 'hover a bit')); this.hot(null); });
    lifecycle.listen(rows, 'click', e => {
      const b = e.target.closest('.en-bit');
      if (!b || !live) return;
      // A check out on the line may still change the word.
      if (this.checkPending()) { info.replaceChildren(el('span', { class: 'faint' }, 'checking the line… flip a bit once the check lands')); return; }
      this.flipBit(+b.dataset.b);
    });
    body.append(rows, info);
    const key = el('div', { class: 'en-key' });
    const seen = new Set();
    fields.forEach((x, i) => {
      let label = x.role;
      if (x.role === 'operand') { const o = f.operands.find(q => q.i === x.op); label = o ? o.label : 'operand'; }
      if (x.role === 'modifier') label = (x.axes || []).map(a => d.axes[+a.slice(1)].label).join(' + ') || 'modifier';
      if (x.role === 'opmod') return;
      if (x.role === 'control') label = 'scheduling';
      if (seen.has(label)) return;
      seen.add(label);
      const it = el('span', null, el('i', { style: { background: colorOf(i) } }), label);
      lifecycle.listen(it, 'mouseenter', () => this.hot({ field: i, slot: x.op != null ? this.opLabelOf(x.op) : null, axes: x.axes ? new Set(x.axes) : null }));
      lifecycle.listen(it, 'mouseleave', () => this.hot(null));
      key.append(it);
    });
    key.append(el('span', { class: 'en-key-v', title: 'bits the current choice fixes: the opcode, reserved values and each operand modifier as chosen' }, '● 1 ○ 0 fixed'));
    if (dflt.some(Boolean)) key.append(el('span', { class: 'en-key-v', title: 'scoreboards the scheduler of record never gives this combination (7 = none); any value encodes' }, "◌ the scheduler's default"));
    body.append(key);
    const ctl = this.controlLegend(fields);
    if (ctl) body.append(ctl);
    if (!this.opts?.referenceOnly) body.append(this.wordLine(w, word));
  }
  // In the witness line's place: the word and its source, or what a flip or the lab's word did (and its undo).
  wordLine(w, word) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const f = this.form, c = this.cur;
    this.wordCodeEl = word != null ? el('code', { class: 'en-hex' }, wordCopyText(word)) : null;
    if (!w || word == null) {
      return el('div', { class: 'at-note en-word' }, el('span', { class: 'faint', title: (w && w.error) || null },
        !w || w.pending ? 'building a word for this line…' : `no word for ${c.head}: ${w.error}`));
    }
    const src = wordSource(w, c, f);
    const kids = [el('span', { class: 'k' }, 'word'), this.wordCodeEl];
    if (w.from !== 'bits') {
      kids.push(el('span', { class: 'faint', title: src ? src[1] : null }, src ? src[0] : w.from));
      // An offline copy has no nvdisasm to read the assembled bits back.
      if (w.unread) kids.push(el('span', { class: 'faint' }, '· ' + (w.unreadNote || 'not read back through nvdisasm, which this copy does not have')));
    } else {
      kids.push(el('span', { class: 'en-flip' + (w.error ? ' bad' : '') },
        (w.by ? `from ${w.by}` : `bit ${w.bit} flipped`) + (w.pending ? ' · decoding…' : w.error ? `: ${w.error}` : w.same ? ' · prints the same' : ' →')));
      if (w.text && !w.error && !w.same) kids.push(el('code', { class: 'en-dec', title: 'what our decoder prints for these bits' }, w.text));
      if (w.undo && !w.pending) kids.push(el('button', { type: 'button', class: 'at-btn en-undo', onclick: () => this.undoFlip(),
        title: 'put back the word, the head and the operands from before' }, w.error && !w.by ? 'flip it back' : '↶ undo'));
    }
    return el('div', { class: 'at-note en-word' }, kids);
  }
  // The opcode, reserved values, each operand modifier's chosen value, and the scoreboards the scheduler of
  // record never gives this form (7 = none).
  fixedBits(fields) {
    const f = this.form, val = new Array(128).fill(null), why = new Array(128).fill(null);
    const fix = (wins, v, w) => {
      let r = BigInt(v);
      for (const [st, ln] of wins) {
        for (let k = 0; k < ln && st + k < 128; k++) { val[st + k] = Number((r >> BigInt(k)) & 1n); why[st + k] = w; }
        r >>= BigInt(ln);
      }
    };
    for (const p of f.parts || []) if (p.value != null && p.len) fix([[p.start, p.len]], p.value, 'opcode');
    for (const x of fields) if (x.role === 'reserved' && x.value != null) fix(x.bits, x.value, 'reserved');
    // Scheduler defaults are not encoding facts (any scoreboard encodes): marked apart, and the lab's word need not carry them.
    const sc = this.schedFor(f), dflt = new Array(128).fill(false);
    for (const x of fields) {
      if (x.role !== 'control' || !sc) continue;
      const set = w => { fix(x.bits, 7, w); for (const [st, ln] of x.bits) for (let k = 0; k < ln; k++) dflt[st + k] = true; };
      if (x.ctl === 'wrtdb' && !sc.write) set("the scheduler's default: no write scoreboard (7)");
      if (x.ctl === 'readb' && !sc.read) set("the scheduler's default: no read scoreboard (7)");
    }
    // Bits every fitting encoding of the value sets alike, the reader's own choices last (they win a shared bit).
    const layers = [[], []], resolved = this.omResolved();
    for (const o of f.operands || []) {
      for (const md of o.mods || []) {
        if (this.omNames(md).length < 2) continue;
        const name = this.omPick(o, md), r = resolved.get(this.omKey(o, md));
        if (!r) continue;
        const cands = r.fits;
        const mine = this.omActive(o, md);
        const how = mine ? 'your choice' : r.forced ? 'what your choices leave its bits at' : name === this.omPrinted(o, md) ? 'as printed' : 'the value that fits this head';
        layers[mine ? 1 : 0].push([agreedBits(cands), `${o.label} ${this.omChoiceLabel(md, name)}, ${how}`]);
      }
    }
    for (const layer of layers) {
      for (const [bits, w] of layer) {
        for (const [b, v] of Object.entries(bits)) if (+b < 128) { val[+b] = v; why[+b] = w; dflt[+b] = false; }
      }
    }
    return { val, why, dflt };
  }
  omChoiceLabel(md, name) {
    if (md.punct) return name ? (md.punct === '|' ? '|x|' : md.punct + 'x') : 'no ' + this.omMeaning(md, name);
    return name ? '.' + name : md.label === 'reuse' ? 'no .reuse' : 'no suffix';
  }
  controlLegend(fields) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const f = this.form, d = this.doc, sc = this.schedFor(f);
    const ofKey = k => fields.map((x, i) => i).filter(i => (fields[i].role === 'control' && fields[i].ctl === k) || (k === 'reuse' && fields[i].role === 'reuse'));
    const rows = CONTROL_ORDER.map(k => [k, ofKey(k)]).filter(([, is]) => is.length);
    if (!rows.length || !d.control || !rows.some(([k]) => k === 'stall')) return null;
    const bits = is => {
      const all = [...new Set(is.flatMap(i => fields[i].bits.flatMap(([s0, n]) => Array.from({ length: n }, (_, k) => s0 + k))))].sort((a, b) => a - b);
      const out = [];
      for (let j = 0; j < all.length; j++) {
        let e = j;
        while (e + 1 < all.length && all[e + 1] === all[e] + 1) e++;
        out.push(e === j ? `${all[j]}` : `${all[j]}–${all[e]}`);
        j = e;
      }
      return out.join(', ');
    };
    // Raw yield after the lab's writes, in order (the last write of a bit wins).
    let yieldBit = null;
    for (const [wins, v] of this.opWrites()) {
      let off = 0;
      for (const [st, ln] of wins) {
        if (109 >= st && 109 < st + ln) yieldBit = Number((BigInt(v) >> BigInt(off + 109 - st)) & 1n);
        off += ln;
      }
    }
    const yieldOne = yieldBit === 1;
    const fact = k => {
      if (k === 'wrtdb') return !sc ? '' : sc.write ? (sc.token ? 'a completion token (S6)' : 'one, when its result is read later') : 'none: 7';
      if (k === 'readb') return !sc ? '' : sc.read === 'always' ? 'one, released once its sources are read' : sc.read === 'war' ? 'one only when an overwrite of a source follows; else 7' : 'none: 7';
      if (k === 'yield') return yieldOne ? '1: a chosen .reuse needs it' : '';
      if (k === 'stall') return yieldOne ? '1-11 while yield is 1 (the lab moves 0 or 12-15 to 1)' : '';
      if (k === 'reuse') {
        const own = fields.filter(x => x.role === 'reuse').map(x => { const o = f.operands.find(q => q.i === x.op); return `${o ? o.label : '?'} ${x.bits[0][0]}`; });
        return own.length ? own.join(' · ') : 'no operand here can be reused';
      }
      return '';
    };
    const src = 'from the scheduler of record (tools/stall/sass_sched), for this form';
    // Collapsed: one line of sub-fields (facts on hover); open, a row each with what it means.
    const chips = el('span', { class: 'en-ctl-chips' });
    // Kept on the page too, so a redraw keeps it when storage is blocked.
    if (this.ctlOpen == null) this.ctlOpen = store(CTL_OPEN_KEY) === '1';
    const box = el('details', { class: 'en-ctl', open: this.ctlOpen,
      ontoggle: e => { this.ctlOpen = e.currentTarget.open; store(CTL_OPEN_KEY, this.ctlOpen ? '1' : null); } },
    el('summary', { class: 'en-ctl-h' },
      el('span', { class: 'en-ctl-t' + (sc ? ' src' : ''),
        title: sc ? `the control word, sub-field by sub-field; the scoreboard facts are ${src}` : null }, 'control word'),
      chips));
    const lit = (node, is) => {
      lifecycle.listen(node, 'mouseenter', () => this.hot({ fields: new Set(is) }));
      lifecycle.listen(node, 'mouseleave', () => this.hot(null));
    };
    for (const [k, is] of rows) {
      const c = d.control[k] || {};
      const fromSched = sc && (k === 'wrtdb' || k === 'readb');
      const color = k === 'reuse' ? ROLE_COLORS.reuse : ctlColor(k);
      const label = c.label || fields[is[0]].label;
      if (CONTROL_SHORT[k]) {
        const chip = el('span', { class: 'en-ctl-c', title: [`${label} · bits ${bits(is)}`, fact(k), c.text].filter(Boolean).join('\n') },
          el('i', { style: { background: color } }), CONTROL_SHORT[k]);
        lit(chip, is);
        chips.append(chip);
      }
      const r = el('div', { class: 'en-ctl-r' },
        el('i', { style: { background: color } }),
        el('b', null, label), el('span', { class: 'bits' }, bits(is)),
        el('span', { class: 'fact', title: fromSched ? src : null }, fact(k)), el('span', { class: 'txt' }, c.text || ''));
      lit(r, is);
      box.append(r);
    }
    return box;
  }
  renderExamples() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const card = this.cards.examples;
    const body = card.body;
    body.replaceChildren();
    const c = this.cur, d = this.doc;
    if (!c) return;
    // A declared twin: the forms in view never printed its head, other forms did.
    const src = c.twinOf ? this.comboById[c.twinOf] : c.decl ? null : c;
    if (!src) {
      card.sub.textContent = `${c.head} · hypothesis`;
      body.append(el('div', { class: 'empty' }, 'The schema allows this combination. It was absent from the historical sample.'));
    }
    const ex = src?.examples || [];
    if (src) card.sub.textContent = `${c.head} · ${ex.length} example${ex.length === 1 ? '' : 's'}${c.twinOf ? ' · other forms' : ''}`;
    if (src && c.twinOf) body.append(el('div', { class: 'empty' }, `All ${fmtFull(src.rows)} historical observations used other forms.`));
    const list = el('div', { class: 'ex-list' });
    for (const x of ex) {
      const s = String(x.sass || '');
      const i = s.indexOf(c.head);
      list.append(el('div', { class: 'ex' },
        el('div', { class: 's' }, i >= 0 ? [s.slice(0, i), el('span', { class: 'hd' }, c.head), s.slice(i + c.head.length)] : s),
        x.ptx ? el('div', { class: 'p' }, x.ptx) : null,
        el('div', { class: 'm' }, [x.why, x.src, x.cubin].filter(Boolean).join(' · '))));
    }
    if (src && !ex.length) list.append(el('div', { class: 'empty' }, 'The Atlas has no example lines for this head.'));
    body.append(list);
    const href = this.opts.corpusHref ? this.opts.corpusHref(this.arch, c.head) : null;
    if (href) {
      // The host's page, in place: a plain click leaves the atlas, a move.
      body.append(el('a', { class: 'ex-more', href,
        onclick: e => { if (e.button === 0 && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) this.moved(); } },
        this.opts.exampleCounts?.(this.arch) ? 'Search the bundled examples for ' : 'Search compiled kernels for ',
        el('span', { class: 'mono' }, c.head), ' →'));
    }
  }
  // "Where this comes from": the document's format and engine, each evidence source, the input files'
  // identities and the schema's SHA-256, folded away until asked for.
  buildEvidence() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const d = this.doc;
    const b = el('div', { class: 'body ev', id: 'at-ev-body' });
    b.append(el('div', { class: 'ev-row' }, el('b', null, 'document'), el('span', { class: 'mono' }, `${d.format} · engine ${d.engine}`)));
    for (const [k, v] of Object.entries(d.evidence || {})) b.append(el('div', { class: 'ev-row' }, el('b', null, k), el('span', null, v)));
    if (d.inputs) b.append(el('div', { class: 'ev-row' }, el('b', null, 'inputs'), el('span', { class: 'mono' }, Object.entries(d.inputs).map(([k, v]) => `${k}: ${typeof v === 'string' ? v.slice(0, 16) : v}`).join(' · '))));
    b.append(el('div', { class: 'ev-row' }, el('b', null, 'schema'), el('span', { class: 'mono' }, d.schema_sha256)));
    const t = el('button', { type: 'button', class: 'at-ev-t', 'aria-controls': 'at-ev-body' }, el('span', { class: 'car', 'aria-hidden': 'true' }), 'Where this comes from');
    const head = el('div', { class: 'at-card-h' }, el('h3', null, t), el('span', { class: 'at-sub' }, 'sources, inputs, schema'));
    const c = el('section', { class: 'at-card at-ev' }, head, b);
    const show = open => {
      c.classList.toggle('open', open);
      b.hidden = !open;
      t.setAttribute('aria-expanded', String(open));
      t.title = open ? 'fold the provenance away' : 'where each part of this page comes from';
    };
    show(store('atlas.evidence') === '1');
    lifecycle.listen(head, 'click', () => {
      this.moved();
      const open = !c.classList.contains('open');
      show(open);
      store('atlas.evidence', open ? '1' : '0');
    });
    return c;
  }
  renderMap(ix, q) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const r = this.root;
    r.replaceChildren();
    if (this.readLine && !this.readLine.r.target) this.readLine.shown = true;
    r.append(this.buildRead());
    const maxRows = Math.max(1, ...ix.ops.map(o => o.rows || 0));
    const input = el('input', { placeholder: 'Search mnemonics, names, modifiers — IMAD, convert, E4M3, WIDE … or paste a SASS line', value: q || '', spellcheck: 'false', autocomplete: 'off',
      'aria-label': 'Search the instructions, or read a whole SASS line' });
    // On by default, the reader's choice remembered: a search hides what it misses; unticked, it dims them.
    const only = el('input', { type: 'checkbox', checked: store('atlas.mapMatchesOnly') !== '0' });
    const sms = el('div', { class: 'at-sms' });
    for (const a of ix.fleet || []) {
      sms.append(el('button', { class: 'at-sm present' + (a === ix.arch ? ' cur' : ''), onclick: () => this.navigate({ arch: a }) }, a.replace(/^sm_/, ''), el('span', { class: 'dot' })));
    }
    // A framing host's way into the whole viewer (KernelScope's pane), at the end of the SM row.
    const viewer = this.opts.viewerHref && this.opts.viewerHref(ix.arch);
    if (viewer) sms.append(el('a', { class: 'at-btn at-viewer', href: viewer, target: '_blank', rel: 'noopener',
      'aria-label': 'Open the ISA Viewer (a new tab)' }, 'Open ISA Viewer', el('span', { 'aria-hidden': 'true' }, '↗')));
    const nSeen = ix.ops.filter(o => o.rows > 0).length;
    const examples = this.opts.exampleCounts?.(ix.arch);
    const href = examples?.href;
    // Group by: the left list's control (index.html #groupBy) without its A–Z, which the map does not offer
    const group = el('div', { class: 'mp-group', role: 'group', 'aria-label': 'Group the map by' },
      el('span', { class: 'mp-group-label' }, 'Group by'),
      el('button', { type: 'button', dataset: { group: 'nvidia' }, 'aria-pressed': 'false',
        title: "NVIDIA's categories from its Blackwell and Rubin instruction table, else our best fit" }, 'NVIDIA category'),
      el('button', { type: 'button', dataset: { group: 'pipe' }, 'aria-pressed': 'false',
        title: "The hardware pipe each instruction issues to on this arch, from the repo's timing law" }, 'HW pipeline'));
    // why HW pipeline shows NVIDIA's categories (the pipes are loading, or this arch has none)
    const note = el('p', { class: 'mp-note', hidden: true });
    r.append(el('div', { class: 'at-head mp-hero' },
      el('div', null,
        el('h2', null, el('b', null, ix.arch), ` · ${ix.ops.length} instruction${ix.ops.length === 1 ? '' : 's'}`),
        el('p', null, `Tile counts come from ${fmtFull(ix.arch_rows)} historical SASS observations covering ${nSeen} mnemonics. Click a tile to explore its modifiers, operands, PTX and encoding.`),
        href ? el('p', null, el('a', { href }, 'Corpus Search'),
          ` covers a separate collection of ${fmtFull(examples.kernels)} compiled examples and ${fmtFull(examples.instructions)} instructions for ${ix.arch}.`) : null,
        el('div', { class: 'mp-top', style: { marginTop: '14px' } }, el('div', { class: 'mp-search' }, input),
          el('label', { class: 'mp-only' }, only, 'Matches only'), group)),
      el('div', { class: 'at-side' }, sms)));
    const cats = el('div', { class: 'mp-cats' });
    const tiles = [];
    // The map's groups, as the viewer's list on the left groups (app/groups.js): NVIDIA category, or HW pipeline once
    // the arch's pipes are read, in the same order. The map keeps its own choice and starts on NVIDIA category. Inside
    // a group the tiles go by corpus rows, most first, and each group takes the next of the map's hues.
    const fill = () => {
      let mode = mapGroup();
      for (const b of group.querySelectorAll('[data-group]')) b.setAttribute('aria-pressed', String(b.dataset.group === mode));
      let pipes = null;
      if (mode === 'pipe') {
        if (pipesNow(ix.arch) === undefined) {
          askPipes(ix.arch, p => this.getJSON('/' + p, null, AbortSignal.timeout(ASK_TIMEOUT_MS)));
        }
        pipes = pipesNow(ix.arch);
        if (!(pipes instanceof Map)) mode = 'nvidia';
      }
      const why = mapGroup() === 'pipe' ? pipesNote(ix.arch) : '';
      note.hidden = !why;
      note.textContent = why;
      const byGroup = new Map();
      for (const o of ix.ops) {
        const g = groupOf(mode, pipes, o.mnemonic, ix.arch);
        if (!byGroup.has(g)) byGroup.set(g, []);
        byGroup.get(g).push(o);
      }
      tiles.length = 0;
      cats.replaceChildren();
      [...byGroup.keys()].sort((a, b) => compareGroups(mode, a, b)).forEach((name, i) => {
        const ops = byGroup.get(name).sort((a, b) => b.rows - a.rows || a.mnemonic.localeCompare(b.mnemonic));
        const hue = name === NO_CATEGORY || name === NO_PIPE ? NO_GROUP_HUE : GROUP_HUES[i % GROUP_HUES.length];
        const grid = el('div', { class: 'mp-tiles' });
        for (const o of ops) {
          const u = o.rows ? Math.log10(1 + o.rows) / Math.log10(1 + maxRows) : 0;
          const nTok = (o.tokens || []).length;
          const dots = nTok === 0 ? 0 : nTok <= 3 ? 1 : nTok <= 10 ? 2 : nTok <= 30 ? 3 : 4;
          const t = el('div', { class: 'mp-tile' + (o.rows ? '' : ' absent'), style: { '--hue': hue, '--u': u.toFixed(3) }, tabindex: 0,
            title: `${o.mnemonic} · ${fmtFull(o.rows || 0)} historical observations on ${ix.arch}` },
          el('span', { class: 'm' }, o.mnemonic),
          el('span', { class: 't' }, o.title || ''),
          el('span', { class: 'f' }, o.rows ? fmtN(o.rows) : 'unseen', el('span', { class: 'u' }, el('i', { style: { width: `${100 * u}%` } }))),
          dots ? el('span', { class: 'dots' }, Array.from({ length: dots }, () => el('i'))) : null);
          t.dataset.op = o.mnemonic;
          t.dataset.hay = (o.mnemonic + ' ' + (o.title || '') + ' ' + (o.tokens || []).join(' ')).toUpperCase();
          t.dataset.toks = ' ' + (o.tokens || []).join(' ').toUpperCase() + ' ';
          tiles.push(t);
          grid.append(t);
        }
        cats.append(el('section', { class: 'mp-cat', style: { '--hue': hue } },
          el('h3', null, name, el('span', { dataset: { n: ops.length } }, `${ops.length}`)), grid));
      });
    };
    lifecycle.listen(group, 'click', e => {
      const b = e.target.closest('[data-group]');
      if (!b) return;
      this.moved();
      mapGroupNow = b.dataset.group === 'pipe' ? 'pipe' : 'nvidia';
      store(MAP_GROUP_KEY, mapGroupNow);
      if (b.dataset.group === 'pipe') forgetFailedPipes(ix.arch);     // a failed ask, asked again
      fill();
      apply();
    });
    // the arch's pipes are known (this map's ask or the left list's): drawn again if it shows HW pipeline. One map
    // listens at a time: drawing a map ends the last one's listener (the 'mapPipes' slot).
    lifecycle.listen(pipesArrived, 'pipes', e => {
      if (cats.isConnected && e.arch === ix.arch && mapGroup() === 'pipe') { fill(); apply(); }
    }, { signal: lifecycle.attempt('mapPipes').signal });
    // With Matches only on, a search that matches nothing would leave the page empty: say so instead.
    const none = el('p', { class: 'mp-none', hidden: true });
    r.append(note, cats, none);
    fill();
    const open = op => this.navigate({ arch: ix.arch, op });
    lifecycle.listen(cats, 'click', e => { const t = e.target.closest('.mp-tile'); if (t) open(t.dataset.op); });
    lifecycle.listen(cats, 'keydown', e => { if (e.key === 'Enter') { const t = e.target.closest('.mp-tile'); if (t) open(t.dataset.op); } });
    const apply = () => {
      const v = input.value.trim().toUpperCase();
      cats.classList.toggle('only', only.checked && !!v);
      let first = null;
      for (const t of tiles) {
        const hit = !v || t.dataset.op.startsWith(v) || t.dataset.hay.includes(v);
        t.classList.toggle('miss', !!v && !hit);
        t.classList.toggle('hit', !!v && hit && (t.dataset.op.startsWith(v) || t.dataset.toks.includes(' ' + v + ' ')));
        if (hit && v && (!first || (t.dataset.op === v))) first = t.dataset.op === v || !first ? t : first;
      }
      for (const sec of cats.querySelectorAll('.mp-cat')) {
        const n = sec.querySelectorAll('.mp-tile:not(.miss)').length, count = sec.querySelector('h3 span');
        sec.classList.toggle('miss', !!v && !n);
        count.textContent = cats.classList.contains('only') ? `${n} of ${count.dataset.n}` : count.dataset.n;
      }
      none.hidden = !(cats.classList.contains('only') && !first);
      if (!none.hidden) none.textContent = `No instruction matches “${input.value.trim()}”.`;
      return first;
    };
    lifecycle.listen(input, 'input', () => { this.moved(); apply(); });
    lifecycle.listen(only, 'change', () => { this.moved(); store('atlas.mapMatchesOnly', only.checked ? '1' : '0'); apply(); });
    lifecycle.listen(input, 'keydown', e => {
      if (e.key === 'Enter') {
        // A word finds its tile; a line, or a word no tile matches, is read.
        const v = input.value.trim();
        const f = /^[A-Za-z][A-Za-z0-9_]*$/.test(v) ? apply() : null;
        if (f) open(f.dataset.op); else if (v) this.readTyped(v);
      }
      if (e.key === 'Escape') { input.value = ''; apply(); }
    });
    apply();
    if (q) input.focus();
    this.emitState();
  }
}
