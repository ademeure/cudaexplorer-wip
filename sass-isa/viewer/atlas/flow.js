// Atlas methods (atlas.js mixes them in): the Modifiers card's flow, grid and combination list.
import { SCALES, SIZINGS, clamp, el, esc, fmtFull, fmtN, fmtPct, mix, sv, uiZoom, widestN } from './base.js';
import { flowCrossings, flowEdges, flowLanes, flowStack, orderWeight, orthoAxisWords, pinBlockers,
  ribbonWidth, stackCrossings, textMeasurer } from './graph.js';
import { makeEl } from './fields.js';

export class AtlasFlow {
  buildFlowCard() {
    const d = this.doc;
    this.filtersEl = el('div', { class: 'at-filters' });
    const tools = [];
    this.flowViewSeg = el('div', { class: 'at-seg' });
    this.sizingSeg = el('div', { class: 'at-seg fl-sizing' });
    this.scaleSeg = el('div', { class: 'at-seg', title: 'by frequency: log of rows keeps every seen path visible; linear is true to scale' });
    tools.push(this.flowViewSeg, this.sizingSeg, this.scaleSeg);
    const c = this.card('flow', 'Modifiers', '', tools);
    c.querySelector('.at-card-h h3').title = 'click a modifier to keep only its paths · click a ribbon to read it · Esc clears';
    this.orthoEl = el('span', { class: 'at-ortho' }, el('b', null, '⊥'), 'orthogonal');
    const card = this.cards.flow;
    card.sub.after(this.orthoEl);
    card.wrap = el('div', { class: 'fl-wrap' });
    card.body.append(this.filtersEl, card.wrap);
    this.ro.observe(card.wrap);
    return c;
  }
  renderFlowCard() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const card = this.cards.flow;
    if (!card) return;
    const d = this.doc;
    this.flowViewSeg.replaceChildren(...[['flow', 'Flow'], ['grid', 'Grid'], ['list', 'List']].map(([k, label]) =>
      el('button', { class: this.flowViewNow() === k ? 'on' : '', onclick: () => { this.moved(); this.flowView = k; this.focusAxis = null; this.renderFlowCard(); } }, label)));
    const dec = d.declared || {};
    const tips = {
      all: !this.canAll() ? `the schema declares ${fmtFull(dec.distinct)}${dec.complete === false ? '+' : ''} combinations, too many to draw`
        : `every combination the forms in view can encode, seen or declared, one unit each (${fmtFull(d.combos.length + this.nListed)}`
          + `${dec.complete === false ? '; some forms declare too many to list, and those are left out' : ''})`,
      corpus: 'Each combination observed in the historical Atlas sample has equal weight.',
      freq: 'Line thickness shows how often each combination appeared in the historical Atlas sample.',
    };
    this.sizingSeg.replaceChildren(...SIZINGS.map(([k, label]) =>
      el('button', { class: this.sizing === k ? 'on' : '', title: tips[k], disabled: k === 'all' && !this.canAll(),
        onclick: () => { if (this.sizing !== k) this.setSizing(k); } }, label)));
    this.scaleSeg.replaceChildren(...SCALES.map(([k, label]) =>
      el('button', { class: this.scale === k ? 'on' : '', onclick: () => this.setScale(k) }, label)));
    const noAxes = !d.axes.length;
    this.flowViewSeg.style.display = noAxes || this.menu ? 'none' : '';
    this.sizingSeg.style.display = noAxes || this.menu ? 'none' : '';
    this.scaleSeg.style.display = this.sizing === 'freq' && !noAxes && !this.menu ? '' : 'none';
    card.sub.textContent = this.countsText();
    card.sub.title = card.sub.textContent.replace(/combos/, 'combinations');
    const orth = this.orthogonal();
    this.orthoEl.hidden = !orth;
    if (orth) {
      const where = orth.allForms ? (d.forms.length === 1 ? 'its one form' : `all ${d.forms.length} forms`)
        : `the ${orth.nForms} form${orth.nForms === 1 ? '' : 's'} your operand choices keep`;
      this.orthoEl.title = `Fully orthogonal encodings: every pick of one value per axis is an encoding, ${fmtFull(orth.n)} = ${orth.sizes.join(' × ')} `
        + `combinations, seen or declared, in ${where}. Modifier pins do not change it.`;
    }
    this.fitFlowHead();
    const wrap = card.wrap;
    if (!d.axes.length) {
      wrap.replaceChildren(el('div', { class: 'empty' }, `${d.mnemonic} prints no dotted modifiers: every form is the bare mnemonic plus operands.`));
      return;
    }
    if (this.menu) return this.renderMenu(wrap);
    if (this.focusAxis != null) return this.renderAxisFocus(wrap, this.focusAxis);
    const view = this.flowViewNow();
    if (view === 'list') return this.renderComboList(wrap);
    if (view === 'grid') return this.renderGrid(wrap);
    this.renderFlow(wrap);
  }
  // `wide`: each count at the longest text any count up to its bound prints, whatever is pinned.
  countsText(wide = false) {
    const d = this.doc, dec = d.declared || {};
    const axes = `${d.axes.length} ax${d.axes.length === 1 ? 'is' : 'es'}`;
    if (!d.axes.length) return `no modifier axes · ${fmtFull(d.combos.length)} seen head${d.combos.length === 1 ? '' : 's'}`;
    if (this.menu) return `${axes} · ${fmtFull(dec.count || 0)} declared, none printed`;
    const n = (x, bound) => (wide ? widestN(bound) : fmtN(x));
    const seen = this.act.filter(c => !c.decl).length;
    if (this.hyp) {
      const all = d.combos.length + this.nListed;
      return `${axes} · ${n(this.act.length, all)} of ${fmtN(all)}${dec.complete === false ? '+' : ''} combos · ${n(seen, d.combos.length)} seen`;
    }
    const rows = n(this.total, d.combos.reduce((t, c) => t + (c.eff || 0), 0));
    const history = this.sizing === 'freq' ? ` · ${rows} historical row${!wide && this.total === 1 ? '' : 's'}` : '';
    return `${axes} · ${wide ? d.combos.length : seen} of ${d.combos.length} seen combos` + history;
  }
  // The switches share the title line when the title, the widest counts and the switches fit, else take a
  // right-aligned line of their own. Decided from the widest counts the page allows, so a modifier pin
  // never moves the line (the flow once jumped under the pointer).
  fitFlowHead() {
    const c = this.cards.flow, h = c && c.sub.parentNode;
    if (!h) return;
    const key = [this.doc.arch, this.doc.mnemonic, this.sizing, this.menu, [...this.opPins].join(','),
      this.ptxPin ? this.ptxPin + '~' + this.ptxModeEff() : '', this.orthoEl.hidden, this.isFull('flow'), h.clientWidth].join('|');
    if (h.clientWidth && this._fit && this._fit.key === key) { h.classList.toggle('split', this._fit.split); return; }
    h.classList.remove('split');
    if (!h.clientWidth) return;
    const over = () => c.sub.scrollWidth > c.sub.clientWidth + 1 || h.scrollWidth > h.clientWidth + 1;
    const now = c.sub.textContent;
    let split = over();
    if (!split && !this.menu && this.doc.axes.length) {
      c.sub.textContent = this.countsText(true);
      split = over();
      c.sub.textContent = now;
    }
    h.classList.toggle('split', split);
    this._fit = { key, split };
  }
  // The reader's pick, else the flow, or the list where the flow would be one column.
  flowViewNow() {
    if (this.flowView) return this.flowView;
    const d = this.doc;
    const cols = d.axes.filter((_, j) => this.hyp || this.seenVar[j]).length;
    return cols < 2 ? 'list' : 'flow';
  }
  renderMenu(wrap) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const d = this.doc;
    wrap.replaceChildren();
    const decl = d.declared || {};
    const seen = d.combos.length;
    wrap.append(el('div', { class: 'mn-note' }, seen
      ? (this.canAll() ? `Every seen ${d.mnemonic} path prints none of these axes; choose “all encodings” to draw the declared ones.`
        : `Every seen ${d.mnemonic} path prints none of these axes, and the schema declares too many combinations to draw.`)
      : [`The corpus never printed ${d.mnemonic} on ${d.arch}. The schema declares `, el('b', null, fmtFull(decl.count || 0)),
        ` combinations across ${d.forms.length} form${d.forms.length === 1 ? '' : 's'}${decl.listed ? '' : ', too many to draw'}. `,
        'Compose one here, then ask nvdisasm whether it is real.']));
    const cols = el('div', { class: 'mn-cols' });
    d.axes.forEach((ax, j) => {
      const col = el('div', { class: 'mn-col', style: { '--ax': ax.color } },
        el('div', { class: 'mn-h', title: (d.classes[ax.class] || {}).text || '' }, ax.label));
      const vals = ax.values.some(v => v.tok === '') ? ax.values : [{ tok: '' }, ...ax.values];
      for (const v of vals) {
        const on = this.pins.has(j) ? this.pins.get(j) === v.tok : v.tok === '';
        col.append(el('button', { class: 'mn-v' + (on ? ' on' : '') + (v.tok ? '' : ' none'),
          title: v.tok ? ((d.tokens[v.tok] || {}).text || v.tok) : 'leave this axis out',
          onclick: () => this.pin(j, v.tok === '' ? undefined : v.tok) }, v.tok || 'none'));
      }
      cols.append(col);
    });
    wrap.append(cols);
  }
  // Counted over combos that match every pin except the grid's own two axes, so the grid stays a whole map;
  // cells count combinations in the unit modes, corpus rows by frequency.
  renderGrid(wrap) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const d = this.doc;
    const vis = d.axes.map((_, j) => j).filter(j => this.hyp || this.seenVar[j]);
    wrap.replaceChildren();
    if (vis.length < 2) {
      wrap.append(el('div', { class: 'empty' }, `${d.mnemonic} has one modifier axis; the flow and the axis zoom show all of it.`));
      return;
    }
    const byRows = this.sizing === 'freq';
    const pool = this.pool().filter(c => c.formIds.some(f => this.F.has(f)));
    const distinct = j => new Set(pool.map(c => c.vals[j])).size;
    // Under Show All Paths the whole map; a cell or header the pins rule out cannot be picked.
    const lift = this.lifted();
    let [ra, ca] = this.gridAxes || [];
    if (!vis.includes(ra) || !vis.includes(ca) || ra === ca) {
      const byVar = [...vis].sort((a, b) => distinct(b) - distinct(a) || a - b);
      [ra, ca] = [byVar[0], byVar[1]].sort((a, b) => a - b);
    }
    this.gridAxes = [ra, ca];
    const others = c => [...this.pins].every(([j, t]) => j === ra || j === ca || c.vals[j] === t);
    const base = pool.filter(c => (lift || this.matches(c, this.pins, null) || others(c))
      && (!this.ptxPin || this.ptxLinked(c, this.ptxPin)));
    const ruledHead = (j, t) => this.pinRuled(j, t);
    const here = new Set(base.map(c => c.id));
    const cells = new Map(), rowTot = new Map(), colTot = new Map();
    for (const c of base) {
      if (c.twinOf && here.has(c.twinOf)) continue;
      const a = c.vals[ra], b = c.vals[ca], key = a + '\u0000' + b;
      const x = cells.get(key) || { rows: 0, n: 0, nd: 0, ids: [], heads: [], ok: false };
      if (c.decl) x.nd++; else { x.rows += c.eff; x.n++; }
      x.ok = x.ok || this.matches(c, this.pins);
      x.ids.push(c.id);
      if (x.heads.length < 4) x.heads.push(c.head);
      cells.set(key, x);
      rowTot.set(a, (rowTot.get(a) || 0) + (c.decl ? 0 : c.eff) + 1e-6);
      colTot.set(b, (colTot.get(b) || 0) + (c.decl ? 0 : c.eff) + 1e-6);
    }
    const ordered = m => [...m.keys()].sort((x, y) => (x === '' ? 1 : y === '' ? -1 : m.get(y) - m.get(x)));
    const rows = ordered(rowTot), cols = ordered(colTot);
    // Combinations drawn, or corpus rows on the flow's log or linear scale.
    const count = x => x.n + (this.hyp ? x.nd : 0);
    const maxR = Math.max(1, ...[...cells.values()].map(x => x.rows));
    const maxN = Math.max(1, ...[...cells.values()].map(count));
    const shade = x => (byRows ? (this.scale === 'rows' ? x.rows / maxR : Math.log1p(x.rows) / Math.log1p(maxR)) : count(x) / maxN);
    const A = d.axes[ra], B = d.axes[ca];
    const pick = (cur, other, set) => el('select', { class: 'gr-sel', onchange: e => set(+e.target.value) },
      vis.filter(j => j !== other).map(j => el('option', { value: j, selected: j === cur ? true : null }, d.axes[j].label)));
    wrap.append(el('div', { class: 'gr-bar' },
      el('span', { class: 'faint' }, 'rows'), pick(ra, ca, j => this.setGridAxes(j, ca)),
      el('button', { class: 'at-btn', 'aria-label': 'swap the axes', onclick: () => this.setGridAxes(ca, ra) }, '⇄'),
      el('span', { class: 'faint' }, 'columns'), pick(ca, ra, j => this.setGridAxes(ra, j)),
      el('span', { class: 'faint', style: { marginLeft: 'auto' } },
        byRows ? 'cell = historical observations of both' : this.hyp ? 'cell = combinations with both, seen or declared' : 'cell = seen combinations with both',
        this.hyp ? [' · ', el('span', { class: 'gr-key' }), ' declared only'] : null)));
    const table = el('div', { class: 'gr-table', style: { gridTemplateColumns: `max-content repeat(${cols.length}, minmax(34px, 1fr))` } });
    table.append(el('span', { class: 'gr-corner' }, el('span', { style: { color: A.color } }, A.label), ' ╲ ', el('span', { style: { color: B.color } }, B.label)));
    // A ruled-out header's tooltip says which pin; a click does nothing.
    const headWhy = (j, t, text) => (ruledHead(j, t) ? `${text}\n${this.ruledWhy(j, t)}` : text);
    for (const b of cols) table.append(el('span', { class: 'gr-ch' + (this.pins.get(ca) === b ? ' pin' : '') + (ruledHead(ca, b) ? ' ruled' : ''),
      style: { color: b ? B.valueColor[b] : 'var(--a-fg-3)' },
      title: headWhy(ca, b, b ? ((d.tokens[b] || {}).text || b) : 'not printed'), onclick: () => { if (!ruledHead(ca, b)) this.pin(ca, b); } }, el('span', null, b || 'none')));
    for (const a of rows) {
      table.append(el('span', { class: 'gr-rh' + (this.pins.get(ra) === a ? ' pin' : '') + (ruledHead(ra, a) ? ' ruled' : ''),
        style: { color: a ? A.valueColor[a] : 'var(--a-fg-3)' },
        title: headWhy(ra, a, a ? ((d.tokens[a] || {}).text || a) : 'not printed'), onclick: () => { if (!ruledHead(ra, a)) this.pin(ra, a); } }, a || 'none'));
      for (const b of cols) {
        const x = cells.get(a + '\u0000' + b);
        if (!x) { table.append(el('span', { class: 'gr-cell' })); continue; }
        const pinned = this.pins.get(ra) === a && this.pins.get(ca) === b;
        const lit = byRows ? x.rows > 0 : x.n > 0;
        const ruled = lift && !x.ok && !pinned;
        const cell = el('span', { class: 'gr-cell live' + (lit ? '' : ' declonly') + (pinned ? ' pin' : '') + (ruled ? ' ruled' : '')
          + (this.cur && x.ids.includes(this.cur.id) ? ' cur' : ''),
          style: lit ? { '--t': (0.12 + 0.88 * shade(x)).toFixed(3) } : null },
        byRows ? (x.rows ? fmtN(x.rows) : '°') : fmtN(count(x)));
        cell.dataset.cs = x.ids.join(' ');
        lifecycle.listen(cell, 'mousemove', e => {
          this.hot({ combos: new Set(x.ids) });
          this.tip(e, `<div class="h">${esc(a || 'no ' + A.label.toLowerCase())} × ${esc(b || 'no ' + B.label.toLowerCase())}</div>`
            + `<div class="r">${x.n ? `${fmtFull(x.rows)} rows · ${x.n} seen combination${x.n === 1 ? '' : 's'}` : 'declared only: never printed'}${x.nd ? ` · ${x.nd} declared` : ''}</div>`
            + x.heads.map(h => `<div class="r mono">${esc(h)}</div>`).join('') + (x.ids.length > x.heads.length ? '<div class="r">…</div>' : '')
            + (ruled ? `<div class="r warn">${esc(this.cellWhy(x.ids.map(id => this.comboById[id])))}</div>` : ''));
        });
        lifecycle.listen(cell, 'mouseleave', e => { this.hot(null); this.tip(e, null); });
        lifecycle.listen(cell, 'click', () => {
          if (ruled) return;
          this.tipOff();
          this.pinPair(ra, a, ca, b, !x.n);
        });
        table.append(cell);
      }
    }
    wrap.append(el('div', { class: 'gr-scroll' }, table));
    const nFilled = [...cells.values()].filter(x => x.n).length;
    wrap.append(el('div', { class: 'fl-legend' },
      el('span', null, `${nFilled} of ${rows.length * cols.length} pairs printed`),
      this.hyp ? el('span', null, `${[...cells.values()].filter(x => !x.n).length} declared only`) : null,
      el('span', { class: 'faint', style: { marginLeft: 'auto' } }, 'click a cell to pin both · a header pins one')));
  }
  // Node order per axis, fixed for a (sizing, visible axes), with as few ribbon crossings as a cheap search
  // finds: start heaviest first ("none" last on a tie, and "none" held last), then barycentric sweeps and
  // neighbour swaps while one removes crossings, keeping the best. Crossings count as drawn (stackCrossings;
  // for very many ribbons, flowCrossings over merged node pairs). The order covers every combination
  // whatever the pins, so a pin or a sizing change morphs the flow without moving its nodes.
  flowOrder(vis) {
    const key = this.sizing + '|' + vis.join(',');
    if (this.flowOrderKey === key) return this.flowOrderCache;
    const all = this.doc.combos.concat(this.decl.filter(c => !c.twinOf));
    const wt = c => orderWeight(c, this.sizing);
    const drawn = vis.map(() => new Set());
    const tot = vis.map((j, ci) => {
      const m = new Map();
      for (const c of all) {
        const x = wt(c);
        m.set(c.vals[j], (m.get(c.vals[j]) || 0) + x);
        if (x > 0) drawn[ci].add(c.vals[j]);
      }
      return m;
    });
    const edges = flowEdges(all, vis, wt), lanes = flowLanes(all, vis, wt);
    const order = vis.map(() => []), rank = vis.map(() => new Map());
    const setOrder = (ci, o) => { order[ci] = o; rank[ci] = new Map(o.map((t, i) => [t, i])); };
    const none = (a, b) => (a === '') - (b === '');
    let held = false;
    const by = (x, a, b) => (held ? none(a, b) || x : x || none(a, b));
    const sweep = (ci, ref) => {
      const acc = new Map();
      for (const [a, b, w] of ref < ci ? edges[ref] : edges[ci]) {
        const [mine, theirs] = ref < ci ? [b, a] : [a, b];
        const s = acc.get(mine) || [0, 0];
        s[0] += w * rank[ref].get(theirs);
        s[1] += w;
        acc.set(mine, s);
      }
      const bary = t => (acc.has(t) ? acc.get(t)[0] / acc.get(t)[1] : Infinity);
      setOrder(ci, order[ci].slice().sort((a, b) => by(bary(a) - bary(b), a, b)));
    };
    const fine = lanes.length * vis.length <= 40000;
    const cost = () => (fine ? stackCrossings(lanes, vis, rank)
      : edges.reduce((n, e, ci) => n + flowCrossings(e, rank[ci], rank[ci + 1]), 0));
    let best = Infinity, bestOrder = null;
    const keep = () => { const c = cost(); if (c < best) { best = c; bestOrder = order.map(o => o.slice()); } };
    for (held of [false, true]) {
      tot.forEach((m, ci) => setOrder(ci, [...m.keys()].sort((a, b) => by(m.get(b) - m.get(a), a, b))));
      keep();
      for (let it = 0; it < 4 && best > 0; it++) {
        for (let ci = 1; ci < vis.length; ci++) sweep(ci, ci - 1);
        keep();
        for (let ci = vis.length - 2; ci >= 0; ci--) sweep(ci, ci + 1);
        keep();
      }
    }
    // Sweeps on the drawing: a column's nodes in the order their ribbons sit in the neighbour's stack.
    const R = (l, ci) => rank[ci].get(l.vals[vis[ci]]);
    const laneSweep = cols => {
      let cur = lanes.slice().sort((a, b) => { for (const ci of cols) { const x = R(a, ci) - R(b, ci); if (x) return x; } return 0; });
      for (const ci of cols.slice(1)) {
        const acc = new Map();
        let y = 0;
        for (const l of cur) {
          const t = l.vals[vis[ci]], s = acc.get(t) || [0, 0];
          s[0] += l.w * (y + l.w / 2);
          s[1] += l.w;
          acc.set(t, s);
          y += l.w;
        }
        const bary = t => (acc.has(t) ? acc.get(t)[0] / acc.get(t)[1] : Infinity);
        setOrder(ci, order[ci].slice().sort((a, b) => by(bary(a) - bary(b), a, b)));
        cur = cur.slice().sort((a, b) => R(a, ci) - R(b, ci));
      }
    };
    held = false;
    const down = vis.map((_, i) => i), up = down.slice().reverse();
    for (let it = 0; fine && it < 4 && best > 0; it++) {
      bestOrder.forEach((o, ci) => setOrder(ci, o.slice()));
      laneSweep(down);
      keep();
      laneSweep(up);
      keep();
    }
    bestOrder.forEach((o, ci) => setOrder(ci, o));
    // Neighbour swaps on a work budget: past the sweeps they gain under 1%, and thousands of ribbons must stay quick.
    let budget = fine ? 1e6 / (lanes.length * vis.length) : Infinity;
    for (let pass = 0, moved = true; moved && pass < 6 && best > 0; pass++) {
      moved = false;
      for (let ci = 0; ci < vis.length; ci++) {
        for (let i = 0; i + 1 < order[ci].length && budget-- > 0; i++) {
          const was = order[ci], o = was.slice();
          [o[i], o[i + 1]] = [o[i + 1], o[i]];
          setOrder(ci, o);
          const c = cost();
          if (c < best) { best = c; moved = true; } else setOrder(ci, was);
        }
      }
    }
    this.flowOrderKey = key;
    this.flowOrderCache = { order, rank, drawn };
    return this.flowOrderCache;
  }
  // Every pin but one holds, and the forms, operand kinds and PTX in view take them (no twin).
  onePinAway(pool) {
    const out = new Set();
    for (const c of pool) {
      if (c.on || c.twinOf || (c.decl && !this.hyp) || !c.formIds.some(f => this.F.has(f))) continue;
      if (this.ptxPin && !this.ptxLinked(c, this.ptxPin)) continue;
      let miss = 0;
      for (const [j, t] of this.pins) if (c.vals[j] !== t && ++miss > 1) break;
      if (miss === 1) out.add(c.id);
    }
    return out;
  }
  pickColorBy(vis, drawn = this.act) {
    if (this.colorBy != null && vis.includes(this.colorBy)) return this.colorBy;
    let best = vis[0], bn = -1;
    for (const j of vis) {
      const n = new Set(drawn.map(c => c.vals[j])).size;
      if (n > bn) { bn = n; best = j; }
    }
    return best;
  }
  renderFlow(wrap) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const d = this.doc;
    const wide = wrap.clientWidth || this.cards.flow.body.clientWidth - 32;
    const W = Math.max(260, wide);
    const allVis = d.axes.map((_, j) => j).filter(j => this.hyp || this.seenVar[j]);
    if (!allVis.length) return this.renderMenu(wrap);
    // Every combination keeps its ribbon (flat when not drawn), so switching sizing morphs the flow.
    const pool = d.combos.concat(this.decl);
    // Show All Paths: drawn unpinned in the same node order, the pinned paths marked, the rest dimmed.
    const lift = this.lifted();
    const free = lift ? pool.filter(c => c.free) : null;
    this.flowLift = lift ? { free } : null;
    // Pins that leave one combination (a read line pins every axis) would draw one block: the combinations
    // one pin away are drawn too, faint, so each axis shows what it can switch to.
    const near = !lift && this.pins.size && pool.filter(c => c.on).length <= 1 ? this.onePinAway(pool) : new Set();
    const drawnOn = lift ? (c => c.free) : (c => c.on || near.has(c.id));
    // An axis no drawn ribbon prints on and nobody pinned is no column (under Show All Paths, a "none" pin neither).
    const vis0 = allVis.filter(j => (this.pins.has(j) && (!lift || this.pins.get(j))) || pool.some(c => drawnOn(c) && c.vals[j]));
    const vis = vis0.length ? vis0 : allVis;
    const hidden = d.axes.length - vis.length;
    const { order, rank, drawn } = this.flowOrder(vis);
    const colorBy = this.pickColorBy(vis, free || this.act);
    const on = pool.filter(drawnOn);
    const w = new Map();
    for (const c of pool) w.set(c.id, drawnOn(c) ? ribbonWidth(c, this.sizing, this.scale) : 0);
    let Wtot = 0;
    for (const c of on) Wtot += w.get(c.id);
    const colNodes = vis.map((j, ci) => order[ci].map(t => {
      let nw = 0, allDecl = true, any = false;
      for (const c of on) if (c.vals[j] === t) { nw += w.get(c.id); any = true; if (!c.decl) allDecl = false; }
      return { tok: t, w: nw, declOnly: any && allDecl };
    }));
    const nLive = colNodes.map(ns => ns.filter(n => n.w > 0).length);
    const gap = 7;
    // Full screen: at least the card's height less the bars around the flow.
    const natural = Math.max(...nLive, 1) * 34 + 18 * Math.sqrt(on.length) + 60;
    const H = this.isFull('flow') ? Math.max(260, natural, this.cards.flow.body.clientHeight - 140)
      : clamp(natural, 260, this.hyp ? 660 : 560);
    let k = Infinity;
    colNodes.forEach((ns, ci) => { k = Math.min(k, (H - gap * Math.max(0, nLive[ci] - 1)) / Math.max(Wtot, 1e-9)); });
    if (!isFinite(k) || k <= 0) k = 1;
    // An axis frozen by the pins takes less room.
    const varying = vis.map((j, ci) => nLive[ci] > 1);
    const cw = varying.map(v => (v ? 1 : 0.45));
    const sig = vis.join(',') + '|' + W;
    let svg = wrap.querySelector('.fl-svg');
    const rebuild = !svg || svg.dataset.sig !== sig;
    if (rebuild) {
      wrap.replaceChildren();
      wrap.append(el('div', { class: 'fl-heads' }));
      svg = sv('svg', { class: 'fl-svg', width: W, height: H });
      svg.dataset.sig = sig;
      svg.append(sv('g', { class: 'ribs' }), sv('g', { class: 'nodes' }));
      wrap.append(svg);
      wrap.append(el('div', { class: 'fl-legend' }));
      this.bindFlow(svg);
    }
    svg.dataset.wide = wide;
    svg.setAttribute('height', H);
    // Scale only below the layout floor. Otherwise keep one unit per px as the height morphs.
    if (wide < W) svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    else svg.removeAttribute('viewBox');
    svg.style.height = H + 'px';
    const hd = wrap.querySelector('.fl-heads');
    const ao = this.axisOrthoNow();
    // A column's head: its name, then its count and, on an orthogonal axis, "(⊥)". `room` is its width up to the
    // next column, or null for the widest it can be: every value counted, the colour-by dot and the whole mark.
    const headOf = (j, ci, room) => {
      const ax = d.axes[j], total = drawn[ci].size, live = room == null ? total : nLive[ci];
      const orth = !!(ao && ao.marks[j]), tight = room != null && room < 64;
      // A squeezed head (.tight, fitFlowHeads) drops its count, never the mark (.orth).
      return el('div', { class: 'fl-head' + (j === colorBy || room == null ? ' colorby' : '') + (varying[ci] ? '' : ' frozen')
          + (tight ? ' tight' : '') + (orth ? ' orth' : ''),
        style: { '--ax': ax.color, maxWidth: room == null ? 'none' : Math.max(14, room - 6) + 'px' },
        title: `${ax.label}: ${(d.classes[ax.class] || {}).text || ''}${orth ? `\n(⊥) ${orthoAxisWords(ax.label)}` : ''}`
          + '\nclick: colour ribbons by this axis · double-click: zoom in' },
      el('span', { class: 'l' }, ax.label),
      el('span', { class: 's' }, el('span', { class: 'n' }, live === total ? `${total} value${total === 1 ? '' : 's'}` : `${live} of ${total}`),
        orth ? [' ', el('span', { class: 'orth', title: orthoAxisWords(ax.label), 'aria-label': orthoAxisWords(ax.label) }, tight ? '⊥' : '(⊥)')] : null));
    };
    // The flow takes the card's whole width. The last column's head stands over its own bar, its
    // right edge on the bar's (.end), so right of the bars the flow keeps room only for that column's value labels.
    // That needs the gap between the last two columns to hold both their heads at their widest (every value counted,
    // the colour-by dot, the mark). Where it does not, and for a lone column, the last head stands right of its bar
    // and the room there is the wider of its labels and its head. The room is never more than the fixed 124 px (86 px
    // under 560) this kept before, which a card drawn hidden keeps, and so does a flow narrower than the 260 px W is
    // floored at, where the svg scales down while the heads keep their px. Labels are measured in the nodes'
    // font, bold as a pinned one; a label starts 5 px right of its bar and its 4 px halo reaches 2 px past it. A head
    // keeps 6 px of its room free, and 1 px more covers offsetWidth's rounding.
    const barW = 11, left = 4, last = vis.length - 1;
    const tot = cw.slice(0, -1).reduce((a, b) => a + b, 0) || 1;
    const columnsFor = right => {
      const span = Math.max(40, W - left - right - barW), xs = [];
      let acc = 0;
      vis.forEach((_, ci) => { xs.push(left + (vis.length === 1 ? 0 : span * acc / tot)); acc += cw[ci]; });
      return xs;
    };
    // the last two heads at their widest, probed together so that one layout measures both
    const probes = (last > 0 ? [last, last - 1] : [last]).map(ci => headOf(vis[ci], ci, null));
    hd.append(...probes);
    const [headW, prevW = 0] = probes.map(p => p.offsetWidth);
    for (const p of probes) p.remove();
    let right = W < 560 ? 86 : 124, endHead = false;
    if (headW && wide >= W) {
      const g = svg.appendChild(sv('g', { class: 'fl-node pin' }));
      const measure = textMeasurer(g);
      const labelW = Math.max(...colNodes[last].map(n => measure(n.tok || 'none')));
      measure.done();
      g.remove();
      const labels = Math.min(right, Math.ceil(labelW + 7));
      const xsEnd = columnsFor(labels);
      endHead = last > 0 && prevW + headW + 8 <= xsEnd[last] + barW - xsEnd[last - 1];
      right = endHead ? labels : Math.min(right, Math.max(labels, headW + 7 - barW));
    }
    const xs = columnsFor(right);
    // a head's room: up to the next column's, or with the last head over its bar, up to that head's widest
    const roomOf = ci => (endHead && ci === last ? headW + 7 : endHead && ci === last - 1 ? xs[last] + barW - xs[ci] - headW - 1
      : ci < last ? xs[ci + 1] - xs[ci] : right + barW);
    const nodePos = vis.map((j, ci) => {
      const ns = colNodes[ci];
      const content = Wtot * k + gap * Math.max(0, nLive[ci] - 1);
      let y = (H - content) / 2;
      const m = new Map();
      for (const n of ns) {
        const h = n.w * k;
        m.set(n.tok, { y0: y, y1: y + h, n });
        if (h > 0) y += h + gap;
      }
      return m;
    });
    // Ribbon slots within nodes, stacked as flowOrder counted them.
    const slot = vis.map(() => new Map());
    flowStack(pool, vis, rank, (a, b) => (a.decl - b.decl) || (b.rows - a.rows)).forEach((cs, ci) => {
      const top = new Map();
      for (const c of cs) {
        const t = c.vals[vis[ci]], y = top.has(t) ? top.get(t) : nodePos[ci].get(t).y0, h = w.get(c.id) * k;
        slot[ci].set(c.id, [y, y + h]);
        top.set(t, y + h);
      }
    });
    const pathOf = c => {
      const P = vis.map((_, ci) => slot[ci].get(c.id));
      let dd = `M${xs[0]},${P[0][0]}H${xs[0] + barW}`;
      for (let ci = 1; ci < vis.length; ci++) {
        const x0 = xs[ci - 1] + barW, x1 = xs[ci], mx = (x0 + x1) / 2;
        dd += `C${mx},${P[ci - 1][0]} ${mx},${P[ci][0]} ${x1},${P[ci][0]}H${x1 + barW}`;
      }
      const n = vis.length - 1;
      dd += `V${P[n][1]}H${xs[n]}`;
      for (let ci = n; ci >= 1; ci--) {
        const x0 = xs[ci - 1] + barW, x1 = xs[ci], mx = (x0 + x1) / 2;
        dd += `C${mx},${P[ci][1]} ${mx},${P[ci - 1][1]} ${x0},${P[ci - 1][1]}H${xs[ci - 1]}`;
      }
      return dd + 'Z';
    };
    const ribG = svg.querySelector('.ribs'), nodeG = svg.querySelector('.nodes');
    const have = new Map([...ribG.children].map(p => [p.dataset.c, p]));
    const colAx = d.axes[colorBy];
    const drawOrder = [...pool].sort((a, b) => (b.decl - a.decl) || (w.get(b.id) - w.get(a.id)));
    for (const c of drawOrder) {
      let p = have.get(c.id);
      const fresh = !p;
      if (!p) {
        p = sv('path', { class: 'fl-rib' + (c.decl ? ' decl' : '') });
        p.dataset.c = c.id;
        ribG.append(p);
      }
      // A ribbon hidden before and after keeps its path: redrawing thousands of invisible ones costs every update.
      if (rebuild || fresh || drawnOn(c) || p._on) {
        const dd = pathOf(c);
        if (rebuild || fresh) p.setAttribute('d', dd);
        p.style.d = `path("${dd}")`;
      }
      p._on = drawnOn(c);
      p.style.fill = (c.vals[colorBy] && colAx.valueColor[c.vals[colorBy]]) || this.noneColor();
      p.classList.toggle('off', !drawnOn(c));
      p.classList.toggle('near', near.has(c.id));
      p.classList.toggle('alt', lift && c.free && !c.on);
      p.classList.toggle('cur', !!this.cur && c.id === this.cur.id);
      p.classList.toggle('dimf', !!this.formSel && !(this.formSel in c.forms));
      have.delete(c.id);
    }
    for (const p of have.values()) p.remove();
    const haveN = new Map([...nodeG.children].map(g => [g.dataset.key, g]));
    vis.forEach((j, ci) => {
      const ax = d.axes[j];
      for (const [t, pos] of nodePos[ci]) {
        const key = j + ':' + t;
        let g = haveN.get(key);
        if (!g) {
          g = sv('g', { class: 'fl-node' });
          g.dataset.key = key;
          g.dataset.ax = j;
          g.dataset.tok = t;
          g.append(sv('rect', { class: 'bar', width: barW, rx: 3 }), sv('text', { 'dominant-baseline': 'middle' }));
          nodeG.append(g);
        }
        haveN.delete(key);
        const r = g.firstChild, tx = g.lastChild;
        const h = Math.max(0, pos.y1 - pos.y0);
        // Travel with the ribbons. The attribute places the bar without CSS x.
        r.setAttribute('x', xs[ci]);
        r.style.x = xs[ci] + 'px';
        r.style.y = pos.y0 + 'px';
        r.style.height = h + 'px';
        if (rebuild) { r.setAttribute('y', pos.y0); r.setAttribute('height', h); }
        const col = t ? ax.valueColor[t] : this.noneColor();
        r.style.fill = col;
        r.style.stroke = col;
        r.style.color = col;
        tx.textContent = t || 'none';
        tx.setAttribute('x', 0);
        tx.setAttribute('y', 0);
        tx.style.transform = `translate(${xs[ci] + barW + 5}px, ${(pos.y0 + pos.y1) / 2}px)`;
        tx.style.fill = t ? (this.theme === 'light' ? mix(col, 0.62, '#000000') : mix(col, 0.85, '#ffffff')) : '#6b7589';
        tx.style.fontStyle = t ? '' : 'italic';
        tx.style.fontSize = h >= 12 ? '11.5px' : '10px';
        tx.style.opacity = h > 0 ? (h < 3 && !this.hyp ? 0.55 : 1) : 0;
        g.classList.toggle('zero', h <= 0);
        g.classList.toggle('empty', !t);
        g.classList.toggle('declonly', pos.n.declOnly);
        g.classList.toggle('pin', this.pins.get(j) === t);
        g.classList.toggle('ruled', this.flowRuled(j, t));
      }
    });
    for (const g of haveN.values()) g.remove();
    const oldLeft = new Map([...hd.children].map(h => [h.dataset.ax, getComputedStyle(h).left]));
    const headLeft = ci => (endHead && ci === last ? xs[ci] + barW : xs[ci]) + 'px';
    hd.replaceChildren();
    vis.forEach((j, ci) => {
      // A squeezed header keeps its whole label (fitFlowHeads) and drops its count, so no two overlap.
      // every head is placed in the layout's px, as the bars are; the end head's left is its bar's right edge, and
      // its CSS shifts it left by its own width (.fl-head.end)
      const h = headOf(j, ci, roomOf(ci));
      if (endHead && ci === last) h.classList.add('end');
      h.dataset.ax = j;
      h.style.left = oldLeft.get(h.dataset.ax) ?? headLeft(ci);
      this.bindColorBy(h, j);
      lifecycle.listen(h, 'dblclick', () => { this.moved(); this.focusAxis = j; this.renderFlowCard(); });
      h.append(el('button', { class: 'zoom', title: 'zoom into this axis', onclick: e => { e.stopPropagation(); this.moved(); this.focusAxis = j; this.renderFlowCard(); } }, '⤢'));
      hd.append(h);
    });
    this.fitFlowHeads(hd);  // Measures the new heads at their old positions before they move.
    if (oldLeft.size) [...hd.children].forEach((h, ci) => { h.style.left = headLeft(ci); });
    const lg = wrap.querySelector('.fl-legend');
    const widthIs = { all: 'one per combination, seen or declared', corpus: 'one per seen combination',
      freq: this.scale === 'rows' ? 'historical rows' : 'log of historical rows' }[this.sizing];
    lg.replaceChildren(...[
      el('span', null, el('span', { class: 'sw', style: { background: colAx.color } }), `colour = ${colAx.label}`),
      el('span', null, `width = ${widthIs}`),
      this.hyp ? el('span', null, el('span', { class: 'sw', style: { background: 'rgba(255,255,255,.18)' } }), 'faint = declared, never printed') : null,
      lift ? el('span', null, el('span', { class: 'sw', style: { background: 'rgba(255,255,255,.08)' } }), 'dimmed = not with your pins') : null,
      this.hyp && d.declared && d.declared.complete === false ? el('span', { class: 'faint', title: `a form that declares more than ${fmtFull(d.declared.cap_per_form)} combinations is counted, not listed` }, 'some forms declare too many to draw') : null,
      hidden ? el('span', { class: 'faint' }, `+${hidden} ax${hidden === 1 ? 'is' : 'es'} nothing here prints`) : null,
      el('span', { class: 'faint', style: { marginLeft: 'auto' } }, `${fmtFull(this.total)} rows in view`)].filter(Boolean));
  }
  // A column's name is never cut: it wraps onto two lines, then closes its letter spacing,
  // then steps down to 8 px; a squeezed name that still does not fit stands on its side, as the grid's do;
  // past that a word breaks. Measured; a card drawn hidden is left to the wrapping alone.
  fitFlowHeads(hd) {
    if (!hd.getClientRects().length) return;
    const fits = l => l.scrollWidth <= l.clientWidth + 1
      && (l.classList.contains('vert') || l.offsetHeight <= 2 * parseFloat(getComputedStyle(l).lineHeight) + 1);
    const ls = [...hd.children].map(h => h.querySelector('.l')).filter(l => l && l.clientWidth);
    const stuck = [];
    for (const l of ls) {
      if (fits(l)) continue;
      l.classList.add('sq');
      for (let px = parseFloat(getComputedStyle(l).fontSize); !fits(l) && px > 8; ) {
        px = Math.max(8, px - 0.5);
        l.style.fontSize = px + 'px';
      }
      if (!fits(l)) stuck.push(l);
    }
    if (stuck.some(l => l.parentNode.classList.contains('tight')))
      for (const l of ls) if (l.parentNode.classList.contains('tight')) { l.classList.remove('sq'); l.style.fontSize = ''; l.classList.add('vert'); }
    for (const l of ls) if (!fits(l)) l.classList.add('brk');
    // The count line steps down to 9 px when too wide; a head with the mark then drops its count, never the mark.
    for (const h of hd.children) {
      const s = h.querySelector('.s');
      if (!s || !s.clientWidth || s.scrollWidth <= s.clientWidth + 1) continue;
      for (let px = parseFloat(getComputedStyle(s).fontSize); s.scrollWidth > s.clientWidth + 1 && px > 9; ) {
        px = Math.max(9, px - 0.5);
        s.style.fontSize = px + 'px';
      }
      if (s.scrollWidth > s.clientWidth + 1 && h.querySelector('.orth')) h.classList.add('nocount');
    }
    let tall = 0;
    for (const h of hd.children) tall = Math.max(tall, h.offsetHeight);
    hd.style.height = Math.max(38, Math.ceil(tall) + 2) + 'px';
  }
  flowRuled(j, t) {
    return !!this.flowLift && this.pinRuled(j, t);
  }
  // Over `drawn`, the combinations a pick of it would draw, and the `pins` that count.
  ruledWhy(j, t, drawn = this.pickPool(this.pickWide(j, t)), pins = this.pins) {
    const d = this.doc, b = pinBlockers(drawn.map(c => c.vals), pins, j, t);
    const list = b.axes.map(a => `${d.axes[a].label} ${pins.get(a) || 'none'}`).join(', ');
    return b.how === 'each' ? `not with ${list}: unpin ${b.axes.length === 1 ? 'it' : 'them'} first`
      : b.how === 'either' ? `not with ${list} together: unpin ${b.axes.length === 1 ? 'it' : 'one of them'} first`
        : `not with your pins together (${list}): unpin some first`;
  }
  // A cell, like a path, needs a combination that keeps every pin: the pins none of its combinations print.
  cellWhy(cs) {
    const name = ([k, v]) => `${this.doc.axes[k].label} ${v || 'none'}`;
    const miss = [...this.pins].filter(([k, v]) => !cs.some(c => c.vals[k] === v));
    return miss.length ? `not with ${miss.map(name).join(', ')}: unpin ${miss.length === 1 ? 'it' : 'them'} first`
      : `not with your pins together (${[...this.pins].map(name).join(', ')}): unpin some first`;
  }
  missedPins(c) {
    return [...this.pins].filter(([j, t]) => c.vals[j] !== t).map(([j, t]) => `${this.doc.axes[j].label} ${t || 'none'}`).join(', ');
  }
  bindFlow(svg) {
    const lifecycle = this.lifecycle;
    lifecycle.listen(svg, 'mousemove', e => {
      const rib = e.target.closest('.fl-rib');
      const node = e.target.closest('.fl-node');
      // Show All Paths lights every path drawn through the mark, whatever the pins.
      const L = this.flowLift, drawn = L ? L.free : this.act;
      if (node) {
        const j = +node.dataset.ax, t = node.dataset.tok;
        const ids = new Set(drawn.filter(c => c.vals[j] === t).map(c => c.id));
        const coin = this.coinFor(j, t, L ? new Map() : this.pins);
        this.hot({ combos: ids, axis: j, coin: coin && { axis: j, keys: coin } });
        const d = this.doc, ax = d.axes[j];
        let rows = 0, n = 0, nd = 0;
        for (const c of drawn) if (c.vals[j] === t) { if (c.decl) nd++; else { rows += c.eff; n++; } }
        const info = t ? (d.tokens[t] || {}) : {};
        this.tip(e, `<div class="h" style="color:${ax.valueColor[t] || '#aab'}">${esc(t || '— no ' + ax.label.toLowerCase())}</div>`
          + (info.text ? `<div>${esc(info.text)}</div>` : '')
          + `<div class="r">${n} seen combination${n === 1 ? '' : 's'} · ${fmtFull(rows)} rows${nd ? ` · ${nd} declared` : ''}</div>`
          + (this.flowRuled(j, t) ? `<div class="r warn">${esc(this.ruledWhy(j, t))}</div>`
            : `<div class="r faint">click to ${this.pins.get(j) === t ? 'unpin' : L ? 'pin it' : 'keep only these paths'}</div>`));
      } else if (rib) {
        const c = this.comboById[rib.dataset.c];
        if (!c || !(c.on || (L && c.free))) return;
        this.hot({ combos: new Set([c.id]), axes: this.comboAxes(c) });
        const fs = c.formIds.filter(f => this.F.has(f)).map(f => this.formById[f].opcode_hex || f);
        this.tip(e, `<div class="h"><span class="m">${esc(this.doc.mnemonic)}</span>${esc(c.mods ? '.' + c.mods : '')}</div>`
          + (c.twinOf ? `<div class="r">declared by these forms · printed only by others (${fmtFull(this.comboById[c.twinOf].rows)} rows)</div>`
            : c.decl ? '<div class="r">declared by the schema · never printed</div>'
              : `<div class="r">${fmtFull(c.eff)} rows${c.on ? ` · ${fmtPct(c.eff, this.total)} of view` : ''}</div>`)
          + `<div class="r">form${fs.length === 1 ? '' : 's'} ${esc(fs.slice(0, 6).join(' '))}${fs.length > 6 ? ' …' : ''}</div>`
          + (c.on ? '' : `<div class="r warn">${esc(`not with ${this.missedPins(c)}: unpin to pick it`)}</div>`));
      }
      // Blank space and a path the pins rule out keep the last line or value lit, with its tip, so the diagram
      // does not flicker between lines; only leaving the diagram clears it.
    });
    lifecycle.listen(svg, 'mouseleave', e => { this.hot(null); this.tip(e, null); });
    lifecycle.listen(svg, 'click', e => {
      const node = e.target.closest('.fl-node');
      const rib = e.target.closest('.fl-rib');
      // A click on blank space clears what the hover left lit (a tap on a touch screen has no leave).
      if (!node && !rib) { this.hot(null); this.tipOff(); return; }
      // A value or path the pins rule out does nothing (its hover says which pin).
      const c = rib && this.comboById[rib.dataset.c];
      if (node ? this.flowRuled(+node.dataset.ax, node.dataset.tok) : c && !c.on) return;
      this.tipOff();
      if (node) this.pin(+node.dataset.ax, node.dataset.tok);
      else if (rib && this.comboById[rib.dataset.c] && this.comboById[rib.dataset.c].on) this.selectCombo(rib.dataset.c);
    });
  }
  renderAxisFocus(wrap, j) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const d = this.doc, ax = d.axes[j];
    wrap.replaceChildren();
    const cls = d.classes[ax.class] || {};
    wrap.append(el('div', { class: 'fx-head', style: { '--ax': ax.color } },
      el('button', { class: 'at-btn', onclick: () => { this.moved(); this.focusAxis = null; this.renderFlowCard(); } }, '← all modifiers'),
      el('span', { class: 'fx-title' }, ax.label), el('span', { class: 'muted' }, cls.text || '')));
    // What the flow would draw for each value of axis j with that axis free.
    const stats = new Map();
    // Show All Paths: every bar as if nothing were pinned.
    const lift = this.lifted();
    const inView = c => (lift || this.matches(c, this.pins, j)) && c.formIds.some(f => this.F.has(f))
      && (!this.ptxPin || this.ptxLinked(c, this.ptxPin));
    for (const c of d.combos.concat(this.decl)) {
      if (!inView(c)) continue;
      if (c.decl && !this.hyp) continue;
      if (c.twinOf && inView(this.comboById[c.twinOf])) continue;
      const t = c.vals[j];
      const s = stats.get(t) || { rows: 0, n: 0, nd: 0, w: 0, ptx: new Map(), forms: new Set(), archs: new Set() };
      s.w += ribbonWidth(c, this.sizing, this.scale);
      if (c.decl) s.nd++; else { s.rows += c.eff; s.n++; for (const a of c.archs || []) s.archs.add(a); }
      for (const f of c.formIds) if (this.F.has(f)) s.forms.add(f);
      for (const x of (c.ptx && c.ptx.oracle) || []) if (x.n_sass <= 2) s.ptx.set(x.ptx, (s.ptx.get(x.ptx) || 0) + 1);
      stats.set(t, s);
    }
    const ruled = t => this.pinRuled(j, t);
    const byRows = this.sizing === 'freq';
    const size = s => (s ? s.w : 0);
    const max = Math.max(1e-9, ...[...stats.values()].map(size));
    const list = el('div', { class: 'fx-list' });
    const vals = [...ax.values].sort((a, b) => size(stats.get(b.tok)) - size(stats.get(a.tok))
      || ((stats.get(b.tok) || {}).rows || 0) - ((stats.get(a.tok) || {}).rows || 0));
    for (const v of vals) {
      const s = stats.get(v.tok);
      const info = v.tok ? (d.tokens[v.tok] || {}) : { text: `no ${ax.label.toLowerCase()} modifier printed` };
      const col = v.tok ? ax.valueColor[v.tok] : this.noneColor();
      const nCombos = s ? s.n + s.nd : 0;
      const no = ruled(v.tok);
      const row = el('div', { class: 'fx-row' + (s ? '' : ' off') + (this.pins.get(j) === v.tok ? ' pin' : '') + (v.seen ? '' : ' decl') + (no ? ' ruled' : ''),
        title: no ? this.ruledWhy(j, v.tok) : null,
        onclick: () => { if (no) return; this.focusAxis = null; this.pin(j, v.tok); } },
      el('span', { class: 'k', style: { color: col } }, v.tok || 'none'),
      el('span', { class: 'b' }, el('i', { style: { width: `${s ? Math.max(1.5, 100 * size(s) / max) : 0}%`, background: col } })),
      el('span', { class: 'n' }, !s ? '—' : byRows ? (s.rows ? fmtN(s.rows) : '0')
        : `${fmtN(nCombos)} combination${nCombos === 1 ? '' : 's'}`),
      el('span', { class: 'd' }, info.text || ''),
      el('span', { class: 'm' }, s ? [
        `${s.n} seen`, s.nd ? ` · ${s.nd} declared` : '', !byRows ? ` · ${fmtN(s.rows)} rows` : '',
        ` · ${s.forms.size} form${s.forms.size === 1 ? '' : 's'}`,
        s.ptx.size ? this.fxPtx(j, v.tok, s.ptx) : null] : 'not with your other choices'),
      s && s.n ? el('span', { class: 'sm', title: 'SMs whose corpus prints it' }, d.archs.map(a => el('i', {
        class: s.archs.has(a.arch) ? 'on' : '' }, a.arch.replace(/^sm_/, '')))) : null);
      lifecycle.listen(row, 'mouseenter', () => this.hot({ axis: j, combos: new Set(this.act.filter(c => c.vals[j] === v.tok).map(c => c.id)) }));
      lifecycle.listen(row, 'mouseleave', () => this.hot(null));
      list.append(row);
    }
    wrap.append(list);
  }
  // The most frequent PTX, the rest on a click.
  fxPtx(j, tok, counts) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const key = j + ':' + tok, all = this.fxOpen.has(key);
    const names = [...counts].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([p]) => p);
    const shown = all || names.length <= 7 ? names : names.slice(0, 6);
    return el('span', { class: 'px' }, ' · ', shown.join('  '), names.length > shown.length || all && names.length > 7
      ? el('button', { class: 'at-more fx-more', onclick: e => { e.stopPropagation(); this.toggleFx(key); } },
        all ? 'fewer' : `+${names.length - shown.length} more`) : null);
  }
  renderComboList(wrap) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const d = this.doc;
    wrap.replaceChildren();
    const list = el('div', { class: 'cb-list' });
    // Show All Paths: every combination in view, in the same order.
    const lift = this.lifted();
    const all = lift ? d.combos.concat(this.decl).filter(c => c.free)
      .sort((a, b) => (a.decl - b.decl) || (b.eff - a.eff) || (!!b.twinOf - !!a.twinOf)) : this.act;
    // A bar only by frequency: the unit modes give every row one unit.
    const bars = this.sizing === 'freq';
    const max = Math.max(1e-9, ...all.map(c => ribbonWidth(c, 'freq', this.scale)));
    const shown = this.combosAll || this.isFull('flow') ? all : all.slice(0, 600);
    for (const c of shown) {
      const head = el('span', { class: 'h' }, el('span', { class: 'm' }, d.mnemonic));
      c.vals.forEach((t, j) => { if (t) head.append(el('span', { style: { color: d.axes[j].valueColor[t] } }, '.' + t)); });
      const row = el('div', { class: 'cb-row' + (this.cur && c.id === this.cur.id ? ' cur' : '') + (c.decl ? ' decl' : '') + (c.on ? '' : ' ruled'),
        title: c.on ? null : `not with ${this.missedPins(c)}: unpin to pick it` },
        head, el('span', { class: 'n' }, c.decl ? 'declared' : fmtFull(c.eff)),
        bars ? el('span', { class: 'bar' }, el('i', { style: { width: `${c.decl ? 0 : Math.max(0.5, 100 * ribbonWidth(c, 'freq', this.scale) / max)}%` } })) : null);
      row.dataset.c = c.id;
      list.append(row);
    }
    if (all.length > shown.length) {
      list.append(el('div', { class: 'at-note' }, `${fmtFull(all.length - shown.length)} more — ${lift ? '' : 'pin a modifier to narrow, or '}`,
        el('button', { class: 'at-more', onclick: () => this.showAll('combosAll', true) }, `show all ${fmtFull(all.length)}`)));
    }
    lifecycle.listen(list, 'click', e => { const r = e.target.closest('.cb-row:not(.ruled)'); if (r) this.selectCombo(r.dataset.c); });
    lifecycle.listen(list, 'mouseover', e => { const r = e.target.closest('.cb-row'); if (r) this.hot({ combos: new Set([r.dataset.c]) }); });
    lifecycle.listen(list, 'mouseleave', () => this.hot(null));
    wrap.append(list);
    // Only the list scrolls to its current row: scrollIntoView also scrolled the page, so in KernelScope's docked atlas
    // pane an instruction opened past its own title.
    if (this.cur) lifecycle.frame(() => {
      const r = list.querySelector('.cb-row.cur');
      if (!r) return;
      // rectangles are in screen px and scrollTop in the page's, which differ at an embed's UI scale
      const lr = list.getBoundingClientRect(), rr = r.getBoundingClientRect(), z = uiZoom();
      if (rr.top < lr.top) list.scrollTop += (rr.top - lr.top) / z;
      else if (rr.bottom > lr.bottom) list.scrollTop += (rr.bottom - lr.bottom) / z;
    });
  }
}
