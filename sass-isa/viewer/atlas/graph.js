// Layout maths for the PTX bridge, the flow ribbons and the axis grid.
import { regCount, sv } from './base.js';

// By class, as the attached SVG's CSS draws them; an estimate where nothing is laid out. done() removes the probe.
function textMeasurer(svg) {
  const probe = sv('text', { x: -1000, y: -1000, 'aria-hidden': 'true' });
  svg.append(probe);
  const memo = new Map();
  const width = (s, cls = '') => {
    const k = cls + '\u0000' + s;
    if (!memo.has(k)) {
      probe.setAttribute('class', cls);
      probe.textContent = s;
      memo.set(k, probe.getComputedTextLength() || String(s).length * 7);
    }
    return memo.get(k);
  };
  width.done = () => probe.remove();
  return width;
}
function ptxFilter(links, headOf, q) {
  q = String(q || '').trim().toLowerCase();
  if (!q) return links;
  return links.filter(l => l.p.toLowerCase().includes(q) || String(headOf(l.c)).toLowerCase().includes(q));
}
// Each head's strongest link first (a tie goes to the PTX heavier over all heads), then the heaviest of
// the rest, so every head drawn keeps a link.
function ptxPick(headIds, links, k) {
  const w = new Map();
  for (const l of links) w.set(l.p, (w.get(l.p) || 0) + l.s);
  const best = new Map();
  for (const l of links) {
    const b = best.get(l.c);
    if (!b || l.s > b.s || (l.s === b.s && w.get(l.p) > w.get(b.p))) best.set(l.c, l);
  }
  const out = [];
  for (const id of headIds) {
    const b = best.get(id);
    if (b && out.length < k && !out.includes(b.p)) out.push(b.p);
  }
  for (const [p] of [...w].sort((a, b) => b[1] - a[1])) {
    if (out.length >= k) break;
    if (!out.includes(p)) out.push(p);
  }
  return out;
}
// Each at least `pitch` below the one before, all within [lo, hi]; want NaN = no preference.
function alignRows(want, pitch, lo, hi) {
  const ys = want.slice();
  let prev = lo - pitch;
  for (let i = 0; i < ys.length; i++) prev = ys[i] = Math.max(Number.isFinite(want[i]) ? want[i] : -Infinity, prev + pitch);
  let next = hi + pitch;
  for (let i = ys.length - 1; i >= 0; i--) next = ys[i] = Math.min(ys[i], next - pitch);
  prev = lo - pitch;
  for (let i = 0; i < ys.length; i++) prev = ys[i] = Math.max(ys[i], prev + pitch);
  return ys;
}
// By the weighted mean rank of the heads they link to, so links run level instead of crossing.
function ptxOrder(ptxs, links, headRank) {
  const acc = new Map(ptxs.map(p => [p, [0, 0]]));
  for (const l of links) {
    const a = acc.get(l.p);
    if (a && headRank.has(l.c)) { a[0] += headRank.get(l.c) * l.s; a[1] += l.s; }
  }
  const bary = p => (acc.get(p)[1] ? acc.get(p)[0] / acc.get(p)[1] : Infinity);
  return [...ptxs].sort((x, y) => bary(x) - bary(y) || acc.get(y)[1] - acc.get(x)[1] || (x < y ? -1 : x > y ? 1 : 0));
}
// A PTX lights itself, its links and their heads; heads light themselves, their links and the PTX at the
// other end; both (a link) light that one link. {links, ptx, heads}.
function bridgeHot(links, spec) {
  const out = { links: new Set(), ptx: new Set(), heads: new Set() };
  const combos = spec && spec.combos, p = spec && spec.ptx;
  if (!combos && !p) return out;
  links.forEach((l, i) => {
    if (p ? l.p === p && (!combos || combos.has(l.c)) : combos.has(l.c)) {
      out.links.add(i);
      out.ptx.add(l.p);
      out.heads.add(l.c);
    }
  });
  if (p) out.ptx = new Set([p]);
  for (const c of combos || []) out.heads.add(c);
  return out;
}
// `head` = a head's modifiers ('' = plain), `ptx` = a PTX instruction ('~' first: shared lines). A seen head
// becomes the current combination; a declared one is pinned as a hypothesis ({pins, hyp}); a PTX is pinned
// in the mode that links it, exact lowerings first. null: the document holds none of it.
function bridgeRoute(doc, decl, st, canAll) {
  if (!doc || !st) return null;
  if (st.head != null) {
    const mods = String(st.head);
    const seen = doc.combos.find(c => c.mods === mods);
    if (seen) return { sel: seen.id, head: seen.ptx ? seen.id : null };
    const d = (decl || []).find(c => c.mods === mods && !c.twinOf);
    return d && canAll ? { pins: d.vals.map((t, j) => [j, t]), hyp: true } : null;
  }
  if (!st.ptx) return null;
  const raw = String(st.ptx);
  const want = raw.startsWith('~') ? 'corpus' : null;
  const p = want ? raw.slice(1) : raw;
  const links = mode => doc.combos.some(c => c.ptx && ((mode === 'exact' ? c.ptx.oracle : c.ptx.corpus) || []).some(x => x.ptx === p));
  const mode = want ? (links('corpus') ? 'corpus' : null) : links('exact') ? 'exact' : links('corpus') ? 'corpus' : null;
  if (!mode) return null;
  const def = doc.combos.some(c => c.ptx && c.ptx.oracle && c.ptx.oracle.length) ? 'exact' : 'corpus';
  return { ptx: p, mode, def };
}
// The mirror of a PTX pin: the head, the PTX it links to and the other heads those PTX link to. capP and
// capH cut the compact bridge (the head always stays); the totals are uncut. null when the head has no link.
function bridgeFocus(headIds, links, focus, capP = Infinity, capH = Infinity) {
  const w = new Map();
  for (const l of links) w.set(l.p, (w.get(l.p) || 0) + l.s);
  const own = links.filter(l => l.c === focus)
    .sort((a, b) => b.s - a.s || w.get(b.p) - w.get(a.p) || (a.p < b.p ? -1 : a.p > b.p ? 1 : 0));
  if (!own.length || !headIds.includes(focus)) return null;
  const all = [...new Set(own.map(l => l.p))];
  const related = ps => headIds.filter(id => id === focus || links.some(l => l.c === id && ps.has(l.p)));
  const ptxs = all.slice(0, capP), rel = related(new Set(ptxs));
  const keep = new Set([focus, ...rel.filter(id => id !== focus).slice(0, Math.max(0, capH - 1))]);
  return { heads: rel.filter(id => keep.has(id)), ptxs, nPtx: all.length, nHeads: related(new Set(all)).length };
}
// Up and down a column, Home and End to its ends, left and right to the nearest linked node of the other
// column (the nearest of all when none). Returns `i` when there is nowhere to go.
function bridgeStep(nodes, i, key) {
  const me = nodes[i];
  if (!me) return i;
  const col = nodes.map((n, k) => k).filter(k => nodes[k].col === me.col).sort((a, b) => nodes[a].y - nodes[b].y);
  const at = col.indexOf(i);
  if (key === 'ArrowUp') return col[Math.max(0, at - 1)];
  if (key === 'ArrowDown') return col[Math.min(col.length - 1, at + 1)];
  if (key === 'Home') return col[0];
  if (key === 'End') return col[col.length - 1];
  if (key !== 'ArrowLeft' && key !== 'ArrowRight') return i;
  const want = key === 'ArrowLeft' ? 0 : 1;
  if (me.col === want) return i;
  const other = nodes.map((n, k) => k).filter(k => nodes[k].col === want);
  const linked = other.filter(k => me.nb && me.nb.has(nodes[k].k));
  let best = i, bd = Infinity;
  for (const k of linked.length ? linked : other) {
    const dy = Math.abs(nodes[k].y - me.y);
    if (dy < bd) { bd = dy; best = k; }
  }
  return best;
}
// The sentence names spaced engine registers (R32, R64 …) as a listing would: R2, R4 … aligned to width.
function regNamer() {
  const map = new Map();
  let r = 2, ur = 4, p = 1, up = 1;
  const width = (regs, kind) => Math.max(1, regCount(regs.filter(x => x.kind === kind)));
  return (text, regs = []) => String(text || '').replace(/\b(UR|R|UP|P)(\d+)\b/g, (m, k, n) => {
    const key = k + n;
    if (map.has(key)) return map.get(key);
    let out;
    if (k === 'R') {
      const w = width(regs, 'R'), al = Math.max(2, w >= 4 ? 4 : w);
      r = Math.ceil(r / al) * al;
      out = 'R' + r;
      r += Math.max(2, w);
    } else if (k === 'UR') {
      const w = width(regs, 'UR'), al = Math.max(2, w >= 4 ? 4 : w);
      ur = Math.ceil(ur / al) * al;
      out = 'UR' + ur;
      ur += Math.max(2, w);
    } else if (k === 'P') out = 'P' + (p++);
    else out = 'UP' + (up++);
    map.set(key, out);
    return out;
  });
}
// Modifier paths. "all encodings" and "corpus only" weigh every drawn combination one unit; "by frequency"
// weighs its corpus rows, linear or log (a declared combination has none). Ribbons between adjacent
// columns merge by their two nodes: per column pair, [[a, b, weight]].
function flowEdges(all, vis, wt) {
  return vis.slice(0, -1).map((j, ci) => {
    const m = new Map();
    for (const c of all) {
      const x = wt(c);
      if (!x) continue;
      const k = c.vals[j] + '\u0000' + c.vals[vis[ci + 1]];
      const e = m.get(k);
      if (e) e[2] += x; else m.set(k, [c.vals[j], c.vals[vis[ci + 1]], x]);
    }
    return [...m.values()];
  });
}
// Two ribbons cross when their ranks run opposite ways.
function flowCrossings(edges, ra, rb) {
  let n = 0;
  for (let i = 0; i < edges.length; i++) {
    const [a1, b1, w1] = edges[i];
    for (let k = i + 1; k < edges.length; k++) {
      const [a2, b2, w2] = edges[k];
      if ((ra.get(a1) - ra.get(a2)) * (rb.get(b1) - rb.get(b2)) < 0) n += w1 * w2;
    }
  }
  return n;
}
// Ribbons alike on the visible columns draw as one: [{vals, w}].
function flowLanes(all, vis, wt) {
  const m = new Map();
  for (const c of all) {
    const x = wt(c);
    if (!x) continue;
    const key = vis.map(j => c.vals[j]).join('\u0000'), e = m.get(key);
    if (e) e.w += x; else m.set(key, { vals: c.vals, w: x });
  }
  return [...m.values()];
}
// Per column: by node, then as they sat in the column before (a sweep); the first column by the columns
// after it. Two ribbons trade places only where their nodes do, so every pair crosses as little as it can.
function stackFirst(items, vis, rank, tie = () => 0) {
  const R = (c, ci) => rank[ci].get(c.vals[vis[ci]]);
  return items.slice().sort((a, b) => {
    for (let ci = 0; ci < vis.length; ci++) { const x = R(a, ci) - R(b, ci); if (x) return x; }
    return tie(a, b);
  });
}
function flowStack(items, vis, rank, tie) {
  const R = (c, ci) => rank[ci].get(c.vals[vis[ci]]);
  let cur = stackFirst(items, vis, rank, tie);
  const out = [cur];
  // Array.prototype.sort is stable: a node's ribbons keep the previous column's order.
  for (let ci = 1; ci < vis.length; ci++) out.push(cur = cur.slice().sort((a, b) => R(a, ci) - R(b, ci)));
  return out;
}
// Walking the stack at ci-1, a ribbon crosses every one above it with a lower node at ci (a Fenwick tree
// sums their weight); a counting sort then gives the stack at ci. A search calls this hundreds of times,
// so each lane's value index per column is cached.
const LANE_IDS = new WeakMap();
function stackCrossings(lanes, vis, rank) {
  const n = lanes.length, m = vis.length, vk = vis.join(',');
  let ids = LANE_IDS.get(lanes);
  if (!ids || ids.vk !== vk) {
    ids = { vk, cols: vis.map(j => {
      const vals = [], at = new Map();
      const idx = Int32Array.from(lanes, l => { const t = l.vals[j]; if (!at.has(t)) { at.set(t, vals.length); vals.push(t); } return at.get(t); });
      return { vals, idx };
    }) };
    LANE_IDS.set(lanes, ids);
  }
  const key = ids.cols.map(({ vals, idx }, ci) => {
    const r = Int32Array.from(vals, t => rank[ci].get(t));
    return idx.map(v => r[v]);
  });
  const w = Float64Array.from(lanes, l => l.w);
  let perm = Int32Array.from(Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    for (let ci = 0; ci < m; ci++) { const x = key[ci][a] - key[ci][b]; if (x) return x; }
    return 0;
  }));
  let tmp = new Int32Array(n), total = 0;
  for (let ci = 1; ci < m; ci++) {
    const k = key[ci], K = rank[ci].size, bit = new Float64Array(K + 1), cnt = new Int32Array(K + 1);
    let seen = 0, top = -1;
    for (let x = 0; x < n; x++) {
      const p = perm[x], r = k[p];
      if (r < top) {
        let le = 0;
        for (let i = r + 1; i > 0; i -= i & -i) le += bit[i];
        total += w[p] * (seen - le);
      } else top = r;
      for (let i = r + 1; i <= K; i += i & -i) bit[i] += w[p];
      seen += w[p];
      cnt[r + 1]++;
    }
    for (let i = 1; i <= K; i++) cnt[i] += cnt[i - 1];
    for (let x = 0; x < n; x++) tmp[cnt[k[perm[x]]]++] = perm[x];
    [perm, tmp] = [tmp, perm];
  }
  return total;
}
function ribbonWidth(c, sizing, scale) {
  if (sizing !== 'freq') return 1;
  if (c.decl) return 0;
  return scale === 'rows' ? c.eff : Math.log2(1 + Math.max(1, c.eff));
}
// By frequency, the balanced (log) width of all its rows, so log and linear keep one order.
function orderWeight(c, sizing) {
  if (sizing === 'all') return 1;
  if (c.decl) return 0;
  return sizing === 'corpus' ? 1 : Math.log2(1 + Math.max(1, c.rows));
}
// Whether the tuples are every pick of one value per axis among the values they use. Meaningful only with
// two axes of more than one value (`sizes`).
function productOf(tuples) {
  const keys = new Set(), vals = [];
  for (const t of tuples) {
    keys.add(t.join('\u0000'));
    t.forEach((v, j) => { (vals[j] = vals[j] || new Set()).add(v); });
  }
  const sizes = vals.map(s => s.size).filter(n => n > 1);
  const prod = sizes.reduce((a, b) => a * b, 1);
  return { n: keys.size, sizes, full: sizes.length >= 2 && keys.size === prod };
}
// The "(⊥)" mark: axis j is orthogonal when each of its values goes with every combination of the other
// axes the set holds. per[j]: true, false, or null for a single-valued axis. marks[j]: every orthogonal
// axis where at least two axes vary, also where all of them are and the card's chip says so once.
function axisOrtho(tuples) {
  const keys = new Set(tuples.map(t => t.join('\u0000')));
  const n = tuples.length ? tuples[0].length : 0;
  const per = Array.from({ length: n }, (_, j) => {
    const vals = new Set(tuples.map(t => t[j]));
    if (vals.size < 2) return null;
    const rest = new Set(tuples.map(t => t.filter((_, k) => k !== j).join('\u0000')));
    return keys.size === vals.size * rest.size;
  });
  // a lone varying axis claims nothing (productOf), so it gets no mark either
  const varying = per.filter(x => x != null).length;
  return { per, marks: per.map(x => x === true && varying >= 2) };
}
const orthoAxisWords = label => `orthogonal: every value of ${label} goes with every combination of the other axes`;
// As 'axis:value' keys: the labels a hover shows in white.
function litValues(ids, byId) {
  const out = new Set();
  for (const id of ids) {
    const c = byId[id];
    if (c) c.vals.forEach((v, j) => out.add(j + ':' + v));
  }
  return out;
}
// Every combination holding it that keeps the other pins, plus each `loose` pair ([a, x, b, y]: two values
// a pick no columns can hold puts together) whose partner no pin rules out.
function coincident(tuples, j, tok, pins, loose) {
  const out = new Set();
  const P = pins || new Map();
  for (const t of tuples) {
    if (t[j] !== tok) continue;
    let ok = true;
    for (const [a, v] of P) if (a !== j && t[a] !== v) { ok = false; break; }
    if (ok) t.forEach((v, b) => { if (b !== j) out.add(b + ':' + v); });
  }
  const free = (b, y) => !P.has(b) || P.get(b) === y;
  for (const [a, x, b, y] of loose || []) {
    if (a === j && x === tok && free(b, y)) out.add(b + ':' + y);
    else if (b === j && y === tok && free(a, x)) out.add(a + ':' + x);
  }
  return out;
}
// A value is open when some combination holds it and every pin of another axis: pinning it replaces only j's pin.
function openValues(tuples, pins) {
  const out = new Set();
  for (const t of tuples) {
    let miss = -1, n = 0;
    for (const [a, v] of pins) if (t[a] !== v) { miss = a; if (++n > 1) break; }
    if (n === 0) t.forEach((v, b) => out.add(b + ':' + v));
    else if (n === 1) out.add(miss + ':' + t[miss]);
  }
  return out;
}
// {how: 'each'}: every pin no combination holding the value shares; {how: 'either'}: removing any one opens
// it; else {how: 'some'}.
function pinBlockers(tuples, pins, j, tok) {
  const others = [...pins.keys()].filter(a => a !== j);
  const holds = tuples.filter(t => t[j] === tok);
  const alone = others.filter(a => !holds.some(t => t[a] === pins.get(a)));
  if (alone.length) return { axes: alone, how: 'each' };
  const fits = skip => holds.some(t => others.every(a => a === skip || t[a] === pins.get(a)));
  const one = others.filter(a => fits(a));
  return one.length ? { axes: one, how: 'either' } : { axes: others, how: 'some' };
}

export { alignRows, axisOrtho, bridgeFocus, bridgeHot, bridgeRoute, bridgeStep, coincident, flowCrossings,
  flowEdges, flowLanes, flowStack, litValues, openValues, orderWeight, orthoAxisWords, pinBlockers,
  productOf, ptxFilter, ptxOrder, ptxPick, regNamer, ribbonWidth, stackCrossings, textMeasurer };
