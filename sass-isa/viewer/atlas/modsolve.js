// Operand modifiers: where a value prints in an operand, and which encodings agree bit for bit.
import { reEsc } from './base.js';

// {v, s, e} or null: the longest value claims first and no span is claimed twice (UTCHMMA's B has two
// carriers that both know B_KEEP). Mirrors tools/isa_atlas.py _mod_spans.
function omSpans(text, mods) {
  const t = String(text || ''), cand = [];
  (mods || []).forEach((md, j) => { if (!md.punct) for (const c of md.choices || []) if (c.name) cand.push([j, c.name]); });
  cand.sort((a, b) => b[1].length - a[1].length || a[0] - b[0]);
  const out = (mods || []).map(() => null), taken = [];
  for (const [j, v] of cand) {
    if (out[j]) continue;
    const re = new RegExp('\\.' + reEsc(v) + '(?![A-Za-z0-9_])', 'g');
    for (let m; (m = re.exec(t));) {
      const a = m.index, b = a + m[0].length;
      if (!taken.some(([x, y]) => a < y && x < b)) { taken.push([a, b]); out[j] = { v, s: a, e: b }; break; }
    }
  }
  return out;
}
// A KernelScope inline row may spell the reuse flag .r (the pattern of inline_copy.js longReuse). No listing
// prints `.r`, so an operand of either context reads through it.
const longReuse = text => String(text || '').replace(/(?<=[\p{L}\p{N}_\]|}\-])\.r(?![\p{L}\p{N}_])/gu, '.reuse');
// '' = none, null when the text cannot say (tools/isa_atlas.py _sampled_choices).
function omDetectAll(text, mods) {
  const t = longReuse(text).trim(), core = t.replace(/^[-~!]+/, ''), pre = t.slice(0, t.length - core.length);
  const spans = omSpans(t, mods);
  return (mods || []).map((md, j) => {
    const cs = md.choices || [];
    if (md.punct) {
      const on = md.punct === '|' ? core.length > 1 && core[0] === '|' && core[core.length - 1] === '|' : pre.includes(md.punct);
      return on ? ((cs.find(c => c.name) || {}).name ?? null) : '';
    }
    if (spans[j]) return spans[j].v;
    return cs.some(c => c.name === '') ? '' : null;
  });
}
function omDetect(text, md) { return omDetectAll(text, [md])[0]; }
// After the first register, or after a named descriptor's bracket (gdesc[UR4].B_KEEP; desc[UR4][R2]
// suffixes its address register); a group value also passes .reuse (R2.reuse.H0_H0); with no register,
// the end (an immediate's .H0). Mirrors tools/isa_atlas.py _suffix_at.
function suffixAt(t, group) {
  let start = 0;
  const nb = /^[A-Za-z_]\w*\[[^\]]*\]/.exec(t);
  if (nb && t[nb[0].length] === '[') start = nb[0].length;
  const re = /\b(UR|UP|R|P)(\d+|Z|T)\b/g;
  re.lastIndex = start;
  const r = re.exec(t);
  if (!r) return t.length;
  let at = r.index + r[0].length;
  const opn = t.lastIndexOf('[', r.index), cls = t.indexOf(']', at);
  if (opn >= 0 && cls >= 0 && t.lastIndexOf(']', r.index) < opn && /[A-Za-z_]$/.test(t.slice(0, opn)) && t[cls + 1] !== '[') at = cls + 1;
  if (group && /^\.reuse(?![A-Za-z0-9_])/.test(t.slice(at))) at += 6;
  return at;
}
// A printed value swapped for the chosen one, an unprinted one placed where nvdisasm puts a suffix,
// punctuation kept (-|R4|, ~R4, !P0). `pick(mod)`: '' = none, null = leave the text as printed. An operand no
// pick changed comes back as written, an inline row's `.r` included; a changed one spells the flag .reuse.
function spellOperand(text, mods, pick) {
  const written = String(text || ''), long = longReuse(written), spelled = spellLong(long, mods, pick);
  return spelled === long ? written : spelled;
}
function spellLong(text, mods, pick) {
  const m = /^([-~!]*)(.*)$/.exec(text);
  // nvdisasm puts .reuse outside the bars: |R16|.reuse
  const bars = /^\|(.+)\|(\.reuse)?$/.exec(m[2]);
  let pre = m[1], t = m[2], abs = !!bars;
  if (abs) t = bars[1] + (bars[2] || '');
  const list = mods || [], spans = omSpans(t, list), picks = list.map(md => pick(md));
  const edits = [], adds = [];
  list.forEach((md, j) => {
    const name = picks[j];
    if (name == null) return;
    if (md.punct) {
      if (md.punct === '|') abs = !!name;
      else pre = pre.split(md.punct).join('') + (name ? md.punct : '');
      return;
    }
    const sp = spans[j], suffix = name ? '.' + name : '';
    if (sp) { if (sp.v !== name) edits.push([sp.s, sp.e, suffix]); }
    else if (suffix) adds.push([suffix, md.kind !== 'flag']);
  });
  for (const [a, b, x] of edits.sort((p, q) => q[0] - p[0])) t = t.slice(0, a) + x + t.slice(b);
  for (const [x, group] of adds) { const at = suffixAt(t, group); t = t.slice(0, at) + x + t.slice(at); }
  if (!abs) return pre + t;
  const r = /^(.*?)((?:\.reuse)?)$/.exec(t);
  return pre + '|' + r[1] + '|' + r[2];
}
const omNamesOf = md => [...new Set((md.choices || []).map(c => c.name))];
const isReservedTok = t => /^(\?\?\?\d*|INVALID\d*|UNKNOWN\d*)$/.test(t);
// Choices whose tokens all appear in the head, the most tokens first (I2F.U16 names 'U16', not '').
function jointCurrent(J, toks) {
  let best = -1, cur = [];
  (J.names || []).forEach((nm, j) => {
    const t = nm ? nm.split('.') : [];
    if (!t.every(x => toks.has(x))) return;
    if (t.length > best) { best = t.length; cur = [j]; } else if (t.length === best) cur.push(j);
  });
  return cur;
}
// On every bit the operand carrier shares with an instruction carrier, the encoding must agree with the
// value the head gives that carrier (I2F's B .H1 needs a 16-bit source). null when the head cannot say.
function omCandidates(md, name, toks) {
  if (name == null) return null;
  const ks = [];
  (md.choices || []).forEach((c, k) => { if (c.name === name) ks.push(k); });
  const joint = md.joint || [];
  if (!joint.length) return ks.map(k => md.choices[k]);
  if (!toks || joint.some(J => J.too_many)) return null;
  const curs = joint.map(J => jointCurrent(J, toks));
  if (curs.some(c => !c.length)) return null;
  const fit = ks.filter(k => joint.every((J, i) => (J.ok[k] || []).some(j => curs[i].includes(j)))).map(k => md.choices[k]);
  return !fit.length && md.truncated ? null : fit;
}
// For the note on a choice the head rules out ('.U16', '.S16').
function omNeeds(md, name) {
  const out = new Set();
  (md.choices || []).forEach((c, k) => {
    if (c.name !== name) return;
    for (const J of md.joint || []) {
      for (const j of (J.ok && J.ok[k]) || []) {
        const t = (J.names[j] || '').split('.').filter(x => x && !isReservedTok(x)).join('.');
        if (t) out.add('.' + t);
      }
    }
  });
  return [...out];
}
// Other operand modifiers whose current choice cannot coexist with `name` (both print and write a shared
// bit differently): picking `name` clears them. `pickOf(op, label)` gives {md, name} or null.
function omClashes(md, name, pickOf) {
  const out = [];
  for (const P of md.pairs || []) {
    const other = pickOf(P.op, P.label);
    if (other && omValueClash(P, md, name, other.md, other.name)) out.push({ op: P.op, label: P.label });
  }
  return out;
}
// A spelling with several encodings clashes only if all of them do.
function omValueClash(P, md, name, omd, oname) {
  if (!name || !oname) return false;
  const set = new Set(P.clash.map(([k, j]) => k + ',' + j));
  const ks = [], js = [];
  (md.choices || []).forEach((c, k) => { if (c.name === name) ks.push(k); });
  (omd.choices || []).forEach((c, j) => { if (c.name === oname) js.push(j); });
  return ks.length > 0 && js.length > 0 && ks.every(k => js.every(j => set.has(k + ',' + j)));
}
// {bit: 0|1} one encoding writes, cached per choice object.
const _choiceBits = new WeakMap();
function choiceBits(c) {
  let m = _choiceBits.get(c);
  if (!m) {
    m = {};
    for (const [wins, v] of c.writes) {
      let off = 0;
      for (const [st, ln] of wins) {
        for (let k = 0; k < ln; k++) m[st + k] = Number((BigInt(v) >> BigInt(off + k)) & 1n);
        off += ln;
      }
    }
    _choiceBits.set(c, m);
  }
  return m;
}
// Every bit both write must agree; a blank value's writes count too (its field at zero is a fact).
function compatibleChoices(a, b) {
  const x = choiceBits(a), y = choiceBits(b);
  for (const k in x) if (k in y && x[k] !== y[k]) return false;
  return true;
}
// One encoding per operand modifier, all agreeing bit for bit. The reader's choices (`active`, latest
// first by `rank`) are searched together; when they cannot all be encoded the earliest-made is dropped
// (`dropped`). The others keep their value when an encoding agrees, else take what their bits are left
// with (`forced`). Returns key -> {pick, fits, name, forced}, plus `.dropped`.
function omResolveEncodings(items) {
  const out = new Map(), taken = [], dropped = new Set();
  const ok = c => taken.every(t => compatibleChoices(c, t));
  let act = items.filter(it => it.active && it.cands && it.cands.length).sort((a, b) => (b.rank || 0) - (a.rank || 0));
  const search = list => {
    let best = null, budget = 4096;
    const walk = (i, chosen) => {
      if (best || budget-- <= 0) return;
      if (i === list.length) { best = chosen.slice(); return; }
      for (const c of list[i].cands) {
        if (!chosen.every(x => compatibleChoices(c, x))) continue;
        chosen.push(c); walk(i + 1, chosen); chosen.pop();
        if (best) return;
      }
    };
    walk(0, []);
    return best;
  };
  let best = search(act);
  while (!best && act.length) {
    dropped.add(act[act.length - 1].key);
    act = act.slice(0, -1);
    best = search(act);
  }
  act.forEach((it, i) => taken.push(best[i]));
  act.forEach((it, i) => {
    const others = taken.filter((_, j) => j !== i);
    const fits = it.cands.filter(c => others.every(t => compatibleChoices(c, t)));
    out.set(it.key, { pick: taken[i], fits: fits.length ? fits : [taken[i]], name: it.name, forced: false });
  });
  for (const it of items) {
    if (out.has(it.key)) continue;
    const mine = it.active && !dropped.has(it.key);
    const name = mine ? it.name : it.dflt, cands = mine ? it.cands : it.dfltCands;
    if (!cands || !cands.length) continue;
    const own = cands.filter(ok);
    if (own.length) {
      out.set(it.key, { pick: own[0], fits: own, name, forced: false });
      taken.push(own[0]);
      continue;
    }
    const any = (it.md.choices || []).filter(c => (!it.allowed || it.allowed.has(c)) && ok(c));
    const pick = any.find(c => !c.name) || any[0];
    if (!pick) continue;
    out.set(it.key, { pick, fits: any.filter(c => c.name === pick.name), name: pick.name, forced: true });
    taken.push(pick);
  }
  out.dropped = dropped;
  return out;
}
function agreedBits(cands) {
  let agreed = null;
  for (const c of cands) {
    const bits = {};
    for (const [wins, v] of c.writes) {
      let off = 0;
      for (const [st, ln] of wins) {
        for (let k = 0; k < ln; k++) bits[st + k] = Number((BigInt(v) >> BigInt(off + k)) & 1n);
        off += ln;
      }
    }
    if (agreed === null) agreed = bits;
    else for (const b of Object.keys(agreed)) if (agreed[b] !== bits[b]) delete agreed[b];
  }
  return agreed || {};
}
// As bit writes ([[[start, len], …], value]), the reader's own choices last so they win a shared bit.
function omWrites(operands, choose, chosen) {
  const dflt = [], mine = [];
  for (const o of operands || []) {
    for (const md of o.mods || []) {
      if (omNamesOf(md).length < 2) continue;
      const ch = choose(o, md);
      if (ch) (chosen(o, md) ? mine : dflt).push(...ch.writes);
    }
  }
  return dflt.concat(mine);
}
// Low bits first (tools/modcombo.py _write).
function writeWindows(bits, wins, value) {
  let v = BigInt(value);
  for (const [st, ln] of wins) {
    const mask = (1n << BigInt(ln)) - 1n;
    bits = (bits & ~(mask << BigInt(st))) | ((v & mask) << BigInt(st));
    v >>= BigInt(ln);
  }
  return bits;
}
function commonDotPrefix(names) {
  if (names.length < 2) return '';
  let pre = names[0];
  for (const n of names) {
    while (pre && !n.startsWith(pre)) pre = pre.slice(0, pre.lastIndexOf('.', pre.length - 2) + 1);
    if (!pre) return '';
  }
  return pre.endsWith('.') && pre.length >= 5 && names.every(n => n.length > pre.length) ? pre : '';
}
// '' when not one character fits.
function ellipsize(s, max, width) {
  s = String(s ?? '');
  if (width(s) <= max) return s;
  let lo = 0, hi = s.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (width(s.slice(0, mid).trimEnd() + '…') <= max) lo = mid; else hi = mid - 1;
  }
  return lo ? s.slice(0, lo).trimEnd() + '…' : '';
}
// Greedy lines of parts; at most `maxLines`, the last taking the rest; a line still too long is ellipsized.
function packLines(parts, max, width, sep = '', maxLines = Infinity) {
  const lines = [];
  let cur = '';
  for (const p of parts) {
    const t = cur ? cur + sep + p : p;
    if (!cur || width(t) <= max || lines.length === maxLines - 1) cur = t;
    else { lines.push(cur); cur = p; }
  }
  if (cur) lines.push(cur);
  return lines.map(l => ellipsize(l, max, width));
}

export { agreedBits, commonDotPrefix, compatibleChoices, ellipsize, jointCurrent, longReuse, omCandidates, omClashes,
  omDetect, omDetectAll, omNamesOf, omNeeds, omResolveEncodings, omValueClash, omWrites, packLines,
  spellOperand, suffixAt, writeWindows };
