// The SASS visualizer: kernel analysis (CFG, deps, control words) and its virtualized panes.
import { escapeHtml, lifecycle, state } from './core.js';
import { hoverLatch } from './cutile.js';
import { corpusState, kernelKey, kernelOf } from './corpus.js';
import { highlightMatch } from './results.js';
import { findKernelContext, vizFsState } from './ptx.js';
import { extractRegs } from './decode.js';
import { SASS_REG_RE, stripSassGuard } from './sass_tokens.js';

// The SASS visualizer's pure analysis of an /api/kernel payload: branch labels, basic blocks and a CFG,
// register dependencies, control words, scoreboard flow, live registers. The last two need raw `ic` bytes.

// Ground truth: tools/sass_assemble.py:_control_word and tools/stall/NOTES.md.
// Scoreboards decode by fixed bit position.
const CTRL_BITS = {
  stall: [105, 4],
  yield: [109, 1],
  writeBar: [110, 3],   // set when the RESULT is written (RAW guard)
  readBar: [113, 3],    // set when the OPERANDS are read (WAR guard)
  waitMask: [116, 6],
  reuse: [122, 4],
};

function decodeControl(ic) {
  if (ic == null) return null;
  const get = ([start, len]) =>
    Number((ic >> BigInt(start)) & ((1n << BigInt(len)) - 1n));
  const wb = get(CTRL_BITS.writeBar);
  const rb = get(CTRL_BITS.readBar);
  const mask = get(CTRL_BITS.waitMask);
  const yld = get(CTRL_BITS.yield);
  return {
    stall: get(CTRL_BITS.stall),
    yield_: yld,
    keepIssuing: yld === 1,      // active-low: 1 = keep issuing
    writeBar: wb === 7 ? null : wb,
    readBar: rb === 7 ? null : rb,
    waitMask: mask,
    waitSet: [0, 1, 2, 3, 4, 5].filter(n => (mask >> n) & 1),
    reuse: get(CTRL_BITS.reuse),
  };
}

// Yield is active-low (tools/stall/YIELD.md). Arrows, because "W1"/"R1" read like registers. No reuse
// mask: `.reuse` already prints on the operand.
function ctrlBadgeHtml(c) {
  if (!c) return '';
  const cell = (cls, txt, tip) =>
    `<span class="ks-cw ${cls}"${tip ? ` title="${escapeHtml(tip)}"` : ''}>${txt}</span>`;
  let h = cell('ks-cw-stall', 'S' + String(c.stall).padStart(2, '0'),
    `stall ${c.stall} cycle(s) before the next instruction issues`);
  h += c.keepIssuing ? '<span class="ks-cw ks-cw-yield"></span>'
    : cell('ks-cw-yield ks-cw-yield-on', 'Y', 'yields the warp (gives up issue this cycle)');
  h += c.writeBar != null ? cell('ks-cw-wbar', '↑' + c.writeBar, `sets write-barrier ${c.writeBar} (signals when the RESULT is ready)`)
    : '<span class="ks-cw ks-cw-wbar"></span>';
  h += c.readBar != null ? cell('ks-cw-rbar', '↓' + c.readBar, `sets read-barrier ${c.readBar} (signals when the OPERANDS have been read)`)
    : '<span class="ks-cw ks-cw-rbar"></span>';
  h += c.waitSet.length
    ? cell('ks-cw-wait', 'w{' + c.waitSet.join('') + '}', `waits on scoreboard(s) {${c.waitSet.join(',')}} before issuing`)
    : '<span class="ks-cw ks-cw-wait"></span>';
  return h;
}

// Mirrors tools/stall/sass_sched/cfg.py. Only direct BRA/JMP and CALL get a target edge. BSSY is not
// control flow (it registers a reconvergence barrier). BSYNC/BREAK end a block; their B<n> is a barrier
// index and the real target is the paired BSSY's destination.
const CONTROL_TRANSFER_RE =
  /^(BRA|BRX|BRXU|JMP|JMX|JMXU|CALL|CALLU|RET|EXIT|KILL)\b/;
const RECONVERGE_RE = /^(BSYNC|BREAK)\b/;
const WARP_BOUNDARY_RE = /^WARPSYNC\b/;
const DIRECT_BRANCH_RE = /^(BRA|JMP)\b/;
const CALL_RE = /^(CALL|CALLU)\b/;
const EXIT_RE = /^(EXIT|RET|KILL)\b/;
const INDIRECT_BRANCH_RE = /^(BRX|BRXU|JMX|JMXU)\b/;
function parseBranch(text) {
  const stripped = stripSassGuard(text);
  const head = stripped.split(/[\s,]/)[0];
  const isTransfer = CONTROL_TRANSFER_RE.test(head);
  const isReconverge = RECONVERGE_RE.test(head);
  const isWarpBoundary = WARP_BOUNDARY_RE.test(head);
  // Barrier setup gets no record: only transfers and reconvergence/warp boundaries end a block.
  if (!isTransfer && !isReconverge && !isWarpBoundary) return null;
  // A `@P0` prefix, or a uniform predicate as the first operand on uniform branches (`BRA.U !UP0`).
  const predPrefix = stripped !== text;       // the guard stripSassGuard took off, indented or not
  const operands = stripped.slice(head.length).trim();
  const predOperand = /^!?U?P\d+\s*,/.test(operands);
  const predicated = predPrefix || predOperand;
  // Trailing literals on RET/WARPSYNC are offsets or lane masks, and BSYNC's B# is a barrier index.
  const targetBearing = DIRECT_BRANCH_RE.test(head) || CALL_RE.test(head);
  const mLabel = targetBearing ? text.match(/`\(([.\w$]+)\)/) : null;
  const mHex = targetBearing ? text.match(/(?:`\()?(0x[0-9a-fA-F]+)\)?/) : null;
  return {
    op: head,
    predicated,
    isTransfer,
    isCondBranch: predicated && DIRECT_BRANCH_RE.test(head),
    isUncondBranch: !predicated && DIRECT_BRANCH_RE.test(head),
    isIndirect: INDIRECT_BRANCH_RE.test(head),
    isCall: CALL_RE.test(head),
    isExit: EXIT_RE.test(head),
    isReconverge,
    isTerminator: isTransfer || isReconverge || isWarpBoundary,
    targetLabel: mLabel ? mLabel[1] : null,
    targetHex: (!mLabel && mHex) ? mHex[1] : null,
  };
}

// BSSY is not a transfer, but its B-register <-> target is what a later BSYNC/BREAK reconverges to.
function parseBssySetup(text) {
  const head = stripSassGuard(text).split(/[\s,]/)[0];
  if (!/^BSSY\b/.test(head)) return null;
  const mBreg = text.match(/\bB(\d+)\b/);
  const mLabel = text.match(/`\(([.\w$]+)\)/);
  const mHex = text.match(/(?:`\()?(0x[0-9a-fA-F]+)\)?/);
  return {
    breg: mBreg ? mBreg[1] : null,
    label: mLabel ? mLabel[1] : null,
    hex: (!mLabel && mHex) ? mHex[1] : null,
  };
}

function barrierRegOf(text) {
  const m = stripSassGuard(text).match(/\bB(\d+)\b/);
  return m ? m[1] : null;
}

function popcount32(x) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

function analyzeKernel(d) {
  const cached = corpusState.analysisCache.get(kernelKey(d.arch, d.id));
  if (cached) return cached;
  const rows = d.sass || [];
  const icHex = d.ic || null;
  const serverLabels = d.labels || null;

  const insns = rows.map(([addr, text], i) => {
    let ic = null;
    if (icHex && icHex[i]) { try { ic = BigInt(icHex[i]); } catch (_) { ic = null; } }
    return {
      idx: i, addr, text,
      ic,
      ctrl: ic != null ? decodeControl(ic) : null,
      regs: extractRegs(text),
      branch: parseBranch(text),
      blockId: -1,
      label: null,
    };
  });
  const addrToIdx = new Map();
  insns.forEach(ins => addrToIdx.set(ins.addr, ins.idx));

  const labelAt = new Map();   // idx -> label; the server's exact map wins over synthesised ones
  if (serverLabels) {
    for (const [a, name] of Object.entries(serverLabels)) {
      const idx = addrToIdx.get(Number(a));
      if (idx != null) labelAt.set(idx, name);
    }
  }
  let synth = 0;
  const ensureLabel = (idx) => {
    if (idx == null || idx < 0) return null;
    if (!labelAt.has(idx)) labelAt.set(idx, `.L_${synth++}`);
    return labelAt.get(idx);
  };
  const labelNameToIdx = new Map();
  for (const [idx, name] of labelAt) labelNameToIdx.set(name, idx);
  for (const ins of insns) {
    const b = ins.branch;
    if (!b) continue;
    let tIdx = null;
    if (b.targetLabel && labelNameToIdx.has(b.targetLabel)) {
      tIdx = labelNameToIdx.get(b.targetLabel);
    } else if (b.targetHex != null) {
      const tAddr = parseInt(b.targetHex, 16);
      if (addrToIdx.has(tAddr)) tIdx = addrToIdx.get(tAddr);
    }
    b.targetIdx = tIdx;
    if (tIdx != null) b.targetLabelResolved = ensureLabel(tIdx);
  }

  // BSSY <-> BSYNC/BREAK pairing: linear by B-register, last BSSY wins (cfg.py bssy_tgt).
  const bssyTargetByReg = new Map();
  for (const ins of insns) {
    const setup = parseBssySetup(ins.text);
    if (setup) {
      let tIdx = null;
      if (setup.label && labelNameToIdx.has(setup.label)) tIdx = labelNameToIdx.get(setup.label);
      else if (setup.hex != null) {
        const a = parseInt(setup.hex, 16);
        if (addrToIdx.has(a)) tIdx = addrToIdx.get(a);
      }
      ins.convergePointIdx = tIdx;
      ins.convergeLabel = (tIdx != null && labelAt.has(tIdx)) ? labelAt.get(tIdx) : (setup.label || setup.hex || '');
      if (setup.breg != null) bssyTargetByReg.set(setup.breg, tIdx);
      continue;
    }
    const b = ins.branch;
    if (b && b.isReconverge) {
      const reg = barrierRegOf(ins.text);
      ins.reconvergeTargetIdx = (reg != null && bssyTargetByReg.has(reg)) ? bssyTargetByReg.get(reg) : null;
    }
  }

  for (const [idx, name] of labelAt) { if (insns[idx]) insns[idx].label = name; }

  // Stall intensity stays on ctrl.
  for (const ins of insns) {
    ins.isBranch = !!ins.branch;
    ins.isBranchTarget = false;
  }
  const markTarget = (idx) => { if (idx != null && insns[idx]) insns[idx].isBranchTarget = true; };
  for (const ins of insns) {
    if (ins.branch && ins.branch.targetIdx != null) markTarget(ins.branch.targetIdx);
    if (ins.convergePointIdx != null) markTarget(ins.convergePointIdx);
    if (ins.reconvergeTargetIdx != null) markTarget(ins.reconvergeTargetIdx);
  }

  // Leaders: idx 0, labelled instructions, the instruction after a terminator, branch targets, BSSY
  // convergence points.
  const leaders = new Set([0]);
  insns.forEach((ins, i) => {
    if (labelAt.has(i)) leaders.add(i);
    if (ins.convergePointIdx != null) leaders.add(ins.convergePointIdx);
    if (ins.reconvergeTargetIdx != null) leaders.add(ins.reconvergeTargetIdx);
    const b = ins.branch;
    if (b) {
      if (b.targetIdx != null) leaders.add(b.targetIdx);
      if (i + 1 < insns.length) leaders.add(i + 1);
    }
  });
  const leaderList = [...leaders].filter(i => i < insns.length).sort((a, b) => a - b);
  const blocks = [];
  for (let li = 0; li < leaderList.length; li++) {
    const start = leaderList[li];
    const end = (li + 1 < leaderList.length ? leaderList[li + 1] : insns.length) - 1;
    const blk = {
      id: blocks.length, start, end,
      insns: [], succs: [], preds: [],
      label: insns[start].label || null,
    };
    for (let i = start; i <= end; i++) { insns[i].blockId = blk.id; blk.insns.push(i); }
    blocks.push(blk);
  }
  const blockOfIdx = (i) => (i >= 0 && i < insns.length ? insns[i].blockId : -1);
  // Edges per cfg.py::build_cfg. An unguarded indirect branch or EXIT/RET/KILL has no successor.
  for (const blk of blocks) {
    const lastIdx = blk.end;
    const last = insns[lastIdx];
    const b = last.branch;
    const addEdge = (toBlk, kind) => {
      if (toBlk < 0 || toBlk >= blocks.length) return;
      if (!blk.succs.some(s => s.to === toBlk && s.kind === kind))
        blk.succs.push({ to: toBlk, kind });
      if (!blocks[toBlk].preds.some(p => p.from === blk.id))
        blocks[toBlk].preds.push({ from: blk.id, kind });
    };
    const fallIdx = lastIdx + 1;
    const fall = (kind) => { if (fallIdx < insns.length) addEdge(blockOfIdx(fallIdx), kind); };
    const divergent = last.text.includes('.DIV');
    if (b && b.isCall) {
      fall('fall');
    } else if (b && b.isReconverge) {
      // BREAK only falls through: it leaves the barrier's wait set and never transfers control (B300 silicon).
      fall('fall');
      if (!/^BREAK\b/.test(b.op) && b.targetIdx == null && last.reconvergeTargetIdx != null)
        addEdge(blockOfIdx(last.reconvergeTargetIdx), 'sync');
    } else if (b && b.isIndirect) {
      // Only a guarded indirect branch has a not-taken fall-through.
      if (b.predicated) fall('fall');
    } else if (b && b.targetIdx != null) {
      addEdge(blockOfIdx(b.targetIdx), b.predicated ? 'taken' : 'jump');
      if (b.predicated || divergent) fall('fall');
    } else if (b && b.isExit) {
      if (b.predicated) fall('fall');
    } else if (b && (b.isUncondBranch || b.isCondBranch)) {
      if (b.predicated || divergent) fall('fall');
    } else {
      fall('fall');
    }
  }

  // RAW/WAR/WAW by last writer per register: across blocks an approximation in program order, not dataflow.
  const lastWrite = new Map();
  const lastReads = new Map();
  insns.forEach(ins => { ins.deps = { raw: [], war: [], waw: [] }; ins.consumers = []; });
  for (const ins of insns) {
    const { dst, dst2, srcs } = ins.regs;
    for (const r of srcs) {
      const w = lastWrite.get(r);
      if (w != null && w !== ins.idx) {
        ins.deps.raw.push({ reg: r, from: w });
        insns[w].consumers.push({ reg: r, to: ins.idx, kind: 'raw' });
      }
      if (!lastReads.has(r)) lastReads.set(r, []);
      lastReads.get(r).push(ins.idx);
    }
    for (const w of [dst, dst2]) {
      if (!w) continue;
      const pw = lastWrite.get(w);
      if (pw != null && pw !== ins.idx) {
        ins.deps.waw.push({ reg: w, from: pw });
        insns[pw].consumers.push({ reg: w, to: ins.idx, kind: 'waw' });
      }
      for (const rd of (lastReads.get(w) || [])) {
        if (rd !== ins.idx) {
          ins.deps.war.push({ reg: w, from: rd });
          insns[rd].consumers.push({ reg: w, to: ins.idx, kind: 'war' });
        }
      }
      lastWrite.set(w, ins.idx);
      lastReads.set(w, []);
    }
  }

  // A write-bar or read-bar N is outstanding until a later wait mask with bit N retires it.
  const outstanding = [[], [], [], [], [], []];
  insns.forEach(ins => { ins.sbWaitsOn = []; ins.sbSignaledBy = []; });
  for (const ins of insns) {
    const c = ins.ctrl;
    if (!c) continue;
    for (const n of c.waitSet) {
      for (const prod of outstanding[n]) {
        ins.sbWaitsOn.push({ bar: n, from: prod });
        insns[prod].sbConsumers = insns[prod].sbConsumers || [];
        insns[prod].sbConsumers.push({ bar: n, to: ins.idx });
      }
      outstanding[n] = [];
    }
    if (c.writeBar != null) outstanding[c.writeBar].push(ins.idx);
    if (c.readBar != null) outstanding[c.readBar].push(ins.idx);
  }

  // Liveness: flat bitset backward fixpoint over the CFG, then a backward sweep inside each block.
  const regToId = new Map();
  const regToInsns = new Map();
  const regId = (name) => {
    let id = regToId.get(name);
    if (id === undefined) { id = regToId.size; regToId.set(name, id); }
    return id;
  };
  const recordUse = (name, idx) => {
    let list = regToInsns.get(name);
    if (!list) regToInsns.set(name, (list = []));
    if (list[list.length - 1] !== idx) list.push(idx);
  };
  const insDst = new Int32Array(insns.length);
  const insDst2 = new Int32Array(insns.length);
  const insSrcs = new Array(insns.length);
  for (let i = 0; i < insns.length; i++) {
    const { dst, dst2, srcs } = insns[i].regs;
    if (dst) { insDst[i] = regId(dst); recordUse(dst, i); } else insDst[i] = -1;
    if (dst2) { insDst2[i] = regId(dst2); recordUse(dst2, i); } else insDst2[i] = -1;
    const sIds = new Int32Array(srcs.length);
    for (let j = 0; j < srcs.length; j++) {
      const r = srcs[j];
      sIds[j] = regId(r);
      recordUse(r, i);
    }
    insSrcs[i] = sIds;
  }

  const nBlocks = blocks.length;
  const W = (regToId.size + 31) >>> 5;
  const liveInCount = new Uint32Array(nBlocks);
  const liveCount = new Uint32Array(insns.length);
  if (W > 0 && nBlocks > 0) {
    const defBits = new Uint32Array(nBlocks * W);
    const useBits = new Uint32Array(nBlocks * W);
    const written = new Uint32Array(W);
    for (let bi = 0; bi < nBlocks; bi++) {
      const off = bi * W;
      written.fill(0);
      for (const i of blocks[bi].insns) {
        const sIds = insSrcs[i];
        for (let j = 0; j < sIds.length; j++) {
          const rid = sIds[j], word = rid >>> 5, bit = 1 << (rid & 31);
          if (!(written[word] & bit)) useBits[off + word] |= bit;
        }
        for (const wid of [insDst[i], insDst2[i]]) {
          if (wid < 0) continue;
          const word = wid >>> 5, bit = 1 << (wid & 31);
          defBits[off + word] |= bit;
          written[word] |= bit;
        }
      }
    }
    const liveInBits = new Uint32Array(nBlocks * W);
    const liveOutBits = new Uint32Array(nBlocks * W);
    let changed = true, guard = 0;
    while (changed && guard++ < 1000) {
      changed = false;
      for (let bi = nBlocks - 1; bi >= 0; bi--) {
        const off = bi * W;
        const succs = blocks[bi].succs;
        for (let w = 0; w < W; w++) {
          let outW = 0;
          for (let si = 0; si < succs.length; si++) outW |= liveInBits[succs[si].to * W + w];
          liveOutBits[off + w] = outW;
          // `>>> 0`: a word with bit 31 set is negative as a bitwise result and positive as the array holds it,
          // so without it such a word reads as changed on every round and the loop runs to its guard.
          const inW = (useBits[off + w] | (outW & ~defBits[off + w])) >>> 0;
          if (inW !== liveInBits[off + w]) { liveInBits[off + w] = inW; changed = true; }
        }
      }
    }
    const cur = new Uint32Array(W);
    for (let bi = 0; bi < nBlocks; bi++) {
      const off = bi * W;
      let inCnt = 0, outCnt = 0;
      for (let w = 0; w < W; w++) {
        inCnt += popcount32(liveInBits[off + w]);
        const ow = liveOutBits[off + w];
        cur[w] = ow;
        outCnt += popcount32(ow);
      }
      liveInCount[bi] = inCnt;
      const bInsns = blocks[bi].insns;
      let cnt = outCnt;
      for (let k = bInsns.length - 1; k >= 0; k--) {
        const i = bInsns[k];
        liveCount[i] = cnt;
        for (const wid of [insDst[i], insDst2[i]]) {
          if (wid < 0) continue;
          const word = wid >>> 5, bit = 1 << (wid & 31);
          if (cur[word] & bit) { cur[word] &= ~bit; cnt--; }
        }
        const sIds = insSrcs[i];
        for (let j = 0; j < sIds.length; j++) {
          const rid = sIds[j], word = rid >>> 5, bit = 1 << (rid & 31);
          if (!(cur[word] & bit)) { cur[word] |= bit; cnt++; }
        }
      }
    }
  }

  const model = {
    id: d.id, insns, blocks, labelAt,
    hasIc: !!(icHex && insns.some(x => x.ic != null)),
    liveInCount, liveCount, regToInsns,
  };
  corpusState.analysisCache.set(kernelKey(d.arch, d.id), model);
  return model;
}

function decorateRegs(escaped) {
  return escaped.replace(SASS_REG_RE,
    '<span class="ks-reg" data-reg="$1">$1</span>');
}

// Hover paints *-hl, click paints *-lock; they never clobber each other.

function paneScrollersFor(sassScroll) {
  const cols = sassScroll && sassScroll.closest('.ks-cols');
  return {
    ptx: cols ? (cols.querySelector('.ks-ptx-scroll') || null) : null,
    src: cols ? (cols.querySelector('.ks-src-scroll') || null) : null,
  };
}

function kernelDataForScroll(sassScroll) {
  const k = sassScroll ? kernelOf(sassScroll) : null;
  if (!k) return null;
  const fromCache = corpusState.kernelCache.get(kernelKey(k.arch, k.id));
  if (fromCache) return fromCache;
  const fd = typeof vizFsState !== 'undefined' ? vizFsState.d : null;
  if (fd && fd.id === k.id && (fd.arch || '') === k.arch) return fd;
  return null;
}

function paintInsnCorrelation(sassScroll, model, d, insIdx, cls, on) {
  const ins = model.insns[insIdx];
  if (!ins) return null;
  const panes = paneScrollersFor(sassScroll);
  const out = { ptxLine: null, srcKey: null };
  const linemap = d.linemap || null;
  if (linemap && panes.ptx && panes.ptx._ptx) {
    const ln = linemap[ins.addr];
    if (Number.isFinite(ln)) {
      panes.ptx._ptx.setLineClass(ln, 'kp-' + cls, on);
      out.ptxLine = ln;
    }
  }
  const srcmap = d.srcmap || null;
  if (srcmap && panes.src && panes.src._src) {
    const v = srcmap[ins.addr];
    if (v) {
      const key = srcKey(v[0], v[1]);
      panes.src._src.setKeyClass(key, 'kc-' + cls, on);
      out.srcKey = key;
    }
  }
  return out;
}

function sassIdxForPtxLine(model, d, line) {
  const linemap = d.linemap || null;
  if (!linemap) return [];
  if (model._ptxByLineFor !== linemap) {
    const m = new Map();
    for (const ins of model.insns) {
      const ln = linemap[ins.addr];
      if (ln == null) continue;
      let a = m.get(ln);
      if (!a) m.set(ln, (a = []));
      a.push(ins.idx);
    }
    model._ptxByLine = m;
    model._ptxByLineFor = linemap;
  }
  return model._ptxByLine.get(line) || [];
}
function sassIdxForSrcKey(model, d, key) {
  const srcmap = d.srcmap || null;
  if (!srcmap) return [];
  if (model._srcByKeyFor !== srcmap) {
    const m = new Map();
    for (const ins of model.insns) {
      const v = srcmap[ins.addr];
      if (!v) continue;
      for (let i = 0; i + 1 < v.length; i += 2) {
        const k = srcKey(v[i], v[i + 1]);
        let a = m.get(k);
        if (!a) m.set(k, (a = []));
        if (a[a.length - 1] !== ins.idx) a.push(ins.idx);
      }
    }
    model._srcByKey = m;
    model._srcByKeyFor = srcmap;
  }
  return model._srcByKey.get(key) || [];
}

function clearVizLock(st, panes) {
  const lk = st && st.lock;
  if (!lk) return;
  for (const [idx, cls] of (lk.sassMarks || [])) st.setRowClass(idx, cls, false);
  if (panes) {
    const pst = panes.ptx && panes.ptx._ptx;
    const sst = panes.src && panes.src._src;
    if (pst) pst.clearClass('kp-lock');
    if (sst) sst.clearClass('kc-lock');
  }
  if (lk.regEls) for (const el of lk.regEls) el.classList.remove('ks-reg-lock-tok');
  st.lock = null;
}

// Reapplying d._vizLock leaves visible panes in place. A newly opened pane follows the pin.
function lockSassInsn(sassScroll, st, model, d, insIdx, reapply, toggled) {
  const panes = paneScrollersFor(sassScroll);
  const wasSame = st.lock && st.lock.kind === 'insn' && st.lock.insIdx === insIdx;
  clearVizLock(st, panes);
  if (wasSame && !reapply) { if (d) d._vizLock = null; return; }
  const sassMarks = [];
  const mark = (idx, cls) => { sassMarks.push([idx, cls]); st.setRowClass(idx, cls, true); };
  const ins = model.insns[insIdx];
  mark(insIdx, 'ks-row-lock');
  // Distinct ks-lock-dep-* classes, so a later hover's mouse-out cannot erase a pinned highlight.
  if (ins) {
    for (const dep of ins.deps.raw) mark(dep.from, 'ks-lock-dep-raw');
    for (const dep of ins.deps.war) mark(dep.from, 'ks-lock-dep-war');
    for (const dep of ins.deps.waw) mark(dep.from, 'ks-lock-dep-waw');
    for (const sb of ins.sbWaitsOn) mark(sb.from, 'ks-lock-dep-sbwait');
    for (const c of ins.consumers)
      mark(c.to, c.kind === 'raw' ? 'ks-lock-dep-raw' : c.kind === 'war' ? 'ks-lock-dep-war' : 'ks-lock-dep-waw');
    for (const c of (ins.sbConsumers || [])) mark(c.to, 'ks-lock-dep-sbwait');
  }
  const corr = paintInsnCorrelation(sassScroll, model, d, insIdx, 'lock', true);
  st.lock = { kind: 'insn', insIdx, sassMarks, regEls: null };
  if (d) d._vizLock = { kind: 'insn', insIdx };
  if (toggled === 'sass') st.scrollToInsn(insIdx, 'center');
  if (corr) {
    if ((!reapply || toggled === 'ptx') && corr.ptxLine != null && panes.ptx && panes.ptx._ptx)
      panes.ptx._ptx.scrollToLine(corr.ptxLine, 'center');
    if ((!reapply || toggled === 'src') && corr.srcKey != null && panes.src && panes.src._src)
      panes.src._src.scrollToKey(corr.srcKey, 'center');
  }
}

function lockSassReg(sassScroll, st, model, d, name, reapply) {
  const panes = paneScrollersFor(sassScroll);
  const wasSame = st.lock && st.lock.kind === 'reg' && st.lock.reg === name;
  clearVizLock(st, panes);
  if (wasSame && !reapply) { if (d) d._vizLock = null; return; }
  const sassMarks = [];
  for (const idx of (model.regToInsns && model.regToInsns.get(name)) || []) {
    sassMarks.push([idx, 'ks-reg-row-lock']);
    st.setRowClass(idx, 'ks-reg-row-lock', true);
  }
  const regEls = [];
  sassScroll.querySelectorAll(`.ks-reg[data-reg="${CSS.escape(name)}"]`).forEach(el => {
    el.classList.add('ks-reg-lock-tok'); regEls.push(el);
  });
  st.lock = { kind: 'reg', reg: name, sassMarks, regEls };
  if (d) d._vizLock = { kind: 'reg', reg: name };
}

function handleSassPinClick(e) {
  const scroll = e.target.closest('.ks-viz-scroll');
  if (!scroll) return false;
  const st = scroll._viz;
  const model = kernelModelForScroll(scroll);
  const d = kernelDataForScroll(scroll);
  if (!st || !model || !d) return false;
  const reg = e.target.closest('.ks-reg');
  if (reg && reg.dataset.reg) { lockSassReg(scroll, st, model, d, reg.dataset.reg); return true; }
  if (e.target.closest('.ks-srcline, .ks-ptxline, .ks-jump, .ks-converge, ' +
      '.sass-search-btn, .ks-xray-btn, [data-copy]'))
    return false;
  const row = e.target.closest('.ks-row[data-idx]');
  if (row && scroll.contains(row)) {
    lockSassInsn(scroll, st, model, d, parseInt(row.dataset.idx, 10));
    return true;
  }
  return false;
}

function kernelModelForScroll(scroll) {
  const k = kernelOf(scroll);
  return k ? corpusState.analysisCache.get(kernelKey(k.arch, k.id)) : undefined;
}

// One latch per hover target kind, so moving along a row keeps the row's clock. Each remembers the
// scroller it painted, since a virtualized row can be unmounted before it clears.
let _vizRowL = null, _vizRegL = null, _paneHoverL = null;
function onKernelHover(e, over) {
  if (!_vizRowL) {
    const onScroller = (sel, paint, clear) => {
      let shown = null;
      return hoverLatch(el => {
        if (shown) clear(shown);
        shown = el ? el.closest(sel) : null;
        if (shown) paint(shown, el);
      }, { warms: false });
    };
    _vizRowL = onScroller('.ks-viz-scroll', paintVizRow, clearVizRow);
    _vizRegL = onScroller('.ks-viz-scroll', paintVizReg, clearVizReg);
    _paneHoverL = onScroller('.ks-ptx-scroll, .ks-src-scroll', paintPaneHover, clearPaneHover);
  }
  const el = over ? e.target : e.relatedTarget;
  const at = el && el.closest ? el : null;
  const scroll = at && at.closest('.ks-viz-scroll');
  const next = [
    [_vizRegL, scroll && at.closest('.ks-reg')],
    [_vizRowL, scroll && at.closest('.ks-row[data-idx]')],
    [_paneHoverL, at && (at.closest('.ks-ptx-scroll .kp-row[data-ptxline]') || at.closest('.ks-src-scroll .kc-row[data-srcline]'))],
  ];
  // The latches that are clearing go first, so a pane's clear cannot undo a paint.
  for (const [l, v] of next) if (!v) l.set(null);
  for (const [l, v] of next) if (v) l.set(v);
}

// Every occurrence across the whole kernel: mounted tokens directly, a row class in st.hi for the rest.
function paintVizReg(scroll, reg) {
  const st = scroll._viz;
  if (!st) return;
  const model = kernelModelForScroll(scroll);
  const name = reg.dataset.reg;
  const hotEls = [];
  scroll.querySelectorAll(`.ks-reg[data-reg="${CSS.escape(name)}"]`).forEach(el => {
    el.classList.add('ks-reg-hot');
    hotEls.push(el);
  });
  st.regHotEls = hotEls;
  const marks = [];
  if (model && model.regToInsns) {
    for (const idx of (model.regToInsns.get(name) || [])) {
      marks.push(idx); st.setRowClass(idx, 'ks-reg-row', true);
    }
  }
  st.regMarks = marks;
}
function clearVizReg(scroll) {
  const st = scroll._viz;
  if (!st) return;
  if (st.regHotEls) {
    for (const el of st.regHotEls) el.classList.remove('ks-reg-hot');
    st.regHotEls = null;
  }
  if (st.regMarks) { for (const idx of st.regMarks) st.setRowClass(idx, 'ks-reg-row', false); st.regMarks = null; }
}

// Dependency tinting needs that layer on; the persistent API lights off-screen partners on scroll.
function paintVizRow(scroll, row) {
  const st = scroll._viz;
  const model = kernelModelForScroll(scroll);
  if (!st || !model || !scroll.contains(row)) return;
  // Cross-pane correlation needs only the line maps, so it runs before the deps gate.
  const d = kernelDataForScroll(scroll);
  const selfIdx = parseInt(row.dataset.idx, 10);
  if (d) st.hoverCorr = paintInsnCorrelation(scroll, model, d, selfIdx, 'hl', true);
  if (!corpusState.viz.deps) return;
  const ins = model.insns[selfIdx];
  if (!ins) return;
  const marks = [];
  const mark = (idx, cls) => { marks.push([idx, cls]); st.setRowClass(idx, cls, true); };
  st.hoverFocus = selfIdx; st.setRowClass(selfIdx, 'ks-row-focus', true);
  for (const dep of ins.deps.raw) mark(dep.from, 'ks-dep-raw');
  for (const dep of ins.deps.war) mark(dep.from, 'ks-dep-war');
  for (const dep of ins.deps.waw) mark(dep.from, 'ks-dep-waw');
  for (const sb of ins.sbWaitsOn) mark(sb.from, 'ks-dep-sbwait');
  for (const c of ins.consumers) { mark(c.to, c.kind === 'raw' ? 'ks-dep-raw' : c.kind === 'war' ? 'ks-dep-war' : 'ks-dep-waw'); }
  for (const c of (ins.sbConsumers || [])) mark(c.to, 'ks-dep-sbwait');
  st.hoverMarks = marks;
}
function clearVizRow(scroll) {
  const st = scroll._viz;
  if (!st) return;
  if (st.hoverCorr) {
    const panes = paneScrollersFor(scroll);
    if (st.hoverCorr.ptxLine != null && panes.ptx && panes.ptx._ptx)
      panes.ptx._ptx.setLineClass(st.hoverCorr.ptxLine, 'kp-hl', false);
    if (st.hoverCorr.srcKey != null && panes.src && panes.src._src)
      panes.src._src.setKeyClass(st.hoverCorr.srcKey, 'kc-hl', false);
    st.hoverCorr = null;
  }
  if (st.hoverMarks) {
    for (const [idx, cls] of st.hoverMarks) st.setRowClass(idx, cls, false);
    st.hoverMarks = null;
  }
  if (st.hoverFocus != null) { st.setRowClass(st.hoverFocus, 'ks-row-focus', false); st.hoverFocus = null; }
}

// Hovering a PTX or source line lights its SASS rows. Transient (paneHoverMarks); pins are separate.
function paneHoverState(pane) {
  const cols = pane.closest('.ks-cols');
  const sassScroll = cols && cols.querySelector('.ks-viz-scroll');
  return sassScroll && sassScroll._viz ? { sassScroll, st: sassScroll._viz } : null;
}
function clearPaneHover(pane) {
  const s = paneHoverState(pane);
  if (s && s.st.paneHoverMarks) {
    for (const idx of s.st.paneHoverMarks) s.st.setRowClass(idx, 'ks-pane-hl', false);
    s.st.paneHoverMarks = null;
  }
  if (pane._ptx) pane._ptx.clearClass('kp-hl');
  if (pane._src) pane._src.clearClass('kc-hl');
}
function paintPaneHover(pane, r) {
  const s = paneHoverState(pane);
  if (!s) return;
  const { sassScroll, st } = s;
  const model = kernelModelForScroll(sassScroll);
  const d = kernelDataForScroll(sassScroll);
  if (!model || !d) return;
  const ptxScroll = pane.matches('.ks-ptx-scroll') ? pane : null;
  const srcScroll = ptxScroll ? null : pane;
  if (ptxScroll) {
    const line = parseInt(r.dataset.ptxline, 10);
    const hits = sassIdxForPtxLine(model, d, line);
    if (!hits.length) return;
    if (ptxScroll._ptx) ptxScroll._ptx.setLineClass(line, 'kp-hl', true);
    for (const idx of hits) st.setRowClass(idx, 'ks-pane-hl', true);
    st.paneHoverMarks = hits;
  } else {
    const key = r.dataset.srcline;
    const hits = sassIdxForSrcKey(model, d, key);
    if (!hits.length) return;
    if (srcScroll._src) srcScroll._src.setKeyClass(key, 'kc-hl', true);
    for (const idx of hits) st.setRowClass(idx, 'ks-pane-hl', true);
    st.paneHoverMarks = hits;
  }
}

// Only the slice in view is mounted over one tall spacer. One fixed row height keeps the scroll math O(1).
const VROW_H = 21;          // px; must match .ks-vrow / .ks-bb-head height in CSS
const VBUFFER = 12;         // extra rows above+below the viewport

function renderInsnRowInner(ins, linemap, viz, liveCount) {
  const aHex = '0x' + (ins.addr >>> 0).toString(16).padStart(4, '0');
  let addrCls = 'ks-addr';
  let addrTip = '';
  if (ins.isBranch) { addrCls += ' ks-addr-branch'; addrTip = ' title="branch / control-transfer instruction"'; }
  if (ins.isBranchTarget) { addrCls += ' ks-addr-target'; if (!addrTip) addrTip = ' title="branch target (a branch lands here)"'; }
  const ptxLn = (linemap && linemap[ins.addr] != null) ? linemap[ins.addr] : null;
  const ln = (viz.lineinfo !== false && ptxLn != null)
    ? `<span class="ks-ptxline" data-ptxline="${ptxLn}" title="From PTX line ${ptxLn}">L${ptxLn}</span>` : '';
  // srcmap[addr] is flat (file, line) frames from `nvdisasm -gi`: deepest inline frame, then the deepest
  // translation-unit frame, then the kernel body.
  let srcCodeHtml = '';
  let srcHtml = '';
  const sm = viz.srcmap && viz.srcmap[ins.addr];
  if (sm) {
    const [sFile, sLine] = sm;
    const txt = (viz.srctext && viz.srctext[sFile] &&
                 viz.srctext[sFile][String(sLine)]) || null;
    const tip0 = `${escapeHtml(sFile)}:${sLine}` +
      (txt != null ? ` — ${escapeHtml(txt.trim())}` : '');
    let badges = '';
    for (let fi = 0; fi + 1 < sm.length; fi += 2) {
      const fFile = sm[fi], fLine = sm[fi + 1];
      const key = srcKey(fFile, fLine);
      const base = fFile.replace(/^.*\//, '');
      const fTxt = (viz.srctext && viz.srctext[fFile] &&
                    viz.srctext[fFile][String(fLine)]) || null;
      const tip = (fi ? 'inlined into ' : '') + `${escapeHtml(fFile)}:${fLine}` +
        (fTxt != null ? ` — ${escapeHtml(fTxt.trim())}` : '');
      badges += `<span class="ks-srcline${fi ? ' ks-srcline-inl' : ''}" ` +
        `data-srcline="${escapeHtml(key)}" title="${tip}">` +
        `${fi ? '↖' : ''}${escapeHtml(base)}:${fLine}</span>`;
    }
    // Source text first, left of the badges.
    if (viz.srccode !== false && txt != null && txt.trim() !== '') {
      srcCodeHtml =
        `<code class="ks-srctext" title="${tip0}">// ${escapeHtml(txt.trim())}</code>`;
    }
    srcHtml = viz.lineinfo !== false ? badges : '';
  }
  let ctrlHtml = '';
  if (viz.ctrl && ins.ctrl) {
    const c = ins.ctrl;
    const cls = [
      'ks-ctrl',
      c.stall >= 6 ? 'ks-ctrl-stall-hi' : '',
      c.waitSet.length ? 'ks-ctrl-wait' : '',
      (c.writeBar != null || c.readBar != null) ? 'ks-ctrl-set' : '',
    ].filter(Boolean).join(' ');
    ctrlHtml = `<span class="${cls}">${ctrlBadgeHtml(c)}</span>`;
  } else if (viz.ctrl && viz._hasIc !== false) {
  // An empty gutter on a row without a recovered control word; a wholly ic-less kernel gets none, since
  // all-blank gutters read as a broken layer.
    ctrlHtml = '<span class="ks-ctrl ks-ctrl-empty"></span>';
  }
  let tgtHtml = '';
  if (ins.branch && ins.branch.targetLabelResolved != null) {
    const lbl = ins.branch.targetLabelResolved;
    tgtHtml = `<span class="ks-jump" data-target="${ins.branch.targetIdx}" ` +
      `title="Jump target ${escapeHtml(lbl)}">${escapeHtml(lbl)}</span>`;
  } else if (ins.branch && ins.branch.targetLabel != null) {
    const lbl = ins.branch.targetLabel;
    tgtHtml = `<span class="ks-jump ks-jump-ext" ` +
      `title="branch target: ${escapeHtml(lbl)}">${escapeHtml(lbl)}</span>`;
  } else if (ins.convergePointIdx != null) {
    // BSSY's label-looking operand is the convergence point it registers: metadata, never an edge.
    const lbl = ins.convergeLabel || '';
    tgtHtml = `<span class="ks-converge" data-target="${ins.convergePointIdx}" ` +
      `title="Reconvergence point this barrier registers (not a branch)">⤓ ${escapeHtml(lbl)}</span>`;
  }
  let depHtml = '';
  if (viz.deps) {
    // Distinct partner rows: an instruction reading R4 twice from one producer must say 1.
    const nRaw = new Set(ins.deps.raw.map(x => x.from)).size;
    const nCons = new Set(ins.consumers.filter(c => c.kind === 'raw').map(c => c.to)).size;
    const sbW = new Set(ins.sbWaitsOn.map(x => x.from)).size;
    if (nRaw || nCons || sbW) {
      const parts = [];
      if (nRaw) parts.push(`<span class="ks-dep ks-dep-in" title="reads ${nRaw} producer(s)">▲${nRaw}</span>`);
      if (nCons) parts.push(`<span class="ks-dep ks-dep-out" title="feeds ${nCons} consumer(s)">▼${nCons}</span>`);
      if (sbW) parts.push(`<span class="ks-dep ks-dep-sb" title="waits on ${sbW} scoreboard producer(s)">⛓${sbW}</span>`);
      depHtml = parts.join('');
    }
  }
  let liveHtml = '';
  if (viz.live && liveCount) { liveHtml = `<span class="ks-live" title="registers live after this instruction">${liveCount[ins.idx]}</span>`; }
  const searchBtn =
    `<button class="sass-search-btn ks-sass-search" data-sass="${escapeHtml(ins.text)}" ` +
    `title="Search the corpus for this instruction, on any registers">⌕</button>`;
  // Its own class, not sass-search-btn.
  const xrayBtn = ins.ic != null && !state.referenceOnly ? `<button class="ks-xray-btn" data-ic="${ins.ic.toString(16).padStart(32, '0')}" ` +
      `title="Open this encoding in the Encoding Lab, bit by bit (X-ray when this SM cannot route it)">✚</button>` : '';
  // Annotations live in one right-side flex grower, so every column left of it keeps its alignment.
  const annoHtml = (srcCodeHtml || ln || srcHtml) ? `<span class="ks-anno">${srcCodeHtml}${ln}${srcHtml}</span>`
    : '<span class="ks-anno ks-anno-empty"></span>';
  return `<span class="${addrCls}"${addrTip}>${aHex}</span>${ctrlHtml}` +
    `<code class="ks-sass">${decorateRegs(highlightMatch(ins.text))}</code>` +
    `${tgtHtml}${depHtml}${liveHtml}${annoHtml}${searchBtn}${xrayBtn}`;
}

function renderBlockHeadInner(model, blk, viz) {
  const lbl = blk.label ? `<span class="ks-bb-label">${escapeHtml(blk.label)}:</span>` : '';
  const succTxt = blk.succs.map(s =>
    `<span class="ks-cfg-edge ks-cfg-${s.kind}" title="${s.kind} → block ${s.to}">→B${s.to}</span>`
  ).join(' ');
  const predTxt = blk.preds.length
    ? `<span class="ks-bb-preds" title="predecessor blocks">⟵ ${blk.preds.map(p => 'B' + p.from).join(' ')}</span>` : '';
  const liveInN = model.liveInCount ? model.liveInCount[blk.id] : 0;
  const liveStat = viz.live ? `<span class="ks-bb-live" title="registers live on entry to this block">live-in ${liveInN}</span>` : '';
  return `<span class="ks-bb-id">B${blk.id}</span>${lbl}${predTxt}` +
    `<span class="ks-bb-spacer"></span>${liveStat}` +
    `<span class="ks-bb-succs">${succTxt}</span>`;
}

// Row HTML is lazy and memoized: a 14k-row kernel builds ~40 rows.
function buildVizItems(model, viz) {
  const { blocks } = model;
  const items = [];
  for (const blk of blocks) {
    if (viz.blocks) {
      items.push({ kind: 'bb', blk });
    } else if (blk.label) { items.push({ kind: 'label', text: blk.label }); }
    for (const i of blk.insns) items.push({ kind: 'insn', i, blkId: blk.id });
  }
  return items;
}

function itemHtml(it, model, linemap, viz) {
  if (it.html != null) return it.html;
  if (it.kind === 'insn') {
    const ins = model.insns[it.i];
    const ptxLn = (linemap && linemap[ins.addr] != null) ? linemap[ins.addr] : null;
    const yieldCls = (viz.ctrl && ins.ctrl && !ins.ctrl.keepIssuing) ? ' ks-row-yield' : '';
    const stallCls = (viz.ctrl && ins.ctrl && ins.ctrl.stall >= 6) ? ' ks-row-stall' : '';
    it.html =
      `<div class="ks-row ks-vrow${yieldCls}${stallCls}" data-idx="${it.i}" data-block="${it.blkId}" ` +
      `data-addr="${ins.addr}" data-ptxline="${ptxLn != null ? ptxLn : ''}">` +
      renderInsnRowInner(ins, linemap, viz, model.liveCount) + `</div>`;
  } else if (it.kind === 'bb') {
    it.html = `<div class="ks-bb-head ks-vrow" data-block="${it.blk.id}">` +
      renderBlockHeadInner(model, it.blk, viz) + `</div>`;
  } else { it.html = `<div class="ks-label-line ks-vrow">${escapeHtml(it.text)}:</div>`; }
  return it.html;
}

// One virtualized-scroller core for the SASS, PTX and source panes. The highlight map survives slice
// swaps (and resets on a full re-mount). hiBySlot: viz re-applies st.hi by slot, since itemHtml memoizes.
function makeVirtualScroller(scrollEl, opts) {
  const { rowH, buffer, total, rowsCls, stateProp, rowHtml, keyToSlot,
    hiBySlot, onSlice } = opts;
  const totalH = total * rowH;
  scrollEl.innerHTML =
    `<div class="ks-vsizer" style="height:${totalH}px">` +
    `<div class="ks-vrows${rowsCls ? ' ' + rowsCls : ''}"></div></div>`;
  const rowsEl = scrollEl.querySelector('.ks-vrows');
  const st = { hi: new Map(), total, totalH, rowsEl,
    mountedFrom: -1, mountedTo: -1 };
  scrollEl[stateProp] = st;

  let raf = 0;
  st.renderSlice = () => {
    raf = 0;
    const vh = scrollEl.clientHeight || 520;
    const top = scrollEl.scrollTop;
    let from = Math.floor(top / rowH) - buffer;
    let to = Math.ceil((top + vh) / rowH) + buffer;
    if (from < 0) from = 0;
    if (to > total) to = total;
    if (from === st.mountedFrom && to === st.mountedTo) return;
    st.mountedFrom = from; st.mountedTo = to;
    let html = '';
    for (let i = from; i < to; i++) html += rowHtml(i, st);
    rowsEl.style.transform = `translateY(${from * rowH}px)`;
    rowsEl.innerHTML = html;
    if (hiBySlot && st.hi.size) {
      for (const [k, cls] of st.hi) {
        if (k < from || k >= to) continue;
        const el = rowsEl.children[k - from];
        if (el) for (const c of cls) el.classList.add(c);
      }
    }
    if (onSlice) onSlice(st);
  };
  st.scheduleRender = () => { if (!raf) raf = lifecycle.frame(st.renderSlice); };

  // Recorded in st.hi so it re-applies when the row scrolls back in.
  st.setKeyClass = (key, cls, on) => {
    const slot = keyToSlot(key);
    if (slot == null) return;
    const hiKey = hiBySlot ? slot : key;
    let set = st.hi.get(hiKey);
    if (on) { if (!set) st.hi.set(hiKey, (set = new Set())); set.add(cls); }
    else if (set) { set.delete(cls); if (!set.size) st.hi.delete(hiKey); }
    if (slot >= st.mountedFrom && slot < st.mountedTo) {
      const el = rowsEl.children[slot - st.mountedFrom];
      if (el) el.classList.toggle(cls, on);
    }
  };
  st.clearClass = (cls) => {
    for (const [hiKey, set] of [...st.hi]) {
      if (!set.has(cls)) continue;
      set.delete(cls); if (!set.size) st.hi.delete(hiKey);
      const slot = hiBySlot ? hiKey : keyToSlot(hiKey);
      if (slot != null && slot >= st.mountedFrom && slot < st.mountedTo) {
        const el = rowsEl.children[slot - st.mountedFrom];
        if (el) el.classList.remove(cls);
      }
    }
  };
  st.scrollToSlot = (slot, block) => {
    if (slot == null) return;
    const vh = scrollEl.clientHeight || 520;
    let target = slot * rowH;
    if (block === 'center') target -= Math.max(0, (vh - rowH) / 2);
    scrollEl.scrollTop = Math.max(0, Math.min(target, totalH - vh));
    st.renderSlice();
  };

  const evProp = stateProp + 'OnScroll';
  if (scrollEl[evProp]) lifecycle.unlisten(scrollEl, 'scroll', scrollEl[evProp]);
  scrollEl[evProp] = () => st.scheduleRender();
  lifecycle.listen(scrollEl, 'scroll', scrollEl[evProp], { passive: true });
  return st;
}

function mountVizScroller(scrollEl, model, d) {
  // Per-mount flags stay out of corpusState.viz, which persists.
  const viz = { ...kernelVizFor(d, corpusState.viz).viz,
    srcmap: d.srcmap || null, srctext: d.srctext || null, _hasIc: !!model.hasIc };
  const linemap = d.linemap || null;
  // Pad to the kernel's 85th-percentile line length (36..110 ch) so annotations share one column.
  if (viz.srcmap || linemap) {
    const lens = model.insns.map(i => (i.text || '').length).sort((a, b) => a - b);
    const p85 = lens.length ? lens[Math.min(lens.length - 1, Math.floor(lens.length * 0.85))] : 0;
    scrollEl.style.setProperty(
      '--ks-anncol', Math.max(36, Math.min(110, p85 + 2)) + 'ch');
  } else { scrollEl.style.removeProperty('--ks-anncol'); }
  const items = buildVizItems(model, viz);
  // Instruction index -> item slot, so scroll-to can reach unmounted rows.
  const idxToItem = new Map();
  items.forEach((it, k) => { if (it.kind === 'insn') idxToItem.set(it.i, k); });
  const addrToItem = new Map();
  items.forEach((it, k) => { if (it.kind === 'insn') addrToItem.set(model.insns[it.i].addr, k); });

  const st = makeVirtualScroller(scrollEl, {
    rowH: VROW_H, buffer: VBUFFER, total: items.length,
    rowsCls: '', stateProp: '_viz', hiBySlot: true,
    rowHtml: (k) => itemHtml(items[k], model, linemap, viz),
    keyToSlot: (k) => k,
    onSlice: (s) => {
      if (s.lock && s.lock.kind === 'reg') {
        const els = [];
        s.rowsEl.querySelectorAll(`.ks-reg[data-reg="${CSS.escape(s.lock.reg)}"]`).forEach(el => {
          el.classList.add('ks-reg-lock-tok'); els.push(el);
        });
        s.lock.regEls = els;
      }
    },
  });
  Object.assign(st, { items, idxToItem, addrToItem,
    hoverMarks: null, hoverFocus: null, regMarks: null, regHotEls: null });

  st.setRowClass = (insIdx, cls, on) => st.setKeyClass(idxToItem.get(insIdx), cls, on);
  st.scrollToInsn = (insIdx, block) => st.scrollToSlot(idxToItem.get(insIdx), block);
  st.scrollToAddr = (addr, block) => st.scrollToSlot(addrToItem.get(addr), block);
  // scrollToSlot renders synchronously, so the row is mounted right after.
  st.flashInsn = (insIdx) => {
    const k = idxToItem.get(insIdx);
    if (k == null) return;
    st.scrollToSlot(k, 'center');
    const el = (k >= st.mountedFrom && k < st.mountedTo) ? st.rowsEl.children[k - st.mountedFrom] : null;
    if (el) { el.classList.add('ks-row-flash'); lifecycle.timeout(() => el.classList.remove('ks-row-flash'), 1200); }
  };
  st.renderSlice();
  return st;
}

// `.kp-row` never wraps and CSS pins the same height, so the windowing math is pixel-exact.
const PROW_H = 18;
const PBUFFER = 16;

// One div per line in a single innerHTML was the PTX lag.
function mountPtxScroller(scrollEl, d) {
  const lines = (d.ptx || '').split('\n');
  const linemap = d.linemap || null;
  const hot = new Set(linemap ? Object.values(linemap) : []);
  const lineSlot = (line) => (Number.isFinite(line) && line >= 1) ? line - 1 : null;

  const st = makeVirtualScroller(scrollEl, {
    rowH: PROW_H, buffer: PBUFFER, total: lines.length,
    rowsCls: 'kp-vrows', stateProp: '_ptx', hiBySlot: false,
    keyToSlot: lineSlot,
    rowHtml: (i, s) => {
      const n = i + 1;
      const isHot = hot.has(n);
      const cls = s.hi.get(n);
      const extra = cls ? ' ' + [...cls].join(' ') : '';
      return `<div class="kp-row${isHot ? ' kp-hot' : ''}${extra}" data-ptxline="${n}">` +
        `<span class="kp-ln">${n}</span>` +
        `<code class="kp-txt">${escapeHtml(lines[i])}</code></div>`;
    },
  });
  st.hot = hot;
  st.setLineClass = st.setKeyClass;
  st.scrollToLine = (line, block) => st.scrollToSlot(lineSlot(line), block);
  st.renderSlice();
  return st;
}

// Keys are only compared whole, and they round-trip through data-srcline.
function srcKey(file, line) { return file + ' ' + line; }
function srcmapHasKey(v, key) {
  if (!v) return false;
  for (let i = 0; i + 1 < v.length; i += 2) if (srcKey(v[i], v[i + 1]) === key) return true;
  return false;
}

// srctext is {file: {line: text}} for the lines this kernel referenced; lines with SASS mapped are "hot".
function buildSrcRows(d) {
  const srctext = d.srctext || null;
  if (!srctext) return { rows: [], hotKeys: new Set(), keyToRow: new Map() };
  const hotKeys = new Set();
  const sm = d.srcmap || null;
  if (sm) {
    for (const k of Object.keys(sm)) {
      const v = sm[k];
      for (let i = 0; i + 1 < v.length; i += 2) hotKeys.add(srcKey(v[i], v[i + 1]));
    }
  }
  const files = Object.keys(srctext).sort();
  const rows = [];
  for (const f of files) {
    rows.push({ kind: 'file', file: f, base: f.replace(/^.*\//, '') });
    const lns = Object.keys(srctext[f]).map(Number).sort((a, b) => a - b);
    let prev = null;
    for (const ln of lns) {
      // A gap between context windows gets an ellipsis.
      if (prev != null && ln > prev + 1) rows.push({ kind: 'gap' });
      rows.push({ kind: 'src', file: f, line: ln, text: srctext[f][String(ln)],
        key: srcKey(f, ln) });
      prev = ln;
    }
  }
  const keyToRow = new Map();
  rows.forEach((r, i) => { if (r.kind === 'src') keyToRow.set(r.key, i); });
  return { rows, hotKeys, keyToRow };
}

function mountSrcScroller(scrollEl, d) {
  const { rows, hotKeys, keyToRow } = buildSrcRows(d);

  const st = makeVirtualScroller(scrollEl, {
    rowH: PROW_H, buffer: PBUFFER, total: rows.length,
    rowsCls: 'kc-vrows', stateProp: '_src', hiBySlot: false,
    keyToSlot: (key) => keyToRow.get(key),
    rowHtml: (i, s) => {
      const r = rows[i];
      if (r.kind === 'file') { return `<div class="kc-file" title="${escapeHtml(r.file)}">${escapeHtml(r.base)}</div>`; }
      if (r.kind === 'gap') return `<div class="kc-gap">⋯</div>`;
      const isHot = hotKeys.has(r.key);
      const cls = s.hi.get(r.key);
      const extra = cls ? ' ' + [...cls].join(' ') : '';
      return `<div class="kc-row${isHot ? ' kc-hot' : ''}${extra}" data-srcline="${escapeHtml(r.key)}">` +
        `<span class="kc-ln">${r.line}</span>` +
        `<code class="kc-txt">${escapeHtml(r.text)}</code></div>`;
    },
  });
  Object.assign(st, { hotKeys, keyToRow });
  st.scrollToKey = (key, block) => st.scrollToSlot(keyToRow.get(key), block);
  st.renderSlice();
  return st;
}

// Default SASS+CUDA, else SASS+PTX, else SASS. A toggle overrides for this kernel (d._paneVis) and later
// ones (paneSessionPref); nothing persists across reloads.
const paneSessionPref = { src: null, ptx: null };
function kernelPaneVis(d) {
  const hasSrc = !!(d.has_src && d.srctext);
  const hasPtx = !!d.ptx;
  if (!d._paneVis) {
    d._paneVis = {
      sass: true,
      src: hasSrc && (paneSessionPref.src != null ? paneSessionPref.src : true),
      ptx: hasPtx && (paneSessionPref.ptx != null ? paneSessionPref.ptx : !hasSrc),
    };
  }
  if (!d._paneVis.sass && !d._paneVis.src && !d._paneVis.ptx) d._paneVis.sass = true;
  return d._paneVis;
}

// Scrolls the target in even outside the virtualized window. External-symbol chips have no index.
function handleJumpChipClick(e) {
  const jump = e.target.closest('.ks-jump, .ks-converge');
  if (!jump || jump.dataset.target == null) return false;
  e.stopPropagation();
  const st = jump.closest('.ks-viz-scroll')?._viz;
  if (st) st.flashInsn(parseInt(jump.dataset.target, 10));
  return true;
}

function handlePaneToggleClick(e) {
  const btn = e.target.closest('.ks-pane-btn');
  if (!btn) return false;
  e.stopPropagation();
  const ctx = findKernelContext(btn);
  if (!ctx) return true;
  const vis = kernelPaneVis(ctx.d);
  const key = btn.dataset.pane;
  if (!(key in vis)) return true;
  const next = !vis[key];
  // Keep at least one pane on screen.
  if (!next && Object.values(vis).filter(Boolean).length <= 1) return true;
  vis[key] = next;
  if (key !== 'sass') paneSessionPref[key] = next;
  mountKernelBody(ctx.body, ctx.d, key);
  return true;
}

// The layers one kernel's view may show, from the reader's saved choice (corpusState.viz, left as it was), and the
// sentence that says why two are off. A shared studio's reply that names branch targets by labels it has no map
// for carries that sentence as off_note (search.py KERNEL_LABELS_OFF): blocks + CFG and live registers need the
// targets, so both stay off for that kernel rather than show a cut graph.
function kernelVizFor(d, saved) {
  const note = d && typeof d.off_note === 'string' && d.off_note ? d.off_note : null;
  return { viz: note ? { ...saved, blocks: false, live: false } : { ...saved }, note };
}

function renderKernelBody(d) {
  const linemap = d.linemap || null;
  const { viz: shown, note: offNote } = kernelVizFor(d, corpusState.viz);
  const viz = { ...shown,
    srcmap: d.srcmap || null, srctext: d.srctext || null };
  const model = analyzeKernel(d);
  const { blocks } = model;
  const sassShown = (d.sass || []).length;

  const sassNLabel = d.sass_truncated
    ? `${sassShown.toLocaleString()} of ${(d.n_sass || sassShown).toLocaleString()} (capped — analysis off)`
    : `${sassShown.toLocaleString()}`;
  const icNote = model.hasIc
    ? `<span class="ks-viz-ok" title="Raw 128-bit encodings recovered: control word and scoreboards available">ctrl ●</span>`
    : `<span class="ks-viz-warn" title="The server could not recover this kernel's instruction bytes, so the control-word and scoreboard layers are off. Blocks, deps and liveness still come from the disassembly text.">ctrl ○</span>`;
  const tog = (key, label, tip) =>
    `<label class="ks-toggle"${tip ? ` title="${escapeHtml(tip)}"` : ''}><input type="checkbox" data-viz="${key}"${viz[key] ? ' checked' : ''}> ${label}</label>`;
  // a layer this kernel cannot show: its toggle is off and disabled, and says why
  const offTog = (key, label) =>
    `<label class="ks-toggle ks-toggle-na" title="${escapeHtml(offNote)}"><input type="checkbox" data-viz="${key}" disabled> ${label}</label>`;
  // The control-word layer decodes raw encodings, so a kernel without bytes refuses the toggle.
  const ctrlTog = model.hasIc ? tog('ctrl', 'stall / yield / barriers',
          'Decode the scheduling control word: stall cycles, yield, scoreboard read/write barriers, waits')
    : `<label class="ks-toggle ks-toggle-na" title="Unavailable: stall, yield and barriers decode from the raw 128-bit encodings, which the server could not recover for this kernel"><input type="checkbox" data-viz="ctrl" disabled> stall / yield / barriers <span class="ks-viz-warn">n/a</span></label>`;
  const depLegend = viz.deps
    ? `<span class="ks-viz-legend">
         <span class="ks-leg ks-leg-raw">RAW</span>
         <span class="ks-leg ks-leg-war">WAR</span>
         <span class="ks-leg ks-leg-waw">WAW</span>
         <span class="ks-leg ks-leg-sb">scoreboard</span>
       </span>` : '';
  const toolbar = d.sass_truncated ? '' :
    `<div class="ks-viz-bar">
       <span class="ks-viz-title">visualize</span>
       ${offNote ? offTog('blocks', 'blocks + CFG') : tog('blocks', 'blocks + CFG', 'Split into basic blocks; show predecessors and successors')}
       ${tog('deps', 'dependencies', 'Register RAW/WAR/WAW dependencies and scoreboard waits. Hovering an instruction lights its producers and consumers, coloured by hazard kind.')}
       ${ctrlTog}
       ${offNote ? offTog('live', 'live registers') : tog('live', 'live registers', 'Per-block liveness: the count of registers live after each instruction')}
       ${(d.srcmap || d.linemap) ? tog('lineinfo', 'line info', 'Per-row source file:line badges and the PTX L<n> badge. Click one to jump to its pane.') : ''}
       ${d.srcmap ? tog('srccode', 'source text') : ''}
       ${depLegend}
       ${offNote ? `<span class="ks-viz-off">${escapeHtml(offNote)}</span>` : ''}
       <span class="ks-viz-spacer"></span>
       <span class="ks-viz-stat">${offNote ? '' : `${blocks.length} block${blocks.length === 1 ? '' : 's'} · ${model.labelAt.size} label${model.labelAt.size === 1 ? '' : 's'} `}${icNote}</span>
     </div>`;
  const vis = kernelPaneVis(d);
  const sassCol = !vis.sass ? '' :
    `<div class="ks-col ks-col-sass">
       <div class="ks-col-head">SASS <span class="ks-col-n">${sassNLabel}</span>
         <button class="ks-copy" data-copy="${escapeHtml((d.sass || []).map(r => r[1]).join('\n'))}"${d.sass_truncated ? ` title="Copies only the shown SASS: ${sassShown.toLocaleString()} of ${(d.n_sass || sassShown).toLocaleString()} rows (server-capped)"` : ''}>copy</button>
       </div>
       ${toolbar}
       <div class="ks-scroll ks-viz-scroll" data-kid="${d.id}" data-arch="${escapeHtml(d.arch || '')}">${sassShown ? '' : '<div class="ks-empty">no SASS</div>'}</div>
     </div>`;
  const hasPtx = !!d.ptx;
  let ptxCol;
  if (hasPtx && vis.ptx) {
    const nLines = d.ptx.split('\n').length;
    // One innerHTML for a big kernel's PTX was the dominant cost.
    ptxCol =
      `<div class="ks-col ks-col-ptx">
         <div class="ks-col-head">PTX <span class="ks-col-n">${nLines.toLocaleString()} line${nLines === 1 ? '' : 's'}${d.ptx_truncated ? ' (capped — server 2 MB limit)' : ''}</span>
           <span class="ks-ptx-legend" title="PTX lines this kernel's SASS maps to. Click one to light its SASS.">● mapped</span>
           <button class="ks-copy" data-copy="${escapeHtml(d.ptx)}"${d.ptx_truncated ? ' title="Copies only the shown PTX (server-capped at 2 MB)"' : ''}>copy</button>
         </div>
         <div class="ks-scroll ks-ptx-scroll" data-kid="${d.id}" data-arch="${escapeHtml(d.arch || '')}"></div>
       </div>`;
  } else {
    ptxCol = '';
  }
  let srcCol = '';
  const hasSrc = !!d.has_src && !!d.srctext;
  if (hasSrc && vis.src) {
    const nFiles = Object.keys(d.srctext).length;
    const nSrcLines = Object.values(d.srctext).reduce((a, o) => a + Object.keys(o).length, 0);
    const fileLbl = nFiles === 1 ? '1 file' : `${nFiles} files`;
    srcCol =
      `<div class="ks-col ks-col-src">
         <div class="ks-col-head">CUDA source <span class="ks-col-n">${fileLbl} · ${nSrcLines} line${nSrcLines === 1 ? '' : 's'}</span>
           <span class="ks-src-legend" title="Source lines this kernel's SASS maps to. Click one to light its SASS.">● mapped</span>
         </div>
         <div class="ks-scroll ks-src-scroll" data-kid="${d.id}" data-arch="${escapeHtml(d.arch || '')}"></div>
       </div>`;
  }
  const fnFull = escapeHtml(d.function || '');
  // Hidden when only SASS exists; the last lit pill is disabled.
  const nOn = (vis.sass ? 1 : 0) + (vis.src ? 1 : 0) + (vis.ptx ? 1 : 0);
  const paneBtn = (key, label) => {
    const on = !!vis[key];
    const tip = on ? (nOn <= 1 ? 'the last visible pane cannot be hidden' : `hide the ${label} pane (sticks for this session)`)
      : `show the ${label} pane (sticks for this session)`;
    return `<button class="ks-pane-btn${on ? ' on' : ''}" data-pane="${key}"` +
      ` aria-pressed="${on}"${on && nOn <= 1 ? ' disabled' : ''} title="${tip}">${label}</button>`;
  };
  const paneBar = (hasSrc || hasPtx) ? `<span class="ks-pane-toggles">
         <span class="ks-pane-lbl">panes</span>
         ${paneBtn('sass', 'SASS')}${hasSrc ? paneBtn('src', 'CUDA') : ''}${hasPtx ? paneBtn('ptx', 'PTX') : ''}
       </span>` : '';
  const cols = [sassCol, srcCol, ptxCol].filter(Boolean);
  const nCols = cols.length;
  const colsInner = cols.map((c, i) =>
    i < cols.length - 1 ? c + `<div class="ks-gutter" data-gutter="${i}"></div>` : c).join('');
  const colsCls = `ks-cols ks-cols-${nCols}`;
  return `
    <div class="ks-fninfo">
      <div class="ks-fninfo-txt">
        <code class="ks-fnfull copyable" data-copy="${fnFull}" title="Mangled symbol. Click to copy.">${fnFull}</code>
        <span class="ks-cubin">${escapeHtml(d.cubin || '')}</span>
      </div>
      ${paneBar}
    </div>
    <div class="${colsCls}">${colsInner}</div>`;
}

// Dragging shifts the fraction between the two neighbouring panes. Pointer capture keeps the drag alive over the scrollers.
function mountColResizers(body) {
  const cols = body.querySelector('.ks-cols');
  if (!cols) return;
  const gutters = [...cols.querySelectorAll('.ks-gutter')];
  if (!gutters.length) return;
  const panes = [...cols.children].filter(el => !el.classList.contains('ks-gutter'));
  if (panes.length < 2) return;

  gutters.forEach((gutter) => {
    lifecycle.listen(gutter, 'pointerdown', (e) => {
      e.preventDefault();
      const left = gutter.previousElementSibling;
      const right = gutter.nextElementSibling;
      if (!left || !right) return;
      const startX = e.clientX;
      const lw0 = left.getBoundingClientRect().width;
      const rw0 = right.getBoundingClientRect().width;
      const pair = lw0 + rw0;
      const MIN = 80;
      const pid = e.pointerId;
      gutter.classList.add('ks-gutter-active');
      document.body.classList.add('ks-col-resizing');
      try { gutter.setPointerCapture(pid); } catch (_) { /* capture optional */ }

      const onMove = (ev) => {
        let dx = ev.clientX - startX;
        let lw = lw0 + dx;
        if (lw < MIN) lw = MIN;
        if (lw > pair - MIN) lw = pair - MIN;
        const rw = pair - lw;
        // Non-flanking panes keep their measured px width.
        const parts = [];
        for (const el of cols.children) {
          if (el.classList.contains('ks-gutter')) { parts.push('auto'); continue; }
          if (el === left) parts.push(lw.toFixed(1) + 'fr');
          else if (el === right) parts.push(rw.toFixed(1) + 'fr');
          else parts.push(el.getBoundingClientRect().width.toFixed(1) + 'fr');
        }
        cols.style.gridTemplateColumns = parts.join(' ');
        for (const sc of cols.querySelectorAll('.ks-viz-scroll, .ks-ptx-scroll, .ks-src-scroll')) {
          const st = sc._viz || sc._ptx || sc._src;
          if (st && st.scheduleRender) st.scheduleRender();
        }
      };
      // Idempotent cleanup on pointerup and every cancel path, so `ks-col-resizing` cannot stick.
      let ended = false;
      const end = () => {
        if (ended) return;
        ended = true;
        try { if (gutter.hasPointerCapture && gutter.hasPointerCapture(pid)) gutter.releasePointerCapture(pid); } catch (_) {}
        gutter.classList.remove('ks-gutter-active');
        document.body.classList.remove('ks-col-resizing');
        lifecycle.unlisten(window, 'pointermove', onMove);
        lifecycle.unlisten(window, 'pointerup', end);
        lifecycle.unlisten(window, 'pointercancel', end);
        lifecycle.unlisten(window, 'blur', end);
        lifecycle.unlisten(gutter, 'lostpointercapture', end);
      };
      lifecycle.listen(window, 'pointermove', onMove);
      lifecycle.listen(window, 'pointerup', end);
      lifecycle.listen(window, 'pointercancel', end);
      lifecycle.listen(window, 'blur', end);
      lifecycle.listen(gutter, 'lostpointercapture', end);
    });
  });
}

// All three render sites use this, so the scroller has a measured height.
function mountKernelBody(body, d, toggled) {
  // Toggling a column doesn't change the rows. Keep the other scrollers,
  // including their search highlights and the position of the first hit.
  const keep = [];
  if (toggled) {
    for (const sel of ['.ks-viz-scroll', '.ks-ptx-scroll', '.ks-src-scroll']) {
      const el = body.querySelector(sel);
      if (el) keep.push({ sel, el, top: el.scrollTop, left: el.scrollLeft });
    }
  }
  body.innerHTML = renderKernelBody(d);
  for (const { sel, el, top, left } of keep) {
    const next = body.querySelector(sel);
    if (!next) continue;
    next.replaceWith(el);
    el.scrollTo(left, top);
    (el._viz || el._ptx || el._src)?.renderSlice();
  }
  const scrollEl = body.querySelector('.ks-viz-scroll');
  if (scrollEl && !scrollEl._viz && (d.sass || []).length) {
    const model = analyzeKernel(d);
    mountVizScroller(scrollEl, model, d);
  }
  const ptxEl = body.querySelector('.ks-ptx-scroll');
  if (ptxEl && !ptxEl._ptx && d.ptx) mountPtxScroller(ptxEl, d);
  const srcEl = body.querySelector('.ks-src-scroll');
  if (srcEl && !srcEl._src && d.has_src && d.srctext) mountSrcScroller(srcEl, d);
  mountColResizers(body);
  // The pin lives on d._vizLock so it survives closing a pane.
  if (d._vizLock && scrollEl) {
    const st = scrollEl._viz;
    const model = corpusState.analysisCache.get(kernelKey(d.arch, d.id));
    if (st && model) {
      const lk = d._vizLock;
      if (lk.kind === 'insn' && model.insns[lk.insIdx])
        lockSassInsn(scrollEl, st, model, d, lk.insIdx, true, toggled);
      else if (lk.kind === 'reg')
        lockSassReg(scrollEl, st, model, d, lk.reg, true);
    }
  }
}

export { decodeControl, handleJumpChipClick, handlePaneToggleClick, handleSassPinClick, kernelDataForScroll,
  mountKernelBody, onKernelHover, sassIdxForPtxLine, sassIdxForSrcKey, srcKey };
