"use strict";
// window.SassDiff: the SASS pane's "diff vs ref" mode. The pane still renders the current rows (every hover, pin and
// edit keeps working), tints each, and re-inserts removed reference rows inert. A row is painted at the finest level
// where it still equals its partner (same, relabel, ctrl, regs, then add/del/moved), so a pure re-allocation reads
// yellow and a real change red/green. Adding a normalization is one NORMALIZERS entry and one LEVELS row. The reference
// is read by GET from the ref:<kernel> vindex alias.
// SassDiff.model is pure (tests/js_sassdiff_logic.mjs).
(function () {

  // Factories: make(ctx) returns a text -> text function for one side of one run (ctx = {side, labelMap}).
  const SASS_TOKENS = typeof module === "object" && module.exports
    ? require("./sass_tokens.js")
    : (typeof window !== "undefined" && window.KSassTokens) || null;
  const REG_RE = (SASS_TOKENS && SASS_TOKENS.REG_RE) || /\b(UR|UP|R|P)\d+\b/g;
  const LABEL_RE = /\.L_[\w$]+/g;
  const NORMALIZERS = {
    reuse: {
      title: "ignore .reuse operand-cache hints",
      make: () => (t) => t.replace(/\.reuse\b/g, ""),
    },
    // Alignment ignores label identity, so an inserted block cannot knock the rest out of alignment.
    labelsAny: {
      title: "ignore branch-label identity",
      make: () => (t) => t.replace(LABEL_RE, ".L"),
    },
    // Classification renames reference labels through the aligned definitions, so a branch still targeting its partner is
    // a relabel and one targeting another is a real change.
    labelMap: {
      title: "rename reference labels through the aligned label definitions",
      make: (ctx) => (ctx && ctx.side === "a" && ctx.labelMap)
        ? (t) => t.replace(LABEL_RE, (m) => ctx.labelMap.get(m) || m)
        : (t) => t,
    },
    regs: {
      title: "collapse register numbers to their class " +
        "(R/UR/P/UP; RZ/PT/URZ/UPT and B0.. kept)",
      make: () => (t) => t.replace(REG_RE, "$1"),
    },
  };

  // Align at the most permissive view; classify finest first. A pair equal at no level renders as removed plus added.
  // `words` also compares the instruction words: "enc" the whole encoding where both rows have one (nvdisasm prints some
  // different encodings as the same text), else the control word (stall, yield, scoreboards, waits, reuse); "ctrl" the
  // control word only, since a relabeled branch's offset differs. A side with no control word compares by text alone.
  // `label`: only a row that names a branch label can be a relabel. .reuse is a control-word field, so a .reuse-only
  // change is a ctrl row.
  const ALIGN = { id: "align", uses: ["labelsAny", "reuse", "regs"] };
  const LEVELS = [
    { id: "same",    uses: [], words: "enc" },
    { id: "relabel", uses: ["labelMap"], words: "ctrl", label: true },
    { id: "ctrl",    uses: ["labelMap", "reuse"] },
    { id: "regs",    uses: ["labelMap", "reuse", "regs"] },
  ];
  const HAS_LABEL = /\.L_[\w$]/;

  function rowText(row) {
    if (!row) return "";
    if (row.label != null) return String(row.label) + ":";
    return String(row.sass != null ? row.sass : (row.text || ""));
  }

  // normalize a whole side at one level
  function normalizeSide(texts, level, ctx) {
    const fns = level.uses.map((id) => NORMALIZERS[id].make(ctx));
    return texts.map((t) => fns.reduce((x, f) => f(x), t));
  }

  // Linear-space Myers (middle snake): matched [ai, bi] pairs in order. O((N+M)·D) time, O(N+M) memory.
  function lcsPairs(a, b) {
    const out = [];
    rec(0, a.length, 0, b.length);
    return out;

    function rec(a0, a1, b0, b1) {
      while (a0 < a1 && b0 < b1 && a[a0] === b[b0]) { out.push([a0, b0]); a0++; b0++; }
      const suf = [];
      while (a0 < a1 && b0 < b1 && a[a1 - 1] === b[b1 - 1]) { a1--; b1--; suf.push([a1, b1]); }
      if (a0 < a1 && b0 < b1) {
        const s = midSnake(a0, a1, b0, b1);
        // Both sub-problems shrink after trimming; the guard catches a degenerate whole-range snake.
        const whole = s.x0 === a0 && s.y0 === b0 && s.x1 === a1 && s.y1 === b1;
        if (!whole) {
          rec(a0, s.x0, b0, s.y0);
          for (let x = s.x0, y = s.y0; x < s.x1; x++, y++) out.push([x, y]);
          rec(s.x1, a1, s.y1, b1);
        }
      }
      for (let i = suf.length - 1; i >= 0; i--) out.push(suf[i]);
    }

    // Reverse runs on the reversed sub-sequences; reverse diagonal k' is forward diagonal delta - k'.
    function midSnake(a0, a1, b0, b1) {
      const N = a1 - a0, M = b1 - b0, delta = N - M, odd = (delta & 1) !== 0;
      const max = Math.ceil((N + M) / 2), off = max + 1;
      const vf = new Int32Array(2 * max + 3), vb = new Int32Array(2 * max + 3);
      vf[off + 1] = 0; vb[off + 1] = 0;
      for (let d = 0; d <= max; d++) {
        for (let k = -d; k <= d; k += 2) {
          let x = (k === -d || (k !== d && vf[off + k - 1] < vf[off + k + 1]))
            ? vf[off + k + 1] : vf[off + k - 1] + 1;
          let y = x - k;
          const xs = x, ys = y;
          while (x < N && y < M && a[a0 + x] === b[b0 + y]) { x++; y++; }
          vf[off + k] = x;
          if (odd) {
            const kr = delta - k;
            if (kr >= -(d - 1) && kr <= d - 1 && x + vb[off + kr] >= N)
              return { x0: a0 + xs, y0: b0 + ys, x1: a0 + x, y1: b0 + y, d: 2 * d - 1 };
          }
        }
        for (let k = -d; k <= d; k += 2) {
          let x = (k === -d || (k !== d && vb[off + k - 1] < vb[off + k + 1]))
            ? vb[off + k + 1] : vb[off + k - 1] + 1;
          let y = x - k;
          const xs = x, ys = y;
          while (x < N && y < M && a[a1 - 1 - x] === b[b1 - 1 - y]) { x++; y++; }
          vb[off + k] = x;
          if (!odd) {
            const kf = delta - k;
            if (kf >= -d && kf <= d && vf[off + kf] + x >= N)
              return { x0: a0 + N - x, y0: b0 + M - y, x1: a0 + N - xs, y1: b0 + M - ys, d: 2 * d };
          }
        }
      }
      // Unreachable for well-formed input.
      return { x0: a1, y0: b1, x1: a1, y1: b1, d: N + M };
    }
  }

  function intern(seqs) {
    const codes = new Map();
    return seqs.map((texts) => {
      const arr = new Int32Array(texts.length);
      texts.forEach((t, i) => {
        let c = codes.get(t);
        if (c == null) { c = codes.size; codes.set(t, c); }
        arr[i] = c;
      });
      return arr;
    });
  }

  // The k-th register tokens that differ between two texts equal at the regs level.
  function regTokenDiff(cur, ref) {
    const tc = cur.match(REG_RE) || [], tr = ref.match(REG_RE) || [];
    const out = [];
    for (let k = 0; k < Math.max(tc.length, tr.length); k++)
      if (tc[k] !== tr[k]) out.push(k);
    return out;
  }

  // Each row's encoding (lower-case hex of its 128-bit word) and control word as keys: "" for a label, null when the
  // side does not have it. The control word is the flow's (by flow index), else read from the encoding (bits 105-125).
  const HEX32 = /^(?:0x)?[0-9a-f]{32}$/i;
  function wordKeys(rows, ctrl) {
    const enc = [], ctl = [];
    let k = 0;
    for (const r of rows) {
      if (r.label != null) { enc.push(""); ctl.push(""); continue; }
      const c = Array.isArray(ctrl) ? ctrl[k] : null;
      k++;
      const ic = HEX32.test(String(r.ic || "")) ? String(r.ic).replace(/^0x/i, "").toLowerCase() : null;
      const w = ic ? BigInt("0x" + ic) : null;
      enc.push(ic);
      ctl.push(Array.isArray(c) ? c.join(",") : w == null ? null : [(w >> 105n) & 15n, 1n - ((w >> 109n) & 1n),
        (w >> 110n) & 7n, (w >> 113n) & 7n, (w >> 116n) & 63n, (w >> 122n) & 15n].join(","));
    }
    return { enc, ctl };
  }

  // An anchor of curRows.length means "after the last row". `ctrl` {a, b}: each side's flow.ctrl (by flow index), which
  // also turns on the comparison of the rows' instruction words (`ic`); without it the levels compare text alone.
  function model(refRows, curRows, ctrl) {
    const ta = refRows.map(rowText), tb = curRows.map(rowText);
    const na = normalizeSide(ta, ALIGN), nb = normalizeSide(tb, ALIGN);
    const [ca, cb] = intern([na, nb]);
    const pairs = lcsPairs(ca, cb);

    // label map from the aligned label DEFINITIONS (both rows are labels)
    const labelMap = new Map();
    for (const [ai, bi] of pairs)
      if (refRows[ai].label != null && curRows[bi].label != null)
        labelMap.set(String(refRows[ai].label), String(curRows[bi].label));
    const ctxA = { side: "a", labelMap }, ctxB = { side: "b", labelMap };
    const W = ctrl ? { a: wordKeys(refRows, ctrl.a), b: wordKeys(curRows, ctrl.b) } : null;
    const ladder = LEVELS.map((L) => ({
      id: L.id, L, a: normalizeSide(ta, L, ctxA), b: normalizeSide(tb, L, ctxB) }));
    const wordsFit = (L, ai, bi) => {
      if (L.label && !HAS_LABEL.test(ta[ai])) return false;
      if (!W || !L.words) return true;
      const ea = W.a.enc[ai], eb = W.b.enc[bi], ka = W.a.ctl[ai], kb = W.b.ctl[bi];
      if (L.words === "enc" && ea != null && eb != null) return ea === eb;
      return ka == null || kb == null || ka === kb;
    };

    const marks = new Array(curRows.length).fill(null);
    const delBefore = new Map();
    // encoding: ctrl rows whose control word is equal too (another bit of the word differs); ctrlUnknown: aligned rows
    // compared by text alone, per side, because that side has no control word
    const stats = { same: 0, relabel: 0, ctrl: 0, regs: 0, add: 0, del: 0,
                    moved: 0, retarget: 0, encoding: 0, ctrlUnknown: { a: 0, b: 0 } };
    const pushDel = (anchor, entry) => {
      if (!delBefore.has(anchor)) delBefore.set(anchor, []);
      delBefore.get(anchor).push(entry);
    };
    // An aligned pair that classifies at no level is unmatched too.
    const gaps = [];
    let pa = -1, pb = -1;
    const flush = (aEnd, bEnd) => {
      if (pa + 1 < aEnd || pb + 1 < bEnd) gaps.push([pa + 1, aEnd, pb + 1, bEnd]);
    };
    for (const [ai, bi] of pairs) {
      let kind = null;
      for (const L of ladder) if (L.a[ai] === L.b[bi] && wordsFit(L.L, ai, bi)) { kind = L.id; break; }
      if (kind == null) { stats.retarget++; continue; }   // stays in the gap
      flush(ai, bi);
      const m = { kind, a: ai };
      if (W && refRows[ai].label == null) {
        if (W.a.ctl[ai] == null) stats.ctrlUnknown.a++;
        if (W.b.ctl[bi] == null) stats.ctrlUnknown.b++;
        if (kind === "ctrl" && W.a.ctl[ai] != null && W.a.ctl[ai] === W.b.ctl[bi]) { m.enc = true; stats.encoding++; }
      }
      if (kind !== "same") m.refText = ta[ai];
      if (kind === "regs") m.regDiff = regTokenDiff(tb[bi], ta[ai]);
      marks[bi] = m;
      stats[kind]++;
      pa = ai; pb = bi;
    }
    flush(refRows.length, curRows.length);

    // Deletions anchor before their gap's first current row. Moves pair a deleted and an added line equal at the regs
    // level with labels mapped, so a retargeted branch never reads as moved.
    const coarse = ladder[ladder.length - 1];
    const delByText = new Map();
    const dels = [];
    for (const [a0, a1, b0] of gaps) {
      for (let ai = a0; ai < a1; ai++) {
        const e = { a: ai, kind: "del", text: ta[ai], anchor: b0 };
        dels.push(e);
        if (refRows[ai].label == null) {
          if (!delByText.has(coarse.a[ai])) delByText.set(coarse.a[ai], []);
          delByText.get(coarse.a[ai]).push(e);
        }
      }
    }
    let mvId = 0;
    for (const [, , b0, b1] of gaps) {
      for (let bi = b0; bi < b1; bi++) {
        const q = curRows[bi].label == null ? delByText.get(coarse.b[bi]) : null;
        if (q && q.length) {
          const e = q.shift();
          e.kind = "moved"; e.mv = mvId; e.to = bi;
          marks[bi] = { kind: "moved", a: e.a, refText: ta[e.a], mv: mvId,
                        regDiff: regTokenDiff(tb[bi], ta[e.a]) };
          mvId++;
          stats.moved++;
        } else {
          marks[bi] = { kind: "add", a: null };
          stats.add++;
        }
      }
    }
    for (const e of dels) {
      if (e.kind === "del") stats.del++;
      pushDel(e.anchor, e);
    }
    const refFlowIdx = new Array(refRows.length);
    for (let i = 0, k = 0; i < refRows.length; i++)
      refFlowIdx[i] = refRows[i].label == null ? k++ : -1;
    const nDiff = stats.regs + stats.add + stats.del + stats.moved;
    return {
      ok: true, marks, delBefore, stats, refFlowIdx,
      nRef: refRows.length, nCur: curRows.length,
      identical: nDiff === 0 && stats.ctrl === 0 && stats.relabel === 0 &&
        stats.ctrlUnknown.a + stats.ctrlUnknown.b === 0,
      identical_modulo_regs: stats.add + stats.del + stats.moved === 0,
      levels: LEVELS.map((L) => L.id),
      normalized: ALIGN.uses.map((id) => NORMALIZERS[id].title).join("; "),
    };
  }

  // regs: the highest general register the flow's read and write marks name + 1, so a wide operand counts every
  // register it covers (the listing's own count, not ptxas's; null without a flow); ldl/stl: local loads and stores;
  // insns: rows. Both sides go through this one function, so their delta is like for like.
  function listingStats(rows, flow) {
    let ldl = 0, stl = 0, insns = 0, regs = null;
    for (const row of rows || []) {
      if (!row || row.label != null) continue;
      const t = String(row.sass != null ? row.sass : (row.text || ""));
      if (!t.trim()) continue;
      insns++;
      const op = (SASS_TOKENS ? SASS_TOKENS.stripPredGuard(t) : t.replace(/^\s*@!?U?P[T\d]+\s+/, "")).split(/[\s.]/)[0];
      if (op === "LDL") ldl++;
      else if (op === "STL") stl++;
    }
    if (flow && Array.isArray(flow.regs) && Array.isArray(flow.rw)) {
      let maxR = -1;
      for (const marks of flow.rw) for (const mk of marks || []) {
        const r = /^R(\d+)$/.exec(String(flow.regs[Array.isArray(mk) ? mk[0] : -1] || ""));
        if (r) maxR = Math.max(maxR, Number(r[1]));
      }
      regs = maxR + 1;
    }
    return { regs, ldl, stl, insns };
  }

  // The header summary's chips for a model's stats, each {text, cls, title}: the count and a word or glyph per kind.
  // Rows that differ only in a branch label's name read "labels", never "L2", which read as the L2 cache.
  function summaryChips(s) {
    const out = [], chip = (text, cls, title) => out.push({ text, cls, title });
    const rows = (n) => n + (n === 1 ? " row" : " rows");
    const differ = (n) => rows(n) + (n === 1 ? " differs" : " differ");
    if (s.regs) chip("≈" + s.regs, "sd-c-regs", differ(s.regs) + " only in register numbers");
    if (s.add) chip("+" + s.add, "sd-c-add", rows(s.add) + " added");
    if (s.del) chip("−" + s.del, "sd-c-del", s.del + " reference " + (s.del === 1 ? "row" : "rows") + " removed" +
      (s.retarget ? " (" + s.retarget + " of the −/+ pairs are branch retargets: same " +
       "instruction, different label)" : ""));
    if (s.moved) chip("↕" + s.moved, "sd-c-moved", rows(s.moved) + " moved (same text elsewhere; approximate)");
    const resched = s.ctrl - s.encoding, unk = s.ctrlUnknown || { a: 0, b: 0 };
    if (resched) chip(resched + " rescheduled", "sd-c-ctrl", differ(resched) + " only in " +
      (resched === 1 ? "its" : "their") + " control word: stall, yield, scoreboards, waits or .reuse");
    if (s.encoding) chip(s.encoding + " re-encoded", "sd-c-ctrl", rows(s.encoding) +
      (s.encoding === 1 ? " reads the same, control word included, but its instruction word differs"
        : " read the same, control word included, but their instruction words differ"));
    if (unk.a || unk.b) chip("control words unknown", "sd-c-ctrl", "the " +
      (unk.a && unk.b ? "reference and current listings have" : unk.a ? "reference listing has" : "current listing has") +
      " no control words for some rows, so those rows are compared by text alone");
    if (s.relabel) chip(s.relabel + (s.relabel === 1 ? " label" : " labels"), "sd-c-same", differ(s.relabel) +
      " only in a branch label's name, so " + (s.relabel === 1 ? "it counts" : "they count") + " as the same");
    return out;
  }

  const PURE = { model, lcsPairs, rowText, regTokenDiff, listingStats, summaryChips, NORMALIZERS, LEVELS,
                 ALIGN, _REG_RE: REG_RE };
  if (typeof module === "object" && module.exports) module.exports = PURE;
  if (typeof window === "undefined") return;

  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  let ENABLED = false;             // in-memory only: a reload starts plain
  let PENDING = false;             // a toggle is in flight (ref load / dialog / pin)
  let REFS = new Map();            // kernel name -> {vid, label, art} | null
  let LOADING = new Map();         // kernel name -> Promise
  let CUR = null;                  // {name, func, insns, model, ref, status}
  let rerender = null;             // SassFlow re-render (registered below)
  // With a B on the state bar (HISTORY_STATE_CONTRACTS.md §1.7) the reference is B's frozen SASS and the diff stays on
  // while B does unless its independent Diff toggle is off; clearing B restores the pinned reference.
  let PAIR = null;
  const PREFS = new Map();         // B's vid, or "twin:" + a reference's vid -> a reference record (as REFS) | null
  const PLOADING = new Map();      // the same keys -> Promise
  // The kernel whose rows the pane diffs against its plain CUDA reference, the build of its source with every
  // __sass__ block replaced by its else body (docs/INLINE_SASS.md section 14), whatever is pinned; else null. That
  // reference is built only when asked: the "vs plain CUDA" press, and each build while this view is on
  // (RefCompare.twinWanted). Its version is the one the serve says this build states (RefCompare.statedOf).
  let TWIN = null;
  // a kernel's reference twin has no reference of its own, so the diff against one is off there (twinWhy)
  const on = () => PAIR ? (!window.KSettings || KSettings.get("sass.pairDiff") !== false) : ENABLED && !twinWhy();
  const modelCache = new WeakMap();   // insns array -> {vid, func, model}

  const curName = () => (($("kernel") || {}).value || "").replace(/\.json$/, "");
  const curFunc = () => ($("func") || {}).value || "";
  const netFetch = (url, opts) => (typeof KNet !== "undefined" && KNet && KNet.profiledFetch ? KNet.profiledFetch
    : ((typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch) ? BuildProfile.fetch : fetch))(url, opts);

  // A read that failed for a moment (no answer, a gateway between restarts) is cached until a re-pin or a reload, so
  // its words name the reload; a refusal (an ambiguous name, a version that is gone) would only repeat.
  const failWhy = (e) => {
    const m = String((e && e.message) || e);
    return m + (/^(the serve did not answer|HTTP 50[234]\b)/.test(m) ? " — reload the page to try again" : "");
  };
  // A dropped connection, before the reply or in its body, is "the serve did not answer" in every browser's words.
  const noAnswer = () => { throw new Error("the serve did not answer"); };
  async function getJson(url) {
    const r = await netFetch(url + (url.includes("?") ? "&" : "?") + "t=" + Date.now(),
                             { cache: "no-store" }).catch(noAnswer);
    if (!r.ok) throw new Error("HTTP " + r.status + " for " + url);
    return r.json().catch(noAnswer);
  }

  // One function and only the sections a diff reads: a frozen artifact is the whole program, which can run to hundreds
  // of MB, so a failed read says why rather than downloading the whole file.
  const SECTIONS = "split_insns,flow";
  async function loadRefFunc(ref, rel, func) {
    const url = "api/artifact_slice?name=" + encodeURIComponent(rel) +
      "&function=" + encodeURIComponent(func) + "&sections=" + SECTIONS;
    const r = await netFetch(url, { cache: "no-store" }).catch(noAnswer);
    const p = await r.json().catch(() => (r.ok ? noAnswer() : null));
    const fns = p && typeof p.functions === "object" && !Array.isArray(p.functions) ? p.functions : null;
    if (r.ok && fns) return fns[func] || null;
    if (r.ok) throw new Error("the serve's reply held no functions");
    // the serve listed the reference's functions: this reference really has no such function
    if (r.status === 404 && p && Array.isArray(p.functions)) return null;
    throw new Error((p && p.error) || "HTTP " + r.status);
  }

  // A per-name generation voids a load that finishes after a re-pin.
  const GEN = new Map();
  function invalidateRef(name) {
    GEN.set(name, (GEN.get(name) || 0) + 1);
    REFS.delete(name);
    LOADING.delete(name);
  }
  async function loadRef(name, force) {
    if (!name) return null;
    if (force) invalidateRef(name);
    else if (REFS.has(name)) return REFS.get(name);
    if (LOADING.has(name)) return LOADING.get(name);
    const gen = GEN.get(name) || 0;
    const p = (async () => {
      let out = null;
      try {
        const idx = await getJson("data/vindex.json");
        const vid = ((idx && idx.aliases) || {})["ref:" + name];
        if (vid) {
          const desc = ((idx && idx.versions) || []).find((v) => v && v.id === vid);
          const rel = desc && desc.resources && desc.resources.artifact;
          if (!rel) out = { vid, label: desc && desc.label, rel: null,
                            error: "reference version has no artifact snapshot" };
          // the kernel's reference twin (`<name>__ref`) reads as what it is, never by its name
          else {
            // the artifact it was built as (serve/ref_blocks_build.py:version_artifact): a project target's
            // target.kernel is its main file's stem
            const orig = String(((desc && desc.resources) || {}).original_artifact || "");
            const twin = (orig ? orig.replace(/\.json$/, "") : ((desc && desc.target) || {}).kernel) === KSubject.twinName(name);
            out = { vid, label: twin ? "this source's reference" : (desc && desc.label) || vid, twin, rel,
                    fns: new Map(), created_at: desc && desc.created_at };
          }
        }
      } catch (e) {
        out = { vid: null, rel: null, error: "could not read the reference: " + failWhy(e) };
      }
      if ((GEN.get(name) || 0) === gen) {      // still the generation we started
        REFS.set(name, out);
        LOADING.delete(name);
      }
      return out;
    })();
    LOADING.set(name, p);
    return p;
  }

  // Kept for the page's life: a state never changes. `view`: the plain CUDA reference's build (TWIN), not B.
  async function loadPairRef(vid, view) {
    const key = (view ? "twin:" : "") + vid;
    if (PREFS.has(key)) return PREFS.get(key);
    if (PLOADING.has(key)) return PLOADING.get(key);
    const who = view ? "the reference" : "B";
    const kind = view ? { view: true, twin: true } : { pair: true };
    const p = (async () => {
      let out;
      try {
        const idx = await getJson("data/vindex.json");
        const desc = ((idx && idx.versions) || []).find((v) => v && v.id === vid);
        const rel = desc && desc.resources && desc.resources.artifact;
        out = !desc ? { vid, rel: null, ...kind, error: who + " " + vshort(vid) + " (" + vid + ") is not in this server's catalog" }
          : !rel ? { vid, rel: null, ...kind, error: (view ? "the reference" : "B") + "'s build is not on this server (no frozen snapshot)" }
          : { vid, label: view ? "the plain CUDA reference" : desc.label || vid, rel, fns: new Map(),
              created_at: desc.created_at, ...kind };
      } catch (e) {
        out = { vid, rel: null, ...kind, error: "could not read " + who + ": " + failWhy(e) };
      }
      PREFS.set(key, out);
      PLOADING.delete(key);
      return out;
    })();
    PLOADING.set(key, p);
    return p;
  }

  // Where the plain CUDA view of `name` stands: {vid} of the reference the serve says this build states, else
  // {status, waitStart} while the pin is read or the reference builds, or why it did not. One not built for this build
  // is built now (RefCompare.ensureStated); asking again for the same build sends nothing.
  let twinWaitAt = null;
  function twinState(name) {
    const RC = window.RefCompare;
    if (!RC || !RC.statedOf) return { status: "this page cannot build the reference" };
    const waiting = (status) => {
      if (twinWaitAt == null) twinWaitAt = performance.now();
      return { status, waitStart: twinWaitAt };
    };
    if (RC.stating(name)) return waiting("building this source's reference…");
    if (!RC.known()) return waiting("reading the reference…");
    const st = RC.statedOf(name);
    if (st) { twinWaitAt = null; return { vid: st.version_id }; }
    const fail = RC.twinFail(name);
    if (fail) { twinWaitAt = null; return { status: "this source's reference did not build: " + fail }; }
    // a look at an earlier version builds nothing (ensureStated returns at once there)
    if (window.KSubject && KSubject.looking && KSubject.looking()) {
      twinWaitAt = null;
      return { status: "the plain CUDA reference is built for the working copy: leave the look to see it" };
    }
    // after this render: its answer repaints the pane (kscope:ref)
    queueMicrotask(() => RC.ensureStated());
    return waiting("building this source's reference…");
  }
  // The pin's reads and the reference's builds repaint the view when what it stands on changed.
  let twinSeen = "", pinFnSeen = "";
  document.addEventListener("kscope:ref", () => {
    paintTwinCtl();
    if (!TWIN || !on() || PAIR) {
      twinSeen = "";
      // the pinned reference's function the diff reads (ref_set's `function`) changed: draw against the new one
      const RC = window.RefCompare;
      const f = !TWIN && on() && !PAIR && RC && RC.pinnedFunction ? RC.pinnedFunction(curName()) : "";
      if (f !== pinFnSeen) { pinFnSeen = f; if (on() && rerender) rerender(); }
      return;
    }
    const RC = window.RefCompare;
    const st = RC && RC.statedOf ? RC.statedOf(TWIN) : null;
    const key = [TWIN, st && st.version_id, RC && RC.stating(TWIN), RC && RC.twinFail(TWIN), RC && RC.known()].join("|");
    if (key !== twinSeen) { twinSeen = key; if (rerender) rerender(); }
  });

  // Synchronous; an unloaded reference starts its load and re-renders after.
  const referenceStarts = new Map();
  let referenceStartedAt = performance.now();
  function prepare(insns, flow) {
    cancelPinAskOfOtherKernel();
    if (!on()) { CUR = null; return null; }
    const name = curName(), func = curFunc();
    // the plain CUDA view is one kernel's: another kernel on screen ends it, so it never diffs against a stranger
    if (TWIN && TWIN !== name) { TWIN = null; ENABLED = false; CUR = null; paintSummary(); return null; }
    const twin = !PAIR && TWIN ? twinState(name) : null;
    if (twin && !twin.vid) {
      CUR = { name, func, insns, model: null, ref: null, waitStart: twin.waitStart, status: twin.status };
      return CUR;
    }
    const ref = PAIR ? PREFS.get(PAIR.vid) : twin ? PREFS.get("twin:" + twin.vid) : REFS.get(name);
    if (ref === undefined) {
      const owner = PAIR ? PAIR.vid : twin ? "twin:" + twin.vid : name;
      if (!referenceStarts.has(owner)) referenceStarts.set(owner, performance.now());
      referenceStartedAt = referenceStarts.get(owner);
      (PAIR ? loadPairRef(PAIR.vid) : twin ? loadPairRef(twin.vid, true) : loadRef(name))
        .then(() => { if (on() && rerender) rerender(); });
      CUR = { name, func, insns, model: null, ref: null,
              waitStart: referenceStartedAt, status: PAIR ? "loading B's SASS…" : "loading the reference…" };
      return CUR;
    }
    if (!ref) { CUR = { name, func, insns, model: null, ref: null, status: "no reference pinned for this kernel" }; return CUR; }
    if (!ref.rel) { CUR = { name, func, insns, model: null, ref, status: ref.error || "reference unreadable" }; return CUR; }
    // the reference body arrives one function at a time (loadRefFunc): this function's, or the one the pin names
    // (another kernel's function pinned in the ref box, ref_set's `function`), which a compare runs too
    const RC = window.RefCompare;
    const refFn = (!PAIR && !twin && RC && RC.pinnedFunction && RC.pinnedFunction(name)) || func;
    if (!ref.fns.has(refFn)) {
      if (!ref.pending) ref.pending = new Set();
      if (!ref.pending.has(refFn)) {
        ref.pending.add(refFn); ref.startedAt = performance.now();
        // a pinned reference's generation; B's record is never re-pinned
        const fixed = ref.pair || ref.view;
        const gen = fixed ? 0 : (GEN.get(name) || 0);
        const stale = () => !fixed && (GEN.get(name) || 0) !== gen;
        loadRefFunc(ref, ref.rel, refFn).then((F) => {
          ref.pending.delete(refFn);
          if (stale()) return;                         // re-pinned meanwhile
          ref.fns.set(refFn, F);
          if (on() && rerender) rerender();
        }, (e) => {
          ref.pending.delete(refFn);
          if (stale()) return;
          ref.fns.set(refFn, undefined);
          ref.error = "could not read " + (ref.pair ? "B" : "the reference") + ": " + failWhy(e);
          if (on() && rerender) rerender();
        });
      }
      CUR = { name, func, insns, model: null, ref,
              waitStart: ref.error ? null : ref.startedAt, status: ref.error || (ref.pair ? "loading B's SASS…" : "loading the reference…") };
      return CUR;
    }
    let F = ref.fns.get(refFn);
    if (F === undefined && ref.error) {
      CUR = { name, func, insns, model: null, ref, status: ref.error };
      return CUR;
    }
    let note = null;
    if (!F || !Array.isArray(F.split_insns)) {
      // An honest empty reference side: every current row is an addition.
      F = { split_insns: [] };
      note = ref.pair ? "function not in B — every row is added"
        : "function not in the reference — every row is added";
    }
    let c = modelCache.get(insns);
    // The reference side's truncation follows sass.showTail, so it is part of the cache key.
    const tail = SassTail.show();
    const curCtrl = flow && Array.isArray(flow.ctrl) ? flow.ctrl : null;
    if (!c || c.vid !== ref.vid || c.func !== func || c.refFn !== refFn || c.tail !== tail || c.ctrl !== curCtrl) {
      // The same tail treatment as the current rows, or the hidden trap and NOP pad return as "removed".
      const refRows = SassTail.rows(F.split_insns, F.flow);
      const refF = refRows === F.split_insns ? F
        : Object.assign({}, F, { split_insns: refRows });
      const ctrl = { a: F.flow && Array.isArray(F.flow.ctrl) ? F.flow.ctrl : null, b: curCtrl };
      c = { vid: ref.vid, func, refFn, tail, ctrl: curCtrl, model: model(refRows, insns, ctrl), refF };
      modelCache.set(insns, c);
    }
    CUR = { name, func, insns, model: c.model, refF: c.refF, ref, status: null, note };
    if (ref.pair) {
      // the strip's facts, both sides through ONE counter (listingStats)
      if (!c.stats) c.stats = { a: listingStats(insns, flow), b: listingStats(c.refF.split_insns, c.refF.flow) };
      CUR.stats = c.stats;
    }
    return CUR;
  }

  // The plain renderer has no diff: say so, so no strip or chip keeps another function's counts.
  function noFlow() {
    cancelPinAskOfOtherKernel();
    if (!on()) { CUR = null; return; }
    CUR = { name: curName(), func: curFunc(), insns: null, model: null, ref: null,
            status: "no diff for this function (its listing has no flow data)" };
    paintSummary();
  }

  // ---- per-row queries used by the row renderers ----------------------------
  const markOf = (i) => (CUR && CUR.model) ? CUR.model.marks[i] : null;
  const delsBefore = (i) => (CUR && CUR.model) ? (CUR.model.delBefore.get(i) || []) : [];
  // the reference row + its flow index (for the ctrl cell) of a deletion entry
  function refCtrl(aIndex) {
    const F = CUR && CUR.refF, M = CUR && CUR.model;
    if (!F || !M || !F.flow || !Array.isArray(F.flow.ctrl)) return null;
    const idx = M.refFlowIdx[aIndex];
    return idx >= 0 ? (F.flow.ctrl[idx] || null) : null;
  }
  function refRowOf(e) {
    const F = CUR && CUR.refF;
    if (!F) return { row: null, ctrl: null };
    return { row: F.split_insns[e.a], ctrl: refCtrl(e.a), ordinal: (CUR.model.refFlowIdx[e.a] ?? -1) + 1 };
  }
  // Only meaningful for text-equal pairs (the diff-mode ctrl pill).
  function ctrlDiffers(i, curCtrl) {
    const m = markOf(i);
    if (!m || m.a == null || !CUR.refF || !CUR.refF.flow || !CUR.refF.flow.ctrl) return false;
    const rc = refCtrl(m.a);
    return JSON.stringify(rc || null) !== JSON.stringify(curCtrl || null);
  }

  // The spans come from app.js's wrapRegs, in text order.
  function markRegSpans(html, m) {
    if (!m || !m.regDiff || !m.regDiff.length) return html;
    const set = new Set(m.regDiff);
    const refToks = String(m.refText || "").match(REG_RE) || [];
    let k = -1;
    return html.replace(/<span class="reg" data-reg="([^"]+)"/g, (s, r) => {
      k++;
      if (!set.has(k)) return s;
      return `<span class="reg sd-tok" data-reg="${r}" title="ref: ${esc(refToks[k] || "—")}"`;
    });
  }

  const KIND_GLYPH = { same: "", relabel: "", ctrl: "·", regs: "≈", add: "+", del: "−", moved: "↕" };
  const KIND_TITLE = {
    same: "Same as the reference",
    relabel: "Only the branch-label numbering differs",
    ctrl: "Only the control word differs: stall, yield, scoreboards, waits or .reuse",
    enc: "Only the encoding differs: the text and the control word read the same",
    regs: "Only register numbers differ (the changed ones are underlined)",
    add: "Added: not in the reference",
    del: "Removed: in the reference, not in the current SASS",
    moved: "Moved: the same instruction sits elsewhere in the reference (approximate)",
  };
  // A bare kind is a legend entry (help); with the reference's text it is data.
  function markCellHtml(m) {
    // an unmarked row is plainly the same: no tip
    if (!m || m.kind === "same") return `<span class="sdm sd-m-same"></span>`;
    let title = KIND_TITLE[m.enc ? "enc" : m.kind] || m.kind;
    if (m.refText != null) title += "\nref: " + m.refText;
    return `<span class="sdm sd-m-${m.kind}" title="${esc(title)}"` +
      `${m.refText == null ? ' data-tip="help"' : ""}>${KIND_GLYPH[m.kind] || ""}</span>`;
  }

  // ---- header controls ------------------------------------------------------
  // With a B on the state bar the toggle holds sass.pairDiff; without one it is this page's in-memory diff against
  // the pinned reference, which a reload drops, so it is not a setting then.
  const NOT_SETTING_WHY = "this page's diff against the pinned reference";
  function toggleMark() {
    return PAIR ? `data-setting="sass.pairDiff"` : `data-not-setting="${NOT_SETTING_WHY}"`;
  }
  function markToggle(cb) {
    if (PAIR) { cb.dataset.setting = "sass.pairDiff"; delete cb.dataset.notSetting; }
    else { cb.dataset.notSetting = NOT_SETTING_WHY; delete cb.dataset.setting; }
  }
  function ctlHtml() {
    return `<label class="sd-toggle" title="Tint rows by how they differ from the pinned reference" ` +
      `data-tip="help">` +
      `<input type="checkbox" id="sdToggle" ${toggleMark()}${on() ? " checked" : ""}> diff</label>` +
      `<span class="sd-twin" id="sdTwinCtl"></span>` +
      `<span class="sd-summary" id="sdSummary"></span>`;
  }

  // ---- the plain CUDA reference of an inline SASS kernel (TWIN) --------------------------------------------------
  const twinShown = (name) => !!name && TWIN === name && ENABLED && !PAIR;
  // The reference is built when this view asks for it (refcompare.js ensureStated), and nothing pins it.
  const TWIN_TIP = "Tint these rows by how they differ from this kernel built as plain CUDA. That build replaces " +
    "each __sass__ block with its else body. It is built once per build of this source, and again after each build " +
    "while this is on. Opening this view never changes your pinned reference. Nothing runs.";
  // The button beside "diff" on an inline SASS kernel whose source states that reference, or a few words saying
  // why there is none (some block has no else), the blocks on hover. Only while diff is on without B.
  function twinCtlHtml() {
    const name = curName(), RC = window.RefCompare;
    const c = on() && !PAIR && name && RC && RC.coverageOf ? RC.coverageOf(name) : null;
    if (!c || !c.state) return "";
    if (c.state === "uncovered") {
      // the blocks without one, as many as fit a help tip's 480 characters (docs/SETTINGS.md "Help tips")
      const head = "Each __sass__ block needs an else body for the plain CUDA reference. Write " +
        /* not a wait: an abbreviated value or static text. */ "__sass__(...) { SASS } else { CUDA }. Without one: ";
      const n = c.missing.length;
      let where = "";
      for (const [i, m] of c.missing.entries()) {
        const at = (m.file ? m.file + ":" : "line ") + m.line;
        if (i === 12 || head.length + where.length + at.length + 6 > 480) {
          where += i ? /* not a wait: an abbreviated value or static text. */ ", …"
            : /* not a wait: an abbreviated value or static text. */ "…";
          break;
        }
        where += (i ? ", " : "") + at;
      }
      return `<span class="sd-note" title="${esc(head + where + ".")}" data-tip="help">` +
        `${n} block${n === 1 ? " lacks" : "s lack"} an else</span>`;
    }
    const shown = twinShown(name);
    const open = shown && RC.statedOf(name) ? ` <a href="#" id="sdTwinOpen" title="Open this source's reference ` +
      `alone, read-only, with its own SASS, Source and History" data-tip="help">open</a>` : "";
    return `<button type="button" id="sdTwin" aria-pressed="${shown}" title="${esc(TWIN_TIP)}" data-tip="help">` +
      `vs plain CUDA</button>${open}`;
  }
  function paintTwinCtl() {
    const el = $("sdTwinCtl");
    if (!el) return;
    const h = twinCtlHtml();
    if (el._html !== h) { el.innerHTML = h; el._html = h; }
  }
  // A press turns the view on, building the reference unless this build's is built, or off again.
  function toggleTwin() {
    const name = curName();
    TOK++;                           // an enable() in flight no longer counts
    PENDING = false;
    cancelPinAsk();
    if (twinShown(name)) { TWIN = null; ENABLED = false; }
    else { TWIN = name; ENABLED = true; }
    CUR = null;
    if (rerender) rerender();
    paintSummary();
  }
  // Pinning has one surface, the header's reference chip (refcompare.js); turning the diff on with nothing pinned asks
  // what to pin (askPin), through the chip's own presses. The toggle has its own chip, outside the layer strip, which shrinks to zero when crowded.
  function mountCtl() {
    const host = document.querySelector("#sassPane h2");
    if (!host) return null;
    // index.html ships the slot (toolbar.js): fill it once, made here or found.
    let el = $("sdCtl");
    const made = !el;
    if (!el || !el.dataset.sdWired) {
      if (!el) {
        el = document.createElement("span");
        el.id = "sdCtl";
        el.className = "sd-ctl";
      }
      el.dataset.sdWired = "1";
      el.innerHTML = ctlHtml();
      el.addEventListener("change", (e) => {
        const cb = e.target.closest ? e.target.closest("#sdToggle") : null;
        if (!cb) return;
        setEnabled(cb.checked).then(() => { if (rerender) rerender(); });
      });
      el.addEventListener("click", (e) => {
        const t = e.target.closest ? e.target.closest("#sdTwin, #sdTwinOpen") : null;
        if (!t) return;
        e.preventDefault();
        if (t.id === "sdTwin") toggleTwin();
        else if (window.RefCompare && RefCompare.openStated) RefCompare.openStated();
      });
      if (made) host.appendChild(el);
    }
    return el;
  }
  // Chips only; every chip's tooltip names the reference.
  function summaryHtml() {
    if (!on()) return "";
    if (!CUR) return "";
    // with B pinned the pair strip says the status, so it is said once
    // a wait (the reference loading or building) counts its seconds, as the pair strip's does
    if (!CUR.model) return PAIR ? "" : `<span class="sd-note">${CUR.waitStart != null
      ? KElapsed.wait(esc(CUR.status), CUR.waitStart) : esc(CUR.status || "")}</span>`;
    const s = CUR.model.stats, ref = CUR.ref || {};
    // fmt.js's full stamp, in the reader's clock as every other stamp reads (node tests load no fmt.js)
    const when = ref.created_at ? (typeof fmtWhenFull === "function" ? fmtWhenFull(ref.created_at) : "") ||
      String(ref.created_at).slice(0, 19) : "";
    const who = ref.pair ? "vs B " + (ref.vid || "?") + (PAIR && PAIR.implicit ? " (your working copy)" : "") +
      (when ? ", saved " + when : "")
      : (ref.twin ? "vs " : "vs reference ") + (ref.label || ref.vid || "?") +
      (ref.vid ? " (" + ref.vid + ")" : "") + (when ? (ref.view ? ", built " : ", pinned ") + when : "");
    const chip = (txt, cls, title) =>
      `<span class="sd-chip ${cls}" title="${esc(title + " — " + who)}">${txt}</span>`;
    if (CUR.model.identical)
      return chip("identical", "sd-c-same", "every row equals the reference, control words included");
    const bits = summaryChips(s).map((c) => chip(c.text, c.cls, c.title));
    if (!bits.length)
      bits.push(chip("identical", "sd-c-same", "no differences at any level"));
    if (CUR.note) bits.push(`<span class="sd-note">${esc(CUR.note)}</span>`);
    return bits.join(" ");
  }
  // Why the diff against the pinned reference is off here, or "": a kernel's reference twin (app_nav.js twinOfFile)
  // has no reference of its own. A B on the state bar still diffs, since that is a state, not a reference.
  function twinWhy() {
    const k = window.AppLive && AppLive.twinKernel ? AppLive.twinKernel(curName()) : null;
    return k && !PAIR ? "This is " + k + "'s reference, and a reference has no reference of its own to diff " +
      "against." : "";
  }
  function paintSummary() {
    const el = $("sdSummary");
    if (el) el.innerHTML = summaryHtml();
    paintTwinCtl();
    const cb = $("sdToggle");
    if (cb) {
      const twin = twinWhy();
      cb.checked = on() || (!twin && PENDING);  // an in-flight toggle keeps its tick
      cb.disabled = !!twin;
      markToggle(cb);
      const lab = cb.closest("label");
      if (lab) lab.title = twin || (PAIR ? "Diffing against B " + PAIR.vid +
        " (toggle Diff to hide or show this pane independently)"
        : "Tint rows by how they differ from the pinned reference");
      if (lab) lab.classList.toggle("sd-off", !!twin);
    }
    paintPairStrip();
  }

  // Δ = A − B, so a smaller A reads negative; red is "A spills more".
  function aVid() {
    const S = window.KSubject, A = window.AppLive;
    return (S && S.looking && S.looking()) || (A && A.workingVersion ? A.workingVersion() : null);
  }
  function deltaHtml(a, b, worseUp) {
    const d = a - b;
    const cls = !d ? "sd-d0" : (d > 0) === worseUp ? "sd-dbad" : "sd-dgood";
    return `<b>${a}</b> vs ${b} <span class="${cls}">(${d > 0 ? "+" : d < 0 ? "−" : "±"}${Math.abs(d)})</span>`;
  }
  // The shortest unique prefix (vname.js).
  function vshort(v) {
    return typeof KVName !== "undefined" ? KVName.short(v) : String(v).slice(0, 10);
  }
  function pairStripHtml() {
    if (!PAIR) return "";
    const short = (v) => (v ? vshort(v) : "?");
    // A named as the Source pane names it: "(working)" unless you look
    const looking = !!(window.KSubject && KSubject.looking && KSubject.looking());
    const head = `<span class="sd-ps-ab"><b class="sd-ps-a">A</b> <span data-vid="${esc(aVid() || "")}">${esc(short(aVid()))}</span>${looking ? "" : " (working)"} vs ` +
      `<b class="sd-ps-b">B</b> <span data-vid="${esc(PAIR.vid || "")}">${esc(short(PAIR.vid))}</span>${PAIR.implicit ? " (working)" : ""}</span>`;
    if (CUR && (CUR.func !== curFunc() || CUR.name !== curName())) return head;   // another function's
    if (!CUR || !CUR.stats) return head + ` <span class="sd-note">${CUR?.waitStart != null ? KElapsed.wait(esc(CUR.status), CUR.waitStart) : esc(CUR?.status || "")}</span>`;
    const A = CUR.stats.a, B = CUR.stats.b;
    const ls = (x) => x.ldl + x.stl;
    return head +
      ` · <span title="registers the listing reads or writes (highest R + 1, every register of a wide operand); ` +
      `ptxas adds its reserved ones">regs ${A.regs != null && B.regs != null ? deltaHtml(A.regs, B.regs, true) : "?"}</span>` +
      ` · <span title="local-memory loads and stores (LDL ${A.ldl} vs ${B.ldl}, STL ${A.stl} vs ${B.stl}): spills and local arrays">LDL/STL ${deltaHtml(ls(A), ls(B), true)}</span>` +
      ` · <span title="instructions in this function (labels not counted)">inst ${deltaHtml(A.insns, B.insns, true)}</span>` +
      ` <span class="sd-note">Δ = A − B</span>`;
  }
  function paintPairStrip() {
    let el = $("sdPairStrip");
    if (!PAIR || !on()) { if (el) { el.hidden = true; el.innerHTML = ""; } return; }
    if (!el) {
      const host = $("sass");
      if (!host || !host.parentNode) return;
      el = document.createElement("div");
      el.id = "sdPairStrip";
      el.className = "sd-pairstrip";
      el.setAttribute("role", "note");
      host.parentNode.insertBefore(el, host);
    }
    const h = pairStripHtml();
    if (el.innerHTML !== h) el.innerHTML = h;
    el.hidden = false;
  }
  // B follows the chip; a new B (or none) re-renders the listing
  document.addEventListener("kscope:pair", (e) => {
    const d = (e && e.detail) || {};
    const next = d.b ? { vid: String(d.b), label: d.label || "", implicit: !!d.implicit } : null;
    // a pair diffs against B, so nothing is left to pin: an enable() in flight no longer counts, and its dialog closes
    // (as setEnabled's pair branch)
    if (next) { TOK++; PENDING = false; cancelPinAsk(); }
    const same = (!next && !PAIR) || (next && PAIR && next.vid === PAIR.vid && next.implicit === PAIR.implicit);
    PAIR = next;
    if (same) { paintPairStrip(); return; }
    if (rerender) rerender();
    paintSummary();
  });

  if (window.KSettings) KSettings.on("sass.pairDiff", () => { if (rerender) rerender(); paintSummary(); });

  // ---- toggle: the "no ref" dialog -> pin current -> on -----------------------
  async function api(op, body) {
    const t = await Panes.httpPost("api/" + op, body);
    if (!t.sent) return { ok: false, error: "network: " + ((t.err && t.err.message) || t.err) };
    return t.parsed ? t.json : { ok: false, error: "bad response (" + t.status + ")" };
  }
  // The active SASS patch when one is displayed, else the current source build.
  // compare.js defines it once for refcompare.js and this file; index.html loads both.
  const currentSelector = (name) => Compare.currentSelector(name);
  let TOK = 0;                     // bumps on every toggle: an older enable() is void
  async function setEnabled(on) {
    const t = ++TOK;
    if (PAIR) {
      // an enable() in flight no longer counts, so it leaves nothing pending
      PENDING = false;
      cancelPinAsk();
      if (window.KSettings) KSettings.set("sass.pairDiff", !!on);
      CUR = null;
      if (rerender) rerender();
      paintSummary();
      return !!on;
    }
    if (!on) {
      // an untick from anywhere (the command palette reaches the box under the pin dialog) cancels the dialog
      cancelPinAsk();
      ENABLED = false; PENDING = false; CUR = null; TWIN = null;
      if (rerender) rerender();
      paintSummary();
      return false;
    }
    PENDING = true;
    const job = { t };               // enable() takes a fresh token after the pin dialog's answer
    try { return await enable(job); }
    finally { if (job.t === TOK) { PENDING = false; paintSummary(); } }
  }
  // Turning the diff on with nothing pinned asks what to pin, in the page's own dialog (the .sass-isa-dialog family).
  // The reference the source states (its __sass__ { } else { } blocks, refcompare.js statesRef) comes first and is the
  // default when there is one, then the version on screen, then the Reference chip's list when the kernel has more
  // than one version and its chip is on screen. Resolves to "stated", "current", "pick" or null for a cancel. An untick
  // from anywhere, a twin toggle, a pair, an import's reference or another kernel on screen cancels it (cancelPinAsk).
  let PIN_ASK = null;
  function cancelPinAsk() {
    if (!PIN_ASK) return;
    // an answer already given is void too: the dialog closed at the press, and its close event, which resolves the
    // answer, runs a task later, so a cancel in between would otherwise be overridden by it
    PIN_ASK.dataset.cancelled = "1";
    PIN_ASK.close();
  }
  // Another kernel on screen cancels the dialog asked for the last one. Every renderer calls this (prepare for the flow
  // views, noFlow for the plain one), and so does every new subject, which also covers a switch that paints no rows.
  function cancelPinAskOfOtherKernel() { if (PIN_ASK && PIN_ASK.dataset.name !== curName()) cancelPinAsk(); }
  // An earlier state on screen (look mode) cancels it too: nothing is pinned while looking (enable's own refusal).
  document.addEventListener("kscope:subject", (e) => {
    if (PIN_ASK && e && e.detail && e.detail.look) cancelPinAsk();
    else cancelPinAskOfOtherKernel();
  });
  function askPin(name, sel) {
    cancelPinAsk();
    const R = window.RefCompare || {};
    const states = !!(R.statesRef && (R.statesRef(name) || (R.statedOf && R.statedOf(name))));
    // the chip's list opens inside the header, which a whole-page pane hides
    const chip = $("refChip");
    const chipShown = !!chip && chip.getClientRects().length > 0;
    const versions = R.versionsOf ? R.versionsOf(name).filter((v) => v.id !== "current").length : 0;
    const first = states ? "stated" : "current";
    // the default wears the page's primary face (layout_shell.css .sass-isa-actions .kc-primary), the rest the dialog
    // family's
    const btn = (value, label, tip) => `<button value="${value}" title="${esc(tip)}"` +
      (value === first ? ' class="kc-primary" autofocus' : "") + `>${esc(label)}</button>`;
    const dialog = document.createElement("dialog");
    dialog.className = "sass-isa-dialog sd-pin-ask";
    dialog.id = "sdPinAsk";
    dialog.dataset.name = name;
    dialog.setAttribute("aria-labelledby", "sdPinAskQ");
    dialog.innerHTML = `<form method="dialog"><h3 id="sdPinAskQ">No reference pinned for ${esc(name)}</h3>` +
      `<p>The diff shows your SASS against it.</p><div class="sass-isa-actions">` +
      (states ? btn("stated", "Pin source reference", "Build the reference this source states in its " +
        "__sass__ { } else { } blocks if it is not built yet, pin it and turn diff mode on") : "") +
      btn("current", "Pin current version", `Pin ${sel.what} and turn diff mode on: the diff starts identical, ` +
        "then shows your edits") +
      (versions > 1 && chipShown ? btn("pick", "Pick another version", "Open the Reference chip's list to pin " +
        "another version, then turn diff mode on again") : "") +
      btn("cancel", "Cancel", "Leave diff mode off") + "</div></form>";
    // four choices stack, each as wide as the dialog
    const row = dialog.querySelector(".sass-isa-actions");
    row.style.flexDirection = "column";
    row.style.alignItems = "stretch";
    return new Promise((resolve) => {
      dialog.addEventListener("close", () => {
        if (PIN_ASK === dialog) PIN_ASK = null;
        const v = dialog.dataset.cancelled ? null : dialog.returnValue;
        dialog.remove();
        if (v === "pick" && curName() === name && R.openChip) R.openChip();
        else { const t = $("sdToggle"); if (t && t.isConnected) t.focus({ preventScroll: true }); }
        resolve(v === "stated" || v === "current" || v === "pick" ? v : null);
      });
      dialog.addEventListener("keydown", (e) => { if (e.key === "Escape") e.stopPropagation(); });
      // a click on the backdrop, outside the box, is a cancel (as the ISA dialog's, panes_sass.js askOpenIsa); a press
      // that starts inside the box and ends outside it is not
      const outside = (e) => {
        const b = dialog.getBoundingClientRect();
        return e.target === dialog && (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom);
      };
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); });
      dialog.addEventListener("click", (e) => { if (pressedOutside && outside(e)) dialog.close(); });
      document.body.appendChild(dialog);
      PIN_ASK = dialog;
      dialog.showModal();
    });
  }
  // Every await may have seen the box unticked (TOK) or a kernel switch; both void the rest. `job.t` is the token.
  async function enable(job) {
    const name = curName();
    const sel = currentSelector(name);        // read NOW, for THIS kernel
    const gone = () => job.t !== TOK || curName() !== name;
    let ref = await loadRef(name, true);
    if (gone()) return false;
    if (!ref) {
      const st = window.Panes && Panes.probeStatus ? await Panes.probeStatus() : null;
      if (gone()) return false;
      if (!(st && st.allow_run)) {
        // a visitor's preview pins nothing: the press asks them to sign in
        if (Panes.preview()) { KPreview.ask(); return false; }
        alert(`No reference is pinned for "${name}", and this viewer cannot pin one ` +
              `(no live serve). Diff mode stays off.`);
        return false;
      }
      // A reference twin never has a twin: the toggle is off on one (twinWhy), so this only guards a late switch.
      if (twinWhy()) return false;
      // In look mode the selector would name the working build, not the frozen one on screen.
      if (window.KSubject && KSubject.looking && KSubject.looking()) {
        alert(`No reference is pinned for "${name}", and an earlier state is on screen ` +
              `(read-only): nothing is pinned while looking. Back to working to pin one. ` +
              `Diff mode stays off.`);
        return false;
      }
      const choice = await askPin(name, sel);
      // An untick, a twin toggle, a pair or another kernel cancel the dialog itself (cancelPinAsk), also between the press
      // and the dialog's close event, so an answer that arrives is the person's newest word: it takes a fresh token, as a
      // late second enable() may have moved TOK under the modal.
      if (!choice || choice === "pick" || curName() !== name || PAIR) return false;
      job.t = ++TOK;
      PENDING = true;
      // the source's reference pins through the Reference chip's own press, which builds it when the serve has not
      let r;
      if (choice === "stated") r = await RefCompare.pinStated();
      else {
        // the version on screen at the answer: a patch made active while the dialog was open is the one shown
        r = await api("ref_set", { name, version: currentSelector(name).version });
        if (r && r.ok)
          window.dispatchEvent(new CustomEvent("kernelscope:ref-changed", { detail: { name } }));
      }
      if (gone()) return false;
      if (!r || !r.ok) {
        alert("pin failed: " + ((r && r.error) || "?"));
        return false;
      }
      if (window.RefCompare && RefCompare.refresh) RefCompare.refresh();
      ref = await loadRef(name, true);
      if (gone()) return false;
      if (!ref) { alert("the reference was pinned but could not be read back"); return false; }
    }
    ENABLED = true;
    if (rerender) rerender();
    return true;
  }

  // A transient reference held in memory (importview.js "SASS diff vs previous"): nothing pinned or fetched; the next
  // ref change, re-pin or the diff checkbox drops it. ref = {vid, label, fns: Map(function -> {split_insns, flow})}.
  function useReference(name, ref) {
    if (!name || !ref || !(ref.fns instanceof Map)) return false;
    invalidateRef(name);
    TWIN = null;
    REFS.set(name, { vid: String(ref.vid || "transient"), label: ref.label || "previous build",
                     rel: "(in memory)", fns: ref.fns, transient: true,
                     created_at: ref.created_at || null });
    TOK++;
    PENDING = false;
    cancelPinAsk();
    ENABLED = true;
    if (rerender) rerender();
    paintSummary();
    return true;
  }

  // ref changed elsewhere (the header's ref chip): drop the cache and repaint
  window.addEventListener("kernelscope:ref-changed", (e) => {
    const name = e && e.detail && e.detail.name;
    if (name) invalidateRef(name);
    else for (const k of [...REFS.keys(), ...LOADING.keys()]) invalidateRef(k);
    if (on() && rerender) rerender();
  });
  // hovering a moved row lights its partner
  // The lit rows are remembered, so a mouseover away from a moved row clears them with no query over the pane. Over a
  // moved row the partners are looked up again each time, because the blocks view appends rows while the pointer rests.
  let mvLit = [];
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest ? e.target.closest("#sass [data-sd-mv]") : null;
    mvLit.forEach((x) => x.classList.remove("sd-mv-hl"));
    mvLit = t ? [...document.querySelectorAll(`#sass [data-sd-mv="${CSS.escape(t.dataset.sdMv)}"]`)] : [];
    mvLit.forEach((x) => x.classList.add("sd-mv-hl"));
  });

  window.SassDiff = Object.assign({}, PURE, {
    enabled: () => on(),
    // the state pair's B this pane diffs against ({vid, label, implicit}), or null
    pair: () => (PAIR ? Object.assign({}, PAIR) : null),
    setEnabled, useReference, prepare, noFlow, markOf, delsBefore, refRowOf, ctrlDiffers,
    // whether the pane shows `name`'s diff against its plain CUDA reference, which the page then builds after each
    // build (RefCompare.twinWanted)
    twinShown,
    // the reference's rows once loaded (sassflow.js fitColumns sizes # for its numbers and addresses), or null
    refInsns: () => (CUR && CUR.refF && Array.isArray(CUR.refF.split_insns) ? CUR.refF.split_insns : null),
    // the reference row's control word for current row i (the S/Y column), or null
    refCtrlAt: (i) => { const m = markOf(i); return m && m.a != null ? refCtrl(m.a) : null; },
    markCellHtml, markRegSpans, ctlHtml, mountCtl, summaryHtml, paintSummary,
    setRenderer: (fn) => { rerender = fn; },
    current: () => CUR,
  });
})();
