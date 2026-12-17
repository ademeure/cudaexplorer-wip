"use strict";
// The Warp timeline's pure model (ktimeline.js draws it): a kernelscope/ktime@1
// artifact -> rows, bands and summary rows in cycle space. No DOM, no globals
// but KtModel; ktlayout.js and ktsummary.js add to it.
//
// Reader rules the doc leaves open (the engine side must agree):
//  1. Slots: a point's own `slots`, else a dense walk in id order (2 words for
//     a pair point, 1 otherwise). slotPlan is the one implementation.
//  2. Wait = (post - pre) - wait_const; without wait_const, the raw span.
//  3. Unfired: fired[k] decides. Absent, an `init: "sentinel"` point is
//     unfired at clock 0 and a dominator-spine point always fired.
//  4. Rings (loops: immediate): `size` entries from word `start`, then the
//     firing counter at word `count`; firing i sits at entry i % size.
//  5. First iteration (loops: stats, only in captures stored before that mode
//     was removed): stats.first keeps the first full iteration beside the home
//     (last) words. iterShows is the one filter of
//     which firings are drawn.
//  6. exit_block {start, end} is the exit store epilogue, drawn as the row's
//     hatched tail; the warp total stays entry -> exit.
//  7. Time base: t0_ns (global timer) x clock_ghz.mean shifts rows onto one
//     axis; timeOrigins/shiftOf are the one reader.
// Gap folding: in loops: last mode most of a warp's cycles carry no mark, so a
// stretch no drawn warp marks, at least a quarter of the axis and 4096 cycles, is
// drawn as a fixed 48 px break. SR_CLOCKLO is per SM: each SMID gets its own
// group and origin, and x is cycles after the row's origin, so every SM's axis
// shares one cycle -> px map (one span, one fold plan).

// ==== KTMODEL-BEGIN =======================================================
const KtModel = (function () {
  // Most expensive first: a wait covering an LDG and an IADD is a memory wait.
  const LAT_CLASSES = ["vmem", "tma", "mma", "smem", "sync", "alu", "other"];
  const CLASS_LABEL = { vmem: "global / vmem", tma: "TMA", mma: "MMA",
                        smem: "shared", sync: "barrier / mbarrier",
                        alu: "ALU", other: "other" };
  const classOk = (c) => (LAT_CLASSES.indexOf(c) >= 0 ? c : "other");
  const classVar = (c) => "var(--kt-" + classOk(c) + ")";
  const classLabel = (c) => CLASS_LABEL[classOk(c)];
  const KINDS = ["entry", "exit", "sb_wait", "mbar_wait", "bar", "region",
                 "sass_block", "mark", "bracket"];
  const KIND_CLASS = { bar: "sync", mbar_wait: "sync", entry: "other",
                       exit: "other", region: "other", sb_wait: "other",
                       sass_block: "other", mark: "other", bracket: "other" };
  // A SASS block point brackets one __sass__ block. Its number is the
  // block's own cycles, not a wait: it never ranks and never adds to a wait total.
  const BLOCK_KIND = "sass_block";
  const isBlock = (pt) => !!pt && pt.kind === BLOCK_KIND;
  // Brackets (named spans) and blocks are spans: outlined bands behind the waits,
  // never ranked, never in a warp's wait total. A mark is a named instant.
  const BRACKET_KIND = "bracket", MARK_KIND = "mark";
  const SPAN_KINDS = [BLOCK_KIND, BRACKET_KIND];
  const isSpan = (pt) => !!pt && SPAN_KINDS.indexOf(pt.kind) >= 0;
  const isBracket = (pt) => !!pt && pt.kind === BRACKET_KIND;
  const isMark = (pt) => !!pt && pt.kind === MARK_KIND;
  // Explicit layers, not rank order: a forced wait ranks after the blocks and was
  // painted under them.
  const paintLayer = (pt) => (isSpan(pt) ? 0 : isMark(pt) ? 2 : 1);
  function paintOrder(marks) {
    return (marks || []).map((m, i) => [m, i])
      .sort((a, b) => paintLayer(a[0] && a[0].pt) - paintLayer(b[0] && b[0].pt)
                      || a[1] - b[1])
      .map((x) => x[0]);
  }
  // A mark on a row that already holds a point names that host instead of adding
  // a point (points[].marks).
  function pointMarks(pt) {
    const own = pt && Array.isArray(pt.marks)
      ? pt.marks.map((m) => (m && typeof m === "object" ? m.name : m))
        .filter((s) => s != null && String(s) !== "").map(String) : [];
    return !own.length && isMark(pt) ? [pointLabel(pt)] : own;
  }
  function blockName(pt) {
    const b = (pt && pt.sass_block) || {};
    const ln = Array.isArray(b.lines) && b.lines.length === 2
      ? " (lines " + b.lines[0] + "–" + b.lines[1] + ")" : "";
    return "SASS " + String(b.label || "block") + ln;
  }

  const ROW_CHOICES = [32, 64, 128, 256, 512, 1024, 4096, 8192, 16384, Infinity];
  // A display budget over the stored capture, never a capture limit.
  const ROWS_DEFAULT = 1024;

  const num = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  const cls1 = (c) => (LAT_CLASSES.indexOf(c) >= 0 ? c : null);

  // `class` is the capture document's spelling, `lat_class` model.Producer's.
  function classOf(prod) {
    if (!prod) return "other";
    return cls1(prod.class) || cls1(prod.lat_class) || "other";
  }

  function pointClass(pt) {
    // Array.from, not map: a hole in the list is a producer of class "other", as for...of read it.
    const cs = Array.from(pt && Array.isArray(pt.producers) ? pt.producers : [], classOf);
    return LAT_CLASSES.find((c) => cs.includes(c)) || KIND_CLASS[pt && pt.kind] || "other";
  }

  function pointClasses(pt) {
    const c = (pt && Array.isArray(pt.classes)) ? pt.classes : [];
    return c.map((x) => String(x));
  }
  const _escTag = (s) => String(s).replace(/[&<>"']/g, (ch) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  function classTagsHtml(pt) {
    return pointClasses(pt).map((c) =>
      `<span class="kt-ptcls" title="Point class: what this point waits on" data-tip="help">${_escTag(c)}</span>`).join("");
  }

  function slotPlan(points) {
    const plan = new Map();
    let next = 0;
    (points || []).forEach((pt) => {
      if (!pt || pt.id == null) return;
      const pair = Array.isArray(pt.pair) && pt.pair.length >= 2;
      let s = Array.isArray(pt.slots) && pt.slots.length
        ? pt.slots.filter((k) => num(k) != null) : null;
      if (!s || !s.length) s = pair ? [next, next + 1] : [next];
      next = Math.max(next, s[s.length - 1] + 1);
      plan.set(pt.id, pair ? { pre: s[0], post: s[s.length - 1] }
                           : { pre: null, post: s[0] });
    });
    return plan;
  }

  function firedAt(warp, slot, pt) {
    if (!warp || slot == null) return false;
    const f = warp.fired;
    if (Array.isArray(f) && slot < f.length) return !!f[slot];
    const c = num((warp.clocks || [])[slot]);
    if (c == null) return false;
    return !(pt && pt.init === "sentinel" && c === 0);
  }

  // A fired relative timestamp may be zero. Use the same presence rule
  // for the timeline, ring summaries and exported events.
  function clockAt(warp, slot, pt) {
    return firedAt(warp, slot, pt) ? num((warp.clocks || [])[slot]) : null;
  }

  // `wrapped` marks a negative span (an unwrap the engine did not do); the band
  // is never drawn backwards.
  function waitOf(warp, pl, pt) {
    if (!pl || pl.pre == null) return null;
    // an unfired stamp (a callee point on a warp that took the fast
    // path: both words are the sentinel 0) measured nothing
    const a = clockAt(warp, pl.pre, pt);
    const b = clockAt(warp, pl.post, pt);
    if (a == null || b == null) return null;
    const k = num(pt && pt.wait_const);
    const span = b - a;
    return { pre: a, post: b, span,
             wait: Math.max(0, span - (k || 0)),
             konst: k, raw: k == null, wrapped: span < 0 };
  }

  function ringOf(pt) {
    const r = pt && pt.ring;
    if (!r) return null;
    const start = num(r.start), size = num(r.size), count = num(r.count);
    if (start == null || size == null || count == null || size <= 0) return null;
    const layout = r.layout === "pre-post" ? "pre-post" : "single";
    const per = layout === "pre-post" ? 2 : 1;
    const words = num(r.words) != null ? num(r.words) : size * per;
    return { start, size, count, layout, per, words };
  }

  // A smem ring: samples are not in clocks[]; the engine decodes them into
  // warps[].ring.samples (entry-relative, oldest first).
  function smemRingOf(pt) {
    const r = pt && pt.smem_ring;
    if (!r || typeof r !== "object") return null;
    const tag = num(r.tag);
    if (tag == null) return null;
    return { tag, word: num(r.word), words: num(r.words) || 1 };
  }

  // A warp's ring samples by point, built in one pass per samples array: every surface asks for each warp and
  // point, and a scan of the whole ring per ask cost 205 ms per gemm_live result (128 warps, 83 points).
  // A loaded document is never edited in place, so the samples array is the key.
  const SMEMIX = typeof WeakMap === "function" ? new WeakMap() : null;
  function smemIndex(samples) {
    let ix = SMEMIX && SMEMIX.get(samples);
    if (ix) return ix;
    ix = new Map();
    for (const x of samples) {
      if (!x || x.error) continue;
      const pid = num(x.pid);
      if (!ix.has(pid)) ix.set(pid, []);
      ix.get(pid).push(x);
    }
    if (SMEMIX) SMEMIX.set(samples, ix);
    return ix;
  }
  function smemSamples(warp, pt) {
    const R = warp && warp.ring;
    if (!smemRingOf(pt) || !R || !Array.isArray(R.samples)) return [];
    // a copy: callers own what they are given
    const got = smemIndex(R.samples).get(pt.id);
    return got ? got.slice() : [];
  }

  // Direct log: a logged point writes no word of its own; the
  // engine decodes the warp's log into warps[].log.samples. Twin of
  // ktime_warps.py's log_of/log_index/log_firings/log_unread
  // (tests/test_ktime_log_timeline.py).

  // a kept pair whose clocks are bad still FIRED: one firing, no wait
  const LOG_TIMING_ERRORS = ["post before pre"];

  function logOf(pt) {
    const lg = pt && pt.log;
    return lg && typeof lg === "object" && !Array.isArray(lg) && num(lg.tag) != null ? lg : null;
  }

  const LOGIX = typeof WeakMap === "function" ? new WeakMap() : null;
  // One pass over a warp's log: index = pid -> [[seq, c0, c1, wait], ...] oldest
  // first; named = how many entries the decoder named per pid (null: unattributed).
  function logScan(warp) {
    const lg = warp && warp.log;
    if (LOGIX && lg && typeof lg === "object" && LOGIX.has(lg)) return LOGIX.get(lg);
    const index = new Map(), named = new Map(), first = new Map();
    const samples = lg && typeof lg === "object" ? lg.samples : null;
    if (Array.isArray(samples)) samples.forEach((s) => {
      if (!s || typeof s !== "object" || Array.isArray(s)) return;
      const err = s.error;
      const pid = num(s.pid);
      if (err && LOG_TIMING_ERRORS.indexOf(err) < 0) {
        named.set(pid, (named.get(pid) || 0) + 1);
        let sq = num(s.seq);
        if (sq == null) sq = -1;
        first.set(pid, first.has(pid) ? Math.min(first.get(pid), sq) : sq);
        return;
      }
      if (pid == null) return;
      const seq = num(s.seq);
      const add = (f) => { if (!index.has(pid)) index.set(pid, []); index.get(pid).push(f); };
      if ("stamp" in s) {
        const c = num(s.stamp);
        if (c != null) add([seq, c, c, null]);
        return;
      }
      const a = num(s.pre), b = num(s.post);
      if (a == null || b == null) return;
      add([seq, Math.min(a, b), Math.max(a, b), err ? null : num(s.wait)]);
    });
    const out = { index, named, first };
    if (LOGIX && lg && typeof lg === "object") LOGIX.set(lg, out);
    return out;
  }
  function logIndex(warp) { return logScan(warp).index; }
  function logNamed(warp) { return logScan(warp).named; }

  function logFirings(warp, pt) {
    if (!logOf(pt)) return [];
    return logIndex(warp).get(num(pt.id)) || [];
  }

  // A firing's number among the point's own firings, only where the log proves
  // it: it kept every earlier firing (no overflow, or a cap log's first K-1) and
  // named no entry of this point, or of no point, before it.
  function logIters(warp, pt, firings) {
    const lg = warp && warp.log;
    const rec = logOf(pt);
    const none = firings.map(() => null);
    if (!lg || typeof lg !== "object" || !rec || !firings.length) return none;
    const first = logScan(warp).first;
    const pid = num(pt.id);
    const cuts = [pid, null].filter((k) => first.has(k)).map((k) => first.get(k));
    const cut = cuts.length ? Math.min.apply(null, cuts) : null;
    const full = !!lg.full;
    const k = num(rec.K);
    if (full && (rec.overflow !== "cap" || k == null)) return none;
    return firings.map((f, i) => (f[0] != null && (cut == null || f[0] < cut)
      && (!full || f[0] < k - 1) ? i : null));
  }

  // Why the warp's log may miss firings of this point, or null: ring/cap/overflow
  // (dropped firings, cannot say whose), named (an unpaired entry of the point),
  // anon (an entry it could not attribute). The first that applies.
  function logWhy(warp, pt) {
    const lg = warp && warp.log;
    const rec = logOf(pt);
    if (!rec || !lg || typeof lg !== "object") return null;
    if (lg.full) return rec.overflow === "ring" ? "ring"
      : rec.overflow === "cap" && num(rec.K) != null ? "cap" : "overflow";
    const named = logNamed(warp);
    if (named.get(num(pt.id))) return "named";
    if (named.get(null)) return "anon";
    return null;
  }
  function logWhyText(why, pt) {
    const rec = logOf(pt);
    const k = rec ? num(rec.K) : null;
    switch (why) {
      case "ring": return "the warp's direct log overflowed and kept only its newest "
        + (k != null ? k + " " : "") + "entries";
      case "cap": return "the warp's direct log filled up: it kept its first "
        + (k - 1) + " entries and its last, and dropped those between";
      case "overflow": return "the warp's direct log overflowed and dropped entries";
      case "named": return "the decoder could not pair an entry of this point (it fired, unpaired)";
      case "anon": return "the warp's direct log holds an entry the decoder could not give "
        + "a point (it may be this point's)";
      case "noseq": return "the log entry carries no sequence number";
      default: return "";
    }
  }
  function logMayHaveFired(warp, pt) {
    return logWhy(warp, pt) != null;
  }

  // Points no warp kept a firing of that may still have fired; not "never fired".
  function logUnread(K, fired) {
    const logged = pointsOf(K).filter((p) => logOf(p) && !fired.has(p.id)).map((p) => p.id);
    if (!logged.length) return [];
    let full = false;
    const named = new Set();
    warpsOf(K).forEach((w) => {
      const lg = w && w.log;
      if (!lg || typeof lg !== "object") return;
      full = full || !!lg.full;
      (lg.samples || []).forEach((x) => {
        if (x && x.error && LOG_TIMING_ERRORS.indexOf(x.error) < 0) named.add(num(x.pid));
      });
    });
    const anon = named.has(null);
    return logged.filter((pid) => full || anon || named.has(num(pid)));
  }

  // The engine's per-iteration medians win when shipped (ranked over every
  // shard); otherwise they are computed here and labelled `computed`.
  function ringIterations(K, pt) {
    const rg = ringOf(pt);
    const sr = smemRingOf(pt);
    if (!rg && !sr) return null;
    const own = perPointRow(K, pt.id);
    // A smem ring keeps a firing's place when it has no number (a saturated packed wait),
    // as a click on bar i selects kept firing i: a null is a gap. A register ring's are dense.
    const declared = own && Array.isArray(own.iterations_last_ring)
      ? own.iterations_last_ring.map(num).filter((v) => sr || v != null) : null;
    const valuesOf = (buckets, size) => (declared && declared.length ? { source: "artifact", values: declared }
      : { source: "computed", values: sr
          ? Array.from({ length: size }, (_, t) => (buckets[t] && buckets[t].length
            ? median(buckets[t]) : null))
          : buckets.filter((b) => b && b.length).map((b) => median(b)) });
    if (sr) {
      // There is no common firing index across the missing middle.
      if (warpsOf(K).some(w => w.ring && w.ring.prefix_slots && w.ring.wrapped)) return null;
      const per = warpsOf(K).map((w) => smemSamples(w, pt));
      const counts = per.map((ss) => ss.length);
      // A warp with fewer kept samples fills the newest end (smem_ring_stats). These
      // are retained-sample positions, not iteration ids.
      const depth = counts.length ? Math.max.apply(null, counts) : 0;
      const buckets = [];
      let wrapped = false, layout = "single";
      warpsOf(K).forEach((w, i) => {
        if (w && w.ring && w.ring.wrapped) wrapped = true;
        const off = depth - per[i].length;
        per[i].forEach((x, t) => {
          if (num(x.pre) != null) layout = "pre-post";
          const v = num(x.wait) != null ? num(x.wait) : num(x.stamp);
          if (v == null) return;
          if (!buckets[off + t]) buckets[off + t] = [];
          buckets[off + t].push(v);
        });
      });
      const kept = own && own.firings ? num(own.firings.kept) : null;
      // `size`: the most any warp kept of this point; `slots`: the ring's batch
      // capacity, shared by every ring point of the warp.
      return { size: depth, layout, smem: true,
               slots: own && num(own.ring_entries) != null ? num(own.ring_entries) : null,
               firings: kept != null ? kept : (counts.length ? median(counts) : null),
               wrapped, ...valuesOf(buckets, depth) };
    }
    const counts = [], buckets = [], konst = num(pt.wait_const) || 0;
    warpsOf(K).forEach((w) => {
      const { n, ks } = ringSlots(w, rg);
      counts.push(n);            // a warp that never looped counts as 0
      ks.forEach((k, t) => {
        const v = ringValue(w, rg, k, pt, konst);
        if (v != null) (buckets[t] = buckets[t] || []).push(v);
      });
    });
    const own_f = own && own.firings ? num(own.firings.med) : null;
    return { size: rg.size, layout: rg.layout,
             firings: own_f != null ? own_f : median(counts),
             wrapped: !!counts.filter((c) => c > rg.size).length, ...valuesOf(buckets) };
  }

  function firstSlots(pt) {
    const st = pt && pt.stats;
    const f = st && Array.isArray(st.first)
      ? st.first.map(num).filter((v) => v != null) : null;
    if (!f || !f.length) return null;
    return f.length >= 2 ? { pre: f[0], post: f[f.length - 1] }
                         : { pre: null, post: f[0] };
  }

  function hasFirst(K) {
    return pointsOf(K).some((p) => firstSlots(p) != null);
  }

  // Rule 4 on one warp: the firing counter, and the ring slot of each held firing, oldest first.
  function ringSlots(warp, rg) {
    const n = num(((warp && warp.clocks) || [])[rg.count]) || 0, held = Math.min(n, rg.size);
    return { n, ks: Array.from({ length: held }, (_, t) => (n - held + t) % rg.size) };
  }
  // A held firing's wait (a pre-post ring, wait_const taken out) or stamp, or null.
  function ringValue(warp, rg, k, pt, konst) {
    if (rg.per !== 2) return clockAt(warp, rg.start + k, pt);
    const a = clockAt(warp, rg.start + 2 * k, pt), b = clockAt(warp, rg.start + 2 * k + 1, pt);
    return a == null || b == null ? null : Math.max(0, b - a - konst);
  }
  // The ring entries one warp holds, oldest first: t = held position, k = ring
  // slot, iteration = absolute firing index, n = firing count, pl = its words.
  function ringEntries(warp, pt) {
    const rg = ringOf(pt);
    const sr = smemRingOf(pt);
    if (!rg && !sr && logOf(pt)) {
      // An overflowed log lost firings and cannot say whose, so the firing index is
      // unknown, as for a wrapped ring. The total only when no firing can be missing:
      // a cap log's numbered prefix is not every firing.
      const lg = warp && warp.log;
      const fs = logFirings(warp, pt);
      const its = logIters(warp, pt, fs);
      const gap = logWhy(warp, pt);
      const n = gap == null && its.every((v) => v != null) ? fs.length : null;
      const first = logScan(warp).first, pid = num(pt.id);
      const cutOf = (key) => (first.has(key) ? first.get(key) : null);
      const why = (seq, it) => {
        if (it != null) return n != null ? null : gap || "noseq";
        if (gap === "ring" || gap === "overflow") return gap;
        if (seq == null) return "noseq";
        const a = cutOf(pid), b = cutOf(null);
        if (a != null && seq >= a && (b == null || a <= b)) return "named";
        if (b != null && seq >= b) return "anon";
        return gap || "noseq";
      };
      return fs.map(([seq, c0, c1, wait], t) => ({
        t, k: null, iteration: its[t], n, why: why(seq, its[t]),
        held: fs.length, wrapped: !!(lg && lg.full), pl: null, log: { seq, c0, c1, wait } }));
    }
    if (!rg && !sr) return [];
    if (sr) {
      // the warp's kept samples of this point, oldest first.  The
      // ring did not wrap: sample t IS firing t.  It wrapped: only the
      // batch counter is absolute (`batch`), the firing index is lost.
      const R = warp && warp.ring;
      const ss = smemSamples(warp, pt);
      const wrapped = !!(R && R.wrapped);
      return ss.map((x, t) => ({
        t, k: null, iteration: wrapped ? null : t, n: wrapped ? null : ss.length,
        held: ss.length, wrapped, segment: x.segment || null,
        dropped: R && R.dropped_range,
        // A full early ring whose count stopped (count_full) knows neither the batch count nor
        // the last slot's batch number: that slot holds the latest batch.
        batch: { seq: num(x.seq), n: R && !R.count_full ? num(R.batches) : null,
                 latest: !!(R && R.count_full && x.segment === "recent") },
        pl: null,
        vals: { pre: num(x.pre), post: num(x.post), stamp: num(x.stamp),
                wait: num(x.wait),
                prod: num(x.prod), total: num(x.total), hidden: num(x.hidden) } }));
    }
    const { n, ks } = ringSlots(warp, rg);
    return ks.map((k, t) => ({ t, k, iteration: n - ks.length + t, n, held: ks.length, wrapped: n > rg.size,
                               pl: rg.per === 2 ? { pre: rg.start + 2 * k, post: rg.start + 2 * k + 1 }
                                 : { pre: null, post: rg.start + k } }));
  }

  function ringHeld(K) { return memoOn("ringHeld", K, () => ringHeldOf(K)); }
  function ringHeldOf(K) {
    const pts = pointsOf(K).filter((p) => ringOf(p) || smemRingOf(p) || logOf(p));
    const out = { held: 0, wrapped: false, points: pts.length, firings: 0 };
    if (!pts.length) return out;
    warpsOf(K).forEach((w) => pts.forEach((p) => {
      const rg = ringOf(p);
      if (!rg && !smemRingOf(p)) {
        const n = logFirings(w, p).length;
        out.held = Math.max(out.held, n);
        out.firings = Math.max(out.firings, n);
        if (w && w.log && w.log.full) out.wrapped = true;
        else if (n && logWhy(w, p)) out.unnumbered = true;
        out.logged = true;
        return;
      }
      if (!rg) {
        const ss = smemSamples(w, p);
        out.held = Math.max(out.held, ss.length);
        out.firings = Math.max(out.firings, ss.length);
        if (w && w.ring && w.ring.wrapped) out.wrapped = true;
        return;
      }
      const { n, ks } = ringSlots(w, rg);
      out.held = Math.max(out.held, ks.length);
      out.firings = Math.max(out.firings, n);
      if (n > rg.size) out.wrapped = true;
    }));
    return out;
  }

  function ringRetention(K) {
    const all = warpsOf(K).map(w => w.ring).filter(r => r);
    // a full early ring's count stopped: it may have run exactly its slots, or dropped many
    if (all.some(r => r.count_full)) return "some batches may be omitted, how many unknown";
    const rings = all.filter(r => r.prefix_slots);
    if (!rings.length) return "";
    let lo = Infinity, hi = 0;
    rings.forEach(r => {
      const n = num(r.dropped_batches) || 0;
      lo = Math.min(lo, n); hi = Math.max(hi, n);
    });
    return hi ? "~" + (lo === hi ? hi : lo + "–" + hi)
      + " middle batches omitted" : "all batches retained";
  }

  // Choices for the iteration control; [] (hidden, view "last") when only last
  // firings are kept. A ring grows it into a scrubber: every held firing, and "all".
  function iterOptions(K) { return memoOn("iterOptions", K, () => iterOptionsOf(K)); }
  function iterOptionsOf(K) {
    const f = hasFirst(K), r = ringHeld(K);
    const shared = pointsOf(K).some(smemRingOf);
    if (!f && !r.held) return [];
    const firstLbl = !f && r.wrapped ? "oldest kept" : "first";
    const out = [{ value: "both", label: firstLbl + " + last" },
                 { value: "first", label: firstLbl },
                 { value: "last", label: "last" }];
    if (r.held) {
      out.push({ value: "all", label: "all firings (" + r.held + " kept)" });
      for (let t = 0; t < r.held; t++)
        out.push({ value: "k:" + t,
                   label: r.wrapped ? "kept firing " + (t + 1) + " of " + r.held
                     : r.unnumbered ? "kept firing " + (t + 1)
                     : (shared || r.logged ? "firing " : "iteration ") + (t + 1) });
    }
    return out;
  }

  function iterDefault(K) {
    if (ringHeld(K).held) return "all";
    return iterOptions(K).length ? "both" : "last";
  }

  const ITER_MODES = ["both", "first", "last", "all"];
  function iterSel(sel) {
    const s = String(sel == null ? "last" : sel);
    if (ITER_MODES.indexOf(s) >= 0) return { mode: s, k: null };
    const m = /^k:(\d+)$/.exec(s);
    if (m) return { mode: "k", k: +m[1] };
    return { mode: "last", k: null };
  }

  // Rule 5's one filter. A point that fires once always shows. A loop point:
  //   last   its home stamp
  //   first  first-iteration words or the oldest ring entry (neither: not drawn)
  //   both   last + first (the oldest entry only when it is not the home firing)
  //   all    every held ring entry (the home duplicates the newest; skipped)
  //   k:t    held ring entry t. Without a ring a loop point shows its first on
  //          tick 0 (when no ring wrapped) and its last on the newest tick.
  // With no ring in the capture, k:0 reads as first and any other tick as last.
  function iterShows(mk, sel) {
    const s = iterSel(sel);
    const it = (mk && mk.it) || "";
    if (it === "") return true;
    const held = num(mk.held) || 0;
    const isRing = it.charAt(0) === "r";
    const t = isRing ? +it.slice(2) : null;
    switch (s.mode) {
      case "last": return it === "last";
      case "first":
        return it === "first" || (isRing && t === 0);
      case "both":
        if (it === "last" || it === "first") return true;
        return isRing && t === 0 && held > 1;
      case "all":
        if (isRing || it === "first") return true;
        return it === "last" && !(mk.hasRing && held > 0);
      case "k":
        if (isRing) return t === s.k;
        if (mk.hasRing) return false;
        if (it === "first") return s.k === 0 && !mk.rWrapped;
        // With rings, a warp that kept no entry has no tick it can call its last.
        if (mk.rAny) return it === "last" && num(mk.rHeld) > 0 && s.k === mk.rHeld - 1;
        return it === "last" && !(mk.hasFirst && s.k === 0);
      default: return it === "last";
    }
  }

  function iterText(mk) {
    if (!mk || !mk.it) return "";
    if (mk.it === "last") return "last firing";
    if (mk.it === "first") return "first full iteration";
    const r = mk.ring;
    if (!r) return "";
    if (r.log) {
      const pos = "kept firing " + (r.t + 1) + " of " + r.held;
      if (r.iteration != null && r.n != null) return "firing " + (r.iteration + 1) + " of " + r.n;
      const why = logWhyText(r.why, mk.pt);
      if (r.iteration != null)
        return "firing " + (r.iteration + 1) + " (" + pos + "; the total is unknown: " + why + ")";
      return pos + " (its number is unknown: " + why + ")";
    }
    if (r.batch && (r.batch.seq != null || r.batch.latest)) {
      // the batch counter counts every ring point's batches, so it
      // is a position in the warp's stream, not this point's iteration
      const b = r.batch.latest ? "the latest batch"
        : "batch " + (r.batch.seq + 1) + (r.batch.n != null ? " of " + r.batch.n : "");
      if (r.segment && r.wrapped) {
        const gap = r.dropped && r.dropped[1] > r.dropped[0]
          ? "; batches " + (r.dropped[0] + 1) + "–" + r.dropped[1] + " omitted" : "";
        return r.segment + " · " + b + gap;
      }
      return r.wrapped
        ? "kept firing " + (r.t + 1) + " of " + r.held + " (" + b
          + "; the ring wrapped, so earlier firings are gone)"
        : "firing " + (r.iteration + 1) + " of " + r.n + " (" + b + ")";
    }
    const abs = "iteration " + (r.iteration + 1) + " of " + r.n;
    return r.wrapped
      ? "kept firing " + (r.t + 1) + " of " + r.held + " (" + abs
        + "; the ring keeps the last " + r.held + ")"
      : abs;
  }

  function markOf(warp, pt, pl, cls, it, ring) {
    const base = { pid: pt.id, pt, cls, it: it || "", band: !!(pl && pl.pre != null) };
    if (ring) base.ring = ring;
    if (ring && ring.log) {
      const { c0, c1, wait } = ring.log;
      const w = wait == null ? null
        : { pre: c0, post: c1, span: c1 - c0, wait, konst: num(pt && pt.wait_const),
            raw: false, wrapped: false, total: null, hidden: null };
      return Object.assign(base, { fired: true, band: c1 !== c0, c0, c1,
                                   wait: w ? w.wait : null, w });
    }
    if (ring && ring.vals) {
      // A smem ring sample comes decoded, clocks and all; never from clocks[].
      const v = ring.vals;
      const post = v.post != null ? v.post : v.stamp;
      base.band = v.pre != null;
      if (post == null) return Object.assign(base, { fired: false });
      if (v.pre == null)
        return Object.assign(base, { fired: true, band: false, c0: post, c1: post,
                                     wait: null, w: null });
      const k = num(pt && pt.wait_const);
      const span = post - v.pre;
      const w = { pre: v.pre, post, span,
                  wait: v.wait != null ? v.wait : Math.max(0, span - (k || 0)),
                  konst: k, raw: v.wait == null && k == null,
                  // A decoded wait (the engine unwrapped it) is never clamped.
                  wrapped: v.wait == null && span < 0,
                  total: v.total != null ? v.total : null,
                  hidden: v.hidden != null ? v.hidden : null };
      return Object.assign(base, { fired: true, band: true,
                                   c0: Math.min(v.pre, post), c1: Math.max(v.pre, post),
                                   wait: w.wait, w });
    }
    if (!pl) return Object.assign(base, { fired: false });
    const fired = firedAt(warp, pl.post, pt)
      && (pl.pre == null || firedAt(warp, pl.pre, pt));
    if (!fired) return Object.assign(base, { fired: false });
    const w = waitOf(warp, pl, pt);
    const c0 = w ? Math.min(w.pre, w.post) : num((warp.clocks || [])[pl.post]);
    if (c0 == null) return Object.assign(base, { fired: false });
    const c1 = w ? Math.max(w.pre, w.post) : c0;
    return Object.assign(base, { fired: true, band: !!w, c0, c1,
                                 wait: w ? w.wait : null, w });
  }

  function exitBlockOf(w) {
    const b = w && w.exit_block;
    if (!b || typeof b !== "object") return null;
    const c0 = num(b.start), c1 = num(b.end);
    if (c0 == null || c1 == null || c1 < c0) return null;
    return { c0, c1, cy: c1 - c0 };
  }

  // Loop boxes (loops: last). doc.loops[] names, per loop that holds a captured point, two
  // clocks[] columns: `start`, the clock just before the warp's last entry into the loop (on
  // the same entry-relative base as every stamp), and `count`, the iterations that entry ran
  // (a raw count). A point inside the loop keeps its last firing, so the stretch from `start`
  // to the earliest stamp of a point in `every` (one that runs once in every iteration, so its
  // last firing is the last iteration's) holds the N-1 iterations before the last. A
  // conditional point never ends it: its last firing can be an earlier iteration's. A loop with a
  // third column, `last`, read the clock as its last pass began (the pass store), and its box
  // ends there. A document without `start`, or a record without `every` (a capture from before
  // either), has no box.
  function loopsOf(K) {
    return (K && Array.isArray(K.loops) ? K.loops : []).filter((lp) => lp && typeof lp === "object"
      && Number.isInteger(lp.start) && Number.isInteger(lp.count) && Array.isArray(lp.points)
      && (Number.isInteger(lp.last) || (Array.isArray(lp.every) && lp.every.length > 0)));
  }
  // The cycles per iteration a loop's own store adds, at least (its issue cycles): `cost`, where it
  // is above the counter's two (a loop that stores its words in every pass). Else 0.
  const loopStoreCy = (lp) => (num(lp.cost) > 2 ? num(lp.cost) : 0);
  // One warp's boxes from its home marks (the last firings), [{loop, c0, c1, cy, n, iters,
  // pids, header_row, header_pc}]; `pids` are the points whose kept stamps are the warp's last
  // iteration: those of `every` and the loop's others stamped at or after the box's end. None
  // where the warp never entered the loop, ran it once (no earlier iteration to show), or kept
  // no stamp of `every` at or after the start.
  function loopBoxesOf(K, warp, marks) {
    const out = [];
    loopsOf(K).forEach((lp, i) => {
      const S0 = clockAt(warp, lp.start, null);
      const N = clockAt(warp, lp.count, null);
      if (S0 == null || N == null || N < 2) return;
      const pids = new Set(lp.points.map(Number)), every = new Set((lp.every || []).map(Number));
      const kept = (marks || []).filter((mk) => mk.fired && pids.has(mk.pid) && !mk.ring && mk.it !== "first")
        .map((mk) => ({ pid: mk.pid, cs: [mk.c0, mk.c1].filter((c) => num(c) != null) }))
        .filter((m) => m.cs.length);
      let end = Number.isInteger(lp.last) ? clockAt(warp, lp.last, null) : null;
      kept.forEach((m) => {
        if (every.has(m.pid)) m.cs.forEach((c) => { if (c >= S0 && (end == null || c < end)) end = c; });
      });
      if (end == null || end < S0) return;
      const last = new Set(kept.filter((m) => every.has(m.pid) ? m.cs.some((c) => c >= S0)
        : Math.min(...m.cs) >= end).map((m) => m.pid));
      out.push({ loop: i, c0: S0, c1: end, cy: end - S0, n: N, iters: N - 1, store: loopStoreCy(lp),
                 atPass: Number.isInteger(lp.last),
                 pids: lp.points.map(Number).filter((p) => last.has(p)),
                 header_row: num(lp.header_row), header_pc: lp.header_pc == null ? null : String(lp.header_pc) });
    });
    return out;
  }
  // The box's words, widest first, so a narrow box keeps the widest that fits: "first 15 of 16
  // iterations · 12.3k cy · 6.40 µs" (the time only when the capture carries its clock rate, `ghz`,
  // clockGhz), "15 of 16 iterations · 12.3k cy", then "15 of 16 iterations". The cycles lead under
  // every origin, as the axis does (cycles, or "cy @ X GHz").
  function loopBoxLabels(b, ghz) {
    const n = fmtCy(b.iters) + " of " + fmtCy(b.n) + " iterations", cy = fmtCy(b.cy) + " cy";
    return ["first " + n + " · " + cy + (num(ghz) > 0 ? " · " + fmtNs(b.cy / ghz) : ""), n + " · " + cy, n];
  }
  // The loop clock's registers and refusals, for the register note and the card: `clocks`, one
  // {at, start, count} per clocked loop (a loop's `registers` are [count, start], loopmodes.py
  // _LoopClock.names), `regs`, every clock register in natural order (the plan's
  // registers.loop_clocks when no loop names its own), and `off`, the loop_clock_off sentences ("loop
  // at #N records no start clock or iteration count: <why>"), coded or, in a capture from before the
  // coding, plain.
  const OFF_RE = /records no start clock or iteration count/;
  function loopClocksOf(K) {
    const clocks = (K && Array.isArray(K.loops) ? K.loops : [])
      .filter((lp) => lp && Number.isInteger(lp.start) && Array.isArray(lp.registers) && lp.registers.length === 2)
      .map((lp) => ({ at: lp.header_row != null ? rowRef(lp.header_row) : String(lp.header_pc || "?"),
                      count: String(lp.registers[0]), start: String(lp.registers[1]) }));
    const plan = K && K.instrumentation_plan && K.instrumentation_plan.registers;
    const named = clocks.flatMap((c) => [c.start, c.count]);
    const regs = [...new Set(named.length ? named : plan && Array.isArray(plan.loop_clocks)
      ? plan.loop_clocks.map(String) : [])];
    const key = (r) => [r.startsWith("UR") ? 0 : 1, Number(r.replace(/^U?R/, "")) || 0];
    regs.sort((a, b) => key(a)[0] - key(b)[0] || key(a)[1] - key(b)[1]);
    const coded = K && Array.isArray(K.warnings_coded) ? K.warnings_coded : null;
    const off = (coded ? coded.filter((w) => w && w.code === "loop_clock_off").map((w) => String(w.text))
      : (K && Array.isArray(K.warnings) ? K.warnings : []).map(String)).filter((t) => OFF_RE.test(t));
    // One sentence a loop, since each shard says its own, and none for a loop that another shard clocks.
    const clocked = new Set(clocks.map((c) => c.at)), byLoop = new Map();
    for (const t of off) {
      const at = (OFF_LOOP_RE.exec(t) || [t, t])[1];
      if (!clocked.has(at) && !byLoop.has(at)) byLoop.set(at, t);
    }
    return { clocks, regs, off: [...byLoop.values()] };
  }
  // The clock's registers in words: "2 uniform registers hold the loop's start clock (UR78) and
  // iteration count (UR77)", per loop when there are two; "" without a clock.
  function loopClockRegsText(lc) {
    if (!lc || !lc.regs.length) return "";
    const ur = lc.regs.filter((r) => r.startsWith("UR")).length, r = lc.regs.length - ur;
    const many = (k, w) => k + " " + w + (k === 1 ? "" : "s");
    const n = [ur ? many(ur, "uniform register") : "", r ? many(r, "register") : ""].filter(Boolean)
      .join(" and ") + (lc.regs.length === 1 ? " holds " : " hold ");
    const one = (c) => "start clock (" + c.start + ") and iteration count (" + c.count + ")";
    if (lc.clocks.length === 1) return n + "the loop's " + one(lc.clocks[0]);
    if (lc.clocks.length === 2)
      return n + lc.clocks.map((c) => "the loop at " + c.at + "'s " + one(c)).join(", and ");
    return n + "the loop clocks' start clocks and iteration counts (" + lc.regs.join(", ") + ")";
  }
  // A refusal's cause as a clause: "the loop at kernel.cu:42 has no loop clock: <why>", from the
  // loop_clock_off sentence, which may name its shards first.
  const OFF_LOOP_RE = /^(?:shards? [\d, ]+: )?loop at (\S+) records no start clock or iteration count: (.*)$/;
  function loopClockOffText(sentence) {
    const m = OFF_LOOP_RE.exec(String(sentence));
    return m ? "the loop at " + m[1] + " has no loop clock: " + m[2] : String(sentence);
  }

  // The report's own median when it ships one (overhead.exit_block_cost), else
  // the median over the warps that carry both stamps, labelled so.
  function exitBlockCost(K) {
    const xb = K && K.overhead && K.overhead.exit_block_cost;
    const rep = xb && typeof xb === "object" ? num(xb.med) : null;
    if (rep != null) return { med: rep, source: "artifact", n: num(xb.n) };
    const cys = warpsOf(K).map(exitBlockOf).filter(Boolean).map((b) => b.cy);
    if (!cys.length) return null;
    return { med: median(cys), source: "computed", n: cys.length };
  }

  // Rule 7: a row's place on a shared axis is its entry time against the base's origin.
  const TIME_BASES = ["warp", "absolute", "cta", "sm"];
  // The control reads "origin", so each choice names the instant a row's 0 is.
  const TIME_BASE_NAMES = { warp: "own entry", absolute: "run start",
                            cta: "CTA start", sm: "SM start" };
  const TIME_BASE_TEXT = {
    warp: "0 = this warp's entry",
    absolute: "0 = the first warp's entry (absolute, one axis for every SM)",
    cta: "0 = the first warp of the row's CTA",
    sm: "0 = the first warp of the row's SM" };
  const timeBaseOf = (v) => (TIME_BASES.indexOf(String(v)) >= 0 ? String(v) : "warp");
  // The SM clock rate the entry times were worked back at: clock_ghz.body (the
  // body rate the entry timer measured, else nominal), else the block rate `mean`.
  function clockGhz(K) {
    const c = K && K.summary && K.summary.clock_ghz;
    if (!c || typeof c !== "object") return null;
    const g = num(c.body) != null ? num(c.body) : num(c.mean);
    return g != null && g > 0 ? g : null;
  }
  function hasTimeBase(K) {
    return clockGhz(K) != null && warpsOf(K).some((w) => num(w.t0_ns) != null);
  }
  // Origins over the whole capture, never the filtered view.
  function timeOrigins(K) {
    const ghz = clockGhz(K);
    if (ghz == null) return null;
    // The earliest entry of the run, of each CTA and of each SM, in ns and (when stamped) in cycles.
    const blank = () => ({ abs: null, cta: new Map(), sm: new Map() });
    const ns = blank(), cy = blank();
    const add = (o, t, c, s) => {
      if (o.abs == null || t < o.abs) o.abs = t;
      if (c != null && (!o.cta.has(c) || t < o.cta.get(c))) o.cta.set(c, t);
      if (s != null && (!o.sm.has(s) || t < o.sm.get(s))) o.sm.set(s, t);
    };
    warpsOf(K).forEach((w) => {
      const t = num(w.t0_ns), tc = num(w.t0_cy);
      if (t == null) return;
      add(ns, t, num(w.cta), num(w.smid));
      if (tc != null) add(cy, tc, num(w.cta), num(w.smid));
    });
    return ns.abs == null ? null : { abs: ns.abs, cta: ns.cta, sm: ns.sm, ghz, cy };
  }
  // Cycles to add to a warp's entry-relative stamps under `base`, or null without a time.
  function shiftOf(K, w, base, org) {
    base = timeBaseOf(base);
    if (base === "warp") return 0;
    org = org || timeOrigins(K);
    const tc = num(w && w.t0_cy);
    if (org?.cy && tc != null) {
      const oc = base === "absolute" ? org.cy.abs
        : base === "cta" ? org.cy.cta.get(num(w.cta)) : org.cy.sm.get(num(w.smid));
      if (oc != null) return tc - oc;
    }
    const t = num(w && w.t0_ns);
    if (!org || t == null) return null;
    const o = base === "absolute" ? org.abs
      : base === "cta" ? org.cta.get(num(w.cta))
      : org.sm.get(num(w.smid));
    return o == null ? null : Math.round((t - o) * org.ghz);
  }
  function absCycles(K, w, cy, org) {
    const shift = shiftOf(K, w, "absolute", org);
    return shift == null || num(cy) == null ? null : Math.round(shift + cy);
  }
  function smFilter(value) {
    const text = String(value == null ? "" : value).trim();
    if (!text || text === "all") return {ranges: null, error: null};
    const ranges = [];
    for (const token of text.split(/[\s,]+/).filter(Boolean)) {
      const m = /^(\d+)(?:-(\d+))?$/.exec(token);
      const lo = m ? Number(m[1]) : NaN, hi = m ? Number(m[2] ?? m[1]) : NaN;
      if (!Number.isSafeInteger(lo) || !Number.isSafeInteger(hi) || hi < lo)
        return {ranges: [], error: "Use SM indices or ranges, such as 0-4 or 0,8,16."};
      ranges.push([lo, hi]);
    }
    return ranges.length ? {ranges, error: null} : {ranges: [], error: "Enter an SM index or range."};
  }
  const fmtNs = (v) => (num(v) == null ? "—"
    : Math.abs(v) >= 1e6 ? (v / 1e6).toFixed(3) + " ms"
    : Math.abs(v) >= 1e3 ? (v / 1e3).toFixed(2) + " µs"
    : Math.round(v) + " ns");
  // ktime/timebase.py RATE_MIN_NS over the 32 ns tick: one warp's block must span
  // 7 ticks before its ratio enters, so one tick's rounding stays under 15 %.
  const RATE_MIN_TICKS = 7;
  // The exit block's rate is not measurable when the engine fell back to pooling
  // every warp and those warps' timer words span fewer ticks in all than the
  // floor asks of one warp (105 cycles over one 32 ns tick read 3.281 GHz).
  function blockTooShort(K, c) {
    const tick = num(c && c.tick_ns), n = num(c && c.n), all = num(c && c.warps);
    if (!tick || tick <= 0 || n == null || n < 1 || all == null || n < all) return null;
    const first = num(c.nominal) || num(c.mean);
    if (!first) return null;
    const minClk = RATE_MIN_TICKS * tick * first;
    let ns = 0, seen = 0, reached = false;
    warpsOf(K).forEach((w) => {
      const b = w && w.exit_block;
      const s = b ? num(b.start_ns) : null, e = b ? num(b.end_ns) : null;
      if (s == null || e == null || e < s) return;
      ns += e - s; seen++;
      const c0 = num(b.start), c1 = num(b.end);
      if (c0 != null && c1 != null && c1 - c0 >= minClk) reached = true;   // the engine's own entry rule
    });
    if (reached || seen !== n) return null;
    const ticks = Math.round(ns / tick);
    return ticks < RATE_MIN_TICKS ? { ticks, n: seen, tick } : null;
  }
  function clockText(K) {
    const c = K && K.summary && K.summary.clock_ghz;
    const g = clockGhz(K);
    if (!c || g == null) return null;
    // Measured rates (entry and exit fits, block starts, the run's timer) show bare; a nominal or
    // unmeasurable rate keeps one word, because cross-SM positions then rest on it.
    if (["within_sm_entry_exit_fit", "within_sm_exit_fit", "exit_pairs", "body_entry_exit_fit"].includes(c.method))
      return g.toFixed(3) + " GHz";
    if (c.method === "nominal_fallback") return g.toFixed(3) + " GHz (nominal)";
    const nom = num(c.nominal) != null && num(c.body) === num(c.nominal);
    if (nom) return g.toFixed(3) + " GHz (nominal)";
    return g.toFixed(3) + " GHz" + (blockTooShort(K, c) ? " (rough)" : "");
  }
  // Server sentences cite design records ("(D14.1)", "[A:E0556]") for agents; the UI drops them and keeps
  // the claim around them: "E0528: still 16x ..." reads "Still 16x ...".
  // An HMMA accumulator register ("D0 / D1", "D0 (R16)") is not a record id, so it stays.
  const REC = "(?:D(?![0-3]\\b\\s*(?:\\/\\s*D[0-3]\\b|\\(R\\d))\\d+(?:\\.\\d+)*|KI-\\d+|E\\d{4}|S\\d+)";
  const RECS = REC + "(?:\\s*(?:,|;|/|and|or)\\s*" + REC + ")*";
  const REC_SEE = new RegExp("\\s*\\(see\\s+" + RECS + "\\)|[,;]?\\s*\\bsee\\s+" + RECS + "\\b", "g");
  // a repo doc and its ids: the whole bracket when that is all it holds, else just the citation
  const DOC = "(?:repo:\\s*)?docs/[\\w/.-]+\\.md\\s+" + RECS;
  const DOC_ALONE = new RegExp("\\s*\\(" + DOC + "\\)", "g"), DOC_LEAD = new RegExp("\\(" + DOC + "[,;]\\s*", "g");
  const DOC_TAIL = new RegExp("[,;]\\s*" + DOC + "(?=\\))", "g"), DOC_BARE = new RegExp("\\s*" + DOC + "\\b", "g");
  const REC_ALONE = new RegExp("\\s*\\(" + RECS + "(?:,?\\s+(?:THE\\s+)?[A-Z][A-Z ]*[A-Z])?\\)", "g");
  const REC_LEAD = new RegExp("\\(" + RECS + ":\\s*", "g"), REC_TAIL = new RegExp("[,;:]\\s*" + RECS + "\\)", "g");
  const REC_HEAD = new RegExp("(^|[.;]\\s+)" + RECS + ":\\s*(?:([a-z]+)\\b)?", "g");
  // "(D8; counted as perturbation)", "(D5, four rows each)" and "(D7 growth frees registers)" keep their words
  // without the id
  const REC_WORDS = new RegExp("\\(" + RECS + "(?:[;,]\\s*|\\s+(?=[a-z]))", "g");
  function plainNote(s) {
    return String(s == null ? "" : s).replace(/\s*\[A:E\d+\]/g, "")
      .replace(/\s*\(sass-isa KNOWN_DEFECTS D\d+\)/g, "")
      .replace(/ \(an install older than KI-\d+'s fix\)/g, " (an older install)")
      .replace(/,?\s*found while hunting KI-\d+/g, "")
      .replace(DOC_ALONE, "").replace(DOC_LEAD, "(").replace(DOC_TAIL, "").replace(DOC_BARE, "").replace(REC_SEE, "")
      .replace(REC_ALONE, "").replace(REC_LEAD, "(").replace(REC_TAIL, ")")
      // a sentence that started with the id starts with a capital; a code word after it stays as written
      .replace(REC_HEAD, (m, pre, w) => pre + (w ? (/^$|\.\s+$/.test(pre) ? w[0].toUpperCase() + w.slice(1) : w) : ""))
      .replace(REC_WORDS, "(").replace(/\s+—\s+D\d+(?:\.\d+)*, THE [A-Z ]*[A-Z]\b/g, "")
      .replace(/\bD9 (keeps|closes)\b/g, "the Warp timeline $1");
  }

  // The engine keys the row by `id` (an older document by `point`).
  function perPointRow(K, pid) {
    const rows = (K && K.summary && Array.isArray(K.summary.per_point))
      ? K.summary.per_point : [];
    const r = rows.find((x) => x && (x.id != null ? x.id : x.point) === pid);
    return r || null;
  }

  // What a loop point's number is, or null outside a loop. `mode`
  // is points[].loop_mode; n, first, last, mean, worst are medians over warps. A
  // `last` point keeps no count, so every number is null; a `stats-count` point
  // kept no first slot; an `immediate` point's count comes from firings.med.
  function loopOf(pt, row) {
    if (!pt) return null;
    const mode = pt.loop_mode || pt.loop || (row && row.loop_mode)
      || (pt.ring ? "immediate" : null);
    if (!mode) return null;
    const it = (row && row.iterations) || null;
    let n = it ? num(it.n) : null;
    if (n == null && row && row.firings) n = num(row.firings.med);
    const first = it && it.first ? num(it.first.med) : null;
    const last = it && it.last ? num(it.last.med)
      : (row && row.wait_cycles && it ? num(row.wait_cycles.med) : null);
    return { mode: String(mode), n: n, first: first, last: last,
             mean: it ? num(it.mean_wait) : null,
             worst: it ? num(it.max_wait) : null };
  }

  function waitScope(pt, row) {
    const lp = loopOf(pt, row);
    return (row && row.wait_scope)
      || (lp ? lp.mode === "immediate" || lp.mode === "ring" || lp.mode === "early"
                 ? "retained_firings" : "last_firing" : null);
  }

  // A bracket reads before and after the waiting row, so its wait includes
  // the row's own issue stall; a wait-move reads twice above the row unless
  // chained, when the previous point's stamp is the pre.
  function shapeText(pt) {
    if (isSpan(pt))
      return "measured: from the " + (isBracket(pt) ? "bracket" : "block")
        + "'s first row to the slot after its "
        + "last row, the timers' own cycles inside taken out — the "
        + (isBracket(pt) ? "bracket" : "block") + "'s "
        + "cycles, waits included";
    if (isMark(pt))
      return "measured: one clock read before this row — when each warp "
        + "got here, after its own entry";
    if (!pt || WAIT_KINDS.indexOf(pt.kind) < 0) return "";
    if (pt.shape === "bracket")
      return "measured: arrival to clear, including this row's own issue "
        + "stall (a full LSU queue, a replay) — one read above the row, "
        + "one below";
    if (pt.shape === "waitmove")
      return /D4\.5 chain/.test(pt.note || "")
        ? "measured: one read above the row (the previous point's stamp "
          + "is the pre); the wait moved onto it"
        : "measured: two reads above the row (pre + clear), the wait "
          + "moved onto the clear";
    return "";
  }

  // Every spelling is pinned here.
  function loopText(lp) {
    if (!lp) return "";
    const count = lp.n == null ? "an unknown number of" : fmtCy(lp.n);
    if (lp.mode === "last") return "loop: last iteration only (mode last)";
    if (lp.mode === "stats-count")
      return "loop: " + count + " iterations counted, wait = last iteration";
    const bits = ["loop: " + count + " iterations"];
    if (lp.first != null || lp.mean != null || lp.worst != null)
      bits.push("medians across warps");
    if (lp.first != null) bits.push("first " + fmtCy(lp.first) + " cy");
    if (lp.first != null && lp.last != null) bits.push("last " + fmtCy(lp.last) + " cy");
    if (lp.mean != null) bits.push("mean " + fmtCy(lp.mean) + " cy");
    if (lp.worst != null) bits.push("max " + fmtCy(lp.worst) + " cy");
    bits.push("mode " + lp.mode);
    return bits.join(" · ");
  }

  // Empty when the point kept no count: an empty suffix beats a made-up one.
  function loopShort(lp) {
    if (!lp || lp.n == null) return "";
    return "×" + fmtCy(lp.n) + " it"
      + (lp.first != null ? " · first " + fmtCy(lp.first) : "")
      + (lp.first != null && lp.last != null ? " · last " + fmtCy(lp.last) : "")
      + (lp.mean != null ? " · mean " + fmtCy(lp.mean) : "");
  }

  function warpsOf(K) {
    return (K && Array.isArray(K.warps) ? K.warps : []).filter((w) => w && typeof w === "object");
  }

  function warpGroup(w) {
    const g = w && w.group;
    return g === "early" || g === "late" || g === "both" ? g : null;
  }

  function hasGroups(K) {
    return warpsOf(K).some((w) => warpGroup(w) != null);
  }

  function groupsOf(K) {
    const s = K && K.summary && K.summary.selection;
    const w = s && s.warps;
    return w && (w.group_counts || w.early || w.late) ? w : null;
  }

  function pointsOf(K) {
    return (K && Array.isArray(K.points) ? K.points : []).filter((p) => p && p.id != null);
  }
  // Every other kind (entry, exit, region) is a marker and can never measure a wait.
  const WAIT_KINDS = ["sb_wait", "mbar_wait", "bar"];
  // Data rows are 0-based; the SASS pane's # column and the engine's words count from 1.
  function rowRef(row) { return "#" + (Number(row) + 1); }
  function rowsRef(a, b) {
    return Number(a) === Number(b) ? rowRef(a) : rowRef(a) + "–" + rowRef(b);
  }
  // One analysis per capture: on a 28k-warp capture every walk of the warps takes
  // seconds, and five surfaces each asked for domains(K). A loaded document is
  // never edited in place, so answers are kept per document; the key holds its
  // warp and point arrays, so replaced or grown arrays are analysed again.
  const MEMO = typeof WeakMap === "function"
    ? { domains: new WeakMap(), perPoint: new WeakMap(), medianTotal: new WeakMap(),
        ringHeld: new WeakMap(), iterOptions: new WeakMap(), loopBoxWhy: new WeakMap(),
        loopBoxStats: new WeakMap(), loopTable: new WeakMap(), pointSlots: new WeakMap() } : null;
  function memoOn(name, K, compute) {
    const cache = MEMO && MEMO[name];
    if (!cache || !K || typeof K !== "object") return compute();
    const w = K.warps, p = K.points;
    const wn = Array.isArray(w) ? w.length : -1, pn = Array.isArray(p) ? p.length : -1;
    const hit = cache.get(K);
    if (hit && hit.w === w && hit.wn === wn && hit.p === p && hit.pn === pn) return hit.v;
    const v = compute();
    cache.set(K, { w, wn, p, pn, v });
    return v;
  }
  function median(xs) {
    const a = xs.filter((v) => num(v) != null).sort((p, q) => p - q);
    if (!a.length) return null;
    const h = a.length >> 1;
    return a.length % 2 ? a[h] : (a[h - 1] + a[h]) / 2;
  }
  function slotOf(w) {
    return num(w && (w.warp != null ? w.warp : w.slot));
  }
  // A hung warp's span is ~11 billion cycles: "11.23G", not "11233.11M".
  const fmtCy = (v) => (num(v) == null ? "—"
    : Math.abs(v) >= 1e9 ? (v / 1e9).toFixed(2) + "G"
    : Math.abs(v) >= 1e6 ? (v / 1e6).toFixed(2) + "M"
    : Math.abs(v) >= 1e4 ? (v / 1e3).toFixed(1) + "k"
    : String(Math.round(v)));
  // One decimal always: the headline is a number agents quote, and "1%" beside "0.7%" read wrong.
  const fmtPct = (v) => (num(v) == null ? "—" : (v * 100).toFixed(1) + "%");
  function pointLabel(pt) {
    if (!pt) return "?";
    if (isBlock(pt)) return blockName(pt);
    if (pt.kind === "bar" && pt.shape === "single"
        && String(pt.note || "").includes("post-only"))
      return "BAR post-only timestamp (no wait duration)";
    if (pt.label) return String(pt.label);
    const prod = (pt.producers || [])[0];
    const head = (prod && prod.text) ? String(prod.text).split(/\s+/)[0] : null;
    if (pt.kind === "sb_wait")
      return "wait SB" + (pt.wait_bits || []).join(",") + (head ? " ← " + head : "");
    if (pt.kind === "mbar_wait") return "mbarrier wait";
    if (pt.kind === "bar") return "barrier";
    if (pt.kind === "entry") return "entry";
    if (pt.kind === "exit") return "exit" + (pt.exit_id != null ? " " + pt.exit_id : "");
    return String(pt.kind || "point");
  }

  const model = { LAT_CLASSES, KINDS, KIND_CLASS, CLASS_LABEL, ROW_CHOICES, ROWS_DEFAULT, classVar,
    classLabel, classOf, pointClass, pointClasses, classTagsHtml, slotPlan, firedAt, waitOf, ringOf,
    ringIterations, smemRingOf, smemSamples, logOf, logIndex, logNamed, logFirings, logIters,
    logMayHaveFired, logUnread, logWhy, logWhyText, firstSlots, hasFirst, ringEntries, ringHeld,
    ringRetention, iterOptions, iterDefault, iterSel, iterShows, iterText, markOf, ITER_MODES, exitBlockOf,
    exitBlockCost, loopsOf, loopBoxesOf, loopBoxLabels, loopClocksOf,
    loopClockRegsText, loopClockOffText, TIME_BASES, TIME_BASE_NAMES, TIME_BASE_TEXT, timeBaseOf, clockGhz, hasTimeBase,
    timeOrigins, shiftOf, absCycles, smFilter, fmtNs, clockText, plainNote, blockTooShort, RATE_MIN_TICKS,
    perPointRow, loopOf, loopText, loopShort, waitScope, warpsOf, pointsOf, warpGroup, hasGroups, groupsOf,
    median, slotOf, fmtCy, fmtPct, pointLabel, WAIT_KINDS, rowRef, rowsRef, BLOCK_KIND, isBlock, blockName,
    BRACKET_KIND, MARK_KIND, SPAN_KINDS, isSpan, isBracket, isMark, paintLayer, paintOrder, pointMarks };
  // Helpers ktlayout.js and ktsummary.js read, kept off the Ktimeline surface.
  for (const [k, value] of Object.entries({ num, memoOn, classOk, clockAt, shapeText, ringSlots, ringValue,
    loopStoreCy }))
    Object.defineProperty(model, k, { value });
  return model;
})();
// ==== KTMODEL-END =========================================================
