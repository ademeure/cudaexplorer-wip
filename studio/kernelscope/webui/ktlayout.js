"use strict";
// The Warp timeline model's layout half: warp marks, SM domains, activity
// profiles, the painted model with its gap folds, and the cycle -> px axis.
// ==== KTMODEL-BEGIN =======================================================
Object.assign(KtModel, (function () {
  const { ROWS_DEFAULT, ROW_CHOICES, WAIT_KINDS, absCycles, exitBlockOf, loopBoxesOf, loopsOf,
    loopClocksOf, loopClockOffText, loopStoreCy, clockAt, rowRef, median,
    firstSlots, fmtCy, hasTimeBase, isBlock, isBracket, isMark, isSpan, iterSel, iterShows,
    logFirings, logOf, markOf, memoOn, num, pointClass, pointClasses, pointMarks, pointsOf,
    ringEntries, ringOf, rowsRef, shiftOf, slotOf, slotPlan, smFilter, smemRingOf,
    smemSamples, timeBaseOf, timeOrigins, warpGroup, warpsOf } = KtModel;

  // A firing's ticks: one per mark it carries, a mark point's own or the marks a point hosts.
  const ticksOf = (mk) => pointMarks(mk.pt).map((name) => ({ name, pid: mk.pid, host: !isMark(mk.pt),
    c0: mk.c0, fired: !!mk.fired, it: mk.it || "" }));
  // The ticks a row draws: those of every firing the iteration view keeps (r.marks), so a mark that fired three
  // times draws three. `r.ticks` holds the home firing's, which the flags and the summaries read.
  const shownTicks = (r) => (r.marks || []).flatMap(ticksOf);

  // One warp's marks relative to its SM's origin; unfired marks carry no cycle.
  // Every kept firing gets a mark (rule 5), but the life, wait total and fired
  // count come from the home marks only, so no point counts twice.
  function warpMarks(warp, points, plan) {
    const marks = [], ticks = [];
    let lo = null, hi = null, waitTotal = 0, firedN = 0;
    let rHeld = 0, rWrapped = false, rAny = false;
    points.forEach((pt) => {
      const rg = ringOf(pt);
      if (!rg && smemRingOf(pt)) {
        rAny = true;
        rHeld = Math.max(rHeld, smemSamples(warp, pt).length);
        if (warp && warp.ring && warp.ring.wrapped) rWrapped = true;
        return;
      }
      if (!rg && logOf(pt)) {
        rAny = true;
        rHeld = Math.max(rHeld, logFirings(warp, pt).length);
        if (warp && warp.log && warp.log.full) rWrapped = true;
        return;
      }
      if (!rg) return;
      rAny = true;
      const cnt = num((warp.clocks || [])[rg.count]) || 0;
      rHeld = Math.max(rHeld, Math.min(cnt, rg.size));
      if (cnt > rg.size) rWrapped = true;
    });
    points.forEach((pt) => {
      const pl = plan.get(pt.id);
      if (!pl) return;
      const cls = isBlock(pt) ? "block" : isBracket(pt) ? "bracket"
        : isMark(pt) ? "mark" : pointClass(pt);
      // A logged point reads like a smem ring point: every kept firing an entry, the
      // newest its home. Its own words stay 0 by design, so a warp whose log kept no
      // firing of it has an unfired home and no first-iteration words.
      const logged = !ringOf(pt) && !smemRingOf(pt) && !!logOf(pt);
      const fs = logged ? null : firstSlots(pt);
      const sr = smemRingOf(pt) || (logged ? logOf(pt) : null);
      const rg = ringOf(pt) || sr;
      const loop = !!(pt.loop || pt.loop_mode || rg || fs);
      const entries = rg ? ringEntries(warp, pt) : [];
      const tag = (mk) => Object.assign(mk, { hasFirst: !!fs, hasRing: !!rg,
                                              held: entries.length,
                                              rHeld, rWrapped, rAny });
      // A smem ring point's home words stay 0; its last firing is the newest kept sample.
      const newest = sr && entries.length ? entries[entries.length - 1] : null;
      const home = tag(newest
        ? markOf(warp, pt, null, cls, "last", newest)
        : markOf(warp, pt, logged ? null : pl, cls, loop ? "last" : ""));
      if (newest) delete home.ring;
      marks.push(home);
      ticks.push(...ticksOf(home));
      if (home.fired) {
        firedN++;
        if (lo == null || home.c0 < lo) lo = home.c0;
        if (hi == null || home.c1 > hi) hi = home.c1;
        if (home.w && !isSpan(pt)) waitTotal += home.w.wait;
      }
      if (fs) marks.push(tag(markOf(warp, pt, fs, cls, "first")));
      entries.forEach((e) => marks.push(tag(markOf(warp, pt, e.pl, cls,
                                                   "r:" + e.t, e))));
    });
    // A warp's life is entry to exit, as the engine defines its total. A point from
    // another shard can land past this launch's exit (anchor drift, D6), so the
    // exit mark, not the extreme mark, ends the warp.
    const en = marks.find((k) => k.fired && k.pt.kind === "entry");
    const ex = marks.find((k) => k.fired && k.pt.kind === "exit");
    if (en) lo = en.c0;
    if (ex) hi = ex.c1;
    return { marks, ticks, lo, hi, waitTotal, firedN };
  }

  // Each loop box gains `l1`, the latest stamp of the loop's last iteration, and `lastCy`, from the box's
  // end (that iteration's first stamp) to l1: the bracket a hover draws over the marks it lights
  // (KtSelect lights the box's pids, last firings only, on its warp). Both are null when the last
  // iteration kept no stamp after its first, which would read "0 cy".
  function withLastIteration(boxes, marks) {
    return boxes.map((b) => {
      const pids = new Set(b.pids);
      let l1 = b.c1;
      (marks || []).forEach((mk) => {
        if (mk.fired && pids.has(mk.pid) && !mk.ring && mk.it !== "first")
          [mk.c0, mk.c1].forEach((c) => { if (num(c) != null && c > l1) l1 = c; });
      });
      const spans = l1 > b.c1;
      return Object.assign(b, { l1: spans ? l1 : null, lastCy: spans ? l1 - b.c1 : null });
    });
  }

  // One group per SMID with its own origin and span: cross-SM cycles are
  // unrelated numbers (D1). Shared per capture: callers must not edit it.
  function domains(K) { return memoOn("domains", K, () => domainsOf(K)); }
  function domainsOf(K) {
    const points = pointsOf(K);
    const plan = slotPlan(points);
    const by = new Map();
    const sourceIndex = new Map((K.warps || []).map((w, i) => [w, i]));
    warpsOf(K).forEach((w) => {
      const sm = num(w.smid);
      const key = sm == null ? "?" : sm;
      const m = warpMarks(w, points, plan);
      // Rule 6: the exit store block sits past the exit stamp, so the axis reaches its end.
      const xb = exitBlockOf(w);
      // Under a warp filter the row's slot is not its warp; the document's `warp` names it.
      const row = { slot: slotOf(w), smid: sm, sourceIndex: sourceIndex.get(w),
                    exit_id: num(w.exit_id),
                    shard: num(w.shard), warp: w,
                    marks: m.marks, ticks: m.ticks, lo: m.lo, hi: m.hi, xb,
                    loops: withLastIteration(loopBoxesOf(K, w, m.marks), m.marks),
                    hiAx: xb && (m.hi == null || xb.c1 > m.hi) ? xb.c1 : m.hi,
                    waitTotal: m.waitTotal, firedN: m.firedN };
      if (!by.has(key)) by.set(key, { smid: sm, rows: [] });
      by.get(key).rows.push(row);
    });
    const groups = [...by.values()];
    groups.forEach((g) => {
      let lo = null, hi = null;
      g.rows.forEach((r) => {
        if (r.lo != null && (lo == null || r.lo < lo)) lo = r.lo;
        if (r.hiAx != null && (hi == null || r.hiAx > hi)) hi = r.hiAx;
      });
      g.origin = lo == null ? 0 : lo;
      g.span = (hi == null ? 0 : hi - g.origin) || 1;
      g.rows.forEach((r) => {
        r.t0 = r.lo == null ? null : r.lo - g.origin;
        r.t1 = r.hi == null ? null : r.hi - g.origin;
        r.total = (r.t0 == null || r.t1 == null) ? null : r.t1 - r.t0;
      });
    });
    groups.sort((a, b) => (a.smid == null ? 1e9 : a.smid)
                        - (b.smid == null ? 1e9 : b.smid));
    return { groups, points, plan };
  }

  // Concurrent sampled warp lifetimes on the global timer, over every timed record
  // regardless of row budget, SM filter or order. Sampled progress, not occupancy.
  function tailProfile(K, d) {
    const org = timeOrigins(K);
    if (!org) return null;
    const events = [];
    let count = 0;
    (d || domains(K)).groups.forEach(g => g.rows.forEach(r => {
      const sh = shiftOf(K, r.warp, "absolute", org);
      if (sh == null || r.lo == null || r.hi == null || r.hi < r.lo) return;
      events.push([sh + r.lo, 1], [sh + r.hi, -1]);
      count++;
    }));
    if (!events.length) return null;
    const { points, peak } = populationCurve(events);
    return {points, count, peak, end: points[points.length - 1].t, ghz: org.ghz};
  }

  // Half-open lifetimes: a finish and a start at the same cycle do not
  // briefly double the population. Peaks always use the entire capture.
  function populationCurve(events) {
    events.sort((a,b) => a[0]-b[0]);
    const points = [];
    let active = 0, peak = 0;
    for (let i = 0; i < events.length;) {
      const t = events[i][0];
      do { active += events[i++][1]; } while (i < events.length && events[i][0] === t);
      points.push({t, active});
      peak = Math.max(peak, active);
    }
    return {points, peak, end: points.at(-1)?.t || 0};
  }

  // Widely separated hues lead the palette; later hues fill the gaps.
  // Colors are assigned from the whole capture, never the visible page.
  const CTA_HUES = [205,35,140,285,85,335,175,255,15,115,315,55,225,155,275,355];
  function ctaColor(index) {
    const hue = index < CTA_HUES.length ? CTA_HUES[index] : (index * 137.508) % 360;
    return `hsl(${hue} ${index < 16 ? 48 : 42}% ${index < 16 ? 62 : 48}%)`;
  }
  function ctaColors(K, d) {
    const out = new Map(), org = timeOrigins(K);
    (d || domains(K)).groups.forEach(g => {
      const blocks = new Map();
      g.rows.forEach(r => {
        const id = r.warp.cta ?? `warp:${r.slot}`;
        const shift = org ? shiftOf(K,r.warp,"absolute",org) : null;
        const start = shift == null || r.lo == null ? -Infinity : shift+r.lo;
        const end = shift == null || r.hi == null ? Infinity : shift+Math.max(r.hi,r.xb?.c1 ?? r.hi);
        if (!blocks.has(id)) blocks.set(id,{id,start,end,rows:[]});
        const b = blocks.get(id); b.start=Math.min(b.start,start); b.end=Math.max(b.end,end); b.rows.push(r);
      });
      const pool=[];
      [...blocks.values()].sort((a,b)=>a.start-b.start || String(a.id).localeCompare(String(b.id),undefined,{numeric:true})).forEach(b => {
        // Free the oldest available color first; never reuse a live CTA's.
        let slot=-1;
        for (let i=0;i<pool.length;i++) if (pool[i].end <= b.start &&
            (slot<0 || pool[i].used<pool[slot].used)) slot=i;
        if (slot<0) {slot=pool.length;pool.push({end:-Infinity,used:-1});}
        pool[slot]={end:b.end,used:b.start};
        const color=ctaColor(slot);b.rows.forEach(r=>out.set(r.slot,color));
      });
    });
    return out;
  }

  // CTA bounds are the envelope of its captured warps. Missing timestamps are
  // excluded, never placed at zero; missing CTA ids are not guessed.
  function activityProfile(K, d, includeExit = false) {
    const org = timeOrigins(K);
    if (!org) return null;
    const records = [], sms = new Map();
    let skipped = 0, missingExit = 0, missingCta = 0;
    (d || domains(K)).groups.forEach(g => g.rows.forEach(r => {
      const shift = shiftOf(K, r.warp, "absolute", org);
      if (shift == null || r.lo == null || r.hi == null || r.hi < r.lo) { skipped++; return; }
      if (includeExit && !r.xb) missingExit++;
      if (r.warp.cta == null) missingCta++;
      const rec = {row:r, shift, start:shift+r.lo,
        end:shift+Math.max(r.hi, includeExit && r.xb ? r.xb.c1 : r.hi)};
      records.push(rec);
      if (r.smid != null) {
        if (!sms.has(r.smid)) sms.set(r.smid, []);
        sms.get(r.smid).push(rec);
      }
    }));
    if (!records.length) return null;
    function scope(rows) {
      const we = [], ce = [], ctas = new Map();
      let start = Infinity, end = 0;
      rows.forEach(r => {
        we.push([r.start,1], [r.end,-1]); start = Math.min(start,r.start); end = Math.max(end,r.end);
        const cta = r.row.warp.cta;
        if (cta == null) return;
        const c = ctas.get(cta);
        if (c) { c[0] = Math.min(c[0],r.start); c[1] = Math.max(c[1],r.end); }
        else ctas.set(cta,[r.start,r.end]);
      });
      ctas.forEach(c => ce.push([c[0],1],[c[1],-1]));
      return {warp:populationCurve(we), cta:populationCurve(ce), start, end,
        warps:rows.length, ctas:ctas.size};
    }
    const global = scope(records);
    sms.forEach((rows,id) => sms.set(id,scope(rows)));
    const finish = [...sms.keys()].sort((a,b) => sms.get(a).end-sms.get(b).end || a-b);
    return {global, sms, first:finish[0], last:finish.at(-1), end:global.end,
      records, skipped, missingExit, missingCta, ghz:org.ghz};
  }

  // Union intervals within one warp before counting: a home stamp may duplicate a
  // ring firing, and overlapping waits must never count a warp twice. Only waits
  // from the reference launch share its absolute axis.
  function activityStalls(profile) {
    const scopes = new Map([["global",new Map()]]);
    function append(key, type, intervals) {
      if (!scopes.has(key)) scopes.set(key,new Map());
      const dest = scopes.get(key);
      if (!dest.has(type)) dest.set(type,[]);
      const events = dest.get(type);
      let lo = null, hi = null;
      intervals.sort((a,b) => a[0]-b[0]);
      intervals.forEach(([a,b]) => {
        if (lo == null) { lo=a; hi=b; }
        else if (a <= hi) hi=Math.max(hi,b);
        else { events.push([lo,1],[hi,-1]); lo=a; hi=b; }
      });
      if (lo != null) events.push([lo,1],[hi,-1]);
    }
    let omittedShards = 0, raw = 0;
    profile.records.forEach(rec => {
      const intervals = new Map();
      rec.row.marks.forEach(mk => {
        if (!mk.fired || !mk.w || mk.w.wrapped || !(mk.w.wait > 0)
            || !WAIT_KINDS.includes(mk.pt.kind)) return;
        if ((mk.pt.shard ?? 0) !== (rec.row.warp.shard ?? 0)) { omittedShards++; return; }
        const b = Math.min(rec.end,rec.shift+mk.w.post);
        const a = Math.max(rec.start,rec.shift+mk.w.post-Math.min(mk.w.wait,mk.w.span));
        if (!(b>a)) return;
        if (mk.w.raw) raw++;
        const types = pointClasses(mk.pt);
        if (!types.length) types.push(mk.pt.kind === "mbar_wait" ? "mbarrier"
          : mk.pt.kind === "bar" ? "barsync" : "unclassified");
        new Set(["all",...types]).forEach(type => {
          if (!intervals.has(type)) intervals.set(type,[]);
          intervals.get(type).push([a,b]);
        });
      });
      intervals.forEach((v,type) => {
        append("global",type,v);
        if (rec.row.smid != null) append(rec.row.smid,type,v);
      });
    });
    scopes.forEach(v => v.forEach((events,type) => v.set(type,populationCurve(events))));
    return {scopes, types:[...scopes.get("global").keys()].filter(t => t !== "all").sort(),
      omittedShards, raw};
  }

  function populationAt(curve, t) {
    const ps = curve.points;
    let lo=0, hi=ps.length;
    while (lo<hi) { const mid=(lo+hi)>>>1; if (ps[mid].t<=t) lo=mid+1; else hi=mid; }
    return lo ? ps[lo-1].active : 0;
  }

  /** Exact time-weighted statistics of a step curve on [lo,hi). The
   * scope's inactive padding is excluded; idle gaps WITHIN it count. */
  function populationStats(curve, lo, hi, start, end) {
    lo=Math.max(lo,start); hi=Math.min(hi,end);
    if (!(hi>lo)) return null;
    let at=lo, value=populationAt(curve,lo), min=value, max=value, area=0;
    for (const p of curve.points) {
      if (p.t<=lo) continue;
      if (p.t>=hi) break;
      area+=(p.t-at)*value; at=p.t; value=p.active;
      min=Math.min(min,value); max=Math.max(max,value);
    }
    area+=(hi-at)*value;
    return {min,max,avg:area/(hi-lo),lo,hi,cycles:hi-lo};
  }

  /** Bytes per warp under the explicitly chosen 32-active-lane, 1:1
   * coalescing assumption. LDGSTS/TMA/generic LD need more information. */
  function globalLoadBytes(text) {
    const op=String(text||"").trim().replace(/^@\S+\s+/,"").split(/\s+/)[0];
    if (!/^LDG(?:\.|$)/.test(op)) return null;
    const width=op.split(".").find(s => /^(?:U|S|B)?(?:8|16|32|64|128|256)$/.test(s));
    return 32*(width ? Number(width.replace(/^[USB]/,"")) : 32)/8;
  }

  // Returned-byte estimates on the displayed (aligned) axis. Using only shard 0
  // would erase later sections of a split capture. Never sum alternative
  // producers or count one static load per consumer.
  function loadReturns(K, profile, warpId = null, timing = "aligned") {
    const scopes=new Map([["global",[]]]), sites=new Set();
    const alignedShards=new Set();
    let ambiguous=0, otherShards=0, partialLoops=0, unknownWidths=0, samples=0, bytes=0,
      alignedSamples=0, alignmentResidual=0, capturedWarps=0;
    profile.records.forEach(rec => {
      if (warpId != null && rec.row.slot !== warpId) return;
      capturedWarps++;
      const loads=new Map();
      rec.row.marks.forEach(mk => {
        if (!mk.fired || mk.pt.kind !== "sb_wait") return;
        const prods=mk.pt.producers || [];
        const candidates=prods.filter(p => globalLoadBytes(p.text) != null);
        if (!candidates.length) {
          if (pointClasses(mk.pt).includes("global-load")) unknownWidths++;
          return;
        }
        // New captures prove which write SETs execute before this wait, so those
        // loads completed by its end. Legacy captures keep the single-producer guess;
        // an ambiguous group or a read-scoreboard wait is never a return.
        const proven=candidates.filter(p => p.write_completion === true);
        const legacy=prods.length===1 && candidates[0].write_completion == null;
        const completed=proven.length ? proven : legacy ? candidates : [];
        if (completed.length < candidates.length) ambiguous++;
        if (!completed.length) return;
        const shard=mk.pt.shard ?? 0, aligned=shard!==(rec.row.warp.shard ?? 0);
        if (aligned && timing === "reference") { otherShards++; return; }
        if (mk.pt.loop && (!mk.hasRing || mk.rWrapped)) partialLoops++;
        const t=rec.shift+mk.c1;
        completed.forEach(p => {
          const pc=p.pc ?? (p.row == null ? null : "row:"+p.row);
          if (pc == null) { ambiguous++; return; }
          if (!loads.has(pc)) loads.set(pc,new Map());
          const points=loads.get(pc);
          if (!points.has(mk.pid)) points.set(mk.pid,[]);
          if (t>=rec.start && t<=rec.end) points.get(mk.pid).push({t,bytes:globalLoadBytes(p.text),loop:!!mk.pt.loop,shard,aligned});
        });
      });
      loads.forEach((points,pc) => {
        // No loop: earliest consumer of this load. Loop: choose the point
        // with most distinct retained samples; consumers cannot safely be
        // matched across different control-flow paths without issue IDs.
        const choices=[...points.values()].map(v => [...new Map(v.map(e => [e.t,e])).values()]);
        const loop=choices.some(v => v.some(e => e.loop));
        let events;
        if (!loop) events=choices.flat().sort((a,b) => a.t-b.t).slice(0,1);
        else {
          choices.sort((a,b) => b.length-a.length);
          events=choices[0] || [];
          if (choices.length>1) partialLoops++;
        }
        events.forEach(e => {
          sites.add(String(pc)); samples++; bytes+=e.bytes;
          if (e.aligned) {
            alignedSamples++; alignedShards.add(e.shard);
            alignmentResidual=Math.max(alignmentResidual,shardResidual(K,e.shard));
          }
          scopes.get("global").push(e);
          if (rec.row.smid != null) {
            if (!scopes.has(rec.row.smid)) scopes.set(rec.row.smid,[]);
            scopes.get(rec.row.smid).push(e);
          }
        });
      });
    });
    const census=Array.isArray(K.load_instructions) ? K.load_instructions : null;
    const missingSites=census ? census.filter(p => !sites.has(String(p.pc))).length : null;
    return {scopes,sites:sites.size,staticSites:census?.length ?? null,missingSites,
      samples,bytes,ambiguous,otherShards,partialLoops,unknownWidths,
      alignedSamples,alignedShards:[...alignedShards].sort((a,b)=>a-b),alignmentResidual,
      timing,capturedWarps,totalWarps:num(K.warps_total)};
  }

  function rollingBandwidth(returns, windowCycles) {
    const scopes=new Map();
    returns.scopes.forEach((samples,key) => {
      const events=[];
      samples.forEach(e => events.push([e.t,e.bytes],[e.t+windowCycles,-e.bytes]));
      scopes.set(key,populationCurve(events));
    });
    return scopes;
  }

  // Preserve the extrema (including narrow tail spikes) in each pixel.
  // The SVG is bounded by viewport width, even for millions of events.
  function populationPlot(curve, lo, hi, width) {
    const out = [{t:lo,active:populationAt(curve,lo)}];
    let bin=-1, first=null, last=null, min=null, max=null;
    function flush() {
      if (first) [first,min,max,last].sort((a,b) => a.t-b.t).forEach(p => {
        if (out.at(-1) !== p) out.push(p);
      });
    }
    for (const p of curve.points) {
      if (p.t<=lo) continue;
      if (p.t>hi) break;
      const b=Math.floor((p.t-lo)/(hi-lo)*Math.max(1,width));
      if (b!==bin) { flush(); bin=b; first=min=max=p; }
      last=p;
      if (p.active<min.active) min=p;
      if (p.active>max.active) max=p;
    }
    flush(); out.push({t:hi,active:populationAt(curve,hi)});
    return out;
  }

  // The painted model under the view settings, as a pipeline: the groups a view keeps,
  // their rows on the chosen time base, the zoom window's rows, the order and the row
  // budget, then the fold plan. `opts.domains` reuses the caller's domains(K): that
  // pass walks every warp x point.
  function buildModel(K, opts) {
    opts = opts || {};
    const d = opts.domains || domains(K);
    const order = ["wait", "finish", "warp", "start", "start-global"].includes(opts.order) ? opts.order : "slot";
    const ungrouped = order === "warp" || order === "start-global";
    const descending = opts.descending == null ? ["wait", "finish"].includes(order) : !!opts.descending;
    const org = timeOrigins(K);
    const filter = smFilter(opts.sm);
    const budget = ROW_CHOICES.indexOf(opts.rows) >= 0 ? opts.rows : ROWS_DEFAULT;
    const iter = iterSel(opts.iter);
    const iterKey = iter.mode === "k" ? "k:" + iter.k : iter.mode;
    const base = hasTimeBase(K) ? timeBaseOf(opts.base) : "warp";
    let groups = viewGroups(d.groups, filter, opts.group, iterKey);
    const placed = base === "warp" ? { groups, globalSpan: 0 } : placeRows(K, groups, base);
    groups = placed.groups;
    const globalSpan = placed.globalSpan;
    // Keep the full axis span so a tail filter cannot move the window.
    let outsideWindow = 0;
    if (base === "absolute" && opts.window) {
      const lo = opts.window.f0 * globalSpan, hi = opts.window.f1 * globalSpan;
      groups = groups.map(g => {
        const rows = g.rows.filter(r => !r.unplaced && r.t0 != null && r.t1 != null
                                       && r.t1 >= lo && r.t0 <= hi);
        outsideWindow += g.rows.length - rows.length;
        return {...g, rows};
      }).filter(g => g.rows.length);
    }
    if (ungrouped) groups = oneGroup(groups, base, globalSpan);
    const taken = takeRows(groups, budget, rowOrder(K, order, descending, org), ungrouped);
    const m = { groups: taken.out, points: d.points, plan: d.plan,
                order, descending, origins: org, smError: filter.error, rows: budget, painted: taken.painted,
                hidden: taken.hidden, groupsHidden: taken.groupsHidden, outsideWindow,
                iter: iterKey, base,
                warps: d.groups.reduce((a, g) => a + g.rows.length, 0),
                sms: d.groups.length };
    // A painted row has a loop box to draw (D8); the boxes are always drawn.
    m.loopBox = m.groups.some((g) => g.rows.some((r) => r.loops && r.loops.length));
    planFolds(m, K, globalSpan, opts.fold !== false);
    return m;
  }
  // The groups a view keeps: the SM filter, the D11 warp group (a warp in both groups is
  // in each), and only the marks the iteration view shows. Rule 5: rows are copied,
  // never filtered in place, since the domain pass is cached.
  function viewGroups(groups, filter, group, iterKey) {
    if (filter.ranges)
      groups = groups.filter(g => g.smid != null && filter.ranges.some(([lo,hi]) => g.smid >= lo && g.smid <= hi));
    const gsel = group === "early" || group === "late" ? group : "all";
    if (gsel !== "all")
      groups = groups
        .map((g) => ({ ...g, rows: g.rows.filter((r) => warpGroup(r.warp) === gsel
                                                       || warpGroup(r.warp) === "both") }))
        .filter((g) => g.rows.length);
    return groups.map((g) => ({
      ...g, rows: g.rows.map((r) => ({
        ...r, marks: r.marks.filter((mk) => iterShows(mk, iterKey)) }))
    }));
  }
  // Rule 7: rows shift by entry time against the base's origin. Under `absolute`
  // every group shares one span so positions compare across groups; a warp with
  // no time stays at its entry, flagged `unplaced`.
  function placeRows(K, groups, base) {
    const org = timeOrigins(K);
    let globalSpan = 0;
    groups = groups.map((g) => {
      const rows = g.rows.map((r) => {
        const sh = shiftOf(K, r.warp, base, org);
        const shift = sh == null ? 0 : sh;
        return { ...r, shift, unplaced: sh == null,
                 t0: r.lo == null ? null : r.lo + shift,
                 t1: r.hi == null ? null : r.hi + shift };
      });
      let hi = 0;
      rows.forEach((r) => {
        if (r.hiAx != null) hi = Math.max(hi, r.hiAx + r.shift);
      });
      globalSpan = Math.max(globalSpan, hi);
      return { ...g, rows, origin: 0, span: hi || 1 };
    });
    if (base === "absolute")
      groups = groups.map((g) => ({ ...g, span: globalSpan || 1 }));
    return { groups, globalSpan };
  }
  // The "ignore SM" orders: every row in one group; under `warp` each row from its own entry.
  function oneGroup(groups, base, globalSpan) {
    const rows = groups.flatMap(g => g.rows.map(r => base === "warp"
      ? {...r, shift: -(r.lo || 0), t0: r.lo == null ? null : 0,
         t1: r.total} : r));
    const span = base === "absolute" ? globalSpan : rows.reduce((n,r) =>
      r.hiAx == null ? n : Math.max(n, r.hiAx + (r.shift || 0)), 0);
    return rows.length ? [{smid: null, ungrouped: true, origin: 0, span: span || 1, rows}] : [];
  }
  // The row order: by wait, start or completion on the global clock when there is one,
  // else the warp slot; a row with no key goes last; ties by slot.
  function rowOrder(K, order, descending, org) {
    const key = r => order === "wait" ? r.waitTotal
      : order === "start" || order === "start-global"
        ? (org ? absCycles(K, r.warp, r.lo, org) : r.lo)
      : order === "finish" ? (org ? absCycles(K, r.warp, r.hi, org) : r.hi)
      : r.slot;
    return (a,b) => {
      const x = key(a), y = key(b);
      if (x == null || y == null) return x == null ? (y == null ? a.slot-b.slot : 1) : -1;
      return (descending ? -1 : 1) * (x-y || a.slot-b.slot);
    };
  }
  // The display budget, group by group in order; what is left over is counted, not drawn.
  function takeRows(groups, budget, compare, ungrouped) {
    let left = budget;
    let hidden = 0, painted = 0, groupsHidden = 0;
    const out = [];
    groups.forEach((g) => {
      const rows = g.rows.slice().sort(compare);
      const selected = rows.slice(0, Math.max(0, left));
      const take = selected.length;
      left -= take;
      hidden += rows.length - take;
      painted += take;
      if (!take) { groupsHidden++; return; }
      out.push({ smid: g.smid, ungrouped: g.ungrouped, origin: g.origin, span: g.span,
                 rows: selected, total: rows.length });
    });
    if (ungrouped) {
      const shown = new Set(out.flatMap(g => g.rows.map(r => r.smid)));
      const available = new Set(groups.flatMap(g => g.rows.map(r => r.smid)));
      groupsHidden = [...available].filter(sm => !shown.has(sm)).length;
    }
    return { out, hidden, painted, groupsHidden };
  }
  // One cycle -> px map serves every drawn axis in every origin, so the model holds one span
  // (m.span) and one fold plan (m.foldPlan), counted by m.folds for the summary chip.
  // The span is the widest drawn row's extent from its origin: a row the row budget hides, on a
  // drawn SM or a hidden one, never squeezes the drawn rows. Under run start it is the whole run's
  // (globalSpan), because the zoom window is a fraction of it and a tail filter must not move it.
  // x is cycles after the row's own origin, so one x is one offset on every SM, and a gap folds
  // only where no drawn warp on any axis has a stamp at that offset (foldGaps). A drawn loop
  // box's start clock is a stamp; its inside folds like any unstamped gap.
  function planFolds(m, K, globalSpan, fold) {
    const rows = m.groups.flatMap((g) => g.rows.map((r) => ({ marks: r.marks, origin: g.origin - (r.shift || 0),
                                                            hi: r.hiAx, xb: r.xb, loops: m.loopBox ? r.loops : null })));
    const widest = rows.reduce((n, r) => r.hi == null ? n : Math.max(n, r.hi - r.origin), 0);
    m.span = (m.base === "absolute" ? globalSpan : widest) || 1;
    m.foldPlan = fold && rows.length ? foldGaps(rows, m.span) : [];
    m.folds = { count: m.foldPlan.length, cycles: m.foldPlan.reduce((n, f) => n + f.cy, 0), on: fold,
                mode: loopMode(K) };
  }

  // A stretch no warp marks folds into a fixed 48 px break only when it is both a
  // quarter of the axis and FOLD_MIN_CY cycles: a short hole draws fine at true scale.
  const FOLD_MIN_FRAC = 0.25;
  const FOLD_MIN_CY = 4096;
  const FOLD_PX = 48;
  // A fold inside a drawn loop box is wider, so the box's short label fits across it.
  const LOOP_FOLD_PX = 150;

  // The folds of the view, [{c0, c1, cy, loop}], relative to each row's origin (rows of every
  // SM share the plan, so the origin travels with the row). `loop`: a loop box spans it.
  function foldGaps(rows, span, opts) {
    opts = opts || {};
    const s = num(span) != null && span > 0 ? span : 0;
    if (!s) return [];
    const minCy = num(opts.minCycles) != null ? opts.minCycles : FOLD_MIN_CY;
    const minFrac = num(opts.minFrac) != null ? opts.minFrac : FOLD_MIN_FRAC;
    const iv = [], boxes = [];
    (rows || []).forEach((r) => {
      const o = num(r && r.origin) || 0;
      // Rule 6: the exit store block is a stamped stretch too.
      if (r && r.xb) iv.push([r.xb.c0 - o, r.xb.c1 - o, null]);
      ((r && r.loops) || []).forEach((b) => {
        iv.push([b.c0 - o, b.c0 - o, null]);
        boxes.push([b.c0 - o, b.c1 - o]);
      });
      ((r && r.marks) || []).forEach((mk) => {
        if (!mk || !mk.fired || num(mk.c0) == null) return;
        const a = mk.c0 - o;
        const b = (num(mk.c1) == null ? mk.c0 : mk.c1) - o;
        // A break whose two sides two launches stamped is not a measured span (D6).
        iv.push([Math.min(a, b), Math.max(a, b),
                 num(mk.pt && mk.pt.shard)]);
      });
    });
    if (iv.length < 2) return [];
    iv.sort((p, q) => p[0] - q[0]);
    const floor = Math.max(minCy, s * minFrac);
    const out = [];
    let cur = iv[0].slice();
    for (let i = 1; i < iv.length; i++) {
      if (iv[i][0] <= cur[1]) {
        if (iv[i][1] > cur[1]) { cur[1] = iv[i][1]; cur[2] = iv[i][2]; }
        continue;
      }
      const cy = iv[i][0] - cur[1];
      if (cy >= floor)
        out.push({ c0: cur[1], c1: iv[i][0], cy, from: cur[2], to: iv[i][2],
                   loop: boxes.some(([a, b]) => a <= cur[1] && b >= iv[i][0]) });
      cur = iv[i].slice();
    }
    return out;
  }

  // Why a capture draws no loop box on any warp, in one plain clause, or null when one does (or no
  // captured point sits in a loop, where a box means nothing). The capture is not "last iteration";
  // the clocked loops ran at most once per warp, or kept no stamp of their last iteration after the
  // start clock; a clocked loop's every-iteration stamps all vary by lane in regular registers (the
  // report leaves those out of `every`, report.py in_doc); else a loop's clock was refused (its
  // loop_clock_off sentence's cause: the loop is not countable, its registers would cost a point, ...);
  // else a hang, counters, probe or lifetime capture, a firing log or the mbarrier waits alone count
  // no loop passes by design, a ring request that fell back to "last" planned no clock, and a capture
  // whose plan lists its clock registers (registers.loop_clocks, written since the loop clock) had no
  // stamp in a loop it could count; else the capture is older than the loop clock, or than its
  // every-iteration points (no `every` key). A clocked loop's reason comes first, since that loop is
  // the one a reader looks at.
  function loopBoxWhy(K) { return memoOn("loopBoxWhy", K, () => loopBoxWhyOf(K)); }
  function loopBoxWhyOf(K) {
    const mode = loopMode(K);
    if (!mode) return null;
    if (domains(K).groups.some((g) => g.rows.some((r) => r.loops && r.loops.length))) return null;
    // The mbarrier waits alone (the serve's default where a kernel has any, D23, or Stamps "mbarrier waits"): each
    // wait's bracket sits outside its own spin loop, which no clock counts, even in Direct, so "last iteration"
    // alone gives no box, and "capture it again" would send a person to a press that cannot give it. Stamps "loop
    // passes" stamps block heads too (region points) and so can count the kernel's other loops, where it has any; a
    // capture that is Direct already is told of no press.
    const timed = pointsOf(K).filter((p) => p && p.kind !== "entry" && p.kind !== "exit");
    const mbarOnly = timed.length > 0 && timed.every((p) => p.kind === "mbar_wait");
    const direct = K && K.capture_mode === "direct";
    const spin = "no clock counts a wait's own spin loop";
    const passes = direct ? "" : "; Stamps \"loop passes\" can count any other loop";
    if (mode !== "last")
      return mode === "stats" ? "an older first + last capture; the box needs loops \"last iteration\""
        : mbarOnly ? "loops \"" + mode + "\" keeps every firing and counts no loop pass, and " + spin + passes
        : "loops \"" + mode + "\" keeps every firing; the box is drawn under loops \"last iteration\"";
    const clocked = (K && Array.isArray(K.loops) ? K.loops : []).filter((lp) => lp && Number.isInteger(lp.start));
    const lps = loopsOf(K), off = loopClocksOf(K).off;
    const at = (lps) => {
      const names = lps.map((lp) => (lp.header_row != null ? rowRef(lp.header_row) : String(lp.header_pc || "?")));
      return (names.length === 1 ? "the loop at " : "the loops at ")
        + (names.length > 2 ? names.slice(0, -1).join(", ") + " and " + names[names.length - 1]
          : names.join(" and "));
    };
    if (lps.length) {
      // A warp's count is raw (rule 4b); fired false or 0 means the warp never entered the loop. A loop,
      // not a spread: a capture can hold 100k warps.
      const most = (lp) => warpsOf(K).reduce((m, w) => Math.max(m, (Array.isArray(w.clocks)
        && !(Array.isArray(w.fired) && w.fired[lp.count] === false) && num(w.clocks[lp.count])) || 0), 0);
      // A compiler-unrolled loop can leave its main body never entered and its remainder run once. A loop
      // whose stamps fired with no count was reached by warps that left at its first test.
      const none = lps.filter((lp) => most(lp) === 0), once = lps.filter((lp) => most(lp) === 1);
      // loopReached counts the warps that reached the loop (0: none did), or is null for a loop with no stamp of
      // its own, which cannot say whether a warp reached it, as the loop table says
      const reached = none.filter((lp) => loopReached(K, lp)),
            never = none.filter((lp) => loopReached(K, lp) === 0),
            unknown = none.filter((lp) => loopReached(K, lp) == null);
      if (none.length + once.length === lps.length)
        return [never.length ? at(never) + " never ran" : "",
                unknown.length ? at(unknown) + " counted no pass, and with no stamp inside, nothing says whether a "
                  + "warp entered it" : "",
                reached.length ? at(reached) + (reached.length === 1 ? " was" : " were")
                  + " reached, but no warp finished a pass" : "",
                once.length ? at(once) + (once.length === 1 ? " ran" : " each ran") + " at most once per warp" : ""]
          .filter(Boolean).join(" and ") + ", so there is no earlier iteration to box";
      return at(lps.filter((lp) => most(lp) >= 2)) + " kept no stamp of its last iteration after its start "
        + "clock on any warp, so nothing ends a box";
    }
    const lane = clocked.filter((lp) => Array.isArray(lp.every) && !lp.every.length);
    if (lane.length)
      return at(lane) + (lane.length === 1 ? "'s stamps" : "' stamps") + " that run in every iteration vary by "
        + "lane and sit in regular registers, so they can hold an earlier iteration and cannot mark where the "
        + "last one starts";
    if (off.length)
      return loopClockOffText(off[0]) + (off.length > 1 ? " (+" + (off.length - 1) + " more)" : "");
    if (clocked.length)
      return "this capture was made before the box's every-iteration points were recorded; capture it again to get the box";
    // A hang capture and a firing log keep no loop clock by design, however new they are.
    const counts = "a Direct capture with loops \"last iteration\" counts the loops";
    const cmode = K && K.capture_mode;
    if (cmode === "hang") return "a hang capture keeps where each warp was, not its loop clocks; " + counts;
    if (cmode && cmode !== "detailed" && !direct) return "a " + cmode + " capture keeps no loop clock; " + counts;
    if (pointsOf(K).some((p) => logOf(p))) return "this capture logs each warp's firings, which keeps no loop clock; " + counts;
    if (mbarOnly) return "this capture stamps the mbarrier waits alone, and " + spin + passes;
    // The planner clocks loops only for a "last" request (trial.py): a ring whose every point fell back to "last"
    // planned none, however countable its loops.
    const asked = K && K.summary && K.summary.selection && K.summary.selection.loops;
    if (asked && asked.requested && asked.requested !== "last" && asked.effective === "last")
      return "loops \"" + asked.requested + "\" fell back to \"last iteration\", which planned no loop clock; a capture "
        + "that asks for loops \"last iteration\" counts the loops";
    // A capture since the loop clock lists its clock registers in its plan (records.py), and keeps a
    // clock, or says why it has none (loop_clock_off), for every loop a stamp of its own sits in: with neither, no
    // stamp sat in a loop it could count. (Coded warnings are no such mark: the serve codes an older document's on read.)
    const regs = K && K.instrumentation_plan && K.instrumentation_plan.registers;
    if (regs && Array.isArray(regs.loop_clocks))
      return "this capture counted no loop passes, because none of its stamps sits in a loop a clock can count"
        + (direct ? "" : "; Stamps \"loop passes\" can count any loop but a wait's own spin loop");
    return "this capture was made before loop clocks were recorded; capture it again to get the box";
  }

  // The boxes per loop on `rows` (the painted rows, or every captured warp's for the card):
  // [{loop, header_row, header_pc, warps, n, same, cy, per}], medians over the rows that draw that
  // loop's box (n: iterations, cy: the N-1 before the last, per: cy / (N-1)).
  function loopBoxStats(K) {
    return memoOn("loopBoxStats", K, () => loopBoxStatsOf(domains(K).groups.flatMap((g) => g.rows)));
  }
  function loopBoxStatsOf(rows) {
    const by = new Map();
    rows.forEach((r) => (r.loops || []).forEach((b) => {
      if (!by.has(b.loop)) by.set(b.loop, []);
      by.get(b.loop).push(b);
    }));
    return [...by.keys()].sort((a, b) => a - b).map((loop) => {
      const bs = by.get(loop), b0 = bs[0];
      return { loop, header_row: b0.header_row, header_pc: b0.header_pc, warps: bs.length, store: b0.store,
               n: median(bs.map((b) => b.n)), same: bs.every((b) => b.n === b0.n),
               cy: median(bs.map((b) => b.cy)), per: median(bs.map((b) => b.cy / b.iters)) };
    });
  }

  // How many warps fired a stamp of `lp`'s own points, or null where the loop holds none, so that nothing
  // says whether a warp entered it. A warp that leaves at the loop's first test fires the stamps in front of
  // the test and finishes no pass to count; a paired point's first stamp alone shows it arrived.
  function loopReached(K, lp) {
    const own = loopPointSlots(K, lp);
    if (!own.length) return null;
    return warpsOf(K).filter((w) => own.some(([s, pt]) => [s.pre, s.post].some((slot) => slot != null
      && clockAt(w, slot, pt) != null))).length;
  }
  function loopPointSlots(K, lp) {
    const all = memoOn("pointSlots", K, () => ({ plan: slotPlan(pointsOf(K)),
                                                 byId: new Map(pointsOf(K).map((p) => [p.id, p])) }));
    return (lp.points || []).map((pid) => [all.plan.get(pid), all.byId.get(pid)]).filter(([s]) => s);
  }

  // Every loop the capture says something about, the longest first, for the card's table of a kernel with
  // many: [{at, n, warps, once, nobox, cy, per, store, why}]. `n`, `cy` and `per` are medians over the same
  // `warps`, those whose box gives a pass time (`once` more went round at most once, `nobox` more went round
  // twice or more and kept no stamp to end a box); a loop with no box has only `n`, over every warp that
  // entered it, and `why` says what it has no pass time or no count for: a loop warps reached without
  // finishing a pass (loopReached), one no warp reached, or one with no stamp of its own to say.
  function loopTable(K) { return memoOn("loopTable", K, () => loopTableOf(K)); }
  function loopTableOf(K) {
    const boxed = loopsOf(K), stats = new Map(loopBoxStats(K).map((b) => [boxed[b.loop], b]));
    const rows = (K && Array.isArray(K.loops) ? K.loops : [])
      .filter((lp) => lp && Number.isInteger(lp.start) && Number.isInteger(lp.count))
      .map((lp) => {
        const ns = warpsOf(K).map((w) => clockAt(w, lp.count, null)).filter((n) => n > 0);
        // one set of warps per line: those with a pass time, else every warp that entered the loop
        const b = stats.get(lp), most = ns.reduce((m, n) => Math.max(m, n), 0);
        const left = ns.length ? 0 : loopReached(K, lp);
        const once = ns.filter((n) => n < 2).length;
        return { at: lp.header_row != null ? rowRef(lp.header_row) : String(lp.header_pc || "?"),
                 n: b ? b.n : ns.length ? median(ns) : 0, warps: b ? b.warps : ns.length || left || 0,
                 once: b ? once : 0, nobox: b ? Math.max(0, ns.length - once - b.warps) : 0,
                 cy: b ? b.cy : null, per: b ? b.per : null,
                 store: loopStoreCy(lp),
                 why: b ? "" : left ? left + (left === 1 ? " warp" : " warps") + " reached it, none finished a pass"
                   : left === null ? "no stamp inside it, so nothing says whether a warp entered it"
                   : !ns.length ? "no warp entered it" : most < 2 ? "one pass, so no time between passes"
                   : "no stamp marks where its last pass began" };
      });
    const off = loopClocksOf(K).off.map((t) => /^the loop at (\S+) has no loop clock: (.*)$/.exec(loopClockOffText(t)))
      .filter(Boolean).map((m) => ({ at: m[1], n: null, warps: 0, cy: null, per: null, store: 0, why: "no count: " + m[2] }));
    const rank = (r) => (r.cy != null ? r.cy : r.n == null ? -2 : -1);
    return rows.concat(off).sort((a, b) => rank(b) - rank(a));
  }

  // The run is named by the richest D8 tier its points reached: that is the mode
  // it asked for. Null without a loop point.
  function loopMode(K) {
    let last = 0, imm = 0, st = 0, ring = 0;
    pointsOf(K).forEach((p) => {
      if (p.loop === "ring" || p.smem_ring) ring++;
      else if (p.loop === "immediate" || p.ring) imm++;
      else if (p.loop === "stats" || p.stats) st++;
      else if (p.loop) last++;
    });
    if (!imm && !last && !st && !ring) return null;
    return ring ? "ring" : imm ? "immediate" : st ? "stats" : "last";
  }

  function foldLabel(f, K) {
    const d = crossDelta(K, { shard: f && f.from }, { shard: f && f.to },
                         f && f.cy);
    // The number shown carries the same doubt as the tooltip.
    return "≈" + fmtCy(f && f.cy) + " cy"
      + (d.residual > 0 ? " ±" + fmtCy(d.residual) : "");
  }

  // `stats` (only in captures stored before it was removed) stamps no iteration position, so its
  // loop body leaves the same hole as `last`.
  function foldNote(mode) {
    if (mode === "last") return "loop body not stamped (last-iteration mode)";
    if (mode === "stats") return "loop body not stamped (an older first + last capture)";
    return "no stamp in this stretch";
  }

  // Why a stretch holds no stamp, by the run's loop mode.
  function foldTip(f, mode, K) {
    // A gap is exact only when both edge stamps came from the same launch (D6).
    const d = crossDelta(K, { shard: f && f.from }, { shard: f && f.to }, f && f.cy);
    const shaky = d.residual > 0;
    const bits = ["folded gap: " + (shaky && !d.reliable ? deltaText(d) : fmtCy(f && f.cy) + " cycles")
      + " with no stamp on any drawn warp, drawn narrow; turn off 'fold gaps' for the true scale"];
    if (shaky && d.reliable)
      bits.push("its sides were stamped " + (d.cross ? "in different launches (shard " + d.shards[0]
        + " and shard " + d.shards[1] + ")" : "in shard " + d.shards[0] + ", another launch") + ": "
        + fmtCy(f.cy) + " ±" + fmtCy(d.residual) + " cy typical");
    if (mode === "last")
      bits.push("loops=last keeps one stamp per loop point, so the loop body is never stamped");
    else if (mode === "stats")
      bits.push("this older first + last capture stamps the first and last iterations only, "
        + "so the loop body between is never stamped");
    else if (mode === "ring" || mode === "early" || mode === "immediate")
      bits.push("loops=" + mode + " records every firing: no ring point fired here, or the ring wrapped");
    else
      bits.push("no point of the plan fired inside this stretch");
    if (mode !== "ring" && mode !== "early" && mode !== "immediate")
      bits.push("loops=immediate records every loop firing the budget fits");
    return bits.join(" · ");
  }

  // Three or more single-warp SM groups share one SVG, each row labelled with its SM.
  function splitAxes(groups) {
    const gs = groups || [];
    const singles = gs.filter((g) => g.rows.length === 1);
    const compact = singles.length > 2 ? singles : [];
    return { compact,
             multi: compact.length ? gs.filter((g) => g.rows.length !== 1) : gs };
  }

  // Cycle -> px in two steps so folds and zoom compose: u-space (an open cycle is 1 u,
  // a fold foldU u), then the zoom window {c0, c1} on u, so zooming into a fold opens it.
  function axis(span, x0, x1, folds, win) {
    const s = span > 0 ? span : 1;
    const px = x1 - x0;
    const ax = { c0: 0, c1: s, x0, x1, k: px / s, cw0: 0, cw1: s };
    const fs = (folds || []).filter((f) => f && num(f.c0) != null
      && num(f.c1) != null && f.c1 > f.c0 && f.c0 >= 0 && f.c1 <= s)
      .slice().sort((p, q) => p.c0 - q.c0);
    const zoom = !!(win && num(win.c0) != null && num(win.c1) != null
                    && win.c1 > win.c0 && (win.c0 > 0 || win.c1 < s));
    // Nothing to fold or zoom: the plain linear map.
    if (px <= 0 || (!fs.length && !zoom)) return ax;
    let foldedCy = 0;
    fs.forEach((f) => { foldedCy += f.c1 - f.c0; });
    const openCy = Math.max(s - foldedCy, 1);
    // Each break's px, all scaled down together when they would take over half the axis.
    const want = fs.map((f) => (f.loop ? LOOP_FOLD_PX : FOLD_PX));
    const wantPx = want.reduce((a, w) => a + w, 0);
    const fit = wantPx ? Math.min(1, (px * 0.5) / wantPx) : 0;
    const k0 = (px - wantPx * fit) / openCy;   // px per open cycle, zoom 1
    const segs = [];
    let c = 0, u = 0;
    fs.forEach((f, i) => {
      if (f.c0 > c) {
        segs.push({ c0: c, c1: f.c0, u0: u, u1: u + (f.c0 - c), fold: false });
        u += f.c0 - c;
      }
      const foldU = k0 > 0 ? (want[i] * fit) / k0 : 0;
      segs.push({ c0: f.c0, c1: f.c1, u0: u, u1: u + foldU, fold: true,
                  cy: f.c1 - f.c0 });
      u += foldU;
      c = f.c1;
    });
    segs.push({ c0: c, c1: s, u0: u, u1: u + Math.max(s - c, 0), fold: false });
    const U = segs[segs.length - 1].u1 || 1;
    // Piecewise-linear between each segment's two coordinates: cycles <-> u.
    const lerp = ([a0, a1], [b0, b1], top, end) => (v) => {
      if (!(v > 0)) return 0;
      if (v >= top) return end;
      const g = segs.find((x) => v <= x[a1]);
      return g ? g[b0] + ((v - g[a0]) / Math.max(g[a1] - g[a0], 1e-9)) * (g[b1] - g[b0]) : end;
    };
    const cToU = lerp(["c0", "c1"], ["u0", "u1"], s, U), uToC = lerp(["u0", "u1"], ["c0", "c1"], U, s);
    let w0 = 0, w1 = U;
    if (zoom) {
      w0 = cToU(Math.max(0, win.c0));
      w1 = cToU(Math.min(s, win.c1));
      if (!(w1 - w0 > 1e-9)) { w0 = 0; w1 = U; }
    }
    const k = px / (w1 - w0);
    segs.forEach((g) => {
      g.x0 = x0 + (g.u0 - w0) * k;
      g.x1 = x0 + (g.u1 - w0) * k;
    });
    ax.segs = segs;
    ax.folds = fs;
    ax.u0 = w0; ax.u1 = w1; ax.U = U;
    ax.cToU = cToU; ax.uToC = uToC;
    ax.k = k;                       // px per UNFOLDED cycle, at this zoom
    ax.cw0 = uToC(w0); ax.cw1 = uToC(w1);
    ax.zoomed = !(w0 <= 1e-9 && w1 >= U - 1e-9);
    return ax;
  }
  function mapX(ax, c) {
    if (!ax) return 0;
    if (!ax.cToU) {
      const v = ax.x0 + (c - ax.c0) * ax.k;
      return v < ax.x0 ? ax.x0 : v > ax.x1 ? ax.x1 : v;
    }
    const v = ax.x0 + (ax.cToU(c) - ax.u0) * (ax.x1 - ax.x0)
      / Math.max(ax.u1 - ax.u0, 1e-9);
    return v < ax.x0 ? ax.x0 : v > ax.x1 ? ax.x1 : v;
  }
  // The inverse of mapX; clamps to the window ends so a drag off the canvas names a real range.
  function unmapX(ax, x) {
    if (!ax) return 0;
    if (!ax.uToC) {
      const c = ax.c0 + (x - ax.x0) / (ax.k || 1);
      return c < ax.c0 ? ax.c0 : c > ax.c1 ? ax.c1 : c;
    }
    const f = (x - ax.x0) / Math.max(ax.x1 - ax.x0, 1e-9);
    return ax.uToC(ax.u0 + Math.max(0, Math.min(1, f)) * (ax.u1 - ax.u0));
  }
  // Off-window marks are skipped, not clamped, or they would stack on the edges.
  function inWindow(ax, c0, c1) {
    if (!ax || !ax.zoomed) return true;
    const a = Math.min(c0, c1 == null ? c0 : c1);
    const b = Math.max(c0, c1 == null ? c0 : c1);
    return b >= ax.cw0 && a <= ax.cw1;
  }
  function niceStep(span, px, perLabel) {
    const want = Math.max(span / Math.max(px / (perLabel || 78), 1), 1);
    const p = Math.pow(10, Math.floor(Math.log10(want)));
    for (const m of [1, 2, 5, 10]) if (p * m >= want) return p * m;
    return p * 10;
  }
  // On a folded axis the step is chosen over the drawn cycles and ticks are laid
  // out inside each open span, so no label lands in a break.
  function axisTicks(ax, perLabel) {
    if (!ax) return [];
    const out = [];
    if (!ax.segs) {
      const step = niceStep(ax.c1, ax.x1 - ax.x0, perLabel);
      for (let c = 0; c <= ax.c1; c += step) out.push({ c, x: mapX(ax, c) });
      return out;
    }
    // Only on-screen cycles choose the step, or a zoom gets one label for the whole view.
    const lo = ax.cw0, hi = ax.cw1;
    let openCy = 0, openPx = 0;
    ax.segs.forEach((g) => {
      if (g.fold) return;
      const a = Math.max(g.c0, lo), b = Math.min(g.c1, hi);
      if (b <= a) return;
      openCy += b - a;
      openPx += mapX(ax, b) - mapX(ax, a);
    });
    const step = niceStep(openCy, Math.max(openPx, 1), perLabel);
    ax.segs.forEach((g) => {
      if (g.fold || g.c1 <= g.c0) return;
      const a = Math.max(g.c0, lo), b = Math.min(g.c1, hi);
      if (b < a) return;
      let c = Math.ceil(a / step) * step;
      if (g.c0 === 0 && lo <= 0) out.push({ c: 0, x: mapX(ax, 0) });
      for (; c <= b; c += step) {
        if (c === 0) continue;
        out.push({ c, x: mapX(ax, c) });
      }
    });
    return out;
  }
  // An older document carries only the anchor drift, ranked by its own tolerance,
  // not cycles: then this is a floor and a delta can read reliable when it is not.
  function shardResidual(K, id) {
    if (num(id) == null) return 0;
    const sh = (K && Array.isArray(K.shards)) ? K.shards : [];
    const row = sh.find((s) => s && num(s.id) === num(id));
    if (!row) return 0;
    const r = num(row.residual_cycles);
    if (r != null) return r;
    const d = row.anchor_drift;
    return (d && num(d.max_cycles)) || 0;
  }
  // A delta carries the residual of every shard it touches, once. Shard 0 is the
  // merge's frame, so a delta inside it is exact; any other shard was stretched between
  // its anchors. A point's own wait stays exact; the residual is a scale, not a bound.
  function crossDelta(K, a, b, cy) {
    const sa = num(a && a.shard), sb = num(b && b.shard);
    const cross = sa != null && sb != null && sa !== sb;
    const ids = [];
    if (sa != null) ids.push(sa);
    if (sb != null && sb !== sa) ids.push(sb);
    const res = ids.reduce((t, id) => t + shardResidual(K, id), 0);
    const n = Math.abs(num(cy) || 0);
    return { cy: num(cy), cross, shards: cross ? [sa, sb] : [sa, sa],
             ids, residual: res, legacy: legacyResiduals(K),
             reliable: res <= 0 || n > res };
  }
  // Predates shards[].residual_cycles: residuals are a floor.
  function legacyResiduals(K) {
    const sh = (K && Array.isArray(K.shards)) ? K.shards : [];
    return sh.length > 1 && !sh.some((s) => s && s.residual_cycles != null);
  }
  function deltaText(d) {
    if (!d || num(d.cy) == null) return "—";
    const n = (d.cy < 0 ? "−" : "+") + fmtCy(Math.abs(d.cy)) + " cy";
    if (!(d.residual > 0)) return n;
    const who = d.cross
      ? "shard " + d.shards[0] + " and shard " + d.shards[1]
        + " are different launches"
      : "shard " + d.shards[0] + " was placed in shard 0's frame";
    const floor = d.legacy ? ", and this capture is old enough that the "
      + "number is only a floor" : "";
    if (!d.reliable)
      return "unreliable — " + who + " and they disagree by about "
        + fmtCy(d.residual) + " cy about a span like this, which is more "
        + "than the " + fmtCy(Math.abs(d.cy)) + " cy between the two "
        + "points" + floor;
    return n + " ±" + fmtCy(d.residual) + " typical (" + who + floor + ")";
  }
  // Locality keeps a delta inside one shard, so a reader must see it.
  function shardRowsText(s) {
    const r = s && s.rows;
    if (!Array.isArray(r) || r.length !== 2 || num(r[0]) == null) return "";
    return (r[0] === r[1] ? "row " : "rows ") + rowsRef(r[0], r[1]);
  }

  return { tailProfile, activityProfile, activityStalls, populationAt, populationPlot,
           populationStats, ctaColors, ctaColor, globalLoadBytes, loadReturns,
           rollingBandwidth, warpMarks, shownTicks, domains, buildModel, FOLD_MIN_FRAC, FOLD_MIN_CY,
           FOLD_PX, foldGaps, foldLabel, foldNote, foldTip, loopMode, loopBoxWhy, loopBoxStats, loopBoxStatsOf,
           loopTable, splitAxes, axis,
           mapX, unmapX, inWindow, niceStep, axisTicks, shardResidual, crossDelta,
           deltaText, shardRowsText, legacyResiduals };
})());
// ==== KTMODEL-END =========================================================
