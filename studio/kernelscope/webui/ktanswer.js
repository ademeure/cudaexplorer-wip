"use strict";
// The Warp timeline's answer for one band, mark or flag: the named sections the hover
// card, the detail line and a pinned tip show (where, on what, how long, gap, context,
// warps), the exit block's sentence, and the plain-text copy. ktimeline.js wires one
// per widget.
const KtAnswer = {};
KtAnswer.create = function (S, { Q, toggleFocus, rowsShown, onGoto }) {
  const M = KtModel;
  const { esc, copyText } = KtTips;
  const { HINT, loopTip, loopTier } = KtPanel;
  const { infoOf, perPointOf, pointById, pointWarningsOf, rowOf, topWaitsOf } = Q;
  const secsHtml = (secs) => `<div class="kt-secs">` + secs.map((s) => `<div class="kt-sec">`
    + `<span class="kt-seclbl">${esc(s.label)}</span><span class="kt-secbody">${s.body}</span></div>`)
    .join("") + `</div>`;
  const help = (tip, html) => `<span title="${tip}" data-tip="help">${html}</span>`;
  // `html` naming SASS row {pc, row}. On a surface that can be clicked (act), a button that shows the row in the SASS
  // and Source panes (onGoto), which wireActs enables while the host shows that row; else, as in the hover card, the
  // plain text.
  const rowLink = (pc, row, html, act) => (act && onGoto
    ? `<button type="button" class="kt-goto" data-pc="${esc(pc ?? "")}" data-row="${esc(row ?? "")}" disabled>`
      + `${html}</button>` : html);

  // The whole answer in named sections, the same for every hover, pin and line (act: the
  // focus button and the row links, for a surface that can be clicked; wireActs wires them).
  function detailHtml(info, act) {
    if (!info) return HINT;
    const secs = detailSections(info, !!act);
    return secs.length ? secsHtml(secs) : HINT;
  }
  // A point's answer in named sections: where, on what, how long, gap, context, warps.
  // An empty section is left out; a mark has its own (markSections).
  function detailSections(info, act) {
    if (info.markName) return markSections(info, act);
    const pt = info.point;
    return [whereSection(pt, act), onWhatSection(pt, act), howLongSection(info, pt), gapSection(info, pt),
            contextSection(info, pt, act), warpsSection(info, pt)].filter(Boolean);
  }
  // A span names itself and its rows: the pc is its first row.
  function whereSection(pt, act) {
    const ref = rowLink(pt.pc, pt.row, `<code>${esc(M.instructionRef(pt))}</code>`, act);
    if (!M.isSpan(pt)) return { label: "where", body: ref + ` · <b>${esc(pt.text || M.pointLabel(pt))}</b>` };
    const b = pt.sass_block || pt.bracket, sp = pt.span;
    const rows = b && Number.isFinite(b.rows) ? b.rows
      : Array.isArray(sp) && sp.length === 2 && Number.isFinite(sp[0]) && Number.isFinite(sp[1])
        ? sp[1] - sp[0] + 1 : null;
    return { label: "where", body: [`<b>${esc(M.pointLabel(pt))}</b>`,
      (rows ? `${esc(M.plural(rows, "row"))} from ` : "from ") + ref,
      `<b>${esc(pt.text || M.pointLabel(pt))}</b>`].join(" · ") };
  }
  // This warp's firing: its wait (or why there is none, or its stamp), led by the warp's
  // own latency split when the capture has one, then when it happened.
  function howLongSection(info, pt) {
    const how = [];
    const pw = pt.latency?.per_warp;
    const at = (key) => (pw && info.wi >= 0 && Number.isFinite(pw[key]?.[info.wi]) ? pw[key][info.wi] : null);
    const mine = M.latencyOf(pt) && !info.unfired && (!info.it || info.it === "last") && at("total") != null;
    const headline = mine ? `<span class="kt-warp-latency">warp ${info.warp}: `
      + `<strong class="kt-exposed">${M.fmtCy(at("exposed"))} exposed</strong> · `
      + `<strong class="kt-hidden">${M.fmtCy(at("hidden"))} hidden</strong> · `
      + `${M.fmtCy(at("total"))} total cy</span>`
      : "";
    // Which firing this number is opens the line: a first and a last firing share a row.
    const itx = info.iteration ? `<b>${esc(info.iteration)}</b>: ` : "";
    const fired = info.mark && info.mark.fired;
    if (info.unfired) how.push(...unfiredWords(info, pt, itx));
    else if (info.wait != null) {
      const w = info.mark && info.mark.w;
      const what = !M.isSpan(pt) ? "waited"
        : M.isBracket(pt) ? "in the bracket, first row to last" : "in the block, entry to exit";
      how.push((mine ? itx : `${itx}<b class="kt-big"${w && w.konst ? ` title="span ${w.span} − overhead `
          + `${w.konst} cy"` : ""}>${M.fmtCy(info.wait)}</b> cy ${what}`)
        + (w && w.raw ? ` <span title="the point shipped no wait_const, so this is the RAW stamp difference: `
          + `the bracket's own issue cost is still in it">raw</span>` : ""));
      if (w && w.wrapped)
        how.push(`<b>WRAPPED</b> — post stamp is below pre; the engine's unwrap did not cover this pair, `
          + `so the band is clamped to 0`);
    } else if (fired) {
      how.push(`${itx}stamp at <b>${M.fmtCy(info.mark.c0)}</b> (SM clock)`);
      // A later shard's position sits in shard 0's frame and carries its residual (D6); a pair's
      // wait does not.
      const res = M.shardResidual(S.DATA, pt.shard);
      if (res)
        how.push(`<span title="A typical figure, not a bound">position ±${M.fmtCy(res)} cy `
          + `typical (shard ${esc(pt.shard)} is another launch)</span>`);
    }
    if (fired) {
      const abs = info.row ? M.absCycles(S.DATA, info.row.warp, info.mark.c0, S.MODEL.origins) : null;
      how.push(`<span>at <b>${M.fmtCy(info.mark.c0)}</b> cy after entry</span>` + (abs != null
        ? " " + help("The same instant on the global timer: cycles after the run's first warp entry",
                     `= <b>${esc(Math.round(abs) + " cy")}</b> absolute`) : ""));
    }
    if (!headline && !how.length) return null;
    return { label: "how long", body: headline + how.filter(Boolean).join(" · ") };
  }
  // An unfired firing: what was not kept and why.
  function unfiredWords(info, pt, itx) {
    const R = info.row && info.row.warp && info.row.warp.ring;
    // A logged point with no kept firing may still have fired: never "never fired" then.
    const logMay = M.logOf(pt) && info.row && M.logMayHaveFired(info.row.warp, pt);
    const what = M.smemRingOf(pt) ? `${itx}<b>no sample kept</b> in warp ${esc(info.warp)}`
      : logMay ? `${itx}<b>no firing kept</b> in warp ${esc(info.warp)} — it <b>may have fired</b>`
      : `${itx}<b>never fired</b> in warp ${esc(info.warp)}`;
    if (logMay) return [what, esc(M.logWhyText(M.logWhy(info.row.warp, pt), pt))
      + (info.row.warp.log && info.row.warp.log.full ? ": it cannot say whose firings it dropped" : "")];
    return [what, info.it === "first"
      ? `the loop never reached its first bottom in this warp, so the first-iteration words stayed 0`
      : M.smemRingOf(pt)
      ? `the ${R && R.storage === "global" ? "global-memory" : "shared-memory"} ring kept no sample of this point in this warp`
        + (!(R && R.wrapped) ? ` — the point never fired here`
          : R.policy === "early" ? ` — the ring filled early and clamped; later firings rewrote the final slot`
          : R.prefix_slots ? ` — ${M.fmtCy(R.dropped_batches)} middle batches were omitted`
          : ` — the ring wrapped; only the last ${M.fmtCy(R.kept)} batches remain`)
      : M.logOf(pt) ? `the warp's direct log, which kept every firing, holds none of this point`
      : pt.init === "sentinel" ? `sentinel init: the slot still reads 0. A real stamp of exactly 0 `
        + `would look the same — 1 chance in 2<sup>32</sup>`
      : `the slot carries no usable stamp`];
  }
  // Gap: pin one band, hover another. Within one shard it is exact; across shards
  // it carries their residual, or is not a number at all (D6).
  function gapSection(info, pt) {
    if (!(S.PIN && (S.PIN.pid !== pt.id || (S.PIN.it != null && S.PIN.it !== (info.it || ""))))) return null;
    const other = infoOf(S.PIN.pid, info.warp, S.PIN.it);
    const om = other && other.mark;
    if (!(info.mark && info.mark.fired && om && om.fired)) return null;
    const d = M.crossDelta(S.DATA, other.point, pt, info.mark.c0 - om.c0);
    // A pinned mark is named as the mark, not as the point whose stamp it shares.
    return { label: "gap", body: `from the pinned <b>${esc(pinnedName(other.point))}</b>`
      + (other.iteration ? ` (${esc(other.iteration)})` : "") + ` to here: <b>${esc(M.deltaText(d))}</b> `
      + (d.residual > 0
        ? `<span title="the merge placed these stamps in shard 0's frame; the ± is the launches' TYPICAL `
          + `disagreement, not a bound">${d.cross ? "cross-shard" : "aligned"}</span>`
        : `<span title="both points were stamped in shard 0, the frame the merge aligns into, so this gap `
          + `is exact">same launch</span>`) };
  }
  const pinnedName = (pt) => (S.PIN.mark ? M.markLabel(S.PIN.mark) : M.pointLabel(pt));
  // The producers a wait waited on; a wait never leaves this unexplained.
  function onWhatSection(pt, act) {
    const prods = pt.producers || [];
    if (!prods.length)
      return M.WAIT_KINDS.includes(pt.kind) ? { label: "on what", body: "producer not identified" } : null;
    return { label: "on what", body: prods.slice(0, M.MAX_TARGETS).map((q) =>
      rowLink(q.pc, q.row, `<code>${esc(M.instructionRef(q))} ${esc(q.text || "?")}</code>`, act)
        + ` <span class="kt-cls"><i style="background:${M.classVar(M.classOf(q))}"></i>`
        + `${esc(M.classLabel(M.classOf(q)))}</span>`)
      .join("<br>")
      + (prods.length > M.MAX_TARGETS ? `<br>(+${prods.length - M.MAX_TARGETS} more)` : "") };
  }
  // SM, warp (with the focus button on a pinned tip or the detail line only: a hover card
  // cannot be clicked), shard, loop mode, perturbation, lane variance, the planner's note, warnings.
  function contextSection(info, pt, act) {
    const ctx = [];
    if (info.row && info.row.smid != null) ctx.push(`SM ${esc(info.row.smid)}`);
    const focused = S.FOCUS === info.warp;
    if (info.warp != null) ctx.push(`warp ${esc(info.warp)}` + (act ? ` <button type="button" `
      + `class="kt-focusbtn" data-warp="${esc(info.warp)}" title="${focused
        ? "The SASS gutter goes back to the median over warps"
        : "The SASS gutter shows this warp's own waits"}"`
      + ` data-tip="help">${focused ? "unfocus" : "focus"}</button>` : ""));
    if (pt.shard != null) ctx.push(`shard ${esc(pt.shard)}`);
    // Loop totals (D11.1 rule 16) always say what the number is: a `last` stamp is
    // one iteration; an older capture's `stats` totals every iteration, `stats-count` kept no cycles.
    const lp = M.loopOf(pt, M.perPointRow(S.DATA, pt.id));
    if (lp) {
      const it = lp.mode === "immediate" || lp.mode === "ring" || lp.mode === "early" ? M.ringIterations(S.DATA, pt) : null;
      ctx.push(`<span title="${esc(loopTip(lp))}"${loopTier(lp)}>↺ ${esc(M.loopText(lp))}`
        + `${!it ? "" : it.smem ? " · the ring still holds " + it.size + " of this point"
          + (it.slots != null ? " (" + it.slots + " shared batch slots)" : "")
        : " · ring keeps the last " + it.size}</span>`);
    }
    if (pt.perturbation && pt.perturbation !== "free")
      ctx.push(help("What this capture cost the schedule; 'free' adds no cycle",
                    `perturbation ${esc(String(pt.perturbation))}`));
    if (pt.lane_varying) ctx.push(`<span title="the point sits in a lane-divergent region, so this stamp `
      + `belongs to SOME active lane, not the warp">lane-varying</span>`);
    // The planner's note explains every planned-but-not-measured row. Trimmed: notes open on a join's space.
    const note = M.plainNote(pt.note).trim();
    if (note) ctx.push(`<span>note: ${esc(note)}</span>`);
    const pws = pointWarningsOf().get(pt.id);
    if (pws && pws.length)
      ctx.push(`<span class="kt-warnref" title="${esc(pws.map((w) => "• " + M.plainNote(w.text)).join("\n"))}">`
        + `&#9888; ${esc(M.pointWarnText(pws))}</span>`);
    return ctx.length ? { label: "context", body: ctx.join(" · ") } : null;
  }
  // The point over every warp: its median and share of the median warp, and its latency medians.
  function warpsSection(info, pt) {
    const population = [];
    const per = (perPointOf() || []).find((r) => r.pid === info.pid);
    if (per && per.median != null && per.n) {
      const tot = topWaitsOf().total;
      const scope = M.waitScope(pt, M.perPointRow(S.DATA, pt.id));
      const sample = scope === "last_firing" ? "last-firing median"
        : scope === "retained_firings" ? "retained-firing median" : "median";
      population.push(`${sample} ${M.fmtCy(per.median)} cy over ${M.plural(per.n, "measurement")}`
        + (per.min != null && per.max != null ? ` (${M.fmtCy(per.min)}–${M.fmtCy(per.max)})` : ""));
      if (tot && !scope)
        population.push(`${M.fmtPct(per.median / tot)} of the median warp (${M.fmtCy(tot)} cy)`);
    }
    const lat = M.latencyOf(pt);
    if (lat) population.push(`population latency (medians): exposed ${M.fmtCy(lat.exposed)} · total `
      + `${M.fmtCy(lat.total)} · hidden ${M.fmtCy(lat.hidden)} cy`);
    return population.length
      ? { label: "warps", body: `<span class="kt-population">${population.join(" · ")}</span>` } : null;
  }
  // Where the mark is; on this warp, its arrival and its neighbours' distance; over every warp,
  // the report's numbers.
  function markSections(info, act) {
    const rec = info.markRec, pt = info.point, name = info.markName, out = [];
    const where = [`<b class="kt-markname">${esc(M.markLabel(name))}</b>`];
    if (rec) where.push(rowLink(info.pc, info.i, esc(M.markWhere(rec)), act));
    else if (info.pc) where.push(rowLink(info.pc, info.i, `<code>${esc(info.pc)}</code>`, act));
    if (pt.text) where.push(`<code>${esc(pt.text)}</code>`);
    if ((info.tick && info.tick.host) || (rec && rec.host) || (!M.isMark(pt) && !info.tick))
      where.push(help("A mark on a row that already holds a point is that point's first stamp: no stamp "
                      + "of its own", `on ${esc(hostWords(pt))}'s first stamp`));
    if (rec && rec.stamp === "after")
      where.push(help("A branch lands on this row, so the clock is read after it", "stamped after the row"));
    if (rec && (rec.status === "moved" || rec.status === "check"))
      where.push(`<span class="kt-warn" title="The serve re-anchored this mark after an edit`
        + `${rec.status === "check" ? "; confirm it in the marks list" : ""}" data-tip="help">`
        + `${rec.status === "check" ? "moved: check it" : "moved"}</span>`);
    out.push({ label: "where", body: where.join(" · ") });
    const r = info.row, t = info.tick;
    if (r && t) out.push({ label: "this warp", body: thisWarp(r, t, pt, name) });
    else if (info.flag) {
      const ivs = M.markIntervals(S.DATA);
      const iv = (word, x, other) => x && `${word} ${esc(M.markLabel(other))} `
        + `<b>${x.cycles ? M.fmtCy(x.cycles.med) : "?"}</b> cy` + (x.same_launch ? ""
          : ` <span title="two launches: the anchor drift is in it">(2 launches)</span>`);
      const before = ivs.find((x) => x.to === name), after = ivs.find((x) => x.from === name);
      const bits = [iv("after", before, before?.from), iv("before", after, after?.to)].filter(Boolean);
      if (bits.length) out.push({ label: "between", body: bits.join(" · ") + " (medians over warps)" });
    }
    const a = rec && rec.arrival;
    if (a)
      out.push({ label: "all warps", body: `${a.n == null ? "" : a.n === 1 ? "1 warp: "
          : "all " + esc(a.n) + " warps: "}median <b>${M.fmtCy(a.med)}</b>`
        + (a.p5 != null && a.p95 != null ? ` · p5 ${M.fmtCy(a.p5)} · p95 ${M.fmtCy(a.p95)}` : "")
        + " cy after entry" + (rec.scope === "last_firing" ? ` · <span>last firing</span>` : "") });
    else if (rec && !rec.timed)
      out.push({ label: "not timed",
                 body: `<span class="kt-warn">${esc(rec.why || "no reason given")}</span>` });
    if (rec && rec.note) out.push({ label: "note", body: esc(rec.note) });
    // the gap to the pinned point or firing, never to this firing itself (a mark fires more than once)
    if (S.PIN && t && t.fired && r && !(S.PIN.mark === name && (S.PIN.it == null || S.PIN.it === t.it))) {
      const other = (S.PIN.mark ? M.shownTicks(r).filter((x) => x.name === S.PIN.mark) : r.marks)
        .find((m) => m.pid === S.PIN.pid && (S.PIN.it == null || (m.it || "") === S.PIN.it));
      if (other && other.fired) {
        const d = M.crossDelta(S.DATA, pointById(other.pid), pt, t.c0 - other.c0);
        out.push({ label: "gap", body: `from the pinned <b>${esc(pinnedName(pointById(S.PIN.pid)))}</b> `
          + `to here: <b>${esc(M.deltaText(d))}</b>` });
      }
    }
    return out;
  }
  // A mark on one warp: who, its arrival, and the distance from the marks before and after it.
  function thisWarp(r, t, pt, name) {
    const who = ["w" + esc(r.slot), r.smid != null ? "SM " + esc(r.smid) : null,
                 r.warp && r.warp.cta != null ? "CTA " + esc(r.warp.cta) : null].filter(Boolean).join(" · ");
    if (!t.fired) return who + " · <b>never reached</b> in this warp";
    const arr = r.lo != null ? t.c0 - r.lo : null;
    const res = M.shardResidual(S.DATA, pt.shard);
    const seq = M.shownTicks(r).filter((x) => x.fired)
      .sort((a, b) => a.c0 - b.c0 || (a.name < b.name ? -1 : 1));
    const i = seq.findIndex((x) => x.name === name && x.it === t.it);
    // D6: marks from two launches (or a shard other than 0) carry the merge's residual.
    const dist = (word, o, cy, none) => {
      if (!o) return none;
      const dl = M.crossDelta(S.DATA, pointById(o.pid), pt, cy);
      return `${word} ${esc(M.markLabel(o.name))} <b>${M.fmtCy(cy)}</b> cy` + (dl.residual > 0
        ? " " + help(esc(M.deltaText(dl)), `±${M.fmtCy(dl.residual)}`) : "");
    };
    const prev = i > 0 ? seq[i - 1] : null, next = i >= 0 ? seq[i + 1] : null;
    const arrived = arr == null ? "arrived (this warp has no entry stamp)"
      : `arrived <b>${M.fmtCy(arr)}</b> cy after entry` + (res ? ` <span title="stamped in shard `
        + `${esc(pt.shard)}, another launch placed in shard 0's frame: a typical figure, not a bound">`
        + `±${M.fmtCy(res)}</span>` : "");
    return [who, arrived,
      dist("since", prev, prev && t.c0 - prev.c0, "the first mark"),
      dist("until", next, next && next.c0 - t.c0, "the last mark")].join(" · ");
  }
  // The exit store block's one sentence; its copy is the same words.
  function exitBlockSection(warp) {
    const row = rowOf(warp), xb = row && row.xb;
    if (!xb) return null;
    const cost = M.exitBlockCost(S.DATA);
    const abs = M.absCycles(S.DATA, row.warp, xb.c0, S.MODEL.origins);
    return { label: "exit block", body: `<b>exit store block: ${M.fmtCy(xb.cy)} cy</b> in warp ${esc(warp)}`
      + ` · from ${M.fmtCy(xb.c0)} to ${M.fmtCy(xb.c1)} after entry`
      + (abs != null ? ` (= ${esc(Math.round(abs) + " cy")} absolute)` : "")
      + (cost ? ` · median ${M.fmtCy(cost.med)} cy over warps` : "") + " · "
      + help("The epilogue that stores the stamps; not part of the warp's total",
             "instrumentation, not the kernel") };
  }
  // A loop box's answer, in the label's words: the first N-1 of N iterations of the warp's last entry
  // into the loop and how long they took (the box), about how long each took, and how long the last
  // one took from its first to its last stamp (the bracket and the lit marks).
  function loopBoxSection(warp, loop) {
    const row = rowOf(warp);
    const b = row && (row.loops || []).find((x) => x.loop === loop);
    if (!b) return null;
    const ghz = M.clockGhz(S.DATA);
    const t = (cy) => `${M.fmtCy(cy)} cy` + (ghz ? ` (${esc(M.fmtNs(cy / ghz))})` : "");
    const at = b.header_row != null ? ` at ${esc(M.rowRef(b.header_row))}` : b.header_pc ? ` at ${esc(b.header_pc)}` : "";
    return { label: "loop", body: `<b>first ${esc(M.fmtCy(b.iters))} of ${esc(M.fmtCy(b.n))} iterations: `
      + `${t(b.cy)}</b> in the loop${at}, warp ${esc(warp)} · about ${t(b.cy / b.iters)} per iteration`
      + (b.store ? `, at least ${esc(M.fmtCy(b.store))} cy of it this capture's own store` : "")
      + (b.lastCy > 0 ? ` · the last took ${t(b.lastCy)}` : "") + " · "
      + help("The box runs from the clock read just before the warp entered the loop to "
        + (b.atPass ? "the clock read as its last iteration began, at the loop's header. "
          : "the first stamp of its last iteration (of a point that runs in every iteration). So it also holds "
            + "the last iteration's start, from its header to that stamp, and the average runs high when that "
            + "stamp sits late in the body. ")
        + "The last iteration runs from its first to its last stamp: the bracket and the lit marks",
        "the lit marks are the last iteration") };
  }
  // A box's tip and its copy: the exit store block (loop == null) or a loop box.
  const boxSection = (warp, loop) => (loop == null ? exitBlockSection(warp) : loopBoxSection(warp, loop));
  function boxHtml(warp, loop) {
    const sec = boxSection(warp, loop);
    return sec ? secsHtml([sec]) : HINT;
  }
  function boxText(warp, loop) {
    const sec = boxSection(warp, loop);
    return sec ? htmlText(sec.body) : "";
  }
  // Until the first answer, the line holds one muted sentence saying what answers a
  // hover. It takes no height, and the help stays closed (opening it would
  // move what is under the pointer).
  function restLine() {
    if (!S.canvasEl || !S.canvasEl.querySelector) return "";
    const has = (sel) => !!S.canvasEl.querySelector(sel);
    const what = [has(".kt-band") ? "a band" : has("path.kt-mark") ? "a diamond" : "",
      has(".kt-tick") ? "a mark's tick" : "", has(".kt-flag") ? "a flag" : ""].filter(Boolean);
    if (!what.length) return "";
    const list = what.length > 1 ? what.slice(0, -1).join(", ") + " or " + what[what.length - 1] : what[0];
    return `<div class="kt-restline">Hover ${list}`
      + `${KtTips.cardOn() ? " for its numbers" : ": its numbers show here"}.</div>`;
  }
  function pointTextOf(info) {
    if (info.markName)
      return [M.markLabel(info.markName)].concat(markSections(info)
        .map((x) => x.label + ": " + htmlText(x.body))).join("\n");
    const w = info.mark && info.mark.w;
    const fired = info.mark && info.mark.fired;
    return M.pointText(S.DATA, info.point, {
      warp: info.warp, sm: info.row ? info.row.smid : null,
      iteration: info.iteration || null, wait: info.wait, per: perPointOf(),
      raw: !!(w && w.raw), wrapped: !!(w && w.wrapped),
      total: w && w.total != null ? w.total : null,
      hidden: w && w.hidden != null ? w.hidden : null,
      at: fired ? info.mark.c0 : null,
      abs: fired && info.row ? M.absCycles(S.DATA, info.row.warp, info.mark.c0, S.MODEL.origins) : null });
  }
  // The buttons of an answer on a surface that can be clicked (a pinned tip, the detail line): a warp's
  // focus button focuses its warp (toggleFocus relabels this widget's tips), and a row link asks the host
  // to show that row ({pc, i}), leaving the pin as it is. A row link works only while the host shows its
  // row (rowsShown, asked once per answer), and reads as plain text otherwise; a listing change wires the
  // open answers again (ktimeline.js refreshLinks).
  function wireActs(root) {
    const links = root?.querySelectorAll?.(".kt-goto") || [];
    const shown = links.length && rowsShown ? rowsShown() : null;
    links.forEach((b) => {
      const q = { pc: b.dataset.pc || null, i: b.dataset.row === "" ? null : +b.dataset.row };
      b.disabled = !shown?.(q);
      b.title = b.disabled ? "" : "Show this row in the SASS and Source panes";
      b.onclick = (e) => { e.stopPropagation(); onGoto(q); };
    });
    root?.querySelectorAll?.(".kt-focusbtn").forEach((b) => {
      b.onclick = (e) => { e.stopPropagation(); toggleFocus(+b.dataset.warp); };
    });
  }
  function copyPinned(btn) {
    if (!S.PIN) return false;
    const info = infoOf(S.PIN.pid, S.PIN.warp, S.PIN.it, S.PIN.mark);
    if (!info) return false;
    copyText(pointTextOf(info), btn || null);
    return true;
  }
  const htmlText = (h) => String(h).replace(/<[^>]*>/g, "").replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&");
  function hostWords(pt) {
    return M.isBlock(pt) ? M.pointLabel(pt).replace(/ \(lines [^)]*\)$/, "")
      : M.isBracket(pt) ? M.markLabel(M.pointLabel(pt), M.BRACKET_KIND)
      : M.WAIT_KINDS.indexOf(pt.kind) >= 0 ? M.waitName(pt) : M.pointLabel(pt);
  }
  return { detailHtml, boxHtml, boxText, restLine, pointTextOf, copyPinned, wireActs };
};
