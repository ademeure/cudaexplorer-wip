"use strict";
// The Warp timeline's words around the canvas: the summary strip and its chips, the
// headline card, the warnings, the legend, and the card's plain-text copy (the answer
// for one band is ktanswer.js). ktimeline.js wires one per widget.
const KtPanel = {
  // The help line the detail line shows before any hover.
  HINT: "Hover a band for its wait and producers; click to pin it, Esc to let go. "
    + "Zoom: drag, W/S, +/- or Ctrl/⌘+wheel. Pan: Shift-drag, A/D, or ←/→ while no pinned tip is open. "
    + "0 resets; F fits the pin or the focused warp. "
    + "N/P step through the waits, Shift+N/P through marks and blocks; C copies the pin. "
    + "Click a warp label to focus that warp, or a dense warp row to expand it. "
    + "A mark interval is each warp's own difference; a warp that fired only one of the two marks is not counted. "
    + "A pinned tip's ← → arrows, and the ←/→ keys while it is open, step to its warp's previous or next item; "
    + "its amber arrows step to the previous or next time the same wait or mark fires on that warp. "
    + "A pinned tip's keep open button keeps it beside the next one.",
  // A loop mode's tip is glossary help, except stats-count, which warns this wait is the last iteration.
  // The stats tiers come only from captures stored before first + last was removed; they still load.
  loopTier(lp) { return lp && lp.mode === "stats-count" ? "" : ' data-tip="help"'; },
  LOOP_TIPS: {
    last: "loops=last: each iteration overwrites the home register, so the stamp is the LAST firing",
    immediate: "loops=immediate: every firing sits in a ring, so each iteration keeps its own wait",
    ring: "loops=ring: firings sit in the shared-memory ring; a sample is a firing, not an iteration",
    "stats-count": "an older first + last capture counted the iterations, but this point kept no "
      + "first-iteration slot: the wait is the last iteration",
    "stats-totals": "an older first + last + sum & worst capture: iteration count, first and last waits, "
      + "per-warp totals; each number is ONE iteration",
  },
  loopTip(lp) {
    if (!lp) return "";
    return KtPanel.LOOP_TIPS[lp.mode]
      || "an older first + last capture: the FIRST full iteration's wait beside the LAST firing, medians over warps";
  },
  // The changed rows or forced pairs the schedule banner lists; the rest are counted.
  SCHEDULE_ROWS_MAX: 12,
  // a run measured on a changed kernel (amber) or on an unverified build (red), from its document's schedule
  // block (ktime/schedule.py): the label, then the changed rows or forced pairs, each counted once (every shard lists
  // its own) and at most SCHEDULE_ROWS_MAX of each. The strip puts it above everything else, outside every fold, and a
  // capture whose warps were not sent shows it too. role "status", not "alert": the strip is rebuilt on every zoom
  // and pan, and a new alert would be read out each time.
  scheduleBannerHtml(sc) {
    if (!sc || typeof sc !== "object" || !sc.label) return "";
    const esc = KtTips.esc, max = KtPanel.SCHEDULE_ROWS_MAX;
    const unverified = sc.verified === false;
    const cell = (v) => `<td>${esc(v == null ? "?" : String(v))}</td>`;
    const control = (c) => c && typeof c === "object"
      ? Object.entries(c).map(([k, v]) => k + " " + (Array.isArray(v) ? "[" + v.join(", ") + "]" : v)).join(", ")
      : c;
    const table = (caption, key, heads, rows) => rows.length
      ? `<div class="kt-sched-rows"><table><caption>${esc(caption)}</caption><thead><tr>`
        + heads.map((h) => `<th>${esc(h)}</th>`).join("") + `</tr></thead><tbody>`
        + rows.slice(0, max).map((r) => `<tr>${r.map(cell).join("")}</tr>`).join("") + `</tbody></table></div>`
        + (rows.length > max ? `<div class="kt-sched-more">+${rows.length - max} more `
          + `(doc["schedule"]["${key}"])</div>` : "")
      : "";
    const changed = (Array.isArray(sc.changed_rows) ? sc.changed_rows : []).filter((r) => r && typeof r === "object");
    const forced = (Array.isArray(sc.forced_pairs) ? sc.forced_pairs : []).filter((p) => p && typeof p === "object");
    // one row is its pc and one pair its producer and consumer, however many shards list it and however many registers
    // it holds, as the label counts them (schedule._distinct_pairs)
    const counted = (list, keyOf, noun) => {
      const n = new Set(list.map(keyOf)).size;
      return KtModel.plural(n, noun) + (list.length !== n ? ` over ${list.length} shard entries` : "");
    };
    return `<div class="kt-sched kt-sched-${unverified ? "bad" : "warn"}" role="status" data-kt="schedule">`
      + `<div class="kt-sched-title"><span class="badge ${unverified ? "bad" : "warn"}">`
      + `${unverified ? "UNVERIFIED" : "CHANGED KERNEL"}</span> <b>${esc(String(sc.label))}</b></div>`
      + table(counted(changed, (r) => r.pc, "changed row"), "changed_rows",
        ["shard", "pc", "sass", "before → after"],
        changed.map((r) => [r.shard, r.pc, r.sass, control(r.before) + " → " + control(r.after)]))
      + table(counted(forced, (p) => [p.producer_pc, p.consumer_pc].join(" "), "forced pair"),
        "forced_pairs", ["shard", "producer pc", "consumer pc", "rule", "register"],
        forced.map((p) => [p.shard, p.producer_pc, p.consumer_pc, p.rule, p.reg]))
      + (sc.refusal ? `<div class="kt-sched-refusal">The proven build refused first: ${esc(String(sc.refusal))}</div>` : "")
      + `</div>`;
  },
};
KtPanel.create = function (S, { Q }) {
  const M = KtModel;
  const { esc, copyText } = KtTips;
  const { classVar } = M;
  const { cardOf, drawnCard, coverageOf, dataPoints, lifetimeOnly, perPointOf, pointById,
          pointWarningsOf, topWaitsOf, waitCovOf } = Q;
  // The hang verdict of each warp slot, indexed once per capture.
  let HANGWARPS = null, HANGWARPS_OF = null;
  const sOf = (n) => (n === 1 ? "" : "s");
  const count = (n) => Number(n).toLocaleString("en-US");
  // A hang capture whose read-back could not hold even a few words a warp records the first CTAs only, and says
  // so wherever it counts its warps: "recorded", never words that read as "did not finish".
  const notCaptured = () => (S.DATA && S.DATA.capture_mode === "hang" && S.DATA.hang && S.DATA.hang.not_captured) || null;
  const warpsOnSms = (n) => {
    const nc = notCaptured(), of = nc && nc.total_warps > n ? count(n) + " of " + count(nc.total_warps) + " warps recorded" : null;
    return (of || M.plural(n, "warp")) + " on " + M.plural(S.MODEL.sms, "SM");
  };
  // The capture form's "Capture buffer" choices (launchktime.js), in MiB, up to the largest read-back a request may
  // name and get here (the capture's readback_bytes_max, else the 32 MiB one dispatch brings back by default): the
  // advice names the one to pick.
  const BUFFER_MIB = [8, 16, 32, 64, 128, 256];
  function notCapturedTip(nc) {
    const [lo, hi] = Array.isArray(nc.captured_ctas) ? nc.captured_ctas : [0, "?"];
    const all = Number(nc.readback_bytes_all) || 0, most = Number(nc.readback_bytes_max) || 32 * 1048576;
    const mib = BUFFER_MIB.find(n => n * 1048576 >= all && n * 1048576 <= most);
    // a hang capture takes no warp filter, so fewer points is its other way to fit
    return `It recorded CTAs ${lo} to ${hi}, ${count(nc.captured_warps)} of ${count(nc.total_warps)} warps, because a `
      + "buffer for every warp was over the read-back budget"
      + (!all ? "" : mib ? `. To capture every warp (${(all / 1e6).toFixed(1)} MB), choose Capture buffer ${mib} MiB`
        : all > most ? `. Every warp needs ${(all / 1e6).toFixed(1)} MB, more than one capture brings back `
          + `(${Math.floor(most / 1048576)} MiB): choose fewer points`
        : `. Every warp needs ${(all / 1e6).toFixed(1)} MB, and no Capture buffer choice up to the `
          + `${Math.floor(most / 1048576)} MiB one capture brings back holds it: choose fewer points`);
  }

  // In timeline-only mode a failed run or a stale capture must still show, and so must the schedule banner.
  function stateChipsHtml() {
    const chips = [failedChip(), staleChip(), cutChip(), fallbackChip()].filter(Boolean);
    return scheduleBannerHtml() + (chips.length ? `<div class="kt-chips">${chips.join("")}</div>` : "");
  }
  function scheduleBannerHtml() {
    return KtPanel.scheduleBannerHtml(S.DATA && S.DATA.schedule);
  }
  // The capture's name: architecture, kernel, warps, points and loop mode, then the focused warp. A host with a
  // capture line of its own (metaEl, the demo page) shows it there; elsewhere, and in full window, whose layer is
  // the widget alone, it is the last chip of the results line, which already says the focus, because a line of
  // its own was too much.
  function metaText(withFocus = true) {
    const c = coverageOf();
    // The loop mode decides what every loop number on the pane means (D11.1 rule 16).
    const lm = M.loopMode(S.DATA);
    return [S.DATA.arch || "?", S.DATA.kernel || "", warpsOnSms(c.warps),
            c.points_total > c.points
              ? "showing " + c.points + " of " + c.points_total + " points (the headline covers all)"
              : M.plural(c.points, "point"),
            lm ? "loops: " + lm : null, withFocus ? focusText() : null].filter(Boolean).join(" · ");
  }
  function metaChip() {
    if (S.METAOUT && !S.FULL) return null;
    const t = metaText(false);
    return `<span class="kt-chip kt-metachip" title="${esc(t)}" data-tip="cut">${esc(t)}</span>`;
  }
  function focusText() {
    if (S.FOCUS == null || !S.MODEL) return null;
    return "warp " + S.FOCUS + " of " + S.MODEL.warps + " focused";
  }
  // The hang verdict chip (D15), or null.
  function hangChip() {
    const hang = S.DATA.capture_mode === "hang" && S.DATA.hang;
    if (!hang) return null;
    const nc = notCaptured(), partTip = nc ? ". " + notCapturedTip(nc) : "";
    const part = nc ? ` · ${count(nc.captured_warps)} of ${count(nc.total_warps)} warps recorded` : "";
    // a launch that returned: every warp exited, the unrecorded ones too
    if (!hang.verdict || hang.verdict === "completed")
      return chip("kt-okchip", "hang capture: finished" + (nc ? esc(` · all ${count(nc.total_warps)} warps exited, `
        + `${count(nc.captured_warps)} recorded`) : ""),
        "every stamp was stored as it was taken; the kernel finished inside its watchdog" + partTip, true);
    return chip("kt-badchip", `&#8856; <b>${esc(String(hang.verdict).toUpperCase())}</b>${esc(part)}`,
      `the kernel ran past its ${hang.timeout_s != null ? hang.timeout_s + " s " : ""}`
      + "watchdog; every stamp was stored as it was taken and read "
      + (hang.live_reads ? hang.live_reads + " times while the kernel still ran, then " : "")
      + "after the kill"
      + (String(hang.verdict).includes("livelock")
        ? ". Spinning warps are the ones whose stamps still moved between those reads: "
          + "a livelock, or a kernel that needs more time than the watchdog" : "") + partTip, true);
  }
  // The results fold: the chips in its summary, then the card, the warnings and the
  // ranked waits with the headline sentence.
  function stripHtml() {
    const tw = topWaitsOf(), cov = coverageOf();
    const head = `<div class="kt-head">${esc(headlineText(S.DATA.summary || {}, tw, cov))}</div>`;
    const bars = topWaitBarsHtml(tw);
    return scheduleBannerHtml() + `<details class="kt-results"${S.resultsOpen ? " open" : ""}><summary><span class="kt-chips">`
      + `${stripChips(tw, cov).join(" ")}</span></summary>`
      + `<div class="kt-strip">${cardHtml()}${warningsHtml()}`
      + (bars ? `<details class="kt-topwaits"${S.topWaitsOpen ? " open" : ""}>`
        + `<summary>All top waits</summary>${head}<div class="kt-tw" data-kt="tw">${bars}</div></details>`
        : head)
      + `</div></details>`;
  }
  // The artifact's headline is a median sentence: it leads unless the statistic is max
  // or the ranking moved to another scope; a split producer is named as a join.
  function headlineText(s, tw, cov) {
    const first = Array.isArray(s.top_waits) && s.top_waits[0];
    let headline = s.headline;
    const point = tw.rows[0] && tw.rows[0].pt;
    if (headline && point && point.kind === "sb_wait" && (point.producers || []).length > 1) {
      const split = headline.indexOf(" — ");
      headline = split < 0 ? null : M.waitName(point) + headline.slice(split);
    }
    return headline && S.STAT !== "max" && (!(tw.rows[0] && tw.rows[0].wait_scope)
      || (first && first.wait_scope)) ? headline : topLine(tw, cov);
  }
  // The strip's chips in reading order: each states one fact about the capture, or is left out.
  function stripChips(tw, cov) {
    const chips = [hangChip(), failedChip(), staleChip(), cutChip(), fallbackChip(), focusChip(),
                   medianWarpChip(tw), groupsChip(), firedChip(cov), measuredChip(), overheadChip(M.overheadOf(S.DATA)),
                   shardChip(M.shardHealth(S.DATA)), exitBlockChip(), outputsChip(), foldChip(), hiddenChip(),
                   zoomChip()].filter(Boolean);
    // The capture's name ends the line, glued to the chip before it by a no-break space: the balanced lines may wrap
    // inside the name, but never start a line with it, which left it alone under a full line (test_ktime_gutter_dom).
    const meta = metaChip();
    if (meta) chips.push(chips.length ? chips.pop() + "&nbsp;" + meta : meta);
    return chips;
  }
  // A failed capture over a kept one: the failure first, named as the verb (Capture Warp timeline) and the empty
  // panel ("the Warp timeline capture failed") name it, and its hover says whose cycles these are.
  function failedChip() {
    if (!S.ERR) return null;
    const why = M.plainNote(S.ERR);
    return chip("kt-badchip", `&#9888; <b>capture failed</b>`,
      S.DATA ? why.replace(/[.\s]+$/, "") + ". The cycles below are the earlier capture's." : why);
  }
  // These cycles were measured on another build, older or newer (a patch selected after an undo is the newer). Say so
  // first but keep the numbers: they are the only measurement there is.
  function staleChip() {
    if (!S.STALE) return null;
    return chip("kt-badchip", `&#9888; <b>other build</b>`, "these cycles were measured on another build of "
      + "this kernel: " + S.STALE + ". Capture the Warp timeline again to measure the current one.");
  }
  // A capture past the read-back budget recorded fewer warps (serve/ktime_ops.py _fewer_warps), in the serve's words.
  function cutChip() {
    const cut = S.DATA && S.DATA.readback_cut;
    if (!(cut && typeof cut.words === "string" && cut.words)) return null;
    return chip("kt-warnchip", esc(cut.words.replace(/\.$/, "")), "");
  }
  // A capture that asked for the ring and ran as direct capture (serve/ktime_ops.py _ring_to_direct): the serve's
  // short sentence, with the rest of what it says on hover.
  function fallbackChip() {
    const fell = S.DATA && S.DATA.capture_fallback;
    if (!(fell && typeof fell.words === "string" && fell.words)) return null;
    return chip("kt-warnchip", esc(fell.words.replace(/\.$/, "")),
      typeof fell.detail === "string" ? fell.detail : "");
  }
  function focusChip() {
    if (S.FOCUS == null) return null;
    return `<span class="kt-chip kt-okchip kt-focuschip" title="The SASS gutter shows this warp's own `
      + `waits; × or Escape goes back to the median" data-tip="help"><b>${esc(focusText())}</b> `
      + `<button type="button" class="kt-unfocus" aria-label="clear the warp focus">×</button></span>`;
  }
  // Its tooltip holds the spread the card's kernel row once showed. The spread is this capture's state, so a tip
  // that holds it is a plain one, shown even with help tips hidden; a tip without it only defines the chip.
  function medianWarpChip(tw) {
    if (tw.total == null) return null;
    const t = cardOf().time;
    const spread = t ? [t.p5 != null && t.p95 != null && `${t.spread} ${M.fmtCy(t.p5)}–${M.fmtCy(t.p95)} cy`,
                        t.max != null && `max ${M.fmtCy(t.max)} cy`, t.n != null && M.plural(t.n, "warp")]
      .filter(Boolean) : [];
    const what = "Median over warps of last stamp − first stamp, each in its own SM clock";
    return chip("", `median warp <b>${M.fmtCy(tw.total)}</b> cy`,
      spread.length ? spread.join(" · ") + ". " + what : what, !spread.length);
  }
  // D11 warp groups: how many early and late warps, and each group's median warp time.
  function groupsChip() {
    const gsel = M.groupsOf(S.DATA);
    if (!gsel) return null;
    const gc = gsel.group_counts || {}, tg = (S.DATA.summary || {}).total_cycles_groups || {};
    const med = (t) => (tg[t] && tg[t].med != null ? " " + M.fmtCy(tg[t].med) + " cy" : "");
    const f = gsel.filter || {}, tb = gsel.time_base || {};
    return chip("kt-okchip",
      `groups: <b>${esc(gc.early || 0)}</b> early${esc(med("early"))} · `
        + `<b>${esc(gc.late || 0)}</b> late${esc(med("late"))}`,
      "the first " + (f.early ?? "-") + " and the last " + (f.late ?? "-") + " " + (gsel.unit || "warp")
      + "s by " + (gsel.by || "entry") + " order, " + (gsel.per_sm ? "per SM" : "grid-wide") + ", ordered on "
      + (tb.kind || "?")
      + "; after each count, that group's median warp time");
  }
  function firedChip(cov) {
    return chip(cov.pct < 0.999 ? "kt-warnchip" : "", `fired <b>${cov.fired}</b>/${cov.total}`,
      "captures that happened, over points × warps; a never-fired point is a planning miss"
      + (cov.dead.length ? " — never fired: point " + cov.dead.slice(0, 8).join(", ") : "")
      + (cov.unread && cov.unread.length ? " — " + M.unreadText(cov) : ""));
  }
  // Fired is not measured: a capture can fire everywhere while half its wait
  // points were demoted to one stamp. Each miss carries the planner's own note.
  function measuredChip() {
    const wc = waitCovOf();
    if (!wc.planned) return null;
    return chip(wc.measured < wc.planned ? "kt-warnchip" : "kt-okchip",
      `measured <b>${wc.measured}</b>/${wc.planned} ${M.pluralNoun(wc.planned, "wait")}`,
      "wait points that produced a median, over those planned to measure one"
      + (wc.missing.length ? " — not measured: " + wc.missing.slice(0, 6)
        .map((m) => m.label + (m.pc ? " " + m.pc : "") + (m.note ? ": " + M.plainNote(m.note) : "")).join(" · ") : ""));
  }
  function overheadChip(ov) {
    if (!ov) return null;
    const fmtDelta = (v) => (v >= 0 ? "+" : "−") + M.fmtCy(Math.abs(v)) + " cy";
    const inBody = ov.ratio != null ? "×" + ov.ratio.toFixed(3) : "n/a";
    let html;
    if (ov.withExitRatio != null) {
      const withEx = (ov.withExitApprox ? "~×" : "×") + ov.withExitRatio.toFixed(3);
      const inD = ov.measuredAdded != null ? ` (${fmtDelta(ov.measuredAdded)})` : "";
      const exD = ov.withExitAdded != null ? ` (${fmtDelta(ov.withExitAdded)})` : "";
      html = `overhead <b>${inBody}</b>${inD} in-body · <b>${withEx}</b>${exD} w/ exit`;
    } else if (ov.measuredAdded != null) {
      html = `overhead <b>${inBody}</b> · ${fmtDelta(ov.measuredAdded)}`;
    } else {
      html = `overhead <b>${inBody}</b>` + (ov.added != null ? ` · +${ov.added} cy` : "");
    }
    const warn = (ov.ratio != null && ov.ratio > 1.05)
      || (!ov.hasSettle && ov.withExitRatio != null && ov.withExitRatio > 1.05);
    const tip = (ov.ratio != null
      ? "Optimistic (in-body) compares entry through the exit stamp to the entry/exit-only "
        + "duration control at the selected register declaration. Pessimistic (w/ exit) "
        + "extends the span through the exit block's end stamp. Both use the control's body "
        + "as the denominator. Each shows its own worst shard. The original kernel's total "
        + "runtime perturbation is unmeasured."
        + (ov.withExitApprox ? " This older capture estimates exit cost from a separate median." : "")
        + (ov.added != null ? ` Static planner model: +${M.fmtCy(ov.added)} cy` : "")
      : "NOT MEASURED: no comparable detailed/duration-control ratio. "
        + "The +N cy beside it is the planner's own predicted cost.")
      + (ov.free != null ? `; planner predicts ${M.plural(ov.free, "free-slot point")}, `
          + (ov.paid == null ? "? paid points" : M.plural(ov.paid, "paid point")) : "")
      + (ov.blockRows != null ? `; the exit store block is ${M.plural(ov.blockRows, "row")}, `
          + "run once per warp at its EXIT (excluded from in-body overhead, included in w/ exit)" : "");
    return chip(warn ? "kt-warnchip" : "", html, tip);
  }
  // A drift can be far past the base tolerance yet inside an elastic one, so the
  // verdict sits beside the number. The row span shows the shard kept locality (D6).
  function shardChip(sh) {
    if (!(sh.shards > 1)) return null;
    const parts = (S.DATA.shards || []).map((x) => {
      const res = M.shardResidual(S.DATA, x.id);
      return "shard " + x.id + " (" + (M.shardRowsText(x) || "no point of its own") + ", points "
        + ((x.points || []).join(", ") || "—") + (res ? ", residual ±" + M.fmtCy(res) + " cy" : "") + ")";
    });
    return chip(sh.ok ? "kt-okchip" : "kt-badchip",
      `${M.plural(sh.shards, "shard")} · drift <b>${M.fmtCy(sh.max)}</b> cy <b>${sh.ok ? "ok" : "over"}</b>`
        + (sh.tolerance != null ? ` / ${M.fmtCy(sh.tolerance)} cy` : ""),
      (sh.ok
        ? "anchor points agreed across shards within tolerance"
          + (sh.tolerance != null ? " (" + sh.tolerance + " cy, elastic)" : "")
        : "ANCHOR DRIFT PAST TOLERANCE: the shards saw different dynamic behaviour, so the merged view "
          + "is not one execution; each point's own wait (post − pre) is still exact")
      + ". Which points came from which shard: " + parts.join(" · "));
  }
  // Rule 6: the exit store block's own cost sits beside the ratio chip.
  function exitBlockChip() {
    const xbc = M.exitBlockCost(S.DATA);
    if (!xbc) return null;
    return chip("", `exit block <b>${M.fmtCy(xbc.med)}</b> cy`,
      "median over warps of the exit store block (the hatched final slice): instrumentation time, "
      + "outside every warp's total");
  }
  function outputsChip() {
    const br = S.DATA.base_run || null;
    if (!(br && br.outputs_match != null)) return null;
    const n = br.outputs_compared;
    // outputs the base kernel's own two launches disagree on (a clock): named, never compared
    const unchecked = Array.isArray(br.outputs_unchecked) ? br.outputs_unchecked : [];
    const unverified = unchecked.length > 0 && br.outputs_verified === false;
    const matched = !unverified && br.outputs_match === true && Number.isSafeInteger(n) && n > 0;
    const failed = br.outputs_match === false;
    const partial = Array.isArray(br.outputs_partial) && br.outputs_partial.length > 0;
    const selected = Array.isArray(br.outputs_selected) && br.outputs_selected.length > 0;
    const skipped = unchecked.map((u) => u?.param ?? "?").join(", ");
    const face = failed ? "OUTPUTS DIFFER vs base"
      : unverified ? "outputs NOT verified: they vary run to run"
      : matched ? "outputs match base" + (selected ? " (selected elements)" : partial ? " (head only)" : "")
        + (unchecked.length ? ` except param ${esc(skipped)} (not checked)` : "")
      : br.outputs_match === true && n === 0 ? "no outputs compared" : "outputs unverified";
    const detail = (matched ? `${n} output-buffer comparison${sOf(n)}`
      + (partial ? "; some buffers compared by read-back head only, without a full digest" : "")
      + (selected ? "; " + br.outputs_selected.map((s) => `param ${s?.param ?? "?"}: indices `
          + `[${s?.indices ?? "?"}] checked; ${s?.excluded ?? "?"} elements excluded and unvalidated`)
        .join("; ") : "")
      : failed ? "the instrumented outputs differ from the uninstrumented base"
      : unverified ? "no output was checked against the base"
      : "no verified positive count of output-buffer comparisons")
      + (unchecked.length ? "; " + uncheckedWords(unchecked) : "");
    return chip(failed ? "kt-badchip" : unverified ? "kt-warnchip" : matched ? "kt-okchip" : "", face,
      detail + "; base and instrumented variants share one dispatch");
  }
  // Why each unchecked output was left out, with the base's own launch-to-launch difference.
  function uncheckedWords(unchecked) {
    const num = (v) => (typeof v === "number" ? Number(v.toPrecision(4)).toString() : "?");
    return "not checked, because the base kernel's own two launches differ on them beyond the "
      + "plan's tolerance (a run-to-run value such as a clock or latency sample): "
      + unchecked.map((u) => {
        const bs = (u && u.base_self) || {};
        const how = typeof bs.count === "number"
          ? `${bs.count} of ${bs.n ?? "?"} elements differ, max abs diff ${num(bs.max_abs)}`
          : bs.sha256_differs ? "their whole-buffer digests differ" : "they differ";
        return `param ${u?.param ?? "?"}: ${how} (atol ${num(u?.atol)}, rtol ${num(u?.rtol)})`;
      }).join("; ");
  }
  // A fold is a big edit to the picture, so the strip states it. A fold whose sides two
  // launches stamped is not a measured span, nor is the total.
  function foldChip() {
    const fd = S.MODEL.folds || null;
    if (!(fd && fd.count)) return null;
    const cross = S.MODEL.foldPlan
      .filter((f) => M.crossDelta(S.DATA, { shard: f.from }, { shard: f.to }, f.cy).residual > 0).length;
    return chip("kt-warnchip",
      `<b>${fd.count}</b> gap${sOf(fd.count)} folded (≈${M.fmtCy(fd.cycles)} cy${cross ? " ±" : ""})`,
      (cross ? cross + " of these break" + (cross === 1 ? " has" : "s have") + " a stamp from another "
        + "launch on one side, so its width carries that shard's residual and the total is not one "
        + "measured span. " : "")
      + "stretches where no warp took a stamp, drawn as fixed-width breaks"
      + (fd.mode === "last" ? "; loops=last never stamps the loop body itself" : "")
      + "; turn off 'fold gaps' for the true scale");
  }
  function hiddenChip() {
    if (!S.MODEL.hidden) return null;
    return chip("kt-warnchip", `+${M.plural(S.MODEL.hidden, "warp")} not drawn`,
      "Raise 'warps' or filter by SM; this redraws stored data, no new run");
  }
  // A zoomed axis still labelled in cycles reads as the whole kernel: state the window.
  function zoomChip() {
    if (!S.ZOOM) return null;
    const full = S.MODEL.span, { f0, f1 } = S.ZOOM, shown = (f1 - f0) * full;
    return chip("kt-warnchip", `zoom <b>${M.fmtCy(shown)}</b> of ${M.fmtCy(full)} cy`,
      "the axis is zoomed to " + M.fmtPct(f1 - f0) + " of its span, from " + M.fmtCy(f0 * full) + " to "
      + M.fmtCy(f1 * full) + " cycles; 'reset zoom' or 0 gives the whole span back");
  }
  // One bar per ranked wait, coloured by the producer's class. Bars scale to the top
  // wait, not the kernel, or a 2 % floor draws small and large waits alike; the first
  // iteration scales them too, since the cold first wait is often largest. `both` keeps
  // the median bar and lays the max over it as a hollow bar.
  function topWaitBarsHtml(tw) {
    const firstOf = (r) => M.loopOf(r.pt, M.perPointRow(S.DATA, r.pid))?.first ?? null;
    const rows = S.STAT === "max" ? tw.rows.slice().sort((a, b) => (b.max || 0) - (a.max || 0)) : tw.rows;
    const shown = (r) => (S.STAT === "max" && r.max != null ? r.max : r.median);
    const top = rows.reduce((a, r) => Math.max(a, shown(r) ?? 0, firstOf(r) ?? 0,
                                               S.STAT === "both" && r.max != null ? r.max : 0), 0);
    const pct = (v) => Math.max(1.5, top > 0 && v != null ? 100 * v / top : 0).toFixed(2);
    return rows.map((r) => topWaitRowHtml(r, firstOf(r), shown(r), pct)).join("");
  }
  function topWaitRowHtml(r, first, shown, pct) {
    const cls = M.pointClass(r.pt), both = S.STAT === "both" && r.max != null;
    const bar = (v, kind) => `<span class="kt-twbar${kind}" style="width:${pct(v)}%;`
      + `${kind ? "border-color" : "background"}:${classVar(cls)}"></span>`;
    const filled = bar(shown, "") + (both ? bar(r.max, " kt-twmax") : "");
    // First + last side by side: hollow is the first full iteration, filled the last firing.
    const track = first != null
      ? `<span class="kt-twtrack kt-twtrack2" title="Hollow = first full iteration, filled = last firing (`
        + `${S.STAT === "max" ? "max" : "median"} over warps${S.STAT === "both" ? "; dashed = its max" : ""}`
        + `)"`
        + ` data-tip="help">${bar(first, " kt-twfirst")}${filled}</span>`
      : `<span class="kt-twtrack">${filled}</span>`;
    const scopeTxt = r.wait_scope === "last_firing" ? "· last"
      : r.wait_scope === "retained_firings" ? "· retained" : r.share == null ? "" : M.fmtPct(r.share);
    const nums = first != null
      ? `first <b>${M.fmtCy(first)}</b> · last <b>${M.fmtCy(shown)}</b> cy`
        + (both ? ` · max <b>${M.fmtCy(r.max)}</b>` : "")
      : S.STAT === "max" ? `max <b>${M.fmtCy(shown)}</b> cy ${r.wait_scope ? scopeTxt : ""}`
      : both ? `<b>${M.fmtCy(r.median)}</b> · max <b>${M.fmtCy(r.max)}</b> cy ${scopeTxt}`
      : `<b>${M.fmtCy(r.median)}</b> cy ${scopeTxt}`;
    return `<div class="kt-twrow" data-pid="${esc(r.pid)}" role="button" tabindex="0"`
      + ` title="${esc(waitTip(r))}" data-tip="row">`
      + `<span class="kt-twname">${esc(M.waitName(r.pt))}${M.classTagsHtml(r.pt)}</span>${track}`
      + `<span class="kt-twnum">${nums}</span></div>`
      + groupSuffix(r.pt) + loopSuffix(r.pt) + itersHtml(r.pt, cls);
  }
  // The headline card: where the time went, as rows of waits (marks, top waits, blocks), what was not timed and
  // the loops, under a one-line summary that also holds the copy button. The kernel time, overhead, exit block,
  // warnings and measured share are the chips above it, so the card does not repeat them and stays at
  // most four or five rows.
  function cardHtml() {
    const c = cardOf();
    const cov = c.coverage || {};
    const hangRows = hangCardRows();
    const loops = loopCardRow();
    return `<details class="kt-cardfold"${S.CARDOPEN ? " open" : ""}>`
      + `<summary><b>${lifetimeOnly() ? "Warp lifetimes" : "where the time went"}</b>`
      + `<span class="kt-cardsumtxt">· ${cardSummary(c, cov)}</span>`
      + `<button type="button" class="kt-copybtn kt-cardcopy">copy summary</button></summary>`
      + `<div class="kt-card" data-kt="card"><div class="kt-cardcontent">`
      + (hangRows.length ? `<div class="kt-cardhangs">${hangRows.join("")}</div>` : "")
      + `<div class="kt-cardwaits">${cardWaitRows(c, cov).join("")}</div>`
      + (loops ? `<div class="kt-cardmetrics">${loops}</div>` : "") + `</div></div></details>`;
  }
  // One card row: its classes and attributes, a label, and the cells.
  const cardRow = (cls, attrs, lbl, cells) => `<div class="kt-cardrow${cls}"${attrs}>`
    + `<span class="kt-cardlbl">${esc(lbl)}</span>${cells}</div>`;
  const cardVal = (html, cls = "") => `<span class="kt-cardval${cls}">${html}</span>`;
  // Marks first (D2.4), then the top waits and the blocks; a lifetime capture has a
  // sample line, a capture with none of these says no wait was measured.
  function cardWaitRows(c, cov) {
    const mk = c.marks, blocks = c.blocks || [];
    const rows = (mk ? cardMarkRows(mk) : []).concat(c.top.map(cardTopRow), blocks.map(cardBlockRow));
    if (lifetimeOnly())
      rows.push(cardRow("", "", "sample", cardVal(
        `${M.plural(cov.warps ?? S.DATA.warps.length, "captured warp")} · entry → exit`)));
    else if (!c.top.length && !blocks.length
             && !(mk && (mk.intervals.length || mk.lone.length || mk.brackets.length)))
      rows.push(cardRow("", "", "waits", cardVal("no wait was measured on any warp")));
    // The points the plan left out (D7, D14.1, D18), with the plan's reasons: the capture says which points it
    // does not time and why, in one row whose tooltip lists each. A record's row counts from 0, and M.rowRef
    // numbers it as the SASS pane does.
    const plan = S.DATA.instrumentation_plan || {};
    const left = (Array.isArray(plan.not_timed) ? plan.not_timed : []).filter((r) => r && typeof r === "object")
      .map((r) => ({ where: (r.row != null ? M.rowRef(r.row) + " " : "") + (r.kind || "point")
                     + (r.pc ? " (" + r.pc + ")" : ""), why: r.why || "no reason given" }));
    if (left.length)
      rows.push(cardRow(" kt-cardnot kt-cardleft",
        ` title="${esc(left.map((r) => r.where + " is not timed: " + r.why).join("\n"))}"`, "not timed",
        `<span class="kt-cardname"><span>${esc(left[0].where)}${left.length > 1 ? ` +${left.length - 1}` : ""}</span></span>`
          + cardVal(esc(left[0].why), " kt-warn")));
    return rows;
  }
  // D2.4: intervals between consecutive marks, lone marks, each bracket's time, and
  // what was not timed. Only the first mark row carries the "marks" label.
  function cardMarkRows(mk) {
    const st = (x) => (x
      ? `<span class="kt-cardcy"><b>${M.fmtCy(x.med)}</b> cy</span><span class="kt-cardshare">median</span>`
        + `<span class="kt-cardn">${x.n != null ? "n " + x.n : ""}</span><span class="kt-cardlat">`
        + (x.p5 != null && x.p95 != null ? `p5–p95 <b>${M.fmtCy(x.p5)}</b>–<b>${M.fmtCy(x.p95)}</b>` : "")
        + `</span>`
      : `<span class="kt-cardcy">—</span><span class="kt-cardshare"></span>`
        + `<span class="kt-cardn"></span><span class="kt-cardlat"></span>`);
    const stTip = (x) => (x ? "median " + M.fmtCy(x.med) + " cy"
      + (x.p5 != null && x.p95 != null ? ", p5–p95 " + M.fmtCy(x.p5) + "–" + M.fmtCy(x.p95) : "")
      + (x.min != null && x.max != null ? ", min " + M.fmtCy(x.min) + ", max " + M.fmtCy(x.max) : "")
      + (x.n != null ? ", over " + M.plural(x.n, "warp") : "") : "not measured");
    const noteOf = (pid) => {
      const n = pid != null && pointById(pid) ? M.plainNote(pointById(pid).note).trim() : "";
      return n ? " · note: " + n : "";
    };
    let first = true;
    // A row a click pins: its mark (or point), title and label, then the name, numbers and tag.
    const row = (pinned, key, title, word, name, cells, tag, tier) => {
      const lbl = first ? word || "marks" : word || "";
      first = false;
      return `<div class="kt-cardrow kt-cardmark kt-cardtop${pinned ? " kt-pin" : ""}"${key} role="button" `
        + `tabindex="0" title="${esc(title)}"${tier ? ` data-tip="${tier}"` : ""}><span class="kt-cardlbl">${esc(lbl)}</span>`
        + `<span class="kt-cardname">${name}</span>${cells}<span class="kt-cardtag">${tag}</span></div>`;
    };
    const pinM = (name) => !!(S.PIN && S.PIN.mark === name);
    const markAttr = (name) => ` data-mark="${esc(name)}"`;
    const out = mk.intervals.map((iv) => row(pinM(iv.to), markAttr(iv.to),
      M.markLabel(iv.from) + " → " + M.markLabel(iv.to) + ": " + stTip(iv.cycles) + (iv.same_launch ? ""
        : "; the two marks are stamped in two launches, so the anchor drift is in it"), "",
      `<span><span class="kt-cmk">${esc(M.markLabel(iv.from))}</span> → `
        + `<span class="kt-cmk">${esc(M.markLabel(iv.to))}</span></span>`,
      st(iv.cycles), iv.same_launch ? "" : "2 launches", iv.same_launch ? "row" : ""));
    mk.lone.forEach((r) => out.push(row(pinM(r.name), markAttr(r.name),
      M.markLabel(r.name) + " · " + M.markWhere(r) + " · arrival after the warp's own entry: "
        + stTip(r.arrival), "",
      `<span><span class="kt-cmk">${esc(M.markLabel(r.name))}</span> `
        + `<span class="kt-cardwhere">after entry</span></span>`,
      st(r.arrival), r.scope === "last_firing" ? "last firing" : "")));
    // A bracket that starts on a wait's row says so in its note (B4).
    mk.brackets.forEach((r) => out.push(row(r.point != null && S.PIN && !S.PIN.mark && S.PIN.pid === r.point,
      r.point != null ? ` data-pid="${r.point}"` : "",
      M.markLabel(r.name, M.BRACKET_KIND) + " · " + M.markWhere(r) + " · " + stTip(r.cycles)
        + " · from before its first row to after its last, the timers' own cycles taken out"
        + (r.scope === "last_firing" ? " · in a loop: the last iteration" : "") + noteOf(r.point),
      "bracket", `<i class="kt-cardsw kt-cardsw-bracket"></i><span>${esc(r.name)} `
        + `<span class="kt-cardwhere">${esc(M.markWhere(r))}</span></span>`,
      st(r.cycles), r.scope === "last_firing" ? "last iteration" : "")));
    mk.untimed.forEach((r) => {
      const why = r.why || "no reason given";
      out.push(`<div class="kt-cardrow kt-cardmark kt-cardnot" title="${esc(M.markLabel(r.name, r.kind)
          + " is not timed: " + why)}"><span class="kt-cardlbl">${esc(first ? "marks" : "")}</span>`
        + `<span class="kt-cardname"><span>◇ ${esc(r.name)}</span></span>`
        + cardVal(`not timed: ${esc(why)}`, " kt-warn") + `</div>`);
      first = false;
    });
    return out;
  }
  function cardTopRow(t) {
    const tip = [t.name,
      "median " + M.fmtCy(t.med) + " cy over " + (t.n == null ? "the measured" : t.n) + " "
        + M.nUnit(t.scope, t.n == null ? 2 : t.n),
      t.share != null ? M.fmtPct(t.share) + " of the median warp" : null,
      t.scope ? "sample: " + M.scopeShort(t.scope) + " (not a loop share)" : null,
      t.stats && t.stats.p5 != null
        ? t.stats.spread + " " + M.fmtCy(t.stats.p5) + "–" + M.fmtCy(t.stats.p95) + " cy" : null,
      t.latency ? "latency: exposed " + M.fmtCy(t.latency.exposed) + " · total " + M.fmtCy(t.latency.total)
        + " · hidden " + M.fmtCy(t.latency.hidden) + " cy" : null,
      "waiting on " + M.classLabel(t.cls)].filter(Boolean).join(" · ");
    const tier = M.shareTier(t.share);
    const shareTip = t.share != null ? "Share of the median warp's time"
      : t.scope ? esc("One firing per warp (" + M.scopeShort(t.scope) + "), not a loop share") : "";
    return `<div class="kt-cardrow kt-cardtop${S.PIN && S.PIN.pid === t.pid ? " kt-pin" : ""}" `
      + `data-pid="${esc(t.pid)}" role="button" tabindex="0" title="${esc(tip)}" data-tip="row">`
      + `<span class="kt-cardlbl">wait ${t.rank}</span>`
      + `<span class="kt-cardname"><i class="kt-cardsw" style="background:${classVar(t.cls)}"></i>`
      + `<span>${esc(t.name)}</span></span><span class="kt-cardcy"><b>${M.fmtCy(t.med)}</b> cy</span>`
      + `<span class="kt-cardshare${tier != null ? " kt-share" + tier : ""}" title="${shareTip}"`
      + `${t.share != null || t.scope ? ' data-tip="help"' : ""}>${t.share != null ? M.fmtPct(t.share)
          : t.scope === "last_firing" ? "last" : t.scope === "retained_firings" ? "ring" : "—"}</span>`
      + `<span class="kt-cardn" title="${t.n != null ? esc("n = " + t.n + " " + M.nUnit(t.scope, t.n)) : ""}`
      + `">${t.n != null ? "n " + t.n : ""}</span>`
      + (t.latency ? `<span class="kt-cardlat" title="Total: producer issue to wait end; hidden: the part `
          + `the schedule covered" data-tip="help">total <b>${M.fmtCy(t.latency.total)}</b> · hidden `
          + `${M.fmtCy(t.latency.hidden)}</span>` : "")
      + `<span class="kt-cardtag" data-slot="class">${t.tag ? esc(t.tag) : ""}</span>`
      + `${cardWarnChip(t.pid)}</div>`;
  }
  function cardBlockRow(b) {
    const tip = b.med == null ? b.name + ": not timed — " + b.why
      : b.name + " · median " + M.fmtCy(b.med) + " cy, min " + M.fmtCy(b.min) + ", max " + M.fmtCy(b.max)
        + " over " + b.n + " " + M.nUnit(null, b.n) + (b.scope ? " (" + M.scopeShort(b.scope) + ")" : "")
        + " · the block's first row to the slot after its last, the timers' own cycles taken out";
    const pin = b.pid != null && b.pt;
    return cardRow(` kt-cardblock${pin ? " kt-cardtop" : ""}${b.med == null ? " kt-cardnot" : ""}`
        + `${pin && S.PIN && S.PIN.pid === b.pid ? " kt-pin" : ""}`,
      `${pin ? ` data-pid="${esc(b.pid)}" role="button" tabindex="0"` : ""} title="${esc(tip)}"`, "block",
      `<span class="kt-cardname"><i class="kt-cardsw kt-cardsw-block"></i><span>${esc(b.name)}</span></span>`
      + (b.med == null ? cardVal(`not timed: ${esc(b.why)}`, " kt-warn")
        : `<span class="kt-cardcy"><b>${M.fmtCy(b.med)}</b> cy</span>`
          + `<span class="kt-cardshare">${b.scope === "last_firing" ? "last" : "median"}</span>`
          + `<span class="kt-cardn">${b.n != null ? "n " + b.n : ""}</span>`
          + `<span class="kt-cardlat">min <b>${M.fmtCy(b.min)}</b> · max <b>${M.fmtCy(b.max)}</b></span>`));
  }
  // D8 THE LOOP CLOCK on the card, so a reader finds it, in one row: per loop that draws a box, the iteration
  // count, how long the iterations before the last took and the cycles per iteration, each the median over the
  // warps that draw one; a capture with loop points and no box says why. Then, whenever a loop clock was placed
  // or refused, its registers and each refused loop's cause (less the one the box's words already give). Past two
  // refused loops it says how many: a megakernel's 21 causes filled more than a screen and pushed the timeline off
  // the page, and the notes fold under the card names each of them.
  // Each fact moves to the next line whole (kttips.js .kt-fact), so a narrow column breaks the row between facts.
  function loopCardRow() {
    const K = S.DATA, why = M.loopBoxWhy(K), lc = M.loopClocksOf(K), ghz = M.clockGhz(K);
    const tip = ` title="${esc("The loop clock (D8, loops \"last iteration\"): the clock just before each warp's last "
      + "entry into the loop and its iteration count. The Warp timeline draws them as a blue box per warp; hover "
      + "one to light its last iteration.")}" data-tip="help"`;
    if (lc.clocks.length > 2) return cardRow(" kt-cardloop", tip, "loops", loopTableHtml(M.loopTable(K), ghz));
    const boxes = why ? [`no loop box: ${esc(why)}`] : M.loopBoxStats(K).flatMap((st) => [
      `${esc("loop " + (st.header_row != null ? M.rowRef(st.header_row) : st.header_pc || ""))}: `
        + `<b>${esc(M.fmtCy(st.n))}</b> iterations`,
      `first ${esc(M.fmtCy(st.n - 1))} took <b>${esc(M.fmtCy(st.cy))} cy</b>`
        + (ghz ? ` (${esc(M.fmtNs(st.cy / ghz))})` : ""),
      `about ${esc(M.fmtCy(st.per))} cy each` + (st.store ? `, with ${loopStoreHtml(st.store)}` : ""),
      st.warps > 1 ? `median of ${M.plural(st.warps, "warp")}` : "1 warp"]);
    const off = lc.off.map(M.loopClockOffText);
    // where no loop has a box, those words may already give the first refusal and how many more there are
    const refused = why && off.some((t) => why.startsWith(t)) ? [] : off.length <= 2 ? off
      : [`${off.length} loops have no loop clock (the notes below say why)`];
    const facts = boxes.concat([M.loopClockRegsText(lc), ...refused].filter(Boolean).map(esc));
    return facts.length ? cardRow(" kt-cardloop", tip, "loops",
      cardVal(facts.map((x) => `<span class="kt-fact">${x}</span>`).join(" · "))) : "";
  }
  // What a loop that stores its count in every pass pays for the count, beside the pass time that holds it.
  function loopStoreHtml(cy) {
    return `<span class="kt-loopstore" title="${esc("This capture stores the loop's count in every pass, which "
      + "takes at least this many cycles of the pass time shown. The stamps of the waits inside the loop come on "
      + "top, so the kernel alone runs the pass faster.")}" `
      + `data-tip="help">≥ ${esc(M.fmtCy(cy))} cy to count</span>`;
  }
  // A capture that slowed the whole kernel slowed its loops' passes: said over the table, because no loop's own
  // share of it was measured (a warp-specialized kernel's Direct capture took 1.46 times the kernel's time).
  // The ratio is the in-body one: a warp's time from its entry stamp to its exit stamp, against the duration
  // control's, the same kernel with only those two stamps, run in the same dispatch.
  function loopSlowHtml() {
    const ov = M.overheadOf(S.DATA);
    if (!ov || !(ov.ratio > 1.05)) return "";
    const x = ov.ratio.toFixed(2);
    return ` · <span class="kt-warn" title="${esc(`From entry to exit a warp took ${x} times as long as in the `
      + "same kernel with only its entry and exit stamped, run in the same dispatch. The times below include that, "
      + "most of all in a loop with many waits and many passes. The pass counts do not change.")}" `
      + `data-tip="help">times include the capture's ×${x}</span>`;
  }
  // The loops of a kernel with many, one line each and the longest first: how often it went round, how long a
  // pass took, and where one of the two is missing, why.
  function loopTableHtml(rows, ghz) {
    const t = (cy) => `<span class="kt-loopfig">${esc(M.fmtCy(cy))} cy</span>`
      + (ghz ? ` <span class="kt-loopns">${esc(M.fmtNs(cy / ghz))}</span>` : "");
    const counted = rows.filter((r) => r.n != null).length, off = rows.length - counted;
    return cardVal(`<span class="kt-looplead">${M.plural(counted, "loop")} counted`
      + (off ? `, ${off} not` : "") + ` · medians over the warps that entered each${loopSlowHtml()}</span>`
      + `<div class="kt-looptable"><table><thead><tr><th>loop at</th>`
      + `<th title="How often the warp went round in its last entry. A pass that a break ended counts; one that only ran `
      + `the exit test does not." data-tip="help">passes</th>`
      + `<th title="From the loop's entry to the start of its last pass" data-tip="help">time</th>`
      + `<th title="The time column over the passes before the last" data-tip="help">per pass</th></tr></thead><tbody>`
      + rows.map((r) => `<tr><td>${esc(r.at)}</td>`
        + `<td title="${esc(M.plural(r.warps, "warp") + (r.once ? `; ${r.once} more went round at most once` : "")
          + (r.nobox ? `; ${r.nobox} more went round twice or more and kept no stamp that ends a pass time` : ""))}">`
        + `${r.n == null ? "?" : esc(M.fmtCy(r.n))}</td>`
        + (r.why ? `<td colspan="2" class="kt-loopwhynot">${esc(M.plainNote(r.why))}</td>`
          : `<td>${t(r.cy)}</td><td>${t(r.per)}${r.store ? ` ${loopStoreHtml(r.store)}` : ""}</td>`)
        + `</tr>`).join("") + `</tbody></table></div>`);
  }
  // The closed card's one line: the hang verdict, the longest bracket, the mark span, the top wait and up to
  // three blocks (the kernel time, overhead and warnings are the chips beside it). A block the capture owed and
  // did not time is never left out.
  function cardSummary(c, cov) {
    const mk = c.marks, blocks = c.blocks || [], t1 = c.top[0];
    const hs = S.DATA.capture_mode === "hang" && S.DATA.hang;
    const timedBlocks = blocks.filter((b) => b.med != null);
    const untimed = blocks.length - timedBlocks.length;
    const brk = mk ? mk.brackets.slice().sort((a, b) => b.cycles.med - a.cycles.med) : [];
    const msp = mk ? M.markSpan(S.DATA, S.DOMS) : null;
    const m1 = mk && !msp ? mk.lone[0] || null : null;
    const plan = S.DATA.instrumentation_plan || {};
    const left = (Array.isArray(plan.not_timed) ? plan.not_timed : []).filter((r) => r && typeof r === "object").length;
    const nt = mk ? [["mark", mk.untimed.filter((r) => r.kind !== M.BRACKET_KIND).length],
                     ["bracket", mk.untimed.filter((r) => r.kind === M.BRACKET_KIND).length]]
      .filter((x) => x[1]).map((x) => M.plural(x[1], x[0])).join(", ") : "";
    return [
      hs && hs.verdict !== "completed" ? `<b class="kt-bad">${esc(String(hs.verdict).toUpperCase())}</b>`
        : null,
      brk.length ? `${esc(M.markLabel(brk[0].name, M.BRACKET_KIND))} <b>${M.fmtCy(brk[0].cycles.med)}</b> cy`
        + (brk.length > 1 ? ` +${brk.length - 1}` : "") : null,
      msp ? `⚑ ${esc(msp.from)}→${esc(msp.to)} <b>${M.fmtCy(msp.med)}</b> cy`
        + (!(msp.residual > 0) ? "" : msp.reliable === false ? ` <span class="kt-warn">unreliable</span>`
          : ` ±${M.fmtCy(msp.residual)}`) : null,
      m1 ? `${esc(M.markLabel(m1.name))} <b>${M.fmtCy(m1.arrival.med)}</b> cy after entry` : null,
      nt ? `<span class="kt-warn">${esc(nt)} not timed</span>` : null,
      left ? `<span class="kt-warn">${M.plural(left, "point")} not timed</span>` : null,
      t1 ? `wait 1 ${esc(t1.name)} <b>${M.fmtCy(t1.med)}</b> cy`
          + (t1.share != null ? ` ${M.fmtPct(t1.share)}` : "")
        : lifetimeOnly() ? M.plural(cov.warps ?? S.DATA.warps.length, "captured warp")
        : blocks.length || brk.length || msp || m1 ? null : "no wait measured",
      ...timedBlocks.slice(0, 3).map((b) => `${esc(b.name.replace(/ \(lines [^)]*\)$/, ""))} `
        + `<b>${M.fmtCy(b.med)}</b> cy (${M.fmtCy(b.min)}–${M.fmtCy(b.max)})`),
      timedBlocks.length > 3 ? `+${M.plural(timedBlocks.length - 3, "block")}` : null,
      untimed ? `<span class="kt-warn">${M.plural(untimed, "block")} not timed</span>` : null,
    ].filter(Boolean).join(" · ");
  }
  // D15: one row per group of warps that ended in the same place (stuck in a wait,
  // or spinning), then the EXITs whose leaving lanes are not counted.
  function hangCardRows() {
    const h = S.DATA.capture_mode === "hang" && S.DATA.hang;
    if (!h) return [];
    const spin = (g) => g.state === "progressing";
    // A wait with no post stamp: where these warps were last seen, not where they are.
    const verb = (g) => (g.past_unknown ? (spin(g) ? "spinning at or after" : "stuck at or after")
      : spin(g) ? "spinning at" : g.in_wait ? "stuck in" : "last seen at");
    // A group has its own note only when a stored capture kept too few warps to re-read.
    const noteOf = (g) => {
      if (!g.pc && g.note) return String(g.note);
      if (!g.past_unknown) return "";
      const w = (S.DATA.warps || []).find((x) => x && x.waiting_in && x.waiting_in.pid === g.pid
        && x.waiting_in.past_unknown && x.waiting_in.note);
      return w ? String(w.waiting_in.note) : g.note ? String(g.note)
        : "the last stamp is a wait with no post stamp, so these warps may be past it";
    };
    const exits = (pcs) => (!pcs || !pcs.length ? "an EXIT"
      : pcs.length === 1 ? "EXIT at " + pcs[0] : "EXITs at " + pcs.join(", "));
    const out = (h.groups || []).slice(0, 6).map((g) => {
      const click = g.pid != null, note = noteOf(g);
      const pinned = click && S.PIN && S.PIN.pid === g.pid;
      return cardRow(` kt-cardhang${click ? " kt-cardtop" : ""}${pinned ? " kt-pin" : ""}`,
        (click ? ` data-pid="${esc(g.pid)}" role="button" tabindex="0"` : "")
          + ` title="${esc((g.text || "") + (g.pc ? " at " + g.pc : "") + (note ? " · " + note : ""))}"`,
        spin(g) ? "spin" : "hang",
        cardVal(`<b class="${spin(g) ? "kt-warn" : "kt-bad"}">${esc(M.plural(g.warps, "warp"))}</b> `
          + (g.pc ? `${verb(g)} ${esc(g.kind || "")} <code>${esc(M.hangPc(S.DATA, g))}</code> ${esc(g.text || "")}`
            : esc(M.hangWhere(g, h)))
          + (g.lanes_left ? ` · ${esc(g.lanes_left)} of their ${esc(M.plural(g.lanes_launched, "lane"))} left `
            + `through ${esc(exits(g.left_exits))}` : "")));
    });
    if ((h.groups || []).length > 6)
      out.push(cardRow("", "", "", cardVal(`and ${(h.groups.length - 6)} more group(s)`)));
    (h.uncounted_exits || []).forEach((u) => out.push(cardRow("", ` title="${esc(u.why || "")}"`, "lanes",
      cardVal(`not counted: lanes that leave through EXIT <code>${esc(u.pc)}</code> (${esc(u.why || "")})`,
              " kt-warn"))));
    const st = h.states || {};
    const parts = ["stuck", "progressing", "exited", "never_started"].filter((k) => st[k])
      .map((k) => `${st[k]} ${k.replace("_", " ")}`);
    out.push(cardRow("", ` title="stuck: nothing it stored changed between the live reads; progressing: its `
        + `stamps still moved; never started: no CTA slot for it before the hang" data-tip="help"`, "warps",
      cardVal(esc(parts.join(" · ") || "none")
        + (h.live_reads != null ? ` · ${esc(M.plural(h.live_reads, "live read"))}` : ""))));
    return out;
  }
  function hangWarp(slot) {
    if (!S.DATA || S.DATA.capture_mode !== "hang") return null;
    if (HANGWARPS_OF !== S.DATA) {
      HANGWARPS = new Map((S.DATA.warps || []).map((w) => [w.slot, w]));
      HANGWARPS_OF = S.DATA;
    }
    return HANGWARPS.get(slot) || null;
  }
  function cardWarnChip(pid) {
    const ws = pointWarningsOf().get(pid);
    if (!ws || !ws.length) return "";
    return `<span class="kt-cardwref" title="${esc(M.pointWarnText(ws) + "\n"
        + ws.map((w) => "• " + M.plainNote(w.text)).join("\n"))}">&#9888;${ws.length}</span>`;
  }
  // The engine's own warnings, folded. The closed line is the verdict: the warnings that block precision, by
  // their titles, then how many cost cycles and how many notes the fold holds. A megakernel's capture has a
  // thousand notes (a point left out, a producer not attributed) and two warnings that matter, and "1,017 engine
  // warnings in 10 groups" read as noise. Inside, a group that blocks precision comes first
  // and is open until the person closes it.
  function warningsHtml() {
    const W = M.warningGroups(S.DATA);
    if (!W.total) return "";
    const sevKey = (s) => ({ "blocks precision": "precision", "costs cycles": "cycles" }[s] || "info");
    const count = (n) => n.toLocaleString("en-US");
    // an older capture's warnings have no severity, and one of them may block precision
    const sevTxt = !W.coded ? "" : M.SEVERITIES.filter((s) => W.bySev[s])
      .map((s) => `<span class="kt-wsev kt-wsev-${sevKey(s)}">${count(W.bySev[s])} ${esc(s)}</span>`).join("");
    const block = W.bySev["blocks precision"], cost = W.bySev["costs cycles"], notes = W.bySev.informational;
    const verdict = !W.coded ? `&#9888; ${count(W.total)} ${M.pluralNoun(W.total, "warning")}, not classified` : [
      block && `<b class="kt-wblock">&#9888; ${count(block)} ${block === 1 ? "warning blocks" : "warnings block"} `
        + `precision</b>: ${W.groups.filter((g) => g.sevKey === "precision").map((g) => esc(g.title)).join("; ")}`,
      cost && `&#9888; ${count(cost)} ${cost === 1 ? "warning costs" : "warnings cost"} cycles`,
      notes && `<span class="kt-wnotes">${count(notes)} ${M.pluralNoun(notes, "note")}</span>`,
    ].filter(Boolean).join(" · ");
    const open = (g) => S.warnGroupsOpen.has(g.code)
      || (g.sevKey === "precision" && !S.warnGroupsClosed.has(g.code));
    const groups = W.groups.map((g) =>
      `<details class="kt-wgroup kt-wg-${g.sevKey}" data-code="${esc(g.code)}"`
      + `${open(g) ? " open" : ""}><summary><b>${esc(g.title)}</b> `
      + `<span class="kt-wcount">×${g.count}</span>`
      + (W.coded ? ` <span class="kt-wsev kt-wsev-${g.sevKey}">${esc(g.severity)}</span>` : "") + `</summary>`
      + `${g.action ? `<div class="kt-waction">${esc(M.plainNote(g.action))}</div>` : ""}`
      + `<ul>${(g.items || g.texts.map((t) => ({ text: t }))).map(warnItemHtml).join("")}`
      + (g.code === "registers" ? loopClockNoteHtml() : "") + `</ul>`
      + `</details>`).join("");
    return `<details class="kt-warns${block || cost || !W.coded ? "" : " kt-warns-notes"}"${S.warnsOpen ? " open" : ""}>`
      + `<summary>${verdict}</summary><div class="kt-wsum">${sevTxt}</div>${groups}</details>`;
  }
  // The register note's loop clock lines (D8): what the clock's registers hold ("2 uniform registers hold
  // the loop's start clock (UR78) and iteration count (UR77)"), and each loop whose clock was refused, by
  // its loop_clock_off sentence's cause.
  function loopClockNoteHtml() {
    const lc = M.loopClocksOf(S.DATA), regs = M.loopClockRegsText(lc);
    return (regs ? `<li class="kt-wi kt-wloopclock">${esc(regs)}</li>` : "")
      + lc.off.map((t) => `<li class="kt-wi kt-wloopclock kt-wloopoff">`
        + `${esc(M.plainNote(M.loopClockOffText(t)))}</li>`).join("");
  }
  function warnItemHtml(it) {
    const pids = (it.pids || []), known = dataPoints();
    const chips = pids.map((pid) => known.has(pid)
      ? `<button type="button" class="kt-wpt" data-pid="${esc(pid)}" title="${esc(
            "point " + pid + ": " + M.waitName(pointById(pid) || known.get(pid)))}">`
        + `point ${esc(pid)}</button>`
      : `<span class="kt-wpt kt-wpt-none" title="this point is not in the capture `
        + `(an anchor, or a point that was left out)">point ${esc(pid)}</span>`);
    const tag = (word, list, suffix = "") => `<span class="kt-wsh">${word}${sOf(list.length)} `
      + `${esc(list.join(", "))}${suffix}</span>`;
    const tags = [];
    const shards = it.shards && it.shards.length ? it.shards : (it.shard != null ? [it.shard] : []);
    if (shards.length) tags.push(tag("shard", shards));
    if (it.warps && it.warps.length) tags.push(tag("warp", it.warps));
    // As the SASS pane's # column numbers rows; the provenance's rows are 0-based.
    if (!pids.length && it.rows && it.rows.length)
      tags.push(tag("row", it.rows.map(M.rowRef),
                    it.pcs && it.pcs.length ? " (" + esc(it.pcs.join(", ")) + ")" : ""));
    return `<li class="kt-wi" data-pids="${esc(pids.join(","))}">${esc(M.plainNote(it.text))}`
      + chips.join("") + tags.join("") + `</li>`;
  }
  // D11 warp groups: the same wait over the early and late warps; "" without group numbers.
  function groupSuffix(pt) {
    const g = M.perPointRow(S.DATA, pt.id)?.groups;
    if (!g) return "";
    const one = (t) => (g[t] && g[t].med != null
      ? `<b>${M.fmtCy(g[t].med)}</b> cy over ${esc(g[t].n)} ${t}` : `no ${t} warp fired`);
    return `<div class="kt-twgroups" title="This wait's median over the early and the late warps; the bar `
      + `above is over every warp" data-tip="help">early ${one("early")} · late ${one("late")}</div>`;
  }
  function loopSuffix(pt) {
    const lp = M.loopOf(pt, M.perPointRow(S.DATA, pt && pt.id));
    const short = M.loopShort(lp);
    return short ? `<div class="kt-twloop" title="${esc(KtPanel.loopTip(lp))}"${KtPanel.loopTier(lp)}>`
      + `${esc(short)}</div>` : "";
  }
  function itersHtml(pt, cls) {
    const it = M.ringIterations(S.DATA, pt);
    const known = it ? it.values.filter((v) => v != null) : [];
    if (!known.length) return "";
    const hi = Math.max(...known) || 1;
    const BW = 5, GAP = 1, H = 12;
    // data-t: a click on one bar scrubs the canvas to that firing; a firing with no number (a
    // saturated wait) keeps its place as a gap
    const bars = it.values.map((v, i) => {
      if (v == null) return "";
      const h = Math.max(1, Math.round(H * (v / hi)));
      return `<rect class="kt-c-${cls}" data-t="${i}" x="${i * (BW + GAP)}" y="${H - h}" width="${BW}" `
        + `height="${h}"/>`;
    }).join("");
    const tip = ["Retained firing medians, oldest first; click to select",
      it.firings == null ? null : M.plural(it.firings, "firing") + " per warp",
      "kept " + it.size + (it.smem && it.slots != null ? " in " + it.slots + " shared batch slots" : ""),
      it.wrapped ? "earlier firings overwritten" : null, it.layout === "pre-post" ? "waits" : "stamps"].filter(Boolean).join(" · ");
    return `<div class="kt-iters" data-pid="${esc(pt.id)}" title="${esc(tip)}"><span>per firing</span>`
      + `<svg class="kt-spark" width="${it.values.length * (BW + GAP)}" height="${H}" role="img" `
      + `aria-label="retained firing medians">${bars}</svg>`
      + `<span class="kt-itnum"><b>${M.fmtCy(it.firings)}</b> firings`
      + `${it.wrapped ? ", last " + it.size + " kept" : ""}`
      + `${it.smem && it.slots ? " · " + it.slots + " shared batch slots" : ""}</span></div>`;
  }
  // `help`: the tip defines the chip; without it the tip is this capture's state.
  function chip(cls, html, tip, help) {
    return `<span class="kt-chip ${cls}" title="${esc(tip || "")}"${help ? ' data-tip="help"' : ""}>`
      + `${html}</span>`;
  }
  function topLine(tw, cov) {
    const r = tw.rows[0];
    if (!r) return "no wait was measured on any warp"
      + (cov.points ? " (" + M.plural(cov.points, "point") + " captured)" : "");
    const wc = waitCovOf();
    const stat = S.STAT === "max" ? "max" : "median";
    const sample = r.wait_scope === "last_firing" ? "last-firing " + stat
      : r.wait_scope === "retained_firings" ? "retained-firing " + stat : stat;
    const v = S.STAT === "max" && r.max != null ? r.max : r.median;
    return M.waitName(r.pt) + " — " + sample + " " + M.fmtCy(v) + " cy"
      + (r.share == null ? "" : ", " + M.fmtPct(r.share) + " of the median warp")
      + " (" + wc.measured + " of " + M.plural(wc.planned, "wait point") + " measured)";
  }
  function waitTip(r) {
    const prods = r.pt.producers || [];
    return [M.waitName(r.pt),
      M.pointClasses(r.pt).length ? "class " + M.pointClasses(r.pt).join(", ") : null,
      S.STAT === "max" ? "bar length compares the highest measured waits"
        : "bar length compares the displayed wait medians",
      r.wait_scope === "last_firing" ? "last firing per warp, not total loop wait or loop share"
        : r.wait_scope === "retained_firings"
          ? "retained ring firings only, not total loop wait or loop share" : null,
      "median " + M.fmtCy(r.median) + " cy over "
        + (r.n == null ? "the measurements" : M.plural(r.n, "measurement")),
      r.max != null ? "max " + M.fmtCy(r.max) + " cy: the highest wait any one measurement saw" : null,
      r.share == null ? null : M.fmtPct(r.share) + " of the median warp span",
      ...prods.slice(0, 3).map((p) => (prods.length > 1 ? "candidate producer " : "producer ")
        + (M.instructionRef(p) || "?") + " " + (p.text || "")
        + (M.producerLine(p) ? " (" + M.producerLine(p) + ")" : "")),
      prods.length > 3 ? "all " + prods.length + " candidates in point details" : null]
      .filter(Boolean).join(" · ");
  }
  // Folded by default: permanent chrome carries only what a user acts on (docs/WEBUI_MAP.md).
  const LEGEND_SHAPES = { mark: "marks", bracket: "brackets", block: "SASS blocks" };
  const legendKeyKnown = (k) => M.LAT_CLASSES.indexOf(k) >= 0 || k in LEGEND_SHAPES;
  // One toggle per colour the capture painted, then the shapes. Hiding is a view
  // setting: the strip, card and SASS gutter keep every number.
  function legendKeyHtml() {
    const tog = (key, sw, label, extra, title, n) => {
      const on = !S.HIDE.has(key);
      return `<button type="button" class="kt-lgtog${on ? "" : " kt-lgoff"}" data-lgkey="${esc(key)}" `
        + `aria-pressed="${on ? "true" : "false"}" title="${esc(title + (on
            ? " · click to hide them (view only)" : " · hidden: click to draw them again"))}">`
        + `${sw}<span class="kt-lgname">${esc(label)}</span>`
        + (extra ? `<span class="kt-lgcls">${esc(extra)}</span>` : "")
        + (n != null ? `<span class="kt-lgn">${n}</span>` : "") + `</button>`;
    };
    const rows = M.legendClasses(S.DATA);
    const here = rows.filter((r) => r.waits > 0);
    const absent = rows.filter((r) => r.waits === 0).map((r) => r.label);
    const pts = M.pointsOf(S.DATA);
    const nb = pts.filter(M.isBlock).length, nk = pts.filter(M.isBracket).length;
    const nm = M.marksOf(S.DATA).length;
    const shape = (n, key, label, extra, title) =>
      (n ? tog(key, `<i class="kt-sw kt-sw-${key}"></i>`, label, extra, title, n) : "");
    return `<div class="kt-lgkey" role="group" aria-label="Legend: click a class to hide or show its bands">`
      + (here.length ? `<span class="kt-lghead">colour = the wait's worst producer (its SASS gutter cell is `
        + `the same colour)</span>` : "")
      + here.map((r) => tog(r.cls, `<i class="kt-sw" style="background:${classVar(r.cls)}"></i>`,
          r.label, r.classes.join(", "),
          "Waits whose worst producer is " + r.label + (r.classes.length
            ? "; they wait on " + r.classes.join(", ") : ""), r.waits)).join("")
      + shape(nm, "mark", "mark", "tick at arrival",
              "Marks: a tick on each warp's row where it reached the mark")
      + shape(nk, "bracket", "bracket", "solid outline",
              "Brackets: from before their first row to after their last")
      + shape(nb, "block", "SASS block", "dashed outline",
              "SASS blocks: first row to the slot after the last; the waits inside draw over them")
      + (here.length && absent.length
        ? `<span class="kt-lgabsent">not in this capture: ${esc(absent.join(" · "))}</span>` : "") + `</div>`;
  }
  // The legend's loop lines. First-iteration bands exist only in captures stored before first + last
  // was removed, and the loop box only where a row draws one.
  function loopLines(m) {
    const oldStats = M.loopMode(S.DATA) === "stats";
    return ["↺ last: last firing · ring, immediate: retained ring firings"
        + (oldStats ? " · this older first + last capture: first full iteration + last firing" : ""),
      (oldStats ? `<i class="kt-sw kt-firstsw"></i>hollow band: first full iteration · ` : "")
        + "filled: last firing · light fill: retained ring firing",
      `<i class="kt-sw kt-xbsw"></i>hatched exit: stamp-store instrumentation, excluded from kernel time.`]
      .concat(m.loopBox ? [`<i class="kt-sw kt-loopsw"></i>blue box: a loop's iterations before its last one, `
        + "from the clock before the loop; hover it to light and bracket the last iteration."] : []);
  }
  function legendHtml() {
    const m = S.MODEL, ungrouped = m.groups.some((g) => g.ungrouped);
    const domains = m.groupsHidden ? `${m.groupsHidden} SM domain${sOf(m.groupsHidden)} hidden by the `
      + `${m.rows}-warp display limit. Raise <b>warps</b> or choose an <b>SM</b>.` : "";
    // A hidden class stays said while the legend is folded: a hidden band must never read as "no such wait".
    const off = [...S.HIDE].filter(legendKeyKnown)
      .map((k) => (k in LEGEND_SHAPES ? LEGEND_SHAPES[k] : M.classLabel(k)));
    const hid = off.length ? `<span class="kt-lghid"><b>hidden:</b> ${esc(off.join(", "))} `
      + `<button type="button" class="kt-zoombtn kt-lgshowall">show all</button></span>` : "";
    const x = m.base === "absolute" ? "x = cycles on the shared global time base"
      : m.base === "warp" && ungrouped ? "x = cycles from each warp's own entry"
      : m.base === "warp" ? "x = cycles from each SM's first stamp, on that SM's clock; one scale for every SM"
      : "x = cycles from the selected " + esc(m.base) + " origin";
    const lines = [`rows = warps, ${ungrouped ? "SM shown on each row" : "grouped by SM"} · ${x}`,
      "SASS intensity = relative wait median; ▲ = producer.",
      "Hover: inspect. Click: pin. Esc: release. Drag: zoom. Shift-drag: pan. Ctrl/⌘+wheel: zoom.",
      "W/S or +/−: zoom · A/D: pan · ←/→: the open tip's previous / next item, else pan · 0: reset · F: fit "
        + "· N/P: waits · Shift+N/P: marks/blocks · C: copy",
      "Hatched gaps fold unstamped cycles; turn off Fold gaps for true scale.",
      `<i class="kt-sw kt-hollow"></i>unfired: no timestamp; shown off the axis.`].concat(loopLines(m));
    return `<details class="lg-fold kt-footer"${S.legendOpen ? " open" : ""}><summary>`
      + `<span class="kt-displaynote">${hid}${domains}</span><span class="kt-legend-toggle">legend</span>`
      + `</summary><div class="kt-legend">${legendKeyHtml()}`
      + `${lines.map((l) => `<span class="kt-lg">${l}</span>`).join("")}</div></details>`;
  }
  function copySummary(btn) {
    if (!S.DATA) return false;
    const c = drawnCard() || M.cardModel(S.DATA, { topWaits: topWaitsOf(), perPoint: perPointOf() });
    copyText(M.cardText(c), btn || null);
    return true;
  }
  // hangChip: the folded line's first chip, which the node tests read on its own
  return { stateChipsHtml, scheduleBannerHtml, metaText, stripHtml, hangChip, hangWarp, copySummary, legendKeyKnown,
    legendHtml };
};
