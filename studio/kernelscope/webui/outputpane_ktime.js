"use strict";
// The Warp timeline tab (ktime, docs/KTIME_PLAN.md): ktimeline.js draws it; this file owns the reply, the verdict,
// the refusal path and the one wire to the SASS pane (Panes.highlightPart + `#sass .row[data-i]`).
(function () {
  let $, captureCurrent, clockChip, CUR, esc, failWord, fnShort, keptCardsHtml, lookFilter, lookMeasured,
      listFresh, lookTag, measured, ofFunction, otherBuildHtml, otherBuildNote, otherVersionOf,
      paintKtimeVs, paintOverview, paintResting, paintTabs, pickerEntries, pickTab, plainWords, provChip,
      provWords, reveal, revealResult, selectedResults, selectTab, setVerdict, staleChip, short, storedLanded, subjKey, tabEl, VIEW,
      wantsStored, withDefaultLaunchBadge, workingResults, live;
  function bind(h) {
    ({ $, captureCurrent, clockChip, CUR, esc, failWord, fnShort, keptCardsHtml, lookFilter, lookMeasured,
        listFresh, lookTag, measured, ofFunction, otherBuildHtml, otherBuildNote, otherVersionOf,
        paintKtimeVs, paintOverview, paintResting, paintTabs, pickerEntries, pickTab, plainWords, provChip,
        provWords, reveal, revealResult, selectedResults, selectTab, setVerdict, staleChip, short, storedLanded, subjKey, tabEl, VIEW,
        wantsStored, withDefaultLaunchBadge, workingResults, live } = h);
  }

  // The ktime@1 artifact in a reply (`{ktime}`, `{artifact}` or bare, nested first); else null and the caller refuses.
  function ktimeOf(payload) {
    if (!payload || typeof payload !== "object") return null;
    const isArt = (o) => !!(o && typeof o === "object"
      && typeof o.schema === "string"
      && o.schema.indexOf("kernelscope/ktime@") === 0);
    if (isArt(payload.ktime)) return payload.ktime;
    if (isArt(payload.artifact)) return payload.artifact;
    return isArt(payload) ? payload : null;
  }
  function ktimeLive() {
    // A ktime does not share the run's launch, so another function's run must not hide it; staleness is CUR.ktimeStale.
    return CUR.ktime || null;
  }
  // over ktime/wire.py WHOLE_DOC_MAX_BYTES the document comes without per-warp records, beside
  // `warps_withheld`; every warp-reading surface asks here first, or it would read "nothing fired". showKtime copies
  // the refusal onto the document it shows.
  function ktimeWithheldOf(payload) {
    const w = payload && payload.warps_withheld;
    return w && typeof w === "object" ? w : null;
  }
  function ktimeWithheld(K) { return K && typeof K === "object" ? ktimeWithheldOf(K) : null; }
  function ktMB(n) {
    if (!Number.isFinite(+n) || +n <= 0) return "?";
    return +n >= 1e6 ? (+n / 1e6).toFixed(1) + " MB" : (+n / 1e3).toFixed(1) + " KB";
  }
  function ktimeWithheldCount(w) {
    const n = Number.isFinite(+w.warps) ? (+w.warps).toLocaleString("en-US") : "?";
    return `${n} warp${+w.warps === 1 ? "" : "s"}, ${ktMB(w.bytes)}`;
  }
  // The Overview card's line for a capture sent without its warps. The card's face above it is the headline's
  // (outputpane_render.js ktimeHeadFace), short like every Warp timeline card's, and the headline is the card's hover.
  function ktimeWithheldCard(w) {
    return `<div class="se-note"><span class="rc-stale">&#9888; warps not sent (${esc(ktimeWithheldCount(w))})</span>` +
      ` &middot; over the ${esc(ktMB(w.limit))} a browser tab is given, so no timeline here</div>`;
  }
  function ktimeWithheldHtml(w) {
    return `<div><b>Not drawn: the per-warp records were not sent</b> (${esc(ktimeWithheldCount(w))}).</div>` +
      (w.why ? `<div>${esc(w.why)}</div>` : "") +
      (w.alternative ? `<div><b>Instead:</b> ${esc(w.alternative)}</div>` : "") +
      `<div class="se-note">The headline and the per-point summary are the whole capture's; ` +
      `the timeline, the SASS wait column and the coverage need every warp.</div>`;
  }
  // a run measured on a changed kernel or an unverified build -> {label, bad, words}, from its document's
  // schedule block or its stored row's schedule_label; null for a run on your kernel. `words` are the chip's few words
  // ("changed kernel", "unverified build") wherever the run's numbers show, and the whole label their title.
  function ktimeScheduleOf(x) {
    if (!x || typeof x !== "object") return null;
    const sc = x.schedule && typeof x.schedule === "object" ? x.schedule : null;
    const label = sc ? sc.label : x.schedule_label;
    if (!label) return null;
    const bad = sc ? sc.verified === false : x.schedule === "force";
    return { label: String(label), bad, words: bad ? "unverified build" : "changed kernel" };
  }
  // The chip beside a labelled run's numbers (the result line, the Overview card). It opens the Warp timeline tab,
  // whose banner lists every changed row or forced pair. `lead` goes in front of a chip, so a caller adds no space for
  // a run with none.
  function ktimeScheduleChip(x, lead = "") {
    const sc = ktimeScheduleOf(x);
    if (!sc) return "";
    return lead + `<a href="#" class="op-chip" data-tab="ktime" title="${esc(sc.label)}">` +
      `<span class="badge ${sc.bad ? "bad" : "warn"}">${sc.words.toUpperCase()}</span></a>`;
  }
  // A capture's named spans: brackets (D2.4) and SASS blocks (D2.3); `short` drops "(lines …)".
  // `timed` is largest median first; `untimed` keeps report order.
  function ktimeSpans(T, K) {
    const brackets = (T.summaryMarks ? T.summaryMarks(K) : [])
      .filter(r => r.kind === "bracket").map(r => {
        const c = r.timed ? r.cycles : null, name = T.markLabel(r.name, r.kind);
        return { kind: "bracket", name, short: name, html: ktGlyph("bracket") + " " + esc(r.name),
                 med: c ? c.med : null, min: c ? c.min : null, max: c ? c.max : null,
                 why: r.why || "the report gives no reason" };
      });
    const blocks = (T.sassBlocks ? T.sassBlocks(K) : []).map(b => {
      const short = b.name.replace(/ \(lines [^)]*\)$/, "");
      return { kind: "block", name: b.name, short, html: esc(short),
               med: b.med, min: b.min, max: b.max, why: b.why };
    });
    const all = brackets.concat(blocks);
    return { all, timed: all.filter(s => s.med != null).sort((a, b) => b.med - a.med),
             untimed: all.filter(s => s.med == null) };
  }
  function ktGlyph(kind) {
    return kind === "bracket" ? `<span class="op-kt-brk">┏</span>` : `<span class="op-kt-mark">⚑</span>`;
  }
  function spanNouns(list) {
    const nb = list.filter(s => s.kind === "bracket").length, nk = list.length - nb;
    return [nb ? `${nb} bracket${nb === 1 ? "" : "s"}` : null,
            nk ? `${nk} block${nk === 1 ? "" : "s"}` : null].filter(Boolean).join(", ");
  }
  // M11's span chip: the largest timed span, median (min–max), "+N" other timed and the untimed count; the tip lists all.
  function ktimeSpanChip(T, K) {
    const S = ktimeSpans(T, K);
    if (!S.all.length) return "";
    const cy = T.fmtCy;
    const tip = S.all.map(s => s.name + (s.med != null
      ? ": median " + cy(s.med) + " cy, min " + cy(s.min) + ", max " + cy(s.max)
      : ": not timed — " + s.why)).join("\n");
    const nt = S.untimed.length ? `${spanNouns(S.untimed)} not timed` : "";
    const lead = S.timed[0];
    const body = lead
      ? `${lead.html} <b>${esc(cy(lead.med))}</b> cy (${esc(cy(lead.min))}–${esc(cy(lead.max))})` +
        (S.timed.length > 1 ? ` +${esc(spanNouns(S.timed.slice(1)))}` : "") + (nt ? ` · ${esc(nt)}` : "")
      : (S.untimed.every(s => s.kind === "block") ? "SASS blocks: " : ktGlyph("bracket") + " ") + esc(nt);
    return `<a href="#" class="op-chip" data-tab="ktime" title="${esc(tip)}">${body}</a>`;
  }
  // M11's marks chip: the markSpan, else the one timed mark's arrival, plus the untimed count; the tip lists all.
  function ktimeMarkChip(T, K) {
    const recs = (T.summaryMarks ? T.summaryMarks(K) : []).filter(r => r.kind === "mark");
    if (!recs.length) return "";
    const cy = T.fmtCy;
    const timed = recs.filter(r => r.timed).sort((a, b) => a.arrival.med - b.arrival.med);
    const untimed = recs.filter(r => !r.timed);
    const span = timed.length > 1 && T.markSpan ? T.markSpan(K) : null;
    const ivs = T.markIntervals ? T.markIntervals(K) : [];
    const warps = (n) => `${n} warp${n === 1 ? "" : "s"}`;
    const tip = [];
    // D6: two launches (or a shard other than 0) carry the merge's residual
    const res = span && span.residual > 0 ? span.residual : 0;
    if (span) tip.push(`${span.from} → ${span.to}: median ${cy(span.med)} cy, min ${cy(span.min)}, ` +
      `max ${cy(span.max)}, over ${warps(span.n)}` +
      (res && T.deltaText && span.delta ? `; ${T.deltaText(span.delta)}` : ""));
    // with two marks, their one interval is the span
    if (ivs.length > 1 || !span) ivs.forEach(iv => tip.push(`${iv.from} → ${iv.to}: median ` +
      `${iv.cycles ? cy(iv.cycles.med) : "—"} cy` + (iv.n != null ? `, over ${warps(iv.n)}` : "") +
      (iv.same_launch ? "" : " (across launches)")));
    timed.forEach(r => tip.push(`⚑ ${r.name}: ${cy(r.arrival.med)} cy after the warp's entry (median)`));
    untimed.forEach(r => tip.push(`◇ ${r.name}: not timed — ${r.why || "the report gives no reason"}`));
    const nt = untimed.length ? `${untimed.length} mark${untimed.length === 1 ? "" : "s"} not timed` : "";
    const body = span
      ? `${ktGlyph("mark")} ${esc(span.from)}→${esc(span.to)} <b>${esc(cy(span.med))}</b> cy` +
        (res ? (span.reliable === false ? ` <span class="op-kt-unrel">unreliable</span>` : ` ±${esc(cy(res))}`) : "")
      : timed.length
      ? `${ktGlyph("mark")} ${esc(timed[0].name)} <b>${esc(cy(timed[0].arrival.med))}</b> cy after entry` +
        (timed.length > 1 ? ` +${timed.length - 1} mark${timed.length > 2 ? "s" : ""}` : "")
      : ktGlyph("mark") + " " + esc(nt);
    return `<a href="#" class="op-chip" data-tab="ktime" title="${esc(tip.join("\n"))}">` +
      body + (timed.length && nt ? ` · ${esc(nt)}` : "") + `</a>`;
  }
  // `loops`: the loop mode said beside it (the Stored runs label), whose own word the scope does not repeat.
  function ktimeWaitText(T, tw, html, loops) {
    const e = html ? esc : (s) => String(s);
    // a wait's name already starts "wait at …"; "top wait wait at" read twice
    const nm = T.waitName ? T.waitName(tw.pt) : T.pointLabel(tw.pt);
    const cy = e(T.fmtCy(tw.median));
    // a bare "· last" read as a cryptic word, and beside "loops: last" it named one capture two ways (that mode keeps
    // the last firing only)
    const scope = tw.wait_scope === "last_firing" ? (loops === "last" ? "" : "last firing")
      : tw.wait_scope === "retained_firings" ? "retained firings" : "";
    return `top ${/^wait\b/.test(nm) ? "" : "wait "}${e(nm)} ${html ? `<b>${cy}</b>` : cy} cy` +
      (scope ? " · " + scope : "") +
      (tw.share == null ? "" : ` (${e(T.fmtPct(tw.share))})`);
  }
  function ktimeNoLead(T, K) {
    const own = T && T.ownWaits ? T.ownWaits(K) : null;
    if (!own) return "";
    const n = `${own.n} measured`;
    return own.max <= T.ZERO_CY ? `no wait above ${T.ZERO_CY} cy (${n})`
      : `no wait reaches 0.1% of the median warp (largest ${T.fmtCy(own.max)} cy, ${n})`;
  }
  // The capture's lead, one answer for the header, the Overview and the Stored runs label: the largest timed span,
  // the marks, the top own wait (T.leadWait), then what was measured instead. Untimed spans and marks never lead
  // over a measured wait, but with nothing measured their "not timed" words lead.
  function ktimeLead(T, K) {
    const S = ktimeSpans(T, K);
    const MK = (T.summaryMarks ? T.summaryMarks(K) : []).filter(r => r.kind === "mark");
    const mt = MK.filter(r => r.timed).sort((a, b) => a.arrival.med - b.arrival.med);
    const mspan = mt.length > 1 && T.markSpan ? T.markSpan(K) : null;
    // a kernel that never finished leads with its hang verdict: its top wait tells no story of a deadlock
    const hang = T.hangLead ? T.hangLead(K) : null;
    const lw = !hang && T.leadWait ? T.leadWait(K) : null;
    const kind = hang ? "hang" : S.timed.length ? "span" : mt.length ? "marks" : lw ? "wait" : "none";
    return { kind, S, MK, mt, mspan, lw, wait: lw ? lw.row : null, hang,
             hangChip: hang ? ktimeHangChip(hang) : "",
             spanChip: ktimeSpanChip(T, K), markChip: ktimeMarkChip(T, K),
             none: ktimeNoLead(T, K) || "no wait measured" };
  }
  function ktimeHangChip(hang) {
    return `<a href="#" class="op-chip op-hangchip" data-tab="ktime" title="${esc(hang.tip)}">`
      + `<b class="op-hangverdict">${esc(hang.verdict)}</b> ${esc(hang.where)}</a>`;
  }
  // The chips in ktimeLead's order, measured (lead first) then named-but-untimed: {measured: [{html, wait}], untimed}.
  function ktimeChips(L, waitHtml) {
    const spanT = L.S.timed.length > 0, markT = L.mt.length > 0;
    const measured = [L.hangChip ? { html: L.hangChip } : null,
                      spanT && L.spanChip ? { html: L.spanChip } : null,
                      markT && L.markChip ? { html: L.markChip } : null,
                      L.wait && waitHtml ? { html: waitHtml, wait: true } : null].filter(Boolean);
    const untimed = [!spanT ? L.spanChip : "", !markT ? L.markChip : ""].filter(Boolean);
    return { measured, untimed };
  }
  function ktimeHeadText(T, K, loops) {
    const txt = (h) => String(h).replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
      .replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&").trim();
    const L = ktimeLead(T, K);
    const C = ktimeChips(L, L.wait ? ktimeWaitText(T, L.wait, false, loops) : "");
    const bits = C.measured.map((c) => c.wait ? c.html : txt(c.html))
      .concat(C.untimed.map(txt)).filter(Boolean);
    return bits.length ? bits.join(" · ") : L.none;
  }
  // Without window.Ktimeline the ranking half is skipped, so the line renders in a node harness too.
  function ktimeVerdictLine(payload, ctx) {
    const c = ctx || {};
    const raw = ktimeOf(payload);
    const K = raw && ktimeWithheldOf(payload)
      ? Object.assign({}, raw, { warps_withheld: payload.warps_withheld }) : raw;
    if (!K) {
      if (window.Boundary && Boundary.gpuLimitCut(payload)) return Boundary.gpuLimitHtml(payload) + clockChip(payload, c, true);
      const stage = failWord(payload, "Warp timeline failed");
      const whole = (payload && payload.error) || "no Warp timeline in the reply";
      // a refusal's short sentence takes the line, and the whole one is its tooltip and the Details tab's fold
      const short = payload && payload.error && payload.short;
      return `<span class="badge bad">${esc(stage)}</span> ` +
        (short ? `<span class="se-reason" title="${esc(whole)}" data-tip="info">${esc(short)}</span>`
          : `<span class="se-reason">${esc(whole)}</span>`) +
        clockChip(payload, c, true);
    }
    const T = window.Ktimeline;
    const bits = [`<span class="badge ok">Warp timeline</span>`];
    // next to the badge, in the core the header never cuts
    const sched = ktimeScheduleChip(K);
    if (sched) bits.push(sched);
    const W = ktimeWithheldOf(payload) || ktimeWithheld(K);
    if (W) {
      // no warps, so no lead, count or coverage of our own (each would read "nothing fired")
      const head = plainWords((K.summary || {}).headline || "");
      bits.push(`<a href="#" class="op-chip" data-tab="ktime" title="${esc(W.why || "")}">` +
        `<span class="op-kt-warn">&#9888; warps not sent (${esc(ktimeWithheldCount(W))})</span></a>`);
      if (head) bits.push(`<span title="${esc(head)}">${esc(head)}</span>`);
      const np = (K.points || []).length;
      bits.push(`${np} point${np === 1 ? "" : "s"}`);
      const clk = clockChip(payload, c);
      if (clk) bits.push(clk);
      if (c.fn) bits.push(`<span class="se-note">${esc(fnShort(c.fn))}</span>`);
      return bits.join(" &middot; ");
    }
    const warps = (K.warps || []).length;
    const sms = new Set((K.warps || []).map(w => w && w.smid)).size;
    // M11: what the reader named leads, in a core the header never cuts (style.css .op-vcore)
    const L = T ? ktimeLead(T, K) : null;
    const waitChip = L && L.wait
      ? `<a href="#" class="op-chip" data-tab="ktime">${ktimeWaitText(T, L.wait, true)}</a>` : "";
    // The wait joins the core only ahead of a "not timed" chip; otherwise it follows the counts.
    const C = L ? ktimeChips(L, waitChip) : { measured: [], untimed: [] };
    const waitInCore = !!(waitChip && C.untimed.length);
    C.measured.forEach((c) => { if (!c.wait || waitInCore) bits.push(c.html); });
    C.untimed.forEach((h) => bits.push(h));
    const core = bits.length > (sched ? 2 : 1) ? bits.length : 0;
    bits.push(`${warps} warp${warps === 1 ? "" : "s"} on ${sms} SM${sms === 1 ? "" : "s"}`);
    const np = (K.points || []).length;
    bits.push(`${np} point${np === 1 ? "" : "s"}`);
    if (T) {
      // the chip names a wait of the capture's own, never a mark's host or a 0 cy / 0.0% one
      if (L.wait) {
        if (!waitInCore) bits.push(waitChip);
      } else if (!core) {
        bits.push(`<span class="se-note">${esc(L.none)}</span>`);
      }
      const ov = T.overheadOf(K);
      if (ov && ov.ratio != null) {
        const we = ov.withExitRatio != null
          ? ` (w/ exit ${ov.withExitApprox ? "~" : ""}&times;${ov.withExitRatio.toFixed(3)})` : "";
        bits.push(`overhead &times;${ov.ratio.toFixed(3)}${we}`);
      }
      // D6: the merge's residual (what aligning the shards' anchors cannot remove) against its tolerance. Never
      // .op-stale: markStale() reads that class as "already marked stale" (style.css .op-kt-warn).
      const sh = T.shardHealth(K);
      if (sh.shards > 1 && !sh.ok) {
        const res = sh.max != null ? `${T.fmtCy(sh.max)} cy` : "unknown";
        const tol = sh.tolerance != null ? `${T.fmtCy(sh.tolerance)} cy` : null;
        const tip = `The ${sh.shards} shards are separate launches, merged on their shared anchor points. `
          + `The residual is what aligning those anchors cannot remove: how far the worst shard's span `
          + `between two anchors differs from shard 0's, the median over warps (${res})`
          + (tol ? `, judged against its tolerance, 5% of the span with a 32 cy floor (${tol}). ` : ". ")
          + `Past the tolerance the shards saw different dynamic behaviour, so the merged view is not one `
          + `execution; each point's own wait (post − pre) is still exact.`;
        bits.push(`<span class="op-kt-warn" title="${esc(tip)}">&#9888; anchor drift: residual ${res}`
          + (tol ? `, tolerance ${tol}` : "") + `</span>`);
      }
    }
    const clk = clockChip(payload, c);
    if (clk) bits.push(clk);
    if (c.fn) bits.push(`<span class="se-note">${esc(fnShort(c.fn))}</span>`);
    if (!core) return bits.join(" &middot; ");
    return `<span class="op-vcore">${bits.slice(0, core).join(" &middot; ")}</span>` +
      `<span class="op-vrest">&nbsp;&middot; ${bits.slice(core).join(" &middot; ")}</span>`;
  }

  // The SASS the `#sass` rows were painted from; the artifact is the fallback for a function with no flow.
  function sassInsns() {
    const cur = window.SassFlow && SassFlow.current && SassFlow.current();
    if (cur && Array.isArray(cur.insns) && cur.insns.length) return cur.insns;
    const A = window.AppLive && AppLive.artifact && AppLive.artifact();
    const fn = $("func") ? $("func").value : null;
    const F = A && A.data && A.data.functions && fn
      ? A.data.functions[fn] : null;
    return (F && F.split_insns) || null;
  }

  const KTSASSKEYS = new WeakMap(), KTCAPTUREKEYS = new Map();
  function fullSassInsns(fallback) {
    const A = window.AppLive?.artifact?.(), fn = $("func")?.value;
    return A?.data?.functions?.[fn]?.split_insns || fallback;
  }
  function sassIdentity(insns) {
    if (!Array.isArray(insns)) return null;
    if (!KTSASSKEYS.has(insns)) KTSASSKEYS.set(insns, JSON.stringify(insns
      .filter(r => r.label == null)
      .map(r => [r.addr, r.ic != null ? String(r.ic).replace(/^0x/, "").toLowerCase().padStart(32,"0") : r.sass])));
    return KTSASSKEYS.get(insns);
  }
  const SAVEDKEYS = new WeakMap();
  const savedKey = (words) => {
    if (!SAVEDKEYS.has(words)) SAVEDKEYS.set(words, JSON.stringify(words));
    return SAVEDKEYS.get(words);
  };
  // Whether a capture measured the bytes of the SASS listing on screen, by its recorded words (`sass_identity`), else
  // its cubin's sha256. A patch number or a function name cannot say: every source build is patch 0 again. True or
  // false when the capture and the listing hold what the comparison needs, null when they do not. A row with no
  // encoding cannot say its words differ, so that listing falls to the hash. `sm_120` and `sm_120a` name one arch.
  function captureFitsListing(identity, cubinSha, fallback) {
    const A = window.AppLive?.artifact?.(), F = A?.data?.functions?.[$("func")?.value];
    const archOf = (a) => String(a).replace(/[a-z]$/, "");
    if (identity?.arch && A?.data?.arch && archOf(identity.arch) !== archOf(A.data.arch)) return false;
    const saved = identity?.instructions, rows = fullSassInsns(fallback);
    if (Array.isArray(saved) && Array.isArray(rows) && rows.every(r => r.label != null || r.ic != null))
      return savedKey(saved) === sassIdentity(rows);
    const onScreen = F?.active_binary ? F.active_binary.cubin_sha256 : A?.data?.cubin_sha256;
    return cubinSha && onScreen ? cubinSha === onScreen : null;
  }
  function bindKtimeSass(K, payload, ctx) {
    const saved = K.sass_identity?.instructions;
    const key = K.base_run?.cubin_sha256 || payload.run_id || ctx.run_id || K;
    const cache = key === K ? KTSASSKEYS : KTCAPTUREKEYS;
    if (Array.isArray(saved)) VIEW.KTBASESASS = JSON.stringify(saved);
    else if (cache.has(key)) VIEW.KTBASESASS = cache.get(key);
    else VIEW.KTBASESASS = !ctx.stale && !ctx.run_id && !ktimeView() ? sassIdentity(fullSassInsns(sassInsns())) : null;
    if (VIEW.KTBASESASS) cache.set(key, VIEW.KTBASESASS);
  }
  // Why the capture on screen does not describe the build on screen, or null: another version's run (asked at each
  // paint, so a state move takes the mark off a run of the new state), else a stack or build change (CUR.ktimeStale).
  function ktimeStaleWhy() {
    const o = otherVersionOf("ktime", CUR.ktimeRun);
    return o ? otherBuildNote(o) : CUR.ktimeStale;
  }
  function ktimeMatchesSass(insns = sassInsns()) {
    const K = ktimeLive(), fn = $("func")?.value;
    if (!K || (CUR.ktimeCtx?.fn && fn && CUR.ktimeCtx.fn !== fn)) return false;
    // another version's capture lights nothing here, even where its bytes match: it is only right for its own build
    if (otherVersionOf("ktime", CUR.ktimeRun)) return false;
    const A = window.AppLive?.artifact?.(), F = A?.data?.functions?.[fn];
    const view = ktimeView();
    if (view) {
      // A retained shard is valid even while the editor has a newer build.
      const shard = (K.shards || []).find(s => shardListing(s) === view.listing);
      const sha = F?.active_binary?.cubin_sha256;
      return !!view.pc_map && (A ? !!sha && sha === shard?.cubin_sha : true);
    }
    if (window.AppLive?.patchPeek?.()) return false;
    if (!VIEW.KTBASESASS || (ktimeStaleWhy() && !K.sass_identity)) return false;
    if (K.sass_identity) return captureFitsListing(K.sass_identity, null, insns) === true;
    return sassIdentity(fullSassInsns(insns)) === VIEW.KTBASESASS;
  }
  function sassRendered() {
    if (!ktimeMatchesSass()) {
      VIEW.KTHOVERQ = null; VIEW.KTFOLLOW = null;
      SassFlow.setKtimeFocus(null, {sticky: true});
      SassFlow.setKtimeFocus(null, {sticky: false});
      VIEW.KT?.lightPoints?.(null); VIEW.KT?.lightSelectedPoints?.(null);
      VIEW.KTROWLIT = null; VIEW.KTROWPROD = false;
    }
    paintKtimeViewSwitch();
  }

  // The `#sass .row[data-i]` of a point's PC; `data-i` counts label rows and `points[].row` does not, so pc joins.
  function sassRowIndexOfPc(pc) {
    if (pc == null || !window.SassFlow || !SassFlow.rowIndexOfAddr) return null;
    const shown = shownAddrOfPc(pc);
    return shown == null ? null : SassFlow.rowIndexOfAddr(sassInsns(), shown);
  }
  // A capture's pc as the listing on screen numbers it: through the shard's pc_map held by sassflow, else itself; null
  // for a pc that listing does not know.
  function shownAddrOfPc(pc) {
    const addr = typeof pc === "number" ? pc : parseInt(String(pc), 16);
    if (!isFinite(addr)) return null;
    const map = SassFlow.ktimeMap ? SassFlow.ktimeMap() : null;
    return SassFlow.mapAddr ? SassFlow.mapAddr(map, addr) : addr;
  }

  // {pc -> wait} via the widget's `perPoint` / `pointStats`; two points on one row keep the larger wait.
  function ktimeWaitsByPc(K, view, gv) {
    const T = window.Ktimeline;
    if (!K || !T || !T.perPoint) return null;
    // gv picks the statistic (median, max, avg) and the population (every warp, or one focused warp)
    gv = gv || {};
    const stat = T.statOf ? T.statOf(gv.stat) : "median";
    const warp = gv.warp == null ? null : gv.warp;
    const rows = (warp != null && T.pointStats)
      ? T.pointStats(K, { warp, iter: gv.iter }) : T.perPoint(K);
    const out = {};
    let n = 0;
    const total = T.medianTotal ? T.medianTotal(K) : null;
    rows.forEach((r) => {
      if (r.median == null || !r.n) return;
      // a span reads its own cycles, not a wait at its first row (D2.3, D2.4)
      if (T.isSpan && T.isSpan(r.pt)) return;
      const pc = r.pt && r.pt.pc;
      if (!pc) return;
      const cy = stat === "max" && r.max != null ? r.max
        : stat === "avg" && r.mean != null ? r.mean : r.median;
      const prev = out[pc];
      // the cell keeps the larger but names both: the reverse light needs every point that waited here
      if (prev != null && prev.cy >= cy) { prev.pids.push(r.pt.id); return; }
      const row = T.perPointRow(K, r.pt.id), scope = T.waitScope(r.pt, row);
      const loop = T.loopShort(T.loopOf(r.pt, row));
      const sample = scope === "last_firing" ? "last firing"
        : scope === "retained_firings" ? "retained firings" : "";
      out[pc] = { cy, med: r.median, max: r.max == null ? null : r.max,
                  n: r.n, stat, warp,
                  // the `min avg max` cell's spread; zero counts values <= zc (the ~0 rule)
                  mean: r.mean == null ? null : r.mean,
                  min: r.min == null ? null : r.min,
                  zero: r.zero == null ? null : r.zero,
                  zc: T.ZERO_CY != null ? T.ZERO_CY : null,
                  pids: (prev ? prev.pids : []).concat([r.pt.id]),
                  cls: T.pointClass ? T.pointClass(r.pt) : null,
                  // a share is of the median warp, so none under a warp focus
                  share: !scope && total && warp == null ? r.median / total : null,
                  pid: r.pt.id,
                  n_unit: warp != null ? (r.n === 1 ? "firing" : "firings")
                    : T.nUnit ? T.nUnit(scope, r.n) : (r.n === 1 ? "warp" : "warps"),
                  loop: [sample, loop].filter(Boolean).join(" · ") || null,
                  // D6: which launch measured this row; two cells of different shards are two launches
                  shard: r.pt.shard == null ? null : r.pt.shard,
                  at: view ? measuredAtText(r.pt, view) : null,
                  // the at words say the number is not this row's own (sassflow.js keeps such a card shown)
                  atDoubt: !!view && measuredAtDoubt(r.pt, view) };
      if (prev == null) n++;
    });
    return n ? out : null;
  }

  // The statistic the SASS wait cells centre on: one state with the widget's `wait` select (`kt.stat`).
  function ktimeStat() {
    const T = window.Ktimeline;
    let v = null;
    if (VIEW.KT && VIEW.KT.view) v = VIEW.KT.view().stat;
    else { try { v = localStorage.getItem("kt.stat"); } catch (e) { v = null; } }
    return T && T.statOf ? T.statOf(v) : (v || "avg");
  }
  function setKtimeStat(v) {
    if (VIEW.KT && VIEW.KT.setStat) VIEW.KT.setStat(v);
    else { try { localStorage.setItem("kt.stat", String(v)); } catch (e) {} }
    return ktimeStat();
  }

  // Where a point's clock reads sat (KTIME_PLAN D4, D11.1 rule 9). The wait belongs to the user row that
  // waited; a shard listing shows the reads:
  //   bracket   pre CS2R above, post CS2R below: measured at the CS2R after the row;
  //   waitmove  both CS2R above, the wait bits moved onto the second: measured just before the row;
  //   single    one stamp, no wait.
  // The number is not this row's own: another shard's, a wait moved off the row, or a whole wait loop's (the cases
  // measuredAtText words that way). sassflow.js keeps such a cell's card shown.
  function measuredAtDoubt(pt, view) {
    if (!pt || !view) return false;
    const own = pt.shard == null || view.shard == null || pt.shard === view.shard;
    const shape = pt.shape || (pt.pair ? "bracket" : "single");
    const loop = Array.isArray(pt.span) && pt.span.length === 2 && pt.span[1] > pt.span[0];
    return !own || shape === "waitmove" || ((shape === "bracket" || !!pt.pair) && loop);
  }
  function measuredAtText(pt, view) {
    if (!pt || !view) return null;
    const own = pt.shard == null || view.shard == null || pt.shard === view.shard;
    if (!own)
      return "measured in shard " + pt.shard + ", whose clock reads are not "
        + "in this listing (shard " + view.shard + " shown)";
    const shape = pt.shape || (pt.pair ? "bracket" : "single");
    if (shape === "waitmove")
      return "wait-move shape: the wait bits moved to the inserted CS2R just "
        + "before this row, so the wait is measured there and this row no "
        + "longer waits";
    // an mbarrier wait (D9) brackets its whole try/retry loop
    const span = Array.isArray(pt.span) && pt.span.length === 2
      && pt.span[1] > pt.span[0] ? pt.span : null;
    const T = window.Ktimeline;
    if ((shape === "bracket" || pt.pair) && span)
      return "measured at the inserted CS2R after the wait loop this row "
        + "starts (rows " + (T && T.rowsRef ? T.rowsRef(span[0], span[1])
          : "#" + (span[0] + 1) + "–#" + (span[1] + 1)) + "; the pre read sits "
        + "above this row)";
    if (shape === "bracket" || pt.pair)
      return "measured at the inserted CS2R after this row (bracket: the pre "
        + "read sits above it)";
    return "one clock read at this row, no wait";
  }

  // The newest success and newest refusal are retained independently; a late success never erases a refusal.
  function setKtimeRuns(runs, opts = {}) {
    const list = VIEW.kruns, ticket = opts.ticket;
    if (ticket && !captureCurrent(ticket)) return false;
    const at = ticket?.sequence, name = opts.name ?? null;
    if (at != null && (at < list.landed || name !== list.name && at < list.takenAt)) return false;
    if (opts.failed && list.failed != null && at != null && at < list.failedAt) return false;
    VIEW.KTLOAD = typeof opts.onLoad === "function" ? opts.onLoad : VIEW.KTLOAD;
    const sequence = at ?? ++list.clock;
    if (opts.failed) {
      if (name != null && name !== list.name) {
        list.rows = []; list.selected = null; list.name = name; list.takenAt = sequence;
      }
      list.failed = String(opts.failed).slice(0, 300);
      list.failedAt = sequence; list.failedName = name;
    } else {
      if (!("current" in opts) && (name == null || name !== list.name)) list.selected = null;
      list.name = name; list.landed = sequence;
      if (sequence > list.failedAt || name != null && name !== list.failedName) list.failed = null;
      list.rows = Array.isArray(runs) ? lookFilter("ktime", runs).slice() : [];
      if ("current" in opts) list.selected = opts.current || null;
    }
    paintKtimeRuns(); paintTabs();
    if (!opts.failed && VIEW.KT && !ktimeLive()) paintKtime();
    window.LaunchPanel?.setKtimeHasCapture?.(list.rows.length > 0 || !!ktimeLive());
    return !opts.failed;
  }
  function ktimeRunsTicket() {
    return Object.freeze({kind: "ktimeList", owner: selectedResults.id, stored: true, list: true,
      selection: live.LOOKGEN, sequence: ++VIEW.kruns.clock,
      artifact: selectedResults === workingResults ? window.AppLive?.workingArtifactEpoch?.() : null});
  }

  // A stored run's D8 loop mode: the row's own, else the capture's for the run on screen.
  function runLoopMode(r) {
    const m = r && (r.loops || r.loop_mode);
    if (m) return String(m);
    if (!r || !r.run_id || r.run_id !== VIEW.kruns.selected) return null;
    const K = ktimeLive();
    const T = window.Ktimeline;
    return (K && T && T.loopMode) ? T.loopMode(K) : null;
  }

  // The on-screen run's label in ktimeLead's words; other runs keep the catalog's (no capture in hand). False while the
  // verdict line just above is this capture's own: it says the lead already, and the tab says it once.
  function runHeadline(r) {
    // the list's `current` alone names a run whose capture may not be here
    if (!r || !r.run_id || r.run_id !== VIEW.kruns.selected || r.run_id !== CUR.ktimeRun) return null;
    const K = ktimeLive(), T = window.Ktimeline;
    if (!K || !T || !T.leadWait || ktimeWithheld(K)) return null;
    if (selectedResults.verdict?.kind === "result" && selectedResults.verdict.source === "ktime") return false;
    return ktimeHeadText(T, K, runLoopMode(r));
  }
  // Repaint and give the focus back by id: a list landing while its select had focus dropped it to <body>.
  function keepFocusIn(el, paint) {
    const ae = document.activeElement;
    const id = ae && ae.id && el.contains(ae) ? ae.id : null;
    paint();
    if (!id || document.activeElement === ae) return;
    const again = document.getElementById(id);
    if (again && el.contains(again)) again.focus({ preventScroll: true });
  }
  function paintKtimeRuns() {
    const el = $("ktRuns");
    if (!el) return;
    keepFocusIn(el, () => paintKtimeRunsIn(el));
  }
  function paintKtimeRunsIn(el) {
    // the catalog's whole headline made the select as wide as a sentence
    const fns = new Set(VIEW.kruns.rows.map((r) => r && r.function).filter(Boolean));
    el.innerHTML = runPickerHtml({ id: "ktRunSelect", cls: "op-ktrun-select", label: "Stored runs",
      aria: "Choose a stored Warp timeline", entries: pickerEntries("ktime", VIEW.kruns.rows), current: VIEW.kruns.selected,
      lead: (r) => (fns.size > 1 && r.function ? fnShort(r.function) : ""),
      head: (r) => { const h = runHeadline(r); return h === false ? false : h || ktimeShortHead(r.headline || r.verdict, r); },
      extra: (r) => runLoopMode(r) ? " · loops: " + esc(runLoopMode(r)) : "",
      fail: VIEW.kruns.failed == null ? null : "The stored runs could not be listed again: "
        + VIEW.kruns.failed.replace(/[\s.]*$/, ".")
        + (VIEW.kruns.rows.length ? " These are the runs listed before it." : "") })
      // the strip's "other build" chip says it; the button beside the picker opens that version
      + otherBuildHtml("ktime", ktimeLive() ? CUR.ktimeRun : null, el);
  }
  // A catalog headline cut to its lead and median ("wait at STS … — median 1480 cy").
  function ktimeShortHead(h, run) {
    if (!h) return null;
    const parts = pcRefsAsRows(h, run).split(" — ");
    return parts.length < 2 ? parts[0] : parts[0] + " — " + parts[1].split(", ")[0];
  }
  // A catalog headline names rows by pc ("wait at FMNMX (0xe0) for LDG.E.128.CONSTANT (0x70)", report.py
  // wait_name). With instruction numbers on (the default) the rows read as the SASS gutter numbers them ("", as
  // the live Timeline says), only when `run` (its stored row) is known to have measured the listing on screen: the
  // function on screen, a recording of this very build (seeded.build_match) or a run of this exact state, and the
  // active listing (no patch, shard or pre-patch view). A pc from another build is no row of this listing, so it
  // stays hex, as does anything outside wait_name's own shapes (a mark's name). Readers repaint when the setting or
  // the listing changes (outputpane.js register).
  function pcRefsAsRows(h, run) {
    const s = String(h == null ? "" : h);
    const pane = document.getElementById("sassPane");
    const same = !!run && ((run.seeded && run.seeded.build_match === true) || run.state_match === "exact");
    if (!same || !run.function || run.function !== ($("func") || {}).value || typeof KSettings === "undefined"
        || !KSettings.get("sass.instructionNumbers") || !window.Panes || !Panes.instructionNumber
        || !window.SassFlow || !SassFlow.rowIndexOfAddr || (window.AppLive?.patchPeek && window.AppLive.patchPeek())
        || (pane && pane.dataset.prepatchView === "1"))
      return s;
    const insns = sassInsns();
    const num = (pc) => {
      const i = SassFlow.rowIndexOfAddr(insns, parseInt(pc, 16));
      return i == null || i < 0 ? null : "#" + Panes.instructionNumber(insns, i);
    };
    // wait_name writes opcodes in capitals and pcs in lower-case hex: case-sensitive, so free text never matches
    return s.replace(/(\b(?:at|for) [A-Z][A-Z0-9_.]* \()(0x[0-9a-f]+)(?=\))|(\bjoin at )(0x[0-9a-f]+)\b/g,
      (m, lead, pc, jlead, jpc) => { const n = num(pc || jpc); return n == null ? m : (lead || jlead) + n; });
  }
  // Every run the serve listed (a cut hid older captures), the one on screen marked, each said by ResultEntry. With
  // runs of other versions (outputpane.js pickerEntries) they sit in a group of their own after this version's.
  function runPickerHtml(o) {
    // `fail`: why no newer list could be read, in the title. No runs, no markup (it would move the Timeline).
    if (!o.entries.length) return "";
    const warn = o.fail ? " op-run-stale" : "", tip = o.fail ? ` title="${esc(o.fail)}"` : "";
    const runs = o.entries.map((e) => e.run), sameGpu = new Set(runs.map(ResultEntry.gpu)).size === 1;
    const option = (e) => {
      const r = e.run, h = o.head ? o.head(r) : null;
      // a `head` of false says the tab's own summary line carries the run's words already
      const words = ResultEntry.text(r, { vid: e.other && e.other.vid, lead: o.lead && o.lead(r), sameGpu,
        patch: e.other && e.other.bytes ? e.other.patch || "other build" : "",
        when: r.seeded ? runOptionWhen(r, runs) : undefined,
        head: h === false ? "" : h || r.headline || r.verdict || (r.function ? fnShort(r.function) : r.run_id) });
      // a run measured on a changed kernel or an unverified build starts with the chip's words, its whole
      // label the option's title, so its numbers never read as your kernel's
      const sc = ktimeScheduleOf(r);
      return `<option value="${esc(r.run_id || "")}"${r.run_id === o.current ? " selected" : ""}`
        + `${sc ? ` title="${esc(sc.label)}"` : ""}>${r.run_id === o.current ? "● " : ""}`
        + `${sc ? esc(sc.words) + " · " : ""}${esc(words)}${o.extra ? o.extra(r) : ""}</option>`;
    };
    const group = (label, of) => (of.length ? `<optgroup label="${label}">${of.map(option).join("")}</optgroup>` : "");
    const rest = o.entries.filter((e) => e.other);
    const body = rest.length ? group("This version", o.entries.filter((e) => !e.other)) + group("Other versions", rest)
      : o.entries.map(option).join("");
    return `<label for="${o.id}" class="se-note${warn}"${tip}>${esc(o.label)}</label>`
      + `<select id="${o.id}" class="${o.cls}${warn}" aria-label="${esc(o.aria)}"${tip}>`
      + `<option value="">Choose a capture (${o.entries.length})</option>` + body + `</select>`;
  }

  // Shards (D12): each is a whole instrumented cubin the capture keeps; a chip per shard opens its listing in the SASS
  // pane. `listing` says which: the kept file, or on a capture from an older store its retained patch.
  const shardListing = (x) => (x.cubin_file ? String(x.cubin_file)
    : x.patch_id != null ? String(x.patch_id) : null);

  // One row per shard with a recorded cubin; [] for a capture older than the recording (D11).
  function shardPatchRows(K) {
    const sh = (K && Array.isArray(K.shards)) ? K.shards : [];
    return sh.filter((x) => x && shardListing(x) != null)
             .map((x) => ({ shard: x.id, listing: shardListing(x),
                            patch_id: x.cubin_file ? null : x.patch_id,
                            cubin_file: x.cubin_file || null,
                            new_pcs: Array.isArray(x.new_pcs) ? x.new_pcs : [],
                            // original addr -> shard addr (D11); null before it was kept
                            pc_map: (x.pc_map && typeof x.pc_map === "object")
                              ? x.pc_map : null,
                            points: x.points || [],
                            notes: x.patch_notes || [] }));
  }

  // The shard whose cubin the SASS pane is peeking, or null for the baseline.
  function ktimeView() {
    const peek = (window.AppLive && AppLive.patchPeek) ? AppLive.patchPeek() : null;
    if (!peek || peek.listing == null) return null;
    return shardPatchRows(ktimeLive())
      .find((r) => r.listing === peek.listing) || null;
  }

  // The last shard pick the page could not show, {K, listing, why}: the strip says so for that capture's shard until
  // a pick works, another view is chosen or another capture is shown, so a refused click is never silent.
  let PICK_ERROR = null;

  // A binary view chosen in the strip (app.js) is another view too, so the note goes.
  function clearKtimePickError() {
    if (!PICK_ERROR) return;
    PICK_ERROR = null;
    paintKtimeViewSwitch();
  }

  // Switch between the baseline listing and a shard's (D12); the pin stays and scrolls back via the row map.
  function selectKtimeView(which) {
    const K = ktimeLive();
    PICK_ERROR = null;
    const T = window.Ktimeline;
    const pin = VIEW.KT && VIEW.KT.pin ? VIEW.KT.pin() : null;
    const pt = pin && K ? (K.points || []).find((p) => p.id === pin.pid) : null;
    const relight = () => {
      paintKtimeGutter();             // not paintKtime: the widget keeps its pin and zoom
      if (pt && T && T.hoverTargets)
        ktimeLight({ point: pt, pc: pt.pc, targets: T.hoverTargets(pt),
                     i: pt.row }, false);
    };
    if (which === "base" || which == null) {
      if (window.AppLive && AppLive.clearPatchSassPeek) AppLive.clearPatchSassPeek();
      relight();
      return Promise.resolve({ ok: true, cleared: true });
    }
    const row = shardPatchRows(K).find((r) => r.listing === String(which));
    if (!row || !window.AppLive || !AppLive.peekPatchSass) {
      relight();
      return Promise.resolve({ ok: false, error: "no such shard listing" });
    }
    const c = CUR.ktimeCtx || {};
    return Promise.resolve(AppLive.peekPatchSass({
      name: c.name || (K && K.artifact) || live.NAME,
      patch_id: row.patch_id,
      capture_file: row.cubin_file,
      function: c.fn || (K && K.kernel) || null,
      new_pcs: row.new_pcs,
      label: `ktime shard ${row.shard}`,
    })).then((r) => {
      if (r && r.ok === false && !r.superseded) PICK_ERROR = { K: K, listing: row.listing, why: String(r.error) };
      relight();
      return r;
    }, (e) => {
      PICK_ERROR = { K: K, listing: row.listing, why: String(e && e.message || e) };
      relight();
      throw e;
    });
  }

  // "baseline | shard 0 | …" beside the SASS title; hidden without kept shard cubins or for another function's capture.
  function ktimeViewSwitchHtml(rows, view, fnOn) {
    if (!rows.length) return "";
    const btn = (key, label, on, title, help) =>
      `<button type="button" class="op-ktview${on ? " op-ktview-on" : ""}" `
      + `data-view="${esc(key)}" title="${esc(title)}"${help ? ' data-tip="help"' : ""}>${esc(label)}</button>`;
    return `<span class="op-ktviews" role="group" aria-label="SASS listing: `
      + `baseline or a ktime shard">`
      + btn("base", "baseline", !view, "the cubin the editor edits — every "
          + "wait keyed to its own row", true)
      + rows.map((r) => btn(r.listing, "shard " + r.shard,
          !!(view && view.listing === r.listing),
          "the instrumented cubin that shard " + r.shard + " ran: " + r.new_pcs.length + " inserted rows"
          + (r.pc_map ? "" : ". This capture kept no row map, so the wait "
              + "gutter stays off in this listing"))).join("")
      + `</span>`;
  }
  function paintKtimeViewSwitch() {
    if (!window.Panes || !Panes.ensureEl) return;
    // the ktime group of the SASS view strip, under the title row: a control pushed off it is no control
    const el = window.SassViewStrip ? SassViewStrip.host("ktime")
      : Panes.ensureEl("ktSassView", "#sassPane", "div");
    if (!el) return;
    const K = ktimeLive();
    const fnOn = $("func") ? $("func").value : null;
    const mine = !(CUR.ktimeCtx && CUR.ktimeCtx.fn && fnOn
                   && CUR.ktimeCtx.fn !== fnOn);
    const rows = (K && mine) ? shardPatchRows(K) : [];
    el.className = "svs-group svs-ktime";
    el.innerHTML = rows.length ? ktimeViewSwitchHtml(rows, ktimeView(), fnOn) : "";
    const mismatch = K && mine && !ktimeMatchesSass();
    // a seeded recording keeps no shard SASS (docs/TUTORIAL_BUNDLES.md, Seeding rule 3), so it offers only a capture
    const why = K && (K.seeded || (CUR.ktimeCtx || {}).seeded)
      ? "This recording measured other instruction bytes: capture a Warp timeline of this build to see its waits"
      : "The stored capture is for other instruction bytes: open its shard SASS, or capture again";
    if (mismatch) el.innerHTML += `<span class="svs-note kt-sass-mismatch" title="${why}">waits hidden · no matching capture</span>`;
    // the last pick this capture could not show (PICK_ERROR), named at the end of the group
    const failed = PICK_ERROR && PICK_ERROR.K === K ? rows.find((r) => r.listing === PICK_ERROR.listing) : null;
    if (failed) el.innerHTML += `<span class="svs-note svs-note-bad svs-peek-error" title="${esc(PICK_ERROR.why)}">`
      + `shard ${esc(String(failed.shard))} SASS unavailable</span>`;
    el.hidden = !rows.length && !mismatch;
    if (window.SassViewStrip) SassViewStrip.refresh();
    if (!el.dataset.wired) {
      el.dataset.wired = "1";
      el.addEventListener("click", (e) => {
        const t = e.target.closest && e.target.closest(".op-ktview");
        if (t && t.dataset.view) selectKtimeView(t.dataset.view);
      });
    }
  }

  // No shard SASS: a seeded tutorial capture keeps none (docs/TUTORIAL_BUNDLES.md, Seeding rule 3); others say how to get it.
  function ktimeShardNote(K, seeded) {
    if (!K || !(K.shards || []).length || K.seeded || seeded) return "";
    return `<span class="se-note" title="This capture kept no instrumented SASS (the cubin each shard ran). ` +
      `Capture a Warp timeline again to list it here.">no shard SASS kept · capture again to list it</span>`;
  }
  function paintKtimeShards() {
    const el = $("ktShards");
    if (!el) return;
    const K = ktimeLive(), T = window.Ktimeline;
    const rows = shardPatchRows(K);
    const peek = (window.AppLive && AppLive.patchPeek) ? AppLive.patchPeek() : null;
    paintKtimeViewSwitch();
    if (!rows.length) {
      el.innerHTML = ktimeShardNote(K, (CUR.ktimeCtx || {}).seeded);
      return;
    }
    el.innerHTML = rows.map((r) => {
        const on = peek && peek.listing === r.listing ? " op-ktshard-on" : "";
        return `<span class="op-ktshard${on}" role="button" tabindex="0" `
          + `data-patch="${esc(r.listing)}" title="${esc(
               "Open the cubin that shard " + r.shard + " ran: " + r.new_pcs.length + " inserted rows; "
               + "it does not become the active patch."
               + (r.points.length ? " Points in this shard: "
                   + r.points.join(", ") : "")
               + (r.notes.length ? " — " + r.notes.map((n) => (T && T.plainNote ? T.plainNote(n) : n)).join("; ") : ""))}">`
          + `shard ${esc(String(r.shard))} SASS`
          + (r.new_pcs.length ? ` <b>+${r.new_pcs.length}</b>` : "")
          + (r.pc_map ? "" : ` <span class="op-stale" title="this capture kept `
              + `no row map, so the wait gutter stays off in this listing; run `
              + `the Warp timeline again to record it">no row map</span>`)
          + `</span>`;
      }).join("") +
      (peek
        ? `<span class="op-ktshard" role="button" tabindex="0" `
          + `data-patch="base">back to base listing</span>`
        : "");
  }

  function wireKtimeShards() {
    const el = $("ktShards");
    if (!el) return;
    const act = (t) => {
      if (!t || !t.dataset.patch || !window.AppLive) return;
      selectKtimeView(t.dataset.patch);
    };
    el.addEventListener("click", (e) => {
      const t = e.target.closest && e.target.closest(".op-ktshard");
      if (t) { e.preventDefault(); e.stopPropagation(); act(t); }
    });
    el.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      const t = e.target.closest && e.target.closest(".op-ktshard");
      if (t) { e.preventDefault(); e.stopPropagation(); act(t); }
    });
  }

  // "All options" shows all the advanced settings in one go: a press opens every option
  // fold of the tab, the capture settings with the engine's, View options and Graph options, if any is closed, and
  // gives them all back to how they start if all are open. aria-expanded says whether all are open.
  const KT_FOLDS = "#lxKtOptions, #lxKtMore, #ktHost .kt-viewoptions, #ktHost .kt-activity-options";
  const allFoldsOpen = () => [...document.querySelectorAll(KT_FOLDS)].every((d) => d.open);
  function wireAllOptions() {
    const btn = $("ktAllOptions"), tab = btn?.closest(".op-tab");
    if (!btn) return;
    const paint = () => btn.setAttribute("aria-expanded", String(allFoldsOpen()));
    btn.onclick = () => {
      const on = !allFoldsOpen();
      window.LaunchPanel?.setKtimeAllOpen?.(on);
      VIEW.KT?.setOptionsOpen?.(on);
      paint();
    };
    // A fold opened or closed by hand, or drawn anew: toggle does not bubble, so the tab hears it as it captures.
    tab.addEventListener("toggle", paint, true);
    paint();
  }

  function wireKtimeRuns() {
    const el = $("ktRuns");
    if (!el) return;
    el.addEventListener("change", (e) => {
      if (e.target.matches(".op-ktrun-select") && e.target.value && VIEW.KTLOAD) ktimeLoadRun(e.target.value);
    });
    el.addEventListener("click", (e) => {
      const t = e.target.closest && e.target.closest(".op-ktrun");
      if (t && t.dataset.run && VIEW.KTLOAD) ktimeLoadRun(t.dataset.run);
    });
  }

  // A SASS gutter click pins that point in the timeline, a second releases it; inert for another function's capture.
  function pinKtimePoint(pid, at) {
    if (!VIEW.KT || !VIEW.KT.selectPoint || !ktimeMatchesSass()) return false;
    VIEW.KT.selectPoint(pid, at || null);
    return true;
  }

  // When and where a stored run was captured: "recorded on B300 · 2026-10-02" for a seeded tutorial
  // capture, else "2026-10-02 17:47 · B300"; "" when the row says neither.
  function ktimeRunWhen(r) {
    if (!r) return "";
    const sd = r.seeded && typeof r.seeded === "object" ? r.seeded : null;
    // an option is text, and two recordings differ by their date
    if (sd) return [typeof SeededChip !== "undefined" ? SeededChip.label(sd) : "recorded",
                    sd.recorded_at || ""].filter(Boolean).join(" · ");
    // in the reader's clock, to the minute
    const at = (r.created_at && typeof fmtWhenFull === "function" && fmtWhenFull(r.created_at) ||
                String(r.created_at || "").replace("T", " "))
      .replace(/(\d\d:\d\d):\d\d(\.\d+)?(Z|[+-]\d\d:?\d\d)?$/, "$1");
    return [at, ResultEntry.gpu(r)].filter(Boolean).join(" · ");
  }
  // A Stored runs option's when: a plain recording ("recorded on H100") by its day alone, since the pane says where it
  // was recorded (the verdict line, else the capture line under the select). A recording of another build or arch keeps
  // its whole label, because that warning belongs to this option and the pane shows it only for the selected run, and
  // so does every recording while the listed ones (`rows`) were made on different GPUs. Any other run reads as
  // ktimeRunWhen says it.
  function runOptionWhen(r, rows) {
    const plain = (x) => {
      const sd = x && x.seeded && typeof x.seeded === "object" ? x.seeded : null;
      return sd && sd.build_match !== false && !(typeof SeededChip !== "undefined" && SeededChip.archs(sd)) ? sd : null;
    };
    const sd = plain(r);
    if (!sd || !sd.recorded_at) return ktimeRunWhen(r);
    const where = (s) => (typeof SeededChip !== "undefined" ? SeededChip.label(s) : "recorded");
    const one = (rows || []).every((x) => { const s = plain(x); return !s || where(s) === where(sd); });
    // "recorded": a recording's day sits among other runs' day, time and GPU, and the word tells it apart in a glance.
    // The SASS trace and CUDA trace pickers use this too (pairloop.js).
    return one ? String(sd.recorded_at) + " recorded" : ktimeRunWhen(r);
  }
  // The newest stored run of the function on screen; a run of another function would switch the subject.
  function ktimeOfferRun() {
    const fn = $("func") ? $("func").value : null;
    return (fn && VIEW.kruns.rows.find((r) => r && r.run_id && r.function === fn)) || null;
  }
  // The stored run being opened. A repaint while it loads keeps the button busy, a second press for it
  // loads nothing, and only the newest load's end (KTOPENING_N) frees it: an aborted older load must not.
  function ktimeLoadRun(id) {
    if (!VIEW.KTLOAD || !id || VIEW.KTOPENING === id) return;
    VIEW.KTOPENING = id; VIEW.KTOPENING_AT = performance.now();
    const n = ++VIEW.KTOPENING_N;
    if (!ktimeLive()) paintKtime();
    let done;
    try { done = Promise.resolve(VIEW.KTLOAD(id)); } catch (e) { done = Promise.resolve(null); }
    done.catch(() => null).then(() => {
      if (n !== VIEW.KTOPENING_N) return;
      VIEW.KTOPENING = null; VIEW.KTOPENING_AT = null;
      if (!ktimeLive()) paintKtime();
    });
  }
  function ktimeOpenOffer(painted) {
    // the subject may have moved since the paint
    const offer = ktimeOfferRun();
    if (!offer || offer.run_id !== painted || VIEW.KTOPENING === offer.run_id) { paintKtime(); return; }
    ktimeLoadRun(offer.run_id);
  }
  function paintKtime() {
    if (!VIEW.KT) return;
    // setData below drops the widget's pin, so the page's pin it holds goes with it (holdKtimePagePin)
    if (VIEW.KTPAGEPIN && Panes.unpin) Panes.unpin();
    const K = ktimeLive();
    // seeded says where it was recorded; one read back from disk says when it was stored
    // a capture without its warps is not given to the widget (empty reads "nothing fired"); the refusal says why
    const W = ktimeWithheld(K), wh = $("ktWithheld"), host = $("ktHost");
    const seeded = $("ktSeeded");
    // the widget's strip carries its own stale chip; a withheld capture has no strip, so it rides the capture line
    if (seeded) seeded.innerHTML = (!K ? "" : K.seeded ? provChip(K)
      : ((CUR.ktimeCtx || {}).stored ? provChip(CUR.ktimeCtx) : "") +
        (lookMeasured(CUR.ktimeCtx) ? "" : lookTag(K))) +
      (W && ktimeStaleWhy() ? staleChip("other build", "these cycles were measured on another build of this kernel: " +
        ktimeStaleWhy() + ". Capture the Warp timeline again to measure the current one.") : "");
    // the empty timeline says it is loading, else offers the newest stored run of this function
    const offer = !K && VIEW.KTLOAD ? ktimeOfferRun() : null;
    if (wh) {
      wh.hidden = !W;
      // no strip draws, so the schedule banner rides here (VIEW.KT means the timeline's scripts are loaded)
      // and so do the strip's two chips that say the capture is not the one asked for (ktpanel.js)
      wh.innerHTML = W ? KtPanel.scheduleBannerHtml(K.schedule) + ktimeWithheldHtml(W) +
        [K.capture_fallback, K.readback_cut].filter(x => x && x.words)
          .map(x => `<div><b>${esc(x.words)}</b>${x.detail ? " " + esc(x.detail) : ""}</div>`).join("") +
        (CUR.ktimeError ? `<div class="rc-stale">the last Warp timeline capture failed — ${esc(CUR.ktimeError)}</div>` : "") : "";
    }
    if (host) host.hidden = !!W;
    // The capture line names a capture the timeline does not draw (warps withheld); a drawn capture's name is a
    // chip of its own results line (ktpanel.js metaChip), so the line is empty then.
    const meta = $("ktMeta"), np = K ? (K.points || []).length : 0;
    if (meta) meta.textContent = meta.title = !W ? "" : [K.arch, "warps not sent (" + ktimeWithheldCount(W) + ")",
      `${np} point${np === 1 ? "" : "s"}`].filter(Boolean).join(" · ");
    if (W) {
      VIEW.KT.setData(null, {});
      paintKtimeGutter();
      paintKtimeVs();
      return;
    }
    VIEW.KT.setData(K, { stale: K ? ktimeStaleWhy() : null, canCapture: !Panes.cpuOnlyNow(),
                        error: CUR.ktimeError || null, stored: VIEW.kruns.rows.length,
                        startedAt: VIEW.KTLOADING?.startedAt ?? VIEW.KTOPENING_AT,
                        loading: !K && VIEW.KTLOADING ? "Loading the newest capture" +
                          (provWords(VIEW.KTLOADING) ? " (" + provWords(VIEW.KTLOADING) + ")" : "") : null,
                        storedOpen: offer ? () => ktimeOpenOffer(offer.run_id) : null,
                        storedBusy: !!offer && VIEW.KTOPENING === offer.run_id,
                        storedWhat: offer ? [offer.function ? fnShort(offer.function) : "",
                                             ktimeRunWhen(offer)].filter(Boolean).join(" · ") : "" });
    paintKtimeGutter();
    paintKtimeVs();
  }

  // The SASS side only: when the listing changes the widget keeps its pin and zoom, which KT.setData would drop.
  function paintKtimeGutter() {
    const K = ktimeLive();
    // The gutter drops once the numbers go stale (a rebuild moves rows). A shard listing maps through its row map;
    // a peek without one gets no gutter, since original addresses would land on other rows.
    const peek = (window.AppLive && AppLive.patchPeek) ? AppLive.patchPeek() : null;
    const peeking = !!(peek && peek.listing != null);
    const view = ktimeView();
    const gv = VIEW.KT && VIEW.KT.view ? VIEW.KT.view() : null;
    // a capture without its warps has no per-row waits
    const keyed = (peeking && !(view && view.pc_map)) || ktimeWithheld(K) ? null
      : K ? ktimeWaitsByPc(K, view, gv) : null;    // SassFlow lays them on a listing only when ktimeMatchesSass
    if (window.SassFlow && SassFlow.setKtimeWaits)
      SassFlow.setKtimeWaits(keyed,
                             { fn: (CUR.ktimeCtx || {}).fn
                                   || (K && K.kernel) || null,
                               pcMap: view ? view.pc_map : null,
                               patchId: peeking ? peek.listing : null,
                               capture: !!K,
                               // the chip the pane shows beside its title while it shows these waits
                               schedule: ktimeScheduleOf(K) });
    paintKtimeShards();
    // the listing/capture join may have changed even when the selected row did not, and with it the rows the open
    // answers can link to
    VIEW.KTROWLIT = null;
    if (VIEW.KT?.lightPoints) VIEW.KT.lightPoints(null);
    VIEW.KT?.refreshLinks?.();
    paintKtimeRowSelection();
    // srcide.js mark lines read Ktimeline.marksAt too
    if (typeof CustomEvent === "function" && document.dispatchEvent)
      document.dispatchEvent(new CustomEvent("kscope:ktime-shown"));
  }

  // The cross-pane wire: a point names its SASS instruction and producers by address. A click pins; a hover lights a
  // lighter layer (unless the widget's hover control is off), coalesced per frame since a sweep crosses 40 bands.
  // `points[].row` is the non-label index, a fallback only. Releasing the pin releases the highlight (`force`).
  function wireKtimePick(info, o) {
    if (!window.Panes) return;
    const hover = !!(o && o.hover);
    // the hover light is off: clear its last light, leave the pin
    if (hover && o && o.highlight === false) {
      clearKtimeRowHov();
      if (window.SassFlow && SassFlow.setKtimeFocus)
        SassFlow.setKtimeFocus(null, { sticky: false });
      return;
    }
    if (hover) {                      // coalesce into one frame
      const owner = selectedResults, view = owner.view;
      view.KTHOVERQ = info;
      if (view.KTHOVERT != null) return;
      const run = () => {
        view.KTHOVERT = null;
        if (!owner.closed && owner === selectedResults) ktimeLight(view.KTHOVERQ, true);
      };
      const frame = typeof requestAnimationFrame === "function";
      view.KTHOVERT = {frame, id: frame ? requestAnimationFrame(run) : setTimeout(run, 16)};
      return;
    }
    holdKtimePagePin(info);
  }
  // A Warp timeline pin is the page's pin (docs/SOURCE_IDE.md "Jump"): Panes.pinAnchor empties every pane's
  // hover layer and holds it (Ktimeline.setHeld), and the timeline's release releases the page's pin. Another pin, a
  // click elsewhere or Escape releases the page's pin and puts out the timeline's light in the other panes; the widget
  // keeps its own band and tips until they are closed. The pin lights its row's source (ktimeLight), or row `src`'s
  // once a row link in its tip chose that row (ktimeGoto, which pins the same point again); its later re-runs (a
  // repaint, a setting) relight that source where it is and move no pane. VIEW.KTPAGEPIN is the info it holds.
  function holdKtimePagePin(info, src) {
    const view = VIEW;
    if (!info || !Panes.pinAnchor) {
      if (view.KTPAGEPIN && Panes.unpin) { Panes.unpin(); return; }    // its unmark puts the light out
      ktimeLight(info, false, true);
      return;
    }
    let row = null;
    // its host: a hide or maximise of the pane that holds the timeline releases the pin (panes.js, pinnedHost). The
    // tab's panel, not #ktHost, which a run card's result swap replaces (outputpane.js exchangeResultDOM).
    Panes.pinAnchor({ isPart: false, host: tabEl("ktime"),
      apply: (pick) => {
        if (pick) row = ktimeLight(info, false, true, src);
        else if (row != null) lightRowSource(row, { force: true, from: "sass", still: true });
      },
      unmark: () => { view.KTPAGEPIN = null; ktimeLight(null, false); } });
    view.KTPAGEPIN = info;
  }

  // While a pin holds, no hover lights a mark, replaces a detail or scrolls (docs/SOURCE_IDE.md "Jump"): a band's hover
  // (ktimeLight), its "follow SASS" dwell (wireKtimeFollow) and a SASS row's hover (ktimeRowHover) skip their light,
  // and still clear, so a light from before the pin never stays. The pin itself empties this hover layer when it is set
  // or released (resetKtimeHover).
  const pinHeld = () => !!(window.Panes && Panes.pinActive && Panes.pinActive());
  function resetKtimeHover() {
    if (!VIEW) return;
    // a follow ends where the listing is (the pin owns its place), and the coalesced hover frame never paints
    VIEW.KTFOLLOW = null;
    const q = VIEW.KTHOVERT;
    if (q) { if (q.frame) cancelAnimationFrame(q.id); else clearTimeout(q.id); }
    VIEW.KTHOVERT = null; VIEW.KTHOVERQ = null;
    VIEW.KTROWLIT = null; VIEW.KTROWPROD = false;
    clearKtimeRowHov();
    if (window.SassFlow && SassFlow.setKtimeFocus) SassFlow.setKtimeFocus(null, { sticky: false });
    if (typeof document !== "undefined" && document.querySelectorAll)
      document.querySelectorAll("#sass .row.kt-hov").forEach((r) => r.classList.remove("kt-hov"));
    // every Warp timeline's own hover layer (A, B, their activity graphs)
    if (window.Ktimeline && Ktimeline.resetHovers) Ktimeline.resetHovers();
  }
  if (typeof window !== "undefined" && window.Panes && Panes.onHoverReset) Panes.onHoverReset(resetKtimeHover);
  // The row fallback's hover light (ktimeLight, for an artifact with no pc) is a class set by hand, which the focus
  // layer does not hold: a hover's clear of an empty focus layer repaints nothing, so this layer puts out its own row
  // on the next hover, the leave and a pin's reset.
  function clearKtimeRowHov() {
    const i = VIEW ? VIEW.KTNOPCHOV : null;
    if (VIEW) VIEW.KTNOPCHOV = null;
    if (i == null || typeof document === "undefined" || !document.querySelector) return;
    const r = document.querySelector(`#sass .row[data-i="${i}"]`);
    if (r) r.classList.remove("kt-hov");
  }
  // pick: the click that pinned the point, not a relight of the pin (selectKtimeView), so only it opens a folded line.
  // src: the row whose source a pin lights in place of its own, chosen by a row link (ktimeGoto). -> that row.
  function ktimeLight(info, hover, pick, src) {
    if (hover && pinHeld()) info = null;        // under a pin a hover only clears its own light
    const sticky = !hover;
    // before the focus layer paints, so a light it puts on the same row stays
    clearKtimeRowHov();
    // A join by address only, while the capture is of the function and the bytes on screen: another function's or
    // build's rows are not this capture's, so nothing lights.
    const joins = !!info && ktimeMatchesSass();
    const T = window.Ktimeline;
    const targets = joins ? (info.targets || (T && T.hoverTargets ? T.hoverTargets(info.point) : null)) : null;
    if (window.SassFlow && SassFlow.setKtimeFocus)
      SassFlow.setKtimeFocus(targets, { sticky });
    // the row fallback, for an artifact with no pc at all, and the scroll
    const i = !joins ? null : info.pc != null ? sassRowIndexOfPc(info.pc) : info.i;
    // a pin owns the listing's place: a follow that ends after it must not scroll back
    if (sticky) VIEW.KTFOLLOW = null;
    // the source panes follow a pin's row, not a hover's, before the row's scroll (their light scrolls the SASS
    // pane to the whole part or line), and never under a page pin, which their light would release
    if (sticky && !pinHeld()) lightRowSource(src ?? i, { force: true, from: "sass", ...(src == null ? { pick: !!pick } : { jump: true }) });
    if (i != null && Panes.rowFor) {
      // a ktime row is a SASS row, so nav.jumpSass applies: a hover may move the listing only with hover jump, a pin
      // unless there is no jump; otherwise the row lights where it is painted, and the pane stays
      const follows = sticky ? !(Panes.jumpFollows && !Panes.jumpFollows("sass"))
        : !(Panes.jumpOnHover && !Panes.jumpOnHover("sass"));
      const r = follows ? Panes.rowFor("#sass", i) : document.querySelector(`#sass .row[data-i="${i}"]`);
      // a pin scrolls; a hover does not (a sweep yanking the pane about is unusable)
      if (r && sticky && follows && Panes.scrollIntoBand)
        Panes.scrollIntoBand($("sassPane"), [r]);
      // no pc at all: the row number is the only join left
      if (r && (!targets || targets.waiter == null)) {
        r.classList.add(sticky ? "kt-hl" : "kt-hov");
        if (!sticky) VIEW.KTNOPCHOV = i;
      }
    }
    return src ?? i;
  }
  // A row a pinned tip or the detail line names ({pc, i}, "where", "on what"): the SASS pane scrolls to it and the
  // Source pane lights its source, as a link does, whatever the jump settings say. The timeline's page pin stays, its
  // lights with it, and lights this row's source from now on (holdKtimePagePin pins the same point again); any other
  // pin lets go, as for the SASS trace's link. A capture of another function or build joins no row here.
  function ktimeGoto(q) {
    const i = !ktimeMatchesSass() ? null : q.pc != null ? sassRowIndexOfPc(q.pc) : q.i;
    if (i == null || !Panes.rowFor) return;
    // the source first, as a pin lights it (ktimeLight): the row's own scroll has the last word
    if (VIEW.KTPAGEPIN) holdKtimePagePin(VIEW.KTPAGEPIN, i);
    else {
      if (pinHeld() && Panes.unpin) Panes.unpin();
      lightRowSource(i, { force: true, jump: true, from: "sass" });
    }
    const r = Panes.rowFor("#sass", i);
    if (r && Panes.scrollIntoBand) Panes.scrollIntoBand($("sassPane"), [r]);
  }
  // The rows a pinned tip or the detail line can link to, asked once per answer (ktanswer.js wireActs): none while the
  // capture is of another function or build, else a test of one row {pc, i} against the listing's addresses, one set
  // per listing, since a big listing holds tens of thousands of rows.
  const KTADDRS = new WeakMap();
  function ktimeRowsShown() {
    const insns = sassInsns();
    if (!window.SassFlow || !Array.isArray(insns) || !ktimeMatchesSass(insns)) return null;
    if (!KTADDRS.has(insns)) KTADDRS.set(insns, new Set(insns.filter((r) => r && r.label == null).map((r) => r.addr)));
    const addrs = KTADDRS.get(insns);
    return (q) => (q.pc != null ? addrs.has(shownAddrOfPc(q.pc)) : q.i != null);
  }
  // SASS row i's source, as a click on the row lights it: its sub-expression (Panes.highlightPart), else its statement
  // line (AppLive.rowSource, AppLive.lightLine); i null clears both. `o` is highlightPart's: `from` names the pane
  // whose jump choice applies. A Warp timeline pin and the SASS trace's join (outputpane_traces.js sasstraceSource)
  // light through it; a caller that makes a new selection lets a page pin go first.
  function lightRowSource(i, o) {
    const ins = i == null ? null : sassInsns()?.[i];
    const line = ins && ins.part == null ? window.AppLive?.rowSource?.(ins)?.key : null;
    if (line && AppLive.lightLine) AppLive.lightLine(line, o);
    // a re-run (`still`) of a row with no part and no line lights nothing, so it clears nothing either: a forced null
    // would release the pin that re-runs it (a deps.* or src.fusions toggle repaints through the pin)
    else if (ins?.part != null || !o?.still) Panes.highlightPart(ins?.part ?? null, o);
  }

  // "Follow in SASS" (kt.followHover) is the reader's explicit opt-in, so it follows whatever the SASS pane's jump
  // setting says; the jump settings gate the plain ktime hover and pin (ktimeLight).
  // The widget calls this once a hovered band held the pointer, and with null when it leaves. The
  // first follow remembers the listing's place (read before the reveal) and null scrolls back unless the reader
  // moved it (wheel, key, drag, touch: scrollTop equality is no test) or pinned. Marks go through the hover layer,
  // since a hand-set class is lost on a windowed repaint.
  function sassScrollBox() {
    const p = $("sassPane");
    if (p && Panes.scrollBoxOf) return Panes.scrollBoxOf(p);
    return $("sass") || p;
  }
  function wireKtimeFollowMoves(box) {
    if (!box || !box.addEventListener || !box.dataset || box.dataset.ktFollowWired) return;
    box.dataset.ktFollowWired = "1";
    const moved = () => { if (VIEW.KTFOLLOW) VIEW.KTFOLLOW.moved = true; };
    ["wheel", "mousedown", "touchstart", "keydown"].forEach((k) =>
      box.addEventListener(k, moved, { passive: true }));
  }
  function wireKtimeFollow(info) {
    if (!window.Panes) return;
    // a pin holds the listing: no follow starts, and one under way ends where the reader is, its own light put out
    if (pinHeld()) {
      const f = info ? null : VIEW.KTFOLLOW;
      if (!info) VIEW.KTFOLLOW = null;
      if (f && f.lit && window.SassFlow && SassFlow.setKtimeFocus) SassFlow.setKtimeFocus(null, { sticky: false });
      return;
    }
    if (!info) {
      const f = VIEW.KTFOLLOW;
      VIEW.KTFOLLOW = null;
      if (!f) return;
      if (f.lit && window.SassFlow && SassFlow.setKtimeFocus)
        SassFlow.setKtimeFocus(null, { sticky: false });
      if (f.box && !f.moved) f.box.scrollTop = f.top0;
      return;
    }
    if (!ktimeMatchesSass()) return;
    const i = info.pc != null ? sassRowIndexOfPc(info.pc) : info.i;
    if (i == null || !Panes.rowFor) return;
    const box = sassScrollBox();
    if (!VIEW.KTFOLLOW) {
      wireKtimeFollowMoves(box);
      VIEW.KTFOLLOW = { box, top0: box ? box.scrollTop : 0, moved: false, lit: false };
    }
    const r = Panes.rowFor("#sass", i);          // reveals it in a windowed pane
    if (!r) return;
    if (Panes.scrollIntoBand) Panes.scrollIntoBand($("sassPane"), [r]);
    // with "highlight on hover" off, the follow lights the waiter alone through the same layer
    if (r.classList && !r.classList.contains("kt-hl")
        && !r.classList.contains("kt-hov")
        && window.SassFlow && SassFlow.setKtimeFocus) {
      const t = info.targets || {};
      SassFlow.setKtimeFocus({ waiter: t.waiter || { pc: info.pc },
                               producers: [], cls: t.cls || null },
                             { sticky: false });
      VIEW.KTFOLLOW.lit = true;
    }
  }

  // The reverse link: a hovered SASS row with a measured wait lights that wait's bands and top-waits row, joined
  // through the gutter entry the row holds (so shard listings work too). No zoom, scroll or pin.
  function ktimeRowPoints(i) {
    if (i == null || !ktimeMatchesSass()) return null;
    const v = window.SassFlow?.ktimeEntryOfRow ? SassFlow.ktimeEntryOfRow(+i) : null;
    const waits = v && typeof v === "object" && Array.isArray(v.pids) ? v.pids : [];
    // spans whose rows include this one light too (the gutter holds waits only), and marks stamped before it
    const more = ktimeSpanPointsAt(+i).concat(ktimeMarkPointsAt(+i))
      .filter((p, k, all) => waits.indexOf(p) < 0 && all.indexOf(p) === k);
    return waits.length || more.length ? waits.concat(more) : null;
  }
  // Row i's join by address: `shown(pc)` places an original address here (a shard moves rows); null otherwise.
  function ktimeRowJoin(i) {
    const T = window.Ktimeline, K = ktimeLive(), SF = window.SassFlow;
    if (!T || !K || !SF) return null;
    const insns = sassInsns(), ins = Array.isArray(insns) ? insns[i] : null;
    if (!ins || ins.label != null || typeof ins.addr !== "number") return null;
    const map = SF.ktimeMap ? SF.ktimeMap() : null;
    const shown = (pc) => {
      const a = parseInt(String(pc), 16);
      if (!isFinite(a)) return null;
      return SF.mapAddr ? SF.mapAddr(map, a) : a;
    };
    return { K, T, addr: ins.addr, shown };
  }
  // The spans (SASS blocks, brackets) whose placed first..last range covers row i.
  function ktimeSpanPointsAt(i) {
    const J = ktimeRowJoin(i);
    if (!J || !J.T.spanPcs) return [];
    const out = [];
    (J.K.points || []).forEach((p) => {
      const sp = p && J.T.spanPcs(p);
      if (!sp) return;
      const a = J.shown(sp.first), b = J.shown(sp.last);
      if (a == null || b == null) return;
      if (J.addr >= Math.min(a, b) && J.addr <= Math.max(a, b)) out.push(p.id);
    });
    return out;
  }
  // The points at row i whose first stamp answers a mark (D2.4), joined by address.
  function ktimeMarkPointsAt(i) {
    const J = ktimeRowJoin(i);
    if (!J || !J.T.pointMarks) return [];
    return (J.K.points || []).filter((p) => p && J.T.pointMarks(p).length
      && p.pc != null && J.shown(p.pc) === J.addr).map((p) => p.id);
  }
  function paintKtimeRowSelection() {
    const anchor = window.Panes?.pinnedElement?.();
    const row = anchor?.closest?.("#sass .row[data-i]");
    const insns = window.SassFlow?.current?.()?.insns;
    // a windowed listing may detach the selected row: keep its identity without revealing it
    if (row) VIEW.KTROWSELECTED = {anchor, insns, i: +row.dataset.i};
    else if (!anchor || anchor !== VIEW.KTROWSELECTED?.anchor || insns !== VIEW.KTROWSELECTED?.insns)
      VIEW.KTROWSELECTED = null;
    VIEW.KT?.lightSelectedPoints?.(ktimeRowPoints(VIEW.KTROWSELECTED?.i));
  }
  function ktimeRowHover(i, showProducers = false) {
    if (!VIEW.KT || !VIEW.KT.lightPoints) return;
    const key = i == null || pinHeld() ? null : +i;   // under a pin: clear, never light
    if (key === VIEW.KTROWLIT && showProducers === VIEW.KTROWPROD) return;
    const clearProducers = VIEW.KTROWPROD;
    VIEW.KTROWLIT = key;
    VIEW.KTROWPROD = showProducers;
    const pids = ktimeRowPoints(key);
    VIEW.KT.lightPoints(pids && pids.length ? pids : null);
    if (showProducers || clearProducers) {
      // a span around the row or a mark on it has no producers, and a span's first row is not this wait's
      const points = showProducers && ktimeMatchesSass()
        ? (ktimeLive()?.points || []).filter(p => pids?.includes(p.id)
            && !window.Ktimeline?.isSpan?.(p) && !window.Ktimeline?.isMark?.(p)) : [];
      const point = points.length ? {...points[0],
        producers: points.flatMap(p => p.producers || [])} : null;
      // the wait cell marks its producers only, never its own row, like the rest of its column; a producer
      // at the waiter's own address (a loop-carried wait) is that row too (sassflow.js ktimeFocusPlan dropped it)
      const T = window.Ktimeline, t = point && T && T.hoverTargets ? T.hoverTargets(point) : null;
      const targets = t ? {...t, waiter: null, producers: t.producers.filter(q => !t.waiter || q.pc !== t.waiter.pc)}
        : null;
      wireKtimePick(point ? {point, targets} : null, {hover: true});
    }
  }
  function wireKtimeRowHover() {
    if (typeof document === "undefined" || !document.addEventListener) return;
    document.addEventListener("kscope:pin-changed", paintKtimeRowSelection);
    // delegated: rows re-render on every settings change; anything that is not a row (a spacer) clears
    document.addEventListener("mouseover", (e) => {
      const t = e.target;
      if (!t || !t.closest) return;
      const row = t.closest("#sass .row[data-i]");
      ktimeRowHover(row ? +row.dataset.i : null, !!(row && t.closest(".ktc[data-pid]")));
    });
    const sp = $("sassPane") || $("sass");
    if (sp && sp.addEventListener)
      sp.addEventListener("mouseleave", () => ktimeRowHover(null));
    // the wait cell sits left of the instruction, where the hover gate stops row hovers (hoverintent.js)
    document.addEventListener("kscope:ktime-wait-hover", (e) => {
      const i = e.detail ? e.detail.i : null;
      ktimeRowHover(i == null ? null : +i, i != null);
    });
  }

  function paintKtimeResult(payload, ctx) {
    const c = Object.assign({}, ctx || {});
    // the pane's own stored read, superseded: dropped, never painted over the newer one
    if (c.auto && !wantsStored("ktime", c.name, c.fn)) return;
    const raw = ktimeOf(payload);
    const K = raw && ktimeWithheldOf(payload)
      ? Object.assign({}, raw, { warps_withheld: payload.warps_withheld }) : raw;
    if (!K) {
      // A failed run keeps the previous capture (clearing it said no run had ever happened). Its strip's "run failed"
      // chip says the cycles are that capture's; nothing was rebuilt, so the capture is not marked stale.
      const stage = failWord(payload, "Warp timeline failed");
      const why = (payload && payload.error) || "server unreachable";
      // a plain word (cancelled, timeout) leads the timeline's own line; a machine code never does. A refusal's
      // short sentence is that line's words: the whole one is in the Details tab.
      const plain = failWord(payload, "");
      const said = (payload && payload.error && payload.short) || why;
      CUR.ktimeError = plain ? `${plain}: ${said}` : said;
      // Boundary.failHtml already renders the hint
      const failHtml = window.Boundary
        ? Boundary.failHtml(payload || { error: "server unreachable" }, "ktime",
                            { patched: Number(c.top) > 0, word: stage })
        : `<span class="badge bad">${esc(stage)}</span> ` +
          `<span class="se-reason">${esc(why)}</span>` +
          ((payload && payload.hint) ? `<div class="bnd-hint">${esc(payload.hint)}</div>` : "");
      const det = tabEl("details");
      if (det) det.innerHTML = keptCardsHtml() +
        `<div class="se-note">${esc(c.fn ? fnShort(c.fn) : "kernel timing")}` +
        `</div>` + failHtml;
      CUR.error = failHtml;
      paintKtime();                    // error state over the previous capture
      setVerdict(withDefaultLaunchBadge(payload, ktimeVerdictLine(payload, c)), "result", "error");
      paintOverview();
      revealResult(pickTab("ktime", { ktime: !!CUR.ktime }));
      return;
    }
    CUR.ktime = K;
    PICK_ERROR = null;
    // the Settings fold closes, unless the reader chose (launchpane.js)
    window.LaunchPanel?.setKtimeHasCapture?.(true);
    CUR.ktimeCtx = c;
    // the stored run this capture is: the one Stored runs option its lead may relabel
    CUR.ktimeRun = (payload && payload.run_id) || c.run_id || null;
    bindKtimeSass(K, payload, c);
    // fresh unless the document describes another stack version (sassedit.loadKtime)
    CUR.ktimeStale = c.stale || null;
    CUR.ktimeError = null;
    CUR.ktimeKey = subjKey(c.name || (payload && payload.name) || live.NAME,
                           c.fn || (K && K.function) || "");
    // a capture of the user's own replaces the stored one of its kind, and its picker lists it
    if (!c.stored) { VIEW.STORED.ktime = null; listFresh("ktime", CUR.ktimeRun, payload); }
    if (payload && Array.isArray(payload.runs)) {
      // the reply lists the artifact's newest runs, capped: this function's may lack the run shown
      const mine = ofFunction(payload.runs, c.fn || (K && K.function) || "");
      const cur = payload.run_id || c.run_id;
      if (!cur || mine.some((x) => x && x.run_id === cur))
        setKtimeRuns(mine, { current: cur, name: c.name || (payload && payload.name) || null });
      else if (window.SassEdit && SassEdit.refreshKtimeRuns && (VIEW.kruns.selected = cur))
        Promise.resolve().then(() => SassEdit.refreshKtimeRuns()).catch(() => null);
      // the tab switch this paint makes must not ask /api/ktime_get for the same list again. The tab's automatic read
      // switches no tab, so its mark would outlive it and swallow the list read of the next capture's tab switch.
      if (!c.auto) VIEW.kruns.fresh = CUR.ktimeKey;
    } else {
      VIEW.kruns.selected = (payload && payload.run_id) || null;
      // A capture of yours whose reply carries no list (the run_result of a capture that ran as a pending run) is
      // listed at once, newest of all, where the picker held only the older runs and no list read may follow (a held
      // reveal selects no tab), with what the picker reads of a run: its GPU and its schedule mark. The list counts as
      // landed now, so a list asked before the capture cannot drop it, and no earlier paint's mark may swallow the
      // next tab switch's list read, which brings the serve's own row.
      const cur = VIEW.kruns.selected, list = VIEW.kruns, fn = c.fn || (K && K.function) || null;
      const name = c.name || (payload && payload.name) || null, same = list.name === name;
      const listed = same && list.rows.some((x) => x && x.run_id === cur);
      list.fresh = null;
      const row = !c.stored && cur && payload.persisted !== false && fn === ($("func") || {}).value && !listed
        ? lookFilter("ktime", [{ run_id: cur, function: fn, gpu_type: (payload && payload.gpu_type) || null,
            gpu: (payload && payload.execution && payload.execution.gpu) || null, schedule: (K && K.schedule) || null,
            created_at: (payload && payload.created_at) || new Date().toISOString() }])[0] : null;
      if (row) {
        // A list of no subject yet, or of another artifact's (one whose list stayed empty is not replaced on a switch),
        // is not this capture's: the capture starts its own, or the next list read would unpick it.
        list.rows = same ? [row, ...list.rows] : [row];
        // another artifact's failed listing is not this list's, as setKtimeRuns drops it on a name change
        if (list.failedName !== name) list.failed = null;
        list.name = name;
        list.landed = ++list.clock;
      }
      // a list that landed holding it already: one asked before the capture may still land, older, and must not drop it
      else if (!c.stored && listed) list.landed = ++list.clock;
    }
    paintKtimeRuns();
    paintKtime();
    // A stored capture, the tab's own read or a run the reader picked, keeps the line summarising, where its chip wears
    // its own mark: the line every tab shows never becomes a result the tab in front may not show. A capture of yours
    // takes the line. A Warp timeline line on screen describes the capture this one replaced, so the resting line
    // takes its place. A run the reader picked still brings its tab forward.
    if (c.stored) {
      if (selectedResults.verdict?.kind === "result" && selectedResults.verdict.source === "ktime") paintResting();
      storedLanded();
      if (!c.auto) revealResult(pickTab("ktime", { ktime: true }));
      return;
    }
    setVerdict(withDefaultLaunchBadge(payload, ktimeVerdictLine(payload, c)), "result", "ktime");
    paintOverview();
    revealResult(pickTab("ktime", { ktime: true }));
  }

  window.OutputPaneKtime = { bind, ktimeOf, ktimeLive, ktimeWithheldOf, ktimeWithheld, ktMB,
      ktimeWithheldCount, ktimeWithheldCard, ktimeScheduleOf, ktimeScheduleChip, ktGlyph, spanNouns, ktimeWaitText, ktimeNoLead, ktimeLead,
      ktimeVerdictLine, sassInsns, captureFitsListing, ktimeMatchesSass, ktimeStaleWhy, sassRendered, sassRowIndexOfPc, lightRowSource,
      ktimeWaitsByPc,
      ktimeStat, setKtimeStat, measuredAtText, measuredAtDoubt, setKtimeRuns, ktimeRunsTicket, keepFocusIn,
      ktimeShortHead, pcRefsAsRows, paintKtimeRuns, runPickerHtml, shardPatchRows, ktimeView, selectKtimeView, clearKtimePickError, ktimeViewSwitchHtml,
      paintKtimeViewSwitch, paintKtimeShards, wireKtimeShards, wireKtimeRuns, wireAllOptions, pinKtimePoint, ktimeRunWhen, runOptionWhen, paintKtime,
      paintKtimeGutter, wireKtimePick, ktimeRowsShown, ktimeGoto, wireKtimeFollow, ktimeRowHover, wireKtimeRowHover, paintKtimeResult };
})();
