"use strict";
// The Execution pane's pure renderers: formats, stdout, timing history, values, sanitizer, outcomes, verdict
// lines and the Overview. outputpane.js binds their shared helpers; tests/test_outputpane_ui.py runs them in node.
(function () {
  let AFTER_CHOICES, esc, fmtDurNs, fmtPctTile, fnShort, insassUnverifiedBadge, ktimeLead,
      ktimeScheduleChip, ktimeWithheld, ktimeWithheldCard, lookMeasured, lookOverviewHtml, lookTag,
      pcRefsAsRows, plainWords, provChip, provWords, solHtml, storedRunWords, storedStop, switchBuildHtml,
      TIMING, traceOtherChip, earlierChip, staleChip;
  function bind(h) {
    ({ AFTER_CHOICES, esc, fmtDurNs, fmtPctTile, fnShort, insassUnverifiedBadge, ktimeLead,
        ktimeScheduleChip, ktimeWithheld, ktimeWithheldCard, lookMeasured, lookOverviewHtml, lookTag,
        pcRefsAsRows, plainWords, provChip, provWords, solHtml, storedRunWords, storedStop, switchBuildHtml,
        TIMING, traceOtherChip, earlierChip, staleChip } = h);
  }
  // null when the reply does not say (a phase-A build has no version yet).
  const resultVid = (r) => (r && (r.version_id || (r.run && r.run.version_id))) || null;
  const HIST_KEY = "op:hist";    // localStorage: timing history per subject
  const HIST_MAX = 24;

  // 6 significant figures, trimming only fractional zeros (100000.4 must not become "1"), the whole part's thousands
  // grouped as people read them ("10,000,000", "12,345.5"); an exponent form, "NaN" and "Infinity" pass as they are.
  // A BigInt (an integer the .h5 names exactly) is grouped the same way, with every digit kept.
  function fmtNum(x) {
    const groupInt = (s) => s.replace(/\d+/, (w) => w.replace(/\B(?=(\d{3})+$)/g, ","));
    if (typeof x === "bigint") return groupInt(String(x));
    if (typeof x !== "number") return String(x);
    let s = Number.isInteger(x) ? String(x) : x.toPrecision(6);
    if (/[eE]/.test(s) || !Number.isFinite(x)) return s;
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    return groupInt(s);
  }
  const isFloatElem = (e) => e === "f32" || e === "f64" || e === "f16" || e === "bf16";
  // An integer buffer's value from the .h5 arrives as its decimal text (h5x._exact_values) and prints as the reply's
  // number does, so "show 256 values" changes no value's text ("1,024" before and after).
  function fmtVal(x, elem) {
    const s = fmtNum(!isFloatElem(elem) && typeof x === "string" && /^-?\d+$/.test(x) ? BigInt(x) : x);
    return (isFloatElem(elem) && typeof x === "number" && Number.isFinite(x)
            && s.indexOf(".") < 0 && !/[eE]/.test(s)) ? s + ".0" : s;
  }
  function fmtUs(us) {
    if (typeof us !== "number" || !isFinite(us)) return "?";
    return (us >= 1000) ? (us / 1000).toFixed(3) + " ms" : us.toFixed(2) + " µs";
  }
  // the same rule as stagebar.js fmtMs, so the ledger header and the bar never disagree
  function fmtStageMs(ms) {
    if (typeof ms !== "number" || !isFinite(ms)) return "?";
    ms = Math.round(ms);
    return ms >= 10000 ? (ms / 1000).toFixed(1) + " s" : ms + " ms";
  }
  function fmtBytes(n) {
    if (!(n > 0)) return "0 B";
    if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
    if (n >= 1024) return Math.round(n / 1024) + " kB";
    return n + " B";
  }
  function short(h) { return h ? esc(String(h).slice(0, 12)) : "?"; }

  // `stdout`: an object is a capture, null means not captured ("unavailable", never a fake empty), absent renders nothing.
  function stdoutHtml(sd, label) {
    if (sd === undefined) return "";
    const tag = label ? `<span class="se-note">${esc(label)}</span> ` : "";
    // alone in the Console, a sentence in the empty Console's box (execpane.css); a compare side keeps its tag
    if (sd === null)
      return `<div class="se-note se-stdout-na">${label ? tag + "printf output: unavailable on this backend"
        : "printf output is unavailable on this backend."}</div>`;
    const text = String(sd.text || "");
    // a sentence, as the Console of a stored run or of no run says its own nothing (execpane.css draws the box)
    if (!text)
      return `<div class="se-note se-stdout-empty">${label ? tag + "printed nothing." : "This run printed nothing."}</div>`;
    const n = text.replace(/\n$/, "").split("\n").length;
    // named as the Console tab's hover names it ("Nothing printed yet", "no printf output")
    return `<details class="se-stdout" open><summary>${tag}printf output ` +
      `(${n} line${n === 1 ? "" : "s"}` +
      (sd.truncated ? ", tail — earlier output dropped at the 64 KiB cap"
                    : "") + `)</summary><pre>${esc(text)}</pre></details>`;
  }
  function stdoutPairHtml(sd0, sd1, label1, label0) {
    if (sd0 === undefined && sd1 === undefined) return "";
    if (sd0 === null && sd1 === null) return stdoutHtml(null);
    if (sd0 && sd1 && sd0.text === sd1.text
        && !!sd0.truncated === !!sd1.truncated)
      return stdoutHtml(sd0, "both sides");
    return stdoutHtml(sd0, label0 || "original") + stdoutHtml(sd1, label1 || "patched");
  }

  function pctStr(a, b) {
    if (!(a > 0) || !(b > 0)) return "";
    const p = (b / a - 1) * 100;
    return (p >= 0 ? "+" : "−") + Math.abs(p).toFixed(1) + " %";
  }

  // Timing history: the previous run of the same subject. Panes owns localStorage access.
  const lsGet = Panes.lsGet, lsSet = Panes.lsSet;
  // a cpu-only server runs nothing again (panes_base.js cpuOnlyNow)
  const cpuNow = () => !!(Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  const HIST = lsGet(HIST_KEY, {});      // subject -> [{t, median_us, id, gpu}]
  // A bench pair (benchpair.js) is its own subject, "pair vs <its a side>", and b's time is the one remembered: a
  // pair's time is judged against its partner in one dispatch, so it is never a single run's previous run.
  const pairSide = (s) => (s && s.function ? s.function + (s.shape ? "@" + s.shape : "") +
    (s.patch_id ? " p" + s.patch_id : "") + (s.measured_from === "look" && s.version_id ? " at " + s.version_id : "")
    : "?");
  function subjectOf(r, fn) {
    const pair = r.mode === "pair";
    const b = (pair ? (r.b || {}).benchmark : r.benchmark || (r.patched || {}).benchmark) || {};
    // A phased run's part: the serve's canonical string of the settings its
    // server echoed (timing.phased), else, for a pair, whose timing carries none, its sides' echoed settings. A phased
    // time per launch is back to back with the L2 carried over, so it never shares a history with an unphased one or
    // with one of other phase lengths; an unphased subject is unchanged.
    const phasedPart = () => {
      const t = (r.timing || {}).phased;
      if (typeof t === "string" && t && t !== "off") return " · " + t;
      const ph = Array.isArray(b.phased) ? b.phased.find((x) => x && x.settings) : b.phased;
      const st = ph && typeof ph === "object" && ph.settings;
      if (!st || typeof st !== "object") return "";
      return " · phased " + Object.keys(st).sort().map((k) => k + "=" + st[k]).join(",");
    };
    const prep = b.l2_mode || (pair && (r.timing || {}).l2) ||
      (b.l2_flush === false ? "none" : b.l2_read_only ? "read" : b.l2_dirty ? "memset" : "memset_read");
    // a run of an unverified schedule never shares history with verified ones
    return (r.name || "?") + " · " + (fn || (pair ? (r.b || {}).function : r.function) || "?") + " · " +
      (pair ? "pair vs " + pairSide(r.a) : r.mode === "compare" ? "compare" : "run") + " · L2 " + prep +
      phasedPart() + (b.pre_steps ? " · pre-phase" : "") +
      ((r.unverified_schedule || (r.schedule_verdict &&
        r.schedule_verdict.state !== "verified")) ? " · unverified schedule" : "");
  }
  // returns the previous entry and records this run
  function recordTiming(r, fn, medianUs) {
    const subj = subjectOf(r, fn);
    const list = HIST[subj] || [];
    const prev = list.length ? list[list.length - 1] : null;
    // a withheld ABBA round has no time to remember
    const held = !!(r && (r.timing_withheld || (r.timing || {}).timing_withheld));
    if (!held && typeof medianUs === "number" && medianUs > 0) {
      // the spread and device too: a change is weighed by both runs' noise, on the same GPU only
      const b = (r.mode === "pair" ? r.b : r.mode === "compare" || (r.original && r.patched)
        ? (r.patched || {}).benchmark : r.benchmark) || {};
      const g = (r.execution || {}).gpu || {};
      list.push({ t: Date.now(), median_us: medianUs, id: r.run_id || null, gpu: g.device_name || null,
                  gpu_type: (r.run || {}).gpu_type || r.gpu_type || g.gpu_type_requested,
                  uuid: g.uuid || null, cv: typeof b.cv === "number" ? b.cv : null,
                  iters: typeof b.iters === "number" ? b.iters : null });
      while (list.length > HIST_MAX) list.shift();
      HIST[subj] = list;
      lsSet(HIST_KEY, HIST);
    }
    return prev;
  }
  function timingHistory(r, fn) {
    return (HIST[subjectOf(r, fn)] || []).slice();
  }

  function refSideName(r) {
    const ref = r && r.reference && typeof r.reference === "object" ? r.reference : null;
    if (!ref) return "ref";
    const sv = ref.version_id
      ? (typeof KVName !== "undefined" && KVName && KVName.short ? KVName.short(ref.version_id) : String(ref.version_id).slice(0, 10))
      : "";
    if (ref.function) {
      const fn = typeof FnNames !== "undefined" && FnNames && FnNames.label
        ? FnNames.label(ref.function) : String(ref.function);
      return "ref " + fn + (sv ? " (" + sv + ")" : "");
    }
    if (ref.kind === "stated") return sv ? "source ref " + sv : "source ref";
    if (ref.kind === "version") return sv || ref.label || "ref";
    return sv ? "ref " + sv : (ref.label || "ref");
  }
  // The two sides of a compare: original vs pN, "applied" while an apply is pending, or ref vs current.
  function sideNames(r, c) {
    c = c || {};
    const hasRef = !!(r && (r.reference || (((r.run || {}).cubins || {}).original || {}).ref_version_id));
    if (c.ref && !(r && r.reference)) return { a: "ref", b: "current" };
    const top = c.topId != null ? c.topId : ((r && r.patch_id) || 0);
    const vsRef = !!(c.ref || hasRef);
    return { a: vsRef ? refSideName(r) : "original", b: c.pending ? "applied" : vsRef && !top ? "current" : "p" + top };
  }

  function provenanceHtml(r, topId, fn, sides) {
    sides = sides || { a: "original", b: "p" + topId };
    const run = r.run || {}, L = run.launch || r.launch || {}, cub = run.cubins || {};
    const inp = (run.input && run.input.resolved) || [];
    const patt = inp.length ? inp[0].pattern : "lis";
    let ispec = `fill: <b>${esc(patt)}</b>`;
    if (patt === "randn" && inp.length) ispec += ` seed ${inp[0].seed}`;
    if (r.input_set && r.input_set.nonfinite) ispec += ` with ${esc(String(r.input_set.nonfinite))} NaN and Inf values in each generated float input`;
    if (patt === "constant" && inp.length) ispec += ` = ${esc(String(inp[0].value))}`;
    if (inp.some(b => b.pattern !== patt)) ispec += " (per-buffer overrides)";
    const scal = (r.params || []).filter(p => p.kind === "scalar")
      .map(p => `${esc(p.name)}=${esc(String(p.value))}`).join(" ");
    const solo = (topId == null);
    let hashChip;
    if (solo) {
      const ex = cub.executed || {};
      const m = ex.matches_stack;
      hashChip = `<span class="se-hashes" title="sha256 of the executed cubin: ${esc(ex.sha256 || r.cubin_sha256 || "?")}">` +
        `cubin <code>${short(ex.sha256 || r.cubin_sha256)}</code>` +
        (m === false ? ` <b class="rc-stale" title="the cubin that ran does not match this patch's recorded cubin">&#9888; STALE</b>` : "") + `</span>`;
    } else {
      const oh = cub.original || {}, ph = cub.patched || {};
      const match = ph.matches_stack;
      hashChip = `<span class="se-hashes" title="sha256 of the cubins that ran" data-tip="help">` +
        `${esc(sides.a)} <code>${short(oh.sha256)}</code> &rarr; ${esc(sides.b)} ` +
        `<code>${short(ph.sha256)}</code>` +
        (match === false ? ` <b class="rc-stale" title="the cubin that ran does not match this patch's recorded cubin">&#9888; STALE</b>`
          // with no recorded hash the run cannot be checked, which must not read as a match
          : match !== true ? ` <span class="se-note" title="this patch has no recorded cubin to check the run against">(no recorded hash)</span>` : "") +
        `</span>`;
    }
    // One box a fact, its "·" glued to the end of the box before it: the head wraps between facts, so a line never
    // starts with a "·" and a label never leaves its value ("fill:" and "lis"). The runner's chips have borders that
    // part them from the next fact, and a "·" after their box would sit at the pane's edge once they wrap.
    const prov = (window.Boundary && (r.execution || r.runner))
      ? Boundary.provHtml(r.execution, r.runner, null, r.params)
      : `<span class="ed-stopgap">runner: ${esc(r.runner || "")}</span>`;
    const facts = [`<b>${solo ? "run" : `${esc(sides.a)} vs ${esc(sides.b)}`}</b>`,
      insassUnverifiedBadge(r).replace(/\s*&middot;\s*$/, ""),
      r.reference?.schedule_verdict && insassUnverifiedBadge(r.reference).replace(/\s*&middot;\s*$/, " (reference)"),
      `<code>${esc(fn || r.function || "")}</code> &lt;&lt;&lt;${(L.grid || []).join(",")} / ` +
        `${(L.block || []).join(",")}&gt;&gt;&gt;` + (L.shmem ? ` +${L.shmem}B smem` : ""),
      ispec,
      Array.isArray(r.stored_launch) && r.stored_launch.length ? rememberedChip(r.stored_launch) : "",
      scal, hashChip, prov,
      ...(solo ? (serverTimesBits(r).length ? serverTimesBits(r) : [`${r.elapsed_ms} ms`])
               : [`gpu leg ${(r.original || {}).elapsed_ms}+${(r.patched || {}).elapsed_ms} ms`,
                  serverMsOf(r) != null ? `server ${esc(String(serverMsOf(r)))} ms` : ""])].filter(Boolean);
    return `<div class="se-runtitle">` +
      facts.map((f, i) => `<span>${f}${i < facts.length - 1 && f !== prov ? "&nbsp;&middot;" : ""}</span>`).join("") +
      `</div>` +
      (r.stale_warning ? PanesBase.noteHtml(r, "stale", `<div class="se-verdict"><span class="se-reason">` +
        `&#9888; ${esc(r.stale_warning)}</span></div>`) : "") +
      (r.persist_warning ? PanesBase.noteHtml(r, "persist", `<div class="se-note" style="color:var(--warn)">` +
        `&#9888; ${esc(r.persist_warning)}</div>`) : "") +
      (r.h5_note ? `<div class="se-note">${esc(r.h5_note)}</div>` : "");
  }

  // Values (studio/kernelscope/docs/OUTPUT_PANE.md): `idx` not `lane`, the first FIRST_N rows, outputs first, abs and
  // rel deltas, identical buffers as a chip, the first 3 differences with counts and tolerance.
  const FIRST_N = 10;   // the head glimpse (abi.HEAD_ELEMS) shows whole
  const MORE_N = 256;   // an opened row's values when the reader asks for more, never past what the run downloaded
  const FIRST_DIFFS = 3;

  function roleBadge(role) {
    return role ? ` <span class="op-role op-role-${esc(role)}">${esc(role)}</span>` : "";
  }
  function shapeStr(o) {
    const sh = (Array.isArray(o.shape) && o.shape.length > 1)
      ? o.shape.map((n) => esc(fmtNum(n))).join("&times;") : esc(fmtNum(o.count != null ? o.count : (o.values || []).length));
    return `${esc(o.elem || "?")}[${sh}]`;
  }
  // the flat index plus row-major coordinates for a 2-D or 3-D buffer: "12 (0,12)"
  function idxCell(i, shape) {
    if (!Array.isArray(shape) || shape.length < 2) return esc(String(i));
    let rem = i;
    const co = new Array(shape.length);
    for (let d = shape.length - 1; d >= 0; d--) {
      const s = Math.max(1, shape[d] | 0);
      co[d] = rem % s; rem = Math.floor(rem / s);
    }
    return `${esc(String(i))} <span class="op-coord">(${co.join(",")})</span>`;
  }
  function roleRank(role) { return role === "output" ? 0 : role === "inout" ? 1 : role === "input" ? 2 : 1; }
  function outputsFirst(list) {
    return list.map((o, i) => [o, i]).sort((a, b) =>
      (roleRank(a[0].role) - roleRank(b[0].role)) || (a[1] - b[1])).map(x => x[0]);
  }
  // |Δ| as a share of the reference. A zero reference has no share to give, so a difference from it says so in
  // words; a tiny nonzero reference keeps its true share (1e-38 against 2e-38 is 1).
  const REL_ZERO_REF = "n/a (ref 0)";
  function relOf(abs, ref) {
    if (typeof abs !== "number" || !Number.isFinite(abs)) return abs;
    const d = Math.abs(typeof ref === "number" ? ref : 0);
    if (d === 0) return abs === 0 ? 0 : REL_ZERO_REF;
    return abs / d;
  }
  // A client fallback when the server sent no first_diffs.
  function computeFirstDiffs(ref, out, k) {
    const n = Math.min((ref || []).length, (out || []).length), res = [];
    for (let i = 0; i < n && res.length < (k || FIRST_DIFFS); i++) {
      const a = ref[i], b = out[i];
      if (a === b) continue;
      if (typeof a === "number" && typeof b === "number" && Number.isNaN(a) && Number.isNaN(b)) continue;
      const abs = (typeof a === "number" && typeof b === "number") ? Math.abs(b - a) : NaN;
      res.push({ idx: i, ref: a, out: b, abs, rel: relOf(abs, a) });
    }
    return res;
  }
  function countDiffs(ref, out) {
    const n = Math.min((ref || []).length, (out || []).length);
    let c = 0;
    for (let i = 0; i < n; i++) if (ref[i] !== out[i]) c++;
    return c;
  }
  // the tolerance lives in the plan file (`atol`/`rtol`, or per buffer `tol = {name: {...}}`)
  function tolHtml(v) {
    if (!v || (v.atol == null && v.rtol == null)) return "";
    return `<span class="op-tol">tolerance ` +
      `${v.atol != null ? "atol " + esc(fmtNum(v.atol)) : ""}${v.atol != null && v.rtol != null ? " / " : ""}` +
      `${v.rtol != null ? "rtol " + esc(fmtNum(v.rtol)) : ""} ` +
      `(<a href="#" class="op-tol-link" data-tab="launch">plan</a>)</span>`;
  }
  // A differing buffer's worst element, with its value on each side, always on the card's second line: the first
  // differences by index can miss it. Nonfinite values pass as the server's words, as fmtVal shows them elsewhere.
  // Its values come from the detail's sides (A, B: sideOf) where they hold the index, else from the server's entry.
  function worstHtml(w, elem, shape, labelA, labelB, A, B) {
    if (!w || typeof w !== "object" || w.idx == null) return "";
    const r = rowOf((A && A(w.idx)) || replyVal(w.ref, elem), (B && B(w.idx)) || replyVal(w.out, elem), w, elem);
    return `<div class="se-note op-worst">worst: idx ${idxCell(w.idx, shape)} &middot; ${esc(labelA)} ` +
      `${r.ta} &middot; ${esc(labelB)} ${r.tb}` +
      // a nonfinite difference arrives as a word ("Infinity", "NaN"), spelled as the first differences spell it
      (r.mark !== false && r.abs !== "&mdash;" ? ` &middot; &Delta; ${r.abs}` : "") + `</div>`;
  }
  // The server's first differences, each value from the detail's sides (A, B: sideOf) where they hold its index, else
  // from the server's entry; Δ rel only for floats.
  function firstDiffsHtml(list, elem, shape, labels, A, B) {
    if (!list || !list.length) return "";
    const L = labels || { a: "ref", b: "out" }, rel = isFloatElem(elem);
    const rows = list.slice(0, FIRST_DIFFS).map(d => {
      const r = rowOf((A && A(d.idx)) || replyVal(d.ref, elem), (B && B(d.idx)) || replyVal(d.out, elem), d, elem);
      return `<tr${r.mark !== false ? ' class="se-dl"' : ""}><td>${idxCell(d.idx, shape)}</td><td>${r.ta}</td>` +
        `<td>${r.tb}</td><td>${r.abs}</td>` + (rel ? `<td>${r.rel}</td>` : "") + `</tr>`;
    }).join("");
    const n = Math.min(list.length, FIRST_DIFFS);
    return `<div class="op-firstdiffs-wrap"><div class="se-note op-firstdiffs-cap">first ${n} difference${n === 1 ? "" : "s"}, by index</div>` +
      `<table class="se-runtab op-firstdiffs">` +
      `<tr><th>idx</th><th>${esc(L.a)}</th><th>${esc(L.b)}</th><th>&Delta; abs</th>` + (rel ? `<th>&Delta; rel</th>` : "") +
      `</tr>` + rows + `</table></div>`;
  }


  // The worker's per-output compare (run_cubin@1 outputs[].expected) or the host-side bf16 verdict.
  // A missing boolean is unknown; any explicit failure wins across aliases.
  function expectedState(ev) {
    if (!ev || typeof ev !== "object") return null;
    const any = (val) => ["pass", "ok", "allclose"].some(k => ev[k] === val);
    // a pass over zero elements compared nothing (run_outcome._expected_state)
    return any(false) ? "fail" : any(true) && ev.numel !== 0 ? "pass" : "unknown";
  }
  function expectedVerdictHtml(ev, elem, shape, E, B) {
    const st = expectedState(ev);
    if (!st) return "";
    const pass = st === "pass", fail = st === "fail";
    if (ev.compare === "set") {
      // set_row: rows judged as unordered multisets, exactly, so no tolerance or position difference applies
      const rows = ev.rows != null ? grp(ev.rows) : "?";
      return `<div class="op-expected ${pass ? "op-pass" : fail ? "op-fail" : ""}" ` +
        `title="${ev.set_row != null ? `each row of ${esc(grp(ev.set_row))} elements` : "each row"} was compared with the reference row as a set, in any order" data-tip="help">` +
        (pass ? `&#10003; same sets in all ${esc(rows)} rows` : fail ? `&#10007; ${esc(grp(ev.bad_rows))} of ${esc(rows)} rows hold other elements`
              : "expected: " + esc(String(ev.reason || ev.why || "not compared"))) +
        (fail && ev.why ? ` <span class="se-note">${esc(String(ev.why))}</span>` : "") + `</div>`;
    }
    const mabs = ev.max_abs_diff != null ? ev.max_abs_diff : ev.max_abs;
    const mrel = ev.max_rel_diff != null ? ev.max_rel_diff : ev.max_rel;
    const nbad = ev.n_bad != null ? ev.n_bad : ev.mismatches;
    const bits = [];
    if (mabs != null) bits.push(`max |&Delta;| ${esc(fmtNum(mabs))}`);
    // a difference at a zero reference has no share, so max rel covers the rest and the count says so
    const zref = ev.zero_ref_diffs > 0 ? ev.zero_ref_diffs : 0;
    if (mrel != null && !(zref && mrel === 0)) bits.push(`max rel ${esc(fmtNum(mrel))}`);
    if (zref) bits.push(`${esc(grp(zref))} at a zero reference (rel n/a)`);
    if (ev.n_diff != null) bits.push(`${esc(ev.n_diff)} differ`);
    if (nbad != null) bits.push(`${esc(nbad)} beyond tol`);
    if (ev.first_diff_index != null && ev.first_diffs == null) bits.push(`first diff ${esc(ev.first_diff_index)}`);
    const tol = tolHtml({ atol: ev.atol, rtol: ev.rtol });
    return `<div class="op-expected ${pass ? "op-pass" : fail ? "op-fail" : ""}" ` +
      `title="the full buffer was compared against the plan's expected values" data-tip="help">` +
      (pass ? "&#10003; matches expected" : fail ? "&#10007; differs from expected"
            : "expected: " + esc(String(ev.reason || ev.why || "not compared"))) +
      (bits.length ? ` <span class="se-note">${bits.join(" &middot; ")}</span>` : "") +
      (tol ? " &middot; " + tol : "") + `</div>` +
      (fail || (ev.n_diff > 0) ? firstDiffsHtml(ev.first_diffs, elem, shape, { a: "ref", b: "out" }, E, B) : "");
  }

  // ---- The Overview's buffer table, which repeats nothing. One row a buffer says
  // it once: its check, its largest difference, its first values and what the run's .h5 holds of it. A click on a
  // row opens what the row cannot hold, under it: the first differences, then the first values those do not show.
  const PEEK_N = 8;
  // a row the reader opened (true) or closed (false), by buffer name, so a repaint keeps it; a failing row opens
  // by itself until the reader closes it
  const OV_OPEN = new Map();
  // the rows whose opened values show MORE_N rather than FIRST_N, by the same key
  const OV_MORE = new Set();
  // each drawn row's detail builder, by its run and then its key, so the control redraws that row alone, in place,
  // even while a rebuild holds the rest of the pane (outputpane.js wireOverviewLinks). The runs drawn last are kept
  // whole, however many buffers they have: a run on screen never loses a row's builder.
  const OV_DETAIL = new Map();
  // A builder carries what a press reads from the run's .h5 for its row (fileReadOf), as `read`, and the row's first
  // values (peekHtml's arguments), as `peek`, so the row's preview is drawn again once the read lands.
  function keepDetail(r, key, build, read, peek) {
    const rid = String((r && r.run_id) || "");
    const rows = OV_DETAIL.get(rid) || new Map();
    OV_DETAIL.delete(rid); OV_DETAIL.set(rid, rows);
    while (OV_DETAIL.size > 4) OV_DETAIL.delete(OV_DETAIL.keys().next().value);
    if (read) build.read = read;
    if (peek) build.peek = peek;
    rows.set(key, build);
    return build();
  }
  function detailBuilder(key) {
    for (const rows of OV_DETAIL.values()) if (rows.has(key)) return rows.get(key);
    return null;
  }
  // What a press read from the run's .h5 for a row whose reply carries only a head, by the row's key (run and buffer),
  // so a second press reads nothing: {wait, at} while the read is in flight, {b, a} once read (b the side under test or
  // a single run's values, a the other side's when the file holds them, each from index 0), {failed, why} or {gone}.
  // outputpane.js readH5More fills it and keeps the last 64 rows.
  const OV_FILE = new Map();
  // How many of a buffer's values the run's .h5 holds, by the reply (h5store.js fromReply): a head-only run's file
  // pages its whole copy home on the first read. 0 for a run that wrote no .h5.
  function fileHeld(r, o) {
    const HS = window.H5Store;
    if (!HS || !r || !r.h5_path || !r.run_id) return 0;
    const b = HS.fromReply(r).find(x => x.param != null ? x.param === o.param : x.name === String(o.name));
    if (!b || b.state === "none") return 0;
    // a fetch stops at the cap Saved outputs put on the buffer (h5store.js `to`)
    if (b.state === "fetch" && b.to != null) return b.to;
    return b.state === "fetch" && typeof b.count === "number" ? b.count : (b.kept || 0);
  }
  // What a press reads from the run's .h5 for a row whose reply carries FIRST_N or fewer values of a side while the
  // file holds more, or null when the file adds nothing. `o` is the side under test (a single run's output, or a
  // compare's patched side) and `a` a compare's other side. `n` is how many values of each side the file can show (at
  // most MORE_N), and `a` says where the other side's values are: "ref" in its ref_ dataset, because the reply cut
  // that side to a head only when the file holds it whole (serve/run/readback.py trim_compare_values); "same" in this
  // side's own dataset, because the compare found the two bit-identical over every value the reply cut; "" in the
  // reply, which carries all of them, or MORE_N of them (a stored table keeps no more: serve/run/records.py
  // table_of). `e` asks for the plan's expected values too, when the row has an expected check: the file keeps them as
  // expected_<p> beside a compare's ref_<p> (serve/run_h5.py), and a file written before that kept them in ref_<p>
  // when ref_ was not the other side (outputpane_views.js sliceH5More reads either).
  // A reply that carries more than a head still reads the file when JSON rounded a value of `o` the press shows
  // (`exact`): the file names every digit. A compare's other side then comes from the file only as above,
  // when the reply cut it, and else keeps the reply's rounded values.
  function fileReadOf(r, o, role, a, v) {
    const bv = o.values || [], av = a ? (a.values || []) : null;
    const got = av ? Math.min(bv.length, av.length) : bv.length;
    const exact = got > FIRST_N && bv.slice(0, MORE_N).some(x => roughInt(x, o.elem));
    if ((got > FIRST_N && !exact) || !Number.isInteger(o.param)) return null;
    let aLen = Infinity, how = "";
    if (av) {
      const rb = Number.isFinite(a.read_back) ? a.read_back : av.length;
      how = rb <= av.length || av.length >= MORE_N ? "" : v && v.identical === true ? "same" : role === "input" ? "" : "ref";
      aLen = how === "same" ? Math.min(rb, Number.isFinite(v.read_back) ? v.read_back : rb) : how ? rb : av.length;
    }
    const n = Math.min(MORE_N, Math.max(bv.length, fileHeld(r, o)), aLen);
    if (n <= got && !exact) return null;
    return { path: String(r.h5_path), param: o.param, role: role === "input" ? "input" : "output", elem: o.elem, n, got,
             exact, a: how, aLen, headB: bv.slice(0, n), headA: how === "ref" ? av.slice(0, n) : null,
             e: !!expectedState(o.expected_verdict) };
  }
  // ---- What a buffer's detail shows of each value, and whether two values differ: one source for the values table, the
  // first differences and the worst line, so they never disagree.
  // A reply's number is not the value when JSON could not carry it: an integer past 2**53 arrives as the nearest double.
  const roughInt = (x, elem) => typeof x === "number" && Number.isInteger(x) && !Number.isSafeInteger(x) && !isFloatElem(elem);
  const replyVal = (v, elem) => v === undefined ? null : { v, exact: !roughInt(v, elem) };
  // One side of a detail: at index i, the .h5's exact value once read, else the reply's {v, exact}, else null.
  function sideOf(file, reply, elem) {
    return (i) => Array.isArray(file) && i < file.length ? { v: file[i], exact: true }
      : Array.isArray(reply) && i < reply.length ? replyVal(reply[i], elem) : null;
  }
  // Whether a row differs. Two exact values differ as their values do (sameExact: a NaN pair and a same-sign infinity
  // pair agree, -0 is not 0), and a row the server lists (`s`, its entry for this index) stays marked, since its
  // compare also counts bit differences (a NaN's payload) that no value shows. A rounded value cannot say: only the
  // server's list marks its row, and `rough` says so (the values table's caption).
  function markOf(x, y, s) {
    if (x && y && x.exact && y.exact) {
      const d = deltaOf(x.v, y.v) || {};
      return { mark: !!s || !sameExact(x.v, y.v), abs: d.abs, rel: d.rel };
    }
    if (s) return { mark: true, abs: s.abs, rel: s.rel, rough: true };
    return { mark: false, rough: true };
  }
  // A value's plain text: a rounded integer as its double's own digits after ≈.
  const roughText = (x, elem) => roughInt(x, elem) ? `\u2248${fmtNum(BigInt(x))}` : fmtVal(x, elem);
  // A value cell: a rounded integer's tip says why it is approximate. A number of five or more thousands groups may
  // wrap once, before its last four (style.css .ov-long), so a narrow pane breaks a 64-bit integer rather than cutting
  // it off, and every wrapped cell breaks at the same group, which keeps a row's digits lined up; a 10-digit number
  // ("-2,147,483,648") never breaks.
  function valText(x, elem) {
    const rough = roughInt(x, elem), s = rough ? fmtNum(BigInt(x)) : fmtVal(x, elem);
    const m = /^(-?\d{1,3}(?:,\d{3})*,)(\d{3}(?:,\d{3}){3}(?:\.\d+)?)$/.exec(s);
    const t = m ? `<span class="ov-long">${m[1]}<wbr>${m[2]}</span>` : esc(s);
    return rough ? `<span class="ov-rough" title="rounded in transfer: the run's reply carries this ` +
      `integer as the nearest double">&asymp;${t}</span>` : t;
  }
  // Two differing values with just enough digits to tell them apart (1.0 and 1.0000000001, -0.0 and 0.0); values that
  // already read apart keep the usual text.
  function pairText(x, y, elem) {
    const X = x && typeof x === "object" ? x : replyVal(x, elem), Y = y && typeof y === "object" ? y : replyVal(y, elem);
    const sx = valText(X.v, elem), sy = valText(Y.v, elem);
    if (sx !== sy || !X.exact || !Y.exact || typeof X.v !== "number" || typeof Y.v !== "number") return [sx, sy];
    const at = (v, p) => {
      let t = Object.is(v, -0) ? "-0" : v.toPrecision(p);
      if (!/[eE]/.test(t) && t.indexOf(".") >= 0) t = t.replace(/0+$/, "").replace(/\.$/, "");
      return isFloatElem(elem) && Number.isFinite(v) && !/[.eE]/.test(t) ? t + ".0" : t;
    };
    for (let p = 6; p <= 17; p++) if (at(X.v, p) !== at(Y.v, p)) return [at(X.v, p), at(Y.v, p)];
    return [sx, sy];
  }
  // A difference without the trailing zeros of its mantissa: 1e-10, not 1.00000e-10.
  function deltaText(x) {
    return esc(fmtNum(x).replace(/(\.\d*?)0+(?=[eE])/, "$1").replace(/\.(?=[eE])/, ""));
  }
  // One row of any of the three displays: its two cells, whether it is marked, its Δ cells, and whether a value was
  // rounded in transfer (`rough`).
  function rowOf(x, y, s, elem) {
    const m = markOf(x, y, s);
    const [ta, tb] = m.mark ? pairText(x, y, elem) : [valText(x && x.v, elem), valText(y && y.v, elem)];
    const d = (k) => !m.mark ? "" : m[k] != null && m[k] !== "" ? deltaText(m[k]) : "&mdash;";
    return { ta, tb, mark: m.mark, abs: d("abs"), rel: d("rel"), rough: !!m.rough };
  }
  // An exact h5_slice's values (h5x._exact_values) as a row holds them: a float as its number, which the text names
  // exactly (a non-finite one keeps its word), and an integer as its decimal text, so a 64-bit one keeps every digit.
  function exactValues(p) {
    const vals = (p && p.values) || [];
    if (!/float/.test(String(p && p.dtype))) return vals;
    return vals.map(x => typeof x === "string" && !/^-?Infinity$|^NaN$/.test(x) ? Number(x) : x);
  }
  // A value as exact as it came: an integer's decimal text as a BigInt, anything else as it is.
  const exactOf = (x) => typeof x === "string" && /^-?\d+$/.test(x) ? BigInt(x) : x;
  // Whether two exact values are the same by value: two NaNs agree, as two infinities of one sign do (the full compare's
  // rule, serve/run/verdict.py on inputchecks), -0 is not 0 (a bit difference the server counts and the values show),
  // and an integer compares by every digit.
  function sameExact(x, y) {
    const X = exactOf(x), Y = exactOf(y);
    if (typeof X === "bigint" && typeof Y === "bigint") return X === Y;
    if (typeof X === "bigint" || typeof Y === "bigint") return Number(X) === Number(Y);
    return Object.is(X, Y);
  }
  // Two values' difference, {abs, rel}, or null when one is not a number: in BigInt between two integers, else in
  // doubles from the exact values. A NaN pair or a same-sign infinity pair is 0 apart, and a NaN or an infinity against
  // anything else is Infinity apart.
  const NONFINITE = { NaN: NaN, Infinity: Infinity, "-Infinity": -Infinity };
  function deltaOf(x, y) {
    const nf = (v) => typeof v === "string" && v in NONFINITE ? NONFINITE[v] : v;
    const fx = nf(x), fy = nf(y);
    if (typeof fx === "number" && typeof fy === "number" && (!Number.isFinite(fx) || !Number.isFinite(fy)))
      return Object.is(fx, fy) ? { abs: 0, rel: 0 } : { abs: Infinity, rel: Infinity };
    const X = exactOf(x), Y = exactOf(y);
    if (typeof X === "bigint" && typeof Y === "bigint") {
      const d = Y > X ? Y - X : X - Y;
      return { abs: d, rel: relOf(Number(d), Number(X)) };
    }
    const a = typeof X === "bigint" ? Number(X) : X, b = typeof Y === "bigint" ? Number(Y) : Y;
    if (typeof a !== "number" || typeof b !== "number") return null;
    const abs = Math.abs(b - a);
    return { abs, rel: relOf(abs, a) };
  }
  // A read's values as a row shows them, or why not: each side's file values must start with the reply's (a rounded
  // integer by its double), or they are not this run's, and a file that holds no more than the
  // reply adds nothing, unless it names digits the reply rounded (`exact`). `e`, the plan's expected values, has no
  // head in the reply to check.
  function fileReadResult(read, b, a, why, e) {
    const same = (r, f) => roughInt(r, read.elem) ? Number(f) === r : sameExact(r, f);
    const starts = (head, vals) => Array.isArray(vals) && head.length <= vals.length && head.every((x, i) => same(x, vals[i]));
    if (read.a === "same") a = Array.isArray(b) ? b.slice(0, read.aLen) : null;
    if (!starts(read.headB, b) || (read.a === "ref" && !starts(read.headA, a)))
      return { failed: true, why: "the .h5's values do not start with this run's" };
    if (!read.exact && Math.min(b.length, read.a ? a.length : read.aLen) <= read.got)
      return { failed: true, why: why || "the .h5 holds no more values" };
    return Object.assign({ b }, read.a ? { a } : {}, Array.isArray(e) ? { e } : {});
  }
  // The control that shows up to MORE_N of a row's downloaded values, or FIRST_N again; none when the run downloaded
  // no more than FIRST_N. It sits above the row's tables, so it stays put when the values table grows. `file` is what
  // the run's .h5 adds when the reply carries only a head: {held, both, wait, at, failed, why, gone, say}, or {gone, say}
  // for a stored run with no file, or {read, both} once its values are read (OV_FILE).
  function moreHtml(key, more, got, count, end, file) {
    const f = file || {}, can = Math.max(got, f.held || 0), H5_GONE = window.H5Store ? window.H5Store.GONE : "";
    // A file that has gone, in a stored run's table (`say`), which has no "in .h5" column to say so: a few words say
    // how much the row shows and why no more, beside the control, or in its place when the reload found no file.
    const total = typeof count === "number" && count > got ? count : can > got ? can : 0;
    const gone = f.gone && f.say && !more && !end && total ? `<span class="se-note" title="${esc(H5_GONE)}">` +
      `${esc(grp(got))} of ${esc(grp(total))} &middot; run file deleted</span>` : "";
    if (can <= FIRST_N || (end && !more)) return gone ? `<div class="ov-morebar">${gone}</div>` : "";
    const n = Math.min(MORE_N, can), all = typeof count === "number" && count > can ? count : can;
    // in flight, or the file has gone: the control stays where it is, and a press does nothing
    const wait = !more && !!f.wait, off = wait || (!more && !!f.gone);
    const tip = more ? `Show the first ${FIRST_N} values again`
      : f.gone ? H5_GONE
      : f.held || f.read ? `${f.read ? "Show" : "Read"} the first ${grp(n)} values from the run's .h5` + (f.both ? ", for both sides" : "")
      : (n < got ? `Show the first ${grp(n)} of the ${grp(got)} values this run downloaded`
                 : `Show all ${grp(got)} values this run downloaded`) + (all > got ? ` (${grp(all)} in all)` : "");
    // a file that has gone says so in the button's tip and the "in .h5" cells, or in the stored row's words
    const note = f.failed && !f.gone ? "could not read the .h5" : "";
    const side = end ? "" : gone ||
      (wait ? KElapsed.wait("reading the .h5…", f.at)
      : note ? `<span class="se-note ov-morenote" title="${esc(f.why || "")}">${note}</span>` : "");
    // a long table also ends with the control, so the reader collapses it from where they are (data-end)
    return `<div class="ov-morebar"><button type="button" class="ov-more" data-more="${esc(key)}"${end ? ' data-end="1"' : ""} ` +
      // not `disabled`, so the focus stays on it
      (off ? `aria-disabled="true" ` : "") + (wait ? `aria-busy="true" ` : "") +
      `aria-expanded="${more}" title="${esc(tip)}">show ${more ? FIRST_N : esc(grp(n))} values</button>` +
      // the wait and a read's note sit beside it, out of the table's sizing, so no column moves (style.css)
      (side ? `<span class="ov-moreside">${side}</span>` : "") + `</div>`;
  }
  // Whether a row's control shows the reply's values and reads nothing: the reply carries the values a read was for,
  // rounded (read.exact), and the file has gone. A failed read is tried again on the next press.
  function replyKept(read, f) {
    return !!(read && read.exact && f && f.gone && !f.b);
  }
  // The file part of a row's control: what the .h5 holds and how its read went, while the reply carries only a head.
  function fileMore(read, key) {
    if (!read || read.gone) return read;
    const f = OV_FILE.get(key) || {};
    // the reply's own values: the control shows them, and the file line and "in .h5" cells say the file has gone
    if (replyKept(read, f)) return {};
    return f.b ? { read: true, both: !!read.a }
      : { held: read.n, both: !!read.a, wait: !!f.wait, at: f.at, failed: !!f.failed, why: f.why, gone: !!f.gone,
          say: !!read.say };
  }
  // counts and differences with their thousands grouped, as people read them ("9,999,997", "4,096")
  function grp(x) {
    return typeof x === "number" && Number.isInteger(x) && Math.abs(x) >= 1000 ? x.toLocaleString("en-US") : fmtNum(x);
  }
  // a relative difference as a share of the expected value: "100 %", "4.2 %", "0.05 %"
  function pctText(rel) {
    if (typeof rel !== "number" || !Number.isFinite(rel)) return "";
    const p = rel * 100;
    return (p >= 10 ? Math.round(p).toLocaleString("en-US") : p >= 1 ? p.toFixed(1) : p >= 0.01 ? p.toFixed(2) : p > 0 ? "<0.01" : "0") + " %";
  }
  // the tolerance that judged a buffer, without the zero term: "atol 10,000,000", "rtol 0.001", "atol 0.01; rtol 0.001"
  // (a list of numbers joins with "; ", because a number's own thousands use ",")
  function tolText(v) {
    if (!v || (v.atol == null && v.rtol == null)) return "";
    const bits = [];
    if (v.atol != null && (v.atol !== 0 || !v.rtol)) bits.push("atol " + grp(v.atol));
    if (v.rtol != null && v.rtol !== 0) bits.push("rtol " + grp(v.rtol));
    return bits.join(" and ");
  }
  // A pass off by half its expected value or more passes only because the tolerance is that wide: the row says so.
  const LOOSE = 0.5;
  const evAbs = (v) => v.max_abs_diff != null ? v.max_abs_diff : v.max_abs != null ? v.max_abs : (v.worst && !Array.isArray(v.worst) ? v.worst.abs : null);
  const evRel = (v) => v.max_rel_diff != null ? v.max_rel_diff : v.max_rel != null ? v.max_rel : (v.worst && !Array.isArray(v.worst) ? v.worst.rel : null);
  // A buffer's check against the plan's expected values (the worker's per-output compare or the host's bf16 one):
  // {kind: equal | tol | differ | unknown, html, title, mabs, mrel, loose}, or null when the plan expects nothing.
  function expCheck(ev) {
    const st = expectedState(ev);
    if (!st) return null;
    // a buffer cut to fit the run was compared on its first values only (serve/run/verdict.py _judged_part)
    if (st === "unknown")
      return { kind: "unknown", html: `<span class="se-note">${ev.unverified_beyond_window && ev.numel != null && ev.count != null
                 ? `only ${grp(ev.numel)} of ${grp(ev.count)} compared` : "not compared"}</span>`,
               title: String(ev.reason || ev.why || "The expected values were not compared.") };
    if (ev.compare === "set") {
      // set_row: each row against the reference's as an unordered multiset, exactly (verdict.py _host_set_verdict)
      const rows = ev.rows != null ? grp(ev.rows) : "?", k = ev.set_row != null ? grp(ev.set_row) : "?";
      if (st === "fail")
        return { kind: "differ", title: String(ev.why || ""),
                 html: `<span class="rc-stale">differs</span> <span class="se-note">${esc(grp(ev.bad_rows))} of ${esc(rows)} rows hold other elements</span>` };
      return { kind: "equal", html: `<span class="rc-ok">same sets</span>`,
               title: `Each of the ${rows} rows of ${k} holds the reference row's elements, in any order (exact).` };
    }
    const mabs = evAbs(ev), mrel = evRel(ev), nbad = ev.n_bad != null ? ev.n_bad : ev.mismatches;
    const n = ev.numel != null ? ` of ${grp(ev.numel)}` : "";
    const ndiff = ev.n_diff != null ? `${grp(ev.n_diff)}${n} elements differ from the expected values. ` : "";
    const tol = tolText(ev);
    const zref = ev.zero_ref_diffs > 0 ? ev.zero_ref_diffs : 0;
    if (st === "fail")
      return { kind: "differ", mabs, mrel, zref, title: ndiff + (tol ? `The tolerance is ${tol}.` : ""),
               html: `<span class="rc-stale">differs</span>` +
                 (nbad != null ? ` <span class="se-note">${esc(grp(nbad))} beyond tolerance</span>` : "") };
    if (ev.exact === true || mabs === 0 || ev.n_diff === 0)
      return { kind: "equal", html: `<span class="rc-ok">equal</span>`,
               title: "Every element equals the plan's expected value." };
    const loose = typeof mrel === "number" && mrel >= LOOSE;
    return { kind: "tol", mabs, mrel, zref, loose, tol,
             title: ndiff + `Each is within the plan's tolerance${tol ? " (" + tol + ")" : ""}.` +
               (loose ? ` They are off by up to ${pctText(mrel)} of the expected values, so this passes only because the tolerance is that wide.` : ""),
             html: `<span class="${loose ? "ov-loose" : "ov-within"}">within tolerance</span>` };
  }
  function deltaHtml(ck) {
    if (!ck || ck.mabs == null || ck.mabs === 0) return "";
    // an infinite share ("Infinity" against a NaN) has no percentage, so no empty brackets either; a difference
    // at a zero reference has no share at all, so it says so rather than "0 %"
    const share = ck.mrel != null && !(ck.zref && !(ck.mrel > 0)) ? pctText(ck.mrel) : "";
    const pct = ck.zref ? (share ? share + "; " : "") + `rel n/a at ${grp(ck.zref)} zero ref${ck.zref === 1 ? "" : "s"}` : share;
    return `<span class="${ck.loose ? "ov-loose" : ck.kind === "differ" ? "rc-stale" : ""}">${esc(grp(ck.mabs))}` +
      (pct ? ` <span class="ov-rel">(${esc(pct)})</span>` : "") + `</span>`;
  }
  // The first values a detail shows that its first-differences table does not, as one idx | value table.
  function valuesTabHtml(idxs, vals, o, caption) {
    if (!idxs.length) return "";
    const more = typeof o.count === "number" && o.count > vals.length ? o.count : vals.length;
    return `<div class="op-firstdiffs-wrap"><div class="se-note op-firstdiffs-cap">${esc(caption)}` +
      (more > idxs[idxs.length - 1] + 1 ? ` <span class="op-dim">(${esc(grp(more))} in all: the H5 Explorer opens every value)</span>` : "") +
      `</div><table class="se-runtab"><tr><th>idx</th><th>value</th></tr>` +
      idxs.map(i => `<tr><td>${idxCell(i, o.shape)}</td><td>${valText(vals[i], o.elem)}</td></tr>`).join("") + `</table></div>`;
  }
  // the worker's worst list ([{index, want, got, abs_diff}]) or a compare's worst ({idx, ref, out, abs}), as one shape
  function worstOf(w) {
    const x = Array.isArray(w) ? w[0] : w;
    if (!x || typeof x !== "object") return null;
    const idx = x.idx != null ? x.idx : x.index;
    return idx == null ? null : { idx, ref: x.ref !== undefined ? x.ref : x.want, out: x.out !== undefined ? x.out : x.got,
                                  abs: x.abs != null ? x.abs : x.abs_diff };
  }
  // What a single run's row opens: the first differences from the expected values, the largest one when those miss
  // it, and the first values the differences do not already show.
  function singleDetailHtml(o, key, read) {
    const ev = o.expected_verdict || null, file = (read && OV_FILE.get(key)) || {};
    // once the .h5 is read, its exact values, which start with the reply's (fileReadResult)
    const vals = Array.isArray(file.b) ? file.b : (o.values || []);
    const B = sideOf(file.b, o.values, o.elem), E = sideOf(file.e, null, o.elem);
    const fd = ev && Array.isArray(ev.first_diffs) ? ev.first_diffs.slice(0, FIRST_DIFFS) : [];
    const shown = new Set(fd.map(d => d.idx));
    const w = ev ? worstOf(ev.worst) : null;
    // the largest difference has its own table when the first differences miss it, and then the values leave it out
    const worst = !!(w && w.abs && !shown.has(w.idx));
    const more = OV_MORE.has(key) && vals.length > FIRST_N;
    const rest = [];
    for (let i = 0; i < Math.min(vals.length, more ? MORE_N : FIRST_N); i++)
      if (!shown.has(i) && !(worst && i === w.idx)) rest.push(i);
    const tab = valuesTabHtml(rest, vals, o, fd.length ? "the other first values" : "first values");
    // the worst line heads the tables on a line of its own (style.css)
    return moreHtml(key, more, vals.length, o.count, false, fileMore(read, key)) +
      (worst ? worstHtml(w, o.elem, o.shape, "expected", "value", E, B) : "") +
      firstDiffsHtml(fd, o.elem, o.shape, { a: "expected", b: "value" }, E, B) + tab + moreHtml(key, more, vals.length, o.count, true);
  }
  // A row's first values: the .h5's exact ones once a press read them (by the row's key), else the reply's, a rounded
  // one with ≈ as the values table shows it.
  function peekHtml(vals, elem, count, key) {
    const f = key ? OV_FILE.get(key) : null;
    if (f && Array.isArray(f.b)) vals = f.b;
    if (!vals || !vals.length) return "";
    const more = vals.length > PEEK_N || (typeof count === "number" && count > vals.length);
    // "; " between values, since each value groups its thousands with "," ("0; 1,024; 2,048")
    const s = vals.slice(0, PEEK_N).map(x => roughText(x, elem)).join("; ") +
      (more ? /* not a wait: an abbreviated value or static text. */ "; …" : "");
    return `<span class="ov-vals" title="${esc(s)}">${esc(s)}</span>`;
  }

  function rolesOf(r) {
    const roles = {};
    (r.params || []).forEach(p => { if (p.kind === "buffer") roles[p.param != null ? p.param : p.name] = p.role; });
    (r.params || []).forEach((p, i) => { if (p.kind === "buffer" && p.role) roles[i] = p.role; });
    return roles;
  }

  // A row's detail, kept by its key, with what a press reads from the run's .h5 when the reply carries only a head, or
  // {gone} for a stored run whose file the serve no longer has. A stored run's table (storedTableHtml) has no "in .h5"
  // column, so its rows say a gone file themselves (`say`, moreHtml).
  function detailOf(r, name, build, readOf, peek) {
    const read = r && r.h5_path ? readOf() : r && r.stored ? { gone: true } : null;
    if (read && r.stored) read.say = true;
    return keepDetail(r, rowKey(r, name), () => build(read), read, peek);
  }
  // A single run's rows, outputs first.
  function singleRowsOf(r) {
    const roles = rolesOf(r);
    return outputsFirst((r.outputs || []).map(o => Object.assign({}, o, { role: o.role || roles[o.param] }))).map(o => {
      const vals = o.values || [], off = o.read_back === 0 && !vals.length;
      // the worker compares the whole buffer even with its capture off: its check comes first
      const ck = expCheck(o.expected_verdict) || (off ? { kind: "off", html: `<span class="se-note">capture off</span>` } : null);
      const ev = o.expected_verdict || {};
      const opens = !off && ((Array.isArray(ev.first_diffs) && ev.first_diffs.length > 0) || vals.length > PEEK_N ||
        (Array.isArray(o.shape) && o.shape.length > 1 && vals.length > 0));
      return { name: String(o.name), role: o.role, shape: shapeStr(o), values: vals, elem: o.elem, check: ck, count: o.count,
               delta: deltaHtml(ck), detail: opens ? detailOf(r, o.name, (read) => singleDetailHtml(o, rowKey(r, o.name), read),
                                                              () => fileReadOf(r, o, o.role, null, null), [vals, o.elem, o.count]) : "" };
    });
  }



  // What a compare row judged: its read_back, since a compare reply may carry only a head of the values.
  function comparedLen(o) {
    return Number.isFinite(o.read_back) ? o.read_back : (o.values || []).length;
  }
  // A comparison's counts cover what was judged, independently of the values downloaded for display.
  function comparedPopulation(row, a, b) {
    if (row.whole_by && Number.isFinite(row.judged_elements)) return row.judged_elements;
    // both sides' whole-buffer digests are equal (verdict.py "digest+window"): every element is bit-identical,
    // an input's included, whatever the window read back
    if (digestWhole(row)) return row.count;
    return Math.min(readBackOf(row, a), readBackOf(row, b));
  }
  // verdict.py marks a "digest+window" row identical only when both digests are equal, and a stored run's
  // table (records.py) keeps identical but not digest_equal, so a reload reads identical
  function digestWhole(row) {
    return row.compared === "digest+window" && row.identical === true && Number.isFinite(row.count);
  }
  // A buffer judged on its read-back window alone says so, and why the GPU server did not judge every element
  // (verdict.py's whole_unavailable), so a partial count never reads as the whole compare.
  function windowOnly(row, n, count) {
    if (row.whole_by || digestWhole(row) || typeof count !== "number" || n == null || n >= count) return "";
    return " Only the read-back window was compared" +
      (row.whole_unavailable ? `, because ${row.whole_unavailable}` : ", not every element on the GPU server") + ".";
  }
  // What a compare's row opens: both sides' first values with their differences, the first differences the window
  // misses, and the largest difference when neither shows it.
  function compareDetailHtml(a, b, v, shape, L, key, read) {
    const file = (read && OV_FILE.get(key)) || {}, elem = a.elem;
    // each side's values: the .h5's, exact, once read, and the reply's before and past them (sideOf)
    const A = sideOf(file.a, a.values, elem), B = sideOf(file.b, b.values, elem), E = sideOf(file.e, null, elem);
    const len = (f, r) => Math.max(Array.isArray(f) ? f.length : 0, (r || []).length);
    const got = Math.min(len(file.a, a.values), len(file.b, b.values));
    const more = OV_MORE.has(key) && got > FIRST_N;
    const base = Math.min(got, FIRST_N), n = Math.min(got, more ? MORE_N : FIRST_N);
    // the first differences past the first values, and the largest difference when neither shows it, keep their own
    // tables whatever the values table shows, and that table then leaves their rows out
    const fd = ((v.first_diffs && v.first_diffs.length) ? v.first_diffs : computeFirstDiffs(a.values, b.values, FIRST_DIFFS))
      .filter(d => d.idx >= base);
    const w = worstOf(v.worst);
    const worst = !!(w && w.abs && !(w.idx < base || fd.some(d => d.idx === w.idx)));
    const skip = new Set(fd.map(d => d.idx).concat(worst ? [w.idx] : []));
    const idxs = [];
    for (let i = 0; i < n; i++) if (!skip.has(i)) idxs.push(i);
    // the server's own differences (its first ones and its largest) mark the rows they name
    const srv = new Map((v.first_diffs || []).map(x => [x.idx, x]));
    if (w && w.abs) srv.set(w.idx, srv.get(w.idx) || w);
    const rows = idxs.map(i => [i, rowOf(A(i), B(i), srv.get(i), elem)]);
    // the difference columns show only when a row of the table differs, and Δ rel only for floats
    const delta = rows.some(([, r]) => r.mark), rel = delta && isFloatElem(elem);
    // a side the reply rounded is said once, above the table, rather than on each of its rows
    const rough = [[A, L.a], [B, L.b]].filter(([S]) => idxs.some(i => { const x = S(i); return x && !x.exact; }))
      .map(([, name]) => name);
    const cap = !rough.length ? "" : `<div class="se-note ov-roughcap">${rough.length > 1 ? "both sides were"
      : `the ${esc(rough[0])} side was`} rounded in transfer: only the server's listed differences are marked</div>`;
    const table = rows.length ? `<table class="se-runtab"><tr><th>idx</th><th>${esc(L.a)}</th><th>${esc(L.b)}</th>` +
        (delta ? `<th>&Delta; abs</th>` : "") + (rel ? `<th>&Delta; rel</th>` : "") + `</tr>` +
        rows.map(([i, r]) => `<tr${r.mark ? ' class="se-dl"' : ""}>` +
          `<td>${idxCell(i, shape)}</td><td>${r.ta}</td><td>${r.tb}</td>` +
          (delta ? `<td>${r.abs}</td>` : "") + (rel ? `<td>${r.rel}</td>` : "") + `</tr>`).join("") + `</table>` : "";
    const tab = table ? `<div class="ov-valwrap">${cap}${table}</div>` : "";
    const count = b.count != null ? b.count : a.count;
    // the differences come before the values, as in a single run's row, so a narrow pane that stacks the tables
    // never moves them below a grown values table
    return moreHtml(key, more, got, count, false, fileMore(read, key)) + (worst ? worstHtml(w, elem, shape, L.a, L.b, A, B) : "") +
      firstDiffsHtml(fd, elem, shape, L, A, B) + expectedVerdictHtml(b.expected_verdict, elem, shape, E, B) + tab +
      moreHtml(key, more, got, count, true);
  }
  // A compare's rows, outputs first: each buffer against the other side, and the current side against the plan's
  // expected values when it has some.
  // A pinned predicate's checks in a few words, each in its own direction: "max_abs ≤ 0.5", "at least 50 % exact",
  // "bit-identical"
  function checksText(vj) {
    return ((vj && vj.checks) || []).filter(c => c && c.key && (c.key === "identical" || c.threshold != null))
      .map(c => c.key === "identical" ? "bit-identical" : c.key === "exact_pct" ? `at least ${fmtNum(c.threshold)} % exact`
        : `${c.key} ≤ ${fmtNum(c.threshold)}`).join("; ");
  }
  function compareRowsOf(r, sides) {
    const by0 = {}, by1 = {}, cmp = {}, roles = rolesOf(r);
    ((r.original || {}).outputs || []).forEach(o => { by0[o.param] = o; });
    ((r.patched || {}).outputs || []).forEach(o => { by1[o.param] = o; });
    (((r.run || {}).compare) || []).forEach(v => { cmp[v.param] = v; });
    const vev = (r.verdict || {}).evaluated || {};
    // Keep "ref" in the buffer table to match stored runs, which omit the version (docs/OUTPUT_PANE.md).
    const L = { a: r.reference ? "ref" : sides.a, b: sides.b };
    // Every buffer either side returned or the server compared has a row, so one that only one side returned
    // shows as missing on the other rather than dropping out of the counts. A missing side reads as nothing.
    const params = [...new Set([...Object.keys(by0), ...Object.keys(by1), ...Object.keys(cmp)])];
    const missing = (p) => {
      const o = by0[p] || by1[p] || cmp[p];
      return { param: o.param, name: o.name, elem: o.elem, count: o.count, read_back: 0, values: [], missing: true };
    };
    return outputsFirst(params.map(p => by0[p] || missing(p)).map(a =>
      Object.assign({}, a, { role: a.role || roles[a.param] || (by1[a.param] || {}).role || (cmp[a.param] || {}).role }))).map(a => {
      const b = by1[a.param] || missing(a.param), v = cmp[a.param] || {};
      const shape = a.shape || b.shape || v.shape;
      const vj = vev[v.name || a.name];
      const n = comparedPopulation(v, a, b);
      const pin = !!(r.verdict && r.verdict.predicate) && !!vj && typeof vj.pass === "boolean" &&
        Array.isArray(vj.checks) && vj.checks.length > 0;
      const coverageRefused = pin && vj.checks.some(c => c.key === "whole_buffer" && c.pass === false);
      const pinFailed = pin && vj.pass === false && (!coverageRefused ||
        vj.checks.some(c => c.key !== "whole_buffer" && c.pass === false));
      let ck;
      // a buffer neither side read back keeps the server's verdict on it when the GPU server judged the whole
      // buffer; otherwise it reads as capture off (the server's identical over 0 read-back elements says nothing)
      if (!a.missing !== !b.missing)
        ck = { kind: "unknown", html: `<span class="rc-stale">missing on ${esc(a.missing ? L.a : L.b)}</span>`,
               title: `Only the ${a.missing ? L.b : L.a} side returned this buffer, so it was not compared.` };
      else if (a.read_back === 0 && b.read_back === 0 && !v.whole_by && !(v.judged_elements > 0))
        ck = { kind: "off", html: `<span class="se-note">capture off</span>` };
      // a work space: never a verdict
      else if (v.not_judged && (!vj || vj.role === "not_judged"))
        ck = { kind: "unknown", html: `<span class="se-note">not judged</span>`, title: String(v.not_judged) };
      // a pinned predicate judged what the plan's tolerance would not
      else if (v.not_judged && typeof vj.pass === "boolean")
        ck = vj.pass ? { kind: "pinned", html: `<span class="ov-within">pinned check passes</span>`, mabs: evAbs(v), mrel: evRel(v),
                         title: "The plan's pinned check judged this buffer; its values may differ from the other side's." }
                     : { kind: "differ", html: `<span class="rc-stale">pinned check fails</span>`, mabs: evAbs(v), mrel: evRel(v) };
      else if ((v.unverified_beyond_window || v.tail_unverified || v.differs_beyond_window) &&
               v.compared !== "full" && !v.whole_by && !digestWhole(v) &&
               (pin || !(v.n_bad > 0)) && !pinFailed) {
        const nd = v.n_diff != null ? v.n_diff : countDiffs(a.values, b.values);
        const observed = nd === 0 ? `The read-back values are equal (${grp(n)} of ${grp(b.count)} compared).`
          : `${grp(nd)} of ${grp(n)} compared elements differ.`;
        const bytesDiffer = v.differs_beyond_window || (v.tail_unverified && v.compared === "digest+window");
        ck = { kind: "unknown", mabs: evAbs(v), mrel: evRel(v),
          html: `<span class="se-note">unverified</span> <span class="se-note">${esc(grp(n))} of ${esc(grp(b.count))} compared</span>` +
            (bytesDiffer ? ` <span class="se-note">whole-buffer bytes differ</span>` : ""),
          title: observed + (bytesDiffer ? " Whole-buffer digests differ, so the buffers are not bit-identical." : "") +
            " The numeric comparison beyond the read-back window remains unverified." +
            windowOnly(v, n, b.count) };
      }
      else if (v.identical === true) {
        const nr = n;
        ck = { kind: "equal", html: `<span class="rc-ok">identical</span>` +
                 (typeof b.count === "number" && nr != null && nr < b.count ? ` <span class="se-note">(${esc(grp(nr))} of ${esc(grp(b.count))})</span>` : ""),
               title: (digestWhole(v) ? `Both sides' whole-buffer digests are equal, so all ${grp(n)} elements are ` +
                 `bit-identical, though only the first ${grp(readBackOf(v, b))} were read back.`
                 : `Every compared element is bit-identical on both sides (${grp(n)} of ${grp(b.count)} compared).`) +
                 windowOnly(v, n, b.count) };
      } else if (v.identical !== false) ck = { kind: "unknown", html: `<span class="se-note">not compared</span>` };
      else {
        const nDiff = v.n_diff != null ? v.n_diff : countDiffs(a.values, b.values);
        // a run with a pinned predicate is judged by it: the server's pass or fail decides the row, in the
        // predicate's words; without one, the plan's tolerance does
        const pinned = pin && vj.pass === true, pinFail = pinFailed;
        const mabs = evAbs(v), mrel = evRel(v), tol = pin ? (checksText(vj) || tolText(v)) : tolText(v);
        const title = `${grp(nDiff)} of ${grp(n)} compared elements differ` + (tol ? `; the tolerance is ${tol}.` : ".") +
          windowOnly(v, n, b.count);
        ck = pinFail ? { kind: "differ", mabs, mrel, title, html: `<span class="rc-stale">pinned check fails</span>` }
          : pinned || (!pin && v.within_tol === true)
          ? { kind: "tol", mabs, mrel, tol, loose: typeof mrel === "number" && mrel >= LOOSE, title,
              html: `<span class="${typeof mrel === "number" && mrel >= LOOSE ? "ov-loose" : "ov-within"}">within tolerance</span>` }
          : { kind: "differ", mabs, mrel, title,
              html: v.within_tol === false
                ? `<span class="rc-stale">beyond tolerance</span>` + (v.n_bad != null ? ` <span class="se-note">${esc(grp(v.n_bad))} of ${esc(grp(n))}</span>` : "")
                : `<span class="rc-stale">differs</span> <span class="se-note">${esc(grp(nDiff))} of ${esc(grp(n))}</span>` };
      }
      // the current side's own expected values
      const es = expectedState(b.expected_verdict);
      if (es) ck.html += es === "fail" ? ` &middot; <span class="rc-stale">&#10007; expected</span>`
        : es === "pass" ? ` &middot; <span class="rc-ok">&#10003; expected</span>` : ` &middot; <span class="se-note">expected: not compared</span>`;
      const off = ck.kind === "off" || !!(a.missing || b.missing);
      return { name: String(a.name), role: a.role, shape: shapeStr(Object.assign({}, a, { shape })), values: b.values || [],
               elem: a.elem, check: ck, count: b.count != null ? b.count : a.count, delta: deltaHtml(ck),
               detail: off ? "" : detailOf(r, a.name, (read) => compareDetailHtml(a, b, v, shape, L, rowKey(r, a.name), read),
                                           () => fileReadOf(r, b, a.role, a, v),
                                           [b.values || [], a.elem, b.count != null ? b.count : a.count]) };
    });
  }
  // The one table: a column shows only when some row has something to say in it, and the .h5 column only for a run
  // that wrote one (h5store.js names what each buffer's file holds).
  // A row's key: its run and buffer, so a reader's choices hold for that run (OV_OPEN, OV_MORE). It goes through an
  // HTML attribute (data-okey, data-more), so its separator is one the parser keeps: a NUL came back as U+FFFD, and a
  // reader's opened row closed at the next repaint
  const rowKey = (r, name) => String((r && r.run_id) || "") + "/" + String(name);
  function bufTableHtml(rows, r) {
    const HS = window.H5Store;
    const stored = {};
    const file = !!(r && r.h5_path && HS);
    if (file) HS.fromReply(r).forEach(b => { stored[b.name] = b; });
    const showCheck = rows.some(x => x.check && x.check.kind !== "off");
    // a cpu-only serve makes no runs, so no cell offers the next run's settings
    const fix = !(typeof Panes !== "undefined" && cpuNow());
    const showDelta = rows.some(x => x.delta);
    const tols = sharedTol(rows);
    const ncol = 3 + (showCheck ? 1 : 0) + (showDelta ? 1 : 0) + (file ? 1 : 0);
    let autoOpen = 3;
    const body = rows.map(x => {
      const bad = !!(x.check && x.check.kind === "differ");
      // a reader's open or close holds for this run; a new run opens its failing rows again
      const key = rowKey(r, x.name);
      const open = !!x.detail && (OV_OPEN.has(key) ? OV_OPEN.get(key) : (bad && autoOpen-- > 0));
      const kind = x.check ? x.check.kind : (x.role === "input" ? "input" : "none");
      return `<tr class="ov-bufrow ov-k-${esc(kind)}${x.detail ? " ov-canopen" : ""}" data-buf="${esc(x.name)}" data-okey="${esc(key)}"` +
          (x.detail ? ` tabindex="0" aria-expanded="${open}" title="Show this buffer's values"` : "") + `>` +
        `<td class="ov-bname">${x.detail ? `<span class="ov-twist" aria-hidden="true"></span>` : ""}<code>${esc(x.name)}</code>` +
          (x.role === "input" ? ` <span class="se-note">input</span>` : "") + `</td>` +
        `<td class="ov-bshape op-dim">${x.shape}</td>` +
        (showCheck ? `<td class="ov-bcheck"${x.check && x.check.title ? ` title="${esc(x.check.title)}"` : ""}>` +
          `${x.check && x.check.kind !== "off" ? x.check.html : ""}` +
          (tols === null && x.check && x.check.tol ? ` <span class="se-note">${esc(x.check.tol)}</span>` : "") + `</td>` : "") +
        (showDelta ? `<td class="ov-bdelta"${x.check && x.check.loose ? ` title="${esc(x.check.title)}"`
          : x.check && typeof x.check.mrel === "number" && !x.check.zref ? ` title="${esc(pctText(x.check.mrel))} of the value it was checked against"` : ""}>${x.delta}</td>` : "") +
        `<td class="ov-bpeek">${x.check && x.check.kind === "off" ? x.check.html : peekHtml(x.values, x.elem, x.count, key)}</td>` +
        (file ? `<td class="ov-bstore" data-store-buf="${esc(x.name)}">${HS.cellHtml(stored[x.name], fix)}</td>` : "") +
        `</tr>` +
        (x.detail ? `<tr class="ov-bufdet" data-det="${esc(x.name)}"${open ? "" : " hidden"}>` +
          `<td colspan="${ncol}"><div class="ov-detail">${x.detail}</div></td></tr>` : "");
    }).join("");
    return `<div class="ov-tabwrap"><table class="ov-buftab"><thead><tr><th>buffer</th><th>shape</th>` +
      (showCheck ? `<th>check</th>` : "") + (showDelta ? `<th title="the largest difference, and its share of the value it was checked against">max |&Delta;|</th>` : "") +
      `<th>first values</th>` + (file ? `<th title="what the run's .h5 file holds of each buffer">in .h5</th>` : "") +
      `</tr></thead><tbody>${body}</tbody></table></div>`;
  }
  // The tolerance every within-tolerance row shares, said once in the counts: "" when none has one, null when they
  // differ (each row then says its own).
  function sharedTol(rows) {
    const t = new Set(rows.filter(x => x.check && x.check.kind === "tol").map(x => x.check.tol || ""));
    return t.size === 0 ? "" : t.size === 1 ? [...t][0] : null;
  }
  // The head's counts: how many buffers each check found, in the table's own words.
  function countsHtml(rows, compare) {
    const of = (k) => rows.filter(x => x.check && x.check.kind === k);
    const eq = of("equal").length, tol = of("tol"), pin = of("pinned").length, bad = of("differ").length,
          unk = of("unknown").length;
    const checked = eq + tol.length + pin + bad + unk;
    if (!checked) {
      const n = rows.filter(x => !(x.check && x.check.kind === "off")).length;
      return n ? `${n} buffer${n === 1 ? "" : "s"} read back` : "";
    }
    const loose = tol.filter(x => x.check.loose), worst = Math.max(...loose.map(x => x.check.mrel));
    // the worst news first, so a narrow line (a docked pane) cuts the plain counts and keeps the warnings
    const bits = [];
    if (bad) bits.push(`<span class="rc-stale">${bad} differ${bad === 1 ? "s" : ""}</span>`);
    const shared = sharedTol(rows);
    // the warning before the tolerance, so a narrow line cuts the tolerance first
    if (tol.length) bits.push(`${tol.length} within tolerance` + (loose.length
      ? `, <span class="ov-loose" title="Some buffers pass only because the tolerance is wide: they are off by up to ${esc(pctText(worst))} of the values they were checked against.">off by up to ${esc(pctText(worst))}</span>` : "") +
      (shared ? ` (${esc(shared)})` : ""));
    if (eq) bits.push(`${eq} ${compare ? "identical" : "equal"}`);
    if (pin) bits.push(`${pin} pass${pin === 1 ? "es its" : " their"} pinned check`);
    if (unk) bits.push(`${unk} not compared`);
    return `${checked} checked: ` + bits.join(" &middot; ");
  }

  function numscopeHtml() {
    return `<button type="button" class="se-btn" id="opNumscope" ` +
      `title="Numerical-accuracy report: out vs ref from the .h5, or a compare re-run" data-tip="help">numscope</button>` +
      `<span id="opNsOut" class="op-nsout"></span>`;
  }
  // The run's file: its size and the buttons that move it (h5store.js names what each buffer of it holds, in the
  // table). The size from the reply holds its place unseen until the file's own read fills it, so one size ever shows.
  function valuesToolsHtml(r) {
    const has = !!r.h5_path;
    const HS = window.H5Store;
    const bufs = HS ? HS.fromReply(r) : [];
    const t = HS ? HS.tally(bufs) : null;
    const can = HS ? HS.downloadOf(r) : { ok: has, why: has ? "" : "this run wrote no .h5 (older serve, or the write failed)" };
    const file = has ? String(r.h5_path).split("/").pop() : "";
    const dname = has && window.H5View && H5View.nameFor
      ? H5View.nameFor({ run_id: file.replace(/\.h5$/, ""), function: r.function, artifact: r.name }) : file;
    const off = !can.ok;
    const size = t && t.stored ? HS.sizeText({ bytes: t.bytes, est: true }) : "";
    const dl = `<button type="button" class="se-btn" id="opDownloadH5"${off ? " disabled" : ""} ` +
      `title="${esc(off ? can.why : "Saves " + dname + " to your computer.")}" data-tip="help">&#8681; Download .h5</button>`;
    return `<div class="op-tools"${has ? ` data-h5="${esc(r.h5_path)}"` : ""}>` +
      `<span class="se-note op-h5path"${has ? ` title="${esc(r.h5_path)}"` : ""}>${has ? "Run file" : "This run wrote no .h5"}</span>` +
      (size ? `<span class="se-note op-h5size${has && bufs.length ? " op-h5size-est" : ""}">${esc(size)}</span>` : "") +
      `<button type="button" class="se-btn" id="opOpenH5" ${has ? `title="Opens this run's file in the H5 Explorer pane." data-tip="help"` : 'disabled title="this run has no .h5"'}>Open in H5 Explorer</button>` +
      dl + numscopeHtml() +
      // what the next run saves, a chip that opens the save settings (outputpane_insass.js paintH5Save fills it)
      `<span class="h5s-host ov-save" id="ovSave" role="group" aria-label="what the next run saves in its H5" hidden></span>` +
      `</div>` +
      (off && has ? `<div class="se-note op-dlwhy">${esc(can.why)}</div>` : "");
  }
  function valuesNoteHtml(r, c) {
    if (c.pending)
      return `<div class="se-note" title="${esc(r.persist_note || "")}">auto-run on the applied ` +
        `bytes — dispatched in parallel with the oracle gate` + (r.gate === "passed" ? "; gate passed" : "") + `</div>`;
    // a phase-A run is held under its id and stored when the build's proof lands (serve/phase_a_runs.py)
    if (r.phase_a)
      return `<div class="se-note" title="${esc(r.persist_warning || r.persist_note || "")}">phase-A build — ` +
        (r.persisted === true ? `stored with the proven build`
          : r.persist_pending === true ? `split&equiv;unsplit proof still running; stored if it passes`
            : `this run is not stored (hover for why)`) + `</div>`;
    return "";
  }

  // compute-sanitizer (docs/SANITIZE.md) maps a fault's offset to one SASS instruction and source line. CUDA
  // reports these errors asynchronously, so any failed run naming a fault gets the offer.
  const _FAULTY = [
    "illegal_address", "illegal address", "misaligned", "invalid_address_space",
    "illegal_instruction", "hardware_stack", "invalid_pc", "launch_failed", "launch failure", "device-side assert",
    "assertion", "out_of_resources", "unspecified launch",
  ];
  function looksLikeFault(r) {
    if (!r || r.ok === true) return false;
    // A request-stage refusal dispatched nothing (the marker twin's "misaligned" is about its marker stores).
    if (r.stage === "request") return false;
    const t = String((r.error || "") + " " + (r.detail && r.detail.error_type
      ? r.detail.error_type : "")).toLowerCase();
    return _FAULTY.some(k => t.indexOf(k) >= 0);
  }
  // Only when the tool has something to add: a fault, and no report on this reply already.
  function sanitizeOfferHtml(r) {
    if (!looksLikeFault(r) || (r && r.sanitizer)) return "";
    // a compare's fault (its reply names the side) cannot run under the tool as a compare: two instrumented launches do
    // not fit one dispatch's deadline, so the rerun turns the compare off (sassedit.js rerunSanitized)
    const other = r && r.compared_with === "original" ? "original" : "reference";
    const howTo = other === "original" ? "run the original alone"
      : `use <b>Open the reference</b> on the reference chip and run it there`;
    const off = r && r.side ? `<div class="op-sanwarn"><b>Debugging turns the compare off.</b> compute-sanitizer runs ` +
      `one side only, so your kernel runs alone: the ${other} does not run, and nothing is checked against it. ` +
      (r.side === "original"
        ? `In this compare the ${other} is the side that faulted, so a clean report would not explain this fault. To ` +
          `debug the ${other}, ${howTo}.`
        : `To debug the ${other} itself, ${howTo}.`) + `</div>` : "";
    return `<div class="op-sanoffer">${off}<button id="opSanitize" class="ed-btn ed-bad">` +
      `debug the fault &#9656;</button> <span class="se-note">re-runs this ` +
      `launch under <b>compute-sanitizer</b> and names the access, ` +
      `the thread and the SASS line it faulted on. Instrumented kernels ` +
      `are 10-100x slower.</span><div id="opSanOut"></div></div>`;
  }

  function faultRowsHtml(f) {
    const sass = f.sass;
    const where = [];
    if (f.thread) where.push("thread (" + f.thread.join(",") + ")");
    if (f.block) where.push("block (" + f.block.join(",") + ")");
    const ctxRows = (sass && sass.context || []).map(c =>
      `<div class="op-sanins${c.fault ? " op-sanhit" : ""}">` +
      `<span class="op-sanaddr">0x${(c.addr >>> 0).toString(16)}</span> ` +
      `<code>${esc(c.text)}</code>` +
      (c.line ? ` <span class="se-note">${esc(c.file || "")}:${esc(c.line)}</span>` : "") +
      `</div>`).join("");
    const head = sass
      ? `<div class="op-sanwhere">at <code>${esc(sass.text)}</code>` +
        (sass.line
          ? ` &middot; <a href="#" class="op-sanline" data-line="${esc(sass.line)}">` +
            `${esc(sass.file || "source")}:${esc(sass.line)}</a>` : "") +
        (f.sass_approx ? ` <span class="badge warn">nearest</span>` : "") +
        `</div>`
      : ((f.source
          ? `<div class="op-sanwhere">at <a href="#" class="op-sanline" ` +
            `data-line="${esc(f.source.line)}">${esc(f.source.file)}:` +
            `${esc(f.source.line)}</a></div>` : "") +
         // why there is no SASS row: the tool's own file:line is no substitute for the instruction
         (f.sass_note ? `<div class="se-note">${esc(f.sass_note)}</div>` : ""));
    return `<div class="op-sanfault"><div class="op-sankind">${esc(f.kind)}</div>` +
      head +
      (where.length ? `<div class="se-note">${esc(where.join(" \u00b7 "))}</div>` : "") +
      (f.also_at || []).map(a =>
        `<div class="se-note">and at 0x${(a.pc_offset >>> 0).toString(16)}` +
        (a.function ? ` in <code>${esc(a.function)}</code>` : "") +
        (a.source ? ` (${esc(a.source.file)}:${esc(a.source.line)})` : "") +
        `</div>`).join("") +
      (f.address ? `<div class="se-note">address <code>${esc(f.address)}</code>` +
        (f.detail ? " — " + esc(f.detail) : "") + `</div>` : "") +
      (ctxRows ? `<div class="op-sanctx">${ctxRows}</div>` : "") +
      `</div>`;
  }

  // failed: the run faulted (the default), so a clean report says the fault is not this tool's;
  // on a run that ran it says only that the tool found nothing (its note names what it misses)
  function sanitizerHtml(rep, failed = true) {
    if (!rep || typeof rep !== "object") return "";
    const tool = rep.sanitizer_tool || "memcheck";
    const st = rep.status;
    const badge = (st === "errors") ? "bad" : (st === "clean") ? "ok" : "warn";
    const count = (rep.error_count == null)
      ? "" : ` &middot; <b>${esc(rep.error_count)}</b> error` +
             (rep.error_count === 1 ? "" : "s");
    const faults = (rep.faults || []).map(faultRowsHtml).join("");
    const note = rep.note ? `<div class="se-reason">${esc(rep.note)}</div>` : "";
    const cut = (st === "truncated")
      ? `<div class="se-reason">the tool was killed before it wrote its ` +
        `summary — what is below is what it managed to write, and the ` +
        `absence of a fault here is NOT evidence</div>` : "";
    const none = (!faults && st === "clean" && !failed)
      ? `<div class="se-note">${esc(tool)} found no errors.</div>`
      : (!faults && st === "clean")
      ? `<div class="se-note">${esc(tool)} found no errors — whatever ` +
        `faulted is not a bad access this tool sees. Try ` +
        `<code>sanitize: "racecheck"</code> (shared-memory races), ` +
        `<code>"synccheck"</code> (illegal barrier use) or ` +
        `<code>"initcheck"</code> (reads of memory the kernel mallocs).</div>` : "";
    const raw = rep.raw_tail
      ? `<details class="op-raw"><summary>${esc(tool)} log</summary>` +
        `<pre>${esc(rep.raw_tail)}</pre></details>` : "";
    return `<div class="op-san"><div class="op-sanhead">` +
      `<span class="badge ${badge}">compute-sanitizer</span> ` +
      `${esc(tool)}${count}` +
      (rep.faults_truncated ? ` <span class="se-note">(first ` +
        `${esc((rep.faults || []).length)} shown)</span>` : "") +
      `</div>${note}${cut}${none}${faults}${raw}</div>`;
  }

  function detailsHtml(r, ctx) {
    const c = ctx || {};
    const compare = r.mode === "compare" || (r.original && r.patched);
    const topId = compare ? (c.topId != null ? c.topId : (r.patch_id || 0)) : null;
    const sb = (window.StageBar && r.timings) ? StageBar.html(r.timings) : "";
    const numscope = r.numscope
      ? `<div class="se-note">numscope: ${esc(r.numscope.stage || "")}` +
        (r.numscope.why ? " — " + esc(r.numscope.why) : "") +
        (r.numscope.html_file ? ` &middot; <a href="data/${esc(r.numscope.html_file)}" target="_blank">report</a>` : "") +
        `</div>` : "";
    // Built when opened (wireRaw): stringifying a multi-MB reply on every paint wasted main-thread time.
    const raw = `<details class="op-raw" data-raw-lazy="run"><summary>raw reply</summary><pre></pre></details>`;
    const planNote = defaultLaunchHtml(r) + planNotesHtml(r);
    const san = sanitizerHtml(r.sanitizer, r.ok === false) ||
      sanitizerHtml((r.patched || {}).sanitizer, r.ok === false);
    return planNote + san + sanitizeOfferHtml(r) +
      provenanceHtml(r, topId, c.fn, compare ? sideNames(r, c) : null) +
      (r.persisted === false && r.persist_note ? `<div class="se-note">${esc(r.persist_note)}</div>` : "") +
      (r.run_id ? `<div class="se-note">run id <code>${esc(r.run_id)}</code>` +
        (r.h5_path ? ` &middot; h5 <code>${esc(r.h5_path)}</code>` : "") + `</div>` : "") +
      (sb ? `<div class="op-stagebar">${sb}</div>` : "") + e2eBarHtml(c) + numscope + raw;
  }
  function wireRaw(el, r) {
    if (!el || !el.querySelectorAll) return;
    el.querySelectorAll("details.op-raw[data-raw-lazy]").forEach(d => {
      const pre = d.querySelector("pre");
      if (!pre) return;
      const fill = () => {
        if (pre.dataset.filled) return;
        pre.dataset.filled = "1";
        try { pre.textContent = JSON.stringify(stripValues(r), null, 1); }
        catch (e) { pre.textContent = "(raw reply not serializable: " + String(e && e.message || e) + ")"; }
      };
      if (d.open) fill();
      d.addEventListener("toggle", () => { if (d.open) fill(); });
    });
  }
  // without the value arrays (they are under the overview)
  function stripValues(r) {
    const seen = new WeakSet();
    const walk = (x) => {
      if (!x || typeof x !== "object") return x;
      if (seen.has(x)) return "[cycle]";
      seen.add(x);
      if (Array.isArray(x)) return x.length > 64 ? `[${x.length} items]` : x.map(walk);
      const o = {};
      Object.keys(x).forEach(k => { o[k] = (k === "values" && Array.isArray(x[k])) ? `[${x[k].length} values]` : walk(x[k]); });
      return o;
    };
    return walk(r);
  }

  // The verdict line: one line; chips carry data-tab so a click jumps to the tab.
  function chip(tab, html, cls) {
    return `<a href="#" class="op-chip${cls ? " " + cls : ""}" data-tab="${tab}">${html}</a>`;
  }
  // A block trace's `truncated` rows (a point fired more often than kept; lis_probe.cuh keeps the last 1 or first N).
  function loopTruncatedBadge(rows) {
    if (!Array.isArray(rows) || !rows.length) return "";
    const fired = Math.max(0, ...rows.map(r => +(r && r.fired) || 0));
    const kept = Math.max(1, ...rows.map(r => +(r && r.kept) || 1));
    const tip = `A trace point fired ${fired} times in one thread; the trace kept ` +
      (kept > 1 ? `the first ${kept}` : "the last") + ". " +
      (fired > 64 ? "Set loop iterations to 64 (the most) on the CUDA trace tab to keep the first 64."
                  : `Set loop iterations to ${fired} on the CUDA trace tab to keep all ${fired}.`);
    return ` <span class="badge warn" title="${esc(tip)}">loop truncated</span>`;
  }
  // `plan_evaluated`: the verb evaluated a missing or stale plan first (docs/LAUNCH_PLAN.md); `plan_note` is older.
  function planEvaluatedWhy(r) {
    const ev = (r && Array.isArray(r.plan_evaluated)) ? r.plan_evaluated : [];
    return ev.map(e => (e && e.label ? e.label + ": " : "") +
      ((e && e.why) || "evaluated first")).join("\n");
  }
  // `launch_plan_mismatch`: a side ran a state under a plan that launches it otherwise than the plan the state was
  // made under (serve/plan_versions.py), so its output may be wrong for that reason alone.
  function planMismatchWhy(r) {
    const m = (r && Array.isArray(r.launch_plan_mismatch)) ? r.launch_plan_mismatch : [];
    return m.map(x => (x && x.warning) || "").filter(Boolean).join("\n");
  }
  function planChips(r) {
    const out = [];
    const why = planEvaluatedWhy(r);
    if (why)
      out.push(chip("details", `<span class="badge info" title="${esc(why)}">plan evaluated first</span>`));
    if (r && r.plan_note)
      out.push(chip("details", `<span class="badge warn" title="${esc(r.plan_note)}">plan not used</span>`));
    const other = planMismatchWhy(r);
    if (other)
      out.push(chip("details", `<span class="badge warn op-planother" title="${esc(other)}">another version's plan</span>`));
    return out;
  }
  // A run on a launch nobody named (serve/run.py default_launch_block, grid 1, block 32) leads the verdict in the
  // fail colour, so its fault or time never reads as the kernel's own.
  function defaultLaunchOf(r) {
    const dl = r && r.default_launch;
    return dl && typeof dl === "object" ? dl : null;
  }
  function defaultLaunchBadge(r) {
    const dl = defaultLaunchOf(r);
    if (!dl) return "";
    const dims = (v) => Array.isArray(v) ? v.join("×") : String(v == null ? "?" : v);
    return chip("details", `<span class="badge bad op-deflaunch">DEFAULT LAUNCH ` +
      `grid ${esc(dims(dl.grid))} block ${esc(dims(dl.block))}</span>`);
  }
  function withDefaultLaunchBadge(r, line) {
    const dl = defaultLaunchBadge(r);
    return dl ? dl + (line ? " &middot; " + line : "") : (line || "");
  }
  // What a default launch is, in a few words said once, with the server's warning, why and fix on hover: the note
  // under the verdict, or with `bare` the words alone (the Overview card's body).
  function defaultLaunchHtml(r, bare) {
    const dl = defaultLaunchOf(r);
    if (!dl) return "";
    const names = (list) => (Array.isArray(list) ? list : []).filter((k) => k !== "shmem").map(String);
    const said = Array.isArray(dl.made_up)
      ? "plan sizes are guesses: " + (names(dl.made_up).slice(0, 6).join(", ") || "all of them")
      : "nothing set " + (names(dl.defaulted).join(" and ") || "the launch");
    const tip = [r.warning, dl.why, dl.fix && "Fix: " + dl.fix].filter(Boolean).join("\n");
    const words = `<span class="op-deflaunch-words" title="${esc(tip)}">${esc(said)}</span>`;
    return bare ? words
      : `<div class="se-note op-deflaunch-note"><span class="badge bad">default launch</span> ${words}</div>`;
  }
  function planNotesHtml(r) {
    const why = planEvaluatedWhy(r);
    const other = planMismatchWhy(r);
    return (why ? `<div class="se-note"><span class="badge info">plan evaluated first</span> ${esc(why)}</div>` : "") +
      (r && r.plan_note ? `<div class="se-note"><span class="badge warn">plan not used</span> ${esc(r.plan_note)}</div>` : "") +
      (other ? `<div class="se-note op-planother-note"><span class="badge warn">another version's plan</span> ${esc(other)}</div>` : "");
  }
  // The time chip: the whole dispatch on the browser's clock (buildprofile.js), updating as legs settle; without a
  // dispatch clock, the server's elapsed_ms. `clock: null` (a stored run) means no dispatch.
  // `tail`: the clock ends its line, so it carries its own "·" and both show only once the clock reads something
  // (execpane.css .op-clock-tail); a bare "·" before an empty slot was the line's first second
  function clockChip(r, ctx, tail) {
    if (tail) { const clk = clockChip(r, ctx); return clk ? `<span class="op-clock-tail">&nbsp;&middot; ${clk}</span>` : ""; }
    const c = ctx || {};
    const BP = (typeof window !== "undefined" && window.BuildProfile &&
                window.BuildProfile.clockHtml) ? window.BuildProfile : null;
    const id = (c.clock !== undefined) ? c.clock : (BP && BP.clockId ? BP.clockId() : null);
    // A completed result reserves its duration until the profiler settles, without painting a new wait.
    const html = (BP && id != null) ? BP.clockHtml(id, "total", {pending: false}) : "";
    if (html) return chip("details", html, "op-clock-slot");
    const ms = (r && typeof r.elapsed_ms === "number") ? r.elapsed_ms : null;
    // the Overview head's rule (fmtStageMs), so one run's time reads the same on every tab: "20.1 s", "1481 ms"
    return ms != null ? chip("details", esc(fmtStageMs(ms))) : "";
  }
  // the whole reply's server_ms, else the worker total plus the host blocks
  function serverMsOf(r) {
    if (!r || typeof r !== "object") return null;
    if (typeof r.server_ms === "number") return r.server_ms;
    const t = r.timings;
    if (!t || typeof t !== "object") return null;
    const a = typeof t.total_ms === "number" ? t.total_ms : 0;
    const b = (t.host && typeof t.host.total_ms === "number") ? t.host.total_ms : 0;
    return (a || b) ? Math.round(a + b) : null;
  }
  // elapsed_ms is the whole op for ktime (run_ms its gpu leg), else the boundary round trip; `label` names it.
  function serverTimesHtml(r, label) {
    // each label and its time is one box, so a wrapping head never ends a line on "gpu leg" and starts the next on its time
    return serverTimesBits(r, label).map(b => `<span>${b}</span>`).join(" &middot; ");
  }
  function serverTimesBits(r, label) {
    const bits = [];
    const sm = serverMsOf(r);
    if (sm != null) bits.push(`server <b>${esc(String(sm))} ms</b>`);
    if (r && typeof r.run_ms === "number") {
      bits.push(`gpu leg <b>${esc(String(r.run_ms))} ms</b>`);
      if (typeof r.elapsed_ms === "number") bits.push(`whole op <b>${esc(fmtStageMs(r.elapsed_ms))}</b>`);
    } else if (r && typeof r.elapsed_ms === "number") {
      bits.push(`${esc(label || "gpu leg")} <b>${esc(fmtStageMs(r.elapsed_ms))}</b>`);
    }
    return bits;
  }
  function e2eBarHtml(ctx) {
    const c = ctx || {};
    const BP = (typeof window !== "undefined" && window.BuildProfile) || null;
    const SB = (typeof window !== "undefined" && window.StageBar) || null;
    if (!BP || !SB || !SB.e2eHtml || !BP.e2e) return "";
    const id = (c.clock !== undefined) ? c.clock : (BP.clockId ? BP.clockId() : null);
    if (id == null) return "";
    const h = SB.e2eHtml(BP.e2e(id));
    // refreshE2eBars repaints it when the dispatch settles
    return h ? `<div class="op-stagebar op-e2ebar" data-e2e-bar="${esc(id)}">${h}</div>` : "";
  }
  // The painter of a result closes its dispatch. No `clock`: the open dispatch; `clock: null`: none.
  function closeClock(c) {
    const BP = (typeof window !== "undefined" && window.BuildProfile) || null;
    if (c.clock === undefined) c.clock = BP && BP.clockId ? BP.clockId() : null;
    if (c.clock != null && BP && BP.paintedId) BP.paintedId(c.clock);
  }
  // A bar painted while its dispatch was open gets the settled numbers; an open fold stays open.
  function refreshE2eBars(id) {
    const BP = (typeof window !== "undefined" && window.BuildProfile) || null;
    const SB = (typeof window !== "undefined" && window.StageBar) || null;
    if (id == null || !BP || !SB || !SB.e2eHtml || !BP.e2e ||
        typeof document === "undefined" || !document.querySelectorAll) return;
    for (const el of document.querySelectorAll(`[data-e2e-bar="${esc(id)}"]`)) {
      const det = el.querySelector && el.querySelector("details.stgb");
      const h = SB.e2eHtml(BP.e2e(id), { open: !!(det && det.open) });
      if (h) el.innerHTML = h;
    }
  }

  function readBackOf(row, output) {
    if (Number.isFinite(row.read_back)) return row.read_back;
    if (Number.isFinite(output.read_back)) return output.read_back;
    return Array.isArray(output.values) ? output.values.length : null;
  }
  // Shared by the verdict line and the overview: the serve's outcome (serve/run_outcome.py), which every reply that ran
  // carries (run_outcome.attach). A reply without one, or with one that is malformed, is never a pass.
  function runOutcome(r, ctx) {
    const c = ctx || {};
    const compare = r.mode === "compare" || (r.original && r.patched);
    const o = { compare: !!compare, state: "unknown", n: 0, differ: 0, worst: null, note: "",
                fresh: !!(c.phaseA || r.phase_a), expected_skipped: !!(r && r.expected_skipped) };
    const so = r.outcome;
    if (!so || typeof so !== "object" || typeof so.state !== "string" || !so.state) {
      o.note = so == null ? "the serve sent no outcome" : "malformed outcome";
      return o;
    }
    // an outcome the serve could not compute says so in its note, and is no verdict
    if (so.state === "error") { o.note = String(so.note || "the outcome failed"); return o; }
    o.state = so.state; o.n = so.n || 0; o.differ = so.differ || 0;
    o.worst = so.worst || null; o.note = so.note || "";
    // whether the run's outputs were held to the plan's [expected]: only then is a single run judged "vs expected"
    o.expected = !!(expectedState(r.expected_verdict) ||
                    (Array.isArray(r.outputs) && r.outputs.some((x) => x && expectedState(x.expected_verdict))));
    // the serve's same_as "auto": this run's outputs against the last comparable run's (serve/run_digests.py)
    o.sameAs = r.same_as && typeof r.same_as === "object" && r.same_as.auto ? r.same_as : null;
    return o;
  }
  // A run held to the last comparable run says "same" or "changed", never PASS or FAIL: that run is the last one, not
  // one known to be right.
  function sameAsHtml(sa) {
    const when = sa.created_at && typeof fmtWhenShort === "function" ? fmtWhenShort(sa.created_at) : "";
    const who = sa.run_id ? `run ${esc(String(sa.run_id).slice(0, 11))}` +
      (Number.isInteger(sa.patch_id) ? ` (p${sa.patch_id}${when ? ", " + esc(when) : ""})` : "") : "";
    const tip = "Held to the last run with the same inputs: same outputs do not prove them right.";
    // the outputs it read back with no whole-buffer hash (over 64 MiB, say), which it could not compare
    const left = Array.isArray(sa.not_compared) ? sa.not_compared : [];
    const rest = left.length ? ` · ${esc(left.slice(0, 3).join(", "))}${left.length > 3 ? ` and ${left.length - 3} more` : ""}` +
      " not compared" : "";
    if (sa.state === "identical")
      return `<span class="se-note ov-same" title="${esc(tip)}" data-tip="info">same outputs as ${who}${rest}</span>`;
    if (sa.state === "differ")
      return `<span class="badge warn ov-changed" title="${esc(tip)}">changed</span> ` +
        `${esc((sa.differ || []).join(", "))} differ${(sa.differ || []).length === 1 ? "s" : ""} from ${who}${rest}`;
    return `<span class="se-note ov-same" title="${esc(tip)}" data-tip="info">` +
      `${sa.state === "none" ? "nothing to compare with yet" : "not compared"}: ${esc(String(sa.why || sa.state))}${rest}</span>`;
  }
  // serve/run_outcome.py's note when the compared sides agree but the current one fails its plan's [expected]
  const EXPECTED_FAILED = "fails the expected outputs";
  function outcomeHead(o, sides, card) {
    const badge = (cls, t, tip) => `<span class="badge${cls ? " " + cls : ""}"${tip ? ` title="${tip}"` : ""}>${t}</span>`;
    // a single run is judged against the plan's [expected] or against nothing, and then its heading names nothing
    const subj = sides ? (card ? `${esc(sides.b)} vs ${esc(sides.a)}` : `vs ${esc(sides.a)}`) : o.expected ? "vs expected" : "";
    const sp = subj ? " " + subj : "";
    const note = o.note ? ` <span class="se-note">(${esc(o.note)})</span>` : "";
    const worst = o.worst ? `: ${esc(o.worst.name)}` + (o.worst.abs != null ? ` max|&Delta;| ${esc(fmtNum(o.worst.abs))}` : "")
      : o.note ? ": " + esc(o.note) : "";
    const expSkip = o.expected_skipped ? ' <span class="se-note">(expected skipped)</span>' : "";
    // every verdict names what it was judged against: the other side, or the plan's [expected] when the sides agree
    // and the current one fails that check (EXPECTED_FAILED), so a compare against the reference is never read as
    // one against the original
    const vs = sides ? " vs " + esc(sides.a) : "";
    let out;
    switch (o.state) {
      case "pass": out = badge("ok", "PASS") + sp + note; break;
      case "fail": out = badge("bad", "FAIL") + (o.note === EXPECTED_FAILED ? " vs expected" + worst + (o.worst ? note : "")
        : card ? sp + (o.worst ? "" : note) : (sides ? sp : "") + worst + (o.worst && o.note ? note : "")); break;
      case "unknown": out = badge("", o.compare ? "not evaluated" : "not compared",
        o.compare ? "no buffer was judged, or an expected output was not compared (raw reply: details)" : "") + sp + note; break;
      case "differ": out = `<b>${o.differ}</b> buffer${o.differ === 1 ? "" : "s"} differ` + vs; break;
      case "identical": out = `identical to ${esc(sides.a)}` + note; break;
      case "unverified": out = badge("bad", "UNVERIFIED", "not proven: only part of a buffer was value-compared, or the benchmark's check launch did not reproduce the outputs") + sp + (o.note ? ": " + esc(o.note) : ""); break;
      case "incomplete": out = "compare verdict incomplete" + vs; break;
      case "none": out = "no outputs compared"; break;
      case "ran": out = (o.fresh ? "ran the fresh build" : "ran") + (o.sameAs ? " · " + sameAsHtml(o.sameAs) : ""); break;
      // a state this page does not know is said as the serve sent it, never as a plain "ran"
      default: out = badge("", esc(String(o.state))) + note; break;
    }
    return out + expSkip;
  }

  // A compare dropped because the original is the marker twin (sassedit.js runCompare) says so.
  // Whose data this result shows, because a compare may run several input sets and keeps one (docs/INPUT_CHECKS.md).
  function inputSetChip(r) {
    const s = r && r.input_set;
    if (!s || !s.label) return "";
    const others = Array.isArray(s.others) && s.others.length ? s.others.join(", ") : "";
    const tip = s.only ? "Both sides ran on this input set only, and every view here holds its data."
      : others ? `These values are from ${s.label}. ${others}: judged on the GPU server and not saved.`
      : `These values are from ${s.label}.`;
    return `<span class="se-note ov-set" title="${esc(tip)}" data-tip="info">data from ${esc(s.label)}</span>`;
  }
  function aloneNote(c) {
    const a = c && c.alone;
    return a && a.text ? `<span class="se-note op-alone${a.warn ? " op-alone-warn" : ""}" title="${esc(a.tip || "")}" data-tip="info">${esc(a.text)}</span>` : "";
  }
  // a preflight refusal says what it is (boundary.js preflightHtml)
  // A failure badge's words: the reply's code (or stage) when it is a word a person reads as the failure's name
  // (cancelled, timeout, busy), else what failed. A machine code or stage (REFUSED_RUN, no_cubin, mcp-config, and
  // plain-looking ones such as request or run) is never the badge's face.
  function failWord(r, dflt) {
    if (r && r.stage === "preflight") return "wrong arch";
    // the launch plan was refused before anything ran (plan_unevaluated and its kin): not "run failed"
    if (r && r.stage === "plan") return "plan refused";
    // a cancel that reached the serve before the run did names its stage; its code (cancel_id) is not a word
    if (r && r.stage === "cancelled") return "cancelled";
    const w = r && (r.code || r.stage);
    return ["cancelled", "timeout", "busy"].includes(w) ? w : dflt;
  }
  // A failed run, perf or power press is named by its verb, as a failed profile or capture is (ctx from sassedit.js).
  function runFailWord(r, c) {
    return failWord(r, c && c.verb === "time" ? (c.power ? "power failed" : "perf failed") : "run failed");
  }
  function verdictLine(r, ctx) {
    const c = ctx || {};
    if (!r) return "";
    if (c.invalidated)
      return withDefaultLaunchBadge(r,
        chip("details", `<span class="badge bad">run invalidated</span>`, "") + " " +
        esc(c.reason || r.invalidated_reason || "the apply was rejected after this run was dispatched"));
    // a press a public serve's GPU limit stopped is a note, not a failure (boundary_catalog.js gpuLimitHtml)
    if (r.ok !== true && window.Boundary && Boundary.gpuLimitCut(r))
      return withDefaultLaunchBadge(r, chip("details", Boundary.gpuLimitHtml(r)) + clockChip(r, c, true));
    if (r.ok !== true) {
      // The short form: the Logs tab has the full error, and two copies read as two refusals.
      const full = r.error || "malformed response";
      const cut = full.indexOf(". ");
      const short = (cut > 0 && cut < full.length - 2)
        ? full.slice(0, cut + 1) + " (more in Logs)" : full;
      const clkF = clockChip(r, c, true), aloneF = aloneNote(c);
      return withDefaultLaunchBadge(r,
        chip("details", `<span class="badge ${r.code === "cancelled" ? "warn" : "bad"}">${esc(runFailWord(r, c))}</span>`) +
        " " + esc(short) + (aloneF ? " &middot; " + aloneF : "") + clkF);
    }
    const compare = r.mode === "compare" || (r.original && r.patched);
    const o = runOutcome(r, c);
    const bits = [chip("overview", outcomeHead(o, compare ? sideNames(r, c) : null, false)),
                  chip("overview", `${o.n} buffer${o.n === 1 ? "" : "s"}`)];
    // first, before the outcome: the line is cut at its end, never here
    const dl = defaultLaunchBadge(r);
    if (dl) bits.unshift(dl);
    // a readback the serve cut to fit: its sentence under the badge's hover, and in the Overview's card
    const rc = window.H5Store ? window.H5Store.cutHtml(r) : "";
    if (rc) bits.push(chip("overview", rc));
    const gpu = ResultGpu.of(r) || "";
    const b = compare ? (r.patched || {}).benchmark : r.benchmark;
    const b0 = compare ? (r.original || {}).benchmark : c.prev;
    if (b && b.median_us > 0) {
      const d = b0 && b0.median_us > 0 ? pctStr(b0.median_us, b.median_us) : "";
      bits.push(chip("timing", `median <b>${esc(fmtUs(b.median_us))}</b>` + (d ? ` (${esc(d)}${compare ? "" : " vs prev"})` : "")));
    }
    const alone = compare ? "" : aloneNote(c);
    if (alone) bits.push(alone);
    const sd = compare ? ((r.patched || {}).stdout) : r.stdout;
    // named as the tab it opens, as the Overview's card is
    if (sd && sd.text) bits.push(chip("stdout", "Console"));
    if (gpu) bits.push(chip("details", esc(gpu)));
    const clk = clockChip(r, c);
    if (clk) bits.push(clk);
    bits.push(...planChips(r));
    const lt = lookTag(r);
    if (lt) bits.push(lt.trim());
    return bits.join(" &middot; ");
  }

  function traceVerdictLine(p, ctx) {
    if (!p) return "";
    if (p.ok !== true) {
      const clkF = clockChip(p, ctx, true);
      if (window.Boundary && Boundary.gpuLimitCut(p)) return chip("details", Boundary.gpuLimitHtml(p)) + clkF;
      return chip("details", `<span class="badge bad">${esc(p.stage || "CUDA trace failed")}</span>`) +
        " " + esc(p.error || "") + clkF;
    }
    const ks = p.kernels || [];
    const bits = [chip("waveform", `<span class="badge ok">CUDA trace &#10003;</span>`)];
    const lm = (typeof window !== "undefined" && window.FnNames)
      ? window.FnNames.labels(ks.map(k => k.kernel).filter(Boolean)) : null;
    ks.forEach(k => {
      const name = `<b title="${esc(k.kernel)}">${esc((lm && lm.get(k.kernel)) || fnShort(k.kernel))}</b>`;
      // A block-scope entry holds two captures and their diff (docs/INLINE_SASS.md §15): did the SASS match `else`?
      if (k.scope === "block") {
        const d = k.diff;
        // the one verdict (trace.trace_verdict): "not compared" is said as such, never as a pass or a difference
        const v = k.verdict && typeof k.verdict === "object" ? k.verdict : null;
        const unc = v && v.outcome === "not_compared" && v.reason !== "inputs_differ" ? v : null;
        // Green only for a whole-run identity: different inputs or dropped firings compare only part.
        const lost = d ? ["a", "b"].flatMap(s => ((d.partial || {})[s] || [])
          .map(w => s.toUpperCase() + ": " + w)) : [];
        bits.push(chip("waveform", name + " " + (
          unc ? `<span class="badge warn" title="${esc(unc.text || "")}">not compared</span> ` +
                esc(String(unc.text || "").replace(/^not compared: /, ""))
          : !d ? '<span class="badge warn">no reference</span>'
             : d.inputs && d.inputs.same === false
               ? `<span class="badge warn" title="${esc("INPUTS DIFFER: " + (d.inputs.note || "the two sides ran on different inputs"))}">inputs differ</span>`
             : d.identical && d.complete === false
               ? `<span class="badge warn" title="${esc(["identical over the captured records only; a capture is partial"].concat(lost).join("\n"))}">= else reference (partial)</span>`
             : d.identical
               ? '<span class="badge ok">= else reference</span>'
               : `<span class="badge bad" title="the __sass__ block's values differ from its else branch's">SASS &ne; else</span> ` +
                 `${esc(d.threads_diverged)}/${esc(d.threads_compared)} thr` +
                 (d.first_diff ? ` at <b>${esc(d.first_diff.text || "")}</b>` : "")
        ) + ` <span class="badge" title="each __sass__ binder in and out, plus every __trace__ argument" data-tip="help">${esc(k.points)} pts</span>` +
        loopTruncatedBadge(k.truncated)));
        return;
      }
      bits.push(chip("waveform", name + ` ${k.records} rec / ${k.threads} thr` +
        (k.warp && k.warp.selected != null ? ` warp ${k.warp.selected}/${k.warp.total}`
          : k.warps && (k.warps.smids || k.warps.count > 1)
            ? ` ${k.warps.traced != null ? k.warps.traced : k.warps.count}/${k.warp ? k.warp.total : "?"} warps` : "") +
        (k.deadlock ? ' <span class="badge bad">deadlock</span>' : "") +
        (k.overflow ? ' <span class="badge warn">overflow</span>' : "") +
        (k.device_cap && k.device_cap.truncated
          ? ` <span class="badge warn" title="each warp recorded only the first ${esc(k.device_cap.k)} firings of a sub-expression; ${k.device_cap.saturated ? "at least " : ""}${esc(k.device_cap.suppressed)} warp firings were dropped">device cap</span>`
          : "")));
    });
    if (ks.some(k => k.stdout && k.stdout.text)) bits.push(chip("stdout", "Console"));
    const clk = clockChip(p, ctx);
    if (clk) bits.push(clk);
    bits.push(...planChips(p));
    // a saved state's trace from look says whose it is, as a run's line does
    const lt = lookTag(p);
    if (lt) bits.push(lt.trim());
    return bits.join(" &middot; ");
  }

  // The launch fields a run or a trace did not set, so the last successful run's values were used.
  function rememberedChip(fields) {
    return `<span class="rc-remembered" title="launch fields this run or trace did not set, so the last successful run's values were used" data-tip="help">` +
      `remembered: ${fields.map((f) => esc(String(f))).join(", ")}</span>`;
  }
  function traceSummaryLine(p) {
    const kernels = p.kernels || [];
    const records = kernels.reduce((n, k) => n + (+k.records || 0) +
      Object.values(k.sides || {}).reduce((count, side) => count + (+side.records || 0), 0), 0);
    return '<span class="badge ok">trace &#10003;</span> &middot; ' + kernels.length +
      ' kernel' + (kernels.length === 1 ? "" : "s") + ' &middot; ' + records +
      ' records';
  }
  function traceDetailsHtml(p, ctx) {
    const ks = p.kernels || [];
    const lm = (typeof window !== "undefined" && window.FnNames)
      ? window.FnNames.labels(ks.map(k => k.kernel).filter(Boolean)) : null;
    // a block trace ran the else branch too only when "vs else" was ticked (serve/blocktrace_ops.py sides.ref)
    const rows = ks.map(k => `<div><b title="${esc(k.kernel)}">${esc((lm && lm.get(k.kernel)) || fnShort(k.kernel))}</b> ` +
      (k.scope === "block" ? `<span title="${esc(k.capture?.iteration_model || "")}">${esc(k.sides?.sass?.records || 0)} records` +
                             (k.sides?.ref ? " × 2" : "") + `</span>`
        : `${k.records} records / ${k.threads} threads`) +
      (k.launch ? ` &middot; launch ${esc((k.launch.grid || []).join("x"))} / ${esc((k.launch.block || []).join("x"))}` : "") +
      (Array.isArray(k.stored_launch) && k.stored_launch.length ? " &middot; " + rememberedChip(k.stored_launch) : "") +
      (k.file ? ` &middot; <code>${esc(k.file)}</code>` : "") + `</div>`).join("");
    const exec = (ks.filter(k => k && k.execution).slice(-1)[0] || {}).execution || null;
    const prov = (window.Boundary && exec) ? Boundary.provHtml(exec, p.runner, p.timings)
      : `<span class="ed-stopgap">runner: ${esc(p.runner || "?")}</span> ` +
        ((window.StageBar && p.timings) ? StageBar.html(p.timings) : "");
    return `<div class="se-runtitle"><b>CUDA trace</b> &middot; ${prov} &middot; ` +
      (serverTimesHtml(p, "trace op") || `${p.elapsed_ms} ms`) + `</div>` + rows + e2eBarHtml(ctx);
  }

  // Overview: the one-screen summary of what the pane holds; detail cards open their tab. A card that opens a tab
  // leads with that tab's name (uicaps.js OUTPUT_LABELS), so a card and its tab never name a result two ways.
  // tip: the card's own hover. It sits on the card and not on a part of its body, because the card is what the
  // keyboard focuses, and the title layer opens a focused element's own title (tooltips.js), never a child's.
  function ovCard(tab, title, body, cls, tip) {
    return `<div class="ov-card${cls ? " " + cls : ""}" data-tab="${tab}"` +
      (tab === "overview" ? "" : ` role="button" tabindex="0"`) + (tip ? ` title="${esc(tip)}"` : "") + `>` +
      `<div class="ov-title">${title}</div><div class="ov-body">${body}</div></div>`;
  }
  // The Warp timeline card's face, short because a longer summary was too wordy to be of use: one bold
  // number and one small line, as the cards beside it have. A wait says the share of kernel time it takes, then the
  // row that waits and the row it waits on. A kernel that never finished says its verdict and its first group of
  // warps. All else a capture says (cycles, wait points measured, the GPU, the warps sampled, the data points) is
  // the card's hover (ovCard's tip), and stays in the Warp timeline tab's header, which a click or a tap on the
  // card opens.
  function ktimeFace(f) {
    return `<div class="ov-ktface">` +
      (f.big ? `<b class="ov-big${f.cls ? " " + f.cls : ""}">${esc(f.big)}</b>` + (f.word ? " " + esc(f.word) : "") : "") +
      (f.small ? `<div class="${f.big ? "se-note" : "ov-head"}">${esc(f.small)}</div>` : "") + `</div>`;
  }
  // A wait's name, "wait at STS for LDG.E.CONSTANT" (report.py wait_name, ktsummary.js waitName), as the
  // face's small line, "STS on LDG.E.CONSTANT", a last bracketed note unwrapped ("STS (L12)" reads "STS L12"). Any other name (a scoreboard join) reads as it is.
  function ktimeWaitRow(name) {
    const m = /^wait at (.+?)(?: for (.+))?$/.exec(name), bare = (s) => s.replace(/ \(([^()]+)\)$/, " $1");
    return m ? bare(m[1]) + (m[2] ? " on " + bare(m[2]) : "") : name;
  }
  // A stop sentence's first group of warps (ktime/hang/analysis.py headline): up to the first "; " or ", " outside
  // brackets, without its bracketed notes. "7 warps stuck in bar at 0x130 (3 exited, 2 never started)" ends before
  // its bracket. A ", or " runs on: "3 warps stuck outside every profiled section (0x120-0x180), or inside one at a
  // row no timed point covers, 2 of their 4 lanes left …" cannot say which of the two holds, so both stay.
  function ktimeFirstGroup(s) {
    let depth = 0, end = s.length;
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (c === "(" || c === "[") depth++;
      else if (c === ")" || c === "]") depth = Math.max(0, depth - 1);
      else if (!depth && (c === ";" || c === ",") && s[i + 1] === " " && !s.startsWith(", or ", i)) { end = i; break; }
    }
    return s.slice(0, end).replace(/ [(\[][^()\[\]]*[)\]]/g, "");
  }
  // A catalog headline (ktime/report.py) as a face. A wait's sentence ("wait at … — median 3036.5 cy exposed, 48.1% of
  // median kernel time; …", headline_for, the only writer of " — median") gives its share, or its median cycles when
  // the capture kept only some firings and so claims no share. When no wait leads, the sentence still names the top
  // wait (report.py _headline's last resort; a wait leads above ZERO_CY cycles and a 0.0% share, ktsummary.js
  // leadWait), and the face then says what the tab's header says (outputpane_ktime.js ktimeNoLead), where it read
  // "0.0% waiting". A stop ("DEADLOCK+LIVELOCK: 7 warps stuck in bar at 0x130; … [GPU]") gives its verdict and
  // first group. Anything else (SASS blocks, marks, counters) gives its first clause.
  function ktimeHeadFace(h, stop) {
    const parts = h.split(" — ");
    if (stop) return { big: stop, cls: "rc-stale", small: ktimeFirstGroup(h.slice(stop.length).replace(/^[:\s]+/, "")) };
    const m = /^median (\S+) cy/.exec(parts[1] || "");
    if (!m) return { small: parts[0].split("; ")[0] };
    const share = /, (\S+%) of median kernel time/.exec(parts[1]);
    const zero = (typeof window !== "undefined" && window.Ktimeline && window.Ktimeline.ZERO_CY) || 2;
    if (+m[1] <= zero) return { small: `no wait above ${zero} cy` };
    if (share && parseFloat(share[1]) === 0) return { small: "no wait reaches 0.1% of the median warp" };
    return { big: share ? share[1] : m[1] + " cy", word: "waiting", small: ktimeWaitRow(parts[0]) };
  }
  // The __sass__ blocks' check against their else branches, from the CUDA trace that rides a run (the "CUDA trace
  // checks" choice): one line a kernel, which names what it compares so it never reads as the run's own verdict.
  // Where the two sides first differ: "x out of block 0: 3 (SASS) vs 4 (else), line 12" (a is the __sass__ build,
  // b the else build); the bare point when the trace names no values
  function firstDiffHtml(fd) {
    const vals = fd.a_value != null && fd.b_value != null
      ? `: ${esc(String(fd.a_value))} (SASS) vs ${esc(String(fd.b_value))} (else)` : "";
    return `<code>${esc(fd.text)}</code>${vals}` + (fd.line != null ? `, line ${esc(String(fd.line))}` : "");
  }
  function blockCheckHtml(p) {
    const ks = (p && p.ok === true && Array.isArray(p.kernels) ? p.kernels : []).filter(k => k && k.scope === "block");
    if (!ks.length) return "";
    const lm = (typeof window !== "undefined" && window.FnNames)
      ? window.FnNames.labels(ks.map(k => k.kernel).filter(Boolean)) : null;
    return ks.map(k => {
      const d = k.diff;
      const lost = d ? ["a", "b"].flatMap(s => ((d.partial || {})[s] || []).map(w => s.toUpperCase() + ": " + w)) : [];
      // the one verdict (trace.trace_verdict): nothing compared is never "same values"
      const unc = d && k.verdict && k.verdict.outcome === "not_compared" && k.verdict.reason !== "inputs_differ"
        ? k.verdict : null;
      // `reference.built` false with no reason: "vs else" was unticked, so the else branch was not traced at all
      const off = !d && k.reference && k.reference.built === false && !k.reference.why;
      const what = off ? `<span class="se-note">not compared: "vs else" was off for this trace</span>`
        : !d ? `<span class="rc-stale">no else branch to compare with</span>`
        : unc ? `<span class="rc-stale" title="${esc(unc.text || "")}">not compared</span>: ` +
                esc(String(unc.text || "").replace(/^not compared: /, ""))
        : d.inputs && d.inputs.same === false
          ? `<span class="rc-stale" title="${esc(d.inputs.note || "the two sides ran on different inputs")}">not compared: the two sides ran on different inputs</span>`
        : d.identical && d.complete === false
          ? `<span class="ov-within" title="${esc(lost.join("\n"))}">same values in the captured part</span>`
        : d.identical ? `<span class="rc-ok">same values</span>`
        : !d.first_diff && k.verdict && k.verdict.text
          ? `<span class="rc-stale">differs</span>: ` + esc(String(k.verdict.text).replace(/^differs: /, ""))
        : `<span class="rc-stale">different values</span> in ${esc(grp(d.threads_diverged))} of ${esc(grp(d.threads_compared))} ` +
          `thread${Number(d.threads_compared) === 1 ? "" : "s"}` +
          (d.first_diff && d.first_diff.text ? ", first at " + firstDiffHtml(d.first_diff) : "");
      const who = ks.length > 1 ? `<b title="${esc(k.kernel)}">${esc((lm && lm.get(k.kernel)) || fnShort(k.kernel))}</b> ` : "";
      return `<div class="ov-blockchk"><a href="#" class="ov-blockname" data-ovtab="waveform" title="Open the CUDA trace">` +
        `__sass__ vs its else</a> ${who}${what}</div>`;
    }).join("");
  }
  // The run's result: its verdict and counts on one line with the GPU, time and run id after them, the block check,
  // the run's file, then the buffer table. A timed run's median is the Timing card's, said once there.
  function ovResultHtml(st) {
    const r = st.run, c = st.runCtx || {};
    if (!r || r.ok !== true || c.invalidated) return "";
    const compare = r.mode === "compare" || (r.original && r.patched);
    const sides = compare ? sideNames(r, c) : null;
    const rows = compare ? compareRowsOf(r, sides) : singleRowsOf(r);
    const head = outcomeHead(runOutcome(r, c), sides, true);
    const counts = countsHtml(rows, compare);
    // the subject, so a card of another kernel (a kept ktime) cannot read as this run's
    const who = fnShort(c.fn || r.function || "");
    // a run of an earlier build than the one on screen says so (outputpane.js runBuilt)
    const earlier = st.runEarlier && earlierChip ? " " + earlierChip(st.runEarlier) : "";
    const gpu = ResultGpu.of(r) || "";
    const meta = [gpu ? esc(gpu) : "", typeof r.elapsed_ms === "number" ? esc(fmtStageMs(r.elapsed_ms)) + " on the GPU server" : "",
                  r.run_id ? `run <code title="${esc(r.run_id)}">${esc(String(r.run_id).slice(0, 11))}</code>` : ""].filter(Boolean);
    // the warning the run's verdict line carried: a compare that ran alone
    const alone = compare ? "" : aloneNote(c);
    const warn = alone ? `<span class="ov-alone">${alone}</span>` : "";
    // a readback the serve cut to fit: the verdict line's badge, its sentence in the Readback card below
    const rc = window.H5Store ? window.H5Store.cutHtml(r) : "";
    // A failed verdict's reasons under the head. One in the server's plain words for a buffer the table shows
    // differing (acceptance.py: "NOT bit-identical (first diff ...)", "N element(s) beyond the tolerance (...)")
    // says only what that row says, so it leads the hover of the row's check. Every other reason, one that
    // says more than its row included, stays on the line, where a keyboard or touch reader finds it.
    const ROW_SAYS = [/^NOT bit-identical \(first diff at index [^()]*\)$/,
                      /^[\d?]+ element\(s\) beyond the tolerance \([^()]*\)$/];
    const v = r.verdict, said = [];
    for (const x of v && v.pass === false && Array.isArray(v.reasons) ? v.reasons : []) {
      const row = rows.find(o => o.check && o.check.kind === "differ" && String(x).startsWith(o.name + ": ") &&
        ROW_SAYS.some(re => re.test(String(x).slice(o.name.length + 2))));
      if (row) row.check.title = [String(x), row.check.title].filter(Boolean).join("\n");
      else {
        // a further set's line offers that set alone, whose data the run then keeps
        const sets = (v.input_checks && v.input_checks.sets) || [];
        const set = sets.find((s) => s && s.label && s.seed != null && String(x).startsWith(s.label + ": "));
        said.push(`<div class="se-note ov-reason">${esc(x)}` +
          (set && typeof LaunchRules === "object" ? LaunchRules.refSetLinkHtml(set, r.name, esc) : "") + `</div>`);
      }
    }
    const reasons = said.join("");
    const table = rows.length ? bufTableHtml(rows, r) : `<div class="se-runsame">no buffers read back</div>`;
    return `<div class="ov-result" data-tab="overview">` +
      // what ran and what it found, then where and which run (the link to Logs)
      // a run on the built-in default launch says so first, loud, as the verdict line did (defaultLaunchBadge)
      `<div class="ov-head">${defaultLaunchBadge(r) || ""}<span class="ov-verdict">${head}</span>` +
      (who ? `<span class="ov-who">${esc(who)}</span>` : "") + lookTag(r) + earlier + inputSetChip(r) +
      (counts ? `<span class="ov-counts" title="${esc(String(counts).replace(/<[^>]+>/g, "").replace(/&middot;/g, "·"))}">${counts}</span>` : "") +
      rc + warn + (c.clock != null ? clockChip(null, c) : "") +
      (meta.length ? `<a href="#" class="se-note ov-meta" data-ovtab="details" title="Open Logs">${meta.join(" &middot; ")}</a>` : "") +
      `</div>` + reasons + blockCheckHtml(st.blockCheck) + planNotesHtml(r) +
      valuesToolsHtml(r) + valuesNoteHtml(r, c) + table + `</div>`;
  }
  // A stored run's buffer table, from the subset of its reply the serve stored with it (serve/run/records.py table_of,
  // read by outputpane_traces.js arriveStored), drawn by the live reply's own rows and table. It has no "in .h5"
  // column, whose marks are the run toolbar's read of the file, but an opened row still reads past the head from the
  // run's .h5 while the serve has it (the table's h5_path), and says the file is gone when it has not.
  function storedTableHtml(rn) {
    const r = Object.assign({}, rn.table, { ok: true, run_id: rn.run_id, function: rn.function, patch_id: rn.patch_id || 0,
                                             stored: true });
    const rows = r.mode === "compare" ? compareRowsOf(r, sideNames(r, {})) : singleRowsOf(r);
    return rows.length ? bufTableHtml(rows, Object.assign({}, r, { h5_path: null })) : "";
  }
  function overviewHtml(st) {
    st = st || {};
    const cards = [];
    // When the verdict line names the recording and every card would repeat it, the cards drop theirs.
    const sameAsLine = !!st.verdictProv && (() => {
      const provs = ovProvs(st).map(provWords);
      return provs.length > 0 && provs.every((w) => w === st.verdictProv);
    })();
    const ovChip = (o) => (sameAsLine ? lookTag(o) : provChip(o));
    function ovProvs(st) {
      const S = st.stored || {}, out = [];
      if (S.run) out.push(S.run);
      const sr = st.storedTiming && st.storedTiming.benchmark;
      if (sr && sr.median_us > 0) out.push(st.storedTiming);
      const p = st.profile;
      if (p && p.ok === true && (p.stored || p.seeded)) out.push(p);
      if (st.ktime) { if (st.ktime.seeded) out.push(st.ktime); else if (st.ktimeProv) out.push(st.ktimeProv); }
      else if (S.ktime) out.push(S.ktime);
      const sx = st.sasstrace || (S.sasstrace ? { prov: S.sasstrace } : null);
      if (sx && sx.prov) out.push(sx.prov);
      const t = st.trace;
      if (t && t.records != null && (t.seeded || t.prov)) out.push(t.seeded ? { seeded: t.seeded } : t.prov);
      return out;
    }

    // A card says "SOL unavailable" in one line and keeps the setup error on hover; the Timing tab spells it out.
    const ovSol = (us, prev, cfg, noise) => {
      const m = TIMING.solMetrics ? TIMING.solMetrics(us, cfg) : null;
      return m && m.error ? `<div class="se-note op-sol" role="status" title="${esc(m.error)}">SOL unavailable</div>`
        : solHtml(us, prev, cfg, noise);
    };
    // The CV wears the Timing tab's steadiness colour (noisy red, some noise amber), its word on hover.
    const ovCv = (cv) => {
      if (typeof cv !== "number") return "";
      const sd = TIMING.steadiness ? TIMING.steadiness(cv) : null;
      return ` <span class="se-note${sd && sd.cls !== "tm-good" ? " ov-cv " + sd.cls : ""}"${sd ? ` title="${esc(sd.word)}"` : ""}>` +
        `CV ${(cv * 100).toFixed(1)}%</span>`;
    };
    const r = st.run, c = st.runCtx || {};
    if (r && defaultLaunchOf(r))
      cards.push(ovCard("details", `Logs <span class="badge bad">default launch</span>`,
                        defaultLaunchHtml(r, true), "ov-bad"));
    if (r) {
      if (r.ok !== true || c.invalidated) {
        cards.push(ovCard("details", `Logs <span class="badge bad">${esc(c.invalidated ? "run invalidated" : runFailWord(r, c))}</span>`,
          esc(c.reason || r.error || "malformed response"), "ov-bad"));
      } else {
        // the verdict, the buffers and the GPU, time and run id are the result above the cards (ovResultHtml)
        const compare = r.mode === "compare" || (r.original && r.patched);
        // what the serve cut to fit the run's readback, in its own sentence
        if (r.readback_cut && r.readback_cut.words)
          cards.push(ovCard("overview", "Readback", esc(r.readback_cut.words), "ov-cut"));
        const b = compare ? (r.patched || {}).benchmark : r.benchmark;
        const b0 = compare ? (r.original || {}).benchmark : null;
        if (b && b.median_us > 0) {
          // a previous run on another GPU is no baseline
          const prevHere = TIMING.prevOnThisGpu(c.prev, r);
          let d = "";
          // Coloured only beyond run-to-run noise, using the server's % when given so sign and colour agree.
          const sv = (r.timing || {}).compare;
          const svPct = sv && typeof sv.delta_pct === "number"
            ? (sv.delta_pct >= 0 ? "+" : "−") + Math.abs(sv.delta_pct).toFixed(1) + " %" : null;
          if (b0 && b0.median_us > 0) d = ` <span class="${TIMING.changeClass(b0.median_us, b.median_us, b0, b, sv)}">${esc(svPct || pctStr(b0.median_us, b.median_us))} vs ${esc(sideNames(r, c).a)}</span>`;
          else if (prevHere && prevHere.median_us > 0) d = ` <span class="${TIMING.prevClass(prevHere, b.median_us, b, r)}">${esc(pctStr(prevHere.median_us, b.median_us))} vs prev</span>`;
          cards.push(ovCard("timing", "Timing" + lookTag(r), `<b class="ov-big">${esc(fmtUs(b.median_us))}</b> median${d}` +
            ovCv(b.cv) +
            ovSol(b.median_us, prevHere, TIMING.solResolve ? TIMING.solResolve(st.sol, r) : st.sol,
              TIMING.prevNoise(prevHere, b)), "ov-timing"));
        }
        const sd = compare ? ((r.patched || {}).stdout) : r.stdout;
        if (sd && sd.text) {
          const ls = String(sd.text).replace(/\n$/, "").split("\n");
          cards.push(ovCard("stdout", `Console <span class="se-note">${ls.length} line${ls.length === 1 ? "" : "s"}</span>`,
            `<pre class="ov-pre">${esc(ls.slice(0, 3).join("\n"))}${ls.length > 3 ? /* not a wait: an abbreviated value or static text. */ "\n…" : ""}</pre>`, "ov-stdout"));
        }
      }
    }
    const S = st.stored || {};
    if (S.run) {
      // the last run from the run index: outcome and verdict, and the buffer table stored with it (storedTableHtml)
      const w = storedRunWords(S.run), rn = S.run;
      const tab = rn.table ? storedTableHtml(rn) : "";
      // the label a recording's verdict line leads with, when it names a GPU (as timingpane.js gpuSaid)
      const rnSeed = typeof SeededChip !== "undefined" ? SeededChip.of(rn) : null;
      const rnSaid = rnSeed && SeededChip.gpu(rnSeed) ? SeededChip.label(rnSeed) : "";
      // the Timing card below says this run's median when it shows this run's timing
      const timed = !!(st.storedTiming && st.storedTiming.run_id === rn.run_id && (st.storedTiming.benchmark || {}).median_us > 0);
      const med = typeof rn.median_us === "number" && rn.median_us > 0 && !(timed && typeof rn.base_median_us !== "number")
        ? ` <b class="ov-big">${esc(fmtUs(rn.median_us))}</b> median` +
          (typeof rn.base_median_us === "number" ? ` <span class="se-note">${esc(rn.base_side || "base")} ${esc(fmtUs(rn.base_median_us))}</span>` : "")
        : "";
      const outcome = `<b class="${w.bad ? "rc-stale" : "ov-ok"}">${esc(rn.ok === false ? "failed" : "ran")}</b>`;
      cards.push(ovCard("overview", `last run${w.mode && w.mode !== "single" ? " " + esc(w.mode) : ""} <span class="se-note">${esc(fnShort(rn.function || ""))}</span> ` +
        ovChip(rn),
        // the outcome leads the median's line, or the note line when the Timing card says the median
        (med ? outcome + med : "") +
        (rn.verdict ? `<div class="ov-head" title="${esc(rn.verdict)}">${esc(plainWords(rn.verdict).slice(0, 300))}</div>` : "") +
        // the GPU hides while the verdict line's "recorded on <gpu>" names it (outputpane.js syncTabProv, data-said);
        // the run id cut as the NCU profile tab cuts it (rn_ and 8 hex), the whole id on hover
        `<div class="se-note">${med ? "" : outcome + " &middot; "}${rn.device || rn.gpu ? `<span${rnSaid ? ` data-said="${esc(rnSaid)}"` : ""}>` +
          `${esc(ResultGpu.name(rn.gpu_type, rn.device || rn.gpu))} &middot; </span>` : ""}${[
          rn.run_id ? `run <code title="${esc(rn.run_id)}">${esc(String(rn.run_id).slice(0, 11))}</code>` : "",
          tab || (typeof cpuNow === "function" && cpuNow()) ? "" : "run again for outputs"].filter(Boolean).join(" &middot; ")}</div>` +
        tab, "ov-values" + (tab ? " ov-hastab" : "") + (w.bad ? " ov-bad" : "")));
    }
    // the stored timing (sassedit.js loadStoredTiming) while no timed run of yours replaced it
    const sr = st.storedTiming && st.storedTiming.benchmark;
    if (sr && sr.median_us > 0) {
      const g = ResultGpu.of(st.storedTiming) || "";
      // a recording's chip (or the verdict line) and a last-run card on the same GPU already name it, so the
      // face leaves it to the median's hover; a stored row of an earlier session keeps it on the face
      const named = !!g && ((typeof SeededChip !== "undefined" && !!SeededChip.of(st.storedTiming)) ||
        (!!S.run && S.run.gpu === g));
      cards.push(ovCard("timing", "Timing " + ovChip(st.storedTiming) +
        (st.timingOther ? ` <span class="rc-stale" title="${esc(st.timingOther)}">&#9888; other build</span>` : ""),
        `<b class="ov-big"${g ? ` title="on ${esc(g)}"` : ""}>${esc(fmtUs(sr.median_us))}</b> median` +
        ovCv(sr.cv) +
        (sr.iters ? ` <span class="se-note">${esc(Number(sr.iters).toLocaleString("en-US"))} timed runs</span>` : "") +
        (g && !named ? ` <span class="se-note">${esc(g)}</span>` : "") +
        ovSol(sr.median_us, null, TIMING.solResolve ? TIMING.solResolve(st.sol, st.storedTiming) : st.sol, 2), "ov-timing"));
    }
    if (st.profile) {
      const p = st.profile;
      if (p.ok === true) {
        const s = (p.ncu || {}).summary || {};
        const tiles = [["duration", typeof s.duration_ns === "number" ? fmtDurNs(s.duration_ns) : null],
                       ["SM", typeof s.compute_sm_pct === "number" ? fmtPctTile(s.compute_sm_pct) : null],
                       ["DRAM", typeof s.dram_pct === "number" ? fmtPctTile(s.dram_pct) : null],
                       ["occupancy", typeof s.achieved_occupancy_pct === "number" ? fmtPctTile(s.achieved_occupancy_pct) : null]]
          .filter(t => t[1] != null).map(t => `<span class="ov-tile"><b>${esc(t[1])}</b> <span class="se-note">${t[0]}</span></span>`);
        cards.push(ovCard("profile", "NCU profile" +
          (p.stored || p.seeded ? " " + ovChip(p) : lookTag(p)) +
          (st.profileOther ? ` <span class="rc-stale" title="${esc(st.profileOther)}">&#9888; other build</span>` : ""),
          tiles.join(" ") + (p.diff && p.diff.headline ? `<div class="se-note">${esc(String(p.diff.headline).slice(0, 80))}</div>` : ""), "ov-profile"));
      } else if (window.Boundary && Boundary.gpuLimitCut(p)) {
        cards.push(ovCard("profile", "NCU profile " + Boundary.gpuLimitHtml(p), "", "ov-profile"));
      } else cards.push(ovCard("profile", `NCU profile <span class="badge bad">${esc(failWord(p, "profile failed"))}</span>`, esc(p.error || ""), "ov-bad"));
    }
    // The measured timeline, only once a ktime capture exists.
    if (st.ktime) {
      const T = typeof window !== "undefined" && window.Ktimeline;
      const K = st.ktime;
      // ktimeLead says whether it is a hang and, without a Timeline model, what was measured.
      // a capture sent without its warps has no lead or coverage the browser can compute.
      const KW = ktimeWithheld(K);
      const L = T && !KW ? ktimeLead(T, K) : null;
      const cov = T && !KW ? T.coverage(K) : null;
      // The face is the stored card's (ktimeFace): the top wait, or a hang's verdict. A capture with no wait to
      // lead with says how much it measured, as every opened card once did: its data points
      // (warp × point pairs that recorded). That count and the JSON received for it are every card's hover. A
      // capture sent without its warps has only its headline to go by, so its face is the headline's, as a stored
      // capture's is, over the line that says what was not sent.
      const hang = L && L.kind === "hang", tw = L && !hang ? L.wait : null;
      const bytes = st.ktimeBytes, mib = bytes > 0 ? (bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0) : null;
      const fired = cov ? cov.fired.toLocaleString("en-US") : "", points = `data point${cov && cov.fired === 1 ? "" : "s"}`;
      const measured = !cov ? "" :     // (no Timeline model on the page: no count claimed)
        `${fired} ${points} (${T.plural(cov.warps, "warp")} × ${T.plural(cov.points, "point")}: ` +
        `${cov.fired} of ${cov.total} recorded)` +
        (mib ? `, ${mib} MiB of JSON received from the server, uncompressed` : "");
      const head = plainWords((K.summary || {}).headline || "");
      const said = hang ? L.hang.tip : typeof pcRefsAsRows === "function" && pcRefsAsRows ? pcRefsAsRows(head, K) : head;
      // typeof: node harnesses lift this function without the bound helper
      const face = KW ? (head ? ktimeHeadFace(said, typeof storedStop === "function" ? storedStop(head) : "") : null)
        : hang ? { big: L.hang.verdict, cls: "op-hangverdict", small: L.hang.where.split(" · ")[0] }
        : tw ? { big: tw.share == null ? T.fmtCy(tw.median) + " cy" : T.fmtPct(tw.share), word: "waiting",
                 small: ktimeWaitRow(T.waitName ? T.waitName(tw.pt) : T.pointLabel(tw.pt)) }
        : cov ? { big: fired, word: points } : null;
      const body = (face ? ktimeFace(face) : "") + (KW ? ktimeWithheldCard(KW) : "");
      const who = fnShort(K.kernel || K.function || "");
      if (window.SeededBanner) { if (K.seeded) SeededBanner.note(K.seeded, "ktime"); else SeededBanner.retract("ktime"); }
      cards.push(ovCard("ktime", `Warp timeline` + (who ? ` <span class="se-note">${esc(who)}</span>` : "") +
        ktimeScheduleChip(K, " ") +
        (K.seeded ? " " + ovChip(K) : (st.ktimeProv ? " " + ovChip(st.ktimeProv) : "") +
          (lookMeasured(st.ktimeProv) ? "" : lookTag(K))) +
        (st.ktimeStale ? ` <span class="rc-stale" title="${esc(st.ktimeStale)}">&#9888; ` +
          `${st.ktimeOther ? "other build" : "stale"}</span>` : ""),
        body, "ov-ktime", [said, measured].filter(Boolean).join("\n")));
    } else if (S.ktime) {
      // stored, not read yet (megabytes): its catalog headline, short on the face and whole in the hover
      // typeof: node harnesses lift this function without the bound helper
      const h0 = plainWords(S.ktime.headline || ""), stop = storedStop(h0);
      const h = typeof pcRefsAsRows === "function" && pcRefsAsRows ? pcRefsAsRows(h0, S.ktime) : h0;
      cards.push(ovCard("ktime", `Warp timeline <span class="se-note">${esc(fnShort(S.ktime.function || ""))}</span>` +
        ktimeScheduleChip(S.ktime, " ") + " " + ovChip(S.ktime), ktimeFace(ktimeHeadFace(h, stop)),
        "ov-ktime" + (stop ? " ov-bad" : ""), h));
    }
    const t = st.trace;
    let wv;
    if (t && t.records != null)
      // counts grouped for reading (16,384); "warp 0 of 16,384", not a fraction
      wv = `<span class="rc-ok">trace available</span> &middot; ${esc(Number(t.records).toLocaleString("en-US"))} records` +
        (t.set ? ` &middot; ${esc(String(t.set))} warps${t.warps != null ? " of " + esc(Number(t.warps).toLocaleString("en-US")) : ""}`
          : t.warp != null ? ` &middot; warp ${esc(String(t.warp))}${t.warps != null ? " of " + esc(Number(t.warps).toLocaleString("en-US")) : ""}` : "") +
        (t.stale ? ` &middot; <span class="rc-stale">stale</span>` : "") +
        (t.other && switchBuildHtml && t.other.version_id ? switchBuildHtml(t.other.version_id) : "");
    else if (t && t.loading) wv = `<span class="se-note">${KElapsed.wait("loading the CUDA trace…", t.startedAt)}</span>`;
    else if (t && t.otherBuild)
      wv = `<span class="rc-stale">${t.otherBuild.unknown ? "state unknown" : "other build"}</span>` +
        " &middot; values hidden" +
        (switchBuildHtml && !t.otherBuild.unknown && t.otherBuild.version_id
          ? switchBuildHtml(t.otherBuild.version_id) : "");
    else if (t && t.stale) wv = `<span class="rc-stale">CUDA trace is stale</span> — capture again from the CUDA trace tab`;
    if (wv) cards.push(ovCard("waveform", "CUDA trace" +
      (t && t.records != null && (t.seeded || t.prov) ? " " + ovChip(t.seeded ? { seeded: t.seeded } : t.prov) : "") +
      (t && t.records != null && t.other ? traceOtherChip(t.other, true) : ""),
      wv, t && t.records != null ? "ov-wave" : "ov-wave ov-empty"));
    const sx = st.sasstrace || (S.sasstrace ? { summary: { headline: S.sasstrace.headline },
      fn: S.sasstrace.function, prov: S.sasstrace } : null);
    if (sx) {
      const h = plainWords((sx.summary || {}).headline || ""), stop = storedStop(h);
      cards.push(ovCard("sasstrace", `SASS trace` + (sx.fn ? ` <span class="se-note">${esc(fnShort(sx.fn))}</span>` : "") +
        // a live trace of a saved state from look wears its tag, as the Warp timeline's card does
        (sx.prov ? " " + ovChip(sx.prov) : sx.doc ? lookTag(sx.doc) : "") + (sx.stale ? " " + staleChip(sx.other ? "other build" : "stale", sx.stale) : ""),
        `<div class="ov-head" title="${esc(h)}">` + (stop ? `<b class="rc-stale">${esc(stop)}</b> ` : "") +
        `${esc(h.slice(stop.length).replace(/^[:;\s]+/, "").slice(0, 300))}</div>`,
        "ov-sasstrace" + (stop || sx.stopped ? " ov-bad" : "")));
    }
    const result = ovResultHtml(st);
    if (!cards.length && !result && st.noKernel)       // an empty serve: one line, no verbs to press
      return `<div class="ov-empty-note se-note">Open or create a kernel to run it.</div>`;
    const lookTop = st.look ? lookOverviewHtml(st.look) : "";
    if (!cards.length && !result && st.look) return lookTop;
    // the working state with no result: the verdict line above already says so, so this says only where the other
    // states' results are, in place of the bare "No results yet" (it said "no run yet" a second time), and
    // only when another state has one: a kernel that never ran has nothing in History to point at
    const stateNote = st.stateNone && st.elsewhere
      ? `<div class="se-note ov-state-none">Results of other states are in History.</div>` : "";
    // what the next run saves, a chip that opens the save settings (outputpane_insass.js paintH5Save fills it)
    const save = `<div class="op-tools ov-saveonly"><span class="h5s-host ov-save" id="ovSave" role="group" ` +
      `aria-label="what the next run saves in its H5" hidden></span></div>`;
    // With no result the Overview holds one line above the save chip, whatever it says, so no answer moves the chip:
    // 'No results yet.', the History note, or the line kept unseen. Unseen while the stored results are read, since
    // 'No results yet' may not be true then (or what it said for this kernel before, `keep`), and in a working state
    // with no run of another state, whose verdict line already says 'no result yet'. It says nothing there
    // about History, because the listing reads only the runs a state shows, not every row History holds (a
    // "Time against" pair run, for one).
    const line = (cls, text, unseen) => `<div class="ov-empty-line se-note ${cls}"` +
      `${unseen ? ' aria-hidden="true"' : ""}>${text}</div>`;
    if (!cards.length && !result)
      return (st.keep ? st.keep
        : st.reading ? line("ov-empty-note ov-reading", "No results yet.", true)
        : st.stateNone && st.elsewhere ? line("ov-state-none", "Results of other states are in History.")
        : st.stateNone ? line("ov-empty-note ov-reading", "No results yet.", true)
        : line("ov-empty-note", "No results yet.")) + save;
    // no run file row to hold the chip: it leads the cards
    return stateNote + lookTop + (result || save) + (cards.length ? `<div class="ov-grid">${cards.join("")}</div>` : "");
  }

  // Which tab to focus after an event; `after` is the user's "after run" choice; a failed trace or profile is `error`.
  function pickTab(event, has, after) {
    has = has || {};
    after = AFTER_CHOICES.indexOf(after) >= 0 ? after : "target";
    if (event === "run" || event === "time") {
      if (after === "target") return event === "time" ? "timing" : "overview";
      if (after === "stay") return null;
      if (after === "h5") return has.h5 ? "h5" : "overview";
      if (after === "waveform" && !has.trace) return "overview";
      if (after === "profile" && !has.profile) return "overview";
      if (after === "stdout" && has.stdout === false) return "overview";
      return after;
    }
    if (event === "trace") return has.trace ? "waveform" : null;
    if (event === "profile") return "profile";
    // ktime and SASS trace are their own verbs (docs/KTIME_PLAN.md): they open their tab whatever "after run" says.
    if (event === "ktime") return has.ktime === false ? "details" : "ktime";
    if (event === "sass_trace") return has.sasstrace === false ? "details" : "sasstrace";
    if (event === "error") return "details";
    return null;
  }

  window.OutputPaneRender = { bind, resultVid, fmtNum, fmtVal, fmtUs, fmtStageMs, fmtBytes, short, stdoutHtml,
      stdoutPairHtml, recordTiming, timingHistory, subjectOf, sideNames, provenanceHtml,
      ovOpen: OV_OPEN, ovMore: OV_MORE, ovDetail: detailBuilder, ovFile: OV_FILE, ovFileResult: fileReadResult, ovReplyKept: replyKept,
      ovPeek: (key) => { const b = detailBuilder(key); return b && b.peek ? peekHtml(...b.peek, key) : null; }, ovExactValues: exactValues, looksLikeFault, sanitizeOfferHtml, sanitizerHtml, detailsHtml, wireRaw, chip,
      loopTruncatedBadge, planChips, withDefaultLaunchBadge, defaultLaunchHtml, clockChip, serverMsOf,
      serverTimesHtml, e2eBarHtml, closeClock, refreshE2eBars, failWord, runFailWord, verdictLine, traceVerdictLine,
      traceSummaryLine, traceDetailsHtml, overviewHtml, pickTab };
})();
