"use strict";
// window.NcuSource: NCU's per-instruction page as two SASS pane columns, ncu (stalls) and exec (how many times each
// instruction ran, off by default) (docs/NCU_SOURCE.md). A profile with SourceCounters leaves a kernelscope/ncu_source@1
// page: per row, the PC sampler's samples by stall reason and the executed counts. The columns show only on the SASS the
// profile ran: the listing is asked for by the sha256 of its [addr, encoding] pairs and the page's pairs are compared
// again exactly before any cell draws; otherwise they hide and the view strip says why. Never a shifted guess. The pure
// half runs in node (tests/js_ncusource_logic.mjs).
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // [short code, ncu's name, palette class]; the --kt-* classes match the timeline's colours.
  const REASONS = {
    long_sb: ["lsb", "Long Scoreboard", "vmem"],
    lg: ["lg", "LG Throttle", "vmem"],
    tex: ["tex", "Tex Throttle", "vmem"],
    short_sb: ["ssb", "Short Scoreboard", "smem"],
    mio: ["mio", "MIO Throttle", "smem"],
    math: ["math", "Math Pipe Throttle", "alu"],
    wait: ["wait", "Wait", "alu"],
    barrier: ["bar", "Barrier", "sync"],
    membar: ["mbar", "Membar", "sync"],
    sleep: ["slp", "Sleeping", "sync"],
    branch_resolving: ["br", "Branch Resolving", "other"],
    dispatch: ["disp", "Dispatch Stall", "other"],
    drain: ["drn", "Drain", "other"],
    no_inst: ["noi", "No Instruction", "other"],
    misc: ["misc", "Misc", "other"],
    not_selected: ["nsel", "Not Selected", "idle"],
    selected: ["sel", "Selected", "issue"],
  };
  const reasonOf = (k) => REASONS[k] || [String(k || "?").slice(0, 4), String(k || "?"), "other"];

  // Byte for byte what the serve hashes (ncu_source.py identity_json). null when any row has no encoding.
  function identityOf(insns) {
    if (!Array.isArray(insns) || !insns.length) return null;
    const out = [];
    for (const r of insns) {
      if (!r || r.label != null) continue;
      if (r.ic == null || r.addr == null) return null;
      out.push([Number(r.addr), String(r.ic).replace(/^0x/i, "").toLowerCase().padStart(32, "0")]);
    }
    return out.length ? JSON.stringify(out) : null;
  }

  /** The share of the samples, in at most five characters. */
  function fmtShare(x) {
    if (x == null || !isFinite(x)) return "";
    const p = x * 100;
    if (p >= 9.95) return Math.round(p) + "%";
    if (p >= 0.095) return p.toFixed(1) + "%";
    if (p >= 0.005) return p.toFixed(2) + "%";
    return p > 0 ? "<.01%" : "0%";
  }
  const fmtInt = (n) => (n == null ? "0" : Number(n).toLocaleString("en-US"));

  // Rows by address, population totals and the hottest row, for all samples, not-issued and executed counts.
  function indexPage(page) {
    const byAddr = new Map();
    let maxAll = 0, maxNi = 0, maxEx = 0, sumEx = 0, unknown = false;
    for (const r of (page && page.rows) || []) {
      byAddr.set(Number(r.addr), r);
      if ((r.samples || 0) > maxAll) maxAll = r.samples;
      if ((r.not_issued || 0) > maxNi) maxNi = r.not_issued;
      if ((r.executed || 0) > maxEx) maxEx = r.executed;
      sumEx += r.executed || 0;
      if (timesRun(r) === null) unknown = true;
    }
    const t = (page && page.totals) || {};
    // a page whose total is null counted no instructions (the hardware part alone, ncu_source._executed): its rows'
    // missing counts are unknown, not 0
    const collected = (k) => !(Object.hasOwn(t, k) && t[k] === null);
    const counted = collected("executed");
    return { byAddr, sampled: sampledOf(page), all: { total: t.samples || 0, max: maxAll },
             ni: { total: t.not_issued || 0, max: maxNi, counted: collected("not_issued") },
             threads: collected("threads"),
             // launches: ncu's results, one per launch; null when the page does not say, and it is never taken for one.
             // total: null when a row's count is unknown (`partial`), as any total then leaves it out; with every
             // row's count known, the rows' sum where the page has no total, as the serve sums it
             exec: { total: unknown || !counted ? null : t.executed || sumEx, partial: unknown, max: maxEx, counted,
                     launches: (page && page.results) || null, warps: warpsOf(page && page.launch) } };
  }

  // The warps of one launch: the grid's blocks, each of its threads over 32 rounded up (a last warp may be part full).
  // null when the page does not say what was launched.
  function warpsOf(launch) {
    const product = (dims) => (Array.isArray(dims) && dims.length && dims.every((d) => Number(d) > 0)
      ? dims.reduce((a, d) => a * Number(d), 1) : null);
    const blocks = product(launch && launch.grid), threads = product(launch && launch.block);
    return blocks && threads ? blocks * Math.ceil(threads / 32) : null;
  }

  // Ties go to the name that sorts first, so the pick is stable.
  function topReason(row, pop) {
    const d = (row && (pop === "ni" ? row.stall_ni : row.stall)) || {};
    let best = null, n = 0;
    Object.keys(d).sort().forEach((k) => { if (d[k] > n) { n = d[k]; best = k; } });
    return best;
  }

  /** What one cell draws: `null` = the row has no page row (a label). */
  function cellModel(row, index, pop) {
    if (!row) return null;
    const P = pop === "ni" ? index.ni : index.all;
    const n = (pop === "ni" ? row.not_issued : row.samples) || 0;
    if (!n || !P.total) return { zero: true, executed: countOf(row, index) };
    const share = n / P.total, rel = P.max ? n / P.max : 0;
    const key = topReason(row, pop);
    const R = reasonOf(key);
    return {
      zero: false, n, share, rel, key, code: R[0], cls: R[2],
      pct: fmtShare(share),
      // the bar's strength is the share of the kernel (the ktime steps)
      step: share < 0.01 ? 0 : share < 0.05 ? 1 : share < 0.2 ? 2 : 3,
      // the text: brighter as the row nears the hottest one
      heat: rel < 0.1 ? 0 : rel < 0.3 ? 1 : rel < 0.6 ? 2 : 3,
      // At least half the hottest row, and not a 1-sample fluke.
      hot: rel >= 0.5 && n >= 2,
    };
  }

  function reasonList(d, total) {
    return Object.keys(d || {}).sort((a, b) => (d[b] - d[a]) || (a < b ? -1 : 1))
      .map((k) => `${reasonOf(k)[1]} ${d[k]}` + (total ? ` (${fmtShare(d[k] / total)})` : ""))
      .join(" · ");
  }

  // " · N predicated on" when that differs from the row's threads, else ""
  const predOnText = (row) => row.pred_on != null && row.pred_on !== (row.threads || 0)
    ? ` · ${fmtInt(row.pred_on)} predicated on` : "";
  // a row with threads but no count (ncu gave none for it): its threads still say what ran
  const threadsNoCount = (row) => `${fmtInt(row.threads)} threads, with no count of how often it ran` + predOnText(row);

  /** The hover: every number the page has for the row. */
  function tipText(row, index, pop) {
    if (!row) return "";
    const L = [];
    const all = row.samples || 0, ni = row.not_issued || 0;
    const A = index.all, N = index.ni;
    if (pop === "ni")
      L.push(`${fmtInt(ni)} of ${fmtInt(N.total)} not-issued samples (${fmtShare(N.total ? ni / N.total : 0)}) · ${fmtInt(all)} in all`);
    else
      L.push(`${fmtInt(all)} of ${fmtInt(A.total)} stall samples (${fmtShare(A.total ? all / A.total : 0)})` +
             (N.counted ? ` · ${fmtInt(ni)} not issued` : ""));
    const d = pop === "ni" ? row.stall_ni : row.stall;
    if (d && Object.keys(d).length) L.push(reasonList(d, pop === "ni" ? ni : all));
    // a count NCU did not collect (the hardware part alone) is null, and says nothing rather than 0 (ncu_source._executed);
    // so is a page total of not-issued samples or threads that ncu_source left null
    const ex = countOf(row, index), th = row.threads || 0;
    if (ex != null)
      L.push(`executed ${fmtInt(ex)}×` +
             (ex && index.threads ? ` · ${fmtInt(th)} threads (${(th / ex).toFixed(1)} per warp)` : "") + predOnText(row));
    else if (th) L.push(threadsNoCount(row));
    if (row.divergent) L.push(`${fmtInt(row.divergent)} divergent branch${row.divergent === 1 ? "" : "es"}`);
    const m = row.mem;
    if (m) {
      const bits = [];
      if (m.space || m.access) bits.push([m.space, m.access, m.size ? m.size + " b" : ""].filter(Boolean).join(" "));
      if (m.l2_sectors) bits.push(`L2 ${fmtInt(m.l2_sectors)} sectors` +
        (m.l2_sectors_ideal != null ? ` (ideal ${fmtInt(m.l2_sectors_ideal)})` : ""));
      if (m.l2_sectors_excessive) bits.push(`${fmtInt(m.l2_sectors_excessive)} excessive`);
      if (m.smem_conflict_ways) bits.push(`shared ${m.smem_conflict_ways}-way conflicts`);
      if (bits.length) L.push(bits.join(" · "));
    }
    return L.join("\n");
  }

  function cellHtml(row, index, pop) {
    const M = cellModel(row, index, pop);
    if (!M) return `<span class="sc-cell sc-ncu ncu-blank"></span>`;
    if (M.zero) {
      const none = `no ${pop === "ni" ? "not-issued " : ""}samples`;
      const t = M.executed == null ? (row.threads ? `${none} · ${threadsNoCount(row)}` : none)
        : M.executed ? `${none} · executed ${fmtInt(M.executed)}×` : "never executed";
      return `<span class="sc-cell sc-ncu ncu-zero" title="${esc(t)}" data-tip="row"><b>·</b></span>`;
    }
    // Three lanes, nothing drawn over the text.
    const cls = `sc-cell sc-ncu ncu-c-${M.cls} ncu-s${M.step} ncu-h${M.heat}${M.hot ? " ncu-hot" : ""}`;
    return `<span class="${cls}" style="--ncu-f:${(M.rel * 100).toFixed(1)}%" ` +
      `title="${esc(tipText(row, index, pop))}"><span class="ncu-t"></span>` +
      `<b>${esc(M.pct)}</b><i>${esc(M.code)}</i></span>`;
  }

  // ---- the exec column: how many times each instruction ran. Its modes: the setting's value, the menu's word, the
  // header's label, what the number is (a help tip's first sentence: at most 90 characters), and the number of a row
  // that ran `ex` times (null: the page cannot say it).
  const EXEC_MODES = {
    total: { word: "total", label: "exec",
      is: "How many times warps executed this instruction, over every launch the profile ran.",
      of: (ex) => ex },
    warp: { word: "per warp", label: "exec/warp",
      is: "How many times one warp executed this instruction, averaged over every warp launched.",
      of: (ex, r, X) => (X.warps && X.launches ? ex / (X.launches * X.warps) : null) },
    launch: { word: "per launch", label: "exec/launch",
      is: "How many times warps executed this instruction in one launch, on average.",
      of: (ex, r, X) => (X.launches ? ex / X.launches : null) },
    share: { word: "share", label: "exec %",
      is: "This instruction's part of all the instructions that the kernel's warps executed.",
      of: (ex, r, X) => (X.total ? ex / X.total : null) },
    threads: { word: "threads", label: "threads",
      is: "How many of a warp's 32 threads were active when it executed this instruction, on average.",
      of: (ex, r) => (ex && r.threads ? r.threads / ex : null) },
  };
  // The page leaves out a zero and a value ncu did not give alike. So a row without a count never ran, unless threads
  // are recorded for it: then its count is unknown (null).
  const timesRun = (row) => row.executed || (row.threads ? null : 0);
  // A row's count as the ncu cell and the hover say it: null on a page that counted no instructions (its total null)
  // and where timesRun calls it unknown, so the cell, the hover and the exec column agree
  const countOf = (row, index) => (index.exec.counted && row.executed !== null ? timesRun(row) : null);

  /** A count in at most six characters: whole up to 99,999, then three digits and K, M, G or T. An average under 1,000
   *  keeps a decimal, so it does not read as a whole count. The hover has every number in full. */
  function fmtCount(v) {
    if (v > 0 && v < 0.0005) return "<.001";
    if (!Number.isInteger(v) && v < 999.95) return v.toFixed(v < 0.9995 ? 3 : v < 9.995 ? 2 : 1);
    if (v < 99999.5) return fmtInt(Math.round(v));
    let x = v / 1e3, k = 0;
    while (x >= 999.5 && k < 3) { x /= 1e3; k++; }
    return (x < 9.995 ? x.toFixed(2) : x < 99.95 ? x.toFixed(1) : String(Math.round(x))) + "KMGT"[k];
  }
  const inFull = (v) => (v > 0 && v < 0.0005 ? "<.001" : v.toLocaleString("en-US", { maximumFractionDigits: 3 }));

  /** The hover: what the mode's number is, then every mode's number in full. */
  function execTip(row, index, mode) {
    const X = index.exec, ex = timesRun(row), L = [EXEC_MODES[mode].is];
    const of = (m) => EXEC_MODES[m].of(ex, row, X);
    const launches = !X.launches ? "the profile" : X.launches === 1 ? "1 launch" : `${fmtInt(X.launches)} launches`;
    if (ex === null) return L.concat("Here: unknown, because the profile has no count for this row.").join("\n");
    if (!ex) return L.concat(`Here: never, in ${launches}.`).join("\n");
    L.push(`Executed ${fmtInt(ex)}× in ${launches}` + (X.launches > 1 ? `, ${inFull(of("launch"))} per launch` : ""));
    L.push(of("warp") != null ? `${inFull(of("warp"))} per warp (${fmtInt(X.warps)} warps in a launch)`
      : "Per warp: unknown, because the profile does not say what it launched");
    if (X.total) L.push(`${fmtShare(of("share"))} of the kernel's ${fmtInt(X.total)} executed instructions`);
    else if (X.partial) L.push("Share: unknown, because the profile has no count for another row");
    L.push(of("threads") != null ? `${fmtInt(row.threads)} thread executions, ${inFull(of("threads"))} threads per warp`
      : "Threads per warp: not in this profile");
    return L.join("\n");
  }

  function execHtml(row, index, mode) {
    if (!row) return `<span class="sc-cell sc-exec"></span>`;
    const X = index.exec, ex = timesRun(row), v = ex === null ? null : EXEC_MODES[mode].of(ex, row, X);
    const text = v != null ? (mode === "share" ? fmtShare(v) : fmtCount(v)) : ex === 0 ? "·" : "?";
    // the rows that ran at least half as often as the busiest one read brighter, so a hot loop stands out; a row that
    // never ran reads faint, and an unknown count neither
    const cls = ex === 0 ? " ex-zero" : ex && ex >= X.max / 2 ? " ex-hi" : "";
    return `<span class="sc-cell sc-exec${cls}" title="${esc(execTip(row, index, mode))}" data-tip="row">${esc(text)}</span>`;
  }

  // The page's codes for a kernel whose per-instruction counts NCU could not collect, because its instrumented
  // passes break the kernel's SASS (profile_request.py ncu_hang_row) or did not finish in time. The SASS trace
  // instruments the SASS itself, without NCU, so the card opens its tab; the capture stays the person's own press.
  const NCU_CANNOT = new Set(["ncu_hangs_on_sass", "instrumented_part_unfinished", "instrumented_part_remembered"]);
  const straceHtml = (code) => (NCU_CANNOT.has(code)
    ? ` <button type="button" class="se-btn ncu-src-strace" title="The SASS trace records the chosen warps' ` +
      `register writes without NCU">Open SASS trace</button>` : "");
  // What NCU can still count on a kernel whose SASS its default profile breaks: the serve's NCU_COUNT_GROUPS, carried
  // on the line as its offers. Each button is one press of NCU profile in mode metrics with that group's metrics.
  // A CPU-only page has no GPU to press, so it shows none.
  const METRIC_NAME = /^[A-Za-z0-9_.]+$/;
  const cpuOnlyNow = () => typeof window !== "undefined" && !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  function offersHtml(s) {
    if (cpuOnlyNow() || !Array.isArray(s.offers)) return "";
    return s.offers.filter((o) => o && typeof o.label === "string" && Array.isArray(o.metrics) && o.metrics.length &&
                                  o.metrics.every((m) => typeof m === "string" && METRIC_NAME.test(m)))
      .map((o) => {
        // a help tip is at most 90 characters: a group too long to list is named by its count
        const of = "One NCU profile in mode metrics, of ", names = o.metrics.join(", ");
        const n = o.metrics.length;
        const tip = of + (of.length + names.length <= 90 ? names : `${n} metric${n === 1 ? "" : "s"}`);
        return ` <button type="button" class="se-btn ncu-src-count" data-metrics="${esc(o.metrics.join(","))}" ` +
          `title="${esc(tip)}">${esc(o.label)}</button>`;
      }).join("");
  }
  // A page of named metrics (mode metrics) counted instructions and sampled no stalls (ncu_source.py sampled): its
  // rows are in the exec column, and the ncu column, whose cells would read "never executed", stands aside.
  // undefined for an older page that does not list its columns, which is taken as sampled.
  function sampledOf(page) {
    const cols = page && page.ncu && page.ncu.columns;
    if (!Array.isArray(cols)) return undefined;
    // the serve's rule (ncu_source.py sampled, reason_key's _STALL_RE)
    return cols.some((c) => String(c).startsWith("Warp Stall Sampling") ||
                            /^stall_[a-z0-9_]+?(?: \(Not Issued\))?$/.test(String(c).trim()));
  }
  // A default profile whose instrumented passes NCU did not finish: the serve remembers it for the cubin and workload
  // and goes straight to the hardware part (profile_ops._remembered_cut). One click asks for the default profile
  // (full_no_pm) again, with the limit they did not finish within as the press's 'timeout', which the memory never
  // holds. A public serve never falls back (profile_ops._cut_at_own_limit), so no card there has the button, and its
  // page keys (page_surface.py) leave 'timeout' out, so no visitor buys a longer profile. A CPU-only page has no GPU.
  const FULL_AGAIN = new Set(["instrumented_part_unfinished", "instrumented_part_remembered"]);
  function fullAgainHtml(s) {
    const limit = s.cut && s.cut.limit_s;
    if (!FULL_AGAIN.has(s.code) || !(limit > 0) || cpuOnlyNow()) return "";
    return ` <button type="button" class="se-btn ncu-full-again" data-timeout="${esc(String(limit))}" ` +
      `title="${esc(`The full_no_pm profile again, its instrumented sections too, under a ${limit} s limit`)}">` +
      `Try the full profile</button>`;
  }

  /** The Profile tab's per-instruction list (top rows, click -> SASS row). */
  function cardHtml(r) {
    const s = r && r.source;
    if (!s) {
      const mode = r && r.collect && r.collect.mode;
      return `<div class="ncu-src ncu-src-off">Per instruction: not collected` +
        (mode ? ` (profile mode <code>${esc(mode)}</code>; <code>full</code>, <code>detailed</code> and <code>sections</code> collect it` +
          `, and <code>metrics</code> naming its counts)` : "") +
        `</div>`;
    }
    if (!s.summary && s.stored === true && !s.code) {
      // A serve from before profile_get read the summary: the page is there and the column shows it.
      return `<div class="ncu-src ncu-src-off">Per instruction: ${fmtInt(s.samples)} stall samples · ` +
        `${fmtInt(s.rows)} rows <span class="se-note">in the SASS pane's ncu column</span></div>`;
    }
    if (!s.summary) {
      return `<div class="ncu-src ncu-src-bad"><span class="badge bad">${esc(s.code || "no page")}</span> ` +
        `Per instruction: ${esc(s.why || "no page")}` +
        (s.hint ? ` <span class="se-note">${esc(s.hint)}</span>` : "") + offersHtml(s) + fullAgainHtml(s) +
        straceHtml(s.code) + `</div>`;
    }
    if (s.summary.sampled === false) {
      // counts of named metrics: no stall samples, so no hottest rows, and the exec column has the numbers
      const sum = s.summary;
      // only instruction counts fill the exec column; other named metrics show in no SASS pane column
      const where = !(s.stored === true || !!(r.source_page && r.source_page.sass_identity))
        ? "not in the SASS pane: " + (s.why || s.code || "the page was not stored")
        : sum.executed ? "the SASS pane's exec column" : "no SASS pane column shows these metrics";
      return `<div class="ncu-src ncu-src-counted"><div class="ncu-src-head"><b>Per instruction</b> · ` +
        `${fmtInt(sum.rows)} rows counted` + (sum.executed ? ` · ${fmtInt(sum.executed)} instructions executed` : "") +
        ` · no stall samples (this profile counted named metrics) <span class="se-note">${esc(where)}</span></div></div>`;
    }
    const sum = s.summary, top = (sum.top || []).slice(0, 8);
    // Only to a page the SASS pane can show: stored, or a pending build's riding the reply.
    const jump = s.stored === true || !!(r.source_page && r.source_page.sass_identity);
    const rows = top.map((t) => {
      const R = reasonOf(t.reason);
      const w = sum.top[0] && sum.top[0].samples ? (t.samples / sum.top[0].samples) * 100 : 0;
      const tip = `${fmtInt(t.samples)} of ${fmtInt(sum.samples)} samples · ${R[1]}` +
        (t.executed == null ? "" : ` · executed ${fmtInt(t.executed)}×`) +
        (jump ? " — click: show the row" : "");
      const inner = `<span class="ncu-t" style="--ncu-f:${w.toFixed(1)}%"></span><b>${esc(fmtShare(t.share))}</b>` +
        `<i>${esc(R[1])}</i><span class="ncu-src-num">#${Number(t.addr) / 16 + 1}</span>` +
        `<code>${esc(t.text || "")}</code>`;
      return jump
        ? `<button type="button" class="ncu-src-row ncu-c-${R[2]}" data-addr="${Number(t.addr)}" title="${esc(tip)}">${inner}</button>`
        : `<div class="ncu-src-row ncu-src-static ncu-c-${R[2]}" title="${esc(tip)}">${inner}</div>`;
    }).join("");
    // A click checks the listing on screen is this profile's SASS before it jumps.
    const sha = /^[0-9a-f]{64}$/.test(String(s.sass_sha256 || "")) ? s.sass_sha256 : "";
    return `<div class="ncu-src" data-sha="${sha}"><div class="ncu-src-head"><b>Per instruction</b> · ` +
      `${fmtInt(sum.samples)} stall samples · ${fmtInt(sum.rows)} rows` +
      (sum.samples ? "" : " · no samples (the kernel ran too briefly to sample)") +
      (jump ? ` <span class="se-note">the SASS pane's ncu column</span>`
        : ` <span class="se-note">not in the SASS pane: ${esc(s.why || s.code || "the page was not stored")}</span>`) +
      `</div>` + (rows ? `<div class="ncu-src-list"><div class="ncu-src-row ncu-src-cols">` +
        `<span class="ncu-t"></span><b>share</b><i>top stall reason</i><span class="ncu-src-num">row</span>` +
        `<code>SASS</code></div>${rows}</div>` : "") + `</div>`;
  }

  const PURE = { REASONS, identityOf, fmtShare, indexPage, topReason, cellModel,
                 tipText, cellHtml, cardHtml, EXEC_MODES, warpsOf, fmtCount, execHtml };
  if (typeof window === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = PURE;
    return;
  }

  // ------------------------------------------------------------ the page
  const STATE = new Map();          // identity string -> entry
  const IDENT = new WeakMap();      // listing rows -> identity string | null
  const STATE_CAP = 16;
  let SHOWN = null;                 // the entry of the listing last rendered
  const KS = () => window.KSettings || null;
  const pop = () => (KS() && KS().spec && KS().spec("sass.ncu.samples")
    ? (KS().get("sass.ncu.samples") === "ni" ? "ni" : "all") : "all");
  const execMode = () => {
    const v = KS() && KS().spec && KS().spec("sass.exec.mode") ? KS().get("sass.exec.mode") : "total";
    return Object.hasOwn(EXEC_MODES, v) ? v : "total";
  };

  function listingOf(flow) {
    const A = window.AppLive && AppLive.artifact && AppLive.artifact();
    const fns = A && A.data && A.data.functions;
    if (!fns || !flow) return null;
    for (const fn of Object.keys(fns)) {
      const F = fns[fn];
      if (F && F.flow === flow && Array.isArray(F.split_insns))
        return { name: String(A.file || "").replace(/\.json$/, ""), fn, insns: F.split_insns };
    }
    return null;
  }

  async function sha256Hex(text) {
    const c = window.crypto && window.crypto.subtle;
    if (!c) return null;
    const buf = await c.digest("SHA-256", new TextEncoder().encode(text));
    return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
  }

  // Look mode: only the profile that measured that state (OutputPane.lookRunId). undefined = not looking; null = looking, nothing measured.
  const lookRun = () => (window.OutputPane && OutputPane.lookRunId
    ? OutputPane.lookRunId("profile") : undefined);
  const looking = () => !!(window.KSubject && KSubject.looking && KSubject.looking());
  // The state an entry answers for: "" for the working copy, else the looked version and the profile that measured it.
  const lookKey = () => (looking() ? (KSubject.looking() + "\u00b7" + (lookRun() || "")) : "");
  // `peek`: the entry in hand, never a new ask (a column that is off reads no profile)
  // A build's reply brought the profile answer for this listing (app_sass.js takeSassSeed), for the digest of its
  // rows the serve read: loadInto takes it in place of its own read when the page's digest of the rows is the same.
  function seed(flow, r) {
    // only where the column asks itself, and with the digest it asks by (none without WebCrypto)
    if (!wanted() || !(window.crypto && window.crypto.subtle)) return false;
    const L = listingOf(flow);
    if (!L || !r || typeof r.sass_sha256 !== "string" || lookKey()) return false;
    let ident = IDENT.get(L.insns);
    if (ident === undefined) { ident = identityOf(L.insns); IDENT.set(L.insns, ident); }
    if (!ident || STATE.has(ident)) return false;
    const e = { name: L.name, fn: L.fn, ident, lk: "", status: "new", look: null, seeded: r };
    STATE.set(ident, e);
    while (STATE.size > STATE_CAP) STATE.delete(STATE.keys().next().value);
    load(e);
    return true;
  }
  function entryFor(flow, peek) {
    const L = listingOf(flow);
    if (!L) return null;
    let ident = IDENT.get(L.insns);
    if (ident === undefined) { ident = identityOf(L.insns); IDENT.set(L.insns, ident); }
    if (!ident) return { L, status: "noident" };
    const lk = lookKey();
    const key = ident + (lk ? "\u0000" + lk : "");
    let e = STATE.get(key);
    if (!e || e.name !== L.name || e.fn !== L.fn) {
      if (peek) return null;
      e = { name: L.name, fn: L.fn, ident, lk, status: "new", look: lk ? { run: lookRun() || null } : null };
      STATE.set(key, e);
      while (STATE.size > STATE_CAP) STATE.delete(STATE.keys().next().value);
      load(e);
    }
    return e;
  }

  async function load(e) {
    if (e.status === "loading") return;
    e.status = "loading";
    let settle;
    e.settled = new Promise((res) => { settle = res; });
    try { await loadInto(e); } finally { settle(); }
  }
  async function loadInto(e) {
    let r = null;
    if (e.look && !e.look.run) {          // a look, and no profile of its state
      e.status = "none"; e.latest = null;
      if (SHOWN === e) paintNote(e);
      return;
    }
    try {
      const sha = await sha256Hex(e.ident);
      e.sha = sha;
      // a build's reply brought the answer for this listing's digest (seed): the request this page would send
      const seeded = e.seeded;
      e.seeded = null;
      if (seeded && sha && !e.look && seeded.sass_sha256 === sha) r = seeded;
      else {
        const body = { name: e.name, function: e.fn };
        if (sha) body.sass_sha256 = sha;
        if (e.look) body.run_id = e.look.run;
        const t = await window.Panes.httpPost("api/profile_source", body);
        r = t && t.json;
      }
    } catch (err) { r = { ok: false, code: "unreachable", error: String(err) }; }
    const page = r && r.ok ? r.page : null;
    // The proof: the page's pairs are this listing's, byte for byte.
    const same = !!(page && page.sass_identity &&
      JSON.stringify(page.sass_identity.instructions) === e.ident &&
      (!e.sha || page.sass_sha256 === e.sha));
    if (same) {
      e.status = "ok"; e.page = page; e.index = indexPage(page);
      e.run = (r && r.profile) || null;           // the run's version and cubin
    } else if (page) {
      // A newest page with no digest is of other SASS: stale, never shifted.
      e.status = "none"; e.latest = Object.assign({}, r.profile || {}, { source: { stored: true } });
    } else if (r && (r.code === "no_matching_profile" || r.code === "no_profile")) {
      e.status = "none"; e.latest = r.latest || null;
    } else {
      e.status = "error"; e.why = (r && (r.error || r.code)) || "no reply";
    }
    if ([...STATE.values()].includes(e)) {
      // with both columns off no note is shown: a late answer (the columns menu or a Profile tab click asked) paints none
      if (SHOWN === e || (!SHOWN && wanted())) paintNote(e);
      if (e.status === "ok" && window.AppLive && AppLive.rerenderSass) AppLive.rerenderSass();
      else if (window.SassCols) SassCols.refillMenu();      // an open columns menu says why the columns are empty
    }
  }

  // The SASS pane draws a listing once its ncu and exec cells are known (app_sass.js holdSass): null when neither column
  // draws or the listing's profile ask is answered, else a promise that settles with the answer.
  const inDiff = () => !!(window.SassDiff && SassDiff.enabled && SassDiff.enabled());
  // Whether the ncu or the exec column draws here (on, not stepped aside for the pane's width, not in diff mode): only
  // then does a listing's draw ask for its profile.
  const wanted = () => !!window.SassCols && !inDiff() &&
    ["ncu", "exec"].some((id) => SassCols.isOn(id) && !SassCols.narrowHidden(id));
  function pending(flow) {
    if (!wanted()) return null;
    const e = entryFor(flow);
    return e && (e.status === "new" || e.status === "loading") && e.settled ? e.settled : null;
  }

  // Forget this kernel's answers so the next render asks again; adopt a pending profile's page from the reply.
  function adopt(r, ctx) {
    if (!r || r.ok !== true) return;
    const name = String((ctx && ctx.name) || r.name || "");
    const fn = String((ctx && ctx.fn) || r.function || "");
    // A stored profile with no page of its own brings nothing for an answered listing: forgetting would only hide
    // the column while the page it shows is asked again. A read that failed is asked again.
    if (ctx && ctx.stored && !(r.source_page && r.source_page.sass_identity)) {
      let gone = false;
      for (const [k, e] of [...STATE.entries()])
        if (e.name === name && e.fn === fn && e.status === "error") { STATE.delete(k); gone = true; }
      if (gone) { SHOWN = null; if (window.AppLive && AppLive.rerenderSass) AppLive.rerenderSass(); }
      return;
    }
    for (const [k, e] of [...STATE.entries()])
      if (e.name === name && e.fn === fn) STATE.delete(k);
    const pg = r.source_page;
    if (pg && pg.sass_identity && Array.isArray(pg.sass_identity.instructions)) {
      const ident = JSON.stringify(pg.sass_identity.instructions);
      STATE.set(ident, { name, fn, ident, lk: "", sha: pg.sass_sha256, status: "ok", page: pg,
                         index: indexPage(pg) });
    }
    SHOWN = null;
    if (window.AppLive && AppLive.rerenderSass) AppLive.rerenderSass();
  }

  // The modes whose profile carries a sampled page (ncu_source.collects_source); mode metrics carries one of counts
  // only when it names SourceCounters' metrics.
  const SAMPLING_MODES = new Set(["full", "full_no_pm", "detailed", "sections"]);
  function paintNote(e) {
    const V = window.SassViewStrip;
    if (!V || !V.set) return;
    let note = "", title = "";
    const other = e && e.status === "ok" && !e.look ? otherBuild(e.run) : null;
    if (other) {
      // The same SASS measured on another build: drawn and labelled, never as this state's.
      // the build is the hover's: the face says whose samples these are in three words
      note = "ncu: from another build";
      title = `Profiled on ${other}, whose SASS matches this listing. Profile this state to see its own.`;
    } else if (e && e.look && !e.look.run && e.status === "none") {
      note = "ncu: not measured here";
      title = "No NCU profile of the state on screen.";
    } else if (e && e.status === "none" && e.latest) {
      const src = e.latest.source || {};
      const Who = "The newest NCU profile of this kernel";
      if (src.stored === true) {
        // A matching page would have been served: a rebuild or another patch. Not "other build": the
        // drawn case above reads "from another build", and the two would read alike.
        note = "ncu: other SASS";
        title = `${Who} ran other SASS than this listing, so its per-row numbers are hidden. Run NCU profile again to see them.`;
      } else if (src.stored === false) {
        note = "ncu: no per-row page";
        title = `${Who} has no per-instruction page: ${src.why || src.code || "not extracted"}.`;
      } else if (SAMPLING_MODES.has(String(e.latest.profile_mode || ""))) {
        // a sampling mode, but a profile from before the pages existed
        note = "ncu: no per-row page";
        title = `${Who} has no per-instruction page. Run NCU profile again to see its per-row numbers.`;
      } else if (e.latest.profile_mode === "hardware") {
        // chosen to skip the instrumented passes, which on some kernels do not finish in time
        note = "ncu: not collected";
        title = `${Who} is a 'hardware' profile, which leaves out the passes that instrument the SASS, where the ` +
          "per-instruction counts come from. Profile with mode full_no_pm (the default), full or detailed to see " +
          "them, if NCU can finish those passes within this server's limit for one profile.";
      } else {
        // a mode that samples no rows (metrics, sol, ...)
        note = "ncu: not collected";
        title = `${Who} collected no per-instruction samples` +
          (e.latest.profile_mode ? ` (profile mode ${e.latest.profile_mode})` : "") +
          ". Profile with mode full_no_pm (the default), full, detailed or sections.";
      }
    }
    V.set("ncu", note ? { note, noteKind: "muted", noteTitle: title } : {});
    if (V.refresh) V.refresh();
  }

  // null when unknown or the same build.
  function otherBuild(run) {
    const OP = window.OutputPane;
    const v = OP && OP.workingState ? OP.workingState() : null;
    if (!run || !v) return null;
    const vids = [run.measured_version_id, run.version_id].filter(Boolean);
    if (vids.includes(v)) return null;
    const d = window.AppLive && AppLive.versionById ? AppLive.versionById(v) : null;
    const cub = d && d.hashes && d.hashes.cubin_sha256;
    if (cub && run.cubin_sha256 && run.cubin_sha256 === cub) return null;
    if (!vids.length && !run.cubin_sha256) return null;
    return "another build" + (vids[0] ? " (" + String(vids[0]).slice(0, 10) + ")" : "");
  }
  // the working state moved: the note says again whose samples these are
  if (typeof document !== "undefined" && document.addEventListener)
    document.addEventListener("kscope:working", () => { if (SHOWN) paintNote(SHOWN); });
  // A look switch renders the listing before the subject settles, so the column picked its samples for the state it
  // left. Once the subject is ready, a listing whose samples answer for another state is drawn again.
  if (typeof document !== "undefined" && document.addEventListener)
    document.addEventListener("kscope:subject", (ev) => {
      if (!ev || !ev.detail || ev.detail.phase === "prepare") return;
      // diff mode has neither column, and leaving it draws the listing again
      if (inDiff()) return;
      if (!SHOWN || SHOWN.lk === lookKey() || !window.AppLive || !AppLive.rerenderSass) return;
      AppLive.rerenderSass();
      // a column switched off or hidden is never asked, so its stale entry would redraw on every later event
      if (SHOWN && SHOWN.lk !== lookKey()) SHOWN = null;
    });

  // ---- the columns -----------------------------------------------------
  // The listing about to draw has its page: both columns ask, and the note says why when it has none. With both off
  // (the columns header asks whether a column turned off has data) only an answer in hand counts; the columns menu
  // asks as it opens (whyNoPage).
  function hasPage(flow) {
    if (inDiff()) return false;
    const e = entryFor(flow, !wanted());
    const next = e && e.ident ? e : null;
    if (next !== SHOWN) { SHOWN = next; paintNote(next); }
    return !!(e && e.status === "ok");
  }
  function whyNoPage(flow) {
    if (inDiff()) return "not in diff mode";
    const e = entryFor(flow);
    if (!e) return "no listing";
    if (e.status === "noident") return "this listing has no instruction encodings";
    if (e.status === "loading" || e.status === "new") return /* not a wait: a tooltip, native option or abbreviated value. */ "looking for a profile…";
    if (e.status === "none" && e.look && !e.look.run) return "not measured at the state on screen";
    if (e.status === "none") {
      const st = e.latest && e.latest.source ? e.latest.source.stored : null;
      const code = e.latest && e.latest.source ? e.latest.source.code : null;
      return !e.latest ? "not profiled yet (an NCU profile fills it)"
        : st === true ? "the profile is of another build: profile again"
        // profiling again gives the same skip: what NCU can still count is one press away (offersHtml)
        // (none when this KernelBox cannot return the report the page lives in)
        : code === "ncu_hangs_on_sass" ? "NCU's default profile breaks this SASS: " +
          ((e.latest.source.offers || []).length ? "Count instructions on the Profile tab" : "see the Profile tab")
        // profiling again gives the remembered skip (profile_ops._remembered_cut): the card's button sends the full set
        : code === "instrumented_part_remembered" || code === "instrumented_part_unfinished"
          ? "NCU's full profile did not finish: Try the full profile on the Profile tab"
        : st === false || SAMPLING_MODES.has(String(e.latest.profile_mode || ""))
          ? "the profile has no per-row page: profile again"
        : "the profile has no per-row numbers (use mode full_no_pm)";
    }
    if (e.status === "error") return "unavailable: " + e.why;
    return "no data";
  }
  // The shown page's row for a cell. null: no page is shown, the row is a label, or the page has no such row.
  function pageRow(ctx) {
    if (!SHOWN || SHOWN.status !== "ok" || ctx.idx == null || !ctx.ins) return null;
    return SHOWN.index.byAddr.get(Number(ctx.ins.addr)) || null;
  }

  function register() {
    if (!window.SassCols) return;
    const capital = (word) => word[0].toUpperCase() + word.slice(1);
    if (KS() && KS().define) {
      KS().define({ id: "sass.ncu.samples", cat: "sass", group: "Layers", page: "index",
                    type: "select", default: "all",
                    options: [{ v: "all", l: "All samples" }, { v: "ni", l: "Not-issued samples" }],
                    label: "ncu column samples",
                    hint: "Which warp-stall samples the ncu column counts: all of them, or only the not-issued ones.",
                    help: "Which of ncu's warp-stall samples the ncu column counts: every sample, or only the ones where the warp did not issue." });
      KS().define({ id: "sass.exec.mode", cat: "sass", group: "Layers", page: "index",
                    type: "select", default: "total",
                    options: Object.entries(EXEC_MODES).map(([v, m]) => ({ v, l: capital(m.word) })),
                    label: "exec column shows",
                    hint: "How the exec column counts an instruction: in all, per warp, per launch, as a share…",
                    help: "What the exec column's number is. Total: every execution by a warp, over all the launches the " +
                      "profile ran. Per warp and per launch: the average for one. Share: the part of all the instructions " +
                      "executed. Threads: how many of a warp's 32 threads were active, on average." });
    }
    SassCols.register({
      id: "ncu", label: "ncu", order: 65, defaultOn: true, align: "left",
      title: "Share of NCU warp-stall samples at this row, and its top stall reason (·: none)",
      note: "NCU stall samples per row",
      hint: "Share of NCU warp-stall samples per row and the top reason",
      watch: ["sass.ncu.samples"],
      options: { get: () => pop(), set: (v) => KS() && KS().set("sass.ncu.samples", v === "ni" ? "ni" : "all"),
                 list: [["all", "all"], ["ni", "not issued"]] },
      // a page of counts alone has no samples to draw, and its zero cells would read "never executed"
      available: (flow) => hasPage(flow) && SHOWN.index.sampled !== false,
      why: (flow) => (hasPage(flow) ? "this profile counted named metrics and sampled no stalls" +
          ((SHOWN.index.exec || {}).max > 0 ? ": see the exec column" : "") : whyNoPage(flow)),
      cell(ctx) {
        return cellHtml(pageRow(ctx), SHOWN && SHOWN.index, pop());
      },
      rowClass(ctx) {
        const row = pageRow(ctx), M = row ? cellModel(row, SHOWN.index, pop()) : null;
        return M && M.hot ? "ncu-hot-row ncu-r-" + M.cls : "";
      },
    });
    SassCols.register({
      id: "exec", label: "exec", order: 66, defaultOn: false,
      title: EXEC_MODES.total.is,
      note: "times each instruction ran, by NCU",
      hint: "How many times each instruction ran in the NCU profile: in all, per warp, per launch…",
      watch: ["sass.exec.mode"],
      options: { get: execMode, set: (v) => KS() && KS().set("sass.exec.mode", v),
                 list: Object.entries(EXEC_MODES).map(([v, m]) => [v, m.word, m.is]) },
      // a page with no executed count at all has nothing for the column to say
      available: (flow) => hasPage(flow) && SHOWN.index.exec.max > 0,
      why: (flow) => (hasPage(flow) ? "the profile has no execution counts" : whyNoPage(flow)),
      header(ctx) {
        const m = EXEC_MODES[execMode()];
        ctx.col.title = m.is;                    // the label's hover says what the mode on screen counts
        return esc(m.label);
      },
      cell(ctx) {
        return execHtml(pageRow(ctx), SHOWN && SHOWN.index, execMode());
      },
    });
  }

  // A style rule, not a class: the windowed list repaints rows from memoized HTML, and a rule matches the replacement too.
  const FLASH_MS = 1600;
  let FLASH_T = 0;
  function flash(i) {
    if (!window.Panes || !Panes.rowFor) return false;
    const row = Panes.rowFor("#sass", i);
    if (!row) return false;
    if (Panes.scrollIntoBand) Panes.scrollIntoBand(document.getElementById("sassPane"), [row]);
    let st = document.getElementById("ncuFlashRule");
    if (!st) {
      st = document.createElement("style");
      st.id = "ncuFlashRule";
      document.head.appendChild(st);
    }
    // drop the rule and re-add it, so a second jump to the same row flashes again
    st.textContent = "";
    void document.body.offsetWidth;
    st.textContent = `#sass .row[data-i="${Number(i)}"] { animation: ncu-flash ${FLASH_MS}ms ease-out; }`;
    clearTimeout(FLASH_T);
    FLASH_T = setTimeout(() => { st.textContent = ""; }, FLASH_MS + 50);
    return true;
  }
  function showAddr(addr, btn, sha) {
    const cur = window.SassFlow && SassFlow.current && SassFlow.current();
    // the ncu and exec columns off, nothing asked for this listing's profile: the click asks, and jumps once it is in
    const e = SHOWN || (cur && cur.flow ? entryFor(cur.flow) : null);
    if (e && e !== SHOWN && (e.status === "new" || e.status === "loading") && e.settled) {
      e.settled.then(() => jumpTo(e, cur, addr, btn, sha));
      return true;
    }
    return jumpTo(e, cur, addr, btn, sha);
  }
  function jumpTo(e, cur, addr, btn, sha) {
    const on = !!(e && e.status === "ok" && e.page && sha && e.page.sass_sha256 === sha);
    const i = cur && SassFlow.rowIndexOfAddr ? SassFlow.rowIndexOfAddr(cur.insns, addr) : null;
    if (!on || i == null || !flash(i)) {
      if (btn) {
        btn.classList.add("ncu-src-miss");
        btn.title = "The SASS on screen is not the listing this profile ran";
      }
      return false;
    }
    return true;
  }
  document.addEventListener("click", (ev) => {
    const at = ev.target && ev.target.closest ? ev.target : null;
    if (at && at.closest(".ncu-src-strace") && window.OutputPane && OutputPane.selectTab) {
      ev.preventDefault();
      OutputPane.selectTab("sasstrace");
      return;
    }
    // The card's two profile presses: "Count instructions" (the group's metrics in mode metrics) and "Try the full
    // profile" (full_no_pm with the cut's limit as its 'timeout'), each the panel's profile settings with those keys
    // laid over them. Both launch at once, refused with a note while another press runs, because the press queue
    // matches a waiting press by its verb alone, so a queued card press and a queued toolbar profile would cancel
    // each other.
    const count = at && at.closest(".ncu-src-count"), full = at && at.closest(".ncu-full-again");
    if (count || full) {
      ev.preventDefault();
      const LP = window.LaunchPanel;
      if (!LP || !LP.paramsOf || !LP.launch) return;
      let params;
      try { params = LP.paramsOf("profile"); } catch (e) { return; }
      if (!params) return;
      if (full) {
        const timeout = Number(full.dataset.timeout);
        if (!(timeout > 0)) return;
        LP.launch("profile", { params: Object.assign({}, params, { profmode: "full_no_pm", proftimeout: timeout }),
                               afterRun: "stay", trigger: "the full profile again" });
        return;
      }
      const metrics = String(count.dataset.metrics || "").split(",").filter((m) => METRIC_NAME.test(m));
      if (!metrics.length) return;
      // the exec column, where instruction counts land, is switched on once they have come back
      Promise.resolve(LP.launch("profile", {
        params: Object.assign({}, params, { profmode: "metrics", profmetrics: metrics }),
        afterRun: "stay", trigger: count.textContent || "NCU counts" })).then((out) => {
        // runProfile's {payload, line}; a press that builds first answers null at once, and its counts leave the
        // column as it was
        const ok = !!(out && out.payload && out.payload.ok === true);
        if (ok && metrics.includes("inst_executed") && window.SassCols && SassCols.setOn) SassCols.setOn("exec", true);
      }, () => {});
      return;
    }
    const b = at && at.closest(".ncu-src-row[data-addr]");
    if (!b) return;
    ev.preventDefault();
    const card = b.closest(".ncu-src");
    showAddr(Number(b.dataset.addr), b, (card && card.dataset.sha) || "");
  });

  register();
  window.NcuSource = Object.assign({}, PURE, {
    adopt, showAddr, pending, seed, wanted,
    // test and debug hooks
    _otherBuild: otherBuild,
    _state: () => ({ shown: SHOWN ? { status: SHOWN.status, run_id: SHOWN.page && SHOWN.page.run_id } : null,
                     entries: STATE.size }),
    _reset: () => { STATE.clear(); SHOWN = null; },
  });
})();
