"use strict";
// The compiler tab's CompileIQ card (studio/kernelbox/docs/COMPILEIQ.md, serve/compileiq_ops.py): picks a KernelBox
// server offering it, freezes a campaign from the selected version and the saved launch plan, follows it, and applies a
// validated winner as a new version. Built once into #ciqPanel and only hydrated; one poll timer, bounded history, and a
// generation counter so a late reply for another kernel or server never lands. Leaving a kernel detaches without
// cancelling. The outside entry points (the source drawer's Compiler…, the launch chip) carry a dot coloured by
// documentElement.dataset.ciq.
(function () {
  const panel = document.getElementById("ciqPanel");
  if (!panel || !window.Panes) return;
  const esc = Panes.esc || ((s) => escHtml(s == null ? "" : s));
  const $ = (id) => document.getElementById(id);
  const MAX_ROWS = 100, MAX_TRIALS = 512, POLL_MS = 1500, MISSES_MAX = 8;
  const TERMINAL = new Set(["completed", "failed", "cancelled", "timed_out", "interrupted"]);
  const SERVER_KEY = "ks:ciq:server";

  let LIVE = null;            // null: not probed; the serve answered /api/status
  let SERVERS = null;         // /api/compileiq_servers rows, null until probed
  let probeStartedAt = performance.now();
  let PROBING = false, PROBE_ERR = null;
  // Keyed by boundary name; "" is the unnamed single-boundary server, null means none chosen.
  let server = null;          // the chosen CompileIQ server's key
  let subject = null;         // {name, kernel, version} of the kernel on screen
  let generation = 0;         // bumps on every subject/server change
  let campaign = null, campaignServer = null, result = null, trials = [];
  let timer = null, busy = false, polling = null, recent = [], misses = 0;
  // The latest server probe and list read win: a serve gone drops a probe, and an older list read (from before a
  // campaign existed) can land after a newer one.
  const PROBES = Panes.latest(), LISTS = Panes.latest();

  const fmt = (n, d = 2) => Number.isFinite(n) ? n.toFixed(d) : "—";
  // Never markup.
  const asInt = (v) => (typeof v === "number" && Number.isFinite(v)) ? Math.trunc(v) : null;
  const intText = (v) => { const n = asInt(v); return n == null ? "—" : String(n); };
  // The server runs one campaign per credential and queues the next.
  const place = (r) => r && r.status === "queued" && asInt(r.queue_position)
    ? `${asInt(r.queue_position)} of ${intText(r.queue_length)} in line` : "";
  const ci99 = (v) => (v && Array.isArray(v.speedup_ci99)) ? v.speedup_ci99 : [];
  const version = (v) => v ? "version " + String(v).slice(0, 14) + /* not a wait: an abbreviated value or static text. */ "…" : "the current build";
  const keyOf = (s) => (s && s.name) || "";
  const label = (k) => k || "this serve's KernelBox server";

  // ----------------------------------------------------------- the chrome
  panel.innerHTML = `
    <header class="cp-head">
      <h3 id="ciqTitle" title="Tunes ptxas by GPU timing; a candidate needs identical output and a 99% A/B win." data-tip="help">CompileIQ</h3>
      <span class="ciq-by" title="NVIDIA CompileIQ, run on a KernelBox server" data-tip="help">NVIDIA</span>
      <span class="ciq-state" id="ciqAvailability" data-state="checking" role="status">not checked yet</span>
    </header>
    <div class="ciq-actions">
      <button type="button" id="ciqStart" class="cp-primary" disabled>Start tuning</button>
      <button type="button" id="ciqCancel" hidden>Stop</button>
      <button type="button" id="ciqExport" disabled title="Download the campaign request" data-tip="help">Export request</button>
      <select id="ciqCampaigns" data-not-setting="opens a past campaign" aria-label="Recent CompileIQ campaigns for this kernel"><option value="">Recent campaigns</option></select>
    </div>
    <div class="ciq-where">
      <label class="cp-field"><span>Server</span><select id="ciqServer" data-setting="compiler.compileiqServer"
        aria-label="KernelBox server that runs CompileIQ"><option value="">servers pending</option></select></label>
      <button type="button" id="ciqRefresh" title="Ask every server again" data-tip="help">Re-check</button>
      <span class="ciq-note" id="ciqServerNote"></span>
    </div>
    <div class="ciq-callout" id="ciqNone" hidden></div>
    <div class="ciq-subject" id="ciqSubject"></div>
    <div class="ciq-setup" id="ciqSetup">
      <div class="ciq-controls" data-not-setting="a CompileIQ campaign's request">
        <label class="cp-field" title="The most candidates the search evaluates" data-tip="help"><span>Candidates</span><input id="ciqTrials" type="number" min="1" max="512" value="32"></label>
        <label class="cp-field" title="Wall-clock budget, validation included" data-tip="help"><span>Minutes</span><input id="ciqMinutes" type="number" min="1" max="120" value="15"></label>
        <label class="cp-field" title="Fresh original-vs-winner rounds that validate the best candidate" data-tip="help"><span>A/B rounds</span><input id="ciqRounds" type="number" min="4" max="30" value="6"></label>
        <label class="cp-field" title="The 99% lower bound of the speedup must beat this" data-tip="help"><span>Min gain %</span><input id="ciqGain" type="number" min="0" max="100" step="0.5" value="1"></label>
      </div>
      <details class="ciq-more" id="ciqMore">
        <summary>Search & bandwidth</summary>
        <div class="ciq-controls" data-not-setting="a CompileIQ campaign's request">
          <label class="cp-field"><span>Population</span><input id="ciqPool" type="number" min="6" max="64" value="8"></label>
          <label class="cp-field"><span>Mutation rate</span><input id="ciqMutation" type="number" min="0.001" max="0.999" step="0.05" value="0.25"></label>
          <label class="cp-field" title="Share of first candidates drawn from the full catalog ranges, not its suggested seeds" data-tip="help"><span>Exploration %</span><input id="ciqExplore" type="number" min="0" max="100" value="10"></label>
          <label class="cp-field"><span>Catalog tag</span><input id="ciqTag" type="text" placeholder="latest" spellcheck="false"></label>
          <label class="cp-field"><span>Bytes / launch</span><input id="ciqBytes" type="number" min="1" placeholder="optional"></label>
          <label class="cp-field"><span>Peak GB/s</span><input id="ciqPeak" type="number" min="1" placeholder="optional"></label>
          <label class="cp-field ciq-wide"><span>Traffic basis</span><input id="ciqBasis" type="text" placeholder="which data does this kernel really move?"></label>
        </div>
        <div class="cp-hint">Uses the saved plan and L2 policy; checks every writable buffer byte for byte. Supplied bandwidth is an estimate.</div>
      </details>
    </div>
    <div class="ciq-status" id="ciqStatus" role="status" aria-live="polite"></div>
    <details class="ciq-more" id="ciqError" hidden><summary>Error details</summary><pre id="ciqErrorText"></pre></details>
    <div class="ciq-run" id="ciqRun" hidden>
      <div class="ciq-bar" id="ciqProgress" role="progressbar" aria-valuemin="0" aria-valuemax="1" aria-valuenow="0" aria-label="Candidates evaluated"><i></i></div>
      <div class="ciq-summary" id="ciqSummary"></div>
      <svg class="ciq-chart" id="ciqChart" role="img" aria-label="Measured candidate speedups" hidden></svg>
      <div class="ciq-winner" id="ciqWinner" hidden>
        <span id="ciqWinnerText"></span>
        <button type="button" id="ciqApply" class="cp-primary">Open tuned version</button>
        <button type="button" id="ciqDownloadAcf" title="Download the validated compiler controls" data-tip="help">Controls .acf</button>
      </div>
      <div class="ciq-actions" id="ciqAfter" hidden>
        <button type="button" id="ciqValidate" hidden title="Fresh A/B rounds for the best completed candidate, as a new campaign" data-tip="help">Validate best candidate</button>
        <button type="button" id="ciqDownloadEvidence">Evidence</button>
        <button type="button" id="ciqDownloadRequest">Request</button>
      </div>
      <details class="ciq-history" id="ciqHistory" hidden>
        <summary id="ciqHistoryTitle">Candidates</summary>
        <div class="ciq-table-wrap"><table class="ciq-table">
          <thead><tr><th>#</th><th>Result</th><th>Latency</th><th>Speedup</th><th>Evidence</th></tr></thead>
          <tbody id="ciqRows"></tbody></table></div>
      </details>
    </div>`;

  // The last action's words outrank the campaign's line until it moves on or the subject changes.
  let note = null;            // {html, tone, from}
  function setStatus(html, tone, from) {
    note = html ? { html, tone: tone || null, from: from || "action" } : null;
    renderStatus();
  }
  function renderStatus() {
    const el = $("ciqStatus");
    const line = note || campaignLine();
    KElapsed.show(el, line ? line.html : "", busy || active());
    el.classList.toggle("ciq-bad", !!line && line.tone === "bad");
    el.classList.toggle("ciq-good", !!line && line.tone === "good");

  }
  function stateDot(state) {
    try { document.documentElement.dataset.ciq = state; } catch (e) { /* ok */ }
  }
  function remember(name) {
    try { if (name) localStorage.setItem(SERVER_KEY, name); } catch (e) { /* private window */ }
  }
  function remembered() {
    try { return localStorage.getItem(SERVER_KEY); } catch (e) { return null; }
  }
  async function post(op, body, boundary, signal) {
    const payload = Object.assign({}, body || {});
    if (boundary) payload.boundary = boundary;
    const r = await Panes.op("compileiq_" + op, payload, { signal });
    if (r.stage === "unreachable" || r.stage === "malformed")
      throw new Error(r.error + "; reload to reconnect to the campaign");
    if (r.ok === false && !r.terminal)
      throw Object.assign(new Error(r.error || r.reason || "refused"), { hint: r.hint || null });
    return r;
  }
  function save(filename, data, type) {
    const url = URL.createObjectURL(new Blob([data], { type: type || "application/json" }));
    const a = document.createElement("a");
    a.href = url; a.download = filename; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function num(id, what) {
    const v = Number($(id).value);
    if (!Number.isFinite(v)) throw new Error(what + " must be a number");
    return v;
  }
  const active = () => !!(campaign && result && !TERMINAL.has(result.status));
  const row = (k) => k == null ? null : (SERVERS || []).find((s) => keyOf(s) === k) || null;
  const ready = () => !!(row(server) && row(server).available);

  // ------------------------------------------------------ which servers
  async function probe(fresh) {
    // a visitor's preview asks no KernelBox server (docs/VISITOR_PREVIEW.md): the card stays "not checked yet"
    if (!LIVE || PROBING || (Panes.preview && Panes.preview())) return;
    const ask = PROBES.begin();
    probeStartedAt = performance.now(); PROBING = true; PROBE_ERR = null; paint();
    try {
      const r = await post("servers", fresh ? { fresh: true } : {}, null, ask.signal);
      if (!ask.live()) return;
      SERVERS = Array.isArray(r.servers) ? r.servers : [];
      const want = remembered();
      const ok = (k) => k != null && SERVERS.some((s) => keyOf(s) === k && s.available);
      const first = SERVERS.find((s) => s.available);
      server = ok(server) ? server : ok(want) ? want : ok(r.suggested) ? r.suggested
        : first ? keyOf(first) : null;
    } catch (e) {
      if (!ask.live()) return;
      PROBE_ERR = e.message;
    } finally {
      if (ask.live()) PROBING = false;
    }
    paint();
    loadRecent();
  }

  function paintServers() {
    const sel = $("ciqServer");
    const note = $("ciqServerNote");
    const none = $("ciqNone");
    const pill = $("ciqAvailability");
    const rows = SERVERS || [];
    const avail = rows.filter((s) => s.available);
    if (SERVERS) {
      const opt = (s) => {
        const tail = s.available ? "ready" : s.offered === false ? "not offered"
          : s.offered ? "unavailable" : "unreachable";
        return `<option value="${esc(keyOf(s))}"${s.available ? "" : " disabled"}>` +
          `${esc(s.name || "default")} — ${tail}</option>`;
      };
      // With none ready the list shows its first server and that server's state, not a placeholder that says
      // "none" beside the pill that already said it.
      const html = (rows.length ? "" : '<option value="__none">no server</option>') +
        rows.map(opt).join("");
      if (sel.dataset.html !== html) { sel.innerHTML = html; sel.dataset.html = html; }
      sel.value = server != null ? server : !avail.length && rows.length ? keyOf(rows[0]) : "__none";
    }
    sel.disabled = !SERVERS || !avail.length || busy || active();
    // a probe that adopted the remembered or suggested server reaches the agent's table (the row is defined below)
    if (window.KSettings && KSettings.paneChanged) KSettings.paneChanged("compiler.compileiqServer");
    const r = row(server);
    // the wait shows once, in the pill
    note.innerHTML = PROBE_ERR ? esc(PROBE_ERR)
      : !SERVERS ? ""
      : r && r.available ? `CompileIQ ${esc(r.version || "")}` +
        (r.label && r.label !== r.name ? ` · ${esc(r.label)}` : "")
      : "";
    // The callout shows only when a server answered, and says why each one that answered cannot run CompileIQ, in
    // its own words. A server that did not answer is named on hover only, in the server list's word for it: the
    // callout cannot help it, and its raw error names the MCP URL and the client library. A server's hint is for its
    // operator (env vars, kbox_help), so the page never shows it, on hover either.
    const said = (s) => `${s.name || "default"}: ${s.reason || s.error || "unavailable"}`;
    const reached = rows.filter((s) => s.offered != null);
    none.hidden = !SERVERS || !!avail.length || !reached.length;
    if (SERVERS && !avail.length) {
      none.innerHTML = `<p class="ciq-note">${reached.map((s) => esc(said(s))).join("<br>")}</p>`;
      none.title = rows.filter((s) => s.offered == null).map((s) => `${s.name || "default"}: unreachable`).join("\n");
    }
    // the pill: one state, a few words
    let state, text;
    if (LIVE === false) { state = "none"; text = "needs the live server"; }
    else if (active()) {
      state = "running";
      const done = result.mode === "validation"
        ? asInt((result.validation_progress || {}).completed) || 0
        : (asInt(result.trial_count) ?? trials.length);
      const total = asInt(result.mode === "validation" ? (result.budget || {}).holdout_rounds
        : (result.budget || {}).trials);
      text = (place(result) ? `queued · ${place(result)}` : `running · ${done}/${total || "?"}`)
        + (campaignServer ? ` · ${campaignServer}` : "");
    } else if (PROBING && !SERVERS) { state = "checking"; text = "checking servers…"; }
    else if (PROBE_ERR) { state = "error"; text = "server check failed"; }
    else if (!SERVERS) { state = "checking"; text = "not checked yet"; }
    else if (ready()) { state = "ready"; text = server ? `ready on ${server}` : "ready"; }
    else if (SERVERS.length && !SERVERS.some((s) => s.offered != null)) { state = "none"; text = "no server reachable"; }
    else if (SERVERS.some((s) => s.offered)) { state = "none"; text = "unavailable"; }
    else { state = "none"; text = "not offered here"; }
    pill.dataset.state = state;
    KElapsed.show(pill, esc(text), PROBING && !SERVERS, probeStartedAt);
    // No hover: the server list already names each server and its state, and an unreachable server's raw error
    // (its MCP URL, an env var) is no help to the person.
    pill.removeAttribute("title");
    pill.removeAttribute("data-kstip");   // tooltips.js stash
    stateDot(state);
  }

  // -------------------------------------------------------------- paint
  // Why this subject cannot be tuned here, or "": a kernel's reference twin (AppLive.twinKernel) is rebuilt with its
  // kernel's compiler settings by each build of that kernel, so a tuned version of it would not last.
  function twinWhy() {
    const k = subject && subject.name && window.AppLive && AppLive.twinKernel ? AppLive.twinKernel(subject.name) : null;
    return k ? "This is " + k + "'s reference. Each build of " + k + " rebuilds it, so tune " + k + " instead." : "";
  }
  function controls() {
    const act = active();
    const can = !!(LIVE && subject && subject.kernel);
    const twin = twinWhy();
    $("ciqStart").disabled = !can || !ready() || busy || act || !!twin;
    if (twin) $("ciqStart").title = twin; else $("ciqStart").removeAttribute("title");
    $("ciqExport").disabled = !can || busy || !ready();
    $("ciqCancel").hidden = !act;
    $("ciqCancel").disabled = busy;
    $("ciqCampaigns").disabled = busy || !ready();
    // Not disabled during the check: a press there is a no-op, and a disabled button would lose the focus to the next
    // button in the pane, where a second Enter starts that one.
    $("ciqRefresh").disabled = busy || !LIVE;
    $("ciqRefresh").setAttribute("aria-disabled", String(!!PROBING));
    const setup = $("ciqSetup");
    setup.classList.toggle("ciq-off", !ready() && !act);
    setup.querySelectorAll(".ciq-controls input").forEach((el) => { el.disabled = busy || act || !ready(); });
    const res = result;
    const mine = res && subject && res.provenance
      && res.provenance.artifact_name === subject.name
      && res.provenance.function === subject.kernel;
    $("ciqApply").disabled = busy || !res || !res.winner || !mine || !!twin;
    const foreign = !!(res && res.winner && !mine);
    $("ciqApply").title = twin || (foreign
      ? "This campaign tuned another kernel" : "Import the validated cubin as a new version");
    if (foreign || twin) delete $("ciqApply").dataset.tip; else $("ciqApply").dataset.tip = "help";
    $("ciqDownloadAcf").disabled = !res || !res.winner;
    $("ciqValidate").hidden = !res || !res.best || !TERMINAL.has(res.status) || !!res.winner;
    $("ciqValidate").disabled = busy;
  }

  function paintSubject() {
    const el = $("ciqSubject");
    if (!subject) { el.textContent = "Open a built kernel to tune it."; return; }
    if (result && result.provenance && result.provenance.version_id) {
      el.innerHTML = `<b>${esc(result.provenance.function || result.label || "")}</b> · ` +
        `${esc(version(result.provenance.version_id))} · the campaign's frozen input`;
      return;
    }
    const twin = twinWhy();
    el.innerHTML = subject.kernel
      ? `<b>${esc(subject.kernel)}</b> · ${esc(version(subject.version))} · ` +
        (twin ? esc(twin) : `runs its saved launch plan`)
      : "Select a kernel function to tune.";
  }

  function paint() {
    // a poll, probe or list reply must not close a list the reader has open (selecthold.js)
    if (window.KHold && KHold.defer(panel, "ciq", paint)) return;
    paintServers();
    paintSubject();
    controls();
    const run = $("ciqRun");
    run.hidden = !result;
    if (!result) { renderStatus(); $("ciqError").hidden = true; return; }
    const res = result;
    const recovery = res.mode === "validation";
    const count = asInt(res.trial_count) ?? trials.length;
    const done = recovery ? (asInt((res.validation_progress || {}).completed) || 0) : count;
    const total = asInt(recovery ? (res.budget || {}).holdout_rounds : (res.budget || {}).trials);
    const bar = $("ciqProgress");
    const frac = total ? Math.min(1, done / total) : 0;
    bar.querySelector("i").style.width = (TERMINAL.has(res.status) ? 100 : frac * 100) + "%";
    bar.setAttribute("aria-valuenow", String(done));
    bar.setAttribute("aria-valuemax", String(total || 1));
    bar.setAttribute("aria-label", recovery ? "Validation rounds completed" : "Candidates evaluated");

    const v = (res.validation && res.validation.cases || [])[0];
    const best = res.best;
    const baseUs = v ? v.baseline_us
      : (best && best.paired_baseline && best.paired_baseline[0] && best.paired_baseline[0].median_us)
        ?? (res.baseline && res.baseline[0] && res.baseline[0].median_us);
    const bestUs = v ? v.candidate_us : best && best.measurements && best.measurements[0]
      && best.measurements[0].median_us;
    const speed = v ? v.speedup : best && best.speedup;
    const win = !!(res.validation && res.validation.validated);
    const tile = (label, value, unit, cls) =>
      `<div class="ciq-tile${cls ? " " + cls : ""}"><span>${label}</span>` +
      `<strong>${value}${unit ? ` <small>${unit}</small>` : ""}</strong></div>`;
    // An A/B that did not clear the bar measured the best candidate, not a winner.
    let html = tile("Baseline", fmt(baseUs), "µs")
      + tile(v ? (win ? "Winner (A/B)" : "Best candidate (A/B)")
               : recovery ? "Retained candidate" : "Best so far", fmt(bestUs), "µs")
      + tile(v ? (win ? "Validated speedup" : "A/B speedup") : "Search speedup", fmt(speed, 3), "×",
             win ? "ciq-win" : (v && speed != null && speed < 1 ? "ciq-loss" : ""))
      + tile(recovery ? "A/B rounds" : "Candidates", String(done), "/ " + (total || "—"));
    if (v)
      html += `<p class="ciq-ci">99% interval <b>${fmt(ci99(v)[0], 3)}–${fmt(ci99(v)[1], 3)}×</b>` +
        ` over ${intText(v.rounds)} fresh A/B rounds` +
        ((res.validation.cases || []).length > 1 ? ` · ${res.validation.cases.length} cases` : "") +
        (res.gpu_type ? ` · ${esc(res.gpu_type)}` : "") + "</p>";
    const bw = res.validation && res.validation.bandwidth;
    if (bw)
      html += `<p class="ciq-ci">Estimated effective bandwidth ${fmt(bw.baseline_gbps, 0)} → ` +
        `${fmt(bw.candidate_gbps, 0)} GB/s (${fmt(bw.candidate_pct_peak, 1)}% of the peak you gave). ` +
        `${esc(bw.basis)}</p>`;
    $("ciqSummary").innerHTML = html;

    renderStatus();
    $("ciqError").hidden = !res.error;
    $("ciqErrorText").textContent = res.error || "";
    const term = TERMINAL.has(res.status);
    $("ciqWinner").hidden = !(term && res.winner);
    if (term && res.winner && v)
      $("ciqWinnerText").innerHTML = `<b>${fmt(v.speedup, 3)}×</b> faster, output identical` +
        ` · 99% interval ${fmt(ci99(v)[0], 3)}–${fmt(ci99(v)[1], 3)}×`;
    $("ciqAfter").hidden = !term;
    $("ciqHistory").hidden = !trials.length;
    const shown = trials.slice(-MAX_ROWS).reverse();
    $("ciqHistoryTitle").textContent = `Candidates · ${trials.length} evaluated` +
      (trials.length > MAX_ROWS ? ` · the latest ${MAX_ROWS} shown` : "");
    $("ciqRows").innerHTML = shown.map((t) => {
      const ok = t.status === "valid";
      const us = t.measurements && t.measurements[0] && t.measurements[0].median_us;
      return `<tr><td>${esc(t.index)}</td>` +
        `<td class="${ok ? "ciq-ok" : "ciq-no"}">${ok ? "identical" : "rejected"}</td>` +
        `<td>${ok ? fmt(us) + " µs" : "—"}</td><td>${ok ? fmt(t.speedup, 3) + "×" : "—"}</td>` +
        `<td><details><summary>${ok ? "ptxas log" : "why"}</summary>` +
        `<pre>${esc(String(t.reason || t.compiler_log || "").slice(0, 4000))}</pre></details></td></tr>`;
    }).join("");
    chart();
  }

  // the campaign's own status line: {html, tone}, or null with no campaign
  function campaignLine() {
    const res = result;
    if (!res) return null;
    const count = asInt(res.trial_count) ?? trials.length;
    const win = !!(res.validation && res.validation.validated);
    const vp = res.validation_progress || {};
    const messages = {
      queued: "Queued on the KernelBox server" + (place(res) ? ` · ${place(res)}` : "") +
        ": it starts by itself when the campaign ahead of it ends.",
      starting: "Starting on the KernelBox server…",
      baseline: "Timing the original and checking the untuned PTX compile…",
      searching: `Evaluating candidate ${asInt(res.current_trial) || count + 1}` +
        (res.phase ? ` · ${esc(res.phase)}` : ""),
      validating: `Fresh A/B validation · ${asInt(vp.completed) || 0}/` +
        `${intText(asInt(vp.total) ?? (res.budget || {}).holdout_rounds)} rounds`,
      completed: win ? "Validated improvement." : res.outcome === "no_valid_candidate"
        ? "Search complete: no candidate produced identical output."
        : "Search complete: nothing beat the original reliably enough.",
      cancelled: count ? "Stopped. The evaluated candidates are kept." : "Stopped before any candidate ran.",
      timed_out: "Time budget reached; no unvalidated winner is offered.",
      interrupted: count
        ? "The KernelBox server restarted. The finished candidates are kept: validate the best one, or start again."
        : "The KernelBox server restarted before the campaign ran. Start it again.",
      failed: "The campaign failed.",
    };
    const bad = res.status === "failed" || res.status === "interrupted";
    return { html: (messages[res.status] || esc(res.status || "")) +
               (res.error ? " See the error details." : ""),
             tone: bad ? "bad" : win ? "good" : null };
  }

  // One dot per measured candidate, a red tick per rejected one, the running best as a step line, the original at 1.00×.
  function chart() {
    const svg = $("ciqChart");
    const valid = trials.filter((t) => t.status === "valid" && Number.isFinite(t.speedup));
    const rejected = trials.filter((t) => t.status !== "valid");
    // An SVG element has no hidden property.
    const none = !valid.length && !rejected.length;
    svg.toggleAttribute("hidden", none);
    if (none) { svg.innerHTML = ""; return; }
    const W = Math.max(320, Math.round(svg.clientWidth || 680)), H = 120;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const n = Math.max(2, asInt(result && result.budget && result.budget.trials) || trials.length);
    const lo = Math.min(0.95, ...valid.map((t) => t.speedup));
    const hi = Math.max(1.05, ...valid.map((t) => t.speedup));
    // the plot ends 26 px above the bottom: rejected ticks sit just under the
    // axis, and the candidate labels below them with room to grow with the scale
    const L = 44, R = W - 8, T = 8, B = H - 26;
    const x = (i) => L + (i - 1) * (R - L) / Math.max(1, n - 1);
    const y = (s) => B - (B - T) * (s - lo) / (hi - lo);
    let best = 0, steps = [];
    for (const t of valid.slice().sort((a, b) => a.index - b.index)) {
      if (t.speedup > best) { best = t.speedup; steps.push([x(t.index), y(best)]); }
    }
    const path = steps.length
      ? "M" + steps.map(([px, py], i) => (i ? `H${px.toFixed(1)}V${py.toFixed(1)}` : `${px.toFixed(1)},${py.toFixed(1)}`)).join("")
        + `H${R}` : "";
    svg.innerHTML =
      `<line class="ciq-axis" x1="${L}" y1="${B}" x2="${R}" y2="${B}"/>` +
      `<line class="ciq-one" x1="${L}" y1="${y(1).toFixed(1)}" x2="${R}" y2="${y(1).toFixed(1)}"/>` +
      `<text x="2" y="${(y(1) + 3).toFixed(1)}">1.00×</text>` +
      `<text x="2" y="${T + 7}">${fmt(hi, 2)}×</text>` +
      `<text x="2" y="${B}">${fmt(lo, 2)}×</text>` +
      (path ? `<path class="ciq-best" d="${path}"/>` : "") +
      // Attributes, not SVG <title>s: the tooltip layer reads attributes.
      rejected.map((t) => `<line class="ciq-rej" x1="${x(t.index).toFixed(1)}" y1="${B + 2}" ` +
        `x2="${x(t.index).toFixed(1)}" y2="${B + 7}" title="candidate ${esc(t.index)}: rejected"/>`).join("") +
      valid.map((t) => `<circle class="${t.speedup > 1 ? "ciq-up" : "ciq-down"}" cx="${x(t.index).toFixed(1)}" ` +
        `cy="${y(t.speedup).toFixed(1)}" r="3.2" title="candidate ${esc(t.index)}: ` +
        `${fmt(t.speedup, 3)}× the original"/>`).join("") +
      `<text x="${L}" y="${H - 4}">candidate 1</text>` +
      `<text x="${R}" y="${H - 4}" text-anchor="end">${n}</text>`;
  }

  // ------------------------------------------------------------ campaigns
  // The list's options; held while a list in the card is open, the newest reply wins.
  function fillRecent(html) {
    if (window.KHold && KHold.defer(panel, "ciq:list", () => fillRecent(html))) return;
    const sel = $("ciqCampaigns");
    sel.innerHTML = html;
    if (campaign) sel.value = campaign;
  }
  const NO_RECENT = '<option value="">Recent campaigns</option>';
  async function loadRecent() {
    const gen = generation, dest = server, ask = LISTS.begin();
    if (!LIVE || !ready() || !subject) { recent = []; fillRecent(NO_RECENT); return; }
    try {
      const r = await post("list", {}, dest, ask.signal);
      if (gen !== generation || dest !== server || !ask.live()) return;
      recent = (r.campaigns || []).filter((c) => c.provenance
        && c.provenance.artifact_name === subject.name
        && c.provenance.function === subject.kernel).slice(0, 50);
      const when = (c) => c.created_at ? new Date(c.created_at * 1000).toLocaleString(undefined,
        { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
      // a few words per campaign: when, and how it ended (or that it runs)
      const how = (c) => c.status === "completed"
        ? ({ validated_improvement: "winner", no_validated_improvement: "no winner",
             no_valid_candidate: "nothing valid" }[c.outcome] || "completed")
        : TERMINAL.has(c.status) ? String(c.status || "").replace(/_/g, " ")
        : c.status === "queued" ? "queued" : "running";
      fillRecent(`<option value="">Recent campaigns (${recent.length})</option>` +
        recent.map((c) => `<option value="${esc(c.campaign_id)}" title="${esc(c.campaign_id)}">` +
          `${esc(when(c))} · ${esc(how(c))}</option>`).join(""));
      // coming back to a kernel whose campaign still runs: follow it again
      const running = recent.find((c) => !TERMINAL.has(c.status));
      if (running && !campaign) attach(running.campaign_id, dest, "Reattached to the running campaign.");
    } catch (e) {
      if (gen === generation && ask.live()) { recent = []; fillRecent(NO_RECENT); }
    }
  }

  // A started campaign belongs to its kernel, not the navigation generation: a user who left and came back is on that
  // kernel again. Elsewhere the reply is left alone; the recent list shows it when its kernel opens.
  function adopt(gen, r, dest, owner, message) {
    if (gen !== generation) {
      const back = !campaign && server === dest && subject && owner
        && subject.name === owner.name && subject.kernel === owner.kernel;
      if (!back) return;
      gen = generation;
    }
    campaign = r.campaign_id; campaignServer = dest; result = r; trials = []; misses = 0;
    // a queued campaign's own line gives its place as it moves up the queue
    if (message) setStatus(message); else if (place(r)) setStatus(null);
    paint(); loadRecent(); poll(gen);
  }

  function attach(id, dest, message) {
    clearTimeout(timer);
    generation++;
    campaign = id; campaignServer = dest; result = null; trials = []; misses = 0;
    if (message) setStatus(message);
    poll(generation);
  }

  async function poll(gen) {
    clearTimeout(timer);
    if (!campaign || gen !== generation) return;
    const id = campaign, dest = campaignServer;
    // One request in flight per (generation, campaign): Start and Validate replace the campaign without a new generation.
    const key = gen + ":" + id;
    if (polling === key) return;
    polling = key;
    try {
      const r = await post("status", { campaign_id: id, after: trials.length }, dest);
      if (gen !== generation || id !== campaign) return;
      trials = trials.concat(r.trials || []).slice(0, MAX_TRIALS);
      if (note && (note.from === "poll" || !result || result.status !== r.status)) note = null;
      result = r; paint();
      if (r.terminal) {
        // a finished campaign's result that cannot be read counts as a failed ask too, so only a result that
        // arrived, or a status of a campaign still under way, starts the count of failed asks again
        const full = await post("result", { campaign_id: id }, dest);
        if (gen !== generation || id !== campaign) return;
        misses = 0;
        result = full; trials = (full.trials || []).slice(0, MAX_TRIALS);
        paint(); loadRecent();
        return;
      }
      misses = 0;
    } catch (e) {
      // Start/Validate may have replaced the campaign while the request was out.
      if (gen === generation && id === campaign) {
        misses++;
        const end = misses >= MISSES_MAX ? ` (no longer asked) <button type="button" id="ciqFollowAgain">` +
          "Follow again</button>" : "";
        setStatus(esc(e.message) + end, "bad", "poll");
      }
    } finally {
      if (polling === key) polling = null;
    }
    // A server that stops answering is asked less often (to 30 s), and not at all after MISSES_MAX failed asks in a
    // row, about 2 minutes: each ask is a write, which a people front counts as the person's action, so a campaign
    // the serve no longer knows would keep an open tab's person's serve from its idle stop for good.
    if (gen === generation && id === campaign && misses < MISSES_MAX)
      timer = setTimeout(() => poll(gen), Math.min(30000, POLL_MS * 2 ** Math.min(misses, 5)));
  }

  function settings() {
    if (!subject || !subject.kernel) throw new Error("Open a built kernel first");
    const body = {
      name: subject.name, function: subject.kernel,
      budget: { trials: num("ciqTrials", "Candidates"), seconds: num("ciqMinutes", "Minutes") * 60,
                holdout_rounds: num("ciqRounds", "A/B rounds"),
                min_speedup: 1 + num("ciqGain", "Min gain") / 100 },
      search_space: { pool_size: num("ciqPool", "Population"),
                      mutate_rate: num("ciqMutation", "Mutation rate"),
                      init_with_true_random_threshold: 1 - num("ciqExplore", "Exploration") / 100 },
    };
    if (subject.version) body.version_id = subject.version;
    const tag = $("ciqTag").value.trim();
    if (tag) body.search_space.tag = tag;
    const bytes = $("ciqBytes").value, peak = $("ciqPeak").value, basis = $("ciqBasis").value.trim();
    if (bytes || peak || basis)
      body.bandwidth = { bytes_per_launch: Number(bytes), peak_gbps: Number(peak), basis: basis };
    return body;
  }

  async function action(fn) {
    const gen = generation;
    busy = true; note = null; paint();
    try { await fn(gen); }
    catch (e) {
      if (gen === generation)
        setStatus(esc(e.message) + (e.hint ? ` <span class="ciq-note">${esc(e.hint)}</span>` : ""), "bad");
    } finally {
      if (gen === generation) { busy = false; paint(); }
    }
  }

  panel.addEventListener("click", (ev) => {
    const btn = ev.target.closest && ev.target.closest("button");
    if (!btn || btn.disabled) return;
    const id = btn.id;
    if (id === "ciqRefresh") { probe(true); return; }
    // the campaign the card stopped asking about (poll): the list already shows it, so picking it there does nothing
    if (id === "ciqFollowAgain" && campaign) {
      attach(campaign, campaignServer, "Asking about the campaign again…");
      return;
    }
    if (id === "ciqStart") action(async (gen) => {
      const body = settings(), dest = server, owner = subject;
      setStatus("Freezing the launch and submitting the campaign…");
      const r = await post("start", body, dest);
      adopt(gen, r, dest, owner, place(r) ? null : `Started ${esc(r.campaign_id)} on ` +
        `${esc(label(dest))}` + (r.gpu_type ? ` · ${esc(r.gpu_type)}` : ""));
    });
    if (id === "ciqCancel") action(async (gen) => {
      setStatus("Stopping: the server drains the compiler and the GPU work in flight…");
      await post("cancel", { campaign_id: campaign }, campaignServer);
      if (gen === generation) await poll(gen);
    });
    if (id === "ciqValidate") action(async (gen) => {
      setStatus("Starting fresh A/B validation of the best candidate…");
      const dest = campaignServer, owner = subject;
      const r = await post("validate", { campaign_id: campaign, budget: {
        seconds: 600, holdout_rounds: num("ciqRounds", "A/B rounds"),
        min_speedup: 1 + num("ciqGain", "Min gain") / 100 } }, dest);
      adopt(gen, r, dest, owner, null);
    });
    if (id === "ciqExport") action(async (gen) => {
      const r = await post("prepare", settings(), server);
      if (gen !== generation) return;
      const file = `${subject.kernel}-compileiq.json`;
      save(file, JSON.stringify(r.request, null, 2));
      // A shell campaign is followed there, never in this card.
      setStatus("Request downloaded. Start a campaign with Start above.");
    });
    if (id === "ciqDownloadRequest" && result) action(async (gen) => {
      const full = await post("result", { campaign_id: campaign, include_request: true }, campaignServer);
      if (gen !== generation) return;
      if (!full.request) throw new Error("this KernelBox server does not export stored requests");
      save(`${campaign}-request.json`, JSON.stringify(full.request, null, 2));
    });
    if (id === "ciqDownloadEvidence" && result)
      save(`${campaign}-evidence.json`, JSON.stringify(Object.assign({}, result, { winner: undefined }), null, 2));
    if (id === "ciqDownloadAcf" && result && result.winner)
      save(`${campaign}.acf`, Uint8Array.from(atob(result.winner.acf_b64), (c) => c.charCodeAt(0)),
           "application/octet-stream");
    if (id === "ciqApply") action(async (gen) => {
      setStatus("Importing the validated cubin as a new version…");
      const r = await post("apply", { campaign_id: campaign, name: subject.name,
                                      function: subject.kernel }, campaignServer);
      if (gen !== generation) return;
      if (window.SassEdit && SassEdit.historyChanged) SassEdit.historyChanged(r);
      setStatus(`Opened the tuned ${esc(version(r.version_id))} (patch p${esc(r.patch_id)}). ` +
        "Its controls and evidence are kept with it.", "good");
      if (window.KSubject && r.version_id) {
        const cur = KSubject.current();
        KSubject.navigate(Object.assign({}, cur, { version: r.version_id }));
      }
    });
  });

  // The server select's own change: the pick is remembered, and the card leaves the old server's campaign.
  function pickServer(v) {
    if (v === "__none" || v === server) return;
    server = v; remember(server);
    generation++; clearTimeout(timer);
    campaign = null; campaignServer = null; result = null; trials = [];
    setStatus(""); paint(); loadRecent();
    if (window.KSettings && KSettings.paneChanged) KSettings.paneChanged(SERVER_ROW);
  }
  // The server pick as a KSettings pane row (docs/SETTINGS.md "Adding a setting"): its own key stays its storage, and
  // a set takes the select's path, refused while the select is greyed. "" is the unnamed single-boundary server.
  const SERVER_ROW = "compiler.compileiqServer";
  if (window.KSettings && KSettings.define)
    KSettings.define({ id: SERVER_ROW, cat: "compiler", label: "CompileIQ server", type: "select", default: "",
      agent: false, agentWhy: "which server spends on the person's campaigns: the person's choice",
      page: "index", options: () => (SERVERS || []).filter((s) => s.available)
        .map((s) => ({ v: keyOf(s), l: s.name || "default" })),
      help: "The KernelBox server that runs CompileIQ campaigns",
      pane: {
        get: () => (server == null ? "" : server),
        set: (v) => {
          if (!SERVERS) return "the KernelBox servers have not answered yet";
          if (busy || active()) return "a CompileIQ campaign is running";
          const r = row(v);
          if (!r || !r.available) {
            const ok = SERVERS.filter((s) => s.available).map((s) => JSON.stringify(keyOf(s)));
            return ok.length ? "one of " + ok.join(", ") : "no KernelBox server here has CompileIQ ready";
          }
          pickServer(v);
          return undefined;
        } } });

  panel.addEventListener("change", (ev) => {
    const t = ev.target;
    if (t.id === "ciqServer") pickServer(t.value);
    if (t.id === "ciqCampaigns" && t.value) attach(t.value, server);
  });

  // ------------------------------------------------------------ subject
  function currentSubject() {
    const s = window.KSubject && KSubject.current ? KSubject.current() : null;
    if (!s || !s.file) return null;
    return { name: String(s.file).replace(/\.json$/, ""), kernel: s.kernel || s.func || null,
             version: s.version || null };
  }
  function follow() {
    const next = currentSubject();
    const same = (a, b) => (a && b) ? a.name === b.name && a.kernel === b.kernel && a.version === b.version : a === b;
    if (same(subject, next)) return;
    if (subject && next && subject.name === next.name && subject.kernel === next.kernel) {
      // Another version of the same kernel: the campaign still belongs here.
      subject = next; paint();
      return;
    }
    subject = next; generation++;
    clearTimeout(timer);
    campaign = null; campaignServer = null; result = null; trials = []; busy = false;
    setStatus("");
    paint();
    if (LIVE && SERVERS) loadRecent();
  }
  document.addEventListener("kscope:subject", (e) => {
    if (e && e.detail && e.detail.phase === "prepare") return;
    follow();
  });
  // Never probe on page load: most pages never open the compiler tab, and a probe can wake a cold server.
  let shown = false;           // is the compiler tab on screen?
  document.addEventListener("kscope:output-tab", (e) => {
    shown = !!(e && e.detail && e.detail.tab === "compiler");
    if (shown && LIVE && !SERVERS && !PROBING) probe(false);
  });

  window.CompileIQ = {
    // the launch tab's chip lands here; the source drawer's Compiler… opens the tab (compilepane.js), which wakes the card
    open() {
      shown = true;
      if (window.CompilePane && CompilePane.open) CompilePane.open();
      else if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab("compiler");
      if (LIVE && !SERVERS && !PROBING) probe(false);
      // Only when it starts below the fold.
      requestAnimationFrame(() => {
        try {
          const top = panel.getBoundingClientRect().top;
          if (top > window.innerHeight - 80) panel.scrollIntoView({ block: "start", behavior: "smooth" });
        } catch (e) { /* old engine */ }
      });
    },
    state: () => ({ servers: SERVERS, server, campaign, status: result && result.status }),
    probe,
  };

  follow();
  paint();
  // CompileIQ times candidates on a GPU: a cpu-only server shows no card and never asks for its servers. Decided again
  // on every status read, so a serve that gains a GPU gets its card back, with a fresh first read of its servers.
  function decide(st) {
    const off = !st || !!(Panes.cpuOnly && Panes.cpuOnly(st));
    panel.hidden = off;
    panel.style.display = off ? "none" : "";
    const live = st ? !off : null;
    if (live === LIVE) return;
    LIVE = live;
    if (!LIVE) { SERVERS = null; PROBES.cancel(); PROBING = false; paint(); return; }
    follow();
    paint();
    if (shown) probe(false);
  }
  if (Panes.probeStatus) {
    Panes.probeStatus().then((st) => {
      // no status keeps the card, saying it needs the live server
      if (!st) { LIVE = false; paint(); return; }
      decide(st);
    });
    document.addEventListener("kscope:status", (e) => { if (e && e.detail) decide(e.detail); });
  }
})();
