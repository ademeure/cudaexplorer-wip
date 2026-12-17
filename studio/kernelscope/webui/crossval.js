"use strict";
// window.CrossVal: the independent-oracle confidence panel for the register pane. Three checks: registers
// (/api/crossval_rw, hermetic: sassflow's read/write model vs sass-isa's sass_rw), assembler (/api/crossval_asm,
// hermetic: re-assembling every instruction reproduces ptxas's bytes; an environment refusal is a calm can't-verify,
// never a mismatch) and values (/api/crossval, runs the GPU: the source value trace vs sass-isa's vtrace). Never eager:
// each check runs on a click, only for a live artifact. A verdict is a snapshot of one compiled artifact: a source edit
// shows it stale, a recompile or kernel switch resets it.

(function () {
  const esc = Panes.esc;

  let DATA = null, NAME = null, LIVE = false, FUNC = null;
  let val = null, rw = null, asm = null;   // last verdict payloads ({verdict, forFunc?}) | null
  // value: the function being checked, so a mid-check switch never paints the spinner on the wrong row.
  let running = { rw: false, asm: false, value: null };
  const starts = {};
  const capabilityStartedAt = performance.now();

  const status = () => Panes.statusSync();
  const caps = () => (status() && status().crossval) || {};
  // Not gated on allow_run: rw and asm are hermetic (the serve exempts them); only the value row is.
  const active = () => !!(status() && LIVE && NAME);
  const dirty = () => !!(window.LiveEdit && LiveEdit.isDirty());

  // With no status from the serve the panel never appears. Each status that lands repaints the rows: a capability
  // probe that answered since (*_checking -> its value), or a serve that answered late.
  Panes.onStatus(() => render());

  // ---------------------------------------------------------------- register
  function register() {
    // A source edit must show the badges stale, not a green OK for code that changed.
    if (window.LiveEdit) LiveEdit.onDirty(() => render());
    render();
  }

  // --------------------------------------------------------------- setKernel
  function setKernel(data, file, meta) {
    DATA = data;
    NAME = String(file || "").replace(/\.json$/, "");
    LIVE = !!(meta && meta.live) ||
           !!(window.AppLive && AppLive.isLive && AppLive.isLive(meta, file));
    // A verdict about the previous cubin must never show as if it still applies.
    val = null; rw = null; asm = null; FUNC = null;
    render();
  }

  // A SASS patch changes the verified bytes without a kernel switch or a source edit: drop every cached verdict.
  function invalidateForPatch() {
    val = null; rw = null; asm = null;
    render();
  }

  function setFunction(fn) {
    if (fn !== FUNC) val = null;      // the value check is per-function
    FUNC = fn;
    render();
  }

  // Not Panes.ensureEl: this panel sits above the register table, while ensureEl appends.
  function panelEl() {
    let el = $("xvPanel");
    if (!el) {
      const pane = $("regPane");
      if (!pane) return null;
      el = document.createElement("div");
      el.id = "xvPanel";
      const head = pane.querySelector(":scope > h2");
      if (head) head.insertAdjacentElement("afterend", el);
      else pane.insertBefore(el, pane.firstChild);
    }
    return el;
  }

  // a muted note for unavailable and never-run: no colored badge. `why`, the server's reason, goes on hover: the
  // face stays one short line (a KBOX_MCP_OFFLINE reason alone ran three lines). A status tip, not a help tip: it
  // must show with Basic help tips off.
  const note = (t, why) => why
    ? `<span class="xv-note" title="${esc(why)}">${t}</span>` : `<span class="xv-note">${t}</span>`;
  const unavailable = (why) => note("unavailable here", why);
  const badge = (cls, t) => `<span class="badge ${cls}">${t}</span>`;

  function rwSummary(v) {
    if (v.kind === "unavailable")
      return unavailable(v.detail || v.error || "The instruction checker is unavailable");
    if (v.kind === "error")
      return badge("bad", "check errored") +
        `<span class="xv-detail">${esc(v.error || "unknown error")}</span>`;
    const adv = (v.n_advisory_descriptor || 0) + (v.n_advisory_invisible || 0);
    const tail = `<span class="xv-detail">${v.n_skipped || 0} skipped` +
      (adv ? `, ${adv} advisory` : "") + ` &middot; agreement ` +
      `${(100 * (v.agreement || 0)).toFixed(2)}%</span>`;
    if (v.kind === "ok")
      return badge("ok", `&#10003; registers agree`) +
        `<span class="xv-count">${v.n_agree || 0}/${v.n_compared || 0} ` +
        `instructions match the independent oracle</span>` + tail;
    // Never collapse "could not check a whole function" into a phantom mismatch count.
    if (v.why_not_ok === "function-skipped")
      return badge("warn", `&#9888; ${v.n_functions_skipped} function(s) not checkable`) +
        `<span class="xv-detail">sassflow failed closed on ${v.n_functions_skipped} ` +
        `whole function(s) — the check is INCOMPLETE for this artifact, not refuted; ` +
        `${v.n_agree || 0}/${v.n_compared || 0} instructions elsewhere agree</span>`;
    let m = "";
    if ((v.strict_mismatches || []).length) {
      const x = v.strict_mismatches[0];
      m = `<span class="xv-detail">e.g. ${esc(x.kind)} ${esc(x.reg)} @${esc(x.addr)} ` +
        `&mdash; ${esc(x.sass || "")}</span>`;
    }
    return badge("warn", `&#9888; ${v.n_mismatch_insns || 0} instruction(s) disagree`) +
      `<span class="xv-count">${v.n_agree || 0}/${v.n_compared || 0} agree</span>` + tail + m;
  }

  function asmSummary(v) {
    // An environment or schema refusal is a calm note, never a mismatch; a byte disagreement is red.
    if (v.kind === "unavailable")
      return unavailable(v.detail || v.error ||
          "sass_isa assembler / a schema for this arch not present");
    if (v.kind === "error")
      return badge("bad", "check errored") +
        `<span class="xv-detail">${esc(v.error || "unknown error")}</span>`;
    const tail = `<span class="xv-detail">${v.n_skipped || 0} skipped ` +
      `(${v.n_skipped_declined || 0} assembler-declined [branch/label/` +
      `special-reg], ${v.n_skipped_no_encoding || 0} no-encoding` +
      (v.n_skipped_error ? `, <b>${v.n_skipped_error} assembler-ERROR — ` +
        `the oracle crashed on these rows</b>` : ``) + `) &middot; ` +
      `bit-exact ${(100 * (v.bit_exact_rate || 0)).toFixed(2)}%</span>`;
    if (v.kind === "ok")
      return badge("ok", `&#10003; assembler matches ptxas`) +
        `<span class="xv-count">${v.n_matched || 0}/${v.n_checked || 0} ` +
        `instructions re-encode to ptxas's non-control bits exactly ` +
        `(control bits excluded)</span>` + tail;
    // The only other not-ok path is "nothing comparable": amber.
    if ((v.n_mismatch || 0) > 0) {
      let m = "";
      if ((v.mismatches || []).length) {
        const x = v.mismatches[0];
        m = `<span class="xv-detail">e.g. ${esc(x.func || "")} @${esc(x.addr)} ` +
          `&mdash; ${esc(x.sass || "")}</span>`;
      }
      return badge("bad", `&#10007; ${v.n_mismatch} instruction(s) re-encode to ` +
        `different bytes than ptxas`) +
        `<span class="xv-count">${v.n_matched || 0}/${v.n_checked || 0} agree</span>` +
        tail + m;
    }
    return badge("warn", `&#9888; ran, nothing independently checkable`) +
      `<span class="xv-count">${v.n_checked || 0} checked, ` +
      `${v.n_skipped || 0} skipped</span>` + tail;
  }

  // ==== VALSUMMARY-BEGIN ====================================================
  // Extraction markers: tests/test_crossval.py runs valWhyNotOk and valSummary
  // under node. Keep this block DOM-free apart from the helpers the test stubs.
  function valWhyNotOk(v) {
    // crossval.py _why_not_ok, derived only for a verdict persisted before the field existed: same set, same order.
    if (v.why_not_ok !== undefined && v.why_not_ok !== null) return v.why_not_ok;
    if (v.gate_ok === false) return "gate-not-ok";
    if ((v.n_mismatches || 0) > 0) return "mismatch";
    if (v.clamped) return "clamped";
    return "no-strict-points";
  }

  // the GPU the value check ran on
  function valExecHtml(v) {
    const g = (v.execution && v.execution.gpu) || null;
    if (!g) return "";
    return `<span class="xv-detail">on ${esc(ResultGpu.of(v) || "the boundary GPU")}` +
      (g.sm_arch ? ` (${esc(g.sm_arch)})` : "") + `</span>`;
  }

  function valSummary(v) {
    // a check a public serve's GPU limit stopped is a note, not an error (boundary_catalog.js gpuLimitHtml)
    if (window.Boundary && Boundary.gpuLimitCut(v)) return Boundary.gpuLimitHtml(v);
    if (v.kind === "unavailable")
      return unavailable(v.detail || v.error || "sass_isa vtrace tools / boundary not present");
    if (v.kind === "error")
      // A structured refusal: code in error, words in detail.
      return badge("bad", "check errored") +
        `<span class="xv-detail">${esc(v.detail || v.error || "unknown error")}</span>`;
    const info = [];
    if (v.n_home_refuted) info.push(`${v.n_home_refuted} home-claim refutation(s) ` +
      `(advisory — evidence against a best-effort home, not a capture disagreement)`);
    if ((v.skipped || []).length) info.push(`${v.skipped.length} point(s) skipped ` +
      `(each with a stated reason — not comparable exactly)`);
    const infoHtml = info.length
      ? `<span class="xv-detail">${info.join(" &middot; ")}</span>` : "";
    if (v.kind === "ok")
      return badge("ok", `&#10003; values agree`) +
        `<span class="xv-count">${v.n_lanes_compared || 0} lane-values across ` +
        `${v.n_points || 0} mapped points match the independent SASS vtrace ` +
        `bit-for-bit</span>` + infoHtml + valExecHtml(v);
    // The failure modes are not interchangeable and must never collapse into one badge.
    const why = valWhyNotOk(v);
    if (why === "gate-not-ok")
      // The instrumented cubin did not reproduce the output, so the capture itself is suspect: red.
      return badge("bad", `&#10007; fidelity gate FAILED`) +
        `<span class="xv-detail">the instrumented cubin did not reproduce the ` +
        `exact kernel output &mdash; the SASS-level capture is UNVERIFIED and ` +
        `no value from this run can be trusted</span>` + infoHtml;
    if (why === "mismatch") {
      const m = (v.mismatches || [])[0];
      const eg = m ? `<span class="xv-detail">e.g. part ${esc(String(m.part))} ` +
        `(${esc(m.label || "")}) @0x${(m.pc || 0).toString(16)} lane ${esc(String(m.lane))}: ` +
        `trace ${esc(m.trace_bits || "")} vs SASS ${esc(m.vtrace_bits || "")}</span>` : "";
      return badge("bad", `&#10007; ${v.n_mismatches} strict value mismatch(es)`) +
        `<span class="xv-detail">the two independent captures disagree</span>` + eg + infoHtml + valExecHtml(v);
    }
    if (why === "clamped")
      // Incomplete evidence, not "nothing comparable".
      return badge("warn", `&#9888; capture clamped &mdash; slot cap hit`) +
        `<span class="xv-count">${v.n_lanes_compared || 0} lane(s) compared ` +
        `before the cap; the comparison is incomplete, not refuted</span>` +
        infoHtml;
    return badge("warn", `&#9888; ran, nothing strictly comparable`) +
      `<span class="xv-count">${v.n_points || 0} points, ` +
      `${v.n_lanes_compared || 0} lanes</span>` + infoHtml;
  }
  // ==== VALSUMMARY-END ======================================================

  // Which cubin a verdict proved (the patch-stack top when active), plus server warnings verbatim.
  function provHtml(v) {
    if (!v) return "";
    let h = "";
    if (v.target && v.target.cubin === "patched")
      h += `<span class="xv-detail">checked the p${esc(v.target.patch_id)} ` +
        `patched cubin (stack top)</span>`;
    if (v.stale_warning)
      h += `<span class="xv-stale">&#9888; ${esc(v.stale_warning)}</span>`;
    if (v.patch_stack_note)
      h += `<span class="xv-stale">&#9888; ${esc(v.patch_stack_note)}</span>`;
    if (v.sass_wave_ref) {
      const cov = v.sass_wave_ref.coverage || {};
      h += `<span class="xv-detail" title="A lossless per-event waveform that ` +
        `version comparisons pick up automatically" data-tip="help">&#9679; direct SASS waveform saved` +
        (cov.dynamic_events != null ? ` &middot; ${cov.dynamic_events} events` : "") +
        (cov.clamped ? ` &middot; CLAMPED` : "") + `</span>`;
    }
    return h;
  }

  // ==== XVCAP-BEGIN ====
  // One check's capability from the status `crossval` block. Runnable only
  // when the serve PROVED it (`<kind>_available === true`): an absent flag is
  // not a yes. `<kind>_checking` means the serve's probe has not answered yet
  // (the assembler's runs on a thread at serve start): not known, so
  // the row says "checking" rather than "unavailable", and Panes re-reads the
  // status until it answers (kscope:status repaints this panel).
  function xvCap(c, kind) {
    const checking = !!c && c[kind + "_checking"] === true;
    return {
      available: !checking && !!c && c[kind + "_available"] === true,
      checking,
      why: (c && c[kind + "_unavailable_why"]) || "",
    };
  }
  // ==== XVCAP-END ====

  function verdictRow(kind, label, title, verdict, canRun, unavailWhy, summarize,
                      checking) {
    // a source edit: the title says "pre-edit" once for the three rows, which hold no verdict until a recompile
    const st = dirty() ? ""
      : verdict ? summarize(verdict.verdict) + provHtml(verdict.verdict)
        : (canRun ? note("not checked")
           : checking ? note(KElapsed.wait("checking whether this environment can run it…", capabilityStartedAt))
           : unavailable(unavailWhy));
    // Only the function being checked wears the spinner.
    const busy = kind === "value" ? (!!running.value && running.value === FUNC)
                                  : !!running[kind];
    const spin = busy ? ` <span class="xv-spin">${KElapsed.wait("verifying…", starts[kind])}</span>` : "";
    const dis = (!canRun || running[kind] || dirty()) ? " disabled" : "";
    return `<div class="xv-row" data-check="${kind}">` +
      `<button type="button" class="se-btn xv-btn" data-check="${kind}"` +
      ` title="${esc(title)}" data-tip="help"${dis}>${label}</button>` +
      `<span class="xv-verdict">${st}${spin}</span></div>`;
  }

  // The check whose button held the focus: a repaint replaces the button and a run disables it.
  let heldCheck = null;
  function render() {
    const el = panelEl();
    if (!el) return;
    if (!active()) { el.innerHTML = ""; el.style.display = "none"; return; }
    const at = document.activeElement;
    if (at && el.contains(at) && at.dataset.check) heldCheck = at.dataset.check;
    else if (at && at !== document.body && !(at === el && "focusRest" in el.dataset)) heldCheck = null;
    el.style.display = "";
    const c = caps();
    const capRw = xvCap(c, "rw"), capAsm = xvCap(c, "asm"), capVal = xvCap(c, "value");
    const rwRow = verdictRow("rw", "verify registers vs oracle",
      "Check the register read/write model against an independent oracle (no GPU)",
      rw, capRw.available, capRw.why, rwSummary, capRw.checking);
    const asmRow = verdictRow("asm", "verify assembler vs ptxas",
      "Re-assemble every instruction and compare with ptxas's own bytes (no GPU)",
      asm, capAsm.available, capAsm.why, asmSummary, capAsm.checking);
    const noRun = !!(status() && !Panes.allowRun());
    const valRow = verdictRow("value",
      "verify values vs oracle" + (FUNC ? ` (${esc(FUNC)})` : ""),
      "Compare the CUDA trace with an independent SASS trace; recompiles and runs on the GPU",
      val && val.forFunc === FUNC ? val : null,
      capVal.available && !!FUNC && Panes.allowRun(),
      noRun
        ? "Building is disabled on this server; this check recompiles and " +
          "runs the kernel on the GPU"
        : capVal.why,
      valSummary, capVal.checking && !noRun);
    el.innerHTML =
      `<div class="xv-title" title="On-demand checks that the ` +
      `mappings shown here are correct" data-tip="help">independent-oracle cross-check` +
      (dirty() ? ` <span class="xv-stale" title="A source edit invalidated these checks: recompile, ` +
        `then verify again">&#9888; pre-edit &mdash; recompile to verify</span>` : ``) + `</div>` +
      rwRow + asmRow + valRow;
    el.querySelectorAll(".xv-btn").forEach(b => {
      b.onclick = () => run(b.dataset.check);
    });
    const back = heldCheck && el.querySelector(`.xv-btn[data-check="${heldCheck}"]:not([disabled])`);
    if (back) { back.focus({ preventScroll: true }); heldCheck = null; }
    // A running check's button is off: the focus waits on the panel, and comes back to the button when it ends.
    else if (heldCheck && document.activeElement === document.body) window.KFocus?.rest(el);
  }

  // ------------------------------------------------------------------- run
  async function run(kind) {
    if (!active() || running[kind]) return;
    if (dirty()) return;                       // stale text: nothing to verify
    starts[kind] = performance.now();
    running[kind] = kind === "value" ? FUNC : true; render();
    const name = NAME, fn = FUNC;
    let body, url;
    if (kind === "rw") {
      url = "api/crossval_rw"; body = { name };
    } else if (kind === "asm") {
      url = "api/crossval_asm"; body = { name };
    } else {
      if (!fn) { running[kind] = false; render(); return; }
      // Also keeps the per-SASS stream as sass-trace@1 for the comparison view: no second GPU run.
      url = "api/crossval"; body = { name, kernel: fn, include_wave: true };
      // The artifact's built arch: the value trace and vtrace injection are arch-specific.
      if (DATA && DATA.arch) body.arch = DATA.arch;
    }
    const t = await Panes.httpPost(url, body, { cache: "no-store" });
    const resp = t.parsed ? t.json
      : { ok: false, verdict: { kind: "error", error: String(t.err || t.perr) } };
    running[kind] = kind === "value" ? null : false;
    // Never stamp a verdict onto a kernel it does not describe.
    if (name !== NAME) { render(); return; }
    const v = (resp && resp.verdict) ? resp.verdict
      : { kind: "error", error: (resp && resp.error) || "no verdict returned" };
    if (kind === "rw") rw = { verdict: v };
    else if (kind === "asm") asm = { verdict: v };
    else {
      if (fn !== FUNC) { render(); return; }
      val = { verdict: v, forFunc: fn };
    }
    render();
  }

  // "prepare" adopts the artifact and resets verdicts before "ready" selects the function.
  if (typeof document !== "undefined")
    document.addEventListener("kscope:subject", (e) => {
      const d = e && e.detail;
      if (!d) return;
      if (d.phase === "prepare") {
        const a = window.AppLive && AppLive.artifact && AppLive.artifact();
        if (a) setKernel(a.data, a.file, a.entry);
        return;
      }
      setFunction(d.func || null);
    });

  window.CrossVal = { register, setKernel, setFunction, invalidateForPatch,
                      // observation seam for the subject-bus deletion gate
                      subject: () => ({ name: NAME, func: FUNC }) };
})();
