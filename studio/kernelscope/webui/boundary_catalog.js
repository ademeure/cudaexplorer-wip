// Copyright (c) 2026 Aroun Demeure
"use strict";
// Pure KernelBox execution-boundary catalog, arch compatibility, and refusal-hint renderers.
// Zero DOM dependencies; usable directly in Node tests and bound by boundary.js in the browser.
(function (root) {
  const escHtml = (s) => String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  function validCatalog(c) {
    return (c && typeof c === "object" && Array.isArray(c.gpus)) ? c : null;
  }

  const boardName = (dev) => String(dev || "").trim().replace(/^NVIDIA (GeForce )?/, "");

  function newLabel(gt, labels, resultGpu) {
    const known = labels || [];
    const rg = resultGpu || (typeof window === "object" && window.ResultGpu);
    return known.length && rg && rg.label ? rg.label(gt, known) : gt;
  }

  function gpusFrom(c) {
    return (c && Array.isArray(c.gpus)) ? c.gpus : [];
  }

  function findGpuFrom(c, gt, resultGpu) {
    const list = gpusFrom(c);
    const t = newLabel(gt, list.map(g => g && g.gpu_type), resultGpu);
    return list.find(g => g.gpu_type === t) || null;
  }

  function listedGpusFrom(c, keep) {
    const all = gpusFrom(c);
    const open = all.filter(g => g.selectable !== false || g.gpu_type === keep);
    return open.some(g => g.selectable !== false) ? open : all;
  }

  function localBoardFrom(c, resultGpu) {
    return c && c.gpu_backend === "local" && !c.local_probe_error && c.default_gpu_type
      ? findGpuFrom(c, c.default_gpu_type, resultGpu) : null;
  }

  function gpuNameFrom(c, gt, resultGpu) {
    const g = gt ? findGpuFrom(c, gt, resultGpu) : null;
    const board = localBoardFrom(c, resultGpu);
    const dev = g && board && g.sm_arch === board.sm_arch
      ? String((g.facts && g.facts.device_name) || g.display_name || "").trim() : "";
    return dev ? boardName(dev) : g ? g.gpu_type : gt;
  }

  function canonArch(a) {
    if (typeof a !== "string") return null;
    const m = /^sm_?(\d{2,3})([a-z])?$/.exec(a.trim().toLowerCase());
    return m ? "sm_" + m[1] + (m[2] || "") : null;
  }

  function archAccepts(gpuArch, cubinArch) {
    const g = canonArch(gpuArch), c = canonArch(cubinArch);
    if (!g || !c) return false;
    if (g === c) return true;
    const base = (a) => a.slice(3).replace(/[a-z]$/, "");
    const suffix = (a) => (/[a-z]$/.test(a) ? a.slice(-1) : "");
    if (suffix(c)) return false;
    const gi = parseInt(base(g), 10), ci = parseInt(base(c), 10);
    return Math.floor(gi / 10) === Math.floor(ci / 10) && ci <= gi;
  }

  // Every GPU type KernelBox offers and its SM arch (pairfolder.js keeps its own copy, which node runs without this
  // file). The catalog names only the GPUs a server offers, so a GPU it lacks is named from here.
  const GPU_ARCH = {
    L4: "sm_89", A10G: "sm_86", L40S: "sm_89", "A100-40GB": "sm_80",
    H100: "sm_90a", H200: "sm_90a", "RTX-PRO-6000": "sm_120a",
    "RTX-5070": "sm_120a", "RTX-5080": "sm_120a", "RTX-5090": "sm_120a",
    B200: "sm_100a", B300: "sm_103a",
  };
  // The GPU an arch's build runs on, in words: its one GPU type, or two joined by "/", else the arch itself.
  function gpuWordForArch(arch) {
    const a = canonArch(arch);
    if (!a) return "";
    const names = Object.keys(GPU_ARCH).filter((gt) => GPU_ARCH[gt] === a);
    return names.length && names.length <= 2 ? names.join("/") : a;
  }

  function archOfGpuFrom(c, gt, resultGpu) {
    const g = findGpuFrom(c, gt, resultGpu);
    return g ? g.sm_arch : null;
  }

  function gpuForArchFrom(c, arch) {
    if (!arch) return null;
    const g = gpusFrom(c).find(x => x.selectable !== false && archAccepts(x.sm_arch, arch));
    return g ? g.gpu_type : null;
  }

  function autoGpuFrom(c, resultGpu) {
    const g = c && c.default_gpu_type ? findGpuFrom(c, c.default_gpu_type, resultGpu) : null;
    return g && g.selectable !== false ? g.gpu_type : null;
  }

  function pickedGpuFrom(c, dgt, resultGpu) {
    return dgt || autoGpuFrom(c, resultGpu);
  }

  function onlyGpuFrom(c, dgt, resultGpu) {
    const open = gpusFrom(c).filter(g => g.selectable !== false);
    const oneBoard = c && c.gpu_backend === "local" && new Set(open.map(g => g.sm_arch)).size === 1;
    if (!open.length || (open.length > 1 && !oneBoard)) return null;
    const g = findGpuFrom(c, pickedGpuFrom(c, dgt, resultGpu), resultGpu);
    return g && open.includes(g) ? g : null;
  }

  function targetLabelFrom(c, gt, resultGpu) {
    if (!gt) return "";
    const a = archOfGpuFrom(c, gt, resultGpu);
    return gt + (a ? " (" + a + ")" : "");
  }

  function gpuInfo(g) {
    if (!g) return "";
    const bits = [];
    if (g.sm_arch) bits.push(g.sm_arch);
    if (typeof g.price_per_hour_usd === "number")
      bits.push((g.estimated ? "~$" : "$") + g.price_per_hour_usd.toFixed(2) + "/h");
    return bits.join(" · ");
  }

  function notSelectableWhy(g) {
    if (g.not_here) return g.not_here;
    return (g.display_name || g.gpu_type) + " is in the catalog but not " +
      "selectable for this agent/tier on the KernelBox server";
  }

  const PREVIEW_CHIP = {
    cpuTip: "This server runs no GPU work: signed in, you build kernels and read their SASS here.",
    gpuTip: (included, gpu) => "Logged in, your runs go to the " + included + ", " + gpu + ". This preview runs " +
      "nothing: log in or register to run your kernels.",
    none: "no GPU in this preview",
    noneTip: "This preview of CUDA Explorer runs nothing on a GPU. Log in or register to run your kernels.",
  };

  function makeInviteChip(notPublicFn) {
    return {
      cpuTip: PREVIEW_CHIP.cpuTip,
      gpuTip: (included, gpu) => "Logged in, your runs go to the " + included + ", " + gpu + ". This preview runs " +
        "nothing: log in to run your kernels. " + notPublicFn(),
      none: PREVIEW_CHIP.none,
      get noneTip() {
        return "This preview of CUDA Explorer runs nothing on a GPU. Log in to run your kernels. " + notPublicFn();
      },
    };
  }

  const LINE_CHIP = {
    cpuTip: "This server runs no GPU work: once you have a seat, you build kernels and read their SASS here.",
    gpuTip: (included, gpu) => "Once you have a seat, your runs go to the " + included + ", " + gpu + ". This " +
      "example runs nothing.",
    none: "no GPU in this example",
    noneTip: "This example runs nothing on a GPU. Your kernels run once you have a seat.",
  };

  const fmtSec = (s) => (s < 10 ? s.toFixed(2) : s.toFixed(1)) + "s";
  const plainWords = (t) => (typeof t === "string" && t.trim() && !/KBOX_/.test(t) ? t.trim() : "");
  const secsText = (ms) => {
    const v = Math.round(Number(ms || 0) / 1000);
    return v >= 60 ? Math.floor(v / 60) + "m " + (v % 60) + "s" : v + " s";
  };

  function stopAskText(n, own) {
    const runs = n > 0 ? n + " " + (own ? "of your " : "") + (n === 1 ? "run" : "runs")
      : own ? "your runs on it" : "the runs on it";
    return "Stop it and cut " + runs + "?";
  }

  const AGENT_HINT = new RegExp([
    String.raw`\b[a-z]+(?:_[a-z]+)*\s\{[a-z"]`,
    String.raw`\{[a-z_]+[:,}]`,
    String.raw`\bhelp \{|\(help \w+\)`,
    String.raw`\bsame request\b`, String.raw`\bcapture_mode\b`, String.raw`\bpropose_version\b`,
  ].join("|"));

  const KT_BUDGET = ["ktime_no_budget", "ktime_ring_budget", "ktime_loop_immediate_budget", "ktime_smem_budget"];
  const KT_SHAPE = ["ktime_call_rel", "ktime_cfg_unresolved", "ktime_liveness_poisoned", "ktime_sched_verify",
    "ktime_identity_gate", "ktime_exit_block", "ktime_param_append_unsupported", "ktime_setmaxnreg_editor"];

  const PROBE_WORDS = "A probe build of the source can time it at __mark__(\"name\") calls instead. It rebuilds " +
    "the kernel with a store at each mark, so it times a slightly slower build and reports that overhead against " +
    "the original. An agent or a script starts it, not this page.";

  const PAGE_HINTS = [
    { reason: "wait_restore_hazard",
      text: "The Warp timeline cannot time these rows safely: putting the kernel's waits back after its timers " +
            "would leave a register dependency unguarded. Time other rows, or fewer of them; the error names " +
            "the rows that block." },
    { codes: KT_BUDGET, match: /^capture_mode: "probe"|__mark__ call\(s\): capture_mode: "probe"/,
      text: "The Warp timeline has no room for its timers at these rows. Time fewer of them (the sections setting, " +
            "or one shard with quick) and capture again. " + PROBE_WORDS },
    { codes: KT_BUDGET, match: /ktime \{check: true\} lists every blocker/,
      text: "The Warp timeline has no room for its timers at these rows. Time fewer of them (the sections setting, " +
            "or one shard with quick) and capture again." },
    { codes: KT_SHAPE, match: /^capture_mode: "probe"|__mark__ call\(s\): capture_mode: "probe"/,
      text: "The Warp timeline cannot add its timers to this kernel's SASS. " + PROBE_WORDS },
    { codes: KT_SHAPE, match: /ktime \{check: true\} lists every blocker/,
      text: "The Warp timeline cannot add its timers to this kernel's SASS." },
    { codes: ["ktime_probe_source", "ktime_run_failed"], match: /^the SASS-level capture answers it/,
      text: "The probe build cannot time this kernel. The ordinary Warp timeline capture, which times the SASS " +
            "as built, can." },
    { code: "probe_under_pin",
      text: "Nothing ran. Clear the reference's check (in the Reference chip) and put its tolerance in the plan's " +
            "tol, or compare a build that writes no stamps; taking the probes out of the plan does not help." },
    { code: "ref_cannot_supply",
      text: "Nothing ran. Clear the reference's check (in the Reference chip) and put its tolerance in the plan's " +
            "tol, and give the buffers the reference lacks readback = 0 so the compare lists them as not judged; " +
            "or rebuild the reference with those buffers and pin that." },
    { code: "tensor_map_unbound",
      text: "Bind the tensor map in the plan's [args], and name its buffer under [buffers] when no pointer " +
            "parameter reaches it." },
    { code: "no_reference",
      text: "No reference is pinned for this kernel. Pin one with the Reference chip in the header and run this " +
            "again; a profile compare also needs the reference profiled once." },
    { code: "phase_a_run_verifying",
      text: "This run's build is still being verified. The run is stored once that lands, usually within seconds." },
    { code: "warps_outside_launch", text: "Pick warps inside the launch, which the Plan tab shows." },
    { code: "trace_missing", text: "No stored trace of this kernel is left. Capture a new one." },
    { codes: ["unknown_run", "no_stored_ktime"], match: /^ktime_get \{name, list_only: true\} lists the stored ktime runs/,
      text: "No stored Warp timeline capture of this kernel is left. Capture a new one." },
    { code: "unknown_artifact", text: "This server has no such kernel. Pick one from the kernel list, or build it." },
  ];

  function hintParts(hint, ref) {
    if (!hint) return { plain: null, agent: null };
    const r = (ref && typeof ref === "object") ? ref : { code: ref };
    const reason = r.detail && typeof r.detail === "object" ? r.detail.reason : null;
    const e = AGENT_HINT.test(hint) && PAGE_HINTS.find((x) =>
      (x.reason ? x.reason === reason : x.codes ? x.codes.includes(r.code) : x.code === r.code)
      && (!x.match || x.match.test(hint)));
    return e ? { plain: e.text, agent: hint } : { plain: hint, agent: null };
  }

  function hintText(hint, ref) { return hintParts(hint, ref).plain || ""; }

  function hintHtml(hint, ref, hasPop, esc) {
    const e = esc || escHtml;
    const { plain, agent } = hintParts(hint, ref);
    if (!plain && !agent) return "";
    const offer = ref && ref.offer === "gpu_queue" && hasPop
      ? ` <button type="button" class="bnd-openq">Show the GPU queue</button>` : "";
    return `<div class="bnd-hint" role="note">` +
      (plain ? `<span class="bnd-hint-tag">hint</span> ${e(plain)}${offer}` : "") +
      (agent ? `<details class="bnd-hint-agent"><summary>Details for scripts and agents</summary>` +
               `<div class="bnd-hint-raw">${e(agent)}</div></details>` : "") + `</div>`;
  }

  const THEN_WORD = {
    run: "run", time: "time", ktime: "Warp timeline",
    sass_trace: "SASS trace", trace: "CUDA trace", profile: "profile",
  };
  const MOVED_BADGE = { line_tables_only: "same code", frozen_cubin_absent: "can't compare" };

  function preflightHtml(p, then, ctx, opts) {
    const o = opts || {};
    const e = o.esc || escHtml;
    const nameGpu = o.gpuName || ((gt) => gt);
    const hasPop = !!o.hasPop;
    p = p || {};
    const c = ctx || {};
    const project = c.project || p.project || null, target = c.target || p.target || null;
    let rb = (p.rebuild && typeof p.rebuild === "object" && p.rebuild.arch) ? p.rebuild : null;
    const w = (p.where && typeof p.where === "object") ? p.where : {};
    const alts = (!p.pinned_by && Array.isArray(w.alternatives)) ? w.alternatives : [];
    if (c.patched) then = null;
    const word = THEN_WORD[then] || "";
    const spec = p.pinned_by === "launch_spec";
    let h = `<div class="bnd-pre" role="group" aria-label="wrong arch">` +
      `<span class="badge bad">wrong arch</span> ` +
      `<span class="se-reason bnd-pre-why"${p.why ? ` title="${e(p.why)}"` : ""}>${e(p.error || "")}</span>`;
    let note = "";
    if (rb && project) {
      note = `Rebuild target ${target || "?"} for ${rb.arch} in the Project pane (its build button), then run it again.`;
      rb = null;
    } else if (rb && c.patched) {
      note = `A rebuild clears the SASS edits stacked on this build (they were made for ${w.cubin_arch || "the old arch"}): apply them again, then compare.`;
    }
    if (rb) h += ` <button type="button" class="bnd-rebuild" data-wait-label="Rebuilding for ${e(rb.arch)}" data-arch="${e(rb.arch)}"` +
      ` data-gpu="${e(rb.gpu_type || "")}" data-then="${e(word ? then : "")}"` +
      ` title="Build this kernel for ${e(rb.gpu_type ? nameGpu(rb.gpu_type) : rb.arch)} (${e(rb.arch)})` +
      `${word ? ", then " + e(word) + " it again" : ""}">Rebuild for ${e(rb.arch)}` +
      `${word ? ", then " + e(word) : ""}</button>`;
    if (p.pinned_by) h += ` <button type="button" class="bnd-planlink" ` +
      `title="${spec ? "Execution › Plan: the gpu row (this kernel's saved launch)" : "Execution › Plan: the plan's gpu"}">` +
      `${spec ? "Open its saved launch" : "Open the plan"}</button>`;
    if (note) h += `<div class="se-note bnd-pre-note">${e(note)}</div>`;
    if (alts.length) h += `<div class="se-note bnd-pre-alt">or run on ${e(alts.join(", "))}</div>`;
    else if (!rb && !note && p.hint) h += hintHtml(p.hint, p, hasPop, e);
    return h + `<div class="se-note bnd-pre-msg" role="status"></div></div>`;
  }

  function movedHtml(p, then, ctx, esc) {
    const e = esc || escHtml;
    p = p || {};
    const c = ctx || {};
    const project = c.project || p.project || null, target = c.target || p.target || null;
    const word = c.patched ? "" : (THEN_WORD[then] || "");
    let h = `<div class="bnd-pre bnd-moved" role="group" aria-label="another build">` +
      `<span class="badge bad">${e(MOVED_BADGE[p.cause] || "another build")}</span> ` +
      `<span class="se-reason">${e(p.error || "")}</span>`;
    if (project) {
      h += `<div class="se-note bnd-pre-note">${e(`Build target ${target || "?"} in the Project pane, then run it again.`)}</div>`;
    } else {
      h += ` <button type="button" class="bnd-rebuild-mine" data-wait-label="Building" data-then="${e(word ? then : "")}"` +
        ` title="Build the code on this page${word ? ", then " + e(word) + " it again" : ""}">` +
        `Build my code${word ? ", then " + e(word) : ""}</button>`;
      if (c.patched) h += `<div class="se-note bnd-pre-note">A build clears the SASS edits stacked on this kernel: apply them again, then compare.</div>`;
    }
    return h + `<div class="se-note bnd-pre-msg" role="status"></div></div>`;
  }

  // A refusal's short sentence (the reply's `short`: five or six words, what happened and what to click) leads,
  // with the serve's whole sentence in a fold under it; a reply without one shows the whole sentence as before.
  function shortFoldHtml(short, error, esc) {
    const e = esc || escHtml;
    return `<span class="se-reason bnd-short">${e(short)}</span>` +
      `<details class="bnd-hint-agent bnd-whole"><summary>Details</summary>` +
      `<div class="bnd-hint-raw">${e(error || "")}</div></details>`;
  }

  // A press a public serve's GPU limit stopped (serve/boundary_words.py, code public_gpu_limit) is no failure: a note
  // of a few words takes the failure badge's place, with its limit and what to do on hover (`limit_words`).
  const gpuLimitCut = (p) => !!(p && p.code === "public_gpu_limit");
  // `attrs`: more attributes of the note's span, such as a pane's own marker
  function gpuLimitHtml(p, esc, attrs) {
    const e = esc || escHtml;
    return `<span class="badge info bnd-gpu-limit"${attrs ? " " + attrs : ""} title="${e(p.limit_words || p.error || "")}" data-tip="info">` +
      `${e(p.short || "Stopped at this server's GPU limit")}</span>`;
  }

  function failHtml(p, then, ctx, opts) {
    const o = opts || {};
    const e = o.esc || escHtml;
    p = p || {};
    if (p.stage === "preflight") return preflightHtml(p, then, ctx, o);
    if (p.code === "subject_moved") return movedHtml(p, then, ctx, e);
    if (gpuLimitCut(p)) return gpuLimitHtml(p, e);
    return `<span class="badge bad">${e((ctx && ctx.word) || p.stage || "error")}</span> ` +
      (p.short && p.error ? shortFoldHtml(p.short, p.error, e)
        : `<span class="se-reason">${e(p.error || "boundary failure")}</span>`) +
      hintHtml(p.hint, p, !!o.hasPop, e);
  }

  const api = {
    escHtml, validCatalog, boardName, newLabel, canonArch, archAccepts, GPU_ARCH, gpuWordForArch,
    gpusFrom, findGpuFrom, listedGpusFrom, localBoardFrom, gpuNameFrom,
    pickedGpuFrom, onlyGpuFrom, archOfGpuFrom, gpuForArchFrom, autoGpuFrom,
    targetLabelFrom, gpuInfo, notSelectableWhy,
    PREVIEW_CHIP, makeInviteChip, LINE_CHIP, fmtSec, plainWords, secsText, stopAskText,
    AGENT_HINT, KT_BUDGET, KT_SHAPE, PROBE_WORDS, PAGE_HINTS, THEN_WORD, MOVED_BADGE,
    hintParts, hintText, hintHtml, preflightHtml, movedHtml, shortFoldHtml, failHtml, gpuLimitCut, gpuLimitHtml,
  };

  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.KBoundaryCatalog = api;
})(typeof window === "object" ? window : globalThis);
