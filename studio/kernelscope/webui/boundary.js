// Copyright (c) 2026 Aroun Demeure
"use strict";
// window.Boundary: KernelBox-MCP execution-boundary controller (docs/KBOX_BOUNDARY.md).
// Delegates pure catalog/hint helpers to boundary_catalog.js and popover/live polling to boundary_pop.js.

(function () {
  const esc = Panes.esc;
  const CAT = (typeof window === "object" && window.KBoundaryCatalog) ||
    (typeof require === "function" ? require("./boundary_catalog.js") : null);
  const BP = (typeof window === "object" && window.KBoundaryPop) || {
    bind() {}, ensureChip: () => ({ className: "", title: "", setAttribute() {}, innerHTML: "" }),
    chipFaceHtml: () => "", keepFocus: (_r, fn) => fn && fn(), holdFocus() {}, paintSassLine() {},
    paintPop() {}, paintLive() {}, warmTick() {}, liveOpen() {}, liveClose() {}, closePop() {},
    hasPop: () => false, isPopOpen: () => false, popEl: () => null, liveW: () => null,
    resetWarmAt() {}, dropLiveState() {}, kwBlocked: () => "", namesWhole: (h) => h, wireEvents() {},
  };

  const LS_KEY = "lps:kbox_boundary";
  let ST = null;
  let DORMANT = false;
  let PROBE = null;
  let CATALOG = null;
  let DEFAULT_GT = null;
  let BOUNDARIES = [];
  let DEFAULT_B = null;
  let CUR_B = null;
  let COMPILE_ONLY = null;
  let ARCHES = [];
  let CUDA_ONLY_ARCHES = [];
  // The server's sentence for these targets (rsi_core.distribution.CUDA_ONLY_REASON).
  let CUDA_ONLY_REASON = "";
  let KW_READY = false;
  let KW_SAVING = 0;
  let KW_CUSTOM = null;
  let WARM_DEFAULT = null;
  let probing = false, probeStartedAt = performance.now();
  let probeOut = null;
  let SWITCHED = false;
  const SETS = Panes.latest();
  const catalogCbs = [];

  let OWN = null;
  let OWN_SETTLED = false;
  const OWN_KEY = "lps:kbox_gpu";
  const OWN_DEFAULT_GPU = "RTX-PRO-6000";
  const includedGpu = () => (window.KboxLink ? KboxLink.INCLUDED_GPU : "");
  const cat = () => (OWN ? OWN.catalog : CATALOG);
  const rg = () => (typeof window === "object" ? window.ResultGpu : null);

  function newLabel(gt, labels) { return CAT.newLabel(gt, labels || gpus().map(g => g && g.gpu_type), rg()); }
  const dgt = () => (OWN ? OWN.gpu_type : DEFAULT_GT);
  function shownGpu() { const g = findGpu(dgt()); return g ? g.gpu_type : dgt(); }
  const CACHE_TTL_MS = 7 * 24 * 3600 * 1000;

  let CPU = false;
  let TARGETS = [];
  let BUILD_FOR = null;
  const BUILD_FOR_KEY = "lps:build_for";
  const BUILD_FOR_ROW = "compiler.buildFor";

  function validCatalog(c) { return CAT.validCatalog(c); }

  const HOST = document.getElementById("bndCtl");
  const CHIP_HOST = document.getElementById("bndChipHost") || HOST;

  function saveCache() {
    Panes.lsSet(LS_KEY, {
      catalog: CATALOG, gpu_type: DEFAULT_GT,
      boundary: CUR_B, warm_default_s: WARM_DEFAULT, at: Date.now(),
    });
  }
  function findBoundary(n) { return BOUNDARIES.find(b => b.name === n) || null; }
  function effectiveBoundary() { return DEFAULT_B || CUR_B || null; }
  function gpus() { return CAT.gpusFrom(cat()); }
  function findGpu(gt) { return CAT.findGpuFrom(cat(), gt, rg()); }
  function listedGpus(keep) { return CAT.listedGpusFrom(cat(), keep); }
  function effectiveDefault() { return dgt() || (cat() && cat().default_gpu_type) || null; }
  function gpuName(gt) { return CAT.gpuNameFrom(cat(), gt, rg()); }
  const boardName = (dev) => CAT.boardName(dev);
  function localBoard() { return CAT.localBoardFrom(cat(), rg()); }
  function pickedGpu() { return CAT.pickedGpuFrom(cat(), dgt(), rg()); }
  function onlyGpu() { return CAT.onlyGpuFrom(cat(), dgt(), rg()); }

  // ==== ARCHSPELL-BEGIN ====================================================
  // The wire's two-sided arch-name rule (KBOX_BOUNDARY §4); tests/test_arch_spelling_parity.py proves both sides agree.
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
  // ==== ARCHSPELL-END ======================================================

  function archOfGpu(gt) { return CAT.archOfGpuFrom(cat(), gt, rg()); }
  function gpuForArch(arch) { return CAT.gpuForArchFrom(cat(), arch); }
  function autoGpu() { return CAT.autoGpuFrom(cat(), rg()); }

  function cudaOnlyReason(arch) {
    const number = (a) => canonArch(a)?.slice(3).replace(/[af]$/, "");
    if (!CUDA_ONLY_ARCHES.length) return null;
    // A target change precedes the next build. Both the selector and the listing can restrict edits.
    const sm = number(arch), selected = number(CPU ? cpuCompileArch() : COMPILE_ONLY);
    const target = CUDA_ONLY_ARCHES.find(a => number(a) === sm || number(a) === selected);
    return target ? CUDA_ONLY_REASON || target : null;
  }

  function cpuCompileArch() {
    const pick = CPU && TARGETS.find((t) => t.gpu_type === BUILD_FOR);
    return pick && pick.arch_only ? pick.sm_arch : null;
  }

  function buildGpu(arch, name) {
    if (CPU) return cpuCompileArch() ? null : BUILD_FOR;
    if (COMPILE_ONLY) return null;
    if (OWN && OWN.pinned) return null;
    const LP = window.LaunchPanel;
    const pin = name && LP && LP.pinnedGpu ? LP.pinnedGpu(name) : null;
    const allowed = name && LP && LP.allowedArches ? LP.allowedArches(name) : null;
    if (allowed && allowed.length) {
      const ok = allowed.map((a) => canonArch(a)).filter(Boolean);
      const fits = (gt) => {
        if (!gt) return false;
        const ga = canonArch(archOfGpu(gt));
        return !!(ga && ok.indexOf(ga) >= 0);
      };
      for (const cand of [pin, projectGpu(name), pickedGpu(), gpuForArch(arch)]) {
        if (fits(cand)) return cand;
      }
      return null;
    }
    return pin || projectGpu(name) || pickedGpu() || gpuForArch(arch);
  }

  function projectGpu(name) {
    const subs = name && window.KSubject && KSubject.subjects ? KSubject.subjects() : null;
    const p = ((subs && subs.projects) || []).find(x => x && x.gpu_type &&
      (x.targets || []).some(t => t && t.artifact_name === name));
    return p && findGpu(p.gpu_type) ? p.gpu_type : null;
  }

  function resolveRunGpu(arch, name) {
    if (COMPILE_ONLY || CPU) return null;
    const pg = projectGpu(name);
    if (pg && archAccepts(archOfGpu(pg), arch)) return pg;
    const a = autoGpu();
    return dgt() || (a && archAccepts(archOfGpu(a), arch) ? a : gpuForArch(arch));
  }

  function nextBuild(arch) {
    if (!ST) return null;
    const target = cpuCompileArch();
    if (target) return { arch: target, gpu: null, how: "compile only" };
    if (CPU) return BUILD_FOR ? { arch: canonArch(archOfGpu(BUILD_FOR)), gpu: BUILD_FOR, how: "default" }
      : { arch: canonArch(arch), gpu: null, how: "own" };
    if (COMPILE_ONLY) return { arch: canonArch(COMPILE_ONLY) || COMPILE_ONLY, gpu: null, how: "compile only" };
    const name = window.LiveEdit && LiveEdit.artifactName ? LiveEdit.artifactName() : null;
    const gt = buildGpu(arch, name);
    if (!gt) return { arch: canonArch(arch), gpu: null, how: "own" };
    const LP = window.LaunchPanel;
    const how = name && LP && LP.pinnedGpu && LP.pinnedGpu(name) === gt ? "plan"
      : projectGpu(name) === gt ? "project" : dgt() ? "default" : "auto";
    return { arch: canonArch(archOfGpu(gt)), gpu: gt, how };
  }

  document.addEventListener("kscope:subject", () => BP.paintSassLine());
  document.addEventListener("kscope:plan-pin", () => BP.paintSassLine());

  function gpuInfo(g) { return CAT.gpuInfo(g); }
  function notSelectableWhy(g) { return CAT.notSelectableWhy(g); }
  function notifyCatalog() {
    document.querySelectorAll("select[data-gpu-run]").forEach(fillRunSelect);
    catalogCbs.forEach(f => { try { f(cat()); } catch (e) { /* cb */ } });
  }

  const NOGPU_TITLE = "No GPU connected. Build and stored results are available; connect a GPU to run or trace.";
  function popWhy() {
    const ex = stExec();
    const err = PROBE && !PROBE.ok ? (PROBE.error || "") : (ex && !ex.configured ? (ex.configured_why || "") : "");
    const h = (PROBE && !PROBE.ok ? PROBE.hint : (ex ? ex.hint : "")) || "";
    const how = ex && ex.hint && ex.hint !== h ? ex.hint : "";
    return { err, h, how };
  }
  const nogpuTitle = (why) => {
    const w = BP.popEl() ? popWhy() : null;
    if (!w || !w.err) return NOGPU_TITLE + "\n\n" + why;
    return NOGPU_TITLE + "\n\n" + (w.h || w.how ? "Click for the reason and the setup steps." : "Click for the reason.");
  };
  function targetLabel(gt) {
    const pick = CPU && TARGETS.find((t) => t.gpu_type === gt && t.arch_only);
    return pick ? gt + " (" + pick.sm_arch + ")" : CAT.targetLabelFrom(cat(), gt, rg());
  }

  function connectedFace() {
    const backend = (cat() && cat().gpu_backend) || "";
    const where = effectiveBoundary();
    const whereFace = backend === "local" && (!where || where === "local") ? "" : where || backend;
    const one = onlyGpu();
    const shown = one ? one.gpu_type : effectiveDefault();
    const name = gpuName(shown);
    const lost = backend === "local" && cat().local_probe_error;
    return {
      cls: "bnd-ok",
      gpu: lost ? "no GPU found" : name || "GPU", arch: one ? one.sm_arch : null,
      where: whereFace,
      text: "✓" + (whereFace ? " " + whereFace : ""),
      title: (lost ? "The KernelBox server found no GPU: " + cat().local_probe_error
        : "GPU connected" + (name && name !== newLabel(shown) ? " · " + name + (one ? " · " + one.sm_arch : "") : "")) +
        (where ? " · " + where : "") +
        (!backend ? "" : backend === where ? (backend === "local" ? " (server GPU)" : "")
          : " · backend: " + backend + (backend === "local" ? " (server GPU)" : "")),
    };
  }

  const ownView = () => (window.KboxLink && KboxLink.view ? KboxLink.view() : null);

  function ownFace(kv) {
    if (!kv.linked) return { cls: "bnd-warn", face: "not connected", text: "not connected", title: "" };
    const one = onlyGpu();
    const shown = one ? one.gpu_type : effectiveDefault();
    return {
      cls: kv.err ? "bnd-warn" : "bnd-ok", gpu: gpuName(shown) || "GPU", arch: one ? one.sm_arch : null,
      where: "yours", text: (kv.err ? "⚠ " : "✓ ") + "yours", title: "",
    };
  }

  const PREVIEW_CHIP = CAT.PREVIEW_CHIP;
  const INVITE_CHIP = CAT.makeInviteChip(() => KPreview.NOT_PUBLIC);
  const LINE_CHIP = CAT.LINE_CHIP;

  function chipState() {
    if (CPU)
      return {
        cls: "bnd-bf", face: null,
        buildFor: targetLabel(BUILD_FOR) || /* not a wait: a tooltip, native option or abbreviated value. */ "…",
        text: "build for " + (targetLabel(BUILD_FOR) || "the server's arch"),
        title: "The GPU your builds target. This server runs no GPU work.",
      };
    if (Panes.preview()) {
      const mark = (k) => (document.documentElement && document.documentElement.getAttribute(k)) || "";
      const gpu = boardName(mark("data-kg-preview-gpu"));
      const words = window.KLine && KLine.on() ? LINE_CHIP
        : window.KPreview && KPreview.byInvite() ? INVITE_CHIP : PREVIEW_CHIP;
      if (Panes.cpuOnlyNow && Panes.cpuOnlyNow())
        return { cls: "bnd-none", face: "no GPU", text: "no GPU here", title: words.cpuTip };
      if (gpu)
        return {
          cls: "bnd-ok", gpu, arch: mark("data-kg-preview-arch") || null, where: "", text: "\u2713",
          title: words.gpuTip(includedGpu(), gpu),
        };
      return { cls: "bnd-none", face: "no GPU", text: words.none, title: words.noneTip };
    }
    if (COMPILE_ONLY)
      return {
        cls: "bnd-co", gpu: COMPILE_ONLY, where: "compile only",
        text: "compile only " + COMPILE_ONLY,
        title: "Compile only: " + COMPILE_ONLY + ". Turn off compile only to run on a GPU.",
      };
    const kv = ownView();
    if (kv && kv.chosen && !kv.settled) {
      const face = /* not a wait: the chip's words; the dot pulses */ "probing…";
      return { cls: "bnd-off", face, text: face, title: "" };
    }
    if (OWN && kv) return ownFace(kv);
    if (PROBE) {
      if (PROBE.ok) return connectedFace();
      const cfg = PROBE.stage === "mcp-config";
      return {
        cls: cfg ? "bnd-none" : "bnd-warn",
        face: cfg ? "no GPU" : (PROBE.stage || "unreachable"),
        text: cfg ? "no GPU here" : "⚠ " + (PROBE.stage || "unreachable"),
        title: (cfg ? nogpuTitle : (w) => w)((PROBE.error || "boundary probe failed") +
          (PROBE.hint ? "\n\nhint: " + PROBE.hint : "")),
      };
    }
    const ex = stExec();
    if (ex) {
      if (!ex.configured)
        return {
          cls: "bnd-none", face: "no GPU", text: "no GPU here",
          title: nogpuTitle((ex.configured_why || "the KernelBox MCP client is not configured") +
            (ex.hint ? "\n\nhint: " + ex.hint : "")),
        };
      // a person's status names no address (status.py:for_person)
      const title = "execution boundary configured" + (ex.url ? " (" + ex.url + ")" : "") + " — live probe in flight";
      const kept = cat() && connectedFace();
      if (kept) {
        kept.cls = "bnd-off";
        kept.text = /* not a wait: the chip's spoken text; the popover title has the probe clock */ "probing…";
        kept.title = kept.gpu + " · " + title;
        return kept;
      }
      const face = /* not a wait: the dot pulses; the popover title carries the probe clock */ "probing…";
      return { cls: "bnd-off", face, text: face, title };
    }
    const w = SWITCHED ? effectiveBoundary() : null;
    const face = w ? "probing " + w + /* not a wait: see above */ "…" : /* not a wait: see above */ "probing…";
    return { cls: "bnd-off", face, text: face, title: w ? "asking " + w + " (live probe in flight)" : "" };
  }

  function stExec() {
    const ex = ST && ST.execution;
    if (!ex || SWITCHED) return null;
    if ((ex.compile_only_arch || null) !== (COMPILE_ONLY || null)) return null;
    return ex;
  }

  function selectorOptionsHtml() {
    const catDflt = autoGpu();
    const cur = dgt(), shown = shownGpu();
    const S = window.KSettings && KSettings.server;
    const cap = !OWN && S && S.ceiling ? S.ceiling("server.defaultGpu") : null;
    let html = OWN && cur ? "" : `<option value=""${!cur ? " selected" : ""}>` + (cap
      ? "this server's" + (cap.value ? " (" + esc(gpuName(cap.value)) + ")" : "")
      : `auto${catDflt ? " (" + esc(gpuName(catDflt)) + ")" : ""}`) + `</option>`;
    listedGpus(shown).forEach(g => {
      const info = gpuInfo(g);
      const off = g.selectable === false;
      const dear = !off && !!cap && !S.allows("server.defaultGpu", g.gpu_type);
      const title = off ? notSelectableWhy(g) : dear ? S.ceilingWords("server.defaultGpu")
        : (g.display_name && g.display_name !== g.gpu_type ? g.display_name : "");
      html += `<option value="${esc(g.gpu_type)}"${title ? ` title="${esc(title)}"` : ""}` +
        `${shown === g.gpu_type ? " selected" : ""}` +
        `${off || dear ? " disabled" : ""}>` +
        `${esc(gpuName(g.gpu_type))}${info ? " — " + esc(info) : ""}</option>`;
    });
    if (cur && !findGpu(cur))
      html += `<option value="${esc(cur)}" selected>` +
        `${esc(cur)} (${cat() ? "not in the current catalog" : probing ? "catalog pending" : "catalog unknown"})</option>`;
    return html;
  }

  function whereOptionsHtml() {
    const cur = effectiveBoundary();
    let html = "";
    if (!cur)
      html += `<option value="" selected title="the KBOX_MCP_URL endpoint, which matches no registry entry">server default</option>`;
    else if (!findBoundary(cur))
      html += `<option value="${esc(cur)}" selected title="the serve's default boundary is no longer in boundaries.json; every run refuses until another is picked">${esc(cur)} (not defined)</option>`;
    BOUNDARIES.forEach(b => {
      const t = [b.label && b.label !== b.name ? b.label : "", b.url || ""].filter(Boolean).join(" — ");
      html += `<option value="${esc(b.name)}" title="${esc(t)}"` +
        `${cur === b.name ? " selected" : ""}>${esc(b.name)}</option>`;
    });
    return html;
  }

  let SAVE_ERR = null;
  const saveErrHtml = (id) => SAVE_ERR && SAVE_ERR.id === id
    ? `<span class="bp-note bp-kw-note bp-kw-bad" role="alert">${esc(SAVE_ERR.text)}</span>` : "";
  function saveRefused(id, p) {
    SAVE_ERR = { id, text: "Not saved: " + ((p && p.error) || "the server did not answer") };
  }

  function renderCtl() {
    if (DORMANT) return;
    if (window.KHold && KHold.defer(BP.popEl() || HOST, "boundary", renderCtl)) return;
    if (HOST) BP.keepFocus(BP.popEl() || HOST, renderCtlNow);
  }

  addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !e.target || e.target.id !== "bndKeepWarmCustom") return;
    e.preventDefault(); e.stopPropagation();
    KW_CUSTOM = null; renderCtl();
    const sel = document.getElementById("bndKeepWarm");
    if (sel) sel.focus();
  }, true);

  function buildForHtml() {
    return `<div class="bp-targets" role="listbox" aria-label="Build for" data-setting="${BUILD_FOR_ROW}">` + TARGETS.map((t) => {
      const on = t.gpu_type === BUILD_FOR;
      return `<button type="button" class="bp-target${on ? " on" : ""}" role="option" aria-selected="${on}" ` +
        `data-build-for="${esc(t.gpu_type)}"><span class="bp-mark" aria-hidden="true">${on ? "\u2713" : ""}</span>` +
        `${esc(t.gpu_type)} <span class="bp-dim">(${esc(t.sm_arch)})</span></button>`;
    }).join("") + `</div>`;
  }

  function renderCpuCtl() {
    const s = chipState();
    if (CHIP_HOST !== HOST) {
      const b = BP.ensureChip();
      b.className = "bnd-chip " + s.cls + (BP.isPopOpen() ? " ks-open" : "");
      b.title = s.title;
      b.setAttribute("aria-label", s.text + (BP.hasPop() ? " — open to pick another GPU" : ""));
      b.innerHTML = BP.chipFaceHtml(s);
      HOST.innerHTML = buildForHtml();
    } else {
      HOST.innerHTML = `<label class="gpu-sel bp-row"><span class="bp-k">Build for</span> ` +
        `<select id="bndBuildFor" data-setting="${BUILD_FOR_ROW}" aria-label="Build for">` + TARGETS.map((t) =>
          `<option value="${esc(t.gpu_type)}"${t.gpu_type === BUILD_FOR ? " selected" : ""}>` +
          `${esc(targetLabel(t.gpu_type))}</option>`).join("") + `</select></label>`;
      const sel = document.getElementById("bndBuildFor");
      if (sel) sel.onchange = () => setBuildFor(sel.value);
    }
    HOST.querySelectorAll("[data-build-for]").forEach((el) => {
      el.onclick = () => setBuildFor(el.dataset.buildFor);
    });
    BP.paintPop();
  }

  function setBuildFor(gt) {
    if (!TARGETS.some((t) => t.gpu_type === gt) || gt === BUILD_FOR) return;
    const before = BUILD_FOR;
    BUILD_FOR = gt;
    Panes.lsSet(BUILD_FOR_KEY, gt);
    renderCtl();
    notifyCatalog();
    announceGpu(before, gt);
    if (window.KSettings && KSettings.paneChanged) KSettings.paneChanged(BUILD_FOR_ROW);
  }

  if (window.KSettings && KSettings.define)
    KSettings.define({
      id: BUILD_FOR_ROW, cat: "compiler", label: "Build for", type: "select", default: "",
      page: "index", options: () => TARGETS.map((t) => ({ v: t.gpu_type, l: targetLabel(t.gpu_type) })),
      help: "The GPU every build targets on a serve with no GPU",
      pane: {
        get: () => (CPU && BUILD_FOR) || "",
        set: (v) => {
          if (!CPU) return "this serve runs kernels: the default GPU picks the build";
          if (!TARGETS.some((t) => t.gpu_type === v))
            return "one of " + TARGETS.map((t) => JSON.stringify(t.gpu_type)).join(", ");
          setBuildFor(v);
          return undefined;
        },
      },
    });

  function settingsRow(id, read) {
    const S = window.KSettings && KSettings.server;
    if (!S || !S.known || !S.editable) return true;
    if (!S.known()) return !read && !(S.fixed && S.fixed(id));
    return S.editable(id);
  }
  document.addEventListener("kscope:server-settings", () => renderCtl());

  function renderCtlNow() {
    if (CPU) { renderCpuCtl(); return; }
    const s = chipState();
    const eff = effectiveDefault();
    const info = gpuInfo(findGpu(eff));
    const POP_EL = BP.popEl();
    const whereHtml = !OWN && settingsRow("server.defaultBoundary") && BOUNDARIES.length >= 2
      ? `<label class="gpu-sel bp-row" title="Which KernelBox server every run goes to; the GPU list is that server's" data-tip="help">` +
        `<span class="bp-k">where</span> ` +
        `<select id="bndWhere" data-setting="server.defaultBoundary" aria-label="execution boundary (which KernelBox server)">${whereOptionsHtml()}</select></label> ` + saveErrHtml("bndWhere")
      : "";
    const coOk = settingsRow("server.compileOnly");
    const archHtml =
      `<label class="gpu-sel bp-row" title="The arch every build targets while compile only is on" data-tip="help"><span class="bp-k">arch</span> ` +
      `<select id="bndCoArch" data-setting="server.compileOnly" aria-label="compile-only arch">` +
      ARCHES.map(a => `<option value="${esc(a)}"${a === COMPILE_ONLY ? " selected" : ""}>${esc(a)}${CUDA_ONLY_ARCHES.includes(a) ? " (CUDA only)" : ""}</option>`).join("") +
      (COMPILE_ONLY && ARCHES.indexOf(COMPILE_ONLY) < 0
        ? `<option value="${esc(COMPILE_ONLY)}" selected>${esc(COMPILE_ONLY)} (not an arch this serve compiles for)</option>` : "") +
      `</select></label>`;
    const one = COMPILE_ONLY ? null : onlyGpu();
    const oneInfo = one ? gpuInfo(one) : "";
    const gpuOk = !!OWN || settingsRow("server.defaultGpu");
    const fixed = !gpuOk && !COMPILE_ONLY && !one && eff ? findGpu(eff) : null;
    const gpuHtml = COMPILE_ONLY ? (coOk ? archHtml : "") : fixed
      ? `<div class="bp-row" id="gpuFixed" title="The default GPU for every run, fixed on this server">` +
        `<span class="bp-k">GPU</span><span class="bp-v">${esc(gpuName(eff) + (info ? " · " + info : ""))}</span></div>`
      : !gpuOk && !one ? "" : one
      ? `<div class="bp-row" id="gpuOnly" title="${OWN ? "Every run goes to this GPU type"
          : cat().gpu_backend === "local" ? esc(includedGpu()) + ": every run goes to it"
          : "The one GPU type this server opens: every run goes to it"}">` +
        `<span class="bp-k">GPU</span><span class="bp-v">${esc(gpuName(one.gpu_type) + (oneInfo ? " · " + oneInfo : ""))}</span></div>` :
      `<label class="gpu-sel bp-row" title="Default GPU for every run; each run can override it` +
      (info ? `&#10;effective default${eff ? " " + esc(eff) : ""}: ${esc(info)}` : "") + `"` +
      (info ? "" : ` data-tip="help"`) + `><span class="bp-k">GPU</span> ` +
      `<select id="gpuDefault" ${OWN ? `data-not-setting="the GPU the person's own Modal bills"` : `data-setting="server.defaultGpu"`} aria-label="default GPU type">` +
      selectorOptionsHtml() + `</select></label>` + saveErrHtml("gpuDefault") +
      (POP_EL && info && !dgt() ? `<span class="bp-note">${esc((eff ? gpuName(eff) + " · " : "") + info)}</span>` : "");
    if (CHIP_HOST !== HOST) {
      const b = BP.ensureChip();
      b.className = "bnd-chip " + s.cls + (BP.isPopOpen() ? " ks-open" : "");
      if (s.title) b.title = s.title;
      else { b.removeAttribute("title"); b.removeAttribute("data-kstip"); }
      b.setAttribute("aria-label", "GPU and execution boundary: " + s.text +
        (s.gpu ? ", default GPU " + s.gpu + (s.arch ? " · " + s.arch : "") : "") +
        (BP.hasPop() ? " — open for details" : "; click to re-probe"));
      b.innerHTML = BP.chipFaceHtml(s);
      HOST.innerHTML = whereHtml + gpuHtml + keepWarmHtml();
    } else {
      HOST.innerHTML =
        `<button type="button" id="bndChip" class="bnd-chip ${s.cls}" title="${esc(s.title)}" aria-label="execution boundary status: ${esc(s.text)}; click to re-probe">${esc(s.text)}` +
        `${probing ? KElapsed.wait("Checking…", probeStartedAt) : ""}</button>` +
        whereHtml + gpuHtml;
      const chip = document.getElementById("bndChip");
      if (chip) chip.onclick = reprobe;
    }
    const sel = document.getElementById("gpuDefault");
    if (sel) sel.onchange = () => setDefault(sel.value, sel);
    const wsel = document.getElementById("bndWhere");
    if (wsel) wsel.onchange = () => setWhere(wsel.value, wsel);
    const asel = document.getElementById("bndCoArch");
    if (asel) asel.onchange = () => setCompileOnly(asel.value, asel);
    const ksel = document.getElementById("bndKeepWarm");
    if (ksel) ksel.onchange = () => setKeepWarm(ksel.value, ksel);
    const kbox = document.getElementById("bndKeepWarmCustom");
    if (kbox) {
      kbox.oninput = () => {
        KW_CUSTOM = kbox.value;
        const line = document.getElementById("bndKeepWarmCost");
        if (line) {
          line.textContent = OWN ? ownKeepWarm(KSettings.spec("server.keepWarm")).typed(KW_CUSTOM)
            : KSettings.keepWarmTypedNote(KW_CUSTOM);
          line.classList.toggle("bp-kw-bad", kwCustomValue() == null);
        }
      };
      kbox.onchange = () => {
        const v = kwCustomValue();
        if (v == null) return;
        setKeepWarm(v, kbox).then(() => {
          const sEl = document.getElementById("bndKeepWarm");
          if (sEl && !sEl.disabled && document.activeElement === document.body) sEl.focus();
        });
      };
    }
    BP.paintPop();
  }

  function keepWarmHtml() {
    const KS = window.KSettings, spec = KS && KS.spec("server.keepWarm");
    if (CPU || !spec || !BP.popEl() || COMPILE_ONLY) return "";
    if (!OWN && (!(PROBE && PROBE.ok) || (CATALOG && CATALOG.gpu_backend === "local"))) return "";
    if (!OWN && kwReadOnly()) return kwReadOnlyHtml(spec);
    if (!OWN && !settingsRow("server.keepWarm", true)) return "";
    const k = OWN ? ownKeepWarm(spec) : {
      ready: KW_READY, cur: KW_READY ? KS.get("server.keepWarm") : null,
      why: BP.kwBlocked(), opts: () => KS.optionsOf(spec), note: KS.keepWarmNote, typed: KS.keepWarmTypedNote,
      attr: 'data-setting="server.keepWarm"', refused: SAVE_ERR && SAVE_ERR.id === "bndKeepWarm" ? SAVE_ERR.text : "",
    };
    const cur = k.cur, why = k.why;
    const custom = spec.custom && KW_CUSTOM !== null && k.ready && !why;
    const picked = custom ? spec.custom.v : cur;
    const opts = k.ready
      ? k.opts().map(o => `<option value="${esc(o.v)}"${o.v === picked ? " selected" : ""}${o.off ? " disabled" : ""}>${esc(o.l)}</option>`).join("")
      : /* not a wait: a tooltip, native option or abbreviated value. */ "<option>…</option>";
    const off = !k.ready || KW_SAVING || why;
    const box = custom
      ? `<input type="number" id="bndKeepWarmCustom" ${k.attr} class="bp-kw-s" min="${spec.custom.min}" max="${spec.custom.max}" ` +
        `step="1" value="${esc(KW_CUSTOM)}" aria-label="keep the GPU warm, custom value in seconds" title="${esc(spec.custom.why)}"${KW_SAVING ? " disabled" : ""}>`
      : "";
    const note = k.said || k.refused || (!k.ready || why || !k.note ? ""
      : custom ? k.typed(KW_CUSTOM) : k.note(cur));
    const bad = !!k.refused || (custom && kwCustomValue() == null);
    const row = `<label class="gpu-sel bp-row bp-kw"><span class="bp-k">keep warm</span> ` +
      `<span class="bp-kw-v"><select id="bndKeepWarm" ${k.attr} aria-label="keep the GPU warm after each run" ` +
      `title="${esc(why && !k.said ? why : kwTitle(cur))}"${off ? " disabled" : ""}>${opts}</select>${box}</span></label>`;
    if (k.room != null)
      return row + `<span class="bp-note bp-kw-room"><span class="bp-kw-note${bad ? " bp-kw-bad" : ""}" id="bndKeepWarmCost" aria-live="polite">${BP.namesWhole(esc(note))}</span>` +
        `<span class="bp-kw-ghost" aria-hidden="true">${BP.namesWhole(esc(k.room))}</span></span>`;
    return row +
      (note ? `<span class="bp-note bp-kw-note${bad ? " bp-kw-bad" : ""}" id="bndKeepWarmCost" aria-live="polite">${BP.namesWhole(esc(note))}</span>` : "");
  }

  function kwReadOnly() {
    const S = window.KSettings && KSettings.server;
    return !!(S && S.known && S.offered && S.editable && S.known() && S.offered() && !S.editable("server.keepWarm"));
  }
  function kwReadOnlyHtml(spec) {
    const cur = KW_READY ? KSettings.get("server.keepWarm") : null, why = BP.kwBlocked();
    const shown = why ? "single-use" : cur == null ? /* not a wait: the window until the settings read lands */ "…" : spec.fmt(cur);
    const note = cur == null || why ? "" : KSettings.keepWarmNote(cur);
    return `<div class="bp-row bp-kw" id="bndKeepWarmFixed" title="${esc(why || kwTitle(cur))}">` +
      `<span class="bp-k">keep warm</span><span class="bp-v">${esc(shown)}</span></div>` +
      (note ? `<span class="bp-note bp-kw-note" id="bndKeepWarmCost">${BP.namesWhole(esc(note))}</span>` : "");
  }

  const OWN_KW = ["", "0", "30", "60", "300", "600"];
  let OWN_KW_ERR = null;
  const OWN_UPDATE = "Your KernelBox needs an update to change this.";
  const ownState = () => (window.KboxLink && KboxLink.gpuState ? KboxLink.gpuState() : null);

  function ownPool(g) {
    const gt = effectiveDefault();
    const read = !!(g && g.warm) && !(g.api === 1 && g.warmFor !== gt);
    const seen = read ? g.warm.find((w) => w && w.gpu_type === gt) || null : null;
    return { gt, read, seen, last: seen || (g && g.known && g.known[gt]) || null };
  }
  function ownKwValue(w) {
    if (!w) return null;
    if (w.keep_warm_s == null) return "";
    const n = Number(w.keep_warm_s);
    return Number.isFinite(n) ? String(Math.round(n)) : null;
  }
  const ownNum = (v) => typeof v === "number" && Number.isFinite(v);
  function ownDefaultS(g, w) {
    if (w && w.keep_warm_s == null && ownNum(w.window_s)) return w.window_s;
    if (w && ownNum(w.default_window_s)) return w.default_window_s;
    const any = g && g.known ? Object.values(g.known).find((x) => x && ownNum(x.default_window_s)) : null;
    return any ? any.default_window_s : null;
  }
  const ownWindow = (n) => KSettings.spec("server.keepWarm").fmt(String(Math.round(n)));
  function ownKwNote(v, defaultS) {
    const it = typeof IdleTail === "object" && IdleTail;
    const n = v === "" ? defaultS : v == null ? null : KSettings.keepWarmSeconds(v);
    if (!it || n == null) return "";
    const gt = effectiveDefault(), g = findGpu(gt);
    const t = it.text(g ? g.price_per_hour_usd : null, gt, n, ownWindow(n));
    return t.charAt(0).toUpperCase() + t.slice(1) + ".";
  }
  function ownKwSig() {
    const k = ownKeepWarm(KSettings.spec("server.keepWarm"));
    return JSON.stringify([k.ready, k.cur, k.why, k.refused, k.opts().map((o) => o.l)]);
  }
  function ownWarmKw(g) {
    const gt = effectiveDefault();
    const kept = (w) => w.keep_warm_s != null && Number(w.window_s) > 2;
    const others = g && g.api === 2 && g.warm ? g.warm.filter((w) => w && w.gpu_type !== gt &&
      (w.warm || Number(w.backlog) > 0 || kept(w))) : [];
    const forms = (w) => ["warm", "no free GPU yet"].concat(kept(w) ? ["keep-warm " + ownWindow(Number(w.window_s))] : []);
    const now = (w) => (w.warm ? "warm" : Number(w.backlog) > 0 ? "no free GPU yet"
      : "keep-warm " + ownWindow(Number(w.window_s)));
    const line = (w, words) => ` · <span class="bp-gpu">${esc(gpuName(w.gpu_type) || w.gpu_type)}</span>: ${esc(words)}`;
    return {
      la: null, want: undefined, ready: false, at: g ? g.askedAt : probeStartedAt, notKnown: "unknown", gt,
      also: others.map((w) => line(w, now(w))).join(""),
      alsoRoom: others.map((w) => line(w, forms(w).reduce((a, b) => (b.length > a.length ? b : a)))).join(""),
    };
  }
  function ownWarmRow(g) {
    if (!g) return null;
    const p = ownPool(g);
    if (!p.read) return g.err ? { ok: false, error: g.err } : null;
    if (g.err) return { ok: false, error: g.err };
    return p.seen || { ok: false, error: "Your KernelBox's last status did not report this GPU's pool." };
  }
  function ownKeepWarm(spec) {
    const g = ownState(), p = ownPool(g), old = !!g && g.api === 1, gt = p.gt;
    const cur = ownKwValue(p.last), d = ownDefaultS(g, p.last);
    const vs = OWN_KW.concat(cur && OWN_KW.indexOf(cur) < 0 ? [cur] : []);
    const opts = (cur == null ? [{ v: "?", l: "unknown", off: true }] : [])
      .concat(vs.map((v) => ({ v, l: v === "" ? (d != null ? `default (${d} s)` : "default") : spec.fmt(v) })))
      .concat(spec.custom ? [{ v: spec.custom.v, l: spec.fmt(spec.custom.v) }] : []);
    const e = OWN_KW_ERR, limit = g ? g.limit : null;
    const refused = e && g && e.gpu_type === gt && e.link === g.link && e.limit === limit ? e.text : "";
    const budget = window.KboxLink && KboxLink.gpuRefusal
      ? KboxLink.gpuRefusal("keep_warm", "budget", { limit, seconds: 600 }) : "";
    const room = [ownKwNote("0", d), ownKwNote("600", d), ownKwNote("", d), budget, OWN_UPDATE, refused]
      .reduce((a, b) => (b.length > a.length ? b : a), "");
    return {
      ready: !!(g && (p.read || p.last)), cur: cur == null ? "?" : cur, why: old ? OWN_UPDATE : "",
      said: old ? OWN_UPDATE : "", refused, room, opts: () => opts, note: (v) => ownKwNote(v, d),
      typed: (t) => (KSettings.keepWarmSeconds(t) != null ? ownKwNote(t, d) : KSettings.keepWarmTypedNote(t)),
      attr: `data-not-setting="the window the person's own KernelBox keeps their GPU warm for"`,
    };
  }
  function kwCustomValue() {
    const spec = window.KSettings && KSettings.spec("server.keepWarm"), n = spec && spec.custom
      ? spec.custom.parse(KW_CUSTOM) : null;
    return n == null ? null : String(n);
  }
  function kwTitle(cur) {
    const gt = effectiveDefault(), g = findGpu(gt);
    let t = `${gt || "The GPU"} stays up at least this long after each run, so the next one starts warm.`;
    if (g && typeof g.price_per_hour_usd === "number")
      t += ` Idle time is billed at ${g.estimated ? "~" : ""}$${(g.price_per_hour_usd / 60).toFixed(2)}/min.`;
    if (typeof IdleTail === "object" && IdleTail) t += " " + IdleTail.STOP_NOTE;
    return t + ` Shared: it applies to every run on the ${gt || "GPU"} pool.`;
  }
  function noteWarmDefault(w) {
    if (!w || w.ok === false || w.supported === false) return;
    const d = Number.isInteger(w.default_window_s) ? w.default_window_s
      : (w.window_source === "deploy default" && Number.isInteger(w.window_s) ? w.window_s : null);
    if (d == null || d === WARM_DEFAULT) return;
    WARM_DEFAULT = d;
    saveCache();
    renderCtl();
    try { document.dispatchEvent(new CustomEvent("kscope:keepwarm-info")); } catch (e) { /* a listener threw */ }
  }
  function warmDefaultS() {
    if (WARM_DEFAULT == null && !CPU && PROBE && PROBE.ok) BP.warmTick();
    return WARM_DEFAULT;
  }
  async function setKeepWarm(v, sel) {
    const spec = KSettings.spec("server.keepWarm");
    if (spec && spec.custom && v === spec.custom.v) {
      const cur = OWN ? ownKwValue(ownPool(ownState()).last) : KSettings.get("server.keepWarm");
      KW_CUSTOM = spec.custom.parse(cur) != null ? String(cur) : "";
      renderCtl();
      const box = document.getElementById("bndKeepWarmCustom");
      if (box) box.focus();
      return;
    }
    KW_CUSTOM = null;
    if (!OWN) SAVE_ERR = null;
    if (sel) { BP.holdFocus(sel); sel.disabled = true; }
    KW_SAVING += 1;
    let p;
    const gt = OWN ? effectiveDefault() : null, g0 = OWN ? ownState() : null;
    try {
      p = OWN ? await KboxLink.gpuKeepWarm(gt, v === "" ? null : Number(v))
        : await KSettings.server.save("server.keepWarm", v);
    } finally { KW_SAVING -= 1; }
    if (OWN) OWN_KW_ERR = p && p.ok ? null : { gpu_type: gt, text: (p && p.error) || "", link: g0 && g0.link, limit: g0 ? g0.limit : null };
    else if (!(p && p.ok) && !(p && p.stale)) saveRefused("bndKeepWarm", p);
    renderCtl();
    if (p && p.stale) return;
    if (!(p && p.ok)) return;
    BP.resetWarmAt();
    if (BP.isPopOpen()) BP.warmTick();
  }
  function readKeepWarm() {
    if (!window.KSettings || CPU || OWN) return;
    KSettings.server.load({ only: ["server.keepWarm"] }).then((p) => {
      if (p && !KW_READY) { KW_READY = true; renderCtl(); }
    }).catch(() => null);
  }

  const compileOnlyOffered = () => !CPU && settingsRow("server.compileOnly") && ARCHES.length > 0;
  let RUNS_ON_NOTE = "";

  function forgetBoundary() {
    SETS.cancel();
    probing = true; probeStartedAt = performance.now();
    PROBE = null; CATALOG = null; CUR_B = null; WARM_DEFAULT = null;
    forgetLive();
  }
  function forgetLive() { SWITCHED = true; dropLive(); }
  function dropLive() { BP.dropLiveState(); }

  let WHERE_SAVING = 0;
  async function setWhere(v, sel) {
    const mine = SETS.begin();
    SAVE_ERR = null;
    if (sel) { BP.holdFocus(sel); sel.disabled = true; }
    const before = effectiveDefault();
    WHERE_SAVING += 1;
    let p;
    try { p = await KSettings.server.save("server.defaultBoundary", v || ""); }
    finally { WHERE_SAVING -= 1; }
    if (!mine.live()) return;
    if (!(p && p.ok)) {
      if (!(p && p.stale)) saveRefused("bndWhere", p);
      renderCtl();
      return;
    }
    DEFAULT_B = p.value || null;
    forgetBoundary();
    DEFAULT_GT = p.reply && p.reply.default_gpu_type !== undefined
      ? (p.reply.default_gpu_type || null) : null;
    saveCache();
    renderCtl();
    notifyCatalog();
    await Promise.all([KSettings.server.load().catch(() => null),
                       refresh(true)]);
    announceGpu(before, effectiveDefault());
  }

  // -> {ok} once saved, or {ok: false, error} with the refusal the popover shows too (RUNS_ON_NOTE)
  async function setCompileOnly(v, el) {
    SETS.cancel();
    if (el) { BP.holdFocus(el); el.disabled = true; }
    const p = await KSettings.server.save("server.compileOnly", v || "");
    if (p && p.stale) { refresh(true); return { ok: false, stale: true, error: "a newer change came first" }; }
    if (!(p && p.ok)) {
      RUNS_ON_NOTE = (!v ? "Compile only was not turned off: " : COMPILE_ONLY ? "The compile-only arch was not changed: "
        : "Compile only was not turned on: ") + ((p && p.error) || "the server did not answer");
      renderCtl();
      const e2 = el && el.id ? document.getElementById(el.id) : null;
      if (e2) e2.title = RUNS_ON_NOTE;
      return { ok: false, error: RUNS_ON_NOTE };
    }
    RUNS_ON_NOTE = "";
    if ((p.value || null) !== COMPILE_ONLY) landCompileOnly(p.value || null).catch((err) => console.error("compile only:", err));
    else renderCtl();
    return { ok: true };
  }
  async function landCompileOnly(v) {
    const was = COMPILE_ONLY;
    COMPILE_ONLY = v;
    PROBE = null;
    probing = true; probeStartedAt = performance.now();
    dropLive();
    renderCtl();
    notifyCatalog();
    compileOnlyMoved(was);
    await refresh(true);
  }
  function compileOnlyMoved(was) {
    if (window.Panes && Panes.refreshStatus)
      Panes.refreshStatus().catch(() => null);
    if ((was || null) === (COMPILE_ONLY || null)) return;
    try {
      document.dispatchEvent(new CustomEvent("kscope:sass-input", {
        detail: { what: COMPILE_ONLY ? "compile only " + COMPILE_ONLY : "compile only off" },
      }));
    } catch (e) { /* listener */ }
  }
  function pickArch() {
    const a = canonArch(archOfGpu(effectiveDefault()));
    return (a && ARCHES.indexOf(a) >= 0) ? a : (ARCHES[ARCHES.length - 1] || "");
  }
  function announceGpu(prev, next) {
    if ((prev || null) === (next || null)) return;
    try {
      document.dispatchEvent(new CustomEvent("kscope:gpu-changed", {
        detail: { gpu_type: next || null, prev: prev || null, arch: archOfGpu(next) || null },
      }));
    } catch (e) { /* listener */ }
  }

  async function setDefault(v, sel) {
    if (OWN) {
      const before = OWN.gpu_type;
      OWN.gpu_type = v || null;
      Panes.lsSet(OWN_KEY, OWN.gpu_type);
      notifyCatalog();
      announceGpu(before, OWN.gpu_type);
      renderCtl();
      if (BP.isPopOpen() && ownState() && ownState().api === 1) { BP.resetWarmAt(); BP.warmTick(); }
      return { ok: true };
    }
    const mine = SETS.begin();
    SAVE_ERR = null;
    if (sel) { BP.holdFocus(sel); sel.disabled = true; }
    const p = await KSettings.server.save("server.defaultGpu", v || "");
    if (!mine.live()) return { ok: false, error: "superseded" };
    if (p && p.ok) {
      const before = DEFAULT_GT;
      DEFAULT_GT = p.value || null;
      saveCache();
      notifyCatalog();
      announceGpu(before, DEFAULT_GT);
    } else if (HOST) {
      if (!(p && p.stale)) saveRefused("gpuDefault", p);
      renderCtl();
      return { ok: false, error: (p && p.error) || "server unreachable" };
    }
    renderCtl();
    return p && p.ok ? { ok: true } : { ok: false, error: (p && p.error) || "server unreachable" };
  }

  function reprobe() { if (Panes.preview()) KPreview.ask(); else refresh(true); }
  async function refresh(force) {
    if (CPU) return;
    if (Panes.preview()) { renderCtl(); return; }
    const mine = SETS.begin();
    probing = true; probeStartedAt = performance.now(); probeOut = mine;
    renderCtl();
    mine.reply = Panes.httpJson("api/boundary" + (force ? "?force=1" : ""), { cache: "no-store", signal: mine.signal });
    const t = await mine.reply;
    const p = t.parsed ? t.json : { ok: false, stage: "unreachable", error: "/api/boundary unreachable: " + (t.err || t.perr) };
    if (probeOut === mine) { probing = false; probeOut = null; }
    if (!mine.live()) { renderCtl(); return; }
    PROBE = p || { ok: false, stage: "unreachable", error: "malformed /api/boundary response" };
    if (PROBE && PROBE.gpu_type !== undefined) DEFAULT_GT = PROBE.gpu_type;
    if (PROBE && Array.isArray(PROBE.boundaries)) BOUNDARIES = PROBE.boundaries;
    if (PROBE && PROBE.default_boundary !== undefined && (PROBE.default_boundary || null) !== (DEFAULT_B || null)) {
      DEFAULT_B = PROBE.default_boundary || null;
      forgetLive();
    }
    if (PROBE && Array.isArray(PROBE.compile_arches)) ARCHES = PROBE.compile_arches;
    if (PROBE && Array.isArray(PROBE.cuda_only_arches)) CUDA_ONLY_ARCHES = PROBE.cuda_only_arches;
    if (PROBE && typeof PROBE.cuda_only_reason === "string") CUDA_ONLY_REASON = PROBE.cuda_only_reason;
    if (PROBE && PROBE.compile_only_arch !== undefined && (PROBE.compile_only_arch || null) !== COMPILE_ONLY) {
      const was = COMPILE_ONLY;
      COMPILE_ONLY = PROBE.compile_only_arch || null;
      dropLive();
      compileOnlyMoved(was);
    }
    const fresh = PROBE && PROBE.ok && validCatalog(PROBE.gpu_catalog);
    if (fresh) {
      CATALOG = fresh;
      CUR_B = PROBE.boundary || null;
      saveCache();
    }
    renderCtl();
    notifyCatalog();
    if (force) { BP.resetWarmAt(); if (BP.isPopOpen()) BP.warmTick(); }
    if (probedShared() !== null) {
      const kept = Panes.lsGet(SHARED_KEY, null);
      const map = kept && typeof kept === "object" && !Array.isArray(kept) && !("b" in kept) ? kept : {};
      map[effectiveBoundary() || ""] = probedShared();
      Panes.lsSet(SHARED_KEY, map);
    }
    noteShared();
    try { document.dispatchEvent(new CustomEvent("kscope:boundary-probe", { detail: { ok: !!(PROBE && PROBE.ok) } })); }
    catch (e) { /* listener */ }
  }

  function profileUnavailable() {
    if (OWN) return null;
    const st = PROBE && PROBE.ok && PROBE.server_status;
    const why = st && st.capabilities ? st.capabilities.profile_unavailable : null;
    return typeof why === "string" && why.trim() ? why.trim() : null;
  }

  const SHARED_KEY = "boundary_shared";
  function probedShared() {
    const st = PROBE && PROBE.ok && PROBE.server_status;
    const c = PROBE && PROBE.ok && PROBE.gpu_catalog;
    return st && c ? st.storeless === true && c.gpu_backend === "local" : null;
  }
  function sharedGpu() {
    if (OWN || CPU) return false;
    const p = probedShared();
    if (p !== null) return p;
    const kept = Panes.lsGet(SHARED_KEY, null);
    return !!(kept && typeof kept === "object" && kept[effectiveBoundary() || ""] === true);
  }
  let LAST_SHARED = null;
  function noteShared() {
    const now = sharedGpu();
    if (now === LAST_SHARED) return;
    LAST_SHARED = now;
    try { document.dispatchEvent(new CustomEvent("kscope:gpu-shared", { detail: { shared: now } })); }
    catch (e) { /* listener */ }
  }

  function fillRunSelect(sel, want) {
    if (!sel) return;
    const dflt = effectiveDefault();
    const keep = (want === undefined || want === null) ? sel.value : want;
    const why = dflt ? `Runs on the ${gpuName(dflt)} when it can load the cubin, otherwise on a GPU that can` : "";
    let html = `<option value=""${why ? ` title="${esc(why)}"` : ""}>default${dflt ? " (" + esc(gpuName(dflt)) + ")" : ""}</option>`;
    listedGpus(keep).forEach(g => {
      const info = gpuInfo(g);
      const off = g.selectable === false;
      html += `<option value="${esc(g.gpu_type)}"${off ? " disabled" : ""} ` +
        `title="${esc(off ? notSelectableWhy(g) : (g.display_name || g.gpu_type) + (info ? " — " + info : ""))}">${esc(gpuName(g.gpu_type))}</option>`;
    });
    sel.innerHTML = html;
    if (keep && Array.prototype.some.call(sel.options, o => o.value === keep && !o.disabled)) sel.value = keep;
  }

  const fmtSec = CAT.fmtSec;

  // Retained directly in boundary.js so tests/test_sides_ui_node.py can lift it standalone.
  function provHtml(ex, runner, timings, params) {
    ex = ex || {};
    const g = ex.gpu || {};
    const bits = [];
    bits.push(`<span class="prov-chip prov-runner" title="the execution boundary that ran this (transport ${esc(ex.transport || "mcp")})">` +
      `${esc(runner || "kernelbox-mcp")}</span>`);
    if (g.device_name || g.sm_arch) {
      const t = "the GPU that ACTUALLY executed" +
        (g.gpu_type_requested ? " (requested: " + g.gpu_type_requested + ")" : "") +
        (g.capability != null ? " · capability " + (Array.isArray(g.capability) ? g.capability.join(".") : String(g.capability)) : "");
      bits.push(`<span class="prov-chip prov-gpu" title="${esc(t)}">` +
        `${esc(ResultGpu.name(g.gpu_type_requested, g.device_name) || "?")}` +
        `${g.sm_arch ? " · " + esc(g.sm_arch) : ""}</span>`);
    }
    const ml = ex.mlop;
    if (ml && Array.isArray(ml.placed) && ml.placed.length) {
      const bufs = [], groups = new Set();
      for (const p of Array.isArray(params) ? params : []) {
        if (!p || p.kind !== "buffer") continue;
        const gr = p.pack && p.pack.group;
        if (gr == null) bufs.push(p);
        else if (!groups.has(gr)) { groups.add(gr); bufs.push(null); }
      }
      const named = (e) => {
        const p = e.kind === "out" ? bufs[e.index] : null;
        return p && p.name && p.place === e.place ? p.name : `${e.kind}${e.index}`;
      };
      const where = (e) => (e.side === 0 || e.side === 1 ? `side ${e.side}` : e.place);
      const sides = ml.placed.map((e) => `${named(e)} ${e.place}` + (e.side == null ? "" : ` (the driver reports side ${e.side})`)).join(", ");
      const face = ml.placed.length <= 3 ? ml.placed.map((e) => `${named(e)} ${where(e)}`).join(" · ") : `placed ${ml.placed.length}`;
      bits.push(`<span class="prov-chip prov-gpu" title="${esc("per-buffer die-side placement on CUDA locality domains — " + sides + " · the sides are the driver's read-back")}">` +
        `${esc(face)}</span>`);
    }
    if (ex.boundary)
      bits.push(`<span class="prov-chip prov-runner" title="${esc("the named boundary (KernelBox MCP server) this ran on" + (ex.endpoint ? " — " + ex.endpoint : ex.endpoint_id ? " — endpoint " + ex.endpoint_id : ""))}">@${esc(ex.boundary)}</span>`);
    const bar = (window.StageBar && timings) ? StageBar.html(timings) : "";
    const merged = !!bar && !!window.StageBar && StageBar.hasRemote(timings);
    const t = [];
    if (typeof ex.duration_s === "number") t.push(fmtSec(ex.duration_s) + " run");
    if (typeof ex.queue_wait_s === "number") t.push(fmtSec(ex.queue_wait_s) + " queue");
    if (t.length && !merged)
      bits.push(`<span class="prov-chip" title="worker duration + queue wait on the KernelBox server" data-tip="help">${esc(t.join(" · "))}</span>`);
    if (ex.submission_id)
      bits.push(`<span class="prov-chip prov-sub" title="this run's submission id on the KernelBox server">submission ${esc(String(ex.submission_id))}</span>`);
    return `<span class="prov">${bits.join("")}</span>` + (bar ? " " + bar : "");
  }

  const hintParts = (hint, ref) => CAT.hintParts(hint, ref);
  const hintText = (hint, ref) => CAT.hintText(hint, ref);
  const hintHtml = (hint, ref) => CAT.hintHtml(hint, ref, BP.hasPop(), esc);
  const preflightHtml = (p, then, ctx) => CAT.preflightHtml(p, then, ctx, { esc, gpuName, hasPop: BP.hasPop() });
  const movedHtml = (p, then, ctx) => CAT.movedHtml(p, then, ctx, esc);
  const failHtml = (p, then, ctx) => CAT.failHtml(p, then, ctx, { esc, gpuName, hasPop: BP.hasPop() });

  document.addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest(".bnd-rebuild, .bnd-planlink") : null;
    if (!b) return;
    const box = b.closest(".bnd-pre");
    const say = (t) => { const m = box && box.querySelector(".bnd-pre-msg"); if (m) m.textContent = t; };
    if (b.classList.contains("bnd-planlink")) {
      if (window.Panes && Panes.setPaneVisible) Panes.setPaneVisible("output", true);
      if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab("plan");
      return;
    }
    const arch = b.dataset.arch;
    let gt = b.dataset.gpu || null, then = b.dataset.then || null;
    if (COMPILE_ONLY) {
      if (canonArch(COMPILE_ONLY) !== canonArch(arch)) {
        say(`Compile only is on: every build targets ${COMPILE_ONLY}. Turn it off in the GPU chip to build for ${arch}.`);
        return;
      }
      gt = null; then = null;
    }
    const LE = window.LiveEdit;
    if (!LE || !LE.recompile || (LE.editable && !LE.editable())) { say("This kernel cannot be rebuilt here (no editable source)."); return; }
    if (LE.isBusy && LE.isBusy()) { say("A build is already running; press again when it lands."); return; }
    const label = b.textContent;
    b.disabled = true;
    KElapsed.show(b, `Rebuilding for ${esc(arch)}…`, true, performance.now());
    say("");
    let launch = null;
    try { launch = window.LaunchPanel && LaunchPanel.paramsOf ? LaunchPanel.paramsOf("build") : null; } catch (err) { launch = null; }
    Promise.resolve(LE.recompile({ gpuType: gt || undefined, then: then || undefined, launch, trigger: "rebuild for " + arch }))
      .then((r) => {
        if (!b.isConnected) return;
        b.disabled = false; b.textContent = label;
        if (r && r.ok === true) { say(`Built for ${arch}.` + (COMPILE_ONLY ? " Compile only is on, so nothing runs." : "")); return; }
        say(r ? "The build did not complete: " + (r.error || r.stage || "see the Source pane")
              : "Nothing was built (another build or a read-only kernel); see the Source pane.");
      }, (err) => { b.disabled = false; b.textContent = label; say("The build failed: " + String((err && err.message) || err)); });
  });

  document.addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest(".bnd-rebuild-mine") : null;
    if (!b) return;
    const box = b.closest(".bnd-pre");
    const say = (t) => { const m = box && box.querySelector(".bnd-pre-msg"); if (m) m.textContent = t; };
    const LE = window.LiveEdit;
    if (!LE || !LE.recompile || (LE.editable && !LE.editable())) { say("This kernel cannot be built here (no editable source)."); return; }
    if (LE.isBusy && LE.isBusy()) { say("A build is already running; press again when it lands."); return; }
    const label = b.textContent, then = b.dataset.then || null;
    b.disabled = true;
    KElapsed.show(b, "Building…", true, performance.now());
    say("");
    let launch = null;
    try { launch = window.LaunchPanel && LaunchPanel.paramsOf ? LaunchPanel.paramsOf("build") : null; } catch (err) { launch = null; }
    Promise.resolve(LE.recompile({ then: then || undefined, launch, trigger: "build after another build" }))
      .then((r) => {
        if (!b.isConnected) return;
        b.disabled = false; b.textContent = label;
        say(r && r.ok === true ? "Built your code." : r ? "The build did not complete: " + (r.error || r.stage || "see the Source pane")
          : "Nothing was built (another build or a read-only kernel); see the Source pane.");
      }, (err) => { b.disabled = false; b.textContent = label; say("The build failed: " + String((err && err.message) || err)); });
  });

  KSettings.on("server.defaultGpu", (v, origin) => {
    if (CPU || (origin !== "server" && origin !== "server-load")) return;
    const gt = v || null;
    if (gt === DEFAULT_GT) return;
    const before = DEFAULT_GT;
    DEFAULT_GT = gt;
    saveCache();
    if (OWN) return;
    notifyCatalog();
    renderCtl();
    if (origin === "server") announceGpu(before, gt);
  });

  KSettings.on("server.keepWarm", (v, origin) => {
    if (CPU || (origin !== "server" && origin !== "server-load")) return;
    KW_READY = true;
    if (KW_SAVING || OWN) return;
    renderCtl();
    if (origin === "server") { BP.resetWarmAt(); if (BP.isPopOpen()) BP.warmTick(); }
  });

  const SAVE_ROW = { "server.defaultBoundary": "bndWhere", "server.defaultGpu": "gpuDefault", "server.keepWarm": "bndKeepWarm" };
  document.addEventListener("kscope:server-setting-saved", (e) => {
    const id = SAVE_ROW[(e && e.detail || {}).id];
    if (id && SAVE_ERR && SAVE_ERR.id === id) { SAVE_ERR = null; renderCtl(); }
  });

  KSettings.on("server.compileOnly", (v, origin) => {
    if (CPU || (origin !== "server" && origin !== "server-load")) return;
    const next = v || null;
    if (next === COMPILE_ONLY) return;
    SETS.cancel();
    landCompileOnly(next);
  });

  KSettings.on("server.defaultBoundary", (v, origin) => {
    if (CPU || (origin !== "server" && origin !== "server-load")) return;
    if (origin === "server" && WHERE_SAVING) return;
    const b = v || null;
    if (b === DEFAULT_B) return;
    const before = effectiveDefault();
    DEFAULT_B = b;
    forgetBoundary();
    saveCache();
    renderCtl();
    notifyCatalog();
    const reload = origin === "server" ? KSettings.server.load().catch(() => null) : Promise.resolve();
    reload.then(() => refresh(true)).then(() => { if (origin === "server") announceGpu(before, effectiveDefault()); });
  });

  const GPU_NAME = /^[A-Za-z0-9][A-Za-z0-9_.:+!-]{0,63}$/;
  function ownCatalog(c) {
    const v = validCatalog(c);
    const list = (v ? v.gpus : []).filter((g) => g && typeof g.gpu_type === "string" && GPU_NAME.test(g.gpu_type))
      .slice(0, 64).map((g) => {
        const out = { gpu_type: g.gpu_type, sm_arch: canonArch(g.sm_arch) };
        if (g.selectable === false) out.selectable = false;
        if (typeof g.price_per_hour_usd === "number" && Number.isFinite(g.price_per_hour_usd)) {
          out.price_per_hour_usd = g.price_per_hour_usd;
          if (g.estimated === true) out.estimated = true;
        }
        return out;
      });
    const dflt = v && typeof v.default_gpu_type === "string" && list.some((g) => g.gpu_type === v.default_gpu_type)
      ? v.default_gpu_type : null;
    return dflt ? { gpus: list, default_gpu_type: dflt } : { gpus: list };
  }

  function syncOwn() {
    if (CPU) return;
    const K = window.KboxLink;
    const v = K && K.view ? K.view() : null;
    const c = K && K.ownCatalog ? K.ownCatalog() : null;
    const was = !!OWN;
    if (!!c !== was && SAVE_ERR) SAVE_ERR = null;
    if (!c) OWN = null;
    else {
      const pin = v && v.pinned && typeof v.pinned.sm_arch === "string" ? v.pinned : null;
      if (!(OWN && OWN.src === c && OWN.pinnedArch === (pin && pin.sm_arch))) {
        const base = ownCatalog(c);
        const catalog = !pin ? base : Object.assign({}, base, { gpus: base.gpus.filter(g => g && archAccepts(g.sm_arch, pin.sm_arch)) });
        if (catalog.default_gpu_type && !catalog.gpus.some(g => g.gpu_type === catalog.default_gpu_type)) delete catalog.default_gpu_type;
        const kept = Panes.lsGet(OWN_KEY, null) || (OWN && OWN.gpu_type);
        const labels = catalog.gpus.map(g => g && g.gpu_type);
        const open = (t) => typeof t === "string" && catalog.gpus.some(g => g.gpu_type === t && g.selectable !== false);
        const gt = open(newLabel(kept, labels)) ? kept : open(OWN_DEFAULT_GPU) ? OWN_DEFAULT_GPU
          : !pin ? null : open(pin.gpu_type) ? pin.gpu_type : catalog.gpus.find(g => open(g && g.gpu_type))?.gpu_type || null;
        OWN = { catalog, gpu_type: gt, src: c, pinned: pin, pinnedArch: pin && pin.sm_arch };
      }
    }
    const settled = !v || v.settled;
    if (settled && OWN_SETTLED && was !== !!OWN) {
      forgetBoundary();
      if (OWN) probing = false;
      else refresh(true);
    }
    if (settled) OWN_SETTLED = true;
    renderCtl();
    notifyCatalog();
    BP.paintSassLine();
    if (was !== !!OWN) noteShared();
  }
  document.addEventListener("kscope:kbox-gpu", syncOwn);

  BP.bind({
    CAT, esc, CHIP_HOST,
    get OWN() { return OWN; },
    get CPU() { return CPU; },
    get PROBE() { return PROBE; },
    get DEFAULT_B() { return DEFAULT_B; }, set DEFAULT_B(v) { DEFAULT_B = v; },
    get COMPILE_ONLY() { return COMPILE_ONLY; },
    get KW_READY() { return KW_READY; },
    get KW_SAVING() { return KW_SAVING; },
    get OWN_KW_ERR() { return OWN_KW_ERR; }, set OWN_KW_ERR(v) { OWN_KW_ERR = v; },
    get SAVE_ERR() { return SAVE_ERR; }, set SAVE_ERR(v) { SAVE_ERR = v; },
    get RUNS_ON_NOTE() { return RUNS_ON_NOTE; }, set RUNS_ON_NOTE(v) { RUNS_ON_NOTE = v; },
    get WHERE_SAVING() { return WHERE_SAVING; },
    get probing() { return probing; },
    get probeStartedAt() { return probeStartedAt; },
    compileOnlyOffered, effectiveBoundary, effectiveDefault, findBoundary, gpuName, includedGpu,
    nextBuild, canonArch, chipState, popWhy, sharedGpu, notifyCatalog, forgetBoundary, renderCtl,
    refresh, reprobe, noteWarmDefault, setCompileOnly, setKeepWarm, readKeepWarm, pickArch,
    kwReadOnly, ownState, ownView, ownWarmRow, ownWarmKw, ownKwSig,
  });
  BP.wireEvents();

  (async function init() {
    const c = Panes.lsGet(LS_KEY, null);
    if (c && validCatalog(c.catalog) && !(typeof c.at === "number" && Date.now() - c.at > CACHE_TTL_MS)) {
      CATALOG = validCatalog(c.catalog);
      DEFAULT_GT = c.gpu_type || null;
      CUR_B = c.boundary || null;
      WARM_DEFAULT = Number.isInteger(c.warm_default_s) ? c.warm_default_s : null;
    }
    renderCtl();
    notifyCatalog();
    ST = await Panes.probeStatus();
    if (!ST) {
      DORMANT = true;
      BP.closePop();
      if (HOST) HOST.innerHTML = "";
      if (CHIP_HOST && CHIP_HOST !== HOST) CHIP_HOST.innerHTML = "";
      return;
    }
    adopt();
  })();

  document.addEventListener("kscope:status", (e) => {
    if (!DORMANT || !e.detail) return;
    DORMANT = false; ST = e.detail; adopt();
  });

  function adopt() {
    const ex = ST.execution || {};
    if (Panes.cpuOnly && Panes.cpuOnly(ST) && !Panes.preview()) { startCpu(ex); return; }
    if (Array.isArray(ex.boundaries)) BOUNDARIES = ex.boundaries;
    if (ex.default_boundary !== undefined) DEFAULT_B = ex.default_boundary || null;
    if (CATALOG && (CUR_B || null) !== ((ex.boundary_name || DEFAULT_B) || null)) { CATALOG = null; CUR_B = null; }
    if (ex.gpu_type !== undefined) DEFAULT_GT = ex.gpu_type;
    if (Array.isArray(ex.compile_arches)) ARCHES = ex.compile_arches;
    if (Array.isArray(ex.cuda_only_arches)) CUDA_ONLY_ARCHES = ex.cuda_only_arches;
    if (typeof ex.cuda_only_reason === "string") CUDA_ONLY_REASON = ex.cuda_only_reason;
    if (ex.compile_only_arch !== undefined) COMPILE_ONLY = ex.compile_only_arch || null;
    renderCtl();
    notifyCatalog();
    syncOwn();
    refresh(false);
  }

  function startCpu(ex) {
    CPU = true;
    TARGETS = (Array.isArray(ex.build_targets) ? ex.build_targets : []).filter((t) =>
      t && typeof t.gpu_type === "string" && t.gpu_type && typeof t.sm_arch === "string");
    // Compiler targets have no GPU to run on. Keep them out of the execution catalog.
    CATALOG = { gpus: TARGETS.filter((t) => !t.arch_only)
      .map((t) => ({ gpu_type: t.gpu_type, sm_arch: t.sm_arch })) };
    PROBE = null; DEFAULT_GT = null; COMPILE_ONLY = null; ARCHES = []; BOUNDARIES = []; DEFAULT_B = null;
    // A CPU target can have full ISA data even when it has no GPU in the catalog.
    CUDA_ONLY_ARCHES = Array.isArray(ex.cuda_only_arches) ? ex.cuda_only_arches : [];
    if (typeof ex.cuda_only_reason === "string") CUDA_ONLY_REASON = ex.cuda_only_reason;
    probing = false;
    const has = (gt) => TARGETS.some((t) => t.gpu_type === gt);
    const kept = Panes.lsGet(BUILD_FOR_KEY, null);
    const own = canonArch(ST && ST.arch);
    const mine = own ? TARGETS.find((t) => canonArch(t.sm_arch) === own) : null;
    BUILD_FOR = has(kept) ? kept : mine ? mine.gpu_type : (TARGETS[0] ? TARGETS[0].gpu_type : null);
    renderCtl();
    notifyCatalog();
  }

  window.Boundary = {
    catalog: () => cat(),
    pendingCatalog: () => probeOut?.live() ? probeOut.reply : null,
    state: () => ({
      configured: CPU ? false : PROBE ? (PROBE.ok === true || PROBE.stage !== "mcp-config") : null,
      gpus: gpus().length,
      defaultGpuType: effectiveDefault(),
      boundary: effectiveBoundary(),
    }),
    defaultGpuType: effectiveDefault,
    // a CPU-only server: its catalog lists its compile targets, never a GPU that runs anything (staleness.js elsewhere)
    cpuOnly: () => CPU,
    buildFor: () => (CPU ? BUILD_FOR : null),
    buildTargets: () => (CPU ? TARGETS.map((t) => Object.assign({}, t)) : []),
    compileOnly: () => (CPU ? cpuCompileArch() : COMPILE_ONLY),
    // the person's compile-only arch, "" for off: the GPU chip's choice and the SM picker beside Build (liveedit.js)
    compileOnlyOffered, setCompileOnly: (v) => setCompileOnly(v, null),
    profileUnavailable, sharedGpu,
    ownKbox: () => !!OWN,
    ownGpu: () => (OWN ? effectiveDefault() : null),
    archLoads: (gpuArch, buildArch) => archAccepts(gpuArch, buildArch),
    cudaOnlyReason,
    compileArches: () => ARCHES.slice(),
    boundaries: () => BOUNDARIES,
    boundary: effectiveBoundary,
    gpuForArch, buildGpu, resolveRunGpu, archAccepts, archOfGpu, canonArch, nextBuild, gpuName, boardName,
    onlyGpu: () => { const g = onlyGpu(); return g ? g.gpu_type : null; },
    gpuInfo: (gt) => gpuInfo(findGpu(gt)),
    gpuRow: (gt) => findGpu(gt),
    warmDefaultS, fillRunSelect,
    gpus: () => listedGpus(shownGpu()).slice(),
    setGpu: (v) => setDefault(v, null),
    onCatalog: (cb) => { catalogCbs.push(cb); if (cat()) { try { cb(cat()); } catch (e) { /* cb */ } } },
    provHtml, failHtml, hintHtml, hintText, preflightHtml, movedHtml, refresh,
    gpuLimitCut: CAT.gpuLimitCut, gpuLimitHtml: (p, attrs) => CAT.gpuLimitHtml(p, esc, attrs),
  };
})();
