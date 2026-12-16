"use strict";
// SM Latency Timeline. SassPipe owns the model, settings and selected section.
// All row indices below are local to the answer until mapped to the SASS listing.
(function () {
  const esc = Panes.esc;
  const C = { crit: "var(--c539bf5)", bar: "var(--c46617f)" };
  const CAP = 500;
  const CAVEAT = "Issue cycles are modeled from the listing and timing law. Global loads use a fixed latency for each width. The bars show one warp.";
  const HINT = "Hover a row for timing and blockers. Click to pin.";
  const MEM = "sass.pipe.memCycles", HIDES = "sass.pipe.bankStallHides";
  const fmt = n => n.toLocaleString("en-US");
  let CUR = null, lastW = 0, started = performance.now();
  let marked = null, sassMark = null;

  function register() {
    Panes.registerPane("lat", {
      title: "SM Latency Timeline", el: $("latPane"),
      weight: 1.15, order: 5, zone: "main", minWidth: 200, defaultVisible: false, advanced: true,
    });
    Panes.registerPinResolver(t => {
      const row = t.closest?.("#lat .latrow[data-i]");
      if (!row || !CUR) return null;
      const ai = +row.dataset.i, ins = CUR.insns[ai];
      const source = CUR.live || (!OVERRIDE && CUR.fn === AppLive.func?.());
      const key = source && ins.part == null && ins.file != null && ins.line != null ? ins.file + ":" + ins.line : null;
      return {
        el: row, isPart: false,
        apply(pick) {
          if (source && ins.part != null)
            Panes.highlightPart(ins.part, { force: true, scroll: false, from: "sass", pick: !!pick, still: !pick });
          else if (key) AppLive.lightLine(key, pick ? { pick: true } : { still: true });
          select(row, false, !pick);
        },
        unmark() {
          clear();
          if (key) AppLive.lightLine(null);
        },
      };
    });
    Panes.onHoverReset(clear);
    document.addEventListener("sass-row-hover", ({detail}) => {
      if (!CUR?.live || Panes.pinActive()) return;
      const ai = detail.row ?? detail.selected;
      mark(ai == null ? null : $("lat").querySelector('.latrow[data-i="' + ai + '"]'));
    });
    new ResizeObserver(() => {
      const w = $("lat").clientWidth;
      if (w && Math.abs(w - lastW) > 24) render();
    }).observe($("lat"));
    for (const id of [MEM, HIDES, "ui.scale", "ui.chromeScale", "lat.fontDelta"])
      if (KSettings.spec(id)) KSettings.on(id, render);
    document.addEventListener("kscope:sass-pipe", ({detail}) => {
      if (CUR && !detail.head && (CUR.entry?.key === detail.key || CUR.live && CUR.warps === 1 && CUR.entry?.st === "ok" && !SassPipe.entry())) render();
    });
    document.addEventListener("kscope:sass-pipe-open", render);
    document.addEventListener("kscope:sass-pick", () => { if (SassSection.state()) render(); });
    SassCols.onPlan(() => { if (CUR && SassFlow.current()?.flow === CUR.flow && !CUR.live) render(); });
  }

  const kernelOf = data => window.AppLive?.artifact?.()?.file ?? data?.kernel;
  function setFunction(DATA, fn) {
    if (CUR?.DATA !== DATA) started = performance.now();
    clear();
    const F = OVERRIDE?.fn === fn && OVERRIDE?.data === DATA ? OVERRIDE.sections : DATA?.functions?.[fn];
    const prev = CUR;
    CUR = null;
    const active = !!(F?.flow?.blocks?.length && Array.isArray(F.flow.rw));
    titleNote(active);
    if (active) {
      const same = prev?.flow === F.flow;
      CUR = { DATA, kernel: kernelOf(DATA), fn, arch: DATA.arch, flow: F.flow, insns: SassTail.rows(F.split_insns || [], F.flow),
        block: same ? prev.block : -1, warps: same ? prev.warps : 1, wave: !!prev?.wave };
      render();
    } else {
      const late = F && AppLive.sectionDeferred?.("flow");
      $("latCtl").replaceChildren();
      empty(late ? "fetching SASS flow data…" : F ? "this function has no latency data because its SASS flow is missing" : "no function selected", late);
    }
    paintStale();
  }

  function empty(msg, busy = false) {
    $("lat").innerHTML = '<div class="lat-empty">' + KElapsed.message(esc(msg), busy, started) + '</div>';
  }

  function titleNote(active) {
    const t = document.querySelector("#latPane .pane-title");
    if (!t) return;
    const d = active ? CAVEAT : "";
    if (t.hasAttribute("data-kstip")) {
      if (t.getAttribute("data-kstip") === d) return;
      if (d) t.setAttribute("data-kstip", d); else t.removeAttribute("data-kstip");
      if (window.KTooltips && KTooltips.hide) KTooltips.hide();
    } else if (d) { if (t.title !== d) t.title = d; } else t.removeAttribute("title");
  }

  let STALE = null, OVERRIDE = null;
  function markStale(fn, note, action, patch) {
    // A repeat read of the same patch is a repaint. A recompute failure is a new occurrence.
    const kernel = kernelOf(CUR?.DATA);
    if (patch != null && STALE?.patch === patch && STALE.kernel === kernel && STALE.fn === fn) return;
    STALE = fn ? { kernel, fn, note, action: action || null, patch } : null;
    dropOverride();
    paintStale();
  }
  function clearStale() { STALE = null; dropOverride(); paintStale(); }
  function dropOverride() {
    const o = OVERRIDE; OVERRIDE = null;
    if (o && CUR && CUR.fn === o.fn && CUR.DATA) setFunction(CUR.DATA, CUR.fn);
  }
  function setRecomputed(fn, sections, label) {
    const data = CUR && CUR.DATA;
    OVERRIDE = fn && sections && data ? { fn, sections, label: label || null, data } : null;
    STALE = null;
    if (OVERRIDE && CUR.fn === fn) setFunction(data, fn);
    else paintStale();
  }
  function paintStale() {
    let b = $("latStale");
    const stale = STALE && !STALE.dismissed && CUR && CUR.kernel === STALE.kernel && CUR.fn === STALE.fn;
    const fresh = !stale && OVERRIDE && OVERRIDE.label && CUR && CUR.DATA === OVERRIDE.data && CUR.fn === OVERRIDE.fn;
    if (!stale && !fresh) { if (b) b.remove(); return; }
    if (!b) {
      const pane = $("latPane"), body = $("lat");
      if (!pane) return;
      b = document.createElement("div");
      b.id = "latStale";
      b.className = "lat-stale";
      (body && body.parentNode === pane) ? pane.insertBefore(b, body) : pane.appendChild(b);
    }
    b.style.cssText = "margin:4px 0 6px;padding:4px 8px;font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));" +
      "border-radius:6px;" + (stale
        ? "border:1px solid color-mix(in srgb, var(--warn2) 40%, transparent);background:color-mix(in srgb, var(--warn2) 6%, transparent);color:var(--warn2)"
        : "border:1px solid color-mix(in srgb, var(--ok) 40%, transparent);background:color-mix(in srgb, var(--ok) 6%, transparent);color:var(--ok)");
    b.textContent = stale ? "\u26a0 " + STALE.note : "\u2713 " + OVERRIDE.label;
    if (stale && STALE.action && STALE.action.run) {
      const btn = document.createElement("button");
      btn.dataset.waitLabel = "recomputing";
      btn.textContent = STALE.action.label || "recompute";
      btn.style.cssText = "margin-left:8px;font:inherit;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));" +
        "color:var(--warn2);background:none;border:1px solid color-mix(in srgb, var(--warn2) 40%, transparent);border-radius:5px;padding:0 6px;cursor:pointer";
      const action = STALE.action;
      btn.onclick = async () => {
        const keyed = document.activeElement === btn;
        btn.disabled = true; KElapsed.show(btn, "recomputing…", true, performance.now());
        if (keyed) window.KFocus?.rest(b);
        try { await action.run(); } finally {
          if (btn.isConnected) { btn.disabled = false; btn.textContent = action.label || "recompute"; }
          if (keyed && (document.activeElement === b || document.activeElement === document.body)) {
            const next = $("latStale")?.querySelector("button:enabled");
            if (next) next.focus({preventScroll: true});
            else if (!b.isConnected) window.KFocus?.rest($("latPane"));
          }
        }
      };
      b.appendChild(btn);
    }
    if (stale) {
      b.style.paddingRight = "32px";
      PanesBase.addDismiss(b, () => { STALE.dismissed = true; paintStale(); });
    }
  }

  function niceStep(raw) {
    const p = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1))));
    for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
    return 10 * p;
  }
  function render() {
    if (CUR) Panes.paintWhenShown("latency", $("latPane"), paint);
  }

  function paint() {
    if (!CUR) return;
    const c = SassFlow.current();
    CUR.live = c?.flow === CUR.flow;
    if (CUR.live) CUR.insns = c.insns;
    // A detached listing (including a recomputed cubin) must never borrow another listing's answer.
    const e = (CUR.live && CUR.warps === 1 && SassPipe.entry()) ||
      SassPipe.demand(CUR.flow, CUR.insns, { timeline: true, arch: CUR.arch, fn: CUR.fn, warps: CUR.warps });
    if (CUR.entry !== e) {
      if (CUR.entry && String(CUR.entry.req?.section) !== String(e.req?.section)) CUR.block = -1;
      CUR.entry = e;
      started = performance.now();
    }
    lastW = $("lat").clientWidth;
    const m = e.st === "ok" ? SassPipeModel.model(e) : null;
    controls(m);
    if (!m) return empty(e.st === "wait" ? "loading SM Latency Model…" :
      [e.err?.error || "SM Latency Model unavailable", e.err?.hint].filter(Boolean).join(". "), e.st === "wait");
    const R = m.R, base = R.section?.lo || 0;
    const [first, last] = R.blocks[CUR.block] || [0, R.n - 1];
    const indices = m.ord.filter(i => i >= first && i <= last && !(R.flags[i] & SassPipeModel.F_UNREACHABLE));
    if (!indices.length) return empty("No issued instructions in this block.");
    const mw = R.mw;
    const cap = indices.length > CAP ? '<button class="lat-cap lat-showall">' +
      (CUR.all ? 'Collapse' : 'Show all ' + fmt(indices.length)) + '</button>' : '';
    $("lat").innerHTML = `
      <div class="lat-head">
        <span class="lat-badge">${esc(R.arch)} · ${esc(R.calibration)} law · ${R.mem_cycles} cy load</span>
        ${mw ? '<span class="lat-badge">' + mw.warps + ' warps per SMSP · SM span ' + fmt(mw.span) + ' cy</span>' : ''}
        ${cap}
        <span class="lat-cannot" title="${esc(CAVEAT)}">ℹ Model limits</span>
        <span class="lat-cannot" title="Blocks retain the issue cycles and dependencies of the modeled listing.">${R.section ? 'Section from #' + (base + 1) : 'Whole listing'}</span>
      </div>
      <div class="lat-legend"><span class="lat-lg lat-lg-crit">issue</span>
        <span class="lat-lg lat-lg-stall">issue gap</span><span class="lat-lg lat-lg-wait">blocked</span>
        <span>Busy bars use pipe colors</span><span class="lat-lg lat-lg-fly">ready · W/R release</span></div>
      <div class="lat-svgwrap">${chart(m, CUR.all ? indices : indices.slice(0, CAP))}</div>
      <div class="lat-detail" id="latDetail">${HINT}</div>`;
    const more = $("lat").querySelector(".lat-showall");
    if (more) more.onclick = () => { CUR.all = !CUR.all; render(); };
    const svg = $("lat").querySelector("svg");
    svg.onmouseover = ev => {
      const row = ev.target.closest(".latrow");
      if (row && !Panes.pinActive()) select(row, true);
    };
    $("lat").onmouseleave = () => {
      if (Panes.pinActive()) return;
      clear();
      Panes.highlightPart(null, {from: "sass"});
    };
  }

  function controls(m) {
    const ctl = $("latCtl"), focus = ctl.contains(document.activeElement) && document.activeElement.id;
    const button = (key, value, label, on, tip, cls) =>
      `<button id="lat-${key}-${value}" class="${cls}${on ? ' on' : ''}" aria-pressed="${on}" data-${key}="${value}" title="${esc(tip)}">${label}</button>`;
    const mem = SassPipe.memWanted();
    const preset = SassPipe.memPresets.map(({cy, label}) =>
      button("lvl", cy, cy, cy === mem, "WHAT-IF: memory_global @ " + label + " (" + cy + " cycles)", "lat-lvlbtn whatif"));
    const modes = ["block", "wave"].map(mode => button("m", mode, mode, CUR.wave === (mode === "wave"),
      mode === "wave" ? "Separate result and read release lanes" : "Compact issue and readiness bars", "lat-modebtn"));
    // the multi-warp walk runs on sm_120a only (pipemodel.MW_ARCHES), so plain sm_120 offers no warps
    const warps = /^sm_?120a$/.test(CUR.arch) ? [1, 4, 8].map(w =>
      button("w", w, w + "w", w === CUR.warps, "Warps per SMSP for the SM span", "lat-lvlbtn")).join("") : "";
    ctl.innerHTML = '<span class="lat-modes">' + modes.join("") + '</span><span class="lat-lvls">load cy ' +
      preset.join("") + '</span>' + button("hide", 1, "stall hides", SassPipe.hidesWanted(),
        "Let bank reads drain during stalls", "lat-lvlbtn") + warps + (m ? blockMenu(m) : "");
    ctl.onclick = ev => {
      const b = ev.target.closest("button")?.dataset;
      if (!b) return;
      if (b.lvl) return KSettings.set(MEM, +b.lvl);
      if (b.hide) return KSettings.set(HIDES, !SassPipe.hidesWanted());
      if (b.m) CUR.wave = b.m === "wave";
      if (b.w) CUR.warps = +b.w;
      render();
    };
    if ($("latBlock")) $("latBlock").onchange = ev => { CUR.block = +ev.target.value; CUR.all = false; render(); };
    if (focus) $(focus)?.focus({preventScroll: true});
  }

  function blockMenu(m) {
    const R = m.R;
    const span = ([lo, hi]) => {
      while (lo <= hi && (R.t[lo] < 0 || R.flags[lo] & SassPipeModel.F_UNREACHABLE)) lo++;
      while (hi >= lo && (R.t[hi] < 0 || R.flags[hi] & SassPipeModel.F_UNREACHABLE)) hi--;
      return lo > hi ? null : R.t[hi] - R.t[lo];
    };
    const option = (i, label, cycles) => `<option value="${i}"${i === CUR.block ? " selected" : ""}>${label} — ${fmt(cycles ?? 0)} cy</option>`;
    const spans = R.blocks.map(span);
    let ids = spans.flatMap((cy, i) => cy == null ? [] : [i]);
    const timed = ids.length;
    if (timed > CAP) {
      ids = ids.sort((a, b) => spans[b] - spans[a]).slice(0, CAP);
      if (CUR.block >= 0 && spans[CUR.block] != null && !ids.includes(CUR.block)) ids.push(CUR.block);  // the chart's block stays named
      ids.sort((a, b) => a - b);
    }
    const omitted = timed - ids.length;
    // R.blocks count from the modeled section; the label is the flow's block id, as the SASS pane names it
    const base = R.section?.lo || 0, flowId = new Map((CUR.flow.blocks || []).map(b => [b.first, b.id]));
    return '<select id="latBlock" aria-label="Block by issue span">' + option(-1, "All blocks", span([0, R.n - 1])) +
      ids.map(i => option(i, "B" + (flowId.get(base + R.blocks[i][0]) ?? i), spans[i])).join("") +
      (omitted > 0 ? `<option disabled>${fmt(omitted)} shorter blocks not listed</option>` : "") + "</select>";
  }

  function chart(m, ids) {
    const M = SassPipeModel, R = m.R, gaps = M.issueGaps(m);
    // the row issued before each: its gap is the bar that ends at this row's issue
    const before = new Map(gaps.next.flatMap((q, p) => q >= 0 ? [[q, p]] : []));
    const scale = parseFloat(getComputedStyle($("lat")).getPropertyValue("--chrome-scale")) || 1;
    const W = Math.max(380, lastW / scale - 16), rowH = CUR.wave ? 28 : 20, H = 22 + ids.length * rowH;
    const left = 224, start = R.t[ids[0]];
    let end = start + 1;
    for (const i of ids) end = Math.max(end, R.t[i] + Math.max(1, R.busy[i], R.lat[i], R.rrel[i]),
      M.wbRelease(m, i) ?? 0, M.rbRelease(m, i) ?? 0);
    const x = t => left + (W - left - 10) * (t - start) / (end - start);
    const step = niceStep((end - start) * 65 / (W - left));
    let s = `<svg width="${W * scale}" height="${H * scale}" viewBox="0 0 ${W} ${H}" style="--chrome-scale:1;--chrome-floor:10px" class="lat-svg" role="img" aria-label="Modeled issue cycles">
      <text class="lat-ax" x="4" y="12">row · opcode</text><text class="lat-ax" x="100" y="12">pipe</text>
      <text class="lat-ax" x="165" y="12">issue cy</text>`;
    for (let t = start; t < end; t += step)
      s += `<path d="M${x(t)} 16V${H}" style="stroke:var(--chip)"/><text class="lat-ax" x="${x(t)}" y="12">${t}</text>`;
    ids.forEach((i, k) => {
      const t = R.t[i], y = 19 + k * rowH, color = M.colOf(m, i), bank = M.bankCyc(R, i);
      const rect = (a, b, dy, h, fill, cls) =>
        `<rect class="${cls}" x="${x(a)}" y="${y + dy}" width="${Math.max(1.5, x(b) - x(a))}" height="${h}" style="fill:${fill}"/>`;
      const why = M.bindName(m, i);
      const ai = SassPipePlay.rowOfIdx(i, CUR.insns, R.section?.lo ?? 0);
      s += `<g class="latrow${CUR.wave ? ' lat-wrow' : ''}" data-idx="${i}" ${ai == null ? '' : 'data-i="' + ai + '"'}>
        <text class="lat-lbl" x="4" y="${y + 10}">${M.rowNo(i)} ${esc(M.opName(m, i).slice(0, 9))}</text>
        <text class="lat-cyc" x="100" y="${y + 10}" style="fill:${color}">${esc(M.pipeShort(m, i).slice(0, 10))}</text>
        <text class="lat-cyc" x="215" y="${y + 10}" text-anchor="end">${M.tMark(m, i)}${t}</text>`;
      const p = before.get(i);
      if (t > start && p != null && gaps.gap[p] > 0) {
        const a = Math.max(start, R.t[p]);
        s += rect(a, t, 5, 3, gaps.waited[p] ? "var(--warn)" : C.bar, "lat-gap");
        if (x(t) - x(a) > 32) s += `<text class="lat-sbtxt" x="${x(a)}" y="${y + 4}">${why}</text>`;
      }
      if (R.busy[i] > 0) s += rect(t, t + R.busy[i], 3, 8, color, "lat-busy");
      s += rect(t, t, 1, 12, C.crit, "lat-issue");
      if (R.lat[i] >= 0) s += rect(t, t + R.lat[i], 14, 2, "var(--purple)", "lat-ready");
      if (CUR.wave && R.rrel[i] >= 0) s += rect(t, t + R.rrel[i], 21, 2, "var(--muted)", "lat-read");
      for (const [b, at, dy, tag] of [[R.wb[i], M.wbRelease(m, i), 15, "W"], [R.rb[i], M.rbRelease(m, i), CUR.wave ? 22 : 11, "R"]])
        if (b < 6 && at != null) s += `<circle class="lat-release" cx="${x(at)}" cy="${y + dy}" r="2.5" style="fill:var(--purple)"><title>${tag} SB${b} @ ${at}</title></circle>`;
      if (bank > 0) s += `<circle cx="94" cy="${y + 7}" r="3" style="fill:var(--bad)"/>`;
      s += `<rect class="lat-hoverrect" width="${W}" height="${rowH}" y="${y}"/></g>`;
    });
    return s + "</svg>";
  }

  function mark(row) {
    marked?.classList.remove("lat-mark");
    marked = row;
    marked?.classList.add("lat-mark");
  }
  function clear() {
    mark(null);
    sassMark?.classList.remove("lat-hl");
    sassMark = null;
    if ($("latDetail")) $("latDetail").textContent = HINT;
  }
  function select(row, hover, still = false) {
    if (!row.isConnected || !CUR || CUR.entry.st !== "ok") return;
    clear();
    mark(row);
    const M = SassPipeModel, m = M.model(CUR.entry), R = m.R, i = +row.dataset.idx;
    const ai = row.dataset.i == null ? null : +row.dataset.i, ins = CUR.insns[ai];
    const why = M.whyOf(m, i), tip = SassPipe.bankTip(R, i) || M.bankWhyUnknown(R, i);
    const units = [M.unitId(m, i), M.unit2Id(m, i)].filter(Boolean).join(" + ");
    const cy = n => n >= 0 ? n : "?";
    const bits = [
      `<b>${M.rowNo(i)}</b> <code>${esc(ins?.sass || M.opName(m, i))}</code>`,
      `issue <b>${M.tMark(m, i)}${R.t[i]}</b> · stall ${R.stall[i]}`,
      `${esc(M.pipeShort(m, i))} ${esc(units)} busy ${R.busy[i] > 0 ? R.busy[i] : "?"} cy`,  // busy 0: unknown
      `result +${cy(R.lat[i])} · read +${cy(R.rrel[i])} cy`,
      `${M.bindName(m, i)} · ${esc(why.long || why.text)}`,
      `<span class="lat-flag" title="${esc(tip || "")}">bank ${M.bankCyc(R, i) ?? "?"} cy</span>`,
    ];
    for (const [b, at, tag] of [[R.wb[i], M.wbRelease(m, i), "W"], [R.rb[i], M.rbRelease(m, i), "R"]])
      if (b < 6) bits.push(`${tag} SB${b} @ ${tag === "R" && R.flags[i] & M.F_RREL_BOUND ? "≤" : ""}${at ?? "?"}`);
    if (why.idx != null) bits.push(`<button class="lat-setter">Go to ${M.rowNo(why.idx)}</button>`);
    const d = $("latDetail");
    d.innerHTML = bits.join(" · ");
    const link = d.querySelector(".lat-setter");
    if (link) link.onclick = () => {
      Panes.unpin();
      CUR.block = -1;
      CUR.all = true;
      render();
      const target = $("lat").querySelector(`.latrow[data-idx="${why.idx}"]`);
      if (target) { target.scrollIntoView({block: "nearest"}); select(target, false); }
    };
    if (ai == null || !CUR.live) return;
    const follows = !still && (hover ? Panes.jumpOnHover("sass") : Panes.jumpFollows("sass"));
    sassMark = follows ? Panes.rowFor("#sass", ai) : document.querySelector(`#sass .row[data-i="${ai}"]`);
    sassMark?.classList.add("lat-hl");
    if (follows && sassMark) Panes.scrollIntoBand($("sassPane"), [sassMark]);
    if (hover && follows) Panes.highlightPart(ins?.part ?? null, {from: "sass"});
    if (!SassPipe.isOpen()) return;
    const state = SassPipe.state();
    if (!hover || !state.locked && !SassPipe.playing()) {
      SassPipe.hoverRow(ai);
      SassPipe.setT(R.t[i]);
    }
  }

  if (typeof document !== "undefined")
    document.addEventListener("kscope:subject", (e) => {
      const d = e && e.detail;
      if (!d || d.phase === "prepare") return;
      const a = window.AppLive && AppLive.artifact && AppLive.artifact();
      setFunction(a && d.func ? a.data : null, d.func || null);
    });

  window.LatView = { register, setFunction, markStale, clearStale, setRecomputed };
})();
