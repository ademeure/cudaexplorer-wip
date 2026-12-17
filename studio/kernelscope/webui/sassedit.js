"use strict";
// Verified SASS history, whole-kernel optimization and runtime comparison orchestrator for live artifacts.
// Split parts: sassedit_ktime.js (SassEditKtime), sassedit_sasstrace.js (SassEditSassTrace), sassedit_press.js (SassEditPress).

(function () {
  const $ = (id) => document.getElementById(id);
  const esc = Panes.esc;
  const hex = Panes.hex;

  let DATA = null, LIVE = false, NAME = null;
  let P = null;
  let HELD_CHIP = "";
  let SERVES_BLOCKS = null;
  let FETCHING = 0;
  let PGEN = 0;
  let kernelEpoch = 0;
  const READS = Panes.latest();
  const HISTORY_KEYS = new Set(["stack", "patches", "active_patch", "history", "sass_blocks"]);
  let busy = false;
  let busyName = null;

  // Optimize's options live in the dialog that "optimize" opens: no flag inline or in the reported case's small menu, but every
  // option optimize has, each with what it does and when to use it. The switches are
  // rsi_core.optimize_features, served in /api/status arch_support.kbox_reschedule.features; the other options are
  // the other keys of POST /api/kbox_reschedule (serve/kbox_resched.py). A switch, the preset, search effort and register budget stay as
  // set for this page; force holds for the next request on the kernel it was ticked on; a row range belongs to one
  // kernel's function. The Source pane's "Optimize this block" (inlinewords.js) sends the switches too (optAsked).
  const OPT_FLIPPED = {};
  const optStatus = () => window.UICaps?.status?.();
  const publicServe = () => !!optStatus()?.public;
  const PUBLIC_TIP = "This action uses too much CPU for the public site.";
  const PUBLIC_REGS_TIP = "The public site does not rename registers.";
  const searchEffort = () => publicServe() || MORE.sched === "hardware" ? "" : MORE.effort;
  const optTable = () => {
    const t = optStatus()?.arch_support?.kbox_reschedule?.features;
    return Array.isArray(t) ? t : [];
  };
  const optOn = (f) => !publicServe() && (f.name in OPT_FLIPPED ? OPT_FLIPPED[f.name] : !!f.default);
  // Public requests explicitly turn off every switch, including any whose default is already off.
  function optAsked() {
    const out = {}, limited = publicServe();
    for (const f of optTable()) {
      const on = optOn(f);
      if (limited || on !== !!f.default) out[f.name] = on;
    }
    return out;
  }
  // Force is an option of one optimize request: the next request takes it, and it holds for the kernel it was ticked on.
  let FORCE_FOR = null;
  const forceOn = () => FORCE_FOR !== null && FORCE_FOR === NAME;
  // "" is the default of each: the serve's own preset (Settings, Stall & Scoreboard Scheduling), and the register budget that
  // keeps the kernel's warps per SM.
  const defaults = () => ({ sched: "", regcount: "", effort: "balanced" });
  const localDefaults = () => ({ latency: true, banks: true, scoreboards: false, coalesce: false });
  let MORE = defaults(), LOCAL = localDefaults();
  const needsReorder = k => k === "latency" || k === "coalesce";
  const localCategories = () => Object.keys(LOCAL).filter(k =>
    LOCAL[k] && (!needsReorder(k) || optAsked().reorder !== false));
  let RANGE = null;            // { name, fn, from, to }: a row range as typed, for one kernel's function
  const rangeHere = () => (RANGE && RANGE.name === NAME && RANGE.fn === FUNC() ? RANGE : null);
  // Only the whole-kernel optimizer offers hardware alongside the saved presets.
  const PRESETS = [
    ["nvidia_mimicry", "NVIDIA mimicry", "Start with NVIDIA’s prediction and raise short stalls.",
     "Start with the stalls NVIDIA’s compiler would choose. Raise them only to meet dependency minimums."],
    ["conservative", "conservative", "Respect NVIDIA’s shortest observed dependency waits.",
     "Use NVIDIA’s shortest observed wait for each dependency. Unseen pairs wait for full result latency. " +
     "This also paces FP64 instructions on sm_103a and sm_120a."],
    ["conservative_edits", "conservative edits", "Conservative timing, separate compiler checks.",
     "Use conservative timing. Verification can set aside findings on unchanged compiler code. " +
     "Only text edits label findings as yours or the compiler’s."],
    ["exact", "exact (unverified)", "Use the raw prediction without minimum stalls.",
     "Skip minimum waits to match NVIDIA’s control words more closely. New pairs may wait too few cycles. " +
     "The patch stays unverified."],
    ["hardware", "hardware", "Space rows closer than NVIDIA where silicon measurements allow.",
     "Use silicon measurements to space some rows closer than NVIDIA does. Leave Rows empty for the whole kernel. " +
     "The schedule stays unverified."],
  ];
  const presetName = (v) => (PRESETS.find((p) => p[0] === v) || [v, v])[1];
  // The presets this public serve refuses for their CPU cost: the serve's own list (page_surface.PUBLIC_REFUSED_SCHED),
  // so one switch there decides both the refusal and what the page greys. The list is empty today.
  const PUBLIC_SCHED_TIP = "This preset takes more CPU than this public site allows.";
  const refusedHere = (v) => publicServe() &&
    (optStatus()?.arch_support?.kbox_reschedule?.public_refused_sched || []).includes(v);
  // The saved default, which a request that names no preset runs: Settings' edit.schedPreset, else the serve's own
  // ("" before the settings load). The stored value is read first, so a change made from the dialog shows at once.
  function servePreset() {
    try {
      const saved = window.KSettings && KSettings.get ? String(KSettings.get("edit.schedPreset") || "") : "";
      if (saved) return saved;
      const last = window.KSettings && KSettings.server && KSettings.server.last && KSettings.server.last();
      return String((last && last.sched_default_effective && last.sched_default_effective.preset) || "");
    } catch (e) { return ""; }
  }
  // The preset select's first choice is the saved default, named on its own line under the select (inside the choice it
  // was cut off at 1440 px). It is drawn again when that default changes.
  function paintSchedChoices() {
    const serve = servePreset();
    if (refusedHere(MORE.sched)) MORE.sched = "";
    dlgEl("seOdSched").innerHTML = `<option value="">Saved default</option>` +
      PRESETS.map(([v, label, , tip]) => refusedHere(v)
        ? `<option value="${v}" disabled title="${esc(PUBLIC_SCHED_TIP)}">${esc(label)} (not on this public site)</option>`
        : `<option value="${v}" title="${esc(tip)}">${esc(label)}</option>`).join("");
    dlgEl("seOdSaved").textContent = serve ? "Saved: " + presetName(serve) : "";
    // A serve that keeps no shared settings shows no scheduling row, so the link would open Settings at nothing.
    const row = window.KSettings && KSettings.spec && KSettings.spec("edit.schedPreset");
    dlgEl("seOdSchedSaved").hidden = !(row && KSettings.visible && KSettings.visible(row));
    dlgEl("seOdSched").value = MORE.sched;
    paintPresetHelp();
  }
  function paintPresetHelp() {
    const picked = MORE.sched || servePreset();
    dlgEl("seOdSchedWhat").innerHTML = PRESETS.map(([v, label, line, tip]) => refusedHere(v)
      ? `<span class="se-od-preset se-od-off" tabindex="0" data-tip="help" title="${esc(PUBLIC_SCHED_TIP)}">` +
        `<b>${esc(label)}</b> · Not on this public site.</span>`
      : `<span class="se-od-preset" tabindex="0" data-tip="help" title="${esc(tip)}"` +
        (v === picked ? ' aria-current="true"' : "") + `><b>${esc(label)}</b> · ${esc(line)}</span>`).join("");
  }
  // When to change each switch. A switch the table gains later shows its own sentence alone.
  const SWITCH_WHEN = {
    reorder: "Turn it off to refill a row range in place or to try just register banks and scoreboard waits.",
    rename: "Turn it off to keep the compiler’s register assignments.",
  };
  // The choices that differ from their defaults, in a few words each: [] while everything is at its default.
  function choiceWords() {
    const words = forceOn() ? ["force"] : [];
    if (!publicServe()) {
      for (const [k, on] of Object.entries(optAsked())) words.push(k + (on ? " on" : " off"));
    }
    return words.concat(searchWords());
  }
  function searchWords() {
    const words = [];
    if (MORE.sched) words.push(presetName(MORE.sched));
    if (searchEffort() && searchEffort() !== "balanced") words.push(MORE.effort);
    if (searchEffort() === "obvious") words.push(...localCategories());
    if (!publicServe() && MORE.regcount) words.push(MORE.regcount + " registers per thread");
    const r = rangeHere();
    if (r) words.push("rows " + r.from + " to " + r.to);
    return words;
  }

  // A row range as the SASS pane's left column shows it (instruction numbers from 1, or hex addresses while Settings
  // shows those; "0x" always reads as an address), as the engine's [lo, hi] slots (address / 16), both ends included.
  function regionOf(from, to) {
    const rows = insnsOf(FUNC()).filter((ins) => ins.label == null);
    const index = (ins) => ins ? Math.floor(Number(ins.addr || 0) / 16) : -1;
    const numbers = !!(window.KSettings && KSettings.get && KSettings.get("sass.instructionNumbers"));
    const slot = (typed) => {
      const t = String(typed).trim().toLowerCase();
      let ins = null;
      if (/^0x[0-9a-f]+$/.test(t) || (!numbers && /^[0-9a-f]+$/.test(t))) {
        const addr = parseInt(t.replace(/^0x/, ""), 16);
        ins = rows.find((i) => Number(i.addr || 0) === addr);
      } else if (numbers && /^\d+$/.test(t)) ins = rows[Number(t) - 1];
      return index(ins);
    };
    const lo = slot(from), hi = slot(to);
    if (lo < 0 || hi < 0)
      return { error: `${FUNC() || "This function"} has no row ${lo < 0 ? from : to}: use the numbers in the ` +
        `SASS pane's left column.` };
    if (hi < lo) return { error: "The range's first row comes after its last." };
    // the serve refuses a range of one row (kbox_resched.py: hi must be above lo)
    if (hi === lo) return { error: "A range needs at least two rows." };
    return { region: [lo, hi] };
  }
  // A choice that does not read gives {error}.
  function optRequest() {
    const body = { force: forceOn() };
    const features = optAsked();
    if (Object.keys(features).length) body.features = features;
    if (MORE.sched) body.sched = MORE.sched;
    if (searchEffort() && searchEffort() !== "balanced") body.effort = MORE.effort;
    if (searchEffort() === "obvious") {
      body.categories = localCategories();
      if (!body.categories.length) return { error: "Choose at least one available improvement." };
      if (body.categories.includes("coalesce") && rangeHere())
        return { error: "Clear the row range to add a scalar fallback for guarded loads." };
    }
    if (!publicServe() && MORE.regcount) {
      const n = Number(MORE.regcount);
      if (!/^[0-9]+$/.test(MORE.regcount) || n < 1 || n > 255)
        return { error: "Registers per thread must be a whole number from 1 to 255, or empty." };
      body.regcount = n;
    }
    const r = rangeHere();
    if (r) {
      if (body.sched === "hardware") return { error: "Hardware schedules whole kernels only. Leave Rows empty." };
      const got = regionOf(r.from, r.to);
      if (got.error) return got;
      body.region = got.region;
    }
    return { body };
  }

  // The dialog that "optimize" opens. It is made once; each opening fills it from the choices above.
  // "explain each option" shows what each does and when to use it, and stays open for the page.
  let DLG = null, EXPLAIN = false;
  const dlgEl = (id) => DLG.querySelector("#" + id);
  const optRow = (name, short, what, when, detail = "") =>
    `<div class="se-od-opt"><div class="se-od-name">${name}</div>${short ? `<div><p class="se-od-short">${short}</p>${detail}</div>` : ""}` +
    (what || when ? `<div class="se-od-long">` + (what ? `<p class="se-od-what">${what}</p>` : "") +
      (when ? `<p class="se-od-when"><span class="se-od-whenlabel">When to use it:</span> ${when}</p>` : "") +
      `</div>` : "") + `</div>`;
  // the switches' short words, by name; a switch the table gains later reads as its name alone, its own sentence
  // among the explanations
  const SWITCH_SHORT = { reorder: "Moves rows so fewer wait.", rename: "Frees registers so rows can move." };
  const paintExplain = () => {
    DLG.classList.toggle("se-od-explain", EXPLAIN);
    const b = dlgEl("seOdExplain");
    b.textContent = EXPLAIN ? "hide the explanations" : "explain each option";
    b.setAttribute("aria-expanded", String(EXPLAIN));
  };
  function optDialog() {
    if (DLG) return DLG;
    const limited = publicServe();
    DLG = document.createElement("dialog");
    DLG.id = "seOptDialog";
    DLG.setAttribute("aria-labelledby", "seOdTitle");
    // its controls are no KSettings rows (test_pair_settings_ui.py): they hold for this page or one request
    DLG.setAttribute("data-not-setting", "optimize's options, kept for this page or for one request");
    DLG.innerHTML = `<form id="seOdForm" novalidate>
<h3 id="seOdTitle">Optimize order and registers</h3>
<p class="se-od-lead"><span id="seOdLead"></span> <button type="button" class="se-od-link" id="seOdExplain"
aria-expanded="false">explain each option</button></p>
<p class="se-od-lead se-od-long" id="seOdAbout">${limited
  ? "The scheduler rewrites control words for the selected rows. Row order and register names stay the same."
  : "Optimize searches for independent instructions that can run while other instructions wait. " +
    "It can give short-lived values free registers so that fewer rows wait on one another. " +
    "The scheduler of record writes every control word it changes."}
When the model predicts a gain, the result becomes a new
patch in this kernel's history, which undo takes back. The gain is only a prediction, so check the patch with
run &#9656; compare on a GPU before you trust it.</p>
<div id="seOdSwitches"></div>` +
      optRow(`<label for="seOdSched">Stall &amp; Scoreboard Scheduling</label><select id="seOdSched"></select>` +
        `<span class="se-od-saved"><span id="seOdSaved"></span> <button type="button" class="se-od-link" ` +
        `id="seOdSchedSaved" data-ks-act="setting" data-ks-setting="edit.schedPreset" ` +
        `title="Change the Stall &amp; Scoreboard Scheduling default for builds and edits." data-tip="help">change</button></span>`,
        `Choose each row’s stall count and scoreboard (barrier) waits in its control word. <span id="seOdSchedWhat"></span>`,
        "", "Keep the default unless run &#9656; compare shows wrong results. Then try conservative.") +
      optRow(`<label for="seOdEffort">Search effort</label><select id="seOdEffort">
        <option value="obvious">Obvious improvements only</option>
        <option value="fast">Fast</option><option value="balanced">Balanced</option>
        <option value="thorough">Thorough</option></select>`,
        "Controls how much can change.",
        "Choose Obvious improvements only for small edits to the compiler schedule. " +
        "Fast tries one order per register assignment, Balanced tries three and Thorough tries six. " +
        "Balanced and Thorough also check for missed load overlap, redundant uniform moves and safe retries. " +
        "Thorough can replace short-lived uniform copies with their original sources.",
        "Use Fast for quick edits. The cleanup passes require a whole kernel.") +
      `<fieldset id="seOdLocal" hidden><legend>Local improvements</legend>
        <label><input type="checkbox" data-local="latency"> <b>Latency</b></label>
        <p>Move a wait or interleave two chains in at most 12 rows. Requires a predicted saving of at least
        8 cycles with both fast and slow loads.</p>
        <label><input type="checkbox" data-local="banks"> <b>Register banks</b></label>
        <p>Add .reuse only when the next instruction can avoid a competing read from the same bank.</p>
        <label><input type="checkbox" data-local="scoreboards"> <b>Scoreboard waits</b></label>
        <p>Delay one early wait until the first use of a pending result. Keep the instruction order,
        stalls and scoreboard assignments.</p>
        <label><input type="checkbox" data-local="coalesce"> <b>Coalesce loads</b> (experimental)</label>
        <p>Combine consecutive LDG instructions. If any lane is misaligned, the warp takes a scalar fallback.
        This rewrites control flow and can cost time. Use it on a whole kernel and compare both paths on a GPU.</p>
        <span id="seOdReorderHint" hidden>Enable reorder rows for latency and load coalescing.</span>
      </fieldset>` +
      optRow(`<label for="seOdRegs">Registers per thread</label>
        <input type="text" inputmode="numeric" id="seOdRegs" size="5" spellcheck="false" placeholder="auto">
        <details id="seOdCalc"><summary>Calculate from blocks</summary>
        <label>Threads per block <input id="seOdThreads" inputmode="numeric" size="4" value="256"></label>
        <label>Blocks per SM <input id="seOdBlocks" inputmode="numeric" size="4" value="2"></label>
        <button type="button" id="seOdUse">Set register limit</button>
        <p>Only registers are counted. Shared memory and other limits can reduce occupancy.</p></details>`,
        "Caps the registers rename can use.",
        "A rename may raise the declared count up to this limit. Empty preserves the kernel's warps per SM. " +
        "The calculator fills this field once. You can edit it afterwards.",
        "Choose a budget at least as large as the kernel already declares.") +
      optRow(`<label for="seOdFrom">Rows</label><input type="text" id="seOdFrom" size="7" spellcheck="false" ` +
        `aria-label="first row"><span>to</span><input type="text" id="seOdTo" size="7" spellcheck="false" ` +
        `aria-label="last row">`,
        "Leave empty for all rows.",
        `Use the numbers in the SASS pane's left column for <b id="seOdFn"></b>. Both ends are included. ` +
        (limited ? "Empty means the whole function." : "Empty means the whole kernel."),
        "To work on one hot loop, or with reorder off to repair the control words of rows you edited by hand.") +
      optRow(`<label><input type="checkbox" id="seOdForce"> Force</label>`,
        "Saves even with no predicted gain.",
        "Saves a plan even when it loses adjacent .reuse hits or the model predicts no gain. " +
        "This applies once and keeps every safety check.",
        "Use this to measure a plan the model turned down.") +
      `<p id="seOdStatus" class="se-od-status" role="status"></p>
<div class="se-od-actions"><button type="button" id="seOdReset">Reset to defaults</button><span class="se-od-gap"></span>` +
      `<button type="button" id="seOdCancel">Cancel</button><button type="submit" id="seOdGo">Optimize</button></div>
</form>`;
    document.body.appendChild(DLG);
    dlgEl("seOdForm").addEventListener("submit", (e) => { e.preventDefault(); runFromDialog(); });
    dlgEl("seOdCancel").onclick = () => DLG.close();
    dlgEl("seOdExplain").onclick = () => { EXPLAIN = !EXPLAIN; paintExplain(); };
    dlgEl("seOdReset").onclick = () => {
      for (const k of Object.keys(OPT_FLIPPED)) delete OPT_FLIPPED[k];
      FORCE_FOR = RANGE = null;
      MORE = defaults();
      LOCAL = localDefaults();
      dlgEl("seOdCalc").open = false;
      dlgEl("seOdThreads").value = "256"; dlgEl("seOdBlocks").value = "2";
      fillDialog(); paintMark();
    };
    dlgEl("seOdUse").onclick = () => {
      const read = id => {
        const raw = dlgEl(id).value.trim();
        return /^[0-9]+$/.test(raw) ? Number(raw) : 0;
      };
      const threads = read("seOdThreads"), blocks = read("seOdBlocks");
      const warps = Math.ceil(threads / 32) * blocks;
      const arch = window.AppLive?.arch?.() || "";
      const limit = /120/.test(arch) ? 48 : 64;
      if (!threads || threads > 1024 || !blocks || blocks > 32 || warps > limit) {
        dlgEl("seOdStatus").textContent = "Use 1 to 1024 threads and 1 to 32 blocks within " + limit + " warps per SM.";
        return;
      }
      // regbudget.occupancy allocates groups of 256 registers per warp in each of four partitions.
      MORE.regcount = String(Math.min(255, 8 * Math.floor(64 / Math.ceil(warps / 4))));
      dlgEl("seOdRegs").value = MORE.regcount;
      dlgEl("seOdStatus").textContent = "";
      dlgEl("seOdRegs").focus();
      paintMark();
    };
    // every change is kept at once, so Cancel or Escape keeps it too, as the menu before did
    const take = (e) => {
      const i = e.target;
      if (i.dataset && i.dataset.opt) OPT_FLIPPED[i.dataset.opt] = i.checked;
      else if (i.dataset && i.dataset.local) LOCAL[i.dataset.local] = i.checked;
      else if (i.id === "seOdForce") FORCE_FOR = i.checked ? NAME : null;
      else if (i.id === "seOdSched") { MORE.sched = i.value; paintPresetHelp(); }
      else if (i.id === "seOdRegs") MORE.regcount = i.value.trim();
      else if (i.id === "seOdEffort") MORE.effort = i.value;
      else if (i.id === "seOdFrom" || i.id === "seOdTo") {
        const from = dlgEl("seOdFrom").value.trim(), to = dlgEl("seOdTo").value.trim();
        RANGE = from || to ? { name: NAME, fn: FUNC(), from, to } : null;
      } else return;
      paintLocal();
      dlgEl("seOdStatus").textContent = "";
      paintMark();
    };
    DLG.addEventListener("change", take);
    DLG.addEventListener("input", take);
    // the saved default changed (from its link above, or anywhere else): the first choice names the new one
    if (window.KSettings && KSettings.on) KSettings.on("edit.schedPreset", () => { if (DLG.open) paintSchedChoices(); });
    // A repaint while the dialog was open replaced the button it came from, so the focus that went back to that button
    // fell to the page: it goes to the new one.
    DLG.addEventListener("close", () => requestAnimationFrame(() => {
      const at = document.activeElement, kb = $("seKbr");
      if ((!at || at === document.body) && kb && !kb.disabled) kb.focus();
    }));
    return DLG;
  }
  function paintLocal() {
    const local = searchEffort() === "obvious", fixed = optAsked().reorder === false;
    const effort = dlgEl("seOdEffort");
    effort.disabled = !searchEffort();
    effort.value = searchEffort();
    if (!publicServe()) {
      effort.closest(".se-od-opt").querySelector(".se-od-short").textContent =
        effort.disabled ? "Hardware uses its own planner." : "Controls how much can change.";
    }
    dlgEl("seOdLocal").hidden = !local;
    dlgEl("seOdReorderHint").hidden = !fixed;
    for (const el of DLG.querySelectorAll("[data-local]")) {
      el.disabled = fixed && needsReorder(el.dataset.local);
      el.checked = !el.disabled && LOCAL[el.dataset.local];
    }
    if (local) FORCE_FOR = null;
    dlgEl("seOdForce").disabled = local;
    dlgEl("seOdForce").checked = forceOn();
  }
  function fillDialog() {
    const limited = publicServe();
    // the public site neither reorders nor renames, so the title names only what it does
    dlgEl("seOdTitle").textContent = limited ? "Optimize scheduling" : "Optimize order and registers";
    dlgEl("seOdLead").textContent = limited ? "Reschedules control words in place on this public site."
      : "Reorders SASS so fewer rows wait.";
    dlgEl("seOdSwitches").innerHTML = optTable().map((f) => {
      const what = esc(f.help.charAt(0).toUpperCase() + f.help.slice(1)) + ".";
      return optRow(
        `<label><input type="checkbox" data-opt="${esc(f.name)}"${optOn(f) ? " checked" : ""}> ${esc(f.label)}</label>`,
        SWITCH_SHORT[f.name] || "", what,
        !limited && SWITCH_WHEN[f.name] ? esc(SWITCH_WHEN[f.name]) : "");
    }).join("");
    paintExplain();
    paintSchedChoices();
    dlgEl("seOdRegs").value = limited ? "" : MORE.regcount;
    dlgEl("seOdCalc").hidden = limited;
    for (const input of DLG.querySelectorAll("#seOdCalc input, #seOdUse")) input.disabled = limited;
    for (const input of DLG.querySelectorAll("[data-opt], #seOdRegs, #seOdEffort")) {
      input.disabled = limited;
      const why = input.id === "seOdRegs" ? PUBLIC_REGS_TIP : PUBLIC_TIP;
      // The whole row greys, and its short words say why it cannot be set. The rows are shown so that people see
      // what a private serve offers.
      const row = input.closest(".se-od-opt"), short = row && row.querySelector(".se-od-short");
      if (row) row.classList.toggle("se-od-off", limited);
      if (short) {
        if (short.dataset.live == null) short.dataset.live = short.textContent;
        short.textContent = limited ? "Not on this public site." : short.dataset.live;
      }
      // Disabled controls can miss pointer events, so the row's words carry the tip too.
      for (const el of [input, ...input.labels, ...(short ? [short] : [])]) {
        if (limited) { el.title = why; el.dataset.tip = "help"; }
        else { el.removeAttribute("title"); delete el.dataset.tip; }
      }
    }
    fillRange();
    paintLocal();
    dlgEl("seOdStatus").textContent = "";
    dlgEl("seOdGo").disabled = busy;
  }
  // the row range kept for the picked function (none for another function), as its left column numbers rows
  function fillRange() {
    const r = rangeHere(), numbers = !!(window.KSettings && KSettings.get && KSettings.get("sass.instructionNumbers"));
    dlgEl("seOdFrom").value = r ? r.from : ""; dlgEl("seOdTo").value = r ? r.to : "";
    dlgEl("seOdFrom").placeholder = numbers ? "first" : "0x0000";
    dlgEl("seOdTo").placeholder = numbers ? "last" : "0x0100";
    dlgEl("seOdFn").textContent = FUNC() || "this kernel";
    DLG.dataset.fn = FUNC() || "";
  }
  function openOptDialog() {
    if (!canEdit() || busy || window.AppLive?.twinKernel?.(NAME)) return;
    optDialog();
    fillDialog();
    DLG.dataset.kernel = NAME;
    if (!DLG.open) DLG.showModal();
    dlgEl("seOdGo").focus();      // so Enter runs optimize with the choices as they are
  }
  function runFromDialog() {
    const ask = optRequest();
    if (ask.error) { dlgEl("seOdStatus").textContent = ask.error; return; }
    DLG.close();
    kboxResched(ask);
  }
  // An open dialog follows the row: it closes when its kernel changes or can no longer be edited, and its Optimize
  // waits while a request runs.
  function syncDialog() {
    if (!DLG || !DLG.open) return;
    if (DLG.dataset.kernel !== NAME || !canEdit() || window.AppLive?.twinKernel?.(NAME)) { DLG.close(); return; }
    dlgEl("seOdGo").disabled = busy;
    // another function picked (by a follow or an agent): the boxes show its own range, which is what Optimize sends
    if (DLG.dataset.fn !== (FUNC() || "")) fillRange();
  }
  // Optimize's face carries a dot while a choice differs from its default, so Shift+click never surprises; the dot's
  // tip names them.
  function paintMark() {
    const kb = $("seKbr");
    if (!kb) return;
    const words = choiceWords();
    let mark = kb.querySelector(".se-kbr-mark");
    if (!words.length) { if (mark) mark.remove(); return; }
    if (!mark) {
      mark = document.createElement("span");
      mark.className = "se-kbr-mark";
      mark.textContent = "•";
      kb.appendChild(mark);
    }
    mark.title = "Not the defaults: " + words.join(", ");
  }

  const FUNC = () => { const f = $("func"); return f ? f.value : null; };
  const insnsOf = (fn) => {
    const view = window.AppLive?.artifact?.();
    const data = view && String(view.file).replace(/\.json$/, "") === NAME ? view.data : DATA;
    const F = data && data.functions && data.functions[fn];
    return (F && F.split_insns) || [];
  };
  const canEdit = () => !!(Panes.allowRun() && LIVE && P && P.cubin);
  const readsStack = () => !!((Panes.allowRun() || Panes.preview()) && LIVE);

  const SK = window.SassEditKtime, ST = window.SassEditSassTrace, SP = window.SassEditPress;
  // The parts keep copies of this state, refreshed only here, so every change of DATA, LIVE, NAME, P, PGEN, busy
  // or busyName calls syncParts() before anything can await or reach a part. A part's stale-reply guard compares
  // its PGEN copy, and a copy one bump behind would show an outdated reply as fresh.
  const state = () => ({ DATA, LIVE, NAME, P, PGEN, busy, busyName });
  function syncParts() {
    const s = state();
    SK?.sync(s); ST?.sync(s); SP?.sync(s);
  }
  const host = {
    state,
    setBusy: (b, bn) => { busy = b; busyName = bn; syncParts(); },
    paintChip: () => paintChip(),
    stackTop: () => stackTop(),
    historyStatus: () => historyStatus(),
    kbrBanner: (html) => kbrBanner(html),
    announceResult: (...a) => announceResult(...a),
    ownBuild: (...a) => ownBuild(...a),
    latestResult: (...a) => latestResult(...a),
    dropped: (...a) => dropped(...a),
  };
  SK?.bind(host); ST?.bind(host); SP?.bind(host);

  const resumePresses = (...a) => SP.resumePresses(...a);
  const loadStoredTiming = (...a) => SK.loadStoredTiming(...a);
  const runKtime = (...a) => SK.runKtime(...a);
  const runProfile = (...a) => SK.runProfile(...a);
  const runRequestBody = (...a) => SP.runRequestBody(...a);
  const recordRunBody = (...a) => SP.recordRunBody(...a);
  const takeAhead = (...a) => SP.takeAhead(...a);
  const measuredAs = (...a) => SP.measuredAs(...a);
  const postPress = (...a) => SP.postPress(...a);
  const waitLine = (...a) => SP.waitLine(...a);
  const compareSides = (...a) => SP.compareSides(...a);
  const markerTwinBase = (...a) => SP.markerTwinBase(...a);
  const twinRunWords = (...a) => SP.twinRunWords(...a);
  const twinRanWords = (...a) => SP.twinRanWords(...a);
  const TWIN_ALONE = SP ? SP.TWIN_ALONE : "no comparison: the original is the marker twin";
  const TWIN_ALONE_TIP = SP ? SP.TWIN_ALONE_TIP : "";

  Panes.onStatus((st, came) => {
    if (!came || !NAME) return;
    if (readsStack() && (Panes.allowRun() || (!P && !FETCHING))) refreshPatches(true);
    else loadStoredTiming();
  });

  /**
   * Switches the active artifact/cubin tracked by SassEdit and triggers patch-stack reload.
   * @param {?object} data Parsed kernel artifact JSON.
   * @param {string} file Artifact filename.
   * @param {?object} meta Catalog entry metadata.
   */
  function setKernel(data, file, meta) {
    kernelEpoch++;
    const nextName = String(file || "").replace(/\.json$/, "");
    const chip = NAME === nextName && chipEl().querySelector(".se-chip");
    HELD_CHIP = NAME === nextName ? (chip ? chip.outerHTML : HELD_CHIP) : "";
    DATA = data;
    NAME = nextName;
    LIVE = window.AppLive && AppLive.isLive
      ? AppLive.isLive(meta, file) : !!(meta && meta.live);
    P = null;
    SERVES_BLOCKS = null;
    PGEN++;
    syncParts();
    clearPaneStatus();
    OP()?.forgetRead("timing");
    if (OP() && OP().showStoredTiming) OP().showStoredTiming(null);
    paintChip();
    if (readsStack()) refreshPatches(true);
  }

  async function refreshPatches(rerender) {
    const name = NAME;
    const gen = ++PGEN;
    syncParts();
    const read = READS.begin();
    FETCHING++;
    let p;
    try { p = await Panes.fetchPatches(name); } finally { FETCHING--; }
    if (name !== NAME || !read.live()) return;
    if (gen !== PGEN) {
      if (P && !P.cubin && p && typeof p === "object" && p.cubin) {
        Object.keys(p).forEach((k) => { if (!HISTORY_KEYS.has(k)) P[k] = p[k]; });
        paintChip();
      }
      return;
    }
    const unchanged = JSON.stringify(p) === JSON.stringify(P);
    const previous = rerender && P ? historyStatus().active : null;
    P = p;
    syncParts();
    SERVES_BLOCKS = p ? !!(p.sass_blocks && typeof p.sass_blocks === "object") : null;
    paintChip();
    loadStoredTiming();
    resumePresses();
    if (Panes.allowRun() && typeof window !== "undefined" && window.LatView && window.LatView.markStale) {
      const rs = ((P && P.stack) || []).filter(reschedEntry);
      if (rs.length) {
        const last = rs[rs.length - 1], sfn = last.function;
        window.LatView.markStale(sfn,
          `control bits changed by p${last.id} automatic stall/barrier repair ` +
          `— the timings below are for the ORIGINAL artifact`,
          latRecomputeAction(sfn), NAME + ":" + last.id);
      }
    }
    // A history read can discover a patch whose rows the page has never loaded.
    if (p && previous !== null && previous !== historyStatus().active) {
      notifyHistoryChanged(p, previous);
      const refreshed = await requestActiveSass(name, p);
      if (read.live() && gen === PGEN && !refreshed.superseded) refreshActiveView(refreshed);
      return;
    }
    if (rerender && !unchanged && window.AppLive && AppLive.rerenderSass) {
      try { AppLive.rerenderSass(); return; } catch (e) { }
    }
    decorate();
  }

  function stackFor(fn) {
    return ((P && P.stack) || []).filter(e => e.function === fn);
  }
  function isInstructionPatch(e) {
    if (e && e.kind != null) return e.kind === "sasspatch";
    return !!(e && e.requested_sass !== "<kbox_reschedule>" &&
              e.reschedule_code !== "KBOX_APPLIED" && e.addr != null &&
              e.canonical_sass);
  }
  function rowFor(fn, addr) {
    const insns = insnsOf(fn);
    for (let i = 0; i < insns.length; i++) {
      if (insns[i].label == null && insns[i].addr === addr)
        return document.querySelector(`#sass .row[data-i="${i}"]`);
    }
    return null;
  }
  function decorate() {
    if (window.AppLive && typeof AppLive.isActiveSassView === "function" &&
        !AppLive.isActiveSassView()) return;
    const fn = FUNC();
    if (!fn) return;
    const byAddr = new Map();
    stackFor(fn).filter(isInstructionPatch)
      .forEach(e => byAddr.set(e.addr, e));
    byAddr.forEach(e => {
      const row = rowFor(fn, e.addr);
      if (!row || row.classList.contains("se-patched")) return;
      row.classList.add("se-patched");
      const code = row.querySelector(".code");
      if (code && e.canonical_sass) {
        let html = esc(e.canonical_sass);
        if (window.AppLive && AppLive.wrapRegs) html = AppLive.wrapRegs(html);
        if (window.Panes && Panes.opcodeIsaWrap) {
          const exact = insnsOf(fn).find(ins => ins.label == null && ins.addr === e.addr);
          html = Panes.opcodeIsaWrap(html, {
            sass: e.canonical_sass, ic: exact && exact.ic,
            arch: (window.AppLive && AppLive.arch) ? AppLive.arch() : null,
          });
        }
        code.innerHTML = html;
        code.insertAdjacentHTML("afterbegin",
          `<span class="se-mark" title="SASS edit p${e.id} — original: ` +
          `${esc(e.original_sass || "")}">&Delta;</span>`);
      }
    });
    decorateResched(fn);
  }

  function ctrlCellFromFields(f) {
    const pad = (s, n) => s + " ".repeat(Math.max(0, n - s.length));
    const cell = (txt, n, cls, at) => `<span class="${cls}"${at || ""}>${esc(pad(txt, n))}</span>`;
    const wt = f.wait || [];
    return cell(f.wbar != null ? "↑" + f.wbar : "", 3, "cgw") +
      cell(f.rbar != null ? "↓" + f.rbar : "", 3, "cgr") +
      cell(CtrlWait.text(wt), CtrlWait.CELL_CHARS, "cgq",
           wt.length ? ` title="${esc(CtrlWait.title(wt))}" data-tip="row"` : "");
  }

  function decorateResched(fn) {
    ensureHazardCssIf(stackFor(fn).some(e => (e.reschedule_changes || []).length));
    stackFor(fn).forEach(e => (e.reschedule_changes || []).forEach(c => {
      const row = rowFor(fn, c.addr);
      if (!row || row.classList.contains("se-resched")) return;
      row.classList.add("se-resched");
      const diffs = (c.fields_changed || []).map(k =>
        `${k}: ${JSON.stringify(c.old[k])} → ${JSON.stringify(c.new[k])}`);
      const title = `automatic stall/barrier repair (p${e.id}): ` +
        `${diffs.join(" · ")} — the flow layer still shows the old bits`;
      const cg = row.querySelector(".cg"), st = row.querySelector(".sc-stall");
      if (st && c.new) {
        const n = Number(c.new.stall) || 0, yl = !!c.new["yield"];
        const SD = window.SassDiff;
        const ref = SD && SD.enabled && SD.enabled() && SD.refCtrlAt
          ? SD.refCtrlAt(Number(row.dataset.i)) : null;
        const diff = !!ref && (ref[0] !== n || !!ref[1] !== yl);
        st.outerHTML = CtrlWait.stallCellHtml(n, yl, {
          extra: "se-ctrlchg" + (diff ? " sd-stall-diff" : ""),
          title: (diff ? CtrlWait.stallDiffTitle(n, yl, ref) : CtrlWait.stallTitle(n, yl)) +
            " · " + title });
      }
      if (cg && c.new) {
        cg.innerHTML = ctrlCellFromFields(c.new);
        cg.classList.add("se-ctrlchg");
        cg.title = title;
      } else if (!(st && c.new)) {
        row.title = title;
        const code = row.querySelector(".code");
        if (code) code.insertAdjacentHTML("afterbegin",
          `<span class="se-mark se-mark-rs" title="${esc(title)}">&#10227;</span>`);
      }
    }));
  }
  function ensureHazardCssIf(cond) { if (cond) ensureHazardCss(); }
  const sassEl = $("sass");
  if (sassEl) new MutationObserver(() => decorate()).observe(sassEl, { childList: true });

  function paneStatusEl() {
    const h2 = document.querySelector("#sassPane > h2");
    if (!h2) return null;
    let el = $("sePaneStatus");
    if (!el) {
      el = document.createElement("div");
      el.id = "sePaneStatus";
      el.className = "se-pane-status";
      el.setAttribute("role", "status");
      el.setAttribute("aria-live", "polite");
      el.setAttribute("aria-atomic", "true");
      // The line is cut to one row, and a phone has no hover for its title, so a tap shows the whole message.
      // A new message resets the class (setPaneStatus), so it starts cut again.
      el.addEventListener("click", (e) => {
        if (e.target.closest("button, a")) return;
        el.classList.toggle("se-status-open");
      });
      const after = $("sassEditStrip") || $("sassViewStrip") || h2;
      after.insertAdjacentElement("afterend", el);
    }
    return el;
  }
  function setPaneStatus(html, kind) {
    const el = paneStatusEl();
    if (!el) return;
    el.className = "se-pane-status" + (kind ? ` se-status-${kind}` : "");
    el.innerHTML = html || "";
    const full = (el.textContent || "").replace(/\s+/g, " ").trim();
    el.title = full;
    el.setAttribute("aria-label", full || "No SASS status");
    if (html && !el.querySelector(".ks-wait")) return PanesBase.addDismiss(el, clearPaneStatus);
  }
  function clearPaneStatus() { setPaneStatus("", ""); }

  let hzCss = false;
  function ensureHazardCss() {
    if (hzCss) return;
    hzCss = true;
    const l = document.createElement("link");
    l.rel = "stylesheet";
    l.href = "hazards.css";
    document.head.appendChild(l);
  }

  const reschedEntry = (e) => !!((e.reschedule_changes || []).length ||
                                 (e.rescheduled | 0) > 0 ||
                                 e.control_preserved === false);

  function latRecomputeAction(fn) {
    return { label: "recompute from patched cubin", run: async () => {
      const name = NAME;
      let p = null, status = 0;
      try {
        const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/latency_recompute", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, function: fn, sections: [] }) });
        status = r.status; p = await r.json();
      } catch (e) { p = { error: String(e) }; }
      if (name !== NAME) return;
      const s = p && p.functions && p.functions[fn];
      const top = p && p.target ? p.target.patch_id : null;
      const cur = P ? P.active_patch : null;
      if (top != null && cur != null && top !== cur) {
        if (window.LatView && LatView.markStale)
          LatView.markStale(fn, `latency recompute raced a stack change ` +
            `(computed for p${top}, stack now at p${cur}) — recompute again`,
            latRecomputeAction(fn));
        return;
      }
      if (p && p.ok && s && s.flow && Array.isArray(s.insns) && window.LatView && LatView.setRecomputed) {
        const src = p.target && p.target.cubin === "patched"
          ? `ACTIVE patched cubin (p${p.target.patch_id})` : "base cubin";
        LatView.setRecomputed(fn,
          { flow: s.flow, split_insns: s.insns },
          `timings recomputed from the ${src} — reload the artifact to return to the compile-time model`);
      } else if (window.LatView && LatView.markStale) {
        LatView.markStale(fn, `latency recompute failed: ` +
          ((p && (p.error || p.stage)) || ("HTTP " + status)) +
          ` — the timings below are for the ORIGINAL artifact`,
          latRecomputeAction(fn));
      }
    } };
  }

  const chipEl = () => Panes.ensureEl("seChip", "#sassPane h2", "span");
  const toolsEl = () => document.getElementById("seTools") || chipEl();
  // Moves optimize into its own drawer slot (index.html #seOpt), keeping the focus on it across a repaint.
  function placeOpt(tel) {
    const opt = document.getElementById("seOpt");
    if (!opt) return;
    const held = opt.contains(document.activeElement) ? document.activeElement.id : "";
    opt.replaceChildren(...tel.querySelectorAll("#seKbr"));
    const again = held ? document.getElementById(held) : null;
    if (again && !again.disabled) again.focus({ preventScroll: true });
  }

  function historyStatus() {
    const stack = (P && P.stack) || [];
    const active = (P && Number.isInteger(P.active_patch))
      ? P.active_patch : (stack.length ? stack[stack.length - 1].id : 0);
    const h = (P && P.history) || {};
    return {
      active,
      canUndo: h.can_undo != null ? !!h.can_undo : active > 0,
      undoTo: h.undo_to != null ? h.undo_to : (stack.length > 1 ? stack[stack.length - 2].id : 0),
      canRedo: !!h.can_redo,
      redoChildren: Array.isArray(h.redo_children) ? h.redo_children : [],
      children: h.children || {},
      branchPreserving: h.branch_preserving === true,
    };
  }

  function installHistoryState(p) {
    if (!P) P = {};
    const previousStack = Array.isArray(P.stack) ? P.stack : [];
    if (!P.patches || typeof P.patches !== "object") P.patches = {};
    previousStack.concat(p.stack || []).forEach(e => {
      if (e && Number.isInteger(e.id)) P.patches[String(e.id)] = e;
    });
    if (Array.isArray(p.stack)) P.stack = p.stack;
    if (p.patches && typeof p.patches === "object") Object.assign(P.patches, p.patches);
    if (Number.isInteger(p.active_patch)) P.active_patch = p.active_patch;
    if (p.history && typeof p.history === "object") P.history = p.history;
    if (p.sass_blocks !== undefined) P.sass_blocks = p.sass_blocks;
    syncParts();
  }

  function stackTop() {
    const stack = (P && P.stack) || [];
    return stack.length ? stack[stack.length - 1].id : 0;
  }

  function notifyHistoryChanged(p, previous) {
    const active = historyStatus().active;
    if (active !== previous) window.CrossVal?.invalidateForPatch?.();
    [window.SassEditor, window.SassTextEdit].forEach(view => {
      if (view && typeof view.historyChanged === "function") {
        try { view.historyChanged(p); } catch (e) { }
      }
    });
    document.dispatchEvent(new CustomEvent("sass-history-changed", {
      detail: {
        name: NAME,
        active_patch: active,
        stack: (P && P.stack) || [],
        history: (P && P.history) || null,
        response: p || null,
      },
    }));
  }

  function historyChanged(p) {
    if (!p || typeof p !== "object") return;
    const previous = historyStatus().active;
    installHistoryState(p);
    PGEN++;
    syncParts();
    paintChip();
    notifyHistoryChanged(p, previous);
  }

  document.addEventListener("kscope:inline-sass-patching", (e) => {
    if (e.detail?.phase !== "end" || e.detail.name !== NAME) return;
    HELD_CHIP = "";
    paintChip();
  });

  const HISTORY_PRIO_IDLE = "60", HISTORY_PRIO_ACTIVE = "85";
  function paintChip() {
    syncParts();
    syncDialog();
    const el = chipEl();
    document.dispatchEvent(new CustomEvent("kscope:stack"));
    if (!el) return;
    const tel = toolsEl();
    const inline = DATA && (DATA.inline_sass || (DATA.fast_view && DATA.fast_view.inline_sass));
    const waiting = !P || (inline && Number(inline.blocks) > 0 && !(P.stack || []).length);
    if (HELD_CHIP && waiting) {
      el.innerHTML = HELD_CHIP; el.inert = true;
      const old = el.querySelector(".se-chip");
      if (old) old.title = "SASS history from the previous build";
      if (tel !== el) { tel.innerHTML = ""; placeOpt(tel); }
      return;
    }
    HELD_CHIP = ""; el.inert = false;
    if (!canEdit()) { el.innerHTML = ""; if (tel !== el) { tel.innerHTML = ""; placeOpt(tel); } return; }
    const stack = P.stack || [];
    const hs = historyStatus();
    const pidTitle = (e) => {
      const nhz = (e.hazards_proven || 0) + (e.hazards_possible || 0);
      const post = e.hazards_post_disposition
        ? ` after repair (before repair: ${e.hazards_proven_pre || 0}/${e.hazards_possible_pre || 0})` : "";
      const hzt = e.hazards_unavailable
        ? ` — hazard analysis FAILED (${e.hazards_error || "analyzer error"}): NOT checked, not zero hazards`
        : nhz ? ` — ${e.hazards_proven || 0} proven / ${e.hazards_possible || 0} possible hazard(s)${post}`
        : (e.hazards_post_disposition ? ` — 0 hazards${post}` : "");
      const rst = e.rescheduled ? ` — automatic repair updated ${e.rescheduled} control word(s) (stall/barrier bits)` : "";
      const br = e.bind_report || {}, blocks = Number(br.blocks);
      if (e.kind === "inline-sass" && blocks > 0) {
        const n = (k, w) => `${k} ${w}${k === 1 ? "" : "s"}`;
        const inst = e.instances != null ? Number(e.instances) : (br.instances || []).length;
        return `p${e.id}: inline SASS, ${n(blocks, "block")}, ${n(inst, "instance")}` +
          `${e.unverified_schedule ? ", schedule not verified" : ""}${hzt}${rst}`;
      }
      return `p${e.id}: ${e.function}@${hex(e.addr)} ` +
        `[${e.original_sass || ""}] → [${e.canonical_sass || ""}]${hzt}${rst}` +
        (belowSpacing(e) ? " — below NVIDIA’s spacing" : "") +
        (e.unverified_schedule?.summary ? " " + e.unverified_schedule.summary : "");
    };
    const pidMarks = (es) =>
      (es.some(e => e.rescheduled) ? "&#10227;" : "") +
      (es.some(e => e.hazards_proven || belowSpacing(e)) ? "&#9888;" : "") +
      (es.some(e => e.hazards_unavailable) ? "&#8264;" : "");
    const pidSpan = (es, text, title, more) =>
      `<span class="se-pid${es.some(e => e.hazards_proven || e.hazards_unavailable) ? " hz-pid" : ""}` +
      `${more ? " se-pmore" : ""}" title="${esc(title)}">${text}${pidMarks(es)}</span>`;
    if (stack.some(e => e.hazards_proven || e.rescheduled || e.hazards_unavailable)) ensureHazardCss();
    const KEEP_NEW = 2;
    const ids = stack.length > KEEP_NEW + 2
      ? [pidSpan([stack[0]], "p" + stack[0].id, pidTitle(stack[0])),
         pidSpan(stack.slice(1, -KEEP_NEW), /* not a wait: an abbreviated value or static text. */ "&hellip;",
                 `${stack.length - 1 - KEEP_NEW} more patches on this path:\n` +
                 stack.slice(1, -KEEP_NEW).map(pidTitle).join("\n"), true),
         ...stack.slice(-KEEP_NEW).map(e => pidSpan([e], "p" + e.id, pidTitle(e)))]
      : stack.map(e => pidSpan([e], "p" + e.id, pidTitle(e)));
    const activeIds = new Set(stack.map(e => e.id));
    const retainedOffBranch = Object.values(hs.children)
      .reduce((a, xs) => a.concat(Array.isArray(xs) ? xs : []), [])
      .filter(id => !activeIds.has(id)).length;
    let html = stack.length || retainedOffBranch
      ? `<span class="se-chip" title="Edit history of ${esc(P.cubin || "this cubin")}; every node and branch is kept">` +
        `SASS ${stack.length ? ids.join("&middot;") : "original"}` +
        (retainedOffBranch ? ` <span class="se-branches">+${retainedOffBranch} branch` +
          `${retainedOffBranch === 1 ? "" : "es"}</span>` : "") + `</span>`
      : "";
    let tools = "";
    const runs = !!P.run_available && !(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
    if (runs) {
      tools += `<button type="button" class="se-btn" id="seRun" title="` +
        (stack.length
          ? `Run the original and the patched cubin on a remote GPU and diff the outputs`
          : `Run this kernel on a remote GPU; time (Execution pane) benchmarks it`) +
        `" data-tip="help">run` + (stack.length ? ` &#9656; compare` : ``) + `</button>`;
      tools += `<button type="button" class="se-btn" id="seProf" title="Profile the ` +
        `active cubin with Nsight Compute on a remote GPU; slower than a run" ` +
        `data-tip="help">NCU profile</button>`;
    }
    // Optimize opens its dialog; Shift+click runs at once with the choices as they are. The ellipsis says a dialog
    // comes, as a menu row's does.
    const twin = window.AppLive?.twinKernel?.(NAME) || "";
    tools += `<button type="button" class="se-btn se-kbr" id="seKbr"${twin ? " disabled" : ""} title="${twin
      ? esc("This reference is rebuilt automatically. Optimize " + twin + " instead.")
      : publicServe() ? "Reschedule control words in place. Shift+click runs with the current options."
      : "Optimize instruction order and registers. Click for options. Shift+click runs now."}" ` +
      `aria-haspopup="dialog" data-tip="help"><span>optimize order/regs` +
      /* not a wait: an action label, input hint or layout measurement. */ "&hellip;</span></button>";
    if (tel !== el) { el.innerHTML = html; tel.innerHTML = tools; placeOpt(tel); }
    else el.innerHTML = html + tools;
    const slot = el.closest ? el.closest("[data-tb-id]") : null;
    const wantPrio = (hs.canUndo || hs.canRedo || stack.length || retainedOffBranch)
      ? HISTORY_PRIO_ACTIVE : HISTORY_PRIO_IDLE;
    if (slot && slot.getAttribute("data-tb-prio") !== wantPrio) {
      slot.setAttribute("data-tb-prio", wantPrio);
      const tb = window.KToolbar && KToolbar.get && KToolbar.get("sass");
      if (tb) tb.relayout();
    }
    [...el.querySelectorAll("button, input, select"),
     ...(tel !== el ? tel.querySelectorAll("button, input, select") : [])].forEach(control => {
      control.onfocus = () => { if (control.matches(":focus-visible"))
        control.scrollIntoView({block: "nearest", inline: "nearest"}); };
    });
    const rn = $("seRun");
    if (rn) rn.onclick = () => window.LaunchPanel ? armRun() : runCompare();
    const pf = $("seProf");
    if (pf) pf.onclick = () => window.LaunchPanel ? armProfile() : runProfile();
    const kb = $("seKbr");
    if (kb) kb.onclick = (e) => (e.shiftKey ? kboxResched() : openOptDialog());
    paintMark();
  }

  function kbrBanner(html) { return setPaneStatus(html, "optimizer"); }

  function belowSpacing(p) {
    return ((p.applied || p.kind === "kbox-reschedule") && p.sched?.label === "below_contract") ||
      p.unverified_schedule?.kind === "below_contract" ||
      p.verdict?.state === "below_contract" ||
      OP()?.insassAggressive?.(p);
  }

  function kbrPlanNote(p) {
    const plan = p.plan || {};
    const bits = [];
    if (plan.latency) bits.push(`local edit saved ${plan.latency.cycles_saved} predicted cycles`);
    if (plan.scoreboards) {
      const w = plan.scoreboards;
      bits.push(`delayed wait on SB${w.scoreboard} by ${w.last - w.first} instructions`);
    }
    if (plan.coalesced) {
      const v = plan.coalesced;
      bits.push(`${v.scalar_loads} scalar loads replaced by ${v.widths.map(w => "LDG." + w).join(" and ")}` +
        (v.loop ? " with an alignment check outside the loop" : " with a warp alignment check") +
        " and a scalar fallback");
    }
    if (Number.isInteger(plan.runs))
      bits.push(`${(plan.regions || []).length} of ${plan.runs} runs rescheduled`);
    if (Number.isInteger(plan.reuse_after))
      bits.push(`.reuse flags ${plan.reuse_before} &rarr; ${plan.reuse_after}`);
    function count(n, noun, action) {
      if (n) bits.push(`${n} ${noun}${n === 1 ? "" : "s"} ${action}`);
    }
    count(plan.folded_retries, "retry loop", "shortened");
    count(plan.hoisted, "row", "moved before retry branches");
    count(plan.uniform_uses_renamed, "uniform operand", "renamed");
    count(plan.removed_uniform, "redundant uniform move", "removed");
    const cyc = plan.predicted_cycles;
    if (cyc) bits.push(`predicted ${cyc.before} &rarr; ${cyc.after} cycles` +
      (Number.isInteger(cyc.before_miss)
        ? ` (${cyc.before_miss} &rarr; ${cyc.after_miss} with ${cyc.miss_cycles}-cycle memory loads)` : ""));
    if (!plan.coalesced && Number.isInteger(p.stall_cycle_delta))
      bits.push(`stall cycles ${p.stall_cycle_delta > 0 ? "+" : ""}${p.stall_cycle_delta}`);
    const b = plan.budget;
    if (b) bits.push(`register budget ${b.regcount} (${esc(b.bound)}` +
      (Number.isInteger(b.declared) ? `; ${b.declared} declared, ${b.warps_per_sm} warps/SM` : "") + ")");
    if (Number.isFinite(p.elapsed_ms)) bits.push(`${Math.round(p.elapsed_ms)} ms`);
    const pairs = (o) => Object.entries(o || {}).map(([k, v]) => `${esc(k)} ${v}`).join(", ");
    if (Object.keys(plan.skipped || {}).length) bits.push(`runs kept in order: ${pairs(plan.skipped)}`);
    if (Object.keys(plan.kept_in_place || {}).length)
      bits.push(`runs kept in place to keep NVIDIA's words around them: ${pairs(plan.kept_in_place)}`);
    if (Object.keys(plan.blocked_by || {}).length) bits.push(`what ends runs: ${pairs(plan.blocked_by)}`);
    if (Object.keys(plan.renames_kept || {}).length)
      bits.push(`runs that kept their names: ${pairs(plan.renames_kept)}`);
    for (const note of plan.notes || []) bits.push(esc(note));
    return bits.length ? ` <span class="se-note se-kbr-plan">${bits.join(" &middot; ")}</span>` : "";
  }

  function kbrApplied(p, forceMark, refreshed) {
    const off = Object.keys(p.features || {}).filter((k) => p.features[k] === false);
    const tip = [p.unverified_schedule?.note || OP()?.insassAggrLabel?.() || "The schedule is unverified.",
                 p.reason].filter(Boolean).join(" ");
    const warning = belowSpacing(p)
      ? `<span class="badge warn is-aggr-chip" title="${esc(tip)}">below NVIDIA’s spacing</span> ` +
        (p.summary ? esc(p.summary) + " " : "") : "";
    return warning + `order/register optimizer${forceMark}${off.length ? ` (${esc(off.join(", "))} off)` : ""} ` +
      `<b>p${p.patch_id}</b>: moved ` +
      `${p.n_moved}/${p.n_region}, renamed ${p.n_renamed}` +
      (p.plan?.coalesced ? "" : `, model makespan ${p.model_makespan} &larr; ${p.static_stall_sum_before}`) +
      `${p.regcount ? `, regcount &rarr; ${p.regcount}` : ""}` +
      `${p.degraded_to_reorder_only ? " (reorder-only: rename pool spent)" : ""}` +
      (refreshed === undefined ? "" : ` — ${refreshed.exact
        ? "<b>active SASS/dependencies refreshed</b>"
        : `<b>analysis refresh incomplete</b>: ${esc(refreshed.error)}`}`) +
      ` — <b>hardware verdict required</b>: run &#9656; compare (bit-exact or bust)` + kbrPlanNote(p);
  }

  async function requestActiveSass(name, target) {
    let exact = false, error = "";
    if (window.AppLive && typeof AppLive.refreshActiveSass === "function") {
      try {
        const result = await AppLive.refreshActiveSass({ name, target });
        if (result?.superseded) return result;
        if (result && result.ok === true) exact = true;
        else error = (result && result.error) || "active-cubin analysis refresh returned no exact-success proof";
      } catch (e) {
        error = `active-cubin analysis refresh failed: ${String(e)}`;
      }
    } else {
      error = "active-cubin analysis refresh is unavailable in this UI build";
    }
    return { exact, error };
  }

  function refreshActiveView({ exact }) {
    clearRunPanel();
    if (!exact && window.AppLive && AppLive.rerenderSass) {
      try { AppLive.rerenderSass(); } catch (e) { }
    }
    decorate();
  }

  async function kboxResched(ask = optRequest()) {
    if (!canEdit() || busy) return;
    const name = NAME, fn = FUNC(), epoch = kernelEpoch, startPatch = historyStatus().active;
    if (ask.error) { kbrBanner(`<span class="se-reason">optimize: ${esc(ask.error)}</span>`); return; }
    const force = ask.body.force, more = searchWords();
    FORCE_FOR = null;            // this request takes force (the paint below drops it from optimize's dot)
    const forceMark = (force ? ` <span class="se-force-used">(forced)</span>` : "") +
      (more.length ? ` <span class="se-note">(${esc(more.join(", "))})</span>` : "");
    busy = true; busyName = NAME; syncParts();
    paintChip();
    kbrBanner(KElapsed.wait(`order/register optimizer${forceMark}…`, performance.now()));
    if (window.KBusy) KBusy.begin("optimize", { op: "optimize", host: "#sePaneStatus", pane: "sass", alive: () => busy });
    let p = null, status = 0;
    try {
      const body = Object.assign({ name }, ask.body);
      if (fn) body.function = fn;
      const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/kbox_reschedule", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
      status = r.status;
      p = await r.json();
    } catch (e) { p = null; }
    busy = false; syncParts();
    if (window.KBusy) KBusy.end("optimize");
    if (epoch !== kernelEpoch) return;
    paintChip();
    if (!p) {
      kbrBanner(`<span class="se-reason">order/register optimizer${forceMark}: network/JSON error (HTTP ${status || "?"})</span>`);
      return;
    }
    if (!p.ok) {
      const steer = /no measured tables/i.test(String(p.error || ""))
        ? ` <span class="se-note">The optimizer's tables are per-arch — pick a supported compile target (e.g. sm_120a &middot; RTX-PRO-6000) in the Source pane's target selector, recompile, then rerun.</span>`
        : "";
      kbrBanner(`<span class="se-reason">order/register optimizer${forceMark} REFUSED (${esc(p.stage || status)}): ${esc(p.error || "")}</span>` + steer);
      return;
    }
    if (!p.applied) {
      kbrBanner(`order/register optimizer${forceMark}: <b>no-op</b> — ${esc(p.reason || "")}` +
        // a reason that already says what force does (kbox_resched._nothing_gained) is not told it twice
        (force || ask.body.effort === "obvious" || /\bforce\b/i.test(p.reason || "") ? "" : ` <span class="se-note">Tick <b>force</b> in optimize's dialog and run again: it schedules again without the gain checks.</span>`) +
        kbrPlanNote(p));
      return;
    }
    const banner = kbrBanner(kbrApplied(p, forceMark));
    // A status probe can reload the same patch and bump PGEN. Only install history over the patch we started on, or
    // over this reply's own patch when a history refresh in flight already made it active.
    const nowActive = P ? historyStatus().active : null;
    if (!P || (nowActive !== startPatch && nowActive !== p.patch_id)) {
      if (readsStack()) refreshPatches(true);
      return;
    }
    busy = true; busyName = NAME; syncParts();
    if (!Number.isInteger(p.active_patch) && Number.isInteger(p.patch_id)) p.active_patch = p.patch_id;
    historyChanged(p);
    // The refresh belongs to this patch: an undo, another patch or a rebuild (P reset) supersedes it, while a reload
    // of the same history keeps the active patch.
    const applied = P && P.active_patch;
    const refreshed = await requestActiveSass(name, p);
    busy = false; syncParts();
    if (refreshed.superseded || epoch !== kernelEpoch || !P || P.active_patch !== applied) return;
    paintChip();
    refreshActiveView(refreshed);
    // Refresh completes the same result. A dismissed or replaced banner stays gone.
    if (banner?.isConnected) kbrBanner(kbrApplied(p, forceMark, refreshed));
    if (!refreshed.exact && fn && window.LatView && window.LatView.markStale)
      window.LatView.markStale(fn,
        `p${p.patch_id} order/register optimizer is active but its exact analysis refresh failed — displayed timings may describe the original`,
        latRecomputeAction(fn));
  }

  const OP = () => (window.OutputPane || null);
  function clearRunPanel() {
    if (OP() && OP().markStale) OP().markStale("the patch stack changed since this run");
  }
  function stackSummary() {
    const stack = (P && P.stack) || [];
    if (!stack.length) return null;
    return { top: "p" + stack[stack.length - 1].id, branches: Math.max(0, stack.length - 1) };
  }
  function armLaunch(verb) {
    if (!canEdit() || busy) return null;
    if (!window.LaunchPanel) return null;
    return LaunchPanel.arm({ kind: "artifact", name: NAME, fn: FUNC(), stack: stackSummary() }, verb);
  }
  function armRun() { armLaunch("run"); }
  async function armProfile() {
    const armed = armLaunch("profile");
    if (!armed) return null;
    await armed;
    return LaunchPanel.launch("profile");
  }

  function announceResult(kind, r, fn, req) {
    try {
      const detail = { kind, payload: r || null, name: NAME, fn: fn || FUNC() };
      if (typeof req === "string" && req) detail.req = req;
      document.dispatchEvent(new CustomEvent("kscope:result", { detail }));
    } catch (e) { }
  }
  function ownBuild(capture, opts, name, fn) {
    if (!(opts && opts.phase_a && NAME === name && FUNC() === fn)) return null;
    return OP()?.adoptCapture?.(capture, true) || null;
  }
  function latestResult(opts) {
    if (!(opts && opts.phase_a)) return true;
    return (typeof opts.latest !== "function" || opts.latest()) &&
      !(window.AppLive && AppLive.activePatch && AppLive.activePatch());
  }
  function dropped(spin, what, why) {
    if (spin != null && OP() && OP().clearBusy)
      OP().clearBusy('<span class="badge warn">' + esc(what) + ' dropped</span> <span class="se-reason">' +
                     esc(why || "the kernel changed while it ran") + "</span>", spin);
  }

  const powerPress = (L) => !!(L.bench && L.phased_timing && L.phased_timing !== "off");

  /**
   * Executes a live `/api/sassrun` run or A/B comparison for the active kernel and patch stack.
   * @param {?object} opts Dispatch options carrying `launch`, `phase_a`, `early`, and `resume`.
   * @returns {Promise<?object>}
   */
  async function runCompare(opts) {
    if (!canEdit() || busy) return null;
    const name = NAME;
    const stack = P.stack || [];
    const sent = opts?.resume && Number.isInteger(opts.resume.patch_id) ? opts.resume.patch_id : null;
    const top = sent !== null ? (sent > 0 ? { id: sent } : null) : stack.length ? stack[stack.length - 1] : null;
    const fn = FUNC();
    let capture = OP()?.beginCapture?.("run", { afterRun: opts?.afterRun });
    const L = (opts && opts.launch) || {};
    const sides = opts && opts.phase_a ? { mode: null, twin: false } : compareSides(L, top);
    busy = true; busyName = NAME; paintChip();
    const what = !OP() ? "" : opts?.progress ? (L.bench ? 'timing&hellip;' : 'running&hellip;') :
      (!top && !(opts && opts.phase_a) && markerTwinBase() ? twinRunWords()
      : 'running ' + (opts && opts.phase_a ? 'the fresh (phase-A) build'
        : !top ? 'the original cubin'
        : (sides.mode === "original" ? 'original + ' : sides.mode === "ref" ? 'ref + ' : '') + 'p' + top.id)) +
      (L.bench ? (powerPress(L) ? ' + power readings' : ' + timing it') : '') + ' on the GPU&hellip;';
    const spin = OP() && OP().showBusy(what, { op: L.bench ? "time" : "run", step: true, cancelId: L.cancel_id, startedAt: opts?.progressStartedAt });
    let r, status = 0, runId = null, resent = false;
    try {
      const body = runRequestBody(opts, { name, fn, top });
      recordRunBody(body, fn);
      Panes.withCancelId(body, L);
      const early = opts && opts.phase_a && opts.early ? opts.early : null;
      let ahead = early || opts?.resume ? null : takeAhead(body);
      if (ahead) {
        window.LaunchPanel?.requestSent?.(L.cancel_id, { op: "sassrun", req_id: ahead.reqId, name: ahead.name });
        ahead.wait.say = waitLine(spin, what);
        const got = await ahead.reply;
        if (ahead.expect && !measuredAs(got.json, ahead.expect)) ahead = null;
        else { status = got.status; runId = got.runId; r = got.json; }
      }
      if (!ahead && early && early.result) {
        status = early.code || 200;
        r = early.result;
      } else if (!ahead) {
        if (early && early.token && !(window.KboxLink && KboxLink.view && KboxLink.view().on))
          body.early_run_token = early.token;
        const resp = await postPress("api/sassrun", body, waitLine(spin, what), opts?.resume);
        status = resp.status; runId = resp.runId; resent = !!resp.rateResent;
        r = await resp.json();
      }
    } catch (e) {
      busy = false; paintChip();
      if (OP()?.captureCurrent?.(capture) || (capture = ownBuild(capture, opts, name, fn)))
        OP().showRun({ ok: false, code: "run failed", error: "server unreachable" }, { fn, verb: L.bench ? "time" : "run", power: powerPress(L), capture });
      else dropped(spin, L.bench ? "time" : "run");
      return { line: "run failed — server unreachable" };
    }
    busy = false; paintChip();
    if (opts && opts.phase_a && !resent && status >= 400 && status < 500 &&
        r && r.stage === "request" && !runId &&
        !(status === 429 && Panes.withCancelId({}, L).cancel_id && PanesBase.tooFast(429, r))) return null;
    if (opts && opts.phase_a && !resent && ((r && (r.code || r.stage)) === "phase_a_gone")) return null;
    if (!OP()?.captureCurrent?.(capture) && !(capture = ownBuild(capture, opts, name, fn))) {
      dropped(spin, L.bench ? "time" : "run");
      return (opts && opts.phase_a) ? { stale: true } : null;
    }
    const latest = latestResult(opts);
    if (latest)
      announceResult(L.bench || (r && (r.benchmark || (r.patched && r.patched.benchmark))) ? "time" : "run", r, fn, opts?.req);
    const stale = latest ? {} : { stale: true };
    const alone = sides.twin ? { text: TWIN_ALONE, tip: TWIN_ALONE_TIP } : null;
    const aloneHtml = alone ? ' &middot; <span class="se-note" title="' + esc(alone.tip) +
      '" data-tip="info">' + esc(alone.text) + '</span>' : "";
    if (!r || !r.ok) {
      const redo = { verb: (L.bench && L.bench !== false) ? "time" : "run",
                     patched: !!top && !(opts && opts.phase_a) };
      if (OP()) OP().showRun(r || { ok: false, error: "malformed response" }, { fn, alone, redo, verb: L.bench ? "time" : "run", power: powerPress(L), capture });
      if (window.Boundary && Boundary.gpuLimitCut(r)) return { payload: r, ...stale, line: Boundary.gpuLimitHtml(r) + aloneHtml };
      return { payload: r, ...stale, line: '<span class="badge ' + (r && r.code === "cancelled" ? "warn" : "bad") +
               '">' + esc((r && (r.code || r.stage)) || "run failed") + "</span> " +
               esc((r && r.error) || "malformed response") + aloneHtml };
    }
    const isCompare = !!(r.original && r.patched);
    if (r.phase_a || !isCompare) {
      const b = r.benchmark;
      const ranPatch = !r.phase_a && top && r.patch_id != null && r.patch_id !== 0;
      const ranApply = !r.phase_a && !top && Number.isInteger(r.patch_id) && r.patch_id > 0;
      if (OP()) OP().showRun(r, { fn, phaseA: !!r.phase_a, alone, verb: L.bench ? "time" : "run", power: powerPress(L), capture });
      return { payload: r, ...stale, expected: r.expected_verdict || null,
        line: expectedBadge(r.expected_verdict, r) + "ran the " +
        (r.phase_a ? "fresh (phase-A) build"
                   : ranPatch ? "edited SASS (p" + esc(r.patch_id) + ") alone"
                   : ranApply ? twinRanWords(r.patch_id)
                              : "original cubin") +
        (b && typeof b.median_us === "number"
          ? ' &middot; <b>' + esc(OP() ? OP().fmtUs(b.median_us) : b.median_us + " µs") + '</b> median' : "") +
        aloneHtml +
        (r.pending_verify
          ? ' &middot; <span class="badge warn" title="' + esc((r.pending_verify.note || "")) + '">verify in flight</span>' : "") };
    }
    const b0 = (r.original || {}).benchmark, b1 = (r.patched || {}).benchmark;
    // side 0 is a reference when the reply names one, a patch's run included, else the original under the patch
    const vsRef = !top || !!r.reference;
    const refName = r.reference && OP() && OP().sideNames ? OP().sideNames(r, {}).a : "reference";
    const ranId = top ? top.id : r.patch_id;
    const ran = Number.isInteger(ranId) && ranId > 0 ? "p" + ranId : "the current version";
    if (OP()) OP().showRun(r, { fn, topId: top ? top.id : undefined, verb: L.bench ? "time" : "run", power: powerPress(L), capture });
    const v = r.verdict;
    const timed = (b0 && b1 && b0.median_us > 0 && b1.median_us > 0)
      ? ' &middot; <b>' + esc(OP() ? OP().fmtUs(b1.median_us) : b1.median_us + " µs") + '</b> median (' +
        esc(((b1.median_us / b0.median_us - 1) * 100).toFixed(1)) + '%)' : "";
    return { payload: r,
      line: expectedBadge(r.expected_verdict, r, !!(v && typeof v.pass === "boolean")) +
        ((v && typeof v.pass === "boolean")
      ? compareBadge(r, v) + (vsRef ? " " + esc(ran) + " vs " + esc(refName) : " vs " + esc(ran))
      : vsRef ? "ran " + esc(ran) + " vs " + esc(refName) : "ran original vs " + esc(ran)) + timed,
      expected: r.expected_verdict || null };
  }

  function compareBadge(r, v) {
    const so = r.outcome != null ? (typeof r.outcome === "object" ? r.outcome : {}) : null;
    const st = so ? (typeof so.state === "string" && so.state ? so.state : "malformed") : null;
    if (so && st !== "pass" && st !== "identical")
      return '<span class="badge ' + (st === "fail" ? "bad" : "warn") + '" title="' +
        esc(so.note != null ? String(so.note) : "") + '">outputs ' + esc(st) + '</span>';
    return v.pass ? '<span class="badge ok"' +
        (so && so.tolerance && so.tolerance.text ? ' title="' + esc("tolerance in force: " + so.tolerance.text) + '"' : "") +
        '>outputs ' + esc((so && so.word) || "accepted") + '</span>'
                  : '<span class="badge bad">outputs rejected</span>';
  }

  function expectedBadge(ev, r, quiet) {
    const so = r && r.outcome != null ? (typeof r.outcome === "object" ? r.outcome : {}) : null;
    const st = so ? (typeof so.state === "string" && so.state ? so.state : "malformed") : null;
    if (so && st !== "pass" && st !== "identical" && !(ev && ev.pass === false))
      return quiet ? "" : '<span class="badge ' + (st === "fail" ? "bad" : "warn") + '" title="' +
        esc(so.note != null ? String(so.note) : "") + '">outputs ' + esc(st) + '</span> ';
    if (!ev || typeof ev.pass !== "boolean") return "";
    const outs = ev.outputs || {};
    const bad = Object.keys(outs).filter((k) => outs[k] && outs[k].pass === false);
    const detail = bad.map((k) => {
      const o = outs[k];
      return k + ": " + (o.n_bad != null ? o.n_bad + "/" + o.numel + " off" : "off") +
        (typeof o.max_abs === "number" ? ", max |Δ| " + o.max_abs.toPrecision(3) : "");
    }).join("; ");
    return ev.pass
      ? '<span class="badge ok" title="every output matched the plan\'s expected values">expected PASS</span> '
      : '<span class="badge bad" title="' + esc(detail) + '">expected FAIL' +
        (bad.length ? " (" + esc(bad.join(", ")) + ")" : "") + '</span> ';
  }

  if (typeof document !== "undefined") {
    document.addEventListener("kscope:working", () => {
      OP()?.forgetRead("timing");
      loadStoredTiming();
    });
    document.addEventListener("kscope:ledger-ready", (e) => {
      if (e && e.detail && e.detail.name === NAME) loadStoredTiming();
    });
    document.addEventListener("kscope:subject", (e) => {
      const d = e && e.detail;
      const a = window.AppLive && AppLive.artifact && AppLive.artifact();
      if (d && d.phase === "ready") {
        if (a && !LIVE && String(a.file || "").replace(/\.json$/, "") === NAME && AppLive.isLive &&
            AppLive.isLive(a.entry, a.file)) { setKernel(a.data, a.file, a.entry); return; }
        loadStoredTiming(); resumePresses(); return;
      }
      if (!d || d.phase !== "prepare") return;
      if (a) setKernel(a.data, a.file, a.entry);
    });
    document.addEventListener("kscope:verdict-adopted", (e) => {
      const f = e && e.detail && e.detail.file;
      if (f && String(f).replace(/\.json$/, "") === NAME && Panes.allowRun() && LIVE)
        refreshPatches(true);
    });
  }

  window.SassEdit = {
    setKernel, historyChanged, historyGeneration: () => PGEN,
    sassTracePressBody: () => ST.sassTracePressBody(),
    optAsked, publicOptimizeTip: PUBLIC_TIP,
    rerunSanitized: (...a) => SP.rerunSanitized(...a),
    runRequestBody: (...a) => SP.runRequestBody(...a),
    recordRunBody: (...a) => SP.recordRunBody(...a),
    subject: () => ({ name: NAME, live: LIVE }),
    runCompare, runProfile, runKtime, stackSummary,
    ktimeBlocks: () => (P ? { name: NAME, top: stackTop(),
                              sass_blocks: P.sass_blocks,
                              older: SERVES_BLOCKS === false } : null),
    loadKtime: (...a) => SK.loadKtime(...a),
    refreshKtimeRuns: () => SK.refreshKtimeRuns(),
    loadStoredProfile: (...a) => SK.loadStoredProfile(...a),
    storedProfileReply: (...a) => SK.storedProfileReply(...a),
    ledgerTimed: (...a) => SK.ledgerTimed(...a),
    onThisBuild: (...a) => SK.onThisBuild(...a),
    fetchKtime: (runId, name, options) => SK.ktimeGet(Object.assign({ run_id: runId },
                                                     name ? { name } : {}), options),
    loadStoredTiming: () => SK.loadStoredTiming(),
    storedTimingEntry: (...a) => SK.storedTimingEntry(...a),
    runGpuType: () => SP.runGpuType(),
    runSassTrace: (...a) => ST.runSassTrace(...a),
    sassTraceBody: (...a) => ST.sassTraceBody(...a),
    sassTraceGet: (...a) => ST.sassTraceGet(...a),
    fetchSassTracePage: (...a) => ST.fetchSassTracePage(...a),
    refreshSassTraceRuns: () => ST.refreshSassTraceRuns(),
    loadSassTrace: (...a) => ST.loadSassTrace(...a),
    phaseRows: (...a) => SK.phaseRows(...a),
    ktimeStageReport: (...a) => SK.ktimeStageReport(...a),
    pendingRunParams: (...a) => SP.pendingRunParams(...a),
    renderPendingRun: (...a) => SP.renderPendingRun(...a),
    compareMode: (...a) => SP.compareMode(...a),
    applyCompareMode: (...a) => SP.applyCompareMode(...a),
    markerTwinBase: (...a) => SP.markerTwinBase(...a),
    // the history holds SASS edits of the person's, on the stack or undone, which a rebuild would
    // drop (an inline SASS apply is the build's own and comes back with it; a ktime shard is a
    // measurement's, made again)
    sassEdits: () => ((P && P.stack) || []).concat(Object.values((P && P.patches) || {}))
      .some(e => e && typeof e === "object" && e.kind !== "inline-sass" && e.kind !== "ktime-shard"),
    runAhead: (...a) => SP.runAhead(...a),
    dropAhead: () => SP.dropAhead(),
    canRun: () => canEdit() && !busy,
    whyNoRun: () => (!Panes.allowRun() ? "allowRun" : !LIVE ? "live" : !P ? "noHistory"
      : !P.cubin ? "noCubin" : busy ? "busy" : null),
    isBusy: () => busy,
    busyKernel: () => (busy ? busyName : null),
    cubinState: () => ({ live: LIVE, loaded: !!P,
                         cubin: !!(P && P.cubin), name: NAME,
                         fetching: FETCHING > 0 }),
  };
})();
