"use strict";
// The launch pane's Warp timeline capture form: capture settings, marks,
// sections and the plan preview (launchpane.js assembles the parts).
globalThis.LaunchParts = globalThis.LaunchParts || {};
LaunchParts.ktime = function (S, T) {
  const { BLOCKS_PICK, CAPTURE_HELP, CAPTURE_MODES, CAPTURE_NAMES, CLASS_HELP,
    CLASS_PRESET_LABEL, HOMES_LABELS, HOMES_MODES, KT, KTIME_LEFT_WHY, LATENCY_LABELS, LATENCY_MODES, LATENCY_NAMES, LOOP_HELP, LOOP_MENU,
    LOOP_MODES, LOOP_NAMES, LOOP_REMOVED_NOTE, LS_LOOPS, QUICK_PRIORITIES, REGISTER_LABELS, REGISTER_MODES,
    RING_SCOPES, RING_STORAGES, isRingLoop, STAMPS, STAMPS_AS, STAMPS_NAMES, ktimeCostText, ktimeStampedText,
    ktimeStampsModeFits,
    SCHEDULE_DEFAULT, SCHEDULE_HINTS, SCHEDULE_MODES, SECTIONS_TIP, SETTLE_CHOICES, SETTLE_NAMES, STORE_CACHES, VERBS,
    WARP_HELP, esc, hasVerb,
    homesOf, kindOf, ktimeClassEdit, ktimeClassPreset, ktimeClasses, ktimeKeepFallback,
    ktimeLoopCounts, ktimeOmissionAt, ktimeOpcodes, ktimeOptions, ktimeOutsideLine,
    ktimePlanLine, ktimePlanMarks, ktimeQuickPriority, ktimeSectionsEdit, ktimeSectionsOf,
    ktimeSectionsText, ktimeSelection, ktimeSettleEdit, ktimeSettleOf, ktimeSummaryParts,
    ktimeWarpControl, ktimeWarpEdit, ktimeWarpFields, ktimeWarpPreset, ktimeWarpsChip, latencyShown, loopModeOf,
    lsSetRaw,
    markBase, plural, registerModeOf, sameSubject, scheduleOf, sectionsHint, timesBlocks,
    userTypes } = LaunchRules;
  const { $, apiDead, blocksLabel, captureChanged, ktimeClassControl, ktimeMarksWhy,
    ktimePoints, livePreview, markPlaced, marksInfo, marksParamNow, marksRead, previewStale,
    refreshKtimeBlocks, refreshMarks, sassBlockCount, sassBlocksWhy, saveCapture, typeIsMarks,
    viewerSubject } = T;

  // One fold, "Capture settings", holds every choice under its summary line: the mode buttons, the everyday rows
  // and the Advanced fold. Control names and values are the request contract.
  // The everyday rows hide their hint line, so their tooltip says what the row is for, then the current choice.
  const nowTip = (hint, tip) => hint ? tip + " Now: " + hint + "." : tip;
  function ktimeRow(name, control, hint, tip, attrs, forId) {
    return `<div class="lx-kt-item"${attrs || ""} title="${esc(tip || hint)}" data-tip="help">` +
      `<label class="lx-kt-name"${forId ? ` for="${forId}"` : ""}>${esc(name)}</label>` +
      `<span class="lx-kt-ctl">${control}</span>` +
      `<small class="lx-kt-help" title="${esc(hint)}" data-tip="info">${esc(hint)}</small></div>`;
  }
  // tooltips.js keeps an open tip's text in data-kstip, not title.
  function setTipText(el, text) {
    const open = el.hasAttribute("data-kstip");
    el.setAttribute(open ? "data-kstip" : "title", text);
    const pop = open && document.getElementById("ktTip");
    if (pop && !pop.hidden && (el.getAttribute("aria-describedby") || "").split(/\s+/).includes(pop.id)) pop.textContent = text;
  }
  // An open tip whose words are no longer true must close.
  function clearTipText(el) {
    const pop = document.getElementById("ktTip");
    const open = !!pop && !pop.hidden && (el.getAttribute("aria-describedby") || "").split(/\s+/).includes(pop.id);
    el.removeAttribute("title"); el.removeAttribute("data-kstip");
    if (open && window.KTooltips && KTooltips.hide) KTooltips.hide();
  }
  // An info tip (helptips.js): the words are on screen with help tips off too.
  function setHint(h, text) {
    if (!h) return;
    h.textContent = text;
    setTipText(h, text);
  }
  const optionsOf = (values, cur, label) => values.map(v =>
    `<option value="${esc(v)}"${String(v) === String(cur) ? " selected" : ""}>${esc(label(v))}</option>`).join("");
  const RING_SIZES = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
  const GLOBAL_RING_SIZES = RING_SIZES.concat([262144, 524288, 1048576]);
  // A ring in global memory may be up to 1 MiB per warp; one in shared memory up to 128 KiB.
  const ringSizes = (K) => K.ring_storage === "global" ? GLOBAL_RING_SIZES : RING_SIZES;
  const bytesText = (n) => n >= 1048576 ? (n / 1048576) + " MiB" : n < 1024 ? n + " B" : n / 1024 + " KiB";

  // Each option's tooltip, written for a CUDA programmer who has never used this tool: what the option does and
  // when to change it. The form's rows and the settings table's rows show the same words.
  const TIPS = {
    mode: "What the capture records: waits, warp lifetimes, or where a hung kernel is stuck. Detailed waits " +
      "times each wait, to show where warps stall and for how long. Direct times every wait in one build by " +
      "storing each clock read as it is taken, for a big kernel. Warp lifetimes records only when each warp " +
      "starts and ends, so the kernel runs almost unchanged. Hang is for a kernel that never finishes: it shows " +
      "where each warp is stuck.",
    stamps: "What the capture stamps, and so what it costs the kernel. Automatic stamps only the mbarrier waits " +
      "of a kernel that has them, keeping their early and recent firings. Loop passes adds the branches that " +
      "count how often each loop went round. Every point times every wait, which can slow a big kernel by half.",
    coverage: "Quick times only the waits one launch can record: faster, for a first look. A kernel can have " +
      "more timed waits than one launch can record, so by default the capture splits them over several launches " +
      "of the kernel (shards) and merges the results.",
    quickPriority: "With one shard, which waits to keep when they do not all fit. Those near the start, the " +
      "middle or the end of the SASS; waits you force in the points JSON are always kept.",
    latency: "How much of each wait's time to measure: the stall alone, or the full latency too. Exposed counts " +
      "only the cycles a warp stood still at a wait. Total + hidden also measures the full latency, from the " +
      "instruction it waits on to the wait, and how much of it other work hid; that costs one register per such " +
      "wait. The default does this for global loads only. Direct's default is the stall alone.",
    keep: "What a timed wait inside a loop (or all waits when ring scope is all waits) records. Last " +
      "iteration is cheapest. Early + recent and Early keep a per-warp ring in shared or global " +
      "memory; shared memory can lower occupancy, while global writes straight to device memory.",
    keepDirect: "Which firings of a repeated wait a Direct capture keeps. Last iteration keeps the newest one of " +
      "every wait, and counts how often each loop went round. Early + recent and Early keep a log of each " +
      "warp's latest firings instead, so a wait that fired only early may have none left.",
    ring: "Ring bytes per warp for early + recent or early. Auto picks the largest shared-memory " +
      "ring that keeps occupancy, or a budget-fitted global ring. More bytes keep more iterations.",
    ringStorage: "Where the ring keeps its clocks. Shared memory (the default) is copied out when each warp exits. " +
      "Global memory writes each clock straight to device memory, up to 1 MiB per warp: it takes no shared " +
      "memory and works with clusters, but adds a global store inside your loops.",
    ringScope: "Which timed waits use the ring. Loops only (the default) rings the waits inside loops. All waits " +
      "rings every timed wait, so a kernel without loops records its history too.",
    registers: "How far the capture may raise the kernel's register count for its timing code. The default " +
      "allows it while the grid still runs in as many waves on this GPU. Keeping the count may leave waits " +
      "untimed; allowing lower occupancy times them all but can change the kernel's speed.",
    settle: "How long each warp sleeps after its last clock read before it writes its clocks out. The sleep " +
      "keeps those stores from slowing warps that are still working. None is right for most kernels; pick " +
      "persistent kernel (1 ms) for a kernel whose warps loop over a work queue.",
    settleNs: "A settle time of your own, in nanoseconds, up to 20 ms.",
    limits: "How long the capture may take before it stops and fails. One limit is for one GPU launch, the " +
      "other for the whole capture with its time in the queue. Blank uses the defaults.",
    dispatch: "The longest one GPU launch of the capture may run, in seconds. Blank: 120 s, or 5 s for Hang.",
    total: "The longest the whole capture may take, its time in the queue included, in seconds. Blank: the " +
      "server's default.",
    schedule: "What the capture may change so the timed kernel stays correct. Timing code between your " +
      "instructions can break the stall counts and wait barriers the compiler set. Repair (the default) fixes only " +
      "what broke, proven refuses instead, reschedule re-solves the whole kernel, and force builds anyway, marked " +
      "unverified.",
    buffer: "Device memory per launch for the recorded clocks. Auto fits the capture into a budget and may record " +
      "fewer CTAs or loop iterations; give it more when the timeline says warps or iterations were left out.",
    registerCap: "The most registers per thread the timed build may use. The count includes the two the timing " +
      "code reserves. Blank: Registers decides. This is not the compiler's -maxrregcount.",
    shardsCap: "The most launches the timed waits may be split over (blank: 8). Fewer is faster; more lets every " +
      "wait be timed.",
    homes: "Where each clock reading is kept until the warp's exit writes it out. Uniform registers (one per " +
      "warp) are the cheapest, ordinary registers the other choice. Auto picks uniform unless the warp's threads " +
      "have diverged there. Change it only when a build runs out of one kind of register.",
    waitShape: "Where the two clock reads sit around a timed wait. Auto picks a legal shape at each wait; bracket " +
      "and waitmove force one. Change it only to compare the two.",
    l2: "A cache hint on the stores that write each warp's clocks out when it exits. Evict first marks them " +
      "as NVCC marks streaming stores, asking the cache to drop those lines before the kernel's own data, which " +
      "warps still running may need. It costs no cycles. Normal leaves them plain stores.",
    pointsJson: "Every point the capture times, as JSON. Its keys are force, skip, kinds, classes, opcodes, " +
      "opcode_rule, anchors and sections. The controls above write it; edit it for what they cannot say, such as a " +
      "clock at one SASS address.",
    warpsJson: "The Warps row as JSON; a change on either side shows on both. Its keys are ctas, smids, early, " +
      "late, unit, by and max_warps.",
    marks: "Your marks get a clock too, so the timeline shows the time between them. A mark is " +
      "__mark__(\"name\") in the source, or a SASS row's ⚑ cell.",
    plan: "Shows which waits the capture will time and what that costs, without using the GPU.",
    reset: "Put this kernel's capture settings back to the defaults.",
  };
  // The capture options as rows of the settings table (docs/SETTINGS.md "Pane rows"): ktime.capture.<key>, the key a
  // control's data-kt names. They are this kernel's pane state, so the table reads and changes them here, through
  // the same S.KTCAPTURE edit the controls make. [key, label, type, options (values), default, help]
  const sel = (values) => values.map(String);
  // A row's help is the same TIPS text as the form's tooltip for it.
  const CAPTURE_ROWS = [
    // "" until a mode is chosen: the serve then picks one (ktimePicked), so asking for Detailed is a change
    ["capture_mode", "Capture mode", "select", CAPTURE_MODES, "", TIPS.mode],
    ["stamps", "Stamps", "select", STAMPS, "", TIPS.stamps],
    ["quick", "One shard (quick)", "bool", null, false, TIPS.coverage],
    ["latency", "Wait latency", "select", LATENCY_MODES, null, TIPS.latency],     // the capture mode's own default
    ["loops", "Keep in loops", "select", LOOP_MODES, LOOP_MODES[0], TIPS.keep],
    ["ring_bytes", "Ring per warp", "select", [""].concat(sel(GLOBAL_RING_SIZES)), "", TIPS.ring],
    ["ring_storage", "Ring storage", "select", RING_STORAGES, "smem", TIPS.ringStorage],
    ["ring_scope", "Ring scope", "select", RING_SCOPES, "loops", TIPS.ringScope],
    ["register_mode", "Register growth", "select", REGISTER_MODES, null, TIPS.registers],
    ["settle", "Settle before exit stores", "select", SETTLE_CHOICES, "none", TIPS.settle],
    ["settle_ns", "Settle (ns)", "text", null, "", TIPS.settleNs],
    ["timeout", "Dispatch limit (s)", "text", null, "", TIPS.dispatch],
    ["total_timeout", "Total limit (s)", "text", null, "", TIPS.total],
    ["homes", "Stamp homes", "select", HOMES_MODES, "auto", TIPS.homes],
    ["wait_shape", "Wait shape", "select", ["auto", "bracket", "waitmove"], "auto", TIPS.waitShape],
    ["store_cache", "Exit store L2 priority", "select", STORE_CACHES, "normal", TIPS.l2],
    ["schedule", "Schedule", "select", SCHEDULE_MODES, SCHEDULE_DEFAULT, TIPS.schedule],
    ["readback_bytes", "Capture buffer", "select", [""].concat([8, 16, 32, 64, 128, 256].map(n => String(n * 1048576))), "", TIPS.buffer],
    ["max_registers", "Register cap", "text", null, "", TIPS.registerCap],
    ["max_shards", "Shards cap", "text", null, "", TIPS.shardsCap],
    ["points", "Points JSON", "text", null, "", TIPS.pointsJson],
    ["warps", "Warps JSON", "text", null, "", TIPS.warpsJson],
    ["marks", "Time the marks", "bool", null, true, TIPS.marks],
  ];
  const CAPTURE_ID = (key) => "ktime.capture." + key;  function captureValue(key) {
    const K = S.KTCAPTURE || {};
    switch (key) {
      case "capture_mode": return CAPTURE_MODES.includes(K.capture_mode) ? K.capture_mode : "";
      case "quick": return !!K.quick;
      case "latency": return latencyShown(K);
      case "loops": return S.KTLOOPS;
      case "register_mode": return registerModeOf(K.register_mode, K.capture_mode);
      case "settle": return ktimeSettleOf(K);
      case "homes": return homesOf(K.homes);
      case "marks": return S.KTMARKS !== "off";
      default: {
        const row = CAPTURE_ROWS.find(r => r[0] === key);
        return K[key] == null || K[key] === "" ? row[4] : String(K[key]);
      }
    }
  }
  // Mark timing on or off, as its toggle does: off keeps the person's selection, and on brings it back.
  function marksSwitch(on) {
    if (on && S.KTMARKS === "off") S.KTMARKS = S.KTMARKSLAST && S.KTMARKSLAST.sub === S.SUB ? S.KTMARKSLAST.marks : undefined;
    else if (!on && S.KTMARKS !== "off") { S.KTMARKSLAST = { sub: S.SUB, marks: S.KTMARKS }; S.KTMARKS = "off"; }
  }
  // A mode the person picks, without the serve's words for one it picked (launchrun.js).
  const modeEdit = (mode) => ({ capture_mode: mode, mode_note: null, mode_why: null });
  // A Stamps choice sets the mode and the loops it runs with (launchrules.js STAMPS_AS) in `next` -> those loops.
  // They are this kernel's alone: the default keep for a new kernel stays the person's own choice of it.
  function stampsEdit(next, value) {
    if (!STAMPS.includes(value)) throw new Error("stamps must be one of: " + STAMPS.map(v => v || '""').join(", "));
    const as = STAMPS_AS[value];
    Object.assign(next, modeEdit(as.capture_mode), { stamps: value });
    return as.loops;
  }
  // The capture's measured cost for the current Stamps choice on this kernel (launchrun.js keeps it per choice), while
  // the form still asks for that choice as it is: another mode, keep or Waits type is a capture nobody measured.
  const costNow = (K) => {
    const as = STAMPS_AS[K.stamps || ""];
    // Quick, a shard cap, a section or points JSON that chooses points make another capture too (ktimeStampsOf)
    if (!as || !ktimeStampsModeFits(K.stamps || "", K.capture_mode) || loopModeOf(S.KTLOOPS) !== as.loops || S.KTTYPE
        || K.quick || K.max_shards || /"(kinds|classes|opcodes|opcode_rule|force|skip|sass_blocks|anchors|sections)"/
          .test(String(K.points || "")))
      return "";
    const c = ktimeCostText((K.costs || {})[K.stamps || "auto"]);
    return c ? c + " measured" : "";
  };
  // A keep the person picks is a capture the serve's words for its pick no longer describe.
  const keepEdit = () => ({ mode_note: null, mode_why: null });
  const COST_TIP = "Measured: in this kernel's last capture with this choice, warps took that many times as long " +
    "from entry to exit as with only those two stamps, run in the same dispatch.";
  // The control's own edit, for a value the table checked: -> why it refused, or nothing.
  function setCapture(key, value) {
    if (!S.SUB || !hasVerb(S.SUB, "ktime")) return "no kernel with a Warp timeline is open";
    if (S.BUSY) return "the Launch pane is busy: ask again when the run ends";
    let next = Object.assign({}, S.KTCAPTURE), loops = S.KTLOOPS;
    try {
      if (key === "loops") { loops = loopModeOf(value); Object.assign(next, keepEdit()); }
      else if (key === "settle") next = ktimeSettleEdit(next, value, value === "custom" ? next.settle_ns : undefined);
      else if (key === "settle_ns") next = ktimeSettleEdit(next, "custom", value);
      else if (key === "capture_mode") Object.assign(next, modeEdit(value));
      else if (key === "stamps") loops = stampsEdit(next, value);
      else if (key !== "marks") next[key] = value;
      if (key === "ring_storage" && value !== "global" && Number(next.ring_bytes) > 131072) next.ring_bytes = "";
      if (key === "ring_scope" && value === "all" && !isRingLoop(loops)) loops = "ring";
      ktimeOptions(next);
    } catch (e) { return String((e && e.message) || e); }
    if (key === "loops" || (key === "ring_scope" && value === "all" && loops !== S.KTLOOPS)) {
      S.KTLOOPS = loops; S.KTLOOPSSET = true; S.KTLOOPSGONE = false; lsSetRaw(LS_LOOPS, loops);
    } else if (key === "stamps") {
      S.KTLOOPS = loops; S.KTLOOPSSET = true; S.KTLOOPSGONE = false;
    }
    S.KTCAPTURE = next;
    if (key === "marks") marksSwitch(!!value);
    S.KTPREVIEW = null; S.KTERROR = "";
    saveCapture();
    announceSections();               // the SASS pane's section marks follow the points, as after the person's edit
    T.paint();
    return undefined;
  }
  if (window.KSettings && KSettings.define)
    for (const [key, label, type, options, dflt, help] of CAPTURE_ROWS)
      KSettings.define(Object.assign({ id: CAPTURE_ID(key), cat: "ktime", label, type, help, page: "index",
        pane: { get: () => captureValue(key), set: (v) => setCapture(key, v) } },
        // how long a capture may hold the GPU is a spending limit, so it stays the person's
        key === "timeout" || key === "total_timeout" ? { agent: false, agentWhy: "a GPU time limit: the person's" } : {},
        options ? { options: options.map(v => ({ v, l: v === "" ? "auto" : v })) } : {},
        dflt != null ? { default: dflt } : {}));
  // The person's own edits and a kernel switch reach the table's readers (the agent's state) once they paint.
  const notifyCapture = () => {
    if (window.KSettings && KSettings.paneChanged) for (const r of CAPTURE_ROWS) KSettings.paneChanged(CAPTURE_ID(r[0]));
  };
  // Every control of the form holds one row: data-kt names its key; the composed controls write points or warps.
  const CAPTURE_MARKS = [["[data-kt-mode]", "capture_mode"], ["[data-kt-settle]", "settle"],
    ["[data-kt-quick], [data-kt-class], [data-kt-sections]", "points"], ["[data-kt-warp]", "warps"],
    ["#lxKtMarks", "marks"]];
  function markCaptureControls(root) {
    root.querySelectorAll("[data-kt]").forEach(el => { el.dataset.setting = CAPTURE_ID(el.dataset.kt); });
    for (const [q, key] of CAPTURE_MARKS) root.querySelectorAll(q).forEach(el => { el.dataset.setting = CAPTURE_ID(key); });
  }
  // `true` is every mark, {except} every mark but those, by name or by base name (ktime_marks.py expand_request).
  function marksRiding() {
    return marksRidingOf(marksParamNow());
  }
  // An explicit engine list counts its timed entries.
  function marksRidingOf(m) {
    if (m === undefined || m === null || m === false) return 0;
    if (Array.isArray(m) && m.some(x => x && typeof x === "object"))
      return m.filter(x => x && (x.at != null || x.first != null)).length;
    const mi = marksInfo();
    if (!mi) return 0;
    const out = m && Array.isArray(m.except) ? m.except : null;
    const rides = (name) => m === true ||
      (out ? !out.includes(name) && !out.includes(markBase(name))
        : Array.isArray(m) && (m.includes(name) || m.includes(markBase(name))));
    return mi.list.filter(x => markPlaced(x) && rides(x.name)).length;
  }
  function ktimeTypeHint() {
    const p = ktimePoints();
    const id = S.KTCLASSCUSTOM ? "custom" : ktimeClassPreset(p, null, S.KTTYPE);
    const t = id === "custom" ? null : KT.byId(id, userTypes());
    if (t) return t.builtin ? t.hint : KT.describe(t);
    const sig = KT.signature(p);
    if (!sig) return "a kinds filter from the points JSON";
    return sig.waits === "every" && !sig.blocks ? "pick classes, opcodes or blocks"
      : KT.describe(Object.assign(sig, { opcodes: ktimeOpcodes(p) }));
  }
  const OWNED_POINTS = ["classes", "opcodes", "sass_blocks", "quick_priority", "marks"];
  function ktimeEngineText() {
    const K = S.KTCAPTURE, bits = [];
    // a direct capture keeps no ring, brackets every wait and is one build, so those choices are greyed for it
    const direct = K.capture_mode === "direct", ring = isRingLoop(S.KTLOOPS) && !direct;
    if (ring && (K.ring_storage || "smem") === "global") bits.push("global-memory ring");
    if (ring && (K.ring_scope || "loops") === "all") bits.push("ring on all waits");
    if (homesOf(K.homes) !== "auto") bits.push("homes " + (K.homes === "auto-unsafe" ? "auto (unsafe)" : K.homes));
    if ((K.wait_shape || "auto") !== "auto" && !direct) bits.push("wait shape " + K.wait_shape);
    if ((K.store_cache || "normal") !== "normal") bits.push("L2 evict first");
    const settle = ktimeSettleOf(K);
    if (settle === "persistent" && !direct) bits.push("settle 1 ms");
    else if (settle === "custom") bits.push("settle " + K.settle_ns + " ns");
    if (K.timeout) bits.push("≤" + K.timeout + " s dispatch");
    if (K.total_timeout) bits.push("≤" + K.total_timeout + " s total");
    // a hang capture builds as proven whatever the choice says (ktime/schedule.py)
    if (K.capture_mode !== "hang" && scheduleOf(K.schedule) !== SCHEDULE_DEFAULT) bits.push("schedule " + scheduleOf(K.schedule));
    if (K.readback_bytes) bits.push(Number(K.readback_bytes) / 1048576 + " MiB buffer");
    if (K.max_registers) bits.push("≤" + K.max_registers + " registers");
    if (K.max_shards && !direct) bits.push("≤" + K.max_shards + " shards");
    const p = ktimePoints();
    if (Object.keys(p).some(k => !OWNED_POINTS.includes(k) && !(k === "kinds" && Array.isArray(p.kinds) && !p.kinds.length)))
      bits.push("points JSON");
    return bits.length ? bits.join(" · ") : "all auto";
  }
  // A capture times the patch stack's top (SassEdit stackTop) while the SASS pane
  // may list another version, so loops are counted only on the timed listing.
  function timedPatch() {
    const kb = window.SassEdit && SassEdit.ktimeBlocks ? SassEdit.ktimeBlocks() : null;
    const name = S.SUB && kindOf(S.SUB) === "artifact" ? S.SUB.name : null;
    return kb && name && kb.name === name && Number.isInteger(kb.top) ? kb.top : null;
  }
  // 0 = the original compile; null when the page cannot say.
  function shownPatch() {
    const A = window.AppLive;
    if (!A || typeof A.activeSass !== "function") return null;
    const fn = S.SUB && S.SUB.fn;
    const peek = typeof A.patchPeek === "function" ? A.patchPeek() : null;
    // a capture's kept cubin is no version of the history, so the page cannot name it here
    if (peek && peek.fn === fn) return Number.isInteger(peek.patch_id) ? peek.patch_id : null;
    const act = A.activeSass() || {};
    const pre = typeof A.isPrePatchSassView === "function" && A.isPrePatchSassView();
    const activeView = typeof A.isActiveSassView !== "function" || A.isActiveSassView();
    // The active node's rows are on screen only once installed for this function.
    return Number.isInteger(act.patch_id) && act.patch_id > 0 && activeView && !pre &&
      Array.isArray(act.exact_functions) && act.exact_functions.includes(fn) ? act.patch_id : 0;
  }
  const versionWord = (pid) => pid ? "p" + pid : "the original";
  function sassLoopCount() {
    try {
      const v = viewerSubject();
      if (!v || !S.SUB || !sameSubject(S.SUB, v)) return null;
      const timed = timedPatch(), shown = shownPatch();
      if (timed == null || shown == null || timed !== shown) return null;
      const cur = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
      const flow = cur && cur.flow;
      const blocks = flow && Array.isArray(flow.blocks) ? flow.blocks : null;
      // the unreachable tail (the self-branch after EXIT) is no loop
      const dead = new Set(flow && flow.flags && Array.isArray(flow.flags.unreachable_blocks)
        ? flow.flags.unreachable_blocks : []);
      return blocks ? blocks.filter(b => b && b.loop_header && !dead.has(b.id)).length : null;
    } catch (e) { return null; }
  }
  // The plan's count, else the timed listing's loops; "timing p5" when the pane shows another version.
  function loopsLegend() {
    const live = livePreview();
    const counts = live ? ktimeLoopCounts(live) : null;
    const timed = counts && S.KTPREVIEWPID != null ? S.KTPREVIEWPID : timedPatch();
    const shown = shownPatch();
    const other = timed != null && shown != null && timed !== shown;
    const tip = other ? "The capture times " + versionWord(timed) + "; the SASS pane shows " +
      versionWord(shown) + ", so its loops are not counted here" : "";
    const say = (text, none) => ({ text: text + (other ? " · timing " + versionWord(timed) : ""), none, tip });
    if (counts && !counts.loops) return say("no loops in this kernel", true);
    if (counts && !counts.inLoops)
      return say("none of the " + plural(counts.points, "point") + " sits in a loop · keep changes nothing", false);
    if (counts)
      return say(counts.inLoops + " of " + plural(counts.points, "point") + " sit in " +
        plural(counts.loopsWithPoints, "loop"), false);
    const n = sassLoopCount();
    if (n === 0) return say("no loops in this kernel", true);
    if (n) return say(plural(n, "loop") + " in this kernel · only their points change", false);
    return say("only the points inside a loop change", false);
  }
  // While the keep is the fallback for a removed mode, its help line says so instead of what keep does.
  // A direct capture keeps loop firings in its log, each warp's latest ones, whichever ring was chosen.
  const keepHint = () => S.KTLOOPSGONE ? LOOP_REMOVED_NOTE
    : S.KTCAPTURE.capture_mode === "direct" && S.KTLOOPS !== "last" ? "each warp's latest firings, in the capture's log"
    : LOOP_HELP[S.KTLOOPS];
  // The tooltip also says what the loops of this kernel make of the choice (the legend a group box once showed).
  const keepTip = () => {
    const l = loopsLegend();
    return (S.KTLOOPSGONE ? "First + last was removed, so this is last iteration now. " : "") +
      (S.KTCAPTURE.capture_mode === "direct" ? TIPS.keepDirect : TIPS.keep) + " Here: " + l.text + "." + (l.tip ? " " + l.tip + "." : "");
  };
  function ktimeSettleHint(choice) {
    return choice === "persistent" ? (S.KTCAPTURE.capture_mode === "direct"
      ? "no sleep: Direct stores each clock as it is taken" : "sleep 1 ms before the exit stores")
      : choice === "custom" ? "sleep before the exit stores, up to 20 ms"
      : "no sleep before the exit stores";
  }
  const launchesHint = (K) => K.capture_mode === "direct"
    ? "one build for every wait" + (K.quick ? ", no overhead control" : "")
    : K.quick ? "one shard, one launch, no overhead control: a first look"
    : "at most " + (+K.max_shards || 8) + " shards · quick = one";
  function ktimeFocusKey(host) {
    const a = document.activeElement;
    if (!a || !host.contains(a) || a === host) return null;
    const attr = ["kt", "ktClass", "ktWarp", "ktQuick", "ktSettle", "mk", "mkAll"].find(k => a.dataset[k] != null);
    const sel = a.id ? "#" + a.id
      : attr ? `[data-${attr.replace(/[A-Z]/g, c => "-" + c.toLowerCase())}="${a.dataset[attr]}"]` +
        // The attribute: a checkbox without one still reads value "on".
        (a.type === "checkbox" && a.getAttribute("value") ? `[value="${a.getAttribute("value")}"]` : "")
      : null;
    return sel ? { sel, start: a.selectionStart, end: a.selectionEnd } : null;
  }
  function paintKtimeForm() {
    const host = $("ktCapture");
    if (!host) return;
    if (!hasVerb(S.SUB, "ktime")) {
      host.innerHTML = "";
      return;
    }
    S.KTFOCUS = S.KTFOCUS || ktimeFocusKey(host);
    const K = S.KTCAPTURE, mode = CAPTURE_MODES.includes(K.capture_mode) ? K.capture_mode : "detailed";
    const lat = latencyShown(K);
    const settle = ktimeSettleOf(K);
    const keepMenu = LOOP_MENU.concat(S.KTLOOPS === "immediate" ? ["immediate"] : []);
    const legend = loopsLegend();
    const modeLabels = { detailed: "Detailed waits", direct: "Direct", lifetime: "Warp lifetimes", hang: "Hang" };
    host.innerHTML = `<div class="lx-kt-form" id="lxKtForm"><div class="lx-kt-head">` +
      `<details class="op-kt-settings lx-kt-options" id="lxKtOptions"${S.KTOPEN ? " open" : ""}>` +
        `<summary aria-label="Warp timeline capture settings"><b>Capture settings</b><span id="lxKtSummary"></span></summary>` +
        `<div class="op-kt-settingsbody">` +
        `<div class="lx-kt-modebar" id="lxKtCaptureItem">` +
          `<div class="lx-kt-modegroup" role="group" aria-label="Warp timeline capture mode">` +
            CAPTURE_MODES.map(m => `<button type="button" class="lx-kt-mode" data-kt-mode="${m}" ` +
              `aria-pressed="${m === mode}" title="${esc(CAPTURE_HELP[m])}" data-tip="help">` +
              `<span>${modeLabels[m]}</span></button>`).join("") + `</div>` +
          `<select id="lxKtCapture" data-kt="capture_mode" aria-label="Warp timeline capture mode" hidden>` +
            optionsOf(CAPTURE_MODES, mode, m => CAPTURE_NAMES[m]) + `</select>` +
          `<span class="lx-kt-watchdog" id="lxKtWatchdogSlot" hidden></span>` +
          `<span class="lx-kt-modehint" id="lxKtModeHint" role="status"></span>` +
        `</div>` +
        // lx-kt-noloops greys the loop rows of a kernel without loops (execpane.css)
        `<div class="lx-kt-basic${legend.none ? " lx-kt-noloops" : ""}" id="lxKtBasic">` +
          // each choice says what it cost this kernel the last time it ran
          ktimeRow("Stamps", `<select id="lxKtStamps" data-kt="stamps" aria-label="What the Warp timeline stamps">` +
            optionsOf(STAMPS, K.stamps || "", v => {
              const c = ktimeCostText((K.costs || {})[v || "auto"]);
              return STAMPS_NAMES[v] + (c ? " · " + c : "");
            }) + `</select>`, "", TIPS.stamps, ` id="lxKtStampsItem"`, "lxKtStamps") +
          ktimeRow("Waits", ktimeClassControl(null, ktimeOpcodes(ktimePoints()).join(", "), S.KTSAVENAME) +
            `<span class="lx-kt-marks" id="lxKtMarks" hidden>` +
              `<button type="button" class="lx-kt-mk" id="lxKtMarksOn" aria-pressed="false">⚑ <span class="lx-kt-mkn">marks</span></button>` +
              `<button type="button" class="lx-kt-mkl" id="lxKtMarksList" aria-haspopup="true" aria-expanded="false" ` +
                `aria-controls="lxKtMarksPop" aria-label="choose marks" title="Choose which of your marks this capture times" data-tip="help">▾</button>` +
              `<span class="lx-kt-mpop" id="lxKtMarksPop" role="group" aria-label="marks" hidden></span></span>`,
            ktimeTypeHint(), CLASS_HELP, ` id="lxKtTimeItem"`, "lxKtType") +
          ktimeRow("Coverage", `<select id="lxKtQuick" data-kt="quick" aria-label="Warp timeline coverage">` +
            `<option value="all">all shards</option><option value="quick"${K.quick ? " selected" : ""}>one shard (quick)</option></select>` +
            `<select data-kt-quick="priority" aria-label="Warp timeline quick priority"${K.quick ? "" : " hidden"} title="${esc(TIPS.quickPriority)}" data-tip="help">` +
            QUICK_PRIORITIES.map(p => `<option value="${p}"${p === ktimeQuickPriority(K.points) ? " selected" : ""}>prioritise ${p}</option>`).join("") +
            `</select>`,
            launchesHint(K), TIPS.coverage, ` id="lxKtLaunchItem"`, "lxKtQuick") +
          ktimeRow("Warps", ktimeWarpControl(), "capture limit · display limit is separate", WARP_HELP, ` id="ktWarpSel"`) +
          ktimeRow("Sections", `<input id="lxKtSections" data-kt-sections type="text" spellcheck="false" ` +
            `placeholder="whole kernel" aria-label="profiled SASS sections" value="${esc(ktimeSectionsText(K.points))}">`,
            sectionsHint(K), nowTip(sectionsHint(K), SECTIONS_TIP), ` id="lxKtSectionsItem"`, "lxKtSections") +
          ktimeRow("Latency", `<select id="lxKtLatency" data-kt="latency" aria-label="Warp timeline wait latency measure">` +
            optionsOf(LATENCY_MODES, lat, m => LATENCY_NAMES[m]) + `</select>`,
            LATENCY_LABELS[lat], nowTip(LATENCY_LABELS[lat], TIPS.latency), ` id="lxKtLatencyItem"`, "lxKtLatency") +
          ktimeRow("In loops", `<select id="lxKtLoops" data-kt="loops" aria-label="Warp timeline loop mode">` +
            optionsOf(keepMenu, S.KTLOOPS, m => LOOP_NAMES[m]) + `</select>`,
            keepHint(), keepTip(), ` id="lxKtLoopsItem"${S.KTLOOPSGONE ? ` data-kt-keep-gone=""` : ""}`, "lxKtLoops") +
          ktimeRow("Ring", `<select id="lxKtRing" data-kt="ring_bytes" aria-label="ring size per warp"><option value="">auto</option>` +
            ringSizes(K).map(n => `<option value="${n}"${Number(K.ring_bytes) === n ? " selected" : ""}>${bytesText(n)}</option>`).join("") + `</select>`,
            "per warp · auto = the largest ring that keeps occupancy", TIPS.ring,
            ` id="lxKtRingItem"${isRingLoop(S.KTLOOPS) ? "" : " hidden"}`, "lxKtRing") +
          ktimeRow("Registers", `<select id="lxKtRegMode" data-kt="register_mode" aria-label="Warp timeline register growth">` +
            optionsOf(REGISTER_MODES, registerModeOf(K.register_mode, K.capture_mode), m => REGISTER_LABELS[m]) + `</select>`,
            ktimeRegisterHint(), nowTip(ktimeRegisterHint(), TIPS.registers), ` id="lxKtRegisterItem"`, "lxKtRegMode") +
          // What the keep choice changes outside loops, shown only while it is not the default or the plan fell back.
          `<div class="lx-kt-outside" id="lxKtOutside">` +
            `<span class="lx-kt-otext"><span class="lx-kt-otag">outside loops:</span> ` +
            `<span id="lxKtOutsideText"></span></span></div>` +
        `</div>` +
        `<details class="lx-kt-more" id="lxKtMore"${S.KTMORE ? " open" : ""}><summary>Advanced` +
          `<span class="lx-kt-enginesum" id="lxKtEngineSum"></span></summary><div class="lx-kt-grid lx-kt-engine">` +
        // The ring's storage and scope, shown with the Ring row while a ring keeps the loop waits.
        ktimeRow("ring storage", `<select id="lxKtRingStorage" data-kt="ring_storage" aria-label="ring storage">` +
          optionsOf(RING_STORAGES, K.ring_storage || "smem", m => m === "global" ? "global memory" : "shared memory") + `</select>`,
          "global: no shared memory, up to 1 MiB per warp", TIPS.ringStorage,
          ` id="lxKtRingStorageItem"${isRingLoop(S.KTLOOPS) ? "" : " hidden"}`, "lxKtRingStorage") +
        ktimeRow("ring scope", `<select id="lxKtRingScope" data-kt="ring_scope" aria-label="ring wait scope">` +
          optionsOf(RING_SCOPES, K.ring_scope || "loops", m => m === "all" ? "all waits" : "loops only") + `</select>`,
          "which timed waits use the ring", TIPS.ringScope,
          ` id="lxKtRingScopeItem"${isRingLoop(S.KTLOOPS) || legend.none || (K.ring_scope || "loops") === "all" ? "" : " hidden"}`, "lxKtRingScope") +
        ktimeRow("settle", `<select id="lxKtSettle" data-kt-settle="choice" aria-label="settle before the exit stores">` +
          optionsOf(SETTLE_CHOICES, settle, c => SETTLE_NAMES[c]) + `</select>` +
          `<input id="lxKtSettleNs" data-kt="settle_ns" type="number" min="0" max="20000000" step="1000" placeholder="ns" ` +
          `aria-label="settle ns" title="${esc(TIPS.settleNs)}" data-tip="help" ` +
          `value="${esc(K.settle_ns == null ? "" : K.settle_ns)}"${settle === "custom" ? "" : " hidden"}>`,
          ktimeSettleHint(settle), TIPS.settle, ` id="lxKtSettleItem"`, "lxKtSettle") +
        ktimeRow("limits", `<span class="lx-kt-dispatch" id="lxKtDispatchCtl"><label for="lxKtTimeout" id="lxKtDispatchLabel">dispatch</label> ` +
          `<input id="lxKtTimeout" data-kt="timeout" type="number" min="1" max="600" step="any" size="5" placeholder="120" aria-label="dispatch limit s" ` +
          `title="${esc(TIPS.dispatch)}" data-tip="help" value="${esc(K.timeout || "")}"> s</span> · total ` +
          `<input data-kt="total_timeout" type="number" min="0" step="any" size="5" placeholder="auto" aria-label="total limit s" ` +
          `title="${esc(TIPS.total)}" data-tip="help" value="${esc(K.total_timeout || "")}"> s`,
          "one dispatch · the whole run", TIPS.limits, ` id="lxKtLimitsItem"`, "lxKtTimeout") +
        ktimeRow("schedule", `<select id="lxKtSchedule" data-kt="schedule" aria-label="Warp timeline schedule">` +
          optionsOf(SCHEDULE_MODES, scheduleOf(K.schedule), m => m === SCHEDULE_DEFAULT ? m + " (default)" : m) + `</select>`,
          SCHEDULE_HINTS[scheduleOf(K.schedule)], TIPS.schedule, ` id="lxKtScheduleItem"`, "lxKtSchedule") +
        ktimeRow("buffer", `<select id="lxKtBuffer" data-kt="readback_bytes" aria-label="Warp timeline capture buffer budget"><option value="">auto</option>` +
          [8, 16, 32, 64, 128, 256].map(n => `<option value="${n * 1048576}"${Number(K.readback_bytes) === n * 1048576 ? " selected" : ""}>${n} MiB</option>`).join("") + `</select>`,
          "more room for warps and ring history", TIPS.buffer, "", "lxKtBuffer") +
        ktimeRow("register cap", `<input id="lxKtRegisters" data-kt="max_registers" type="number" min="3" max="255" placeholder="auto" value="${esc(K.max_registers || "")}">`,
          "most registers per thread", TIPS.registerCap, "", "lxKtRegisters") +
        ktimeRow("shards cap", `<input id="lxKtShards" data-kt="max_shards" type="number" min="1" max="32" placeholder="8" value="${esc(K.max_shards || "")}">`,
          "most launches the points may be split over", TIPS.shardsCap, "", "lxKtShards") +
        ktimeRow("homes", `<select id="lxKtHomes" data-kt="homes" aria-label="Warp timeline stamp home policy">` +
          optionsOf(HOMES_MODES, homesOf(K.homes), m => m === "auto-unsafe" ? "auto (unsafe)" : m) + `</select>`,
          HOMES_LABELS[homesOf(K.homes)], TIPS.homes, ` id="lxKtHomesItem"`, "lxKtHomes") +
        ktimeRow("wait shape", `<select id="lxKtWaitShape" data-kt="wait_shape" aria-label="Warp timeline wait shape">` +
          optionsOf(["auto", "bracket", "waitmove"], K.wait_shape || "auto", m => m) + `</select>`,
          "where the clock reads sit around a wait", TIPS.waitShape, "", "lxKtWaitShape") +
        ktimeRow("L2 priority", `<select id="lxKtStoreCache" data-kt="store_cache" aria-label="Warp timeline exit store cache policy">` +
          optionsOf(STORE_CACHES, K.store_cache || "normal", m => m === "normal" ? "normal" : "evict first") + `</select>`,
          "for the exit stores", TIPS.l2, "", "lxKtStoreCache") +
        ktimeRow("points JSON", `<input id="lxKtPointsJson" data-kt="points" type="text" spellcheck="false" placeholder='{"force":["0x310"]}' value="${esc(K.points || "")}">`,
          "force, skip, kinds, classes, opcodes, opcode_rule, anchors", TIPS.pointsJson, "", "lxKtPointsJson") +
        ktimeRow("warp JSON", `<input id="lxKtWarpsJson" data-kt="warps" type="text" spellcheck="false" placeholder='{"smids":[0,3],"early":2,"late":2,"unit":"cta"}' value="${esc(K.warps || "")}">`,
          "the warps row as JSON; edit either side", TIPS.warpsJson, "", "lxKtWarpsJson") +
        `</div></details>` +
        `</div></details>` +
      `<div class="lx-kt-actions"><button type="button" id="lxKtPlan" aria-describedby="lxKtPlanHelp" data-tip="help">Check capture plan</button>` +
        `<span id="lxKtPlanHelp" class="se-note">no GPU needed</span>` +
        `<button type="button" class="lx-kt-reset" id="lxKtReset" title="${esc(TIPS.reset)}" data-tip="help">reset</button></div>` +
      `</div></div>` +
      `<div id="lxKtError" role="status"></div>`;
    paintKtimeSummary();
  }
  function paintKtimeSummary() {
    const sum = $("lxKtSummary");
    if (sum) {
      sum.previousElementSibling.textContent = "Capture settings";
      // The line names every choice; it shows only while the fold is closed (execpane.css), since open, the rows
      // under it do. Closed, its words are its name, so no label stands in for them.
      if (S.KTOPEN) sum.parentElement.setAttribute("aria-label", "Warp timeline capture settings");
      else sum.parentElement.removeAttribute("aria-label");
      const parts = ktimeSummaryParts(S.KTCAPTURE, S.KTLOOPS, marksRiding());
      sum.innerHTML = parts.map(b => `<span class="lx-kt-sb"${b.k ? ` data-k="${esc(b.k)}"` : ""}>${esc(b.v)}</span>`)
        .join(`<span class="lx-kt-sbsep"> · </span>`);
    }
    const eng = $("lxKtEngineSum");
    if (eng) eng.textContent = " · " + ktimeEngineText();
    const out = $("lxKtOutsideText"), box = $("lxKtOutside");
    if (out) {
      const live = livePreview();
      out.textContent = ktimeOutsideLine(S.KTLOOPS, live, S.KTCAPTURE.capture_mode);
      // The plan runs another mode than asked: the engine's whole note is the tooltip.
      const fb = ktimeKeepFallback(S.KTLOOPS, live);
      if (fb && fb.note) { out.title = window.Ktimeline && Ktimeline.plainNote ? Ktimeline.plainNote(fb.note) : fb.note; out.dataset.tip = "info"; }
      else { out.removeAttribute("title"); delete out.dataset.tip; }
      box.classList.toggle("lx-kt-outside-on", S.KTLOOPS !== "last");
      box.classList.toggle("lx-kt-outside-warn", !!fb);
    }
    const reset = $("lxKtReset");
    if (reset) reset.classList.toggle("lx-kt-reset-on", captureChanged());
    const err = $("lxKtError");
    if (err) paintKtimeError(err);
  }
  // The plan check's line. A refusal that has a short sentence shows it, with the serve's whole sentence in a
  // fold under it. The whole form is drawn again on every change (paintKtimeForm), so whether the fold is open
  // is the panel's own state (S.KTERRORFOLD names the refusal whose fold is open), set by the click itself.
  function paintKtimeError(err) {
    const said = S.KTERRORSHORT && S.KTERROR && S.KTERRORSHORT.error === S.KTERROR ? S.KTERRORSHORT : null;
    if (said) {
      const key = said.short + "\n" + said.error;
      if (err.dataset.refusal !== key) {
        err.dataset.refusal = key;
        err.innerHTML = window.KBoundaryCatalog.shortFoldHtml(said.short, said.error, esc);
        err.querySelector("summary").addEventListener("click", (ev) => {
          ev.preventDefault();
          S.KTERRORFOLD = S.KTERRORFOLD === key ? null : key;
          const shown = $("lxKtError");
          if (shown) paintKtimeError(shown);
        });
      }
      const fold = err.querySelector("details"), open = S.KTERRORFOLD === key;
      if (fold.open !== open) fold.open = open;
      return;
    }
    delete err.dataset.refusal;
    if (!S.KTERROR) S.KTERRORFOLD = null;
    KElapsed.show(err, KElapsed.escape(S.KTERROR ||
      (S.KTMARKSWAIT ? "Reading this kernel's marks before the " + S.KTMARKSWAIT + "…" : "") ||
      S.KTWARN || ktimeMarksWhyLive()), !!(S.KTMARKSWAIT && !S.KTERROR), S.marksStartedAt);
  }
  function ktimeMarksWhyLive() {
    const mi = marksInfo();
    return mi && !mi.loading ? ktimeMarksWhy() : "";
  }
  // The loop count lives in the In loops row's tooltip, and a kernel with no loops greys that row
  // unless ring scope is "all waits".
  function paintLoopsLegend() {
    const basic = $("lxKtBasic"), row = $("lxKtLoopsItem");
    if (!basic || !row) return;
    // a direct capture's log keeps the repeats of code outside loops too, such as a helper called many times
    const l = loopsLegend(), allWaits = (S.KTCAPTURE.ring_scope || "loops") === "all"
      || S.KTCAPTURE.capture_mode === "direct";
    basic.classList.toggle("lx-kt-noloops", l.none && !allWaits);
    [row, ...row.querySelectorAll("select")].forEach(el => setTipText(el, keepTip()));
    const sel = $("lxKtLoops");
    if (sel) sel.disabled = S.BUSY || (l.none && !allWaits) || ["lifetime", "hang"].includes(S.KTCAPTURE.capture_mode);
  }
  function ktimeRegisterHint() {
    const hints = {
      "no-change": "keep the kernel's register count",
      "same-occupancy": "extra registers, same occupancy step",
      "same-waves": "more registers while the grid takes no more waves on this GPU",
      "lower-occupancy": "more registers, even if occupancy falls",
    };
    return hints[registerModeOf(S.KTCAPTURE.register_mode, S.KTCAPTURE.capture_mode)];
  }
  function setKtimeSettingsOpen(open) {
    S.KTOPEN = !!open;
    const capture = $("lxKtOptions");
    if (capture && capture.open !== S.KTOPEN) capture.open = S.KTOPEN;
    paintKtimeSummary();
  }
  // Open while the kernel has no capture (and on a first visit, until the tab knows), so the form shows; closed once
  // it has one, so the timeline is not pushed below the settings that made it. The reader's choice wins, and an
  // error that opened it stays.
  function setKtimeHasCapture(has) {
    S.KTHAS = !!has;
    if ((S.KTERROR || S.KTWARN) && S.KTOPEN) return paintKtimeSummary();
    setKtimeSettingsOpen(S.KTUSEROPEN != null ? S.KTUSEROPEN : !S.KTHAS);
  }
  // The tab's "All options": open opens this fold and the engine's, as the reader's choice; closed gives both back to
  // how they start, so a kernel with no capture keeps its form open.
  function setKtimeAllOpen(on) {
    S.KTUSEROPEN = on ? true : null;
    S.KTMORE = !!on;
    const more = $("lxKtMore");
    if (more) more.open = !!on;
    setKtimeSettingsOpen(on || !S.KTHAS);
  }
  // The ⚑ toggle: on by default when the function has marks; its list unchecks single marks.
  function markWhere(m) {
    const at = m.first && m.last ? m.first + "–" + m.last : m.at || "";
    const o = m.origin && typeof m.origin === "object" ? m.origin : null;
    if (m.source === "cuda") return (o ? (o.file || "source") + ":" + (o.line == null ? "?" : o.line) : "source") + (at ? " → " + at : "");
    if (m.source === "block" || m.source === "sass_block")
      return "block" + (o && o.block != null ? " " + o.block : "") + (o && o.line != null ? ", line " + o.line : "") + (at ? " · " + at : "");
    return "SASS " + (at || (m.was ? "was " + m.was : ""));
  }
  function paintMarksControl() {
    const box = $("lxKtMarks");
    if (!box) return;
    const mi = marksInfo();
    const on = $("lxKtMarksOn"), listBtn = $("lxKtMarksList"), pop = $("lxKtMarksPop");
    const all = mi && mi.supported ? mi.count : 0;
    box.hidden = !all;
    if (!all) { pop.hidden = true; listBtn.setAttribute("aria-expanded", "false"); S.KTMARKSOPEN = false; return; }
    const forced = typeIsMarks(), minimal = S.KTCAPTURE.capture_mode === "lifetime";
    const n = mi.placed, riding = marksRiding();
    const live = !minimal && (forced || S.KTMARKS !== "off");
    on.querySelector(".lx-kt-mkn").textContent = minimal ? "marks ignored" : !live ? "marks off"
      : riding === n ? "marks " + n : "marks " + riding + " of " + n;
    on.setAttribute("aria-pressed", String(live));
    on.classList.toggle("lx-kt-mk-on", live);
    on.classList.toggle("lx-kt-mk-ignored", minimal);
    on.disabled = S.BUSY;
    // Markers only times the marks and lifetimes time none, so the toggle changes
    // neither (aria-disabled keeps the tooltip a disabled button would lose).
    on.setAttribute("aria-disabled", String(forced || minimal));
    on.title = minimal ? "Warp lifetimes records only each warp's start and end, so your marks are ignored"
      : forced ? "Markers only times your marks and nothing else; untick single marks in the list ▾"
      : S.KTMARKS === "off" ? "Your marks are left out of this capture. Click to time them too. " + TIPS.marks
      : TIPS.marks + " Click to leave them out of this capture.";
    on.dataset.tip = "help";
    listBtn.disabled = S.BUSY || minimal;
    pop.hidden = !S.KTMARKSOPEN || minimal;
    listBtn.setAttribute("aria-expanded", String(!pop.hidden));
    if (!pop.hidden) paintMarksList();
  }
  function paintMarksList() {
    const pop = $("lxKtMarksPop"), mi = marksInfo();
    if (!pop || !mi) return;
    const skip = S.KTMARKS && typeof S.KTMARKS === "object" ? S.KTMARKS.skip : [];
    const off = S.KTMARKS === "off" && !typeIsMarks();
    const F = window.FnNames;
    const fn = S.SUB && S.SUB.fn ? (F && F.label ? F.label(String(S.SUB.fn)) : String(S.SUB.fn)) : "";
    const focus = ktimeFocusKey(pop);
    pop.innerHTML = `<span class="lx-kt-mphead"><b>marks</b> · ${esc(fn)}` +
      `<span class="lx-kt-mpact"><button type="button" data-mk-all="1"${off ? " disabled" : ""}>all</button>` +
      `<button type="button" data-mk-all="0"${off ? " disabled" : ""}>none</button></span></span>` +
      mi.list.map((m, i) => {
        const placed = markPlaced(m);
        // A mark the serve expects the engine to refuse is still timed: the capture decides; this only warns.
        const warn = placed ? String(m.at_why || m.span_why || "") : "";
        const why = String((placed ? warn || m.note : m.why) || "");
        const tip = why || String(m.text || "");
        const glyph = !placed ? "◇" : m.kind === "bracket" ? "┌" : "⚑";
        return `<label class="lx-kt-mrow${placed ? "" : " lx-kt-mnot"}${warn ? " lx-kt-mwarn" : ""}"` +
            `${tip ? ` title="${esc(tip)}" data-tip="info"` : ""}>` +
          `<input type="checkbox" data-mk="${i}"${!off && placed && !skip.includes(m.name) ? " checked" : ""}${off || !placed ? " disabled" : ""}>` +
          `<span class="lx-kt-mg" aria-hidden="true">${glyph}</span>` +
          `<span class="lx-kt-mname">${esc(m.name)}</span>` +
          `<span class="lx-kt-mwhere">${esc(markWhere(m))}</span>` +
          `<span class="lx-kt-mstat">${esc((m.status || "placed").replace("_", " "))}${warn ? " · may not time" : ""}${why ? " ▸" : ""}</span></label>`;
      }).join("") +
      `<span class="lx-kt-mfoot">${off ? "Marks are off for this capture: ⚑ turns them on."
        : "An unchecked mark stays out of the next capture."}</span>`;
    const names = mi.list.map(m => m.name);
    pop.querySelectorAll("input[data-mk]").forEach(cb => cb.onchange = () => {
      const unchecked = [...pop.querySelectorAll("input[data-mk]")]
        .filter(x => !x.checked && !x.disabled).map(x => names[+x.dataset.mk]);
      S.KTMARKS = unchecked.length ? { skip: [...new Set(unchecked)] } : undefined;
      S.ktimeChanged(true);
    });
    pop.querySelectorAll("button[data-mk-all]").forEach(b => b.onclick = () => {
      S.KTMARKS = b.dataset.mkAll === "1" ? undefined : { skip: [...new Set(names)] };
      S.ktimeChanged(true);
    });
    if (focus) { const el = pop.querySelector(focus.sel); if (el) el.focus(); }
  }
  function setMarksListOpen(open, focusFirst) {
    S.KTMARKSOPEN = !!open;
    paintMarksControl();
    const pop = $("lxKtMarksPop");
    if (S.KTMARKSOPEN && focusFirst && pop) {
      const first = pop.querySelector("input[data-mk]:not(:disabled)") || pop.querySelector("button:not(:disabled)");
      if (first) first.focus();
    }
  }
  function announceSections() {
    const key = JSON.stringify(ktimeSectionsOf(S.KTCAPTURE.points));
    if (key === S.SECTIONS_SAID) return;
    S.SECTIONS_SAID = key;
    try { document.dispatchEvent(new CustomEvent("kscope:ktime-sections")); } catch (e) { /* no listener */ }
  }
  function setSections(text) {
    S.KTCAPTURE = { ...S.KTCAPTURE, points: ktimeSectionsEdit(S.KTCAPTURE.points, text) };
    const f = document.getElementById("lxKtPointsJson");
    if (f) f.value = S.KTCAPTURE.points || "";
    S.syncSectionsField();
    S.ktimeChanged(true);
    saveCapture();
    announceSections();
  }
  function wireKtimeCapture() {
    const options = $("ktCapture"), fold = $("lxKtOptions");
    if (!fold || !options?.firstElementChild) return;
    markCaptureControls(options);
    notifyCapture();
    // tooltips.js opens on the focused element that carries the title, never a label: controls carry their row's title.
    options.querySelectorAll(".lx-kt-item select, .lx-kt-item input").forEach(c => {
      if (c.closest(".lx-kt-cpop, .lx-kt-mpop")) return;
      const owner = c.title ? null : c.parentElement.closest("[title]");
      if (owner) c.title = owner.getAttribute("title");
      if (owner && owner.dataset.tip) c.dataset.tip = owner.dataset.tip;
    });
    setKtimeSettingsOpen(S.KTOPEN);
    // Only a click on the summary is the reader's choice, read at the click: the
    // toggle event comes later and can merge with a code toggle into one event.
    // The click sets KTOPEN too: a repaint before the toggle event would set the fold back.
    const summary = fold.querySelector(":scope > summary");
    if (summary) summary.onclick = (e) => {
      if (e.defaultPrevented) return;
      S.KTUSEROPEN = !fold.open; S.KTOPEN = S.KTUSEROPEN;
      paintKtimeSummary();                 // the rows and the line change in the frame the fold does
    };
    fold.ontoggle = () => {
      if (!fold.isConnected) return;
      setKtimeSettingsOpen(fold.open);
      if (fold.open) { paintLoopsLegend(); if (!apiDead()) refreshMarks(); }
    };
    const more = $("lxKtMore");
    if (more) more.ontoggle = () => { S.KTMORE = more.open; };
    const setTip = (row, text) => [row, ...row.querySelectorAll("select, input")].forEach(el => setTipText(el, text));
    const setRow = (id, hint, tip) => {
      const row = $(id);
      if (!row) return;
      const h = row.querySelector(".lx-kt-help");
      if (h && hint != null) setHint(h, hint);
      if (tip != null) setTip(row, tip);
    };
    const paintRows = () => {
      const K = S.KTCAPTURE;
      const lat = latencyShown(K);
      if ($("lxKtLatency")) $("lxKtLatency").value = lat;      // the mode's own default, until one is chosen
      setRow("lxKtTimeItem", ktimeTypeHint());
      setRow("lxKtLatencyItem", LATENCY_LABELS[lat], nowTip(LATENCY_LABELS[lat], TIPS.latency));
      setRow("lxKtSectionsItem", sectionsHint(K), nowTip(sectionsHint(K), SECTIONS_TIP));
      setRow("lxKtLaunchItem", launchesHint(K));
      setRow("lxKtLoopsItem", keepHint(), keepTip());
      if ($("lxKtLoopsItem")) $("lxKtLoopsItem").toggleAttribute("data-kt-keep-gone", !!S.KTLOOPSGONE);
      for (const id of ["lxKtRingItem", "lxKtRingStorageItem"])
        if ($(id)) $(id).hidden = !isRingLoop(S.KTLOOPS);
      if ($("lxKtRingScopeItem"))
        $("lxKtRingScopeItem").hidden = !(isRingLoop(S.KTLOOPS) || loopsLegend().none || (K.ring_scope || "loops") === "all");
      // The size list follows the storage: a global ring offers up to 1 MiB per warp.
      const ringSel = $("lxKtRing"), want = ringSizes(K);
      if (ringSel && ringSel.options.length !== want.length + 1)
        ringSel.innerHTML = `<option value="">auto</option>` +
          want.map(n => `<option value="${n}"${Number(K.ring_bytes) === n ? " selected" : ""}>${bytesText(n)}</option>`).join("");
      if (ringSel) ringSel.value = K.ring_bytes == null ? "" : String(K.ring_bytes);
      setRow("lxKtRegisterItem", ktimeRegisterHint(), nowTip(ktimeRegisterHint(), TIPS.registers));
      const settle = ktimeSettleOf(K);
      setRow("lxKtSettleItem", ktimeSettleHint(settle));
      if ($("lxKtSettleNs")) $("lxKtSettleNs").hidden = settle !== "custom";
      setRow("lxKtHomesItem", HOMES_LABELS[homesOf(K.homes)]);
      setRow("lxKtScheduleItem", SCHEDULE_HINTS[scheduleOf(K.schedule)]);
    };
    const quickPriority = options.querySelector('[data-kt-quick="priority"]');
    const syncQuickPriority = () => {
      if (!quickPriority) return;
      quickPriority.hidden = !S.KTCAPTURE.quick;
      quickPriority.disabled = S.BUSY || ["lifetime", "hang"].includes(S.KTCAPTURE.capture_mode);
      quickPriority.value = ktimeQuickPriority(S.KTCAPTURE.points);
    };
    const pointsField = options.querySelector('[data-kt="points"]');
    // Another control rewrote the points: the JSON field shows it; its own typing never differs, so the caret stays.
    const syncPointsField = () => {
      const v = S.KTCAPTURE.points || "";
      if (pointsField && pointsField.value !== v) pointsField.value = v;
    };
    // Every change lands here. `fresh`: a change outside KTCAPTURE still drops a plan preview in flight.
    const changed = (fresh) => {
      if (fresh) S.KTCAPTURE = Object.assign({}, S.KTCAPTURE);
      try { ktimeOptions(S.KTCAPTURE); S.KTERROR = ""; }
      catch (e) { S.KTERROR = e.message; }
      syncQuickPriority();
      S.syncSectionsField();
      announceSections();
      S.KTPREVIEW = null;
      paintRows();
      syncCaptureMode();
      paintMarksControl();
      paintKtimePreview();
      saveCapture();
      notifyCapture();
    };
    S.ktimeChanged = (fresh) => { if (options.isConnected) changed(fresh); };
    const sectionsField = options.querySelector("[data-kt-sections]");
    if (sectionsField) sectionsField.onchange = () => {
      try { S.KTCAPTURE = { ...S.KTCAPTURE, points: ktimeSectionsEdit(S.KTCAPTURE.points, sectionsField.value) }; }
      catch (e) { S.KTERROR = e.message; }
      syncPointsField();
      changed();
    };
    S.syncSectionsField = () => {
      const v = ktimeSectionsText(S.KTCAPTURE.points);
      if (sectionsField && sectionsField.value !== v && document.activeElement !== sectionsField) sectionsField.value = v;
    };
    if (quickPriority) quickPriority.onchange = () => {
      try {
        const p = ktimeSelection(S.KTCAPTURE.points, "points") || {};
        p.quick_priority = quickPriority.value;
        S.KTCAPTURE = {...S.KTCAPTURE, points: JSON.stringify(p)};
        syncPointsField();
      } catch (e) { S.KTERROR = e.message; }
      changed();
    };
    syncQuickPriority();
    const warpInputs = [...options.querySelectorAll("[data-kt-warp]")];
    const warpFilters = $("lxKtWarpFilters");
    if (warpFilters) {
      warpFilters.open = S.KTWARPFILTEROPEN;
      warpFilters.ontoggle = () => { S.KTWARPFILTEROPEN = warpFilters.open; };
    }
    const syncWarps = () => {
      let w;
      try { w = ktimeSelection(S.KTCAPTURE.warps, "warps") || {}; }
      catch (e) { /* invalid JSON disables the projected fields */ }
      // Keep draft numeric edits in place until blur: canonicalising each keystroke
      // would erase a digit or hide a count being replaced.
      const editing = warpInputs.some(el => el.tagName === "INPUT" && document.activeElement === el);
      const preset = ktimeWarpPreset(w), shown = ktimeWarpFields(preset);
      warpInputs.forEach(el => {
        const key = el.dataset.ktWarp, i = warpInputs.filter(x => x.dataset.ktWarp === key).indexOf(el);
        el.disabled = S.BUSY || !w || S.KTCAPTURE.capture_mode === "hang";
        if (editing) return;
        if (key in shown) (el.closest("label") || el).hidden = !shown[key];
        if (key === "preset") { el.value = preset; return; }
        if (key === "unit" || key === "by") { el.value = w?.[key] || (key === "unit" ? "warp" : "entry"); return; }
        const value = (key === "ctas" || key === "smids") ? w?.[key]?.[i] : w?.[key];
        el.value = (key === "ctas" || key === "smids") && i === 1 && value === w?.[key]?.[0] ? "" : value ?? "";
      });
      const summary = warpFilters?.querySelector("summary");
      if (summary) {
        const ranges = [["smids", "SM"], ["ctas", "CTA"]].filter(([key]) => Array.isArray(w?.[key]))
          .map(([key, label]) => label + " " + w[key][0] + (w[key][1] !== w[key][0] ? "–" + w[key][1] : ""));
        summary.textContent = ranges.length ? ranges.join(" · ") : "filters";
        summary.classList.toggle("lx-kt-filtered", ranges.length > 0);
        summary.setAttribute("aria-disabled", String(S.BUSY || S.KTCAPTURE.capture_mode === "hang"));
        summary.onclick = e => { if (S.BUSY || S.KTCAPTURE.capture_mode === "hang") e.preventDefault(); };
        if (S.KTCAPTURE.capture_mode === "hang") warpFilters.open = false;
      }
    };
    syncWarps();
    warpInputs.forEach(el => { el[el.tagName === "SELECT" ? "onchange" : "oninput"] = () => {
      const key = el.dataset.ktWarp;
      const group = warpInputs.filter(x => x.dataset.ktWarp === key);
      try {
        const values = group.map(x => x.value);
        const raw = ktimeWarpEdit(S.KTCAPTURE.warps, key, values);
        S.KTCAPTURE = {...S.KTCAPTURE, warps: raw};
        if (key === "preset" && ["1024", "per-cta"].includes(values[0])) {
          S.KTCAPTURE.readback_bytes = String(Math.max(Number(S.KTCAPTURE.readback_bytes) || 0, 32 * 1048576));
          options.querySelector('[data-kt="readback_bytes"]').value = S.KTCAPTURE.readback_bytes;
        }
        options.querySelector('[data-kt="warps"]').value = raw;
        if (key === "preset") syncWarps();
      } catch (e) { S.KTERROR = e.message; }
      changed();
    }; });
    warpInputs.filter(el => el.tagName === "INPUT").forEach(el => { el.onblur = () => syncWarps(); });
    // The type row: the menu and, under Custom…, the class/opcode lists; all write the type-owned keys of points.
    const classInputs = [...options.querySelectorAll("[data-kt-class]")];
    const typeSel = $("lxKtType"), pickBtn = options.querySelector('[data-kt-class="pick"]');
    const opsIn = options.querySelector('[data-kt-class="opcodes"]');
    const nameIn = options.querySelector('[data-kt-class="savename"]');
    const saveBtn = options.querySelector('[data-kt-class="save"]');
    const savedNote = options.querySelector(".lx-kt-csaved");
    const syncClasses = () => {
      let p;
      try { p = ktimeSelection(S.KTCAPTURE.points, "points") || {}; }
      catch (e) { /* invalid JSON disables the projected fields */ }
      const minimal = S.KTCAPTURE.capture_mode === "lifetime";
      const list = p ? ktimeClasses(p) : [], ops = p ? ktimeOpcodes(p) : [];
      const preset = p ? ktimeClassPreset(p, null, S.KTTYPE) : "all";
      const custom = !!p && (S.KTCLASSCUSTOM || preset === "custom");
      const pop = options.querySelector(".lx-kt-cpop");
      if (pop) pop.hidden = !S.KTCLASSOPEN || minimal;
      // The list shows what the choice includes: every wait ticks every class, no waits none.
      const sigNow = p && KT.signature(p);
      const ticked = !sigNow ? list : sigNow.waits === "every" ? KT.POINT_CLASSES : sigNow.waits === "none" ? [] : list;
      const nb = sassBlockCount(), blocks = timesBlocks(p);
      const bopt = typeSel && typeSel.querySelector('option[value="blocks"]');
      if (bopt) { bopt.textContent = blocksLabel(nb); bopt.disabled = !nb; }
      // A disabled option shows no tooltip, so the blocks box says why it is off.
      const bbox = options.querySelector(`input[type="checkbox"][data-kt-class="classes"][value="${BLOCKS_PICK}"]`);
      const bl = bbox && bbox.closest("label");
      if (bl) {
        const why = nb ? "" : sassBlocksWhy();
        if (why) { setTipText(bl, why); bl.dataset.tip = "info"; }
        else { clearTipText(bl); bl.removeAttribute("data-tip"); }
      }
      const mopt = typeSel && typeSel.querySelector('option[value="marks"]');
      if (mopt) {
        const mi = marksInfo(), nm = mi && mi.supported ? mi.placed : 0;
        // An unread list is not "no marks".
        const rd = marksRead();
        mopt.textContent = CLASS_PRESET_LABEL.marks + (nm ? "" : mi && mi.loading ? /* not a wait: an abbreviated value or static text. */ " (…)"
          : rd && !rd.known && rd.error ? " (marks not read)" : " (no marks here)");
        mopt.disabled = !nm;
      }
      classInputs.forEach(el => {
        const key = el.dataset.ktClass;
        el.disabled = S.BUSY || !p || minimal || (el.value === BLOCKS_PICK && !nb);
        if (key === "preset") el.value = custom ? "custom" : preset;
        else if (key === "pick") {
          // The button names what the choice times, so the shut list still says it; a selection the list
          // cannot say (a kinds filter) is the points JSON's.
          const sig = sigNow, open = !!pop && !pop.hidden;
          const waits = !sig ? [] : sig.waits === "none" ? ["no waits"] : sig.waits === "every" ? ["every wait"] : [];
          const chosen = sig ? [...waits, ...list, ...ops, ...(blocks ? ["SASS blocks"] : [])].join(", ") : "points JSON";
          // A preset's choice is named by the type select beside it, so the button says "pick" rather than the same
          // words again; its tip still says what it times.
          const face = sig && !custom ? "pick" : chosen || "pick";
          el.innerHTML = `<span>${esc(face)}</span> ${open ? "▴" : "▾"}`;
          // The whole choice is the tip and the description while the list is shut; open, its rows say it.
          if (chosen && !open) { setTipText(el, sig ? chosen : ktimeTypeHint()); el.dataset.tip = "info"; }
          else { clearTipText(el); el.removeAttribute("data-tip"); }
          el.setAttribute("aria-expanded", String(open));
        } else if (key === "opcodes") { if (document.activeElement !== el) el.value = ops.join(", "); }
        else if (key === "classes") el.checked = el.value === BLOCKS_PICK ? blocks : ticked.includes(el.value);
      });
      if (saveBtn) saveBtn.disabled = S.BUSY || !p || minimal || !String(nameIn && nameIn.value || "").trim();
    };
    syncClasses();
    S.KTSYNCCLASSES = () => { if (options.isConnected) syncClasses(); };
    S.KTFORM = options;
    refreshKtimeBlocks();
    const pointsChanged = (raw) => {
      S.KTCAPTURE = {...S.KTCAPTURE, points: raw};
      syncPointsField(); syncClasses();
    };
    if (pickBtn) pickBtn.onclick = () => { S.KTCLASSOPEN = !S.KTCLASSOPEN; syncClasses(); };
    if (typeSel) typeSel.onchange = () => {
      const v = typeSel.value;
      try {
        if (v === "custom") { S.KTCLASSCUSTOM = true; S.KTCLASSOPEN = true; S.KTTYPE = "custom"; syncClasses(); }
        else {
          // A new type closes the pick list: left open, it covers the rows below it, More's line among them.
          const raw = ktimeClassEdit(S.KTCAPTURE.points, "preset", [v]);
          S.KTCLASSCUSTOM = false; S.KTCLASSOPEN = false;
          S.KTTYPE = v === "all" ? null : v;
          // a Waits choice times waits by their type, so a Stamps choice that names its own kinds gives way to it
          // (Warp lifetimes and Hang keep their mode: they stamp what their modes stamp)
          if (ktimeStampedText(S.KTCAPTURE.stamps) && !["lifetime", "hang"].includes(S.KTCAPTURE.capture_mode)) {
            const next = Object.assign({}, S.KTCAPTURE);
            S.KTLOOPS = stampsEdit(next, "every"); S.KTLOOPSSET = true; S.KTLOOPSGONE = false;
            S.KTCAPTURE = next;
            const ss = $("lxKtStamps"), ls = $("lxKtLoops");
            if (ss) ss.value = "every";
            if (ls) ls.value = S.KTLOOPS;
          }
          pointsChanged(raw);
        }
      } catch (e) { S.KTERROR = e.message; }
      changed(true);
    };
    // An edit of the pick list times what the list then shows: every class ticked is every wait (Every wait shows
    // every class ticked, so an opcode typed there adds nothing), and no class and no opcode is no waits.
    const listEdit = (key, values) => {
      let points = S.KTCAPTURE.points;
      const was = KT.signature(ktimeSelection(points, "points") || {});
      if (key === "opcodes" && was && was.waits === "every")
        points = ktimeClassEdit(points, "classes", [...KT.POINT_CLASSES, ...(was.blocks ? [BLOCKS_PICK] : [])]);
      const raw = ktimeClassEdit(points, key, values);
      const p = ktimeSelection(raw, "points") || {}, blocks = p.sass_blocks === true;
      if (ktimeClasses(p).length === KT.POINT_CLASSES.length) {
        const all = ktimeSelection(ktimeClassEdit(raw, "preset", ["all"]), "points") || {};
        if (blocks) all.sass_blocks = true;
        return Object.keys(all).length ? JSON.stringify(all) : "";
      }
      if (!ktimeClasses(p).length && !ktimeOpcodes(p).length) return ktimeClassEdit(raw, "preset", [blocks ? "blocks" : "marks"]);
      return raw;
    };
    classInputs.filter(el => el.dataset.ktClass === "classes").forEach(el => { el.onchange = () => {
      try {
        const values = classInputs.filter(x => x.dataset.ktClass === "classes" && x.checked).map(x => x.value);
        S.KTCLASSCUSTOM = true; S.KTTYPE = "custom";
        pointsChanged(listEdit("classes", values));
      } catch (e) { S.KTERROR = e.message; }
      changed();
    }; });
    if (opsIn) {
      // A keystroke that does not parse says why and keeps the last good list.
      opsIn.oninput = () => {
        try {
          const raw = listEdit("opcodes", [opsIn.value]);
          opsIn.removeAttribute("aria-invalid");
          S.KTCLASSCUSTOM = true; S.KTTYPE = "custom";
          pointsChanged(raw);
          changed();
        } catch (e) {
          opsIn.setAttribute("aria-invalid", "true");
          S.KTERROR = e.message;
          paintKtimeSummary();
        }
      };
      opsIn.onchange = () => { if (!opsIn.hasAttribute("aria-invalid")) opsIn.value = ktimeOpcodes(ktimePoints()).join(", "); };
    }
    const saveType = () => {
      const sig = KT.signature(ktimePoints());
      const name = String(nameIn.value || "").trim();
      let why;
      if (!sig) why = "a kinds filter is not a type: clear kinds in the points JSON";
      else {
        const same = KT.BUILTINS.find(b => KT.sameSignature(sig, KT.typeSignature(b))) ||
          userTypes().find(u => KT.sameSignature(sig, KT.typeSignature(u)));
        why = same ? "that is " + (same.builtin ? "the built-in “" + same.label + "”" : "your type “" + same.name + "”")
          : KT.add({ name, waits: sig.waits, classes: sig.classes, opcodes: ktimeOpcodes(ktimePoints()), blocks: sig.blocks });
      }
      if (why) { savedNote.textContent = why; savedNote.classList.add("lx-kt-cbad"); return; }
      // The settings change repaints the form with the new type listed.
      S.KTTYPE = KT.userId(name); S.KTCLASSCUSTOM = false; S.KTCLASSOPEN = false; S.KTSAVENAME = "";
      S.KTFOCUS = { sel: "#lxKtType" };
      saveCapture();
      T.paint();
    };
    if (nameIn) {
      nameIn.oninput = () => { S.KTSAVENAME = nameIn.value; savedNote.textContent = ""; syncClasses(); };
      nameIn.onkeydown = (e) => { if (e.key === "Enter" && !saveBtn.disabled) { e.preventDefault(); saveType(); } };
    }
    if (saveBtn) saveBtn.onclick = saveType;
    const cpop = options.querySelector(".lx-kt-cpop");
    if (cpop) cpop.onkeydown = (e) => {
      if (e.key !== "Escape") return;
      e.preventDefault(); e.stopPropagation();
      S.KTCLASSOPEN = false; syncClasses();
      if (pickBtn) pickBtn.focus();
    };
    const mOn = $("lxKtMarksOn"), mList = $("lxKtMarksList"), mPop = $("lxKtMarksPop");
    if (mOn) mOn.onclick = () => {
      if (mOn.disabled || mOn.getAttribute("aria-disabled") === "true") return;
      marksSwitch(S.KTMARKS === "off");
      changed(true);
    };
    if (mList) mList.onclick = () => setMarksListOpen(!S.KTMARKSOPEN, true);
    if (mPop) mPop.onkeydown = (e) => {
      if (e.key !== "Escape") return;
      e.preventDefault(); e.stopPropagation();
      setMarksListOpen(false);
      mList.focus();
    };
    const typesBtn = $("lxKtTypes");
    if (typesBtn) typesBtn.onclick = () => { if (window.KtTypes && KtTypes.openSettings) KtTypes.openSettings(); };
    options.querySelectorAll("[data-kt]").forEach(el => {
      el.disabled = S.BUSY;
      const edit = () => {
        const key = el.dataset.kt;
        const value = key === "quick" ? el.value === "quick"
          : el.type === "checkbox" ? el.checked : el.value;
        if (key === "loops") {
          // Keep is the kernel's, and the default for the next new one.
          S.KTLOOPS = loopModeOf(value); S.KTLOOPSSET = true; S.KTLOOPSGONE = false; lsSetRaw(LS_LOOPS, S.KTLOOPS);
          S.KTCAPTURE = Object.assign({}, S.KTCAPTURE, keepEdit());
        } else if (key === "stamps") {
          const next = Object.assign({}, S.KTCAPTURE);
          S.KTLOOPS = stampsEdit(next, value); S.KTLOOPSSET = true; S.KTLOOPSGONE = false;
          S.KTCAPTURE = next;
          const ls = $("lxKtLoops"), ms = $("lxKtCapture");
          if (ls) ls.value = S.KTLOOPS;
          if (ms) ms.value = CAPTURE_MODES.includes(next.capture_mode) ? next.capture_mode : "detailed";
          paintLoopsLegend();
        } else if (key === "settle_ns") S.KTCAPTURE = ktimeSettleEdit(S.KTCAPTURE, "custom", value);
        else {
          const patch = key === "capture_mode" ? modeEdit(value) : { [key]: value };
          if (key === "ring_storage" && value !== "global" && Number(S.KTCAPTURE.ring_bytes) > 131072)
            patch.ring_bytes = "";
          if (key === "ring_scope" && value === "all" && !isRingLoop(S.KTLOOPS)) {
            S.KTLOOPS = "ring"; S.KTLOOPSSET = true; S.KTLOOPSGONE = false; lsSetRaw(LS_LOOPS, S.KTLOOPS);
            const ls = $("lxKtLoops");
            if (ls) ls.value = S.KTLOOPS;
          }
          S.KTCAPTURE = Object.assign({}, S.KTCAPTURE, patch);
        }
        if (key === "capture_mode") syncCaptureMode();
        if (key === "warps") syncWarps();
        if (key === "points") syncClasses();
        if (key === "loops" || key === "ring_scope") paintLoopsLegend();
        // a Stamps choice moves the mode and the keep too, so the whole form paints again
        changed(key === "loops" || key === "stamps");
      };
      if (el.tagName === "INPUT" && el.type !== "checkbox") el.oninput = edit;
      else el.onchange = edit;
    });
    const settleSel = $("lxKtSettle");
    if (settleSel) settleSel.onchange = () => {
      try {
        S.KTCAPTURE = ktimeSettleEdit(S.KTCAPTURE, settleSel.value,
          settleSel.value === "custom" ? $("lxKtSettleNs").value : undefined);
      } catch (e) { S.KTERROR = e.message; }
      changed();
    };
    function syncCaptureMode() {
      const minimal = S.KTCAPTURE.capture_mode === "lifetime";
      // Hang mode keeps the point selection and register policy; the other knobs belong to the detailed build.
      const hang = S.KTCAPTURE.capture_mode === "hang";
      // A direct capture is one build that keeps no ring and brackets every wait, so the ring rows, the shards cap
      // and the wait shape are the detailed build's alone (ktime/driver/request.py _direct_rules).
      const direct = S.KTCAPTURE.capture_mode === "direct";
      const directOff = ["ring_bytes", "ring_storage", "ring_scope", "max_shards", "wait_shape"];
      for (const key of ["stamps","quick","latency","ring_bytes","ring_storage","ring_scope","max_shards","wait_shape","homes","store_cache","points","settle_ns","warps"])
        options.querySelectorAll(`[data-kt="${key}"]`).forEach(el => {
          el.disabled = S.BUSY || (minimal && key !== "warps") || (hang && key !== "points")
            || (direct && directOff.includes(key));});
      // A lifetime build takes the schedule; a hang capture builds as proven whatever it says (ktime/schedule.py).
      options.querySelectorAll('[data-kt="schedule"]').forEach(el => { el.disabled = S.BUSY || hang; });
      if (sectionsField) sectionsField.disabled = S.BUSY || minimal;
      if (settleSel) settleSel.disabled = S.BUSY || minimal || hang;
      syncWarps();
      syncClasses();
      if ($("lxKtTypes")) $("lxKtTypes").disabled = S.BUSY || minimal;
      paintMarksControl();
      paintLoopsLegend();
      const mode = minimal ? "lifetime" : hang ? "hang" : direct ? "direct" : "detailed";
      options.dataset.captureMode = mode;
      options.querySelectorAll("[data-kt-mode]").forEach(b => {
        b.disabled = S.BUSY;
        b.setAttribute("aria-pressed", String(b.dataset.ktMode === mode));
      });
      const note = $("lxKtModeHint");
      if (note) {
        // what was chosen and why, with what it cost this kernel when it last ran
        note.textContent = minimal ? "Wait options unavailable"
          : hang ? "One launch · warp filtering unavailable"
          : [S.KTCAPTURE.mode_note
              || (direct ? "One build · " + (ktimeStampedText(S.KTCAPTURE.stamps) || "every wait") : ""),
            costNow(S.KTCAPTURE)]
            .filter(Boolean).join(" · ");
        // the serve's own pick says why on hover, and what the measured cost means
        const why = !minimal && !hang && [S.KTCAPTURE.mode_why, costNow(S.KTCAPTURE) ? COST_TIP : ""]
          .filter(Boolean).join(" ");
        if (why) { note.title = why; note.dataset.tip = "info"; }
        else { note.removeAttribute("title"); delete note.dataset.tip; }
      }
      options.querySelectorAll(".lx-kt-item").forEach(row => {
        const controls = [...row.querySelectorAll("select, input, button")].filter(el => !el.hidden && !el.closest("[hidden]"));
        const inactive = controls.length > 0 && controls.every(el => el.disabled || el.getAttribute("aria-disabled") === "true");
        row.classList.toggle("lx-kt-inactive", inactive && !S.BUSY);
        if (inactive && !S.BUSY && (minimal || hang || direct)) {
          row.setAttribute("aria-description", minimal ? "Unavailable for Warp lifetimes"
            : hang ? "Unavailable for Hang captures" : "Unavailable for Direct captures");
        } else row.removeAttribute("aria-description");
      });
      // Empty: the serve's default (the hang watchdog, else 120 s).
      const to = options.querySelector('[data-kt="timeout"]');
      if (to) to.placeholder = hang ? "5" : "120";
      const dispatch = $("lxKtDispatchCtl"), watchdog = $("lxKtWatchdogSlot");
      if (dispatch && watchdog) {
        const slot = hang ? watchdog : $("lxKtLimitsItem")?.querySelector(".lx-kt-ctl");
        if (slot && dispatch.parentElement !== slot) slot.prepend(dispatch);
        watchdog.hidden = !hang;
        $("lxKtDispatchLabel").textContent = hang ? "Watchdog" : "dispatch";
      }
      const rm = options.querySelector('[data-kt="register_mode"]');
      if (rm && !S.KTCAPTURE.register_mode) rm.value = registerModeOf("", S.KTCAPTURE.capture_mode);
    }
    syncCaptureMode();
    const modeSelect = $("lxKtCapture"), modeButtons = [...options.querySelectorAll("[data-kt-mode]")];
    modeButtons.forEach((button, index) => {
      button.onclick = () => {
        if (button.disabled) return;
        modeSelect.value = button.dataset.ktMode;
        modeSelect.dispatchEvent(new Event("change", { bubbles: true }));
      };
      button.onkeydown = e => {
        const offset = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1
          : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
        const next = e.key === "Home" ? 0 : e.key === "End" ? modeButtons.length - 1
          : offset ? (index + offset + modeButtons.length) % modeButtons.length : null;
        if (next == null) return;
        e.preventDefault(); modeButtons[next].focus(); modeButtons[next].click();
      };
    });
    const reset = $("lxKtReset");
    if (reset) {
      reset.disabled = S.BUSY;
      reset.onclick = () => {
        // the measured costs are this kernel's, not a setting, so a reset keeps them
        S.KTCAPTURE = S.KTCAPTURE.costs ? { costs: S.KTCAPTURE.costs } : {};
        S.KTTYPE = null; S.KTMARKS = undefined; S.KTMARKSLAST = null;
        // Reset keep too: `kt.loops` held the very choice being reset. The reset becomes
        // the last keep chosen, so a reload starts from it.
        S.KTLOOPSSET = false; S.KTLOOPSGONE = false; S.KTLOOPS = LOOP_MODES[0]; lsSetRaw(LS_LOOPS, S.KTLOOPS);
        S.KTCLASSCUSTOM = false; S.KTCLASSOPEN = false; S.KTSAVENAME = "";
        S.KTPREVIEW = null; S.KTERROR = ""; S.KTWARN = "";
        saveCapture(true);
        S.KTFOCUS = { sel: "#lxKtPlan" };
        T.paint();
      };
    }
    const cs = window.SassEdit && SassEdit.cubinState ? SassEdit.cubinState() : null;
    const reason = T.blocked("ktime", true) || (!cs || !cs.live || !cs.cubin
      ? "a compiled cubin — press build first" : "");
    // Its own check greys it without disabling it: no busy line offers a cancel for a check to hand the focus to.
    const checking = S.BUSY && S.BUSY_WORD === VERBS.ktime.planBusy;
    $("lxKtPlan").disabled = (S.BUSY && !checking) || !!reason;
    if (checking) $("lxKtPlan").setAttribute("aria-disabled", "true"); else $("lxKtPlan").removeAttribute("aria-disabled");
    $("lxKtPlan").title = reason ? "needs " + reason : TIPS.plan;
    if (!reason) $("lxKtPlan").removeAttribute("data-kstip");
    $("lxKtPlan").onclick = () => { if (!S.BUSY) T.launch("ktime", { planOnly: true }); };
    if (!apiDead() && options.getClientRects().length) refreshMarks();
    paintMarksControl();
    paintKtimeSummary();
    if (S.KTFOCUS) {
      const f = S.KTFOCUS; S.KTFOCUS = null;
      const el = options.querySelector(f.sel);
      if (el && !el.disabled && el.getClientRects().length) {
        el.focus();
        if (f.start != null && typeof el.setSelectionRange === "function") {
          try { el.setSelectionRange(f.start, f.end); } catch (e) { /* not a text field */ }
        }
      }
    }
    // a change made while the form waited for its tab, once every control is wired
    if (S.KTHELD && S.KTHELD === S.SUB) changed();       // never another kernel's
    S.KTHELD = null;
  }
  function paintKtimePreview() {
    const host = $("lxKtPreview");
    if (!host) return;
    paintLoopsLegend();
    paintKtimeSummary();
    if (!S.KTPREVIEW) { host.innerHTML = ""; return; }
    const plan = S.KTPREVIEW, base = (plan.registers || {}).base;
    const stale = previewStale();
    const omissions = Array.isArray(plan.capture?.omissions) ? plan.capture.omissions : [];
    const gates = { emission: "instrumentation", native_scheduler: "scheduler",
      oracle: "disassembler", identity: "binary identity", numeric: "output comparison", hardware: "GPU" };
    const pending = (Array.isArray(plan.confidence?.pending_gates)
      ? plan.confidence.pending_gates : []).map(k => gates[k] || k);
    const marks = ktimePlanMarks(plan);
    let left = null;
    try {
      const sig = S.KTCONTEXT && S.KTCONTEXT.marks ? JSON.parse(S.KTCONTEXT.marks) : null;
      left = sig && sig[0] && Array.isArray(sig[0].except) ? sig[0].except.map(String) : null;
    } catch (e) { left = null; }
    const wasOpen = !!host.querySelector("details[open]");
    const chip = ktimeWarpsChip(plan);
    host.innerHTML = `<span>${stale ? "Earlier plan — check again: " : ""}${esc(ktimePlanLine(plan, left))}</span>` +
      (chip ? ` <span class="lx-kt-warpchip" title="${esc(chip.why)}">${esc(chip.text)}</span>` : "") +
      (marks && marks.not ? ` <button type="button" class="lx-kt-planmarks" id="lxKtPlanMarks" aria-controls="lxKtPlanDetails">` +
        `${marks.not === 1 ? "1 mark" : marks.not + " marks"} not placed ▸</button>` : "") +
      (Number.isInteger(base) ? ` <button type="button" id="lxKtKeep">keep ${base} registers</button>` : "") +
      `<details id="lxKtPlanDetails"${wasOpen ? " open" : ""}><summary>plan details</summary>` +
      `<div class="lx-kt-note">Occupancy and total runtime perturbation are not measured by this preview.</div>` +
      `<div>Pending: ${esc(pending.join(", ") || "build and run checks")}</div>` +
      (marks && marks.not ? `<div>Marks not placed:</div><ul class="lx-kt-planmarklist">` +
        marks.rows.map(r => `<li><b>${esc(r.name)}</b>: ${esc(r.why)}</li>`).join("") + `</ul>` : "") +
      (marks && left && left.length ? `<div class="lx-kt-planleft">Left out: ${esc([...new Set(left)].join(", "))}. ` +
        `${esc(KTIME_LEFT_WHY)}</div>` : "") +
      (omissions.length ? `<div>${omissions.length} omitted point${omissions.length === 1 ? "" : "s"}${omissions.length > 8 ? " (first 8 shown)" : ""}</div><ul>` +
        omissions.slice(0, 8).map(p => `<li>${esc(ktimeOmissionAt(p))}: ${esc((window.Ktimeline && Ktimeline.plainNote ? Ktimeline.plainNote(p.why) : p.why) || "not planned")}</li>`).join("") + `</ul>` : "") +
      `<button type="button" id="lxKtDownload">download plan JSON</button></details>`;
    const keep = $("lxKtKeep");
    if (keep) keep.disabled = S.BUSY || !!stale;
    if (keep) keep.onclick = () => {
      S.KTCAPTURE = Object.assign({}, S.KTCAPTURE, { register_mode: "no-change", max_registers: String(base) });
      S.KTPREVIEW = null; S.KTERROR = ""; S.KTOPEN = true;
      saveCapture();
      T.paint();
    };
    const pm = $("lxKtPlanMarks");
    if (pm) pm.onclick = () => {
      const d = $("lxKtPlanDetails");
      d.open = true;
      const list = d.querySelector(".lx-kt-planmarklist");
      if (list) list.scrollIntoView({ block: "nearest" });
    };
    $("lxKtDownload").onclick = () => {
      const url = URL.createObjectURL(new Blob([JSON.stringify(plan, null, 2)], { type: "application/json" }));
      const a = document.createElement("a");
      a.href = url; a.download = "ktime-plan.json"; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    };
  }
  return { setHint, optionsOf, RING_SIZES, marksRiding, marksRidingOf, ktimeTypeHint,
    paintKtimeForm, paintLoopsLegend, setKtimeSettingsOpen, setKtimeHasCapture, setKtimeAllOpen, markWhere,
    paintMarksControl, setSections, wireKtimeCapture, paintKtimePreview };
};
