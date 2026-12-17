// The one-click "compare vs reference" flow. A reference is a frozen version pinned per kernel server-side
// (/api/ref_set). [vs ref] runs four lenses into one verdict strip: outputs and perf (one /api/ref_compare, which times
// the pinned reference against the current build as one bench_pair on identical seeded inputs), SASS (/api/sass_diff)
// and values (/api/compare). Fail-closed: each lens paints only what its response returned. The outputs verdict is the
// server's (docs/ACCEPTANCE.md), never re-derived.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const isObj = (x) => !!x && typeof x === "object";

  // PURE (tests/test_ref_open_pure.js): what the popover's "Open the reference" entries open. `name` is the kernel on
  // screen and `r` its last ref_set reply ({ref, stated, differs}). `stated`, when the serve sends it, is the twin
  // `<name>__ref` built from the source's __ref__ and else blocks for this build. `here` is the subject on screen
  // ({file, look}). Each entry is {id, label, note, to}, where `to` is what KSubject.navigate opens, or null for an
  // entry that opens nothing, whose note says why.
  const fromBlocks = (whose) => "built from the __ref__ and else blocks in " + whose + " source";
  function refOpenEntries(name, r, here, cpuOnly = false) {
    const n = String(name || "");
    if (!n || !isObj(r)) return [];
    const twin = KSubject.twinName(n);
    const ref = isObj(r.ref) && r.ref.version_id ? r.ref : null;
    const st = isObj(r.stated) && r.stated.version_id && (r.stated.artifact || r.stated.kernel) === twin
      ? r.stated : null;
    // The twin itself only when the serve says it shows that version right now (`stands`, serve/ref_ops.py:
    // twin_stands), else that build of it, read-only. Any client's ask for this source's reference moves the twin,
    // and a patched twin's reference is its patch, so no version the page holds can say it.
    const atTwin = (v) => ({ file: twin + ".json", look: v.stands === true ? null : v.version_id });
    const atNote = (to) => (to.look ? " The twin shows another build now, so this build of it opens." : "");
    const onScreen = (to) => !!here && here.file === to.file && (here.look || null) === to.look;
    const out = [];
    const add = (id, label, note, to) => {
      if (to && onScreen(to)) { note += " It is on screen now."; to = null; }
      out.push({ id, label, note, to: to || null });
    };
    // the reference the source states, apart from the pin: beside a hand pin (two to tell apart), or with none
    const stated = !!(st && !(ref && ref.version_id === st.version_id));
    const both = stated && !!ref;
    const pinnedLabel = both ? "Open the pinned version" : "Open the reference";
    const pinnedTwin = !!ref && (ref.artifact || ref.kernel) === twin;
    if (ref) {
      if (ref.missing)
        // the pinned version is gone (a delete or version retention): there is nothing left to open
        add("pinned", pinnedLabel, "The pinned version is no longer stored, so there is nothing to open. " +
            "Pin another version.", null);
      else if (pinnedTwin) {
        const to = atTwin(ref);
        add("pinned", pinnedLabel, "The version " + fromBlocks("this kernel's") + ". It opens read-only." +
            atNote(to), to);
      } else if (r.differs === false)
        add("pinned", pinnedLabel, "The pinned version is this kernel's current version, so there " +
            "is nothing else to open.", null);
      else {
        // a hand pin may name another kernel's version (ref_set takes any): it opens under that kernel, which
        // is where look mode can show and measure it
        const of = String(ref.artifact || n);
        add("pinned", pinnedLabel, of === n
          ? "A version of " + n + " pinned by hand. It opens read-only, the way History shows an earlier version."
          : "A version of another kernel, " + of + ", pinned by hand. It opens read-only under " + of +
            ", the way History shows an earlier version.", { file: of + ".json", look: ref.version_id });
      }
    }
    if (stated) {
      const to = atTwin(st);
      const uses = cpuOnly ? "" : !ref ? " Nothing is pinned, so Compare vs ref compares against it."
        : ref.missing ? " Compares have no reference while the pin names a version that is gone."
          : pinnedTwin ? " Compares use the pinned build of it until this one is pinned."
            : " Compares use the version pinned by hand until you unpin it.";
      add("stated", both ? "Open the source's reference" : "Open the reference", "The version " +
          fromBlocks("this kernel's") + ". It opens read-only." + atNote(to) + uses, to);
    }
    return out;
  }
  if (typeof module === "object" && module.exports) module.exports = { refOpenEntries };
  if (typeof document === "undefined" || typeof window === "undefined") return;

  async function api(op, body, extra) {
    return (await leg(op, body, extra)).r;
  }
  // A cancel (Panes.cancelledReply: 409 stage "cancelled") means no next leg.
  async function leg(op, body, extra) {
    // Never throws: a network failure must not strand busy=true; it becomes a red chip like any refusal.
    const t = await Panes.httpPost("api/" + op, body, extra);
    if (!t.sent) return {r: {ok: false, error: "network: " + (t.err && t.err.message || t.err)},
                         cancelled: false};
    const r = t.parsed ? t.json : {ok: false, error: "bad response (" + t.status + ")"};
    return {r, cancelled: Panes.cancelledReply(t.status, r)};
  }

  let REF = null;            // last /api/ref_set inspection for curName()
  let SEEN = null;           // the kernel whose pin state an inspection, pin or clear has answered, ok or not
  let ASKED = null;          // the kernel the last refresh asked about
  const INSPECT = Panes.latest();   // the latest inspection wins: an older one cannot undo a newer pin
  let SENT = 0;              // one number per request that can answer the pin, taken as it is sent
  let REF_AT = 0;            // SENT of the request REF answers: a click takes an answer sent after its read
  const ACTION = Panes.latest();    // the latest pin or clear wins; inspections never supersede one
  let REF_PENDING = null;    // kernel whose reference controls are saving
  let REF_FAIL = null;       // {name, text}: the last pin or unpin the serve refused, said under the buttons
  let OPEN_WHY = null;       // {name, file, ref, text}: why the last press of an entry opened nothing (openPressed)
  let PRESSED = 0;           // SENT of the latest such press: only its answer opens or says why
  const STATING = new Map(); // kernel -> generation of its source's reference building now (buildStated)
  let TWIN_GEN = 0;
  let TWIN_FAIL = null;      // {name, text}: why the last reference buildStated asked for did not build
  const OVERTAKEN = new Map(); // kernel -> answers in a row whose reference another client's build made an older one's
  const OVERTAKEN_MAX = 3;
  let ANSWERS = 0;           // reads taken and pins or clears pressed: a build reply can tell one came since it started
  let BUILDS = 0;            // build replies taken (adopt): a reference asked for before one is an older build's
  let busy = false, compareStartedAt = 0, predicateStartedAt = performance.now();
  let LIVE = null;           // memoized liveness; null = not probed yet
  let ST = null;             // the raw /api/status payload (tier-2 gating)
  let LAST = null;           // {name, verdict, numscope} of the last compare
  let CFG = null;            // {name, ...} last /api/ref_config read
  let DEEP = false;          // "deep compare (numscope)" — in-memory only
  let OPEN = false;          // acceptance panel open?
  let VERDICT = null;        // the last compare, for the chip: ok | bad | null

  // Pinning a version for a SASS diff needs a live studio. Only Compare vs ref needs a GPU.
  function cpuOnly() {
    return !!(window.Panes && Panes.cpuOnly && Panes.cpuOnly(ST));
  }
  async function isLive() {
    if (LIVE === null) {
      const st = window.Panes ? await Panes.probeStatus() : null;
      ST = st;                          // `numscope` gates the tier-2 opt-in
      LIVE = !!(st && st.allow_run);
    }
    return LIVE;
  }

  function curName() {
    const v = ($("kernel") || {}).value || "";
    return v.replace(/\.json$/, "");
  }
  function curFunc() { return ($("func") || {}).value || ""; }
  function currentRef() { return REF && REF.name === curName() && REF.ref; }
  // whether `name`'s pin is known: a read, a build's reply or a pin press answered for it, so no pin means none
  function pinRead(name) { return SEEN === name && !!REF && REF.name === name && !!REF.ok; }
  // What a compare runs against in a ref_set answer `r`: the pinned version and, when the pin names one, its function.
  // Another key is another reference, which the last compare's strip and the chip's colour say nothing about.
  const pinKey = (r) => (isObj(r) && isObj(r.ref) && r.ref.version_id ? r.ref.version_id + "|" + (r.ref.function || "") : "");
  // The kernel whose reference twin is on screen (app_nav.js twinOfFile), else "": a twin has no reference of its own.
  function twinKernel() {
    const n = curName();
    return (n && window.AppLive && AppLive.twinKernel ? AppLive.twinKernel(n) : null) || "";
  }
  function openEntries() {
    const name = curName();
    if (!name || !REF || REF.name !== name || twinKernel()) return [];
    const cur = window.KSubject ? KSubject.current() : null;
    return refOpenEntries(name, REF, cur ? { file: cur.file, look: cur.look } : null, cpuOnly());
  }
  function go(to) {
    // A press inside the popover hands the keyboard back to the chip, never to the page body.
    if (CHIP_POP) CHIP_POP.close(CHIP_POP.el.contains(document.activeElement));
    if (to && window.KSubject) KSubject.navigate({ file: to.file, kernel: curFunc() || null, look: to.look || null });
  }

  function ensureCtl() {
    let el = $("refCtl");
    if (el) return el;
    const host = $("bndCtl");
    if (!host) return null;
    el = document.createElement("span");
    el.id = "refCtl";
    el.style.cssText = "margin-left:8px;font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));white-space:nowrap;" +
      "display:inline-flex;gap:4px;align-items:center;";
    host.insertAdjacentElement("afterend", el);
    return el;
  }

  // The header chip (docs/CHROME.md): its popover (#refPop) holds the pin controls, the strip and the panel.
  let CHIP_POP = null;
  // the page's one compact stamp (fmt.js): "15:39" today, "10-30 15:39" this year, as the steps menu says it
  function refDate(iso) {
    return iso && typeof fmtWhenShort === "function" ? fmtWhenShort(iso) : "";
  }
  // Its label without the kernel's own name, else its lineage, then the date: a bare id named nothing.
  function refFace(ref, name) {
    ref = ref || {};
    let label = String(ref.label || "").trim();
    const n = String(name || "");
    // the kernel's reference twin (`<name>__ref`) is part of the kernel: it reads as what it is, never by its name.
    // `artifact` (serve/ref_ops.py) is what it was built as, which a project target's `kernel`, its main file's
    // stem, is not. Every read of the pin names the current build's reference once it is built (`stated`), so a pinned
    // build of it that a read does not name is an earlier one (statedIs), even while the current build has none yet,
    // and before the page has read the pin, it is a build of it.
    if (n && (ref.artifact || ref.kernel) === KSubject.twinName(n))
      label = statedIs(n, ref) ? "this source's reference"
        : REF && REF.name === n ? "an earlier build of this source's reference" : "a build of this source's reference";
    else if (n && (label === n || label.startsWith(n + " "))) label = label.slice(n.length).trim();
    if (!label && ref.lineage) label = String(ref.lineage).replace(/[-_]+/g, " ");
    const when = refDate(ref.created_at);
    const text = [label, when].filter(Boolean).join(" · ") || "a stored version";
    return { text, label: label || text, id: ref.version_id || "" };
  }
  // No async clipboard off loopback: fall back to select-and-copy, else show the id selectable.
  function copyId(btn, vid) {
    // the chip keeps its width for the shorter word, so it does not move under the pointer
    const say = (t, ms) => {
      btn.style.minWidth = getComputedStyle(btn).width;
      btn.textContent = t;
      setTimeout(() => { btn.textContent = "copy id"; btn.style.minWidth = ""; }, ms);
    };
    const legacy = () => {
      const ta = document.createElement("textarea");
      ta.value = vid; ta.setAttribute("readonly", ""); ta.style.cssText = "position:fixed;left:-9999px;top:0";
      document.body.appendChild(ta); ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      ta.remove();
      btn.focus();
      if (ok) say("copied", 1200); else say(vid, 8000);
    };
    if (navigator.clipboard && navigator.clipboard.writeText)
      navigator.clipboard.writeText(vid).then(() => say("copied", 1200), legacy);
    else legacy();
  }
  function paintChip() {
    const b = $("refChip");
    if (!b) return;
    const name = curName();
    b.hidden = !name;
    if (!name) { if (CHIP_POP) CHIP_POP.close(); return; }
    const K = window.KIcons;
    const tk = twinKernel();
    const p = !tk && currentRef();
    const vid = p ? (REF.ref.version_id || "?") : "";
    const face = p ? refFace(REF.ref, name).text : "";
    const same = !!(p && REF.differs === false && (!REF.ref.function || REF.ref.function === curFunc()));
    b.classList.toggle("ref-on", !!p || !!tk);
    // The chip is only as wide as its words (no fixed, sparse box with the text loose in it), and nothing
    // on it changes width: a compare in flight pulses the pin (its clock is in the compare strip and the Execution
    // pane's busy line), and the last compare's verdict colours it (chrome.css).
    b.toggleAttribute("data-busy", busy);
    if (p && VERDICT && !busy) b.dataset.verdict = VERDICT; else delete b.dataset.verdict;
    b.innerHTML = (K ? K.svg("pin", { size: 14 }) : "") + "<span>ref</span>" + (K ? K.svg("chevron", { size: 12 }) : "");
    // "pinned" alone before a face that names the reference already ("this source's reference"), so it says it once
    const state = tk ? "this is " + tk + "'s reference, " + fromBlocks("its")
      : p
      ? (/\breference\b/i.test(face) ? "pinned: " : "reference pinned: ") + face + " (" + vid + ")" +
        (same ? " (the current version)" : "") +
        (busy ? /* not a wait: a tooltip, native option or abbreviated value. */ " · comparing…" : VERDICT === "ok" ? " · last compare: outputs accepted"
          : VERDICT === "bad" ? " · last compare: failed or rejected" : "")
      : "no reference pinned for " + name;
    b.setAttribute("aria-label", "Reference: " + state);
    b.title = state.charAt(0).toUpperCase() + state.slice(1);
    const head = $("refPopHead");
    // one row per thing the reference can open as the subject (refOpenEntries), or the way back from a twin
    const entries = openEntries();
    const rows = tk
      ? '<div class="rp-open"><button type="button" class="rp-open-btn" data-ref-back="' + esc(tk) + '" ' +
        'title="Open ' + esc(tk) + ', the kernel this reference belongs to">Back to ' + esc(tk) + "</button></div>"
      : entries.map((e) => '<div class="rp-open"><button type="button" class="rp-open-btn" data-ref-open="' +
          e.id + '"' + (e.to ? ' data-ref-file="' + esc(e.to.file) + '"' : ' disabled title="' + esc(e.note) + '"') +
          ">" + esc(e.label) + "</button>" +
          '<span class="rp-open-note">' + esc(e.note) + "</span></div>").join("");
    // said until another press, a pin or unpin, another kernel, or a newer read that offers that file again
    const opens = (e) => e.to && e.to.file === OPEN_WHY.file;
    if (OPEN_WHY && (OPEN_WHY.name !== name || (OPEN_WHY.ref !== REF && entries.some(opens)))) OPEN_WHY = null;
    const why = !OPEN_WHY ? "" : '<div class="rp-open"><span class="rp-open-note" role="status" tabindex="-1" ' +
      'id="refOpenWhy">' + esc(OPEN_WHY.text) + "</span></div>";
    const headHtml = !head ? "" : '<div class="rp-head">' + (K ? K.svg("pin", { size: 15 }) : "") +
        '<span class="rp-title">Reference</span></div><div class="rp-sub">' +
        (tk ? "This is <b>" + esc(tk) + "</b>'s reference, " + esc(fromBlocks("its")) +
              ". It is read-only. KernelScope builds it on demand."
         : p ? "pinned <b title=\"version " + esc(vid) + "\">" + esc(face) + "</b>" +
             (pinnedFnLabel() ? ", its function <b>" + esc(pinnedFnLabel()) + "</b>" : "") +
             ' <button type="button" class="rp-copy" id="refCopyId" title="Copy the version id (' + esc(vid) +
             ')" aria-label="Copy the version id">copy id</button>' +
             (same ? " · the current version, a compare diffs nothing" : "")
           : "nothing pinned for <b>" + esc(name) + "</b> — pin the version this page shows, then compare against it") +
        "</div>" + rows + why +
        '<div class="rp-sub rp-what">' + (cpuOnly()
          ? "Turn on <b>diff</b> in the SASS pane to compare instructions against the pinned version."
          : "A reference is a version kept to compare against: outputs, timing, SASS and values in one verdict.") +
        "</div>";
    // Repaint only on a change: rebuilding under a focused "copy id" drops the focus to the page.
    if (head && head._html !== headHtml) {
      const a = document.activeElement, had = a && a.id === "refCopyId";
      const heldOpen = a && head.contains(a) ? (a.dataset && a.dataset.refOpen) || a.id === "refOpenWhy" : false;
      head.innerHTML = headHtml; head._html = headHtml;
      const cp = $("refCopyId");
      if (cp) cp.onclick = () => copyId(cp, vid);
      if (had && cp) cp.focus();
      // a press that opened nothing keeps the keyboard in the popover: on its entry, on the reason said for it, or
      // on the chip that opened the popover
      if (heldOpen) (head.querySelector(`[data-ref-open="${heldOpen}"]:not(:disabled)`) || $("refOpenWhy") ||
                     $("refChip"))?.focus();
      head.querySelectorAll("[data-ref-open]").forEach((btn) => {
        // only the one reference entry may open the same file under another id: "Open the pinned version" beside
        // the source's reference names a version, which the other entry is not
        btn.onclick = () => openPressed(btn.dataset.refOpen,
                                        btn.textContent === "Open the reference" ? btn.dataset.refFile || null : null);
      });
      const bk = head.querySelector("[data-ref-back]");
      if (bk) bk.onclick = () => go({ file: bk.dataset.refBack + ".json", look: null });
    }
    if (!CHIP_POP && window.KChrome && KChrome.pop && $("refPop"))
      CHIP_POP = KChrome.pop(b, $("refPop"), { align: "end", onOpen: () => paintOther() });
  }

  // A press of a popover entry. The pin is read again at the press, so `stands` says where the twin is now: another
  // client may have built the kernel or pinned since the popover painted. It is read here rather than through
  // refresh(), which skips its read while a page build moves the twin. When the read fails, the version the popover
  // named opens in look mode, which shows that version wherever the twin stands now. A press that opens nothing says
  // why in the popover, never nothing: another client's build replaced the build whose reference the entry named and
  // the new build's reference is not built yet (the serve's read has no `stated` then; a page build of its own hides
  // the entry until then), another client changed the pin, the read failed with no pin known, or the entry opens
  // nothing now.
  async function openPressed(id, file, shownVersion) {
    const name = curName();
    if (!name) return;
    OPEN_WHY = null;
    const mine = ++SENT;
    PRESSED = mine;
    const r = await api("ref_set", {name});
    if (curName() !== name || PRESSED !== mine) return;   // another kernel, or a later press that answers instead
    const unstood = (v) => (isObj(v) ? Object.assign({}, v, { stands: false }) : v);
    // an answer to a request sent after this read (a refresh, a pin, a clear or a build) that landed
    // meanwhile is newer than this reply, so a late reply cannot open the twin it says no longer stands;
    // one sent before it is older, however late it landed
    const pin = REF && REF.name === name && REF_AT > mine ? REF
      : r && r.ok && r.name === name ? r
      : REF && REF.name === name ? Object.assign({}, REF, { ref: unstood(REF.ref), stated: unstood(REF.stated) })
        : null;
    // The plain CUDA pane names a specific build. A pin and a newer stated build can share its file.
    // Only open the live twin if the read confirms it still shows that version.
    if (shownVersion) {
      const stands = pin && [pin.stated, pin.ref].some((v) =>
        v && v.version_id === shownVersion && v.stands === true);
      go({ file, look: stands ? null : shownVersion });
      return;
    }
    const cur = window.KSubject ? KSubject.current() : null;
    const now = pin ? refOpenEntries(name, pin, cur ? { file: cur.file, look: cur.look } : null) : [];
    // the entry pressed, or the one that opens the same file now: a pin of the twin the source states turns
    // "stated" into "pinned" (and an unpin the reverse) under the same label
    // (only when the pressed entry is gone: one still listed that opens nothing, a pinned version no longer stored,
    // says why rather than open another build)
    const e = now.find((x) => x.id === id) || (file && now.find((x) => x.to && x.to.file === file));
    if (e && e.to) { go(e.to); return; }
    OPEN_WHY = { name, file, ref: REF, text: "Nothing opened. " + (
      e ? e.note
        : !pin ? "The pin could not be read: " + ((r && r.error) || "the serve gave no reply") + "."
          : "The reference changed since this list was made: another client built or pinned the kernel, and the " +
            "source's reference of a new build is built only when something asks for it, so it may not be built yet.") };
    paintCtl();
    refresh().catch(() => {});
  }

  // In look mode (app.js startLook) pin and compare act on the working copy, so they wait for it.
  const looking = () => (window.KSubject && KSubject.looking && KSubject.looking()) || "";
  function paintCtl() {
    const el = ensureCtl();
    if (!el) return;
    const a = document.activeElement;
    const held = a && el.contains(a) && a.dataset ? a.dataset.pin : null;
    document.dispatchEvent(new CustomEvent("kscope:ref"));
    paintChip();
    paintPins(el, held);
    paintOther();
    paintChip();
    // The keyboard stays on the button it pressed. When that one went or disabled (Unpin, a running compare), it rests
    // on this row and never moves to Pin, whose next Enter would replace the reference.
    if (held) {
      const same = el.querySelector(`[data-pin="${held}"]:not(:disabled)`);
      if (same) same.focus(); else KFocus.rest(el);
    }
  }
  // A pin or unpin the serve refused is said in the popover, under the buttons, until the next press.
  function refused(name, r, what) {
    REF_FAIL = r.ok ? null : { name, text: what + ": " + (r.error || "the serve gave no reason") };
  }
  function paintPins(el, held) {
    const name = curName();
    if (!name) { el.innerHTML = ""; return; }
    // a twin never has a twin, so there is nothing to pin or compare it against
    const tk = twinKernel();
    if (tk) {
      el.innerHTML = '<span class="se-note">A reference has no reference of its own, so pinning and comparing ' +
        "against a reference are off here. They work on " + esc(tk) + ".</span>";
      return;
    }
    const lvid = looking();
    if (lvid) {
      const shortId = window.KVName && KVName.short ? KVName.short(lvid) : String(lvid).slice(0, 10);
      const fail = REF_FAIL && REF_FAIL.name === name ? REF_FAIL.text : "";
      el.innerHTML = `<button type="button" data-pin="look" title="Pin ${esc(lvid)} as this kernel's reference without leaving look mode">` +
        `Pin ${esc(shortId)} as reference</button>` +
        `<span class="se-note" title="Compare acts on your working copy: press Back to working in the state bar first">` +
        `looking at ${esc(shortId)}: compare waits for the working copy</span>` +
        (fail ? `<p class="rp-fail" role="alert">${esc(fail)}</p>` : "");
      const lb = el.querySelector('[data-pin="look"]');
      if (lb) lb.onclick = () => pinById(lvid, null, { lookPass: true });
      if (REF_PENDING === name && lb) {
        if (held === "look") { lb.setAttribute("aria-disabled", "true"); lb.onclick = null; }
        else lb.disabled = true;
      }
      return;
    }
    const states = !!(statesRef(name) || statedOf(name));
    Compare.pinChip(el, {
      name, busy, cpuOnly: cpuOnly(), curFunc: curFunc(),
      // pinning this source's reference again is a choice only while the pin is not that build of it already
      canUseStated: states && !pinIsStated(name),
      stated: pinRead(name) && !currentRef() && states,
      fail: REF_FAIL && REF_FAIL.name === name ? REF_FAIL.text : "",
      pinned: currentRef() ? { id: REF.ref.version_id, differs: REF.differs, function: REF.ref.function || "" } : null,
      onPin: () => pinVersion((name) => ({ version: paneVersion(name) })),
      onUseStated: () => pinStated(),
      onClear: async () => {
        const name = curName(), act = ACTION.begin();
        if (!name) return;
        INSPECT.cancel(); ++ANSWERS; REF_PENDING = name; REF_FAIL = OPEN_WHY = null; paintCtl();
        const sent = ++SENT;
        const r = await api("ref_set", {name, clear: true});
        if (r.ok) announceRef(name);
        if (act.live()) REF_PENDING = null;
        if (curName() !== name || !act.live()) return;
        INSPECT.cancel();
        refused(name, r, "Still pinned");
        if (SEEN !== name) { clearStrip(); refresh().catch(() => {}); return; }   // as for a pin
        if (r.ok) { REF = r; REF_AT = sent; SEEN = name; }
        paintCtl(); clearStrip();
      },
      onGo: () => runCompare(),
    });
    // Saving, the buttons rest. The one under the keyboard does so without `disabled`, which would drop the focus.
    if (REF_PENDING === name)
      el.querySelectorAll("[data-pin]").forEach(b => {
        if (b.dataset.pin === held) { b.setAttribute("aria-disabled", "true"); b.onclick = null; }
        else b.disabled = true;
      });
  }

  // The version the pane shows (Compare.currentSelector), which every pin of this kernel's own build names, so two
  // pins cannot address different versions.
  function paneVersion(name) {
    return ((window.Compare && Compare.currentSelector) ? Compare.currentSelector(name) : { version: "current" }).version;
  }
  // A press that pins: `pick(name)` gives the ref_set keys past `name` ({version} and, for another kernel's
  // function, `function`), read at the press for the kernel on screen. A pin is a deliberate write, so in a look it
  // carries the look's pass (app_load.js lookPassFor), wherever it was pressed (the popover, History). Resolves to
  // the serve's reply, null when nothing was sent.
  async function pinVersion(pick, opts) {
    const name = curName(), act = ACTION.begin();
    if (!name) return null;
    INSPECT.cancel(); ++ANSWERS; REF_PENDING = name; REF_FAIL = OPEN_WHY = null; paintCtl();
    const sent = ++SENT;
    const tok = ((opts && opts.lookPass) || looking())
      ? ((window.AppLive && AppLive.lookPassFor && AppLive.lookPassFor("ref_set")) ||
         (typeof lookPassFor === "function" ? lookPassFor("ref_set") : null))
      : null;
    const extra = tok ? { headers: { "Content-Type": "application/json", "X-KScope-Look-Pass": tok } } : undefined;
    const r = await api("ref_set", Object.assign({ name }, pick(name)), extra);
    if (r.ok) announceRef(name);    // the pin happened, whatever the user did since
    if (act.live()) REF_PENDING = null;
    if (curName() !== name || !act.live()) return r;
    INSPECT.cancel();
    refused(name, r, "Not pinned");
    if (SEEN !== name && !(looking() && r.ok)) {
      // a build reply came while this saved, and the serve may have applied the two in either order
      clearStrip(); refresh().catch(() => {}); return r;
    }
    if (r.ok) {
      // A different reference: the last compare says nothing about it.
      const moved = !r.ref || pinKey(r) !== pinKey(REF);
      REF = r; REF_AT = sent; SEEN = name;
      if (moved) clearStrip();
    }
    paintCtl();
    return r;
  }
  function pinStated() {
    return pinVersion(() => ({ version: "stated" }));
  }
  function pinById(vid, fn, opts) {
    if (!vid) return Promise.resolve(null);
    return pinVersion(() => (fn ? { version: vid, function: fn } : { version: vid }), opts);
  }

  // ---- another kernel as the reference, so another kernel of the same project, or another global function picked
  // from the dropdown, is easy to set as the reference. The popover's last
  // section picks a project, a target and one of its kernel functions from the page's catalog (app_nav.js
  // crumbChoices "tree", the picker's list), opening on the kernel on screen's own project and target, so
  // another function of the same project is a pick and Pin. The pin names that target's current build and the
  // function (ref_set {name, version: "current:<target>", function}); a compare then runs that function as
  // the reference, its parameters bound to this one's by name (serve/ref_signature.py).
  let OTHER = null;          // {name, group, row, fn, ver}: the picks, kept while the same kernel is on screen
  function rowTarget(row) {
    if (!row) return "";
    if (row.name) return row.name;
    const r = window.KSubject && typeof SUBJECTS !== "undefined" && typeof LAST_INDEX !== "undefined"
      ? KSubject.fileForCoords(SUBJECTS, LAST_INDEX, row.coords.project, row.coords.target) : null;
    return String((r && r.file) || "").replace(/\.json$/, "");
  }
  function otherVersions(target) {
    const stem = String(target || "").replace(/\.json$/, "");
    const seen = new Set();
    const list = [];
    const add = (v) => {
      if (!v || !v.id || seen.has(v.id)) return;
      seen.add(v.id);
      list.push(v);
    };
    const A = window.AppLive;
    if (stem && A && typeof A.versionsFor === "function") (A.versionsFor(stem) || []).forEach(add);
    else if (stem && A && typeof A.versions === "function") {
      const file = stem + ".json", al = (A.aliases && A.aliases()) || {};
      const wv = al[file], cv = al["current:" + stem];
      (A.versions() || []).slice().reverse().forEach((v) => {
        if (v && ((v.resources && v.resources.original_artifact === file) || v.id === wv || v.id === cv)) add(v);
      });
    }
    if (stem && window.KPair && typeof KPair.states === "function") {
      try {
        const file = stem + ".json";
        (KPair.states() || []).forEach((v) => {
          if (v && (!v.resources || !v.resources.original_artifact || v.resources.original_artifact === file)) add(v);
        });
      } catch (e) {}
    }
    if (stem && typeof LAST_INDEX !== "undefined" && LAST_INDEX && Array.isArray(LAST_INDEX.kernels)) {
      const k = LAST_INDEX.kernels.find((x) => x && String(x.file || "").replace(/\.json$/, "") === stem);
      if (k && Array.isArray(k.versions)) k.versions.forEach(add);
    }
    const kb = window.KBookmarks;
    const out = [{ id: "current", label: "current" }];
    for (const v of list) {
      const mark = kb && kb.of ? kb.of(v.id, stem) : null;      // bookmarks.js of(vid, file)
      const short = window.KVName && KVName.short ? KVName.short(v.id) : String(v.id).slice(0, 10);
      const when = v.created_at && typeof fmtWhenShort === "function" ? fmtWhenShort(v.created_at) : "";
      const lbl = String(v.label || (mark && mark.label) || "").trim();
      const text = [mark ? "★" : "", short, when, lbl].filter(Boolean).join(" · ");
      out.push({ id: v.id, label: text || short });
    }
    return out;
  }
  function otherCatalog() {
    if (typeof crumbChoices !== "function" || !window.KSubject) return [];
    let groups;
    try { groups = crumbChoices("tree", KSubject.current()) || []; } catch (e) { return []; }
    return groups.filter((g) => g && !g.archived)
      .map((g, gi) => ({ key: (g.kind || "") + ":" + (g.pid || g.label || gi), label: String(g.label || ""),
                         rows: (g.rows || []).filter((r) => r && r.coords && (r.fns || []).length)
                           .map((r) => ({ key: JSON.stringify(r.coords), label: String(r.label || ""),
                                          coords: r.coords, name: r.name || "", fns: r.fns, current: !!r.current })) }))
      .filter((g) => g.rows.length);
  }
  function otherPicks(groups) {
    const name = curName();
    const keep = OTHER && OTHER.name === name ? OTHER : null;
    const g = groups.find((x) => keep && x.key === keep.group) ||
      groups.find((x) => x.rows.some((r) => r.current)) || groups[0];
    if (!g) return null;
    const row = g.rows.find((r) => keep && keep.group === g.key && r.key === keep.row) ||
      g.rows.find((r) => r.current) || g.rows[0];
    const fn = row.fns.find((f) => keep && keep.row === row.key && f.sym === keep.fn) ||
      row.fns.find((f) => row.current && f.sym === curFunc()) || row.fns[0];
    const vers = otherVersions(rowTarget(row));
    // a picked version the lists no longer hold (retention, a delete) stays picked and says so, never turning into
    // "current" under the person's hand: a Pin of it is the serve's to refuse, in words under the buttons
    const ver = keep && keep.row === row.key && keep.ver ? keep.ver : "current";
    if (ver !== "current" && !vers.some((v) => v.id === ver))
      vers.push({ id: ver, label: (window.KVName && KVName.short ? KVName.short(ver) : String(ver).slice(0, 10)) +
                                  " · no longer listed" });
    OTHER = { name, group: g.key, row: row.key, fn: fn.sym, ver };
    return { g, row, fn, ver, vers };
  }
  function otherHtml() {
    const name = curName();
    if (!name || twinKernel() || looking()) return "";
    const groups = otherCatalog(), p = otherPicks(groups);
    if (!p) return "";
    const opts = (list, sel, label) => list.map((x) => `<option value="${esc(x.key)}"${x.key === sel ? " selected" : ""}>` +
      esc(label(x)) + "</option>").join("");
    const verOpts = p.vers.map((v) => `<option value="${esc(v.id)}"${v.id === p.ver ? " selected" : ""}>` +
      esc(v.label) + "</option>").join("");
    const fnOpts = p.row.fns.map((f) => `<option value="${esc(f.sym)}"${f.sym === p.fn.sym ? " selected" : ""}>` +
      esc(f.label || f.sym) + (p.row.current && f.sym === curFunc() ? " (on screen)" : "") + "</option>").join("");
    const same = p.ver === "current" && p.row.current && p.fn.sym === curFunc();
    return `<div class="rp-other-title">Pin another kernel or version</div><div class="rp-other-row">` +
      `<select id="refOtherGroup" aria-label="project">${opts(groups, p.g.key, (g) => g.label)}</select>` +
      `<select id="refOtherRow" aria-label="target">${opts(p.g.rows, p.row.key,
        (r) => r.label + (r.current ? " (this one)" : ""))}</select></div>` +
      `<div class="rp-other-row"><select id="refOtherVer" aria-label="version">${verOpts}</select>` +
      `<select id="refOtherFn" aria-label="kernel function">${fnOpts}</select>` +
      `<button type="button" id="refOtherPin" ${busy || REF_PENDING === name ? "disabled" : ""} title="` +
      esc(same ? "Pin the version on screen, as Pin this version does"
        : "Pin " + (p.fn.label || p.fn.sym) + " of " + p.row.label +
          (p.ver === "current" ? "'s current build" : " (" + p.ver + ")") + " as the reference: a " +
          "compare runs it in place of this kernel's function, its parameters bound to this one's by name" +
          // the catalog lists the current build's functions: an older version may lack one, which its compare names
          (p.ver === "current" ? "" : ". The functions listed are the current build's, and a compare refuses " +
            "one this version does not have")) +
      `">Pin</button></div>`;
  }
  // Drawn while the popover is open (and as it opens), since the catalog it reads is the picker's whole list.
  function paintOther() {
    const pop = $("refPop"), ctl = $("refCtl");
    if (!pop || !ctl || !CHIP_POP || !CHIP_POP.isOpen()) return;
    let el = $("refOther");
    if (!el) {
      el = document.createElement("div");
      el.id = "refOther";
      el.className = "rp-other";
      ctl.insertAdjacentElement("afterend", el);
      el.addEventListener("change", (e) => {
        const t = e.target;
        const groups = otherCatalog();
        const g = groups.find((x) => x.key === (t.id === "refOtherGroup" ? t.value : OTHER && OTHER.group));
        if (!g || !OTHER) return;
        if (t.id === "refOtherGroup") OTHER = { name: OTHER.name, group: g.key, row: null, fn: null, ver: "current" };
        else if (t.id === "refOtherRow") OTHER = { name: OTHER.name, group: g.key, row: t.value, fn: null, ver: "current" };
        else if (t.id === "refOtherVer") OTHER = Object.assign({}, OTHER, { ver: t.value });
        else if (t.id === "refOtherFn") OTHER = Object.assign({}, OTHER, { fn: t.value });
        el._html = null;
        paintOther();
      });
      el.addEventListener("click", (e) => {
        if (e.target.closest && e.target.closest("#refOtherPin")) pinOther();
      });
    }
    const h = otherHtml();
    if (el._html !== h) {
      // a redraw keeps the keyboard where it was (a pick, or Pin while the pin saves)
      const had = el.contains(document.activeElement) ? document.activeElement.id : "";
      el.innerHTML = h; el._html = h;
      const again = had && $(had);
      if (again) again.focus();
    }
    el.hidden = !h;
  }
  function pinOther() {
    const groups = otherCatalog(), p = otherPicks(groups);
    if (!p) return;
    const name = curName();
    if (p.ver === "current" && p.row.current && p.fn.sym === curFunc())
      return pinVersion((n) => ({ version: paneVersion(n) }));
    const target = rowTarget(p.row);
    if (!target) {
      REF_FAIL = { name, text: "Not pinned: " + p.row.label + " has no build to pin" };
      paintCtl();
      return;
    }
    const ver = p.ver === "current" ? (target === name ? paneVersion(name) : "current:" + target) : p.ver;
    const sameTargetAndFn = target === name && p.fn.sym === curFunc();
    pinVersion(() => (sameTargetAndFn ? { version: ver } : { version: ver, function: p.fn.sym }));
  }
  // The pinned function's name as the page labels functions, when the pin names one (ref_set's `function`).
  function pinnedFnLabel() {
    const f = currentRef() && REF.ref.function;
    return f ? (typeof fnLabel === "function" ? fnLabel(f) : f) : "";
  }

  // sassdiff.js caches the pinned reference per kernel: invalidate it.
  function announceRef(name) {
    window.dispatchEvent(new CustomEvent("kernelscope:ref-changed", {detail: {name}}));
  }

  // true/false when certain, null to ask the serve. The probe reads only the artifact's own sources and refuses
  // no_blocks without a __sass__ token, so over such text it only costs a round trip (1.1-1.7 s on the artifact lane).
  function hasSassText(name) {
    // A <kernel>__ref twin is a reference build: nothing to pin, and the serve refuses to inspect it.
    if (name != null && KSubject.isTwin(name)) return false;
    const a = (window.AppLive && AppLive.artifact) ? AppLive.artifact() : null;
    const d = a && a.data;
    if (!d) return null;
    // The loaded artifact must be the one being inspected.
    if (name != null &&
        String(a.file || "").replace(/\.json$/, "") !== String(name)) return null;
    const rows = Array.isArray(d.files) ? d.files : [];
    const texts = rows.length
      ? rows.map((f, i) => (i === 0 ? d.orig_source : f && f.orig_source))
      : [d.orig_source];
    if (!texts.length ||
        texts.some((t) => typeof t !== "string" || !t)) return null;
    return texts.some((t) => t.indexOf("__sass__") >= 0);
  }

  // While an inline-SASS patch window is open (liveedit.js), the refresh waits: its probes share the artifact's
  // serve lane with the patch op carrying the armed run. A newer start closes every older window.
  const PATCHING = new Set();
  let REFRESH_AFTER_PATCH = false;
  if (typeof document !== "undefined" && document.addEventListener)
    document.addEventListener("kscope:inline-sass-patching", (e) => {
      const d = e && e.detail;
      if (!d || !d.name) return;
      if (d.phase === "start") { PATCHING.clear(); PATCHING.add(d.name); return; }
      PATCHING.delete(d.name);
      if (REFRESH_AFTER_PATCH && !PATCHING.has(curName())) {
        REFRESH_AFTER_PATCH = false;
        refresh().catch(() => {});
      }
    });

  // The same for the moment before the window opens: wait while the edit loop is busy with an inline-SASS document.
  let BUSY_WAIT = null;
  function loopBusyWithBlocks(name) {
    try {
      return !!(window.LiveEdit && LiveEdit.isBusy && LiveEdit.isBusy() &&
                hasSassText(name) === true);
    } catch (e) { return false; }
  }
  function refreshWhenIdle(name) {
    if (BUSY_WAIT) return;
    const t0 = Date.now();
    BUSY_WAIT = setInterval(() => {
      if (loopBusyWithBlocks(name) && PATCHING.size === 0 && Date.now() - t0 < 30000) return;
      clearInterval(BUSY_WAIT); BUSY_WAIT = null;
      if (PATCHING.has(curName())) { REFRESH_AFTER_PATCH = true; return; }
      refresh().catch(() => {});
    }, 100);
  }

  // Both a read and a successful request for this source's reference report the pin as it stands.
  function takeRead(name, r, sent) {
    if (REF && REF.name === name && REF_AT > sent) return;
    SEEN = ASKED = name; ++ANSWERS;
    if (!r || !r.ok) return;
    const known = !!(REF && REF.name === name);
    const moved = pinKey(r) !== pinKey(known ? REF : null);
    REF = r; REF_AT = sent;
    if (moved) clearStrip();
    // A change to a known pin also invalidates the pinned SASS diff. A first read has no cache to drop.
    if (moved && known) announceRef(name);
  }

  async function refresh() {
    if (!(await isLive())) return;
    const name = curName();
    if (!name) return;
    // another kernel since the last ask: an answer from an earlier visit says nothing about this one's pin now
    if (name !== ASKED) { SEEN = null; ASKED = name; }
    if (looking()) { paintCtl(); return; }      // nothing to inspect for a look
    if (PATCHING.has(name)) { REFRESH_AFTER_PATCH = true; return; }
    if (loopBusyWithBlocks(name)) { refreshWhenIdle(name); return; }
    const ask = INSPECT.begin();
    if (REF && REF.name !== name) { REF = null; CFG = null; clearStrip(); }
    paintCtl();
    const sent = ++SENT;
    const r = await api("ref_set", {name}, {signal: ask.signal});   // inspect-only shape
    if (curName() === name && ask.live()) {
      takeRead(name, r, sent);
      paintCtl();
      keepStated();
    }
  }

  // A build's reply says the pin as it stands after the build (serve/ref_blocks_build.py: ref_pin, the shape a
  // ref_set read returns), so the armed Run decides its compare on it without waiting for a read. `since`
  // (stamp() when the build started) tells whether a read, a pin or a clear came meanwhile: then the page cannot tell
  // which came last, so the pin is unknown until a fresh read (a pin or clear still saving reads it when it lands),
  // and a Run waits for that read.
  function adopt(state, since) {
    ++BUILDS;                         // a reference asked for before this build answered is the older build's
    const name = curName();
    if (!name || looking() || (isObj(state) && state.name !== name)) return false;
    // since: the build's stamp(), numbered by sending() as its request went out: {answers, sent}
    const answers = isObj(since) ? since.answers : null;
    if (!isObj(state) || REF_PENDING === name || answers !== ANSWERS) {
      const saving = REF_PENDING === name;
      SEEN = null; INSPECT.cancel(); paintCtl();
      if (!saving) refresh().catch(() => {});
      return false;
    }
    INSPECT.cancel();                 // a read sent before the build answers for the old pin
    // another version, or another function of it, is another reference
    const moved = pinKey(state) !== pinKey(REF && REF.name === state.name ? REF : null);
    REF = Object.assign({ok: true}, state); REF_AT = isObj(since) ? since.sent : 0; SEEN = ASKED = state.name;
    if (moved) { clearStrip(); announceRef(state.name); }
    paintCtl();
    keepStated();
    return true;
  }

  // A build's stamp is numbered as its request goes out, each POST of a phased build again (livebuild.js): the plan
  // read and the file saves come between the build's start and its request, and phase A between its POST and the
  // upgrade's, so a click read sent there is older
  function sending(st) { if (isObj(st)) st.sent = ++SENT; }

  // This source's reference for the current build, built when something on the page asks for it (ref_set {_stated:
  // true}, serve/ref_blocks_build.py build_stated), which pins nothing: its answer says the reference (`stated`) and
  // the pin as it stands (ref_pin). Only the newest ask for a kernel counts, and a build reply taken meanwhile (adopt)
  // makes it an older build's, so it is asked again while the page wants it. So does a build the page did not make
  // (another tab's, an agent's): the serve answers that the reference it built is the older build's ("superseded",
  // or built with no `stated` for the build now current), and the page reads the pin again and asks again, up to
  // OVERTAKEN_MAX times in a row. A newer read wins over both the pin and the twin in this answer.
  function buildStated(name) {
    const gen = ++TWIN_GEN, builds = BUILDS, asked = ++SENT;
    STATING.set(name, gen);
    if (TWIN_FAIL && TWIN_FAIL.name === name) TWIN_FAIL = null;
    paintCtl();
    return api("ref_set", { name, _stated: true }).catch(() => null).then((r) => {
      if (STATING.get(name) !== gen) return;
      STATING.delete(name);
      if (BUILDS !== builds) { paintCtl(); keepStated(); return; }
      const block = r && (r.ref_twin || r.ref_blocks);
      const overtaken = !!r && r.ok && isObj(block) &&
        (block.stage === "superseded" || (block.ok !== false && !isObj(r.stated)));
      if (overtaken && (OVERTAKEN.get(name) || 0) < OVERTAKEN_MAX) {
        OVERTAKEN.set(name, (OVERTAKEN.get(name) || 0) + 1);
        paintCtl();
        if (curName() === name) refresh().catch(() => {});     // its answer asks again for the build now current
        return;
      }
      OVERTAKEN.delete(name);
      // what keeps it from being asked again until the next build (keepStated): a refusal, a failed build, a reply
      // that names no reference for this build (the source states none after all), or builds that kept overtaking it
      const why = !r ? "the serve gave no reply" : !r.ok ? r.error || "the serve refused it"
        : isObj(block) && block.ok === false ? block.error || "it did not build"
          : !isObj(r.stated) ? "the serve built no reference for this build" : "";
      if (why) TWIN_FAIL = { name, text: why };
      else if (curName() === name && isObj(r.ref_pin)) {
        takeRead(name, { ok: true, ...r.ref_pin, stated: r.stated }, asked);
        keepStated();
      }
      paintCtl();
    });
  }
  // The page asks for this source's reference only while something on it uses it (docs/INLINE_SASS.md §14,
  // REF_SUBJECT.md): the compare chooser aimed at it ("stated"), or the SASS pane's "vs plain CUDA". A run against
  // "stated" builds it on demand anyway (serve ensure_stated_twin), so this only saves waiting for it.
  function twinWanted(name) {
    if (!name) return false;
    const D = window.SassDiff;
    if (D && D.twinShown && D.twinShown(name)) return true;
    return typeof LaunchRules === "object" && !!LaunchRules.compareTarget && LaunchRules.compareTarget(name) === "stated";
  }
  function statedOf(name) {
    return REF && REF.name === name && isObj(REF.stated) && REF.stated.version_id ? REF.stated : null;
  }
  // Whether `ref`, a version pinned for `name`, is the reference its source states for the current build: that build
  // of the twin, which the page knows once a read says it (`stated`). A pin of an earlier twin build is a version
  // pinned like any other, and the source's own reference stays a choice of its own ("stated"). So is a pin that names
  // a function (ref_set's `function`), even the twin's own build: the source's reference runs the kernel's function on
  // screen, never one picked by hand.
  function statedIs(name, ref) {
    if (!isObj(ref) || !ref.version_id || ref.function) return false;
    const st = statedOf(name);
    return !!st && st.version_id === ref.version_id;
  }
  // The same for the version pinned now (launchpaint.js labels the chooser's "ref" by it, sweeppane.js its choices)
  const pinIsStated = (name) => !!name && name === curName() && statedIs(name, currentRef());
  function coverageOf(name) {
    const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    if (!a || !a.data || String(a.file || "").replace(/\.json$/, "") !== name ||
        typeof inlineSassRefCoverage !== "function") return null;
    return inlineSassRefCoverage(a.data);
  }
  function statesRef(name) {
    const c = coverageOf(name);
    return !!c && (c.state === "else" || c.state === "ref_blocks") && !(TWIN_FAIL && TWIN_FAIL.name === name);
  }
  // Build the open kernel's stated reference now, pinning nothing. Resolves once its answer is taken, at once when
  // nothing is asked.
  function ensureStated() {
    const name = curName();
    if (!name || looking() || twinKernel() || STATING.has(name) || statedOf(name)) return Promise.resolve();
    return buildStated(name);
  }
  // After a read or a build's reply: build the reference the page wants (twinWanted) when the source states one and
  // the current build has none yet.
  function keepStated() {
    const name = curName();
    if (SEEN === name && twinWanted(name) && statesRef(name) && !statedOf(name)) ensureStated();
  }
  // Open the exact build shown by "vs plain CUDA", even when an earlier twin build is pinned.
  function openStated() {
    const name = curName(), st = statedOf(name), twin = KSubject.twinName(name);
    if (st && (st.artifact || st.kernel) === twin)
      return openPressed("stated", twin + ".json", st.version_id);
  }

  function strip() {
    let el = $("refStrip");
    if (el) return el;
    el = document.createElement("div");
    el.id = "refStrip";
    el.style.cssText = "display:flex;gap:8px;align-items:center;" +
      "flex-wrap:wrap;padding:2px 12px;font-size:max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1)));";
    // The values chip sets B instead: never swallow its click.
    el.addEventListener("click", (ev) => {
      const t = ev.target;
      if (t && t.closest && t.closest("a")) return;
      const vd = t && t.closest ? t.closest("[data-vdetail]") : null;
      if (vd) {
        const d = $("rcValuesDetail");
        if (d) { d.hidden = !d.hidden; vd.setAttribute("aria-expanded", String(!d.hidden)); }
        return;
      }
      if (t && t.closest && t.closest("#rcValuesDetail")) return;   // reading, not a press
      const pr = t && t.closest ? t.closest("[data-pair-ref]") : null;
      if (pr) {
        if (window.KPair) KPair.set(pr.dataset.pairRef, "★ reference");
        return;
      }
      if (!el.innerHTML) return;              // nothing compared yet
      if (OPEN) closePanel(); else openPanel();
    });
    const host = $("refStripHost");
    if (host) host.appendChild(el);
    else document.querySelector("header").insertAdjacentElement("afterend", el);
    return el;
  }
  function clearStrip() {
    const el = $("refStrip");
    if (el) {
      el.innerHTML = ""; el.title = ""; el.style.cursor = "";
      el.removeAttribute("data-kstip"); delete el.dataset.tip;   // tooltips.js stash
    }
    LAST = null;
    VERDICT = null;
    closePanel();
  }
  // Where A (the reference) and B first differ, then the changed rows /api/compare returned as text. Pure.
  function valuesDetailHtml(cp) {
    const s = (cp && cp.summary) || {};
    const f = s.first_divergence;
    const v = (x) => (x == null ? "—" : String(x));
    const out = [];
    if (f) {
      const where = f.a_label || f.b_label || f.a_series || f.b_series || "?";
      const pc = f.a_pc != null ? f.a_pc : f.b_pc;
      const line = f.a_line != null ? f.a_line : f.b_line;
      out.push(`<div><b>first divergence</b>: ${esc(where)}` +
        (pc != null ? ` @ 0x${Number(pc).toString(16)}` : "") +
        (line != null ? ` (line ${esc(line)})` : "") +
        ` · warp ${esc(v(f.warp))} lane ${esc(v(f.lane))} iter ${esc(v(f.iter))}` +
        ` · ref A ${esc(v(f.a))} vs this B ${esc(v(f.b))}</div>`);
    }
    if (cp && cp.text)
      out.push(`<pre style="margin:4px 0;white-space:pre;font-size:inherit">${esc(cp.text)}</pre>`);
    if (cp && cp.next_offset != null)
      out.push(`<div>${esc(cp.next_offset)} rows shown; more changed rows follow</div>`);
    if (!out.length) out.push("<div>no value differences were recorded</div>");
    return out.join("");
  }
  function chip(html, color, title) {
    return `<span style="border:1px solid ${color};color:${color};` +
      `border-radius:4px;padding:1px 7px;white-space:nowrap;cursor:inherit"` +
      `${title ? ` title="${esc(title)}"` : ""}>${html}</span>`;
  }
  function badge(html, color, title) {
    return `<span style="border:1px solid ${color};color:${color};` +
      `border-radius:3px;padding:0 4px;margin-left:5px;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));` +
      `opacity:.85;cursor:inherit"` +
      `${title ? ` title="${esc(title)}"` : ""}>${html}</span>`;
  }
  // Theme tokens: the strip reads on the light theme too.
  const AMBER = "var(--warn)", GREEN = "var(--ok)", RED = "var(--bad)", GREY = "var(--muted)";

  // NaN/±inf arrive as strings; both round-trip exactly, since a threshold must never be shown rounded.
  function num(x) {
    if (x == null) return "—";
    if (typeof x === "boolean") return String(x);
    if (typeof x !== "number") return String(x);
    if (!isFinite(x) || Number.isInteger(x)) return String(x);
    const a = String(x), b = x.toExponential();
    return b.length < a.length ? b : a;
  }

  // A top-level block (docs/ACCEPTANCE.md), also read from run when nested.
  function block(resp, key) {
    if (isObj(resp) && isObj(resp[key])) return resp[key];
    if (isObj(resp) && isObj(resp.run) && isObj(resp.run[key]))
      return resp.run[key];
    return null;
  }
  function hasVerdict(v) { return isObj(v) && typeof v.pass === "boolean"; }

  // Inputs are seeded identically on both sides and recorded as skipped.
  function evalRows(v) {
    const ev = isObj(v) && isObj(v.evaluated) ? v.evaluated : {};
    return Object.keys(ev)
      .map((k) => Object.assign({name: k}, isObj(ev[k]) ? ev[k] : {}))
      .filter((r) => !r.skipped && r.role !== "input");
  }
  function chkText(c) {
    if (!isObj(c)) return "";
    const mark = c.pass ? "✓" : "✗";
    if (c.key === "identical")
      return `${mark} bit-identical (observed ${num(c.observed)})`;
    if (c.key === "within_tol") return `${mark} within tolerance`;
    const rel = /exact_pct/.test(String(c.key)) ? "≥" : "≤";
    return `${mark} ${c.key} ${rel} ${num(c.threshold)} · observed ` +
      `${num(c.observed)}`;
  }

  // The server's outcome (serve/run_outcome.py): a pair verdict passing over outputs that failed, were not compared
  // or are unverified is no green, nor is a malformed outcome. null for an older serve.
  function outcomeOf(run) {
    if (!run || run.outcome == null) return null;
    const o = isObj(run.outcome) ? run.outcome : {};
    const state = typeof o.state === "string" && o.state ? o.state : "malformed";
    return { state, note: o.note != null ? String(o.note) : "",
             worst: isObj(o.worst) && o.worst.name != null ? String(o.worst.name) : "",
             good: state === "pass" || state === "identical",
             word: typeof o.word === "string" && o.word ? o.word : state,
             tolerance: isObj(o.tolerance) && typeof o.tolerance.text === "string" ? o.tolerance.text : "" };
  }
  function outcomeBad(run) {
    const o = outcomeOf(run);
    return o && !o.good ? o : null;
  }
  // What a compare's verdict covers: the set a pick ran, the sets it ran, or your inputs alone (a pair, or both counts 0).
  function checkedWords(rep) {
    const sets = isObj(rep.input_checks) && Array.isArray(rep.input_checks.sets) ? rep.input_checks.sets : [];
    if (isObj(rep.input_set) && rep.input_set.only) return rep.input_set.label;
    // a set the run could not judge (pass: null) proves nothing, so it is never counted as checked
    const judged = sets.filter((x) => isObj(x) && typeof x.pass === "boolean").length;
    if (judged === sets.length) return sets.length > 1 ? sets.length + " input sets" : "your inputs alone";
    return judged + " of " + sets.length + " input sets, " + (sets.length - judged) + " not checked";
  }
  // `against` names the side the compare ran against: the pin, or with nothing pinned this source's reference.
  function resultLine(run, verdict, against = "the pinned reference") {
    const ob = run.ok ? outcomeBad(run) : null;
    // What the compare proves is what it checked: name it beside the server's compare word.
    const one = run.ok && run.checked ? " on " + esc(run.checked) : "";
    const og = run.ok ? outcomeOf(run) : null;
    return (run.ok
      ? ob ? "outputs " + esc(ob.word) + " vs " + against + (ob.note ? " (" + esc(ob.note) + ")" : "")
      : hasVerdict(verdict) && !verdict.pass ? "outputs rejected vs " + against
      : og ? "outputs " + esc(og.word) + " vs " + against
      : "ran current vs " + against
      : "ref compare failed: " + esc(String(run.error || run.stage || "unknown"))) + one;
  }
  // The verdict's first reason and how many more, or "".
  function reasonWords(v) {
    const reasons = hasVerdict(v) && Array.isArray(v.reasons) ? v.reasons : [];
    return (reasons[0] || "") +
      (reasons.length > 1 ? `\n${/* not a wait: a tooltip, native option or abbreviated value. */ "…"} ${reasons.length - 1} more` : "");
  }
  function outputsChip(run, v) {
    const cmp = Array.isArray((run.run || {}).compare) ? run.run.compare : null;
    const ob = outcomeBad(run);
    if (ob) {
      const why = [ob.note, ob.worst ? "first: " + ob.worst : "", reasonWords(v)].filter(Boolean).join("\n");
      return ob.state === "fail" || ob.state === "error"
        ? chip("outputs ✗ " + esc(ob.word), RED,
               (why || "the run's outcome is " + ob.state) +
               (ob.tolerance ? "\ntolerance in force: " + ob.tolerance : "") +
               "\nthis counts even if the verdict passes")
        : chip("outputs ? " + esc(ob.word), AMBER,
               (why || "the run's outcome is " + ob.state) +
               "\nnot a pass, even if the verdict passes");
    }
    // A failing verdict under a good state is still a failure.
    if (hasVerdict(v) && !v.pass)
      return chip("outputs ✗", RED, reasonWords(v) || "the acceptance evaluator refused this run");
    const og = outcomeOf(run);
    if (!og) return chip("outputs ? nothing compared", RED, "the reply carries no outcome from the server");
    // The server's word and tolerance, printed. The hover adds the checks that passed outputs that are not identical.
    const relaxed = hasVerdict(v) ? evalRows(v).filter((r) => r.identical !== true) : [];
    const stale = isObj(v) && v.predicate_stale === true;
    return chip("outputs ✓ " + esc(og.word), GREEN,
        (og.tolerance ? "tolerance in force: " + og.tolerance : "outcome: " + og.state) +
        (og.note ? "\n" + og.note : "") +
        relaxed.map((r) => "\n" + r.name + ": " + (Array.isArray(r.checks)
          ? r.checks.map(chkText).join(", ") : "within tolerance")).join("")) +
      (stale ? badge("tol ⚠", AMBER, "⚠ predicate authored against a different reference") : "");
  }

  function nsWorst(rep) {
    const outs = isObj(rep) && isObj(rep.outputs) ? rep.outputs : {};
    const keys = Object.keys(outs);
    if (!keys.length) return null;
    const k = (rep.worst_output && outs[rep.worst_output])
      ? rep.worst_output : keys[0];
    return isObj(outs[k]) ? outs[k] : null;
  }
  function nsHeadline(rep) {
    if (typeof rep.headline === "string" && rep.headline) return rep.headline;
    const w = nsWorst(rep);
    if (!w) return "no per-output evidence";
    if (w.kind === "exact")
      return `${num(w.mismatch)} mismatch of ${num(w.n)}`;
    const ulp = isObj(w.ulp) ? w.ulp : {};
    return `p99 ULP ${num(ulp.p99)} · ${num(w.pathologies)} pathological`;
  }
  function numscopeChip(ns) {
    // A pinned predicate needing tier 2 already reads red with the reason.
    if (!isObj(ns) || ns.stage === "unavailable") return "";
    const rep = isObj(ns.report) ? ns.report : null;
    if (!rep) return "";
    const w = nsWorst(rep);
    const hot = !!(w && ((typeof w.pathologies === "number" && w.pathologies > 0) ||
                         (typeof w.mismatch === "number" && w.mismatch > 0)));
    const link = ns.html_file
      ? `<a href="data/${esc(ns.html_file)}" target="_blank" rel="noopener"` +
        ` style="text-decoration:none">` : "";
    return link +
      chip("numscope " + esc(nsHeadline(rep)) + (link ? " →" : ""),
           hot ? AMBER : GREY,
           (rep.diagnosis || rep.headline || "tier-2 numerical evidence") +
           "\n(statistics cover the read-back prefix only)") +
      (link ? "</a>" : "");
  }

  // A pair's gate in a few words (serve/pair_verdict.py's why codes); an unknown code is shown as it is.
  const NO_CALL_WORDS = {
    pair_outputs_disagree: "outputs disagree", pair_outputs_not_correct: "outputs wrong",
    pair_outputs_unchecked: "outputs unchecked", pair_timing_withheld: "timing withheld",
    pair_gpu_unknown: "board unknown", pair_work_differs: "work differs",
    pair_launches_differ: "launch counts differ", pair_vouch_not_run: "check did not run" };
  const CALLED = ["FASTER", "SLOWER", "PARITY"];
  // Why a run compare answered instead of a pair (serve/ref_compare_ops.py's _run_compare_why, _precheck and
  // _pair_leg), in plain words, because the server's reason names request fields. An unknown reason shows none.
  const RUN_PATH_WORDS = [
    [/^input_checks\b/, "it asks for the other input sets"],
    [/^bench: false\b/, "this compare asked for no timing"],
    [/^numscope: true\b/, "this compare asked for an accuracy analysis"],
    [/^readback_elements\b/, "it picks its own readback"],
    [/^remember: true\b/, "it keeps a launch record"],
    [/\btier-2\b/, "the reference's tolerances need an accuracy analysis"],
    [/^bench_pair cannot run this pin\b/, "the reference cannot run as a saved version of this kernel"],
  ];
  function runPathWhy(why) {
    const hit = typeof why === "string" && RUN_PATH_WORDS.find(([re]) => re.test(why));
    return hit ? hit[1] : "";
  }
  // The server's call on the two medians (ref → current, µs from the reply, shown in ms as before). A call the pair
  // held shows its reason and no time, because the two times are not comparable; an untimed compare says so.
  function perfChip(r) {
    const p = isObj(r.perf) ? r.perf : {};
    // a call judged on every launch is about the means over every launch (benchpair.js)
    const BP = typeof window !== "undefined" ? window.KBenchPair : null;
    const every = BP ? BP.everyLaunchUs(p.own_launches) : null;
    const us0 = every ? every[0] : typeof p.ref_median_us === "number" ? p.ref_median_us : null;
    const us1 = every ? every[1] : typeof p.cur_median_us === "number" ? p.cur_median_us : null;
    const g = isObj(r.gpu) && r.gpu.name ? ResultGpu.name(r.gpu.gpu_type, r.gpu.name) : "";
    const where = (g ? "on " + g : "") + (typeof p.rounds === "number"
        ? (g ? ", " : "") + p.rounds + " ABBA round" + (p.rounds === 1 ? "" : "s") : "");
    // the clock caveat's tail names kbox's guard and argues the call; the first half is the fact
    const clock = typeof p.clock_caveat === "string"
      ? p.clock_caveat.replace(/, over kbox's [^;]*;.*$/, "; the call stands") : "";
    // a run compare times the two sides apart: say so, and why in plain words when the reason is known
    const pathWhy = p.path === "run_compare" ? runPathWhy(p.path_why) : "";
    // each side's power, and that a phased time per launch is back to back with the L2 carried over (powercard.js;
    // the face keeps its words)
    const PC = typeof window !== "undefined" ? window.PowerCard : null;
    // the sides' caveats (clock, thermal, a pool worker inside the samples), in the serve's words (design §9)
    const notes = [p.caveat, clock, p.thermal_caveat, p.pool_note, p.path === "run_compare" && p.path_why
      ? "not timed as a pair" + (pathWhy ? ", because " + pathWhy : "") : "",
      p.phased ? "phased: each time per launch is back to back, L2 carried over" : "",
      // a PARITY the tail charge made, which the % alone contradicts
      p.call === "PARITY" && typeof p.tail_charge_us === "number" && p.tail_charge_us > 0
        ? `faster only without its own slow launches (+${p.tail_charge_us.toFixed(2)} µs per launch), so the same time` : "",
      PC && isObj(p.power) ? PC.notesText(p.power, !!p.phased) : "",
      BP ? BP.ownLaunchesWords(p.own_launches, { a: "the reference", b: "the current build" }) : ""].filter(Boolean);
    if (CALLED.includes(p.call) && us0 != null && us1 != null) {
      const pct = typeof p.delta_pct === "number" ? p.delta_pct : ((us1 - us0) / us0 * 100);
      const col = p.call === "FASTER" ? GREEN : p.call === "SLOWER" ? AMBER : GREY;
      return chip(`perf ${(us0 / 1000).toFixed(3)}→${(us1 / 1000).toFixed(3)} ms ` +
        `(${pct >= 0 ? "+" : ""}${pct.toFixed(1)}% ${p.call})`, col,
        p.call + (typeof p.noise_pct === "number"
          ? ` (noise ${p.noise_pct.toFixed(1)} %)` : "") + "\n" +
        (every ? "means over every launch, ref → current" : "medians, ref → current") + (where ? ", " + where : "") +
        "; the % and the call compare the mean time per launch" +
        (notes.length ? "\n" + notes.join("\n") : ""));
    }
    if (p.why_code || p.call === null || p.call === "INCONCLUSIVE") {
      const what = Array.isArray(p.expected_failed) && p.expected_failed.length
        ? p.expected_failed.map((k) => (k === "ref" ? "reference" : "current build")).join(" and ") +
          " fails [expected]"
        : NO_CALL_WORDS[p.why_code] || p.why_code || (p.call === "INCONCLUSIVE"
        ? "inconclusive" : "no call");
      return chip("perf: no call · " + esc(what), p.call === "INCONCLUSIVE" ? AMBER : GREY,
        (p.why || "the server made no call") + (p.why_code ? " (" + p.why_code + ")" : "") +
        (where ? "\n" + where : "") + (notes.length ? "\n" + notes.join("\n") : ""));
    }
    return p.why ? chip("perf: " + esc(p.why), GREY, notes.join("\n")) : "";
  }
  // The output pane's verdict line for a compare: the reply's own line, or its error.
  function verdictLineHtml(r) {
    // a compare a public serve's GPU limit stopped is a note, not a failure (boundary_catalog.js gpuLimitHtml)
    if (r && r.ok !== true && window.Boundary && Boundary.gpuLimitCut(r)) return Boundary.gpuLimitHtml(r);
    return r && r.ok === true
      ? `<span class="badge">vs ref</span> <span class="se-reason">${esc(r.text || "compared")}</span>` +
        (r.warning ? ` <span class="badge warn" title="${esc(r.warning)}">warning</span>` : "")
      : `<span class="badge bad">vs ref not compared</span> <span class="se-reason">${esc((r && r.error) ||
        "the server did not answer")}</span>`;
  }

  let RESULT_LINE = "";          // the last compare's one-line outcome
  // pressId: the launch-pane press's cancel id, carried by all three legs.
  async function runCompare(pressId, launch, startedAt) {
    if (cpuOnly() || busy || !compareSide(curName())) return;
    compareStartedAt = startedAt ?? performance.now(); busy = true; paintCtl();
    RESULT_LINE = "";
    try {
      await runCompareInner(typeof pressId === "string" ? pressId : null, launch);
    } finally {
      busy = false; paintCtl();
    }
  }

  // The launch pane's subject is the kernel this pane compares (alias covers the _live fork).
  function launchAimedAt(name) {
    const sub = (window.LaunchPanel && LaunchPanel.subject) ? LaunchPanel.subject() : null;
    return !!sub && (sub.kind || "artifact") === "artifact" && (sub.name === name || sub.alias === name);
  }

  // The pane's refusals apply only when it is aimed at this artifact; a missing GPU applies to every subject.
  function refusal(name) {
    const LP = window.LaunchPanel;
    if (!LP) return "";
    if (launchAimedAt(name) && LP.paramsOf && LP.blocked) return LP.blocked("run") || "";
    return (LP.gpuRefusal && LP.gpuRefusal()) || "";
  }
  // The plan's bench.pre, which a timed compare against a saved version cannot carry (the serve refuses it with 400
  // pre_params), in words after "needs", or "". `L` is the compare's launch bag when known: an untimed one (bench:
  // false) carries no bench.pre. Only the plan of the kernel the launch pane is aimed at counts.
  function preRefusal(name, L) {
    const LP = window.LaunchPanel;
    if (!LP || !LP.plan || typeof LaunchRules !== "object" || !launchAimedAt(name) || (L && L.bench === false)) return "";
    const why = LaunchRules.comparePreWhy("ref", { plan: LP.plan(), timed: true });
    return why ? "a plan without bench.pre (" + why + ")" : "";
  }
  // What Compare vs ref runs against: the pin, or with nothing pinned this source's reference, which the compare builds
  // when the current build has none yet (ref_compare's ref "stated", serve/ref_compare_ops.py) -> {stated, vid, arch,
  // fn}, where `vid` is null for a reference not built yet, or null when there is neither.
  function compareSide(name) {
    if (!name || name !== curName() || twinKernel()) return null;
    // the pin must be read first: an unread or failed read is no "nothing pinned", whose compare would run against
    // this source's reference while a version is pinned
    if (!pinRead(name)) return null;
    const p = currentRef();
    if (p) return { stated: false, vid: p.version_id, arch: p.arch || "", fn: p.function || "" };
    const st = statedOf(name);
    if (!st && !statesRef(name)) return null;
    return { stated: true, vid: st ? st.version_id : null, arch: (st && st.arch) || "", fn: "" };
  }
  const NO_SIDE = "a pinned reference, or a source that states one (__sass__ else bodies or __ref__ blocks)";
  // what a compare with no side (compareSide null) needs, in words after "needs"
  function noSide(name) {
    if (!pinRead(name)) return "the reference pin to be read (open the ref panel to read it again)";
    const fail = TWIN_FAIL && TWIN_FAIL.name === name ? TWIN_FAIL.text : "";
    return fail ? NO_SIDE + " (the source's reference did not build: " + fail + ")" : NO_SIDE;
  }

  // A compare that cannot run says why in a chip that joins the strip, so the previous verdict stays visible; one
  // marker, so refusals do not stack.
  function skipCompare(el, needs) {
    const old = el.querySelector(".ref-skip");
    if (old) old.remove();
    const words = "ref compare skipped: needs " + String(needs);
    el.insertAdjacentHTML(
      "afterbegin",
      '<span class="ref-skip" role="status">' + chip(esc(words), AMBER, words)
        .replace("white-space:nowrap", "white-space:normal") + "</span> ");
    RESULT_LINE = "ref compare did not run: needs " + String(needs);
  }

  async function runCompareInner(pressId, launch) {
    // The pane's own button on a build that is not whole builds first, as a GPU press does (LaunchPanel.ensureBuilt);
    // a launch press built first already. The build's reply says the pin and that the new build's source reference
    // is not built yet, and a compare after it waits for that answer (whenKnown) before it picks its side.
    if (!launch && launchAimedAt(curName()) && window.LaunchPanel && LaunchPanel.ensureBuilt) {
      // its refusals first, so a compare that cannot run never builds
      const first = refusal(curName()) || preRefusal(curName(), null);
      if (first) { skipCompare(strip(), first); return; }
      // the kernel, the same across a build that forks it to `<name>_live`
      const kernel = () => curName().replace(/_live$/, "");
      const asked = kernel();
      // never a compare against a pin read before the build: the launch press refuses the same way
      const needs = await LaunchPanel.ensureBuilt(async () => {
        const known = window.RefCompare && RefCompare.whenKnown
          ? await RefCompare.whenKnown(60000, () => kernel() !== asked) : true;
        if (!known) return "the reference pin to be read again after the build";
        return compareSide(curName()) ? "" : noSide(curName());
      });
      if (kernel() !== asked) return;
      if (needs) { skipCompare(strip(), needs); return; }
    }
    const name = curName(), fn = curFunc(), side = compareSide(name);
    if (!side) { skipCompare(strip(), noSide(name)); return; }
    let vid = side.vid;
    // the pin the compare is sent against, "" with nothing pinned (this source's reference)
    const sentPin = pinKey(REF && REF.name === name ? REF : null);
    // Its own capture kind: the compare is no run of the output pane, so it never orphans one.
    const capture = window.OutputPane?.beginCapture("refCompare");
    // A reply lands for the reference it was sent against: another pin meanwhile (the reference controls, another
    // client's pin read by refresh, another function of it) cleared the strip, and this reply says nothing about it.
    const gone = () => !window.OutputPane?.captureCurrent(capture) ||
      pinKey(REF && REF.name === name ? REF : null) !== sentPin;
    const el = strip();
    // The launch pane's own bag; its refusals come first, before anything is painted or spent.
    let L = {};
    const _subOk = launchAimedAt(name);
    const blocked = refusal(name);
    if (blocked) { skipCompare(el, blocked); return; }
    if (launch) L = launch;
    else if (_subOk && window.LaunchPanel && LaunchPanel.paramsOf)
      L = LaunchPanel.paramsOf("run", { timed: true }) || {};
    // a compare handed its launch (a chain's step), or one that built first, meets the plan's bench.pre only here
    const pre = preRefusal(name, L);
    if (pre) { skipCompare(el, pre); return; }
    el.style.cursor = "pointer";
    el.title = "click for the acceptance detail: predicate, per-output " +
      "evidence, sampling basis";
    el.dataset.tip = "help";
    el.innerHTML = chip(KElapsed.wait("comparing vs ref…", compareStartedAt), GREY);
    // An open panel must never show the last run's evidence while a new run is in flight.
    LAST = null;
    if (OPEN) renderPanel();
    const bits = [];
    // the pin this compare runs against, read before its first await: its function, when it names one
    const pinFn = side.fn;
    // One pair on one board (/api/ref_compare times the reference against the current build on bench_pair, its
    // inputs identical); the SASS and values lenses below are this page's own, with their detail. Untouched keys stay
    // off the wire so the plan decides. The side is named, so an unpin by another client meanwhile is refused rather
    // than compared against this source's reference; a pin of another version meanwhile is compared, and the lenses
    // below follow the version the reply names.
    const runBody = {name, function: fn, sass: false, values: false, ref: side.stated ? "stated" : "ref",
                     bench: L.bench === false ? false
                       : (L.bench || {benchtime: 0.3, warmup: 5})};
    // every compare checks the further input sets, whether or not a SASS edit is active here
    // A pick is this kernel's while its dropdown shows, so a pick the page hides never narrows this compare (this
    // read window.LaunchRules, which a top-level const never is, so the strip judged your inputs alone). With checks on
    // the request the serve takes the run compare, which still times this pair and only this pair.
    const rules = typeof LaunchRules === "object" ? LaunchRules : null;
    const refState = rules && document.getElementById("lxRefSet") ? rules.refStateOf(name) : {};
    const checks = rules ? rules.inputChecksOf(refState) : L.input_checks;
    if (checks) runBody.input_checks = checks;
    // the expected box unticked skips the plan's [expected] here too (docs/COMPARISONS.md section 4)
    if (L.expected === false) runBody.expected = false;
    // a timed compare carries the Timing tab's phased-timing choice (LaunchRules.paramsFor), beside bench
    if (L.phased_timing !== undefined) runBody.phased_timing = L.phased_timing;
    if (L.grid) runBody.grid = L.grid;
    if (L.block) runBody.block = L.block;
    // shmem is the run verbs' key; only /api/trace spells it smem.
    if (L.smem !== undefined && String(L.smem).trim() !== "")
      runBody.shmem = parseInt(L.smem, 10) || 0;
    const rinp = (window.LaunchPanel && LaunchPanel.inputBody)
      ? LaunchPanel.inputBody(L) : null;
    if (rinp) runBody.input = rinp;
    if (L.args && Object.keys(L.args).length) runBody.args = L.args;
    // The plan's own readback ({inputs: "plan", outputs: "plan"}) stays on the pair; a pick takes the run compare.
    if (L.readback_elements) runBody.readback_elements = L.readback_elements;
    if (L.stored_launch === false) runBody.stored_launch = false;
    // Only an explicit true is sent: it asks for the launch record a run writes, which takes the run compare.
    if (L.remember === true) runBody.remember = true;
    // Opt-in tier-2 evidence, which only the run compare computes; the server takes it by itself when the pinned
    // predicate needs that evidence.
    if (DEEP) runBody.numscope = true;
    // An explicit pick wins; otherwise the reference's recorded arch decides: both sides run on one GPU.
    if (L.gpu) {
      runBody.gpu_type = L.gpu;
    } else {
      const rgt = window.Boundary && side.arch ? Boundary.resolveRunGpu(side.arch) : null;
      if (rgt) runBody.gpu_type = rgt;
    }
    const spin = (window.OutputPane && OutputPane.showBusy)
      ? OutputPane.showBusy("comparing current vs " + (side.stated ? "this source's reference" : "the pinned reference") +
                            " in one dispatch…", { op: "compare", startedAt: compareStartedAt })
      : null;
    const runLeg = await leg("ref_compare", Panes.withCancelId(runBody, pressId));
    const rep = runLeg.r;
    // a compare against this source's reference may have built it: the read says so (statedOf)
    if (side.stated && rep.ok && name === curName()) refresh().catch(() => {});
    // The strip's result, never a run of the output pane (as a bench pair is not): the pane keeps its last run, and
    // its verdict line says what the compare found. A compare that lands after the kernel or its pin changed only
    // takes its spinner off.
    // The reply names the reference the serve compared (rep.ref): another client's pin that landed before the serve
    // resolved it, and that this page has not read yet, makes it another reference than the one this was sent for.
    // A compare sent with nothing pinned is this source's reference's (kind "stated"), whatever version it built. A
    // no_reference refusal names none because the pin was cleared meanwhile, so it is not this pin's either. Nor is a
    // ref_moved one, whose rep.ref can equal sentPin when the pin moved from A to B and back while the op read B.
    const otherRef = (isObj(rep.ref) && (side.stated ? rep.ref.kind !== "stated" : pinKey(rep) !== sentPin))
                     || rep.code === "no_reference" || rep.code === "ref_moved";
    const here = !gone() && !otherRef;
    if (spin != null && window.OutputPane && OutputPane.clearBusy)
      OutputPane.clearBusy(here ? verdictLineHtml(rep) : "", spin);
    if (!here) {
      if (otherRef && !gone()) { clearStrip(); refresh().catch(() => {}); }
      RESULT_LINE = "the kernel or its reference changed while the ref compare ran — result dropped";
      return;
    }
    // The outputs chip reads the server's outcome and verdict (the reply's outputs block) as it reads a run's.
    const out = isObj(rep.outputs) ? rep.outputs : {};
    const run = rep.ok ? {ok: true, outcome: out, verdict: out.verdict, checked: checkedWords(rep)} : rep;
    const verdict = rep.ok ? block(run, "verdict") : null, ns = rep.ok ? block(rep, "numscope") : null;
    LAST = {name: name, againstPin: rep.ok && !side.stated, verdict: verdict, numscope: ns,
            perf: rep.ok && isObj(rep.perf) ? rep.perf : null,
            outcome: run.ok ? outcomeOf(run) : null,
            sets: rep.ok && isObj(rep.input_checks) && Array.isArray(rep.input_checks.sets) ? rep.input_checks.sets : []};
    if (typeof LaunchRules === "object") {
      LaunchRules.noteRefSets(name, (rep.input_checks || {}).sets);
      window.LaunchPanel?.paintBusy?.();
    }
    const ob = run.ok ? outcomeBad(run) : null;
    VERDICT = !run.ok ? "bad" : ob ? (ob.state === "fail" ? "bad" : null)
      : (hasVerdict(verdict) ? (verdict.pass ? "ok" : "bad") : null);
    RESULT_LINE = resultLine(run, verdict, side.stated ? "this source's reference" : "the pinned reference");
    // The reply's warning (a launch nobody set, two builds with different math) leads the strip, whole on hover.
    if (rep.warning) {
      const w = String(rep.warning);
      bits.push(chip("⚠ " + esc(w.length > 90 ? w.slice(0, 88) + /* not a wait: a tooltip, native option or abbreviated value. */ "…" : w), AMBER, w)
        .replace("white-space:nowrap", "white-space:normal"));
    }
    if (run.ok) {
      bits.push(outputsChip(run, verdict));
      bits.push(chip(esc(run.checked), /not checked$/.test(run.checked) ? AMBER : GREY, isObj(rep.input_checks) && rep.input_checks.off
        ? "What this verdict covers. The other input sets did not run: " + rep.input_checks.off
        : isObj(rep.input_set) && rep.input_set.only ? "What this verdict covers, and the inputs that were timed."
        : (isObj(rep.input_checks) && Array.isArray(rep.input_checks.unchecked) && rep.input_checks.unchecked.length
          ? "What this verdict covers. Not checked: " + rep.input_checks.unchecked.join(", ") + ". " : "What this verdict covers. ") +
          "Timing comes from your own inputs only."));
      // A side failing its plan's [expected] (the reference is held to today's plan too), by buffer and count; the
      // whole sentence, tolerance and error included, is the chip's hover.
      const exp = isObj(out.expected) ? out.expected : null;
      if (exp) bits.push(chip(Object.keys(exp).map((k) => (k === "ref" ? "reference" : "current build") +
        " fails today's [expected]: " + ((exp[k] || {}).buffers || []).map((b) => esc(b.buffer) +
          (typeof b.bad === "number" ? " " + b.bad + (typeof b.of === "number" ? "/" + b.of : "") : "")).join(", "))
        .join("; "), RED, String(out.note || "")).replace("white-space:nowrap", "white-space:normal"));
      const nsc = numscopeChip(ns);
      if (nsc) bits.push(nsc);
      const pc = perfChip(rep);
      if (pc) bits.push(pc);
    } else {
      // The pair's or the run's own words (outputs.error), whole: a refusal is a sentence, so it wraps in the popover.
      bits.push(chip("not compared: " + esc(out.error || rep.error || "failed"), RED,
                     [rep.code, rep.stage].filter(Boolean).join(" · ") +
                     (rep.hint ? "\n" + rep.hint : ""))
        .replace("white-space:nowrap", "white-space:normal"));
    }
    if (OPEN) renderPanel();
    if (runLeg.cancelled) {
      RESULT_LINE = "ref compare cancelled: " + esc(String(run.error || "stopped by /api/cancel"));
      el.innerHTML = bits.join(" ");
      return;
    }
    // A pin of another function: sass_diff and compare pair functions by name across whole versions, so they would read
    // this function in both. The SASS pane's vs ref diff follows the pinned function (sassdiff.js refFn).
    if (pinFn && pinFn !== fn) {
      bits.push(chip("SASS, values: not compared", GREY, "the pin names the reference's function " + pinFn +
                     ", and these lenses pair functions by name; the SASS pane's vs ref diff shows it"));
      el.innerHTML = bits.join(" ");
      return;
    }
    // the lenses diff the version the compare used: this source's reference, which it may have built just now, or the
    // pin the page sent it against (otherRef dropped any other)
    if (rep.ok && isObj(rep.ref) && rep.ref.version_id) vid = rep.ref.version_id;
    else if (side.stated) vid = null;
    if (!vid) {
      bits.push(chip("SASS, values: not compared", GREY, "the compare named no reference version to diff against"));
      el.innerHTML = bits.join(" ");
      return;
    }
    el.innerHTML = bits.join(" ") + " " + chip(KElapsed.wait("Comparing…", compareStartedAt), GREY);
    const sdLeg = await leg("sass_diff", Panes.withCancelId({a: vid, b: "current:" + name}, pressId));
    const sd = sdLeg.r;
    if (gone()) return;
    if (sdLeg.cancelled) {
      bits.push(chip("SASS: cancelled", GREY, sd.error || ""));
      RESULT_LINE += " · cancelled before the SASS and value lenses";
      el.innerHTML = bits.join(" ");
      return;
    }
    if (sd.ok) {
      const fns = (sd.functions || []).filter((f) => !f.skipped);
      const nSkip = (sd.functions || []).length - fns.length;
      const oa = (sd.only_a || []).length, ob = (sd.only_b || []).length;
      const sm = sd.summary || null;
      const tot = (k) => sm && typeof sm[k] === "number" ? sm[k]
        : fns.reduce((s, f) => s + ((f.stats || {})[k] || 0), 0);
      const ch = tot("changed"), ad = tot("added"), rm = tot("removed"),
            rn = tot("renamed_only"), en = tot("encoding_only");
      const t = "per-function: " + fns.map((f) =>
        `${f.function}: ${JSON.stringify(f.stats)}`).join("\n") +
        (oa ? "\nonly in ref: " + sd.only_a.join(", ") : "") +
        (ob ? "\nonly in current: " + sd.only_b.join(", ") : "") +
        (nSkip ? "\n" + nSkip + " function(s) skipped (too large to diff)"
               : "") +
        "\n" + esc(sd.normalized || "");
      const extras = [];
      if (oa) extras.push(`−${oa} fn`);
      if (ob) extras.push(`+${ob} fn`);
      if (nSkip) extras.push(`${nSkip} undiffed`);
      // ref == current is the good case, not "nothing to diff".
      if (sd.same_id === true)
        bits.push(chip("SASS ≡ ref", GREEN,
                       "the current version IS the pinned reference — " +
                       "identical by construction"));
      // Green must cover everything: no changed lines, no one-sided functions, nothing skipped.
      else if (ch + ad + rm === 0 && !oa && !ob && !nSkip)
        bits.push(chip(rn === 0 && en === 0 ? "SASS ✓ identical"
                       : rn === 0 ? `SASS ≈ encoding-only (${en} row${en === 1 ? "" : "s"})`
                       : `SASS ≈ regs-only (${rn} renamed)`,
                       GREEN, t));
      else
        bits.push(chip(`SASS ~${ch} +${ad} −${rm} (${rn} renamed-only` + (en ? `, ${en} encoding-only` : "") +
                       (extras.length ? "; " + extras.join(", ") : "") + ")",
                       AMBER, t));
    } else {
      bits.push(chip("SASS: " + esc(sd.error || "failed"), RED, sd.stage));
    }
    el.innerHTML = bits.join(" ") + " " + chip(KElapsed.wait("Comparing…", compareStartedAt), GREY);
    // Its chip opens where values diverge; "vs ref →" sets B to the reference so every pane shows its delta.
    const cp = (await leg("compare", Panes.withCancelId(
      {a: vid, b: name + ".json", format: "text", limit: 40}, pressId))).r;
    if (gone()) return;
    if (cp.ok) {
      const s = cp.summary || {};
      const div = s.series_diverged, tot = s.series_compared;
      const lbl = tot ? `values ${div}/${tot} series diverged`
                      : "values: no cross-side series";
      const how = (s.comparability && s.comparability.status) || "";
      const btn = "font:inherit;background:none;border:0;padding:0;cursor:pointer";
      bits.push(`<button type="button" data-vdetail="1" aria-expanded="false" style="${btn}">` +
        chip(lbl + " ▾", div ? AMBER : (tot ? GREEN : GREY),
             "where the values differ: the first divergence and the changed rows" +
             (how ? " (" + how + ")" : "")) + "</button>");
      bits.push(`<button type="button" data-pair-ref="${esc(vid)}" style="${btn}">` +
        chip("vs ref →", GREY, "compare every pane with the reference " +
             "(B = ★ reference on the state bar)") + "</button>");
      bits.push(`<div id="rcValuesDetail" hidden style="flex-basis:100%;max-height:40vh;` +
        `overflow:auto">${valuesDetailHtml(cp)}</div>`);
    } else {
      bits.push(chip("values: " + esc(cp.error || "failed"), RED, cp.stage));
    }
    el.innerHTML = bits.join(" ");
  }

  // Depth only: the predicate in force, per-output evidence, the sampling basis and the editor.
  const PANEL_CSS = `
#refPanel { margin: 2px 12px 8px; padding: 8px 10px; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));
  line-height: 1.5; border: 1px solid var(--border,#2d333b);
  border-radius: 8px; background: var(--panel,#161b22); }
#refPanel h4 { margin: 0; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); font-weight: 600; }
#refPanel button { font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
.rfp-hd { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.rfp-sp { margin-left: auto; }
.rfp-mut { color: var(--muted,#768390); }
.rfp-sm { font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
.rfp-warn { color: var(--warn); }
.rfp-bad { color: var(--bad); white-space: pre-wrap; word-break: break-word; }
.rfp-sec { margin-top: 8px; }
.rfp-pre { margin: 3px 0; padding: 5px 8px; background: var(--bg2);
  border: 1px solid var(--border,#2d333b); border-radius: 6px;
  white-space: pre-wrap; word-break: break-word; }
.rfp-tbl { display: block; overflow-x: auto; border-collapse: collapse;
  margin: 4px 0; }
.rfp-tbl th, .rfp-tbl td { text-align: left; vertical-align: top;
  padding: 2px 12px 2px 0; border-bottom: 1px solid var(--border,#2d333b); }
.rfp-tbl th { color: var(--muted,#768390); font-weight: 600; }
.rfp-ta { width: 100%; box-sizing: border-box; min-height: 62px; font: inherit;
  background: var(--bg2); color: var(--fg,#c9d1d9); border-radius: 6px;
  border: 1px solid var(--border,#2d333b); padding: 5px 7px; }
.rfp-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  margin-top: 4px; }
.rfp-link { color: var(--accent,#539bf5); }
`;

  function panelEl() {
    let el = $("refPanel");
    if (el) return el;
    if (window.Panes && Panes.injectCss) Panes.injectCss("rfp-css", PANEL_CSS);
    el = document.createElement("div");
    el.id = "refPanel";
    strip().insertAdjacentElement("afterend", el);
    return el;
  }
  function closePanel() {
    OPEN = false;
    const el = $("refPanel");
    if (el) el.remove();
  }
  async function openPanel() {
    OPEN = true;
    predicateStartedAt = performance.now();
    const name = curName();
    renderPanel();
    // Read lazily: the strip-only path costs no extra request.
    if (!CFG || CFG.name !== name || CFG.err) {
      const r = await api("ref_config", {name});
      if (!OPEN || curName() !== name) return;
      CFG = (r && r.ok) ? Object.assign({}, r, {name: name})
                        : {name: name, ref_config: null,
                           err: (r && r.error) || "refused"};
      renderPanel();
    }
  }

  function renderPanel() {
    if (!OPEN) return;
    const el = panelEl();
    const name = curName();
    const V = (LAST && LAST.name === name) ? LAST : null;
    const v = V && hasVerdict(V.verdict) ? V.verdict : null;
    const ns = V && isObj(V.numscope) ? V.numscope : null;
    const cfg = (CFG && CFG.name === name) ? CFG : null;
    const stored = cfg && isObj(cfg.ref_config) ? cfg.ref_config : null;
    // The editor always shows the saved config. It only applied if this compare used the pin.
    const applied = V?.againstPin ? stored : null;
    const pred = v && isObj(v.predicate) ? v.predicate
               : (applied && isObj(applied.acceptance) ? applied.acceptance : null);
    const authored = (v && v.authored_for_version_id) ||
                     (applied && applied.authored_for_version_id) || null;
    const stale = v ? v.predicate_stale === true : !!(applied && cfg.stale === true);
    const tolWords = (V && V.outcome && V.outcome.tolerance) || (cfg && cfg.tolerance_rule) || "";
    const p = [];

    p.push(`<div class="rfp-hd"><h4>acceptance</h4>` +
      (v ? `<span class="${v.pass ? "rfp-mut" : "rfp-bad"}">` +
           `${v.pass ? "PASS" : "FAIL"} · tier ` +
           `${esc(v.tier != null ? String(v.tier) : "?")}` +
           `${V.outcome ? " · " + esc(V.outcome.word) : ""}</span>` : "") +
      `<span class="rfp-sp"></span>` +
      `<button type="button" id="rfpX">close</button></div>`);

    if (stale)
      p.push(`<div class="rfp-warn">⚠ predicate authored against a different ` +
        `reference` + (authored ? ` (authored for ${esc(authored)}` +
          (cfg && cfg.current_ref_version_id
            ? `, current ref ${esc(cfg.current_ref_version_id)}` : "") + `)`
          : "") + ` — re-check that it still says what you mean</div>`);

    p.push(`<div class="rfp-sec"><div class="rfp-mut">predicate in force</div>` +
      (pred
        ? `<div class="rfp-pre">${esc(JSON.stringify(pred, null, 2))}</div>`
        // what the serve judged by: the last compare's tolerance, else its rule for this kernel's next one
        : `<div class="rfp-pre rfp-mut">no acceptance predicate` +
          `${tolWords ? " — " + esc(tolWords) : ""}</div>`) + `</div>`);

    if (v && !v.pass && Array.isArray(v.reasons) && v.reasons.length)
      p.push(`<div class="rfp-sec"><div class="rfp-mut">why it failed</div>` +
        `<div class="rfp-bad">${v.reasons.map((x) => {
          const set = ((V && V.sets) || []).find((s) => s && s.label && s.seed != null && String(x).startsWith(s.label + ": "));
          return esc(x) + (set && typeof LaunchRules === "object" ? " " + LaunchRules.refSetLinkHtml(set, LAST && LAST.name, esc) : "");
        }).join("\n")}</div></div>`);

    const rows = v ? evalRows(v) : [];
    const sampled = ns && isObj(ns.sampled) ? ns.sampled : {};
    if (rows.length) {
      const body = rows.map((r) => {
        const s = isObj(sampled[r.name]) ? sampled[r.name] : null;
        const basis = s
          ? `${num(s.read_back)} of ${num(s.count)} elements`
          : (r.read_back != null ? `${num(r.read_back)} read back` : "—");
        const checks = (Array.isArray(r.checks) && r.checks.length)
          ? r.checks.map((c) => `<div>${esc(chkText(c))}</div>`).join("")
          : `<span class="rfp-mut">—</span>`;
        return `<tr><td>${esc(r.name)}</td>` +
          `<td class="rfp-mut">${esc(String(r.role || "output"))}</td>` +
          `<td class="rfp-mut">${esc(basis)}</td>` +
          `<td>${r.identical === true ? "identical"
                : r.identical === false ? "differs" : "—"}</td>` +
          `<td>${checks}</td>` +
          `<td>${r.pass ? "✓" : `<span class="rfp-bad">✗</span>`}</td></tr>`;
      }).join("");
      p.push(`<table class="rfp-tbl"><thead><tr><th>output</th><th>role</th>` +
        `<th>sampled</th><th>tier 1</th><th>checks</th><th></th></tr></thead>` +
        `<tbody>${body}</tbody></table>` +
        `<div class="rfp-mut rfp-sm">every statistic above covers the ` +
        `read-back PREFIX only — lanes beyond it were never compared</div>`);
    }

    // each side's power, from the reply's perf.power (powercard.js lays it out; the serve computed it)
    const perf = V && isObj(V.perf) ? V.perf : null;
    const PCm = typeof window !== "undefined" ? window.PowerCard : null;
    if (perf && isObj(perf.power) && PCm) p.push(PCm.panelHtml(perf.power, !!perf.phased));

    if (ns) {
      if (ns.stage === "unavailable")
        p.push(`<div class="rfp-sec rfp-mut">tier 2 (numscope) unavailable` +
          (ns.why ? `: ${esc(String(ns.why))}` : "") + `</div>`);
      else {
        const rep = isObj(ns.report) ? ns.report : null;
        const pq = isObj(ns.post_quant) ? ns.post_quant : null;
        p.push(`<div class="rfp-sec"><div class="rfp-mut">tier 2 — numscope` +
          `</div>` +
          (rep ? `<div>${esc(nsHeadline(rep))}</div>` : "") +
          (pq ? Object.keys(pq).map((k) => {
            const q = isObj(pq[k]) ? pq[k] : {};
            return `<div class="rfp-mut rfp-sm">post_quant ${esc(k)}` +
              (q.headline ? ": " + esc(String(q.headline)) : "") + `</div>`;
          }).join("") : "") +
          (ns.html_file
            ? `<div><a class="rfp-link" href="data/${esc(ns.html_file)}" ` +
              `target="_blank" rel="noopener">full numscope report ↗</a></div>`
            : "") +
          (ns.html_error
            ? `<div class="rfp-mut rfp-sm">report not written: ` +
              `${esc(String(ns.html_error))}</div>` : "") + `</div>`);
      }
    }

    if (ST && ST.numscope === true)
      p.push(`<div class="rfp-row"><label><input type="checkbox" id="rfpDeep"` +
        `${DEEP ? " checked" : ""}> deep compare (numscope)</label>` +
        `<span class="rfp-mut rfp-sm">collects tier-2 ULP / pathology ` +
        `evidence on the next [vs ref] run (a pinned predicate that needs it ` +
        `turns it on by itself)</span></div>`);

    if (cfg && !cfg.err) {
      const txt = stored && isObj(stored.acceptance)
        ? JSON.stringify(stored.acceptance, null, 2) : "";
      p.push(`<div class="rfp-sec"><div class="rfp-mut">acceptance predicate ` +
        `(JSON) — applies only to comparisons against the pinned reference</div>` +
        `<textarea class="rfp-ta" id="rfpTa" spellcheck="false" ` +
        `placeholder='{"tolerance": {"max_abs": 1e-6}}'>${esc(txt)}</textarea>` +
        `<div class="rfp-row">` +
        `<button type="button" id="rfpSave">save</button>` +
        `<button type="button" id="rfpClr"${stored ? "" : " disabled"}>` +
        `clear</button>` +
        `<span class="rfp-mut rfp-sm">${stored && stored.set_at
          ? "set " + esc((typeof fmtWhenFull === "function" && fmtWhenFull(stored.set_at)) ||
                         String(stored.set_at)) : ""}</span></div>` +
        `<div id="rfpErr"></div></div>`);
    } else if (cfg && cfg.err) {
      p.push(`<div class="rfp-sec rfp-mut">predicate editing unavailable: ` +
        `${esc(cfg.err)}</div>`);
    } else {
      p.push(`<div class="rfp-sec rfp-mut">${KElapsed.wait("reading the stored predicate…", predicateStartedAt)}</div>`);
    }

    el.innerHTML = p.join("");
    const x = $("rfpX"); if (x) x.onclick = closePanel;
    const d = $("rfpDeep"); if (d) d.onchange = () => { DEEP = !!d.checked; };
    const sv = $("rfpSave"); if (sv) sv.onclick = () => savePred(false);
    const cl = $("rfpClr"); if (cl) cl.onclick = () => savePred(true);
  }

  async function savePred(clear) {
    const name = curName();
    const errEl = $("rfpErr");
    let body;
    if (clear) body = {name: name, clear: true};
    else {
      const ta = $("rfpTa");
      const raw = ((ta || {}).value || "").trim();
      if (!raw) {
        if (errEl) errEl.innerHTML = `<div class="rfp-bad">empty — use ` +
          `[clear] to remove the stored predicate</div>`;
        return;
      }
      let obj;
      try { obj = JSON.parse(raw); }
      catch (e) {
        if (errEl) errEl.innerHTML = `<div class="rfp-bad">not valid JSON: ` +
          `${esc((e && e.message) || e)}</div>`;
        return;
      }
      body = {name: name, acceptance: obj};
    }
    if (errEl) errEl.innerHTML = `<div class="rfp-mut">${KElapsed.wait("saving…")}</div>`;
    const r = await api("ref_config", body);
    if (!OPEN || curName() !== name) return;
    if (!r || !r.ok) {
      const errs = Array.isArray(r && r.errors) && r.errors.length
        ? r.errors : [(r && r.error) || "refused"];
      const e2 = $("rfpErr");
      if (e2) e2.innerHTML = `<div class="rfp-bad">${errs.map(esc)
        .join("\n")}</div>`;
      return;
    }
    CFG = Object.assign({}, r, {name: name});
    renderPanel();
    // The strip was evaluated under the old predicate: re-run instead of re-deriving a verdict.
    if (LAST && LAST.name === name && REF && REF.ref && !busy) runCompare();
    else refresh();
  }

  function init() {
    // A Run's or a Perf's compare against the pinned version, and its function, colours the chip as the strip's own
    // compare does: the outcome first, so a pass of the pair over outputs that fail their check is no green.
    document.addEventListener("kscope:result", (e) => {
      const d = e && e.detail;
      if (!d || (d.kind !== "run" && d.kind !== "time") || !d.payload || d.name !== curName()) return;
      const p = currentRef(), r = d.payload, ref = r.reference;
      if (!p || !isObj(ref) || ref.version_id !== p.version_id || (ref.function || "") !== (p.function || "") ||
          (d.fn && d.fn !== curFunc())) return;
      const v = r.verdict || (r.outcome && r.outcome.verdict);
      const ob = r.ok === false ? null : outcomeBad(r);
      if (r.ok === false) VERDICT = "bad";
      else if (ob) VERDICT = ob.state === "fail" ? "bad" : null;
      else if (v && typeof v.pass === "boolean") VERDICT = v.pass ? "ok" : "bad";
      paintChip();
    });
    isLive().then((live) => {
      // static/viewer-only: stay dormant, but tell the panes the pin state is settled (none), so a line waiting
      // for it draws
      if (!live) { document.dispatchEvent(new CustomEvent("kscope:ref")); return; }
      const k = $("kernel");
      if (k) k.addEventListener("change", () => {
        REF = null; SEEN = null; CFG = null; paintCtl(); clearStrip(); refresh();
      });
      paintCtl(); refresh();
    });
  }
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", init);
  else init();
  // whether pinned() answers for this kernel yet: a static page never pins, nor does a page with no
  // kernel open (a project row runs on its own), and a pin or clear still saving leaves it open until it lands
  const known = () => LIVE === false || !!looking() || !curName() || (SEEN === curName() && REF_PENDING !== curName());
  window.RefCompare = {refresh, live: () => LIVE === true, pinned: () => !!currentRef(),
                       pinnedInfo: () => {
                         const r = currentRef();
                         return r ? { version_id: r.version_id, artifact: r.artifact || "",
                                      kernel: r.kernel || "", function: r.function || "", label: r.label || "" } : null;
                       },
                       known, adopt, perfChip, pinStated, pinById,
                       twinWanted, statedOf, pinIsStated, ensureStated, keepStated, openStated, coverageOf, statesRef,
                       // the versions the chip's "another kernel" list offers for `name`, "current" first
                       versionsOf: otherVersions,
                       // open the chip's popover, its version list among the rest (sassdiff.js's pin dialog)
                       openChip: () => { paintChip(); if (CHIP_POP && !$("refChip").hidden) CHIP_POP.open(); },
                       // the version pinned for `name` as the page last read or set it, null for none, undefined while
                       // unread: statepair.js's B menu offers it without waiting for the page's aliases to be read again
                       pinOf: (name) => (REF && REF.name === name && SEEN === name
                         ? (isObj(REF.ref) && REF.ref.version_id) || null : undefined),
                       // the pinned version's function a compare runs, when the pin names one (its symbol), or ""
                       pinnedFunction: (name) => (REF && REF.name === name && currentRef() && REF.ref.function) || "",
                       // the open kernel's stated reference is building now (buildStated), whatever the pin
                       stating: (name) => STATING.has(name),
                       // why the last reference asked for `name` did not build, or ""; a new build forgets it
                       twinFail: (name) => (TWIN_FAIL && TWIN_FAIL.name === name ? TWIN_FAIL.text : ""),
                       forgetFail: (name) => { if (TWIN_FAIL && TWIN_FAIL.name === name) TWIN_FAIL = null; },
                       // why the pinned version cannot run on a compare's side 0 (ref_set's runnable_why, or a pin
                       // whose version is no longer stored), or ""
                       unrunnable: () => {
                         const r = currentRef();
                         return !r ? "" : r.missing ? "the pinned version is no longer stored"
                           : r.runnable === false ? String(r.runnable_why || "it cannot run") : "";
                       },
                       // a build's stamp when it starts, numbered by sending() as each of its requests goes out
                       stamp: () => ({ answers: ANSWERS, sent: 0 }),
                       sending,
                       // the pinned version {version_id, face}, or null: what "Time against…" offers as the reference
                       pinnedRef: () => {
                         // only a version of this kernel's family (an agent copy's base too, serve/agent_copy.py)
                         // or of its twin: "Time against…" times it as a state of this kernel, and the serve refuses
                         // another kernel's (code not_this_target)
                         const r = currentRef(), n = curName();
                         const cp = n && typeof agentCopyOf === "function" ? agentCopyOf(n) : null;
                         const ours = [n, cp && cp.base].filter(Boolean).flatMap((k) => [k, KSubject.twinName(k)]);
                         // a pin of another function times only through the run compare, which launches it
                         return r && r.version_id && !r.function && n && ours.includes(r.artifact || r.kernel)
                           ? { version_id: r.version_id, face: refFace(r, n).label } : null;
                       },
                       // resolves with known() once it is true, after `ms`, or as soon as `stop()` says so; a pin
                       // never read is read now (a pin or clear still saving answers by itself)
                       whenKnown: (ms, stop) => new Promise((resolve) => {
                         if (SEEN !== curName() && REF_PENDING !== curName()) refresh().catch(() => {});
                         const t0 = Date.now();
                         (function check() {
                           if (known() || Date.now() - t0 >= ms || (stop && stop())) resolve(known());
                           else setTimeout(check, 50);
                         })();
                       }),
                       // what Compare vs ref runs against now (compareSide), or null
                       side: () => compareSide(curName()),
                       blocked: () => (compareSide(curName()) ? refusal(curName()) : ""),
                       run: async (opts) => {
                         if (cpuOnly()) return { line: "Running against a reference needs a GPU.", ok: false };
                         if (!compareSide(curName())) return { line: "ref compare needs " + noSide(curName()) };
                         if (busy) return { line: "ref compare still running" };
                         const L = (opts && opts.launch) || null;
                         await runCompare(L && typeof L.cancel_id === "string" ? L.cancel_id : null, L, opts?.progressStartedAt);
                         return { line: RESULT_LINE || "ref compare did not run",
                                  ok: !/failed|dropped|did not run|cancelled/.test(RESULT_LINE || "x") };
                       }};
})();
