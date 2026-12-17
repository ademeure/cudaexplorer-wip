"use strict";
// The ISA atlas pane: the viewer's atlas.html?embed=1 in a frame, driven over sass-isa/atlas-embed@1
// (sass-isa/docs/ISA_ATLAS.md; docs/SASS_VIEWER.md "The ISA atlas pane"). The atlas stays a viewer; KernelScope
// owns every edit (Apply to row, Apply to line, Copy). Messages count only from the frame's window and the viewer's
// origin and are posted to that origin, never "*". The pure half loads in node (tests/js_atlas_logic.mjs).
(function () {
  const TIERS = {
    exact: { label: "exact", cls: "exact",
             tip: "nvdisasm prints this head with operands of these shapes" },
    reordered: { label: "reordered", cls: "reordered",
                 tip: "the same modifiers, in nvdisasm's order" },
    close: { label: "close", cls: "close",
             tip: "a width synonym, PTX's name, one misspelt modifier, a required token added or a foreign one dropped" },
    guess: { label: "guess", cls: "guess",
             tip: "more than that changed: operands, a mnemonic typo, a tie or a hypothesis. Check it in the atlas" },
    op: { label: "op only", cls: "op", tip: "the mnemonic only: the atlas lists no combinations for it" },
    none: { label: "not on this SM", cls: "none", tip: "not a mnemonic of this SM" },
  };
  // An unknown tier (a newer resolver's) is still not exact: shown under its own name, styled as a guess.
  const tierOf = (conf) => TIERS[conf] || (typeof conf === "string" && conf
    ? { label: conf.slice(0, 24), cls: "guess", tip: "the atlas's own tier for this reading: check it in the atlas" }
    : null);

  function formLabel(vk) {
    const m = String(vk || "").match(/_([0-9A-Fa-f]{3,4})$/);
    return m ? "0x" + m[1].replace(/^0+(?=.)/, "").toLowerCase() : String(vk || "");
  }
  // Spacing, a trailing ; and reuse flags, in either spelling (.reuse, an inline row's .r), are not part of what
  // the instruction is.
  function norm(line) {
    return String(line == null ? "" : line).replace(/(?<=[\p{L}\p{N}_\]|}\-])\.r(?:euse)?(?![\p{L}\p{N}_])/gu, "")
      .replace(/\s*;\s*$/, "").replace(/\s+/g, " ").replace(/\s*,\s*/g, ", ").trim();
  }
  function originLabel(o) {
    if (!o) return "";
    if (o.kind === "row") {
      if (o.ordinal != null && o.numbers) return "row " + o.ordinal;
      return "row " + (o.address || "0x" + ((o.addr >>> 0).toString(16).padStart(4, "0")));
    }
    if (o.kind === "line") return (o.file ? String(o.file).split("/").pop() + ":" : "line ") + o.line;
    return "";
  }
  // K7: only from the frame's own window and the viewer's origin, and only in the protocol's shape.
  function acceptMessage(ev, win, origin) {
    if (!ev || !win || !origin || ev.source !== win || ev.origin !== origin) return false;
    const m = ev.data;
    return !!m && typeof m === "object" && m.v === 1 && typeof m.type === "string";
  }
  const str = (v, max) => (typeof v === "string" ? v.slice(0, max || 2000) : null);
  // One non-blank line of at most max characters: Apply, Replace and Copy never write an empty, cut or multi-line text.
  const oneLine = (v, max) => (typeof v === "string" && v.length <= max && v.trim()
    && !/[\r\n\u2028\u2029]/.test(v) ? v : null);
  const list = (v, n) => (Array.isArray(v) ? v.slice(0, n || 16) : []);
  // The atlas's word on its line (optional; atlas-batch7). ready: true assembles, false does not, null is not judged
  // here or still pending (the verdict follows within its 6 s budget).
  const VERDICTS = ["assembles", "pending", "unfinished", "refused", "fails", "unchecked"];
  function cleanCheck(c) {
    if (!c || typeof c !== "object" || VERDICTS.indexOf(c.verdict) < 0) return null;
    return { verdict: c.verdict, why: str(c.why, 1000) || "", class: str(c.class, 60),
             repaired: c.repaired === true,
             fillable: c.fillable === true || c.fillable === false ? c.fillable : null,
             filledIn: c.filledIn === "refused" || c.filledIn === "fails" ? c.filledIn : null,
             pending: c.pending === true,
             dropped: list(c.dropped, 8).filter(d => d && typeof d === "object" && typeof d.text === "string" && d.text &&
                                                  (d.slot === null || d.slot === undefined || typeof d.slot === "string"))
               .map(d => ({ slot: str(d.slot, 16), text: str(d.text, 200), why: str(d.why, 300) || "" })) };
  }
  const checking = (st) => !!(st && st.check && (st.check.verdict === "pending" || st.check.pending));
  // Only the fields this pane reads, each type-checked: the page renders them as text only.
  function cleanState(m) {
    const inl = m && m.inline && typeof m.inline === "object" ? m.inline : null;
    return {
      arch: str(m.arch, 32), op: str(m.op, 64), head: str(m.head, 200), form: str(m.form, 80),
      route: str(m.route, 2000), seen: m.seen === true, hyp: m.hyp === true,
      line: oneLine(m.line, 1000), changed: m.changed === true,
      dropped: list(m.dropped).filter(x => x && typeof x === "object")
        .map(x => ({ slot: str(x.slot, 16), text: str(x.text, 200) || "", why: str(x.why, 300) || "" })),
      filled: list(m.filled).filter(x => x && typeof x === "object")
        .map(x => ({ slot: str(x.slot, 16) || "", text: str(x.text, 200) || "", why: str(x.why, 300) || "",
                     placeholder: x.placeholder === true, replaced: str(x.replaced, 200),
                     example: str(x.example, 200), head: x.head === true, src: str(x.src, 16) })),
      ready: m.ready === true || m.ready === false || m.ready === null ? m.ready : undefined,
      check: cleanCheck(m.check),
      placeholders: list(m.placeholders).map(x => str(x, 40)).filter(Boolean),
      notes: list(m.notes, 8).map(x => str(x, 300)).filter(Boolean),
      regs: ["binders", "scratch", "literal"].indexOf(m.regs) >= 0 ? m.regs : null,
      reset: typeof m.reset === "string" && m.reset.length >= 1 && m.reset.length <= 128 ? m.reset : null,
      inline: inl ? (inl.refused ? { refused: str(inl.refused, 400) || "refused" }
                                 : { line: str(inl.line, 1000), block: str(inl.block, 4000),
                                     notes: list(inl.notes, 8).map(x => str(x, 300)).filter(Boolean) })
                  : null,
    };
  }
  function alternativesOf(res) {
    return list(res && res.alternatives, 6)
      .filter(a => a && typeof a.head === "string" && typeof a.route === "string" && a.route)
      .slice(0, 3).map(a => ({ head: a.head, route: a.route }));
  }
  // What differs, minus where the reading came from (inlineatlas.js:differText reads the same answers).
  function differText(x) {
    const s = x && str(x.text, 300);
    if (!s) return "";
    if (x.kind === "hypothesis") {
      const m = s.match(/^no corpus row prints ([^\s;]+)( with this form)?/);
      return m ? m[1] + " is untested: no compiled code uses it" + (m[2] ? " in this form" : "") : s;
    }
    return s.replace(/; the form's corpus sample prints (.+) there$/, "; usually $1");
  }
  function differsText(res, max) {
    const d = list(res && res.differs, 8).map(differText).filter(Boolean);
    return d.slice(0, max || 1).join("; ");
  }
  function barModel(cur) {
    if (!cur || !cur.req) return { mode: "empty" };
    const was = cur.req.text;
    const st = cur.state;
    const now = st && st.line != null ? st.line : null;
    const changed = now != null && norm(now) !== norm(was);
    const kind = cur.req.origin && cur.req.origin.kind;
    const bl = kind === "row" ? cur.req.origin.block_line : null;
    const block = Number.isInteger(bl) && bl >= 1 ? bl : null;
    // A line the atlas says does not assemble, or is still checking, writes nothing (Copy still takes it); a pending
    // verdict holds at most CHECK_WAIT_MS.
    const waiting = changed && !!st && st.ready !== true && st.ready !== false &&
      !!st.check && st.check.verdict === "pending";
    const late = waiting && !!(cur.checkWait && cur.checkWait.over);
    const pending = waiting && !late;
    const notReady = changed && !!st && (st.ready === false || pending);
    const resetting = !!cur.resetWait;
    return {
      mode: changed ? "changed" : "same", was, now: changed ? now : was, kind,
      apply: kind === "row" ? { label: "Apply to row", on: changed && !notReady && !resetting }
        : kind === "line" ? { label: "Apply to line", on: changed && !notReady && !resetting } : null,
      notReady, pending, late, resetting, check: changed && st ? st.check : null,
      line: block ? { label: `Open line ${block}`, block } : null,
      composable: !st || st.line != null,
      picked: !!(st && st.changed),
    };
  }
  function placeholderNames(st) {
    const filled = (st && st.filled) || [];
    const slots = st && st.placeholders && st.placeholders.length ? st.placeholders
      : filled.filter(f => f.placeholder).map(f => f.slot);
    const out = [];
    for (const s of slots) {
      const f = filled.find(x => x.placeholder && x.slot === s);
      const t = (f && f.text) || s;
      if (t && out.indexOf(t) < 0) out.push(t);
    }
    return out;
  }
  // The atlas's own check budget is 6 s; past this the lint and the build decide.
  const CHECK_WAIT_MS = 8000;
  const WAIT_WORDS = `not checked: the atlas did not answer within ${CHECK_WAIT_MS / 1000} s, so the lint and the build decide`;
  // The embed answers once its target is on screen, which can wait on a fetch with no end.
  const RESET_WAIT_MS = 8000;
  // How long Apply or Copy waits for the atlas to set a field the reader was typing into (atlas-embed@1 sync).
  const SYNC_WAIT_MS = 1500;
  const CHECK_SETTLE_MS = 6500;
  const OPEN_WORDS = "A field in the atlas holds a value it refuses: fix it there, or press Esc in it.";
  const RESET_LATE_WORDS = `The atlas did not answer Reset within ${RESET_WAIT_MS / 1000} s. Reset asks again.`;
  function verdictModel(m, st, fillLate) {
    if (!m || m.mode !== "changed" || !st) return null;
    const dropped = ((m.check && m.check.dropped) || [])
      .map(d => ({ label: (d.slot ? d.slot + ": " : "") + d.text, why: d.why || "", slot: d.slot, text: d.text }));
    if (m.pending) return { v: "pending", label: "checking…", also: null, why: "", dropped };
    if (m.late) return { v: "late", label: WAIT_WORDS, also: null, why: "", dropped };
    if (!m.notReady) return dropped.length ? { v: "dropped", label: "", also: null, why: "", dropped } : null;
    const c = m.check || { verdict: "fails", why: "" };
    if (c.verdict === "unchecked")
      return { v: "unchecked", label: "not checked", also: null, why: c.why || "", dropped };
    const v = ["unfinished", "refused", "fails"].indexOf(c.verdict) >= 0 ? c.verdict : "fails";
    if (v === "unfinished") {
      const names = placeholderNames(st);
      const also = c.fillable === true ? { text: "assembles once filled in", v: "ok" }
        : c.filledIn === "refused" ? { text: "refused by the assembler once filled in", v: "refused" }
        : c.filledIn === "fails" || c.fillable === false ? { text: "does not assemble once filled in", v: "fails" }
        : c.pending && !fillLate ? { text: "checking the filled-in line…", v: "pending" } : null;
      return { v, label: names.length ? "unfinished: fill " + names.join(", ") : "unfinished", also, why: c.why || "", names, dropped };
    }
    return { v, label: v === "refused" ? "refused by the assembler" : "does not assemble", also: null, why: c.why || "", dropped };
  }
  function verdictTip(vm) {
    if (!vm) return "";
    if (vm.v === "pending") return "The atlas is still checking that this line assembles";
    if (vm.v === "unchecked") return "This line has not been checked. " + vm.why;
    if (vm.v === "unfinished")
      return (vm.names && vm.names.length ? `Fill ${vm.names.join(", ")} first` : "The line is unfinished") +
        ": Copy takes it as it is, to finish by hand";
    return vm.v === "refused" ? "The assembler refuses this line" : "This line does not assemble";
  }
  // The atlas's own composition of the open's target: the first state showing it that is not still being checked
  // (a verdict may hand a slot back as <B>). Only check.repaired makes a later line the atlas's own; otherwise it is the reader's pick.
  function baseStep(c, st, over) {
    const out = { base: c ? c.base : undefined, first: c ? c.first : undefined };
    if (out.base !== undefined || !st || st.changed) return out;
    const first = out.first, same = first === undefined || norm(st.line) === norm(first);
    if (st.check && st.check.repaired && st.check.verdict !== "pending") { out.base = st.line; return out; }
    if (checking(st) && !over) {
      if (first === undefined) out.first = st.line;
      else if (!same) out.base = first;
      return out;
    }
    out.base = same ? st.line : first;
    return out;
  }
  // A reply to an earlier open for the same text in another context or SM may still be in flight.
  function answersRequest(r, res) {
    return !!(r && res && typeof res === "object" && String(res.input == null ? "" : res.input) === r.text &&
              res.arch === r.arch && res.context === r.context);
  }
  // Another version may keep a field's name and change its meaning, so it is refused in words, never read as @1.
  const RESOLVE_FORMAT = "sass-isa/atlas-resolve@1";
  function formatRefusal(res) {
    const f = res && typeof res === "object" ? res.format : undefined;
    if (f === RESOLVE_FORMAT) return null;
    const name = typeof f === "string" && f.trim() ? f.trim().replace(/^sass-isa\//, "").slice(0, 60) : "";
    return name ? `this SASS ISA Viewer answers ${name}; this CUDA Explorer reads ${/^atlas-resolve@/.test(name) ? "@1" : "atlas-resolve@1"}`
      : "this SASS ISA Viewer's answer names no format; this CUDA Explorer reads atlas-resolve@1";
  }
  function readAnswer(j) {
    if (!j || typeof j !== "object" || j.ok !== true)
      return { ok: false, code: j && typeof j.code === "string" ? j.code : null, error: (j && str(j.error, 400)) || "refused" };
    const bad = formatRefusal(j);
    return bad ? { ok: false, code: "format", error: bad } : j;
  }
  const icHex = (v) => {
    const h = typeof v === "string" ? v.trim().replace(/^0x/i, "") : "";
    return /^[0-9a-f]{1,32}$/i.test(h) ? h.toLowerCase().padStart(32, "0") : null;
  };
  const OLDER_BRIDGE = "this SASS ISA Viewer's atlas does not say which open it answers (an older build): " +
    "the pane will not guess, and the viewer link opens this line in a new tab";
  // true, null (an earlier open's) or refusal words. A bridge that echoes ids decides by id; otherwise the text, SM,
  // context and a provable encoding must match: two rows can print one text with different encodings.
  function answerFor(r, m) {
    if (!r || !m) return null;
    const res = m.resolve && typeof m.resolve === "object" ? m.resolve : null;
    if (m.id !== undefined) {
      if (m.id !== r.id) return null;
      if (!res) return "the atlas sent no answer for this line";
      return formatRefusal(res) || (answersRequest(r, res) ? true
        : `the atlas answered “${String(res.input == null ? "" : res.input).slice(0, 120)}”, not this line`);
    }
    if (!answersRequest(r, res)) return null;
    const bad = formatRefusal(res);
    if (bad) return bad;
    if (res.ic != null) {
      if (!r.ic) return null;                              // it read a word this line does not have
      const said = icHex(typeof res.ic === "string" ? res.ic : "");
      if (said === null) return OLDER_BRIDGE;              // a word it cannot show: not proof
      return said === icHex(r.ic) ? true : null;           // this row's word, or another's
    }
    if (r.ic) return OLDER_BRIDGE;
    return res.form_from === "bytes" || (res.target && res.target.form_from === "bytes") ? null : true;
  }
  // No ready in time: a GET of the page tells an older viewer from none. A cross-origin page answers opaque (a proxy's
  // 502 looks like a page): down null, and apiVerdict decides.
  function probeVerdict(r) {
    if (!r) return { down: true, words: "did not answer" };
    if (r.type === "opaque" || r.status === 0) return { down: null };
    if (r.ok) return { down: false };
    // A viewer that says it is busy (a 429, or a 503 that says when to come again, such as the door's "busy with other
    // visitors", studio/cloud _frontdoor_preview.py _visitor_isa_busy) is there: the pane keeps waiting and offers Try
    // again, since not every such answer comes again by itself.
    if (r.status === 429 || (r.status === 503 && r.headers && typeof r.headers.get === "function" &&
                             r.headers.get("Retry-After"))) return { down: false, busy: true };
    return { down: true, words: (r.status >= 500 ? "did not answer" : "did not serve its atlas page") +
                                ` (HTTP ${r.status})` };
  }
  // What the atlas page as served says of itself, for a page the pane can read: "bridge" (it names atlas_embed.js, so it
  // is still loading), "old" (it mounts the atlas with no bridge, as older viewers did: the one way the
  // pane calls a viewer old) or "other" (not the atlas page at all, such as a sign-in page).
  const pageVerdict = (text) => typeof text !== "string" ? "other"
    : /atlas_embed|atlas-embed@/.test(text) ? "bridge" : /mountAtlas/.test(text) ? "old" : "other";
  // The viewer answers /api/atlas_index to any origin; a proxy's error page does not.
  function apiVerdict(r) {
    if (!r) return { down: true, words: "did not answer" };
    return r.status >= 500 ? { down: true, words: `did not answer (HTTP ${r.status})` } : { down: false };
  }
  // A row built from a __sass__ block is another open than the same row read as the compiler's.
  const requestKey = (r) => r ? [r.context, r.arch, r.ic || "", r.origin && r.origin.kind,
    r.origin && (r.origin.kind === "row" ? r.origin.fn + "@" + r.origin.addr + (r.origin.block_line ? "#" + r.origin.block_line : "")
      : r.origin.key + ":" + r.origin.line),
    norm(r.text)].join("|") : "";

  const PURE = { TIERS, tierOf, formLabel, norm, originLabel, acceptMessage,
                 cleanState, checking, baseStep, placeholderNames, verdictModel, verdictTip,
                 alternativesOf, differsText, barModel, requestKey, answersRequest, answerFor,
                 readAnswer, RESOLVE_FORMAT, probeVerdict, apiVerdict, pageVerdict, CHECK_WAIT_MS, RESET_WAIT_MS };
  if (typeof document === "undefined" || typeof window === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = PURE;
    return;
  }

  const $ = (id) => document.getElementById(id);
  const esc = (s) => (window.Panes && Panes.esc ? Panes.esc(s)
    : String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])));
  const READY_MS = 5000;          // an embed that has not said `ready` by then is still loading, and the pane says so
  const PROBE_MS = 4000;          // then a GET of the page says, within this, whether the viewer is down or old
  const STATE_MS = 6000;          // `resolved` but no `state` by then: the page did not show the target
  const GONE_GRACE_MS = 400;      // an edited line a following pane did not re-read by then says so (the source follows at 250 ms)
  const LINT_MS = 400;            // the check runs this long after the last change
  const RETRY_GAP_MS = 3000;      // an open retries a viewer that did not answer at most this often
  const pane = $("atlasPane");
  if (!pane || !window.Panes || !window.KSettings || !window.IsaLinks) {
    window.AtlasPane = Object.assign({ available: () => false, open: () => false,
      resolve: () => Promise.resolve(null) }, PURE);
    return;
  }

  function currentBase() {
    return Panes.sassIsaBase ? Panes.sassIsaBase() : "";
  }
  // A visitor's preview (docs/VISITOR_PREVIEW.md) has the Atlas only where the door relays a visitor's reads of the ISA
  // viewer and marks the page so (data-kg-preview-isa, studio/cloud frontdoor.py Door._visitor_isa). Elsewhere the pane
  // says an account shows it (KPreview.atlasHtml). The Atlas embeds the viewer's whole page and its schema for the arch,
  // tens of MB, and the preview's default layout shows the pane, so a visitor's page asks the viewer nothing, neither
  // the pane's every-instruction page nor an inline hover's reading or its prewarm, until the visitor first opens an
  // instruction in it (open: a click on an opcode, Alt+I, the palette). Until then the pane says how to.
  const inPreview = () => !!(Panes.preview && Panes.preview());
  const visitorIsa = document.documentElement.getAttribute("data-kg-preview-isa") === "1";
  const available = () => !!currentBase() && (!inPreview() || visitorIsa);
  let visitorOpened = false;
  const viewerHeld = () => inPreview() && !visitorOpened;
  // The Atlas has a dark and a light look (its theme: the studio theme's tone) and a palette for each studio theme
  // beyond dark and light (atlas.css .atlas[data-palette]); an older viewer reads the tone and ignores the palette.
  const themeName = () => (KSettings.effectiveTone ? KSettings.effectiveTone() : "dark");
  const themeMsg = () => ({ theme: themeName(), palette: KSettings.effectiveTheme ? KSettings.effectiveTheme() : "dark" });

  // Keyed by (api, arch, context, ic, text). A refusal is cached (a fact about the text), a network error or busy
  // viewer is not; a 404 means the viewer predates the route and every later call answers null.
  const RCACHE = new Map(), RMAX = 600;
  const gone = new Set();
  function resolve(arch, text, context, ic) {
    if (viewerHeld()) return Promise.resolve(null);
    const api = IsaLinks.apiUrl(currentBase(), "atlas_resolve", location.href);
    const sm = IsaLinks.normalizeArch(arch);
    text = String(text == null ? "" : text).trim();
    context = context === "inline" ? "inline" : "listing";
    if (!api || gone.has(api) || !sm || !text || text.length > 512 || /[\r\n]/.test(text))
      return Promise.resolve(null);
    const hex = ic ? IsaLinks.normalizeIcHex(ic) : null;
    const key = [api, sm, context, hex || "", text].join("\u0001");
    if (RCACHE.has(key)) {
      const p = RCACHE.get(key); RCACHE.delete(key); RCACHE.set(key, p);    // LRU touch
      return p;
    }
    const qs = new URLSearchParams({ arch: sm, text, context });
    if (hex) qs.set("ic", hex);
    const p = fetch(api + "?" + qs.toString(), { signal: AbortSignal.timeout(15000) })
      .then(async r => {
        if (r.status === 404) { gone.add(api); RCACHE.delete(key); paintAll(); return null; }
        if (!r.ok) { RCACHE.delete(key); return null; }          // busy (503) or broken: ask again later
        const answer = await r.json();
        if (answer.target?.defaults_error_kind === "unchecked") RCACHE.delete(key);
        return readAnswer(answer);
      })
      .catch(() => { RCACHE.delete(key); return null; });
    RCACHE.set(key, p);
    while (RCACHE.size > RMAX) RCACHE.delete(RCACHE.keys().next().value);
    return p;
  }
  function peek(arch, text, context, ic) {
    const api = IsaLinks.apiUrl(currentBase(), "atlas_resolve", location.href);
    const sm = IsaLinks.normalizeArch(arch);
    const hex = ic ? IsaLinks.normalizeIcHex(ic) : null;
    return api && sm ? RCACHE.get([api, sm, context === "inline" ? "inline" : "listing",
                                   hex || "", String(text || "").trim()].join("\u0001")) || null : null;
  }
  const resolveGone = () => { const api = IsaLinks.apiUrl(currentBase(), "atlas_resolve", location.href); return !api || gone.has(api); };

  // Fresh workspaces put the Atlas beside Execution; a saved layout keeps its chosen lane.
  Panes.registerPane("atlas", { title: "ISA Atlas", el: pane, weight: 1, order: 1.5,
    zone: "bottom", defaultVisible: false, minWidth: 420, settings: "sass" });
  const SETUP_NOTE = "Needs setup: set the SASS ISA Viewer base URL in " +
    "Settings › SASS pane, or open CUDA Explorer through the gateway";
  const paintSetupNote = () => {
    if (Panes.setPillNote) Panes.setPillNote("atlas", available() || inPreview() ? "" : SETUP_NOTE);
  };
  paintSetupNote();
  document.addEventListener("kscope:isa-base", paintSetupNote);
  const ctx = $("atlCtx"), ctl = $("atlCtl"), body = $("atlBody"), bar = $("atlBar");
  // Never redrawn under a pressed pointer: a state landing mid-click would take the button and the click away.
  let barHeld = false, barDirty = false;
  bar.addEventListener("pointerdown", () => { barHeld = true; });
  const barUp = () => {
    if (!barHeld) return;
    barHeld = false;
    if (barDirty) setTimeout(() => { barDirty = false; paintBar(); }, 0);
  };
  document.addEventListener("pointerup", barUp, true);
  document.addEventListener("pointercancel", barUp, true);
  // atlas-embed@1 sync: the frame says when an operand field is open and sets it before the host acts on the line.
  let frameSync = false, frameEditing = false, syncSeq = 0;
  // atlas-embed@1 acts: the frame draws the bar's buttons beside its own reset, and the bar under it stays away.
  let frameActs = false, sentActs = null;
  const syncWaits = new Map();
  const icon = (name, size) => (window.KIcons ? KIcons.svg(name, { size: size || 14 }) : "");
  // The actions first, beside the notice of unsaved changes they act on, then the pin and the two links. A link that
  // comes and goes with the instruction (lab needs built bytes) sits at the right end.
  ctl.innerHTML =
    `<span class="atl-actions"><button type="button" class="atl-btn" id="atlReset" data-act="reset" disabled>Reset</button>` +
    `<button type="button" class="atl-btn atl-primary" id="atlApply" data-act="apply" disabled>Apply</button>` +
    `<button type="button" class="atl-btn" id="atlUndo" data-act="undo" disabled hidden>Undo</button></span>` +
    `<button type="button" class="atl-pin" id="atlPin" data-not-setting aria-pressed="false" aria-label="Pin" title="Pin the atlas to this instruction.">${icon("pin", 14)}</button>` +
    `<a class="atl-link" id="atlLab" target="_blank" rel="noopener" aria-label="Open in the Encoding lab" title="Open in the Encoding lab." hidden>${icon("external", 12)}</a>` +
    `<a class="atl-link" id="atlViewer" target="_blank" rel="noopener" aria-label="Open in the SASS ISA Viewer" title="Open in the SASS ISA Viewer." hidden>${icon("external", 12)}</a>`;
  const followState = document.createElement('span');
  followState.className = 'atl-follow-state';
  followState.innerHTML = `<span class="atl-src" id="atlSrc" hidden></span><span class="atl-stale" id="atlStale" hidden>stale</span><span class="atl-paused" id="atlPaused" aria-live="polite"></span><button type="button" class="atl-btn atl-follow" id="atlFollow" title="Not following the selection (turned off in Settings). Click to follow it." hidden>Follow</button>`;
  pane.querySelector('h2').append(followState);
  const pinBtn = $("atlPin");
  // The dormant Atlas writer (an edit in the atlas written straight into its Source line) is off for everyone: an edit
  // waits for Apply to line. Its setting, atlas.autoApply, went on 2026-12-04; only a test turns the writer on
  // (AtlasPane._autoApply, tests/atlas_hidden_path.py).
  let autoApplyOn = false;
  // A pin holds this page's instruction; the saved preference controls selection following across reloads.
  let pinned = false;
  // When a click or a cursor move last asked for another instruction that the unsaved changes kept out (the notice
  // is red until an interaction that asks for none); 0 when none did.
  let blockedAt = 0;
  pinBtn.onclick = () => { pinned = !pinned; paintPin(); };
  $("atlFollow").onclick = () => {
    pinned = false;
    KSettings.set("atlas.follow", true);
    paintPin();
  };
  function paintPin() {
    pinBtn.setAttribute("aria-pressed", String(pinned));
    pinBtn.title = pinned
      ? "Pinned: the atlas stays on this instruction. Click to unpin."
      : "Pin the atlas to this instruction.";
    pinBtn.dataset.tip = "help";
    const paused = $("atlPaused");
    const draft = unsaved();
    if (!draft) blockedAt = 0;
    const blocked = draft && blockedAt > 0;
    paused.classList.toggle("atl-blocked", blocked);
    pane.classList.toggle("atl-unsaved", draft);
    pane.classList.toggle("atl-switch-blocked", blocked);
    paused.title = resetWaiting(cur) ? "Reset is waiting for the Atlas to show the line" : "The Atlas keeps this instruction until the changes are applied or reset";
    const followOff = KSettings.get("atlas.follow") === false;
    // The red words always take these two lines, so the notice stays narrow and hugs them; redrawn only when they
    // change, since the notice is read aloud (aria-live).
    const words = blocked ? "cannot change instruction due to unsaved changes"
      : draft ? "unsaved changes" : resetWaiting(cur) ? "resetting" : pinned ? "pinned" : "";
    if (paused.textContent !== words || paused.childElementCount !== (blocked ? 2 : 0)) {
      if (blocked) paused.innerHTML = "<span>cannot change instruction</span> <span>due to unsaved changes</span>";
      else paused.textContent = words;
    }
    fitHead();
    if (!draft && !resetWaiting(cur)) paused.title = pinned ? "Pinned to this instruction" : "";
    // With following off the Follow button alone says so, and it waits out a draft or a reset rather than show disabled.
    $("atlFollow").hidden = !followOff || draft || resetWaiting(cur);
    pinBtn.disabled = draft || !cur;

  }
  KSettings.on("atlas.follow", paintPin);
  // While the notice of unsaved changes shows, the header row gives way to it by measure, not by fixed width steps,
  // since its words, the instruction and the chrome scale all change what fits. An edit only adds the notice and
  // trims what then no longer fits, in the clean header's own priority: the row number, then the title, then the two
  // links, then the instruction's words, then the grip and gear, until nothing overflows (atlaspane.css says what each
  // step does). The title and the links also have width steps of their own; past those they show only once they fit,
  // and the title goes before the links, so crossing either step never takes room from what already showed.
  // A wider pane brings them back.
  const head = pane.querySelector("h2");
  // The steps only ever go one way as the pane narrows, so a resize never trades one item for another.
  const FIT_STEPS = ["atl-fit-where", "atl-fit-title", "atl-fit-links", "atl-fit-words", "atl-fit-grip", "atl-fit-pin"];
  function fitHead() {
    fitPass();
    keepFocus();
  }
  // A control in the header that had the focus and is no longer drawn (a fit step, or a width step of the CSS, hid
  // it): the focus goes to the header, never to the page. The header takes it without joining the Tab order.
  let headFocus = null;
  // A control can hold the focus while it is drawn, visible and enabled; Reset and Apply hide (visibility) or turn
  // disabled under the focus once the changes are gone.
  const canFocus = (e) => !!(e && e.isConnected && e.getClientRects().length && !e.disabled &&
    getComputedStyle(e).visibility !== "hidden");
  // A dialog or menu a header control opened gives that control the focus back when it closes (settingsdialog.js,
  // the pane menu), so while one has the focus the control is kept as if it had it.
  const inPopup = (el) => !!(el && el.closest && el.closest("dialog[open], [role=dialog], [role=menu]"));
  function keepFocus() {
    const ae = document.activeElement;
    if (!headFocus || canFocus(headFocus) || !(ae === headFocus || ae === document.body || !ae)) return;
    headFocus = null;
    if (!head.hasAttribute("tabindex")) head.tabIndex = -1;
    head.focus({ preventScroll: true });
  }
  // Measured to the subpixel (scrollWidth rounds, and the window buttons stick to the edge, so an overflow of a
  // fraction of a pixel shows only as the controls moving): the row's items, margins and gaps against its width.
  function rowFits() {
    const hs = getComputedStyle(head), px = (v) => parseFloat(v) || 0;
    const items = [...head.children].filter(e => e.getClientRects().length && getComputedStyle(e).position !== "absolute");
    const used = items.reduce((t, e) => {
      const st = getComputedStyle(e);
      return t + e.getBoundingClientRect().width + px(st.marginLeft) + px(st.marginRight);
    }, px(hs.columnGap) * Math.max(0, items.length - 1));
    const room = head.getBoundingClientRect().width - px(hs.paddingLeft) - px(hs.paddingRight) -
      px(hs.borderLeftWidth) - px(hs.borderRightWidth);
    return used <= room + 0.01;
  }
  // a UI scale above 100 % grows the window buttons too
  const scaledUp = () => (Number(KSettings.get("ui.scale")) || 100) > 100;
  function fitPass() {
    pane.classList.remove(...FIT_STEPS, "atl-fit-small", "atl-fit-pad", "atl-fit-tiny");
    if (!pane.classList.contains("atl-unsaved")) {
      // A clean header gives way by its width steps (atlaspane.css), which were measured with two window buttons. A
      // maximised pane has a third, the full-page button (panes.js), so at a UI scale above 100 % in a narrow pane
      // the row can still overflow (with no viewer, even with the title gone) and the window buttons cover the gear
      // or Reset, Apply and the pin. There its controls and window buttons are drawn as at a UI scale of 100 %, as
      // the last step below draws them, and nothing else goes.
      if (scaledUp() && !rowFits()) pane.classList.add("atl-fit-tiny");
      return;
    }
    // The instruction's words hold at least the whole mnemonic (and its guard), or they hide (atlaspane.css).
    const text = ctx.querySelector(".atl-text");
    if (text) {
      const words = text.textContent.trim().split(/\s+/);
      const op = words[0] && words[0].startsWith("@") ? words.slice(0, 2).join(" ") : words[0] || "";
      text.style.setProperty("--atl-floor", Math.min(text.textContent.length, op.length + 1) + "ch");
    }
    const paused = $("atlPaused");
    const holds = () => rowFits() && (pane.classList.contains("atl-fit-words") || ctx.scrollWidth <= ctx.clientWidth);
    // Taller than the row (two lines at a chrome scale above about 150 %): no other step makes it lower.
    const a = paused.getBoundingClientRect(), b = head.getBoundingClientRect();
    if (a.height && (a.top < b.top - 0.5 || a.bottom > b.bottom + 0.5)) pane.classList.add("atl-fit-small");
    // A step never hides a control whose dialog or menu is open (closing it gives that control the focus back), and
    // hides the control that has the keyboard focus only once no other step makes room.
    const ae = document.activeElement, drawn = (e) => e && e.getClientRects().length;
    const focused = [ae && ae !== head && head.contains(ae) ? ae : null].filter(drawn);
    // the pane's layout menu opens under its grip, and a key opens it with the focus already inside it, a task before
    // its toggle sets aria-expanded (panes.js): an open menu counts its grip at once
    const openers = [headFocus && head.contains(headFocus) && inPopup(ae) ? headFocus : null,
      head.querySelector('[aria-expanded="true"]'),
      head.querySelector(".pane-menu[open]") && head.querySelector(".pane-grip")].filter(drawn);
    const hides = (step, list) => {
      if (!list.length) return false;
      pane.classList.add(step);
      const gone = list.some(e => !drawn(e));
      pane.classList.remove(step);
      return gone;
    };
    const skipped = [];
    for (const step of FIT_STEPS) {
      if (holds()) break;
      if (hides(step, openers)) continue;
      if (hides(step, focused)) skipped.push(step);
      else pane.classList.add(step);
    }
    // Last, only where the notice, Reset, Apply and the window buttons could not otherwise share the row at all.
    if (!holds()) pane.classList.add("atl-fit-small");
    // Then Reset and Apply give up the room at their sides, at their own text size.
    if (!holds()) pane.classList.add("atl-fit-pad");
    // Past that, only a UI scale above 100 % (it grows the window buttons too) in a narrow window: the notice, Reset,
    // Apply and the window buttons are drawn as at a UI scale of 100 % (atlaspane.css), before a focused control goes.
    if (!holds() && scaledUp()) pane.classList.add("atl-fit-tiny");
    // Nothing else made room: the focused control goes too (keepFocus moves the focus to the header).
    for (const step of skipped) {
      if (holds()) break;
      pane.classList.add(step);
    }
  }
  // Only the header's own size is observed, which no fit step changes, so a pass never resizes what it observes. The
  // settings that change text metrics grow its items while it keeps its width, and so does a web font that loads
  // late: those refit on the next frame, once their styles apply.
  if (typeof ResizeObserver === "function") new ResizeObserver(() => fitHead()).observe(head);
  let fitFrame = 0;
  const fitSoon = () => { if (!fitFrame) fitFrame = requestAnimationFrame(() => { fitFrame = 0; fitHead(); }); };
  // The fit spares the focused control, so it refits whenever the focus enters, moves within or leaves the header.
  head.addEventListener("focusin", (e) => { headFocus = e.target === head ? null : e.target; fitSoon(); });
  head.addEventListener("focusout", (e) => {
    // the reader moved the focus away (a control still drawn); one hidden under the focus is keepFocus's to catch,
    // and one that opened the dialog or menu now holding the focus stays kept until the focus lands elsewhere
    if (!head.contains(e.relatedTarget) && canFocus(e.target) && !inPopup(e.relatedTarget))
      headFocus = null;
    fitSoon();
  });
  document.addEventListener("focusin", (e) => {
    if (headFocus && !head.contains(e.target) && !inPopup(e.target)) { headFocus = null; fitSoon(); }
  });
  // a menu in the header opens or closes after the focus has moved (details' toggle comes a task later): refit then
  head.addEventListener("toggle", fitSoon, true);
  ["ui.scale", "ui.chromeScale", "ui.fontSize", "ui.codeFontSize", "ui.fontFamily", "ui.lineHeight", "ui.density",
   "ui.sizePreset"].forEach(id => KSettings.on(id, fitSoon));
  if (document.fonts) {
    document.fonts.ready.then(fitSoon);
    document.fonts.addEventListener("loadingdone", fitSoon);
  }
  // An open operand field or picks not yet applied or reset keep the instruction.
  const unsaved = () => !!(frameEditing || (cur && cur.hold && cur.moved));
  // Only the unsaved changes count: a pinned or unfollowing pane would keep its instruction anyway, and a pane that is
  // not on screen (hidden, another pane maximised, its dock collapsed) says nothing the reader could see.
  let blockedKey = null;
  function refuseSwitch(req, follow) {
    if (!unsaved() || pinned || KSettings.get("atlas.follow") === false || !onScreen() || !body.offsetHeight) return;
    const r = requestOf(req);
    if (!r || (cur && r.key === cur.req.key)) return;
    // The cursor follow 250 ms after a click refused by the click itself is that same interaction, not a new one,
    // so an interaction in between (a click into the Atlas) still turns the notice back. A key pressed since is a new
    // one: its follow refuses afresh.
    if (follow && blockedAt && r.key === blockedKey && performance.now() - blockedAt < BLOCK_SETTLE_MS &&
        keyAt < blockedAt) return;
    blockedAt = performance.now(); blockedKey = r.key;
    paintPin();
  }
  // An interaction's own refusal lands within this (the cursor follow waits 250 ms), so a red notice turns back
  // only once an interaction has passed it with no refusal: nothing flickers under repeated refused clicks.
  const BLOCK_SETTLE_MS = 400;
  function interacted() {
    if (!blockedAt) return;
    const at = performance.now();
    setTimeout(() => { if (blockedAt && blockedAt < at) { blockedAt = 0; paintPin(); } }, BLOCK_SETTLE_MS);
  }
  let keyAt = 0;            // the last key pressed in this page (refuseSwitch)
  document.addEventListener("pointerup", interacted, true);
  document.addEventListener("keydown", (e) => { keyAt = performance.now(); interacted(e); }, true);
  window.addEventListener("blur", interacted);    // focus going into the Atlas frame

  // cur.moved: the reader moved off the atlas's first reading (Reset takes it back); cur.hold pauses following
  // until Apply, Copy or Replace uses the picks.
  let cur = null;          // {req, resolved, own, state, base, moved, hold, lint, msg, err, reopened}
  let frame = null, frameOrigin = null, frameState = "none";   // none | loading | slow | ready | old | down
  let downWords = "";      // down: how the viewer failed ("did not answer (HTTP 502)")
  let slowBusy = false;    // slow (no ready by READY_MS): the viewer said it is busy with other visitors
  let frameStartedAt = 0;  // when the frame was made, for the clock of "still loading"
  const frameWaiting = () => frameState === "loading" || frameState === "slow";
  let readyTimer = null, openPending = false;
  // With nothing opened the frame shows the atlas's instruction page for the kernel's SM, loaded only while the pane is on screen.
  let browseKey = null;
  let browseSubject = null;  // the kernel the page was last sent for
  let lastRetry = 0;       // when an open or Try again last reloaded a frame that did not answer
  // null until the first answer; an older bridge's (false) states follow the answer the pane took.
  let frameEcho = null;
  // Set by the first state tagged with its reset (batch 7), forgotten at every ready.
  let frameResetEcho = false;
  let frameResetIds = false;
  // While a reset's answer is out (bounded by RESET_WAIT_MS) the pane stays paused.
  const resetWaiting = (c) => !!(c && c.resetWait);
  let resetTimer = null;
  function endResetWait(mine) {
    if (resetTimer) { clearTimeout(resetTimer); resetTimer = null; }
    if (mine) mine.resetWait = false;
  }
  function watchReset(mine) {
    endResetWait(null);
    const id = mine.resetId;
    resetTimer = setTimeout(() => {
      resetTimer = null;
      if (cur !== mine || mine.resetId !== id || !mine.resetWait) return;
      mine.resetWait = false; mine.resetLate = true;
      if (!mine.moved) mine.hold = false;
      paint();
    }, RESET_WAIT_MS);
  }
  const ID_TAG = Math.random().toString(36).slice(2, 8);
  let idSeq = 0;
  const newId = () => "ks-" + ID_TAG + "-" + (++idSeq);
  const inLayout = () => {
    const p = Panes.paneList ? Panes.paneList().find(x => x.id === "atlas") : null;
    return !!(p && p.visible);
  };
  const paneVisible = () => {
    const p = Panes.paneList ? Panes.paneList().find(x => x.id === "atlas") : null;
    return !!(p && p.visible) || pane.classList.contains("pane-focused");
  };

  const browseArch = () => {
    const a = window.AppLive && AppLive.arch ? AppLive.arch() : null;
    return a ? IsaLinks.normalizeArch(a) : null;
  };
  const onScreen = () => {
    const lay = Panes.layout ? Panes.layout() : null;
    return paneVisible() && !(lay && lay.focused && lay.focused !== "atlas");
  };
  const cudaOnly = (arch) => window.Boundary?.cudaOnlyReason?.(arch);
  const browsing = () => !cur && available() && !viewerHeld() && onScreen() && !!browseArch() && !cudaOnly(browseArch());
  function postBrowse() {
    if (!browsing() || !frame || frameState !== "ready") return;
    const key = frame.dataset.src + "\u0001" + browseArch();
    if (browseKey === key) return;
    browseKey = key;
    post({ type: "route", route: "#arch:" + browseArch() });
  }

  function frameSrc(base) {
    return IsaLinks.atlasHref(base, "", { embed: true, host: location.origin,
                                          theme: themeName(), from: location.href });
  }
  function ensureFrame() {
    const want = frameSrc(currentBase());
    if (!want) { dropFrame(); return false; }
    if (frame && frame.dataset.src === want) return true;
    dropFrame();
    frame = document.createElement("iframe");
    frame.className = "atl-frame";
    // its name for a screen reader; a title would open a tip over the atlas page wherever the pointer enters it
    frame.setAttribute("aria-label", "ISA Atlas (the SASS ISA Viewer's atlas page)");
    // Chromium lets a framed page write the clipboard only when allowed; Firefox does not gate it, and warns on the
    // name, so it is named only where the browser lists it as a policy feature
    if (document.featurePolicy?.features().includes("clipboard-write")) frame.setAttribute("allow", "clipboard-write");
    frame.dataset.src = want;
    frameOrigin = new URL(want).origin;
    frameState = "loading"; slowBusy = false; frameStartedAt = performance.now();
    const mine = frame;
    // No ready by READY_MS: the pane says the atlas is still loading and keeps waiting, and a GET of the page says
    // whether the viewer is down or too old for the bridge (a failed load still fires load, so only a GET can). A late
    // ready still wins.
    const settle = (v) => {
      if (frame !== mine || !frameWaiting()) return;
      if (v.down) { frameState = "down"; downWords = v.words || ""; }
      else if (v.old) frameState = "old";
      else { frameState = "slow"; slowBusy = !!v.busy; }
      paint();
    };
    frame.addEventListener("error", () => settle(probeVerdict(null)));
    frame.src = want;
    body.appendChild(frame);
    readyTimer = setTimeout(() => {
      readyTimer = null;
      if (frame !== mine || frameState !== "loading") return;
      settle({});
      const api = IsaLinks.apiUrl(currentBase(), "atlas_index", location.href);
      // a read of this origin's viewer that the door holds in its line past PROBE_MS (it waits up to 20 s for a turn)
      // is a viewer that is there and busy, never one that is down: "late". Another origin's that does not answer in
      // time, like no connection at all, is null: down.
      const ours = frameOrigin === location.origin;
      const ask = (url, mode) => fetch(url, { mode, cache: "no-store", signal: AbortSignal.timeout(PROBE_MS) })
        .then(r => r, (e) => (ours && e && e.name === "TimeoutError" ? "late" : null));
      ask(want, "no-cors").then(async r => {
        if (r === "late") { settle({ busy: true }); return; }
        const v = probeVerdict(r);
        // a page of this origin can be read for its bridge; another origin's answer is opaque
        if (v.down === false && !v.busy && r.type === "basic") {
          const text = await r.text().catch((e) => (e && e.name === "TimeoutError" ? "late" : null));
          if (text === "late") { settle({ busy: true }); return; }      // its body came past PROBE_MS
          const says = pageVerdict(text);
          settle(says === "bridge" ? v : says === "old" ? { old: true }
            : { down: true, words: "did not serve its atlas page" });
          return;
        }
        if (v.down !== null || !api) { settle(v.down === null ? {} : v); return; }
        ask(api, "cors").then(a => settle(a === "late" ? { busy: true } : apiVerdict(a)));
      });
    }, READY_MS);
    return true;
  }
  function retryFrame() {
    lastRetry = Date.now();
    dropFrame();
    if (cur && ensureFrame()) postOpen();
    paint();
  }
  function viewerRoot() {
    const u = IsaLinks.atlasHref(currentBase(), "", { from: location.href });
    return u ? u.replace(/atlas\.html$/, "") : currentBase();
  }
  function dropFrame() {
    if (readyTimer) { clearTimeout(readyTimer); readyTimer = null; }
    unwatchState();
    if (frame) frame.remove();
    frame = null; frameOrigin = null; frameState = "none"; openPending = false; frameEcho = null; browseKey = null;
    frameResetEcho = false; frameResetIds = false; frameSync = false; frameEditing = false;
    frameActs = false; sentActs = null;
    if (cur) readAfresh(cur);
  }
  // A new frame reads the open afresh: nothing of the old frame's page stands, so nothing writes the old pick.
  function readAfresh(c) {
    endResetWait(c); endCheckWait(c);
    if (lintTimer) { clearTimeout(lintTimer); lintTimer = null; }
    lintAsk.cancel();
    Object.assign(c, { state: null, resolved: null, own: null, base: undefined, first: undefined, shown: false,
                       moved: false, hold: false, holdKey: null, resetFrom: null, resetId: null, resetLate: false,
                       lint: null, lintKey: null, msg: null, err: null, reopened: false });
    c.req.id = newId();
    askOwn(c);
  }
  // resolved without a state: the page did not show the target. Ask once more, then say so.
  let stateTimer = null;
  function unwatchState() { if (stateTimer) { clearTimeout(stateTimer); stateTimer = null; } }
  function watchState(mine) {
    unwatchState();
    stateTimer = setTimeout(() => {
      stateTimer = null;
      if (cur !== mine || mine.state || !mine.resolved || frameState !== "ready") return;
      if (!mine.reopened) { mine.reopened = true; postOpen(); return; }
      mine.err = "the page did not show this line; the viewer link opens it in a new tab";
      paint();
    }, STATE_MS);
  }
  // A pending verdict holds Apply and the lint for at most CHECK_WAIT_MS, then the bar says so and the lint decides.
  let checkTimer = null;
  function endCheckWait(mine) {
    if (checkTimer) { clearTimeout(checkTimer); checkTimer = null; }
    if (mine) mine.checkWait = null;
  }
  function watchCheck(mine) {
    const st = mine.state;
    if (!checking(st)) { endCheckWait(mine); return; }
    const key = st.check.verdict + "\u0001" + norm(st.line);
    if (mine.checkWait && mine.checkWait.key === key) return;     // the same check: its clock runs on
    endCheckWait(mine);
    const w = mine.checkWait = { key, over: false };
    checkTimer = setTimeout(() => {
      checkTimer = null;
      if (cur !== mine || mine.checkWait !== w) return;
      w.over = true;
      if (mine.base === undefined) takeBase(mine, true);    // the same move: an Apply's or a Copy's resume stands
      scheduleLint();
      paint();
    }, CHECK_WAIT_MS);
  }
  // Only a new move pauses following: a state bringing the same move again leaves a resume alone.
  function takeBase(mine, over) {
    const st = mine.state;
    if (st.reset !== null) frameResetEcho = true;
    if (mine.resetId != null && st.reset === mine.resetId) {
      mine.resetId = null; mine.resetFrom = null; mine.base = undefined; mine.first = undefined;
      endResetWait(mine); mine.resetLate = false;
    } else if (!frameResetEcho && !frameResetIds && mine.resetFrom != null && !st.changed &&
               st.changed + "\u0001" + norm(st.line) !== mine.resetFrom) {
      mine.resetFrom = null; mine.base = undefined; mine.first = undefined;     // the reset's own state, by its look
    }
    const b = baseStep(mine, st, over);
    if (b.base !== mine.base || b.first !== mine.first)
      mine.baseLossy = !!(st.filled.length || st.dropped.length);
    mine.base = b.base; mine.first = b.first;
    mine.moved = st.changed || (mine.base !== undefined && norm(st.line) !== norm(mine.base));
    const key = st.changed + "\u0001" + norm(st.line);
    const waiting = resetWaiting(mine);
    if (!mine.moved) { if (!waiting) mine.hold = false; }
    else if (key !== mine.holdKey) mine.hold = true;
    mine.holdKey = key;
  }
  // Resolves once the line is no longer being checked, another line is, or after ms.
  function checkSettled(mine, ms, want) {
    const t0 = Date.now();
    return new Promise((res) => {
      const tick = () => {
        const m = cur === mine ? barModel(cur) : null;
        if (!m || !m.pending || norm(m.now) !== want || Date.now() - t0 >= ms) { res(); return; }
        setTimeout(tick, 100);
      };
      tick();
    });
  }
  // Sets a field the reader was typing in the frame before acting. {late: true} when no answer came by SYNC_WAIT_MS:
  // the pane's line may predate the typing, and nothing acts on it.
  function syncFrame() {
    if (!frameSync || !frameEditing || frameState !== "ready") return Promise.resolve({ open: false });
    const id = "sync" + (++syncSeq);
    return new Promise((res) => {
      const t = setTimeout(() => { syncWaits.delete(id); res({ open: false, late: true }); }, SYNC_WAIT_MS);
      syncWaits.set(id, (m) => { clearTimeout(t); frameEditing = m.open === true; res({ open: m.open === true }); });
      if (!post({ type: "sync", id })) { clearTimeout(t); syncWaits.delete(id); res({ open: false, late: true }); }
    });
  }
  function post(msg) {
    if (!frame || !frame.contentWindow || !frameOrigin) return false;
    try { frame.contentWindow.postMessage(Object.assign({ v: 1 }, msg), frameOrigin); return true; }
    catch (e) { return false; }
  }
  function postOpen() {
    if (!cur) return;
    if (frameState !== "ready") { openPending = true; return; }
    openPending = false;
    const r = cur.req;
    // Send the waiting or known action state before the frame draws this line.
    if (frameActs) postActs(frameActsModel(barModel(cur)));
    post({ type: "open", id: r.id, arch: r.arch, text: r.text, source: r.origin?.expect ?? r.text, context: r.context,
           ...(r.ic ? { ic: r.ic } : {}), ...themeMsg(),
           regs: KSettings.get("atlas.regs") || "binders", origin: publicOrigin(r.origin), ...(r.inline ? {inline:r.inline} : {}) });
  }
  // Coordinates only, never page state.
  function publicOrigin(o) {
    if (!o) return null;
    return o.kind === "row" ? { kind: "row", fn: o.fn || null, base_sha256: o.base_sha256 || null, addr: o.addr }
      : { kind: "line", file: o.file || null, line: o.line };
  }
  // The page's policy (serve/csp.py) frames only this serve and the viewer it advertises, so a viewer set at another
  // origin is refused before it can answer; the browser names the refused origin, and the pane says why. Only
  // frame-src counts: a connect-src refusal names the URL a fetch asked for before any redirect, so a permitted
  // viewer's (or another pane's) fetch redirected to a sign-in origin would read as this viewer refused.
  document.addEventListener("securitypolicyviolation", (e) => {
    if (!frame || !frameWaiting() || e.effectiveDirective !== "frame-src") return;
    let origin = null;
    try { origin = new URL(e.blockedURI).origin; } catch (err) { return; }
    if (origin !== frameOrigin) return;
    frameState = "down";
    downWords = "is blocked by this page's security policy, which admits only this serve and the viewer it " +
      "advertises (KSCOPE_ISA_VIEWER_URL where the serve starts)";
    paint();
  });
  window.addEventListener("message", (e) => {
    if (!acceptMessage(e, frame && frame.contentWindow, frameOrigin)) return;
    const m = e.data;
    if (m.type === "ui-key") {
      // The UI scale keys inside the frame (Alt = − 0, ⌃ on macOS) step the page's UI scale (uisize.js), as outside it.
      const dir = m.dir === 1 || m.dir === -1 || m.dir === 0 ? m.dir : null;
      if (dir !== null && KSettings.get("ui.zoomKeys") !== "browser") stepScale(dir);
      return;
    }
    if (m.type === "editing") {
      frameEditing = m.on === true;
      interacted();                      // the reader opened or closed a field in the frame
      paint();
      return;
    }
    // A click or a key inside the frame (feature "input"): the parent page hears neither.
    if (m.type === "input") { interacted(); return; }
    if (m.type === "act") {
      // Only a button the frame was given; a press that raced its disabling is refused like the bar's own.
      const known = frameActs && cur && sentActs && sentActs.acts.some(a => a.act === m.act);
      if (!known) return;
      if (m.open === true) { note(OPEN_WORDS, "bad"); return; }
      if (m.act === "copy") { copiedInFrame(cur, typeof m.text === "string" ? m.text.slice(0, 4000) : "", m.ok === true); return; }
      if (m.act === "apply") {
        if (applying) return;                // one Apply at a time, as from the bar
        applying = true;
        barAct("apply").finally(() => { applying = false; });
      } else if (m.act === "reopen" || m.act === "line" || m.act === "reset" || m.act === "undo") barAct(m.act);
      return;
    }
    if (m.type === "synced") {
      const done = syncWaits.get(m.id);
      if (done) { syncWaits.delete(m.id); done(m); }
      return;
    }
    if (m.type === "prefs") {
      if (typeof m.allPaths === "boolean" && m.allPaths !== allPaths()) KSettings.set("atlas.allPaths", m.allPaths);
      return;
    }
    if (m.type === "ready") {
      if (readyTimer) { clearTimeout(readyTimer); readyTimer = null; }
      frameState = "ready";                // a late ready still wins over the fallback
      // Every ready is a (re)loaded document, maybe another viewer: its reset features are learnt anew.
      frameResetEcho = false;
      frameResetIds = Array.isArray(m.features) && m.features.indexOf("reset-id") >= 0;
      frameSync = Array.isArray(m.features) && m.features.indexOf("sync") >= 0;
      frameActs = Array.isArray(m.features) && m.features.indexOf("acts") >= 0;
      sentActs = null;                     // a (re)loaded document has none of them yet
      frameEditing = false;
      post({ type: "theme", ...themeMsg() });
      postUi();
      postPrefs();
      browseKey = null;                    // a (re)loaded document is on the viewer's own page
      // A reloaded document has none of the old page: its line and verdict go until it answers.
      if (cur && (cur.state || cur.resolved)) readAfresh(cur);
      if (cur) postOpen();
      else postBrowse();
      paint();
    } else if (m.type === "resolved") {
      if (m.id !== undefined) frameEcho = true;
      const ok = cur ? answerFor(cur.req, m) : null;
      if (ok === null) return;                                // an earlier open's answer
      if (m.id === undefined) frameEcho = false;
      cur.state = null; cur.shown = false;
      cur.moved = false; cur.hold = false; cur.holdKey = null; cur.resetFrom = null; cur.resetId = null;
      endResetWait(cur); cur.resetLate = false;
      endCheckWait(cur);
      if (ok !== true) {                                      // this open's, but not one to read: say why
        cur.resolved = null; cur.err = ok; unwatchState(); paint(); return;
      }
      cur.resolved = m.resolve; cur.err = null;
      watchState(cur);
      paint();
    } else if (m.type === "state" || m.type === "edit") {
      if (!cur || !cur.resolved) return;   // nothing is open, or an earlier request's report
      if (m.id !== undefined ? m.id !== cur.req.id : frameEcho !== false) return;
      let writable = false;
      if (m.type === "edit") {
        const o = cur.req.origin, model = o?.kind === "line" && window.SrcView && SrcView.modelOf(o.key);
        writable = m.id === cur.req.id && typeof m.source === "string" && !!model &&
            m.source === o.expect && o.line >= 1 && o.line <= model.getLineCount() &&
            model.getLineContent(o.line) === m.source;
      }
      unwatchState();
      if (!cur.state?.check?.pending && m.check?.pending) cur.checkStartedAt = performance.now();
      cur.state = cleanState(m);
      // Another SM's line is not for this row.
      if (cur.state.arch && cur.state.arch !== cur.req.arch) cur.state.line = null;
      // The first unchanged state after resolved is the atlas's own composition (baseStep); a changed one before it is the
      // reader's page elsewhere, which Reset brings back.
      if (!cur.shown && !cur.state.changed) {
        cur.shown = true;
        if (cur.carry) { const route = cur.carry; cur.carry = null; post({ type: "route", route }); }
      }
      watchCheck(cur);
      takeBase(cur, false);
      if (cur.state.regs && cur.state.regs !== KSettings.get("atlas.regs")) KSettings.set("atlas.regs", cur.state.regs);
      scheduleLint();
      if (writable) applyAtlasEdit(m.delta, m.composition);
      paint();
    } else if (m.type === "error") {
      if (!cur) return;
      const words = str(m.error, 400) || "the atlas could not open this line";
      if (m.id !== undefined) {
        if (m.id !== cur.req.id) return;                       // an earlier open's
        cur.err = words;
      } else {
        // An older bridge's error names no open, so it is not pinned on this line.
        if (frameEcho === true) return;
        frameEcho = false;
        cur.err = "the atlas could not open a line, and this older viewer does not say which: " + words;
      }
      paint();
    }
  });
  KSettings.on("ui.theme", () => post({ type: "theme", ...themeMsg() }));
  const uiScale = () => { const v = Number(KSettings.get("ui.scale")) / 100; return v > 0 ? v : 1; };
  const postUi = () => { if (frameState === "ready") post({ type: "ui", scale: uiScale(), keys: KSettings.get("ui.zoomKeys") === "browser" ? "browser" : "kscope" }); };
  KSettings.on("ui.scale", postUi);
  KSettings.on("ui.zoomKeys", postUi);
  // The atlas's own settings KernelScope keeps for it (atlas-embed@1 prefs); a flip in the frame comes back as prefs.
  const allPaths = () => KSettings.get("atlas.allPaths") === true;
  const postPrefs = () => {
    if (frameState !== "ready") return;
    post({ type: "prefs", allPaths: allPaths(), tooltips: KSettings.get("ui.tooltips"),
           tipFadeS: KSettings.get("ui.tipFadeS"), tipOpenMs: KSettings.get("ui.tipOpenMs"),
           tipWarmMs: KSettings.get("ui.tipWarmMs"), tipSlowPxS: KSettings.get("ui.tipSlowPxS"),
           tipRestMs: KSettings.get("ui.tipRestMs") });
  };
  for (const id of ["atlas.allPaths", "ui.tooltips", "ui.tipFadeS", "ui.tipOpenMs", "ui.tipWarmMs", "ui.tipSlowPxS",
                    "ui.tipRestMs"]) KSettings.on(id, postPrefs);
  // KSize (uisize.js) owns the steps; without it a 5 % step within 50–200
  function stepScale(dir) {
    if (window.KSize && typeof KSize.step === "function") return KSize.step(dir, "key");
    const cur = Number(KSettings.get("ui.scale")) || 100;
    const v = dir === 0 ? 100 : Math.max(50, Math.min(200, (dir > 0 ? Math.floor : Math.ceil)(cur / 5 + dir) * 5));
    KSettings.set("ui.scale", v);
    return v;
  }
  document.addEventListener("kscope:isa-look", () => paint());   // a look that found nothing new: its "Looking" ends
  document.addEventListener("kscope:isa-base", () => {
    if (!cur) { dropFrame(); paint(); return; }
    if (!available()) { dropFrame(); paint(); return; }
    ensureFrame(); postOpen(); paint();
  });

  // Showing the pane re-lays the lane out and moves the SASS rows ~280 px, so a pointer click waits out the
  // double-click window before the layout changes: the second click still lands on its opcode. The frame loads at once.
  const DOUBLE_MS = 500, DOUBLE_PX = 5;
  let showTimer = null, showWatch = null, showRow = null, showLine = null;
  function cancelDeferredShow() {
    if (showTimer) clearTimeout(showTimer);
    showTimer = null;
    if (showWatch) showWatch();
    showWatch = null;
    showRow = null; showLine = null;
  }
  function showNow() {
    const row = showRow, line = showLine;
    cancelDeferredShow();
    if (inLayout()) return;                  // shown already: no layout change at all
    const back = holdSourceLine(line);
    Panes.setPaneVisible("atlas", true);
    if (row != null) keepRowInView(row);
    afterLayout(back);
  }
  function deferShow(at) {
    cancelDeferredShow();
    const move = (e) => {
      if (Math.abs(e.clientX - at.x) > DOUBLE_PX || Math.abs(e.clientY - at.y) > DOUBLE_PX) showNow();
    };
    const key = () => showNow();
    document.addEventListener("pointermove", move, true);
    document.addEventListener("keydown", key, true);
    showWatch = () => {
      document.removeEventListener("pointermove", move, true);
      document.removeEventListener("keydown", key, true);
    };
    showTimer = setTimeout(showNow, DOUBLE_MS);
  }

  // The request as the pane keeps it, with its key; null when it names no SM or no text.
  function requestOf(req) {
    if (!req || typeof req !== "object") return null;
    const arch = IsaLinks.normalizeArch(req.arch);
    const text = String(req.text == null ? "" : req.text).trim();
    if (!arch || !text) return null;
    const line = req.origin && req.origin.kind === "line";
    const r = { arch, text, context: req.context === "inline" ? "inline" : "listing",
                ic: req.ic ? IsaLinks.normalizeIcHex(req.ic) : null, origin: req.origin || null, inline: line ? req.inline || null : null };
    r.key = requestKey(r);
    return r;
  }
  // explicit: always retargets and shows. follow: only an open, unpinned, unpaused pane. inPlace: retargets where it
  // is with no layout, focus or pin change. at: a pointer click's place (deferShow).
  function open(req, how) {
    how = how || {};
    if (!req || typeof req !== "object") return false;
    const arch = IsaLinks.normalizeArch(req.arch);
    const text = String(req.text == null ? "" : req.text).trim();
    if (cudaOnly(arch)) {
      if (!how.follow) note(cudaOnly(arch), "bad");
      return false;
    }
    // A source line the open names stays in view when the pane re-lays the source out.
    const line = req.origin && req.origin.kind === "line" ? req.origin : null;
    if (how.follow) {
      if (!following()) { refuseSwitch(req, true); return false; }
    } else if (!how.inPlace) {
      if (!Panes.setPaneVisible) return false;
      if (inLayout()) cancelDeferredShow();
      else if (how.at && typeof how.at.x === "number" && typeof how.at.y === "number") {
        deferShow(how.at); showLine = line;
      } else { showLine = line; showNow(); }
    }
    if (!available()) { cur = null; dropFrame(); paint(); return false; }
    if (!arch || !text) { note(!arch ? "This kernel names no SM, so the atlas cannot pick one." : "Nothing to open.", "bad"); return false; }
    visitorOpened = true;
    if (!how.follow && window.InlineAtlas?.cancelFollow) InlineAtlas.cancelFollow();
    const r = requestOf(req);
    // At most once per RETRY_GAP_MS: a burst of clicks must not reload the frame each time.
    const retry = frameState === "down" && !how.follow && Date.now() - lastRetry >= RETRY_GAP_MS;
    // The same line with its span, ; or comment edited is read afresh: the open holds the text Apply to line may overwrite.
    const sameText = !(r.origin && r.origin.kind === "line") || !cur || !cur.req.origin ||
      r.origin.expect === cur.req.origin.expect;
    if (cur && cur.req.key === r.key && sameText && !how.force) {
      if (!how.follow) { if (retry) retryFrame(); if (!how.inPlace) reveal(line); }
      return true;
    }
    r.id = newId();
    endCheckWait(cur);
    cur = { startedAt: performance.now(), req: r, resolved: null, own: null, state: null, base: undefined, first: undefined, shown: false,
            checkWait: null, moved: false, hold: false, holdKey: null, resetFrom: null, resetId: null,
            resetWait: false, resetLate: false,
            lint: null, lintKey: null, msg: null, err: null, reopened: false, lineGone: false,
            carry: typeof how.carry === "string" && how.carry ? how.carry : null };
    unwatchState();
    if (retry) { lastRetry = Date.now(); dropFrame(); }
    ensureFrame();
    postOpen();
    askOwn(cur);
    paint();
    if (!how.follow && !how.inPlace) reveal(line);
    if (r.origin && r.origin.kind === "row" && !how.inPlace) {
      if (showTimer) showRow = r.origin.i;    // after the deferred show's layout
      else keepRowInView(r.origin.i);
    }
    return true;
  }
  // Docking can shrink the listing: keep the row on screen (Panes.scrollIntoBand); two frames for the layout to land.
  function keepRowInView(i) {
    if (i == null || !Panes.scrollIntoBand) return;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const el = rowEl(i);
      if (el && el.isConnected) Panes.scrollIntoBand($("sassPane"), [el]);
    }));
  }
  // An answer from a viewer the pane no longer names is dropped.
  function askOwn(mine, ic = mine.req.ic) {
    const tok = mine.ownAsk = {};
    const r = mine.req;
    resolve(r.arch, r.text, r.context, ic).then(res => ownReading(mine, res, tok));
  }
  function ownReading(mine, res, tok) {
    if (cur !== mine || mine.ownAsk !== tok || !res) return;
    if (res.ok === true) mine.own = res;
    else if (res.code === "format" && !mine.resolved) mine.err = res.error;
    else return;
    paint();
  }
  function reveal(line) {
    const lay = Panes.layout ? Panes.layout() : null;
    if (lay && lay.focused && lay.focused !== "atlas" && Panes.focusPane) {
      // a phone shows one pane at a time, so the atlas takes the screen, as app_nav.js revealPane does
      if (document.body.classList.contains("ks-mobile")) { Panes.focusPane("atlas"); return; }
      const back = holdSourceLine(line);
      Panes.focusPane(null);
      afterLayout(back);
    }
  }
  function holdSourceLine(origin) {
    if (!origin || !Number.isInteger(origin.line) || origin.line < 1 || !window.SrcView || !SrcView.holdLine) return null;
    if (origin.key && SrcView.currentKey && SrcView.currentKey() !== origin.key) return null;
    return SrcView.holdLine(origin.line);
  }
  function afterLayout(fn) {
    if (fn) requestAnimationFrame(() => requestAnimationFrame(fn));
  }
  function following() {
    return paneVisible() && !pinned && KSettings.get("atlas.follow") !== false &&
      !(cur && cur.hold) && !frameEditing;
  }
  // Selection follows in place; an explicit reveal also brings the pane on screen. Pins and drafts keep their content.
  function clickOpen(req, how) {
    const show = !!(how && how.reveal);
    if (show && !onScreen() && window.AppLive && AppLive.revealPane) {
      const back = holdSourceLine(req && req.origin);
      AppLive.revealPane("atlas", true);
      afterLayout(back);
      if (req && req.origin && req.origin.kind === "row") keepRowInView(req.origin.i);
    }
    if ((cur && (pinned || KSettings.get("atlas.follow") === false || cur.hold)) || frameEditing) {
      refuseSwitch(req);
      if (show) paint();
      return false;
    }
    if (show) return open(req, {inPlace: true});
    const lay = Panes.layout ? Panes.layout() : null;
    if (lay && lay.focused && lay.focused !== "atlas") return inLayout() ? open(req, { inPlace: true }) : false;
    return inLayout() ? open(req, {inPlace: true}) : open(req, how && how.at ? { at: how.at } : undefined);
  }

  const fnName = () => ($("func") ? $("func").value : null) || null;
  const artifactName = () => {
    const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    return a && a.file ? String(a.file).replace(/\.json$/, "") : null;
  };
  function rowRequest(i, rowEl) {
    const insns = typeof sassInsns !== "undefined" ? sassInsns : null;   // app.js
    const ins = insns && i != null ? insns[i] : null;
    const text = ins && ins.sass != null ? String(ins.sass) : null;
    if (!text || (ins && ins.label != null)) return null;
    const arch = ins.arch || (window.AppLive && AppLive.arch ? AppLive.arch() : null);
    const fn = fnName();
    const ed = window.SassEditor && SassEditor.current ? SassEditor.current() : null;
    const cell = rowEl ? rowEl.querySelector(".g-addr") : null;
    return {
      arch, text, context: "listing", ic: ins.ic || null,
      origin: { kind: "row", artifact: artifactName(), fn, addr: ins.addr >>> 0, i,
                block_line: window.InlineAtlas && InlineAtlas.blockLineOf ? InlineAtlas.blockLineOf(ins) : null,
                ordinal: cell && cell.dataset.ordinal ? +cell.dataset.ordinal : null,
                address: cell ? cell.dataset.address : null,
                numbers: !!KSettings.get("sass.instructionNumbers"),
                base_sha256: ed && ed.function === fn ? ed.base_sha256 : null },
    };
  }
  const rowEl = (i) => document.querySelector(`#sass .row[data-i="${i}"]`);
  function pinnedRow() {
    return typeof pinnedRowIndex === "function" ? pinnedRowIndex() : null;    // app.js
  }
  function openFromOpcode(el, how) {
    const at = how && how.at ? { at: how.at } : undefined;
    const go = how && how.click ? (q) => clickOpen(q, how) : (q) => open(q, at);
    const row = el && el.closest ? el.closest(".row[data-i]") : null;
    const req = row ? rowRequest(+row.dataset.i, row) : null;
    if (req) return go(req);
    const r = el && el.closest ? el.closest(".row") : null;
    const code = r && r.querySelector(".code");
    const text = code ? code.textContent.replace(/Δ/g, "").trim() : "";
    return text ? go({ arch: window.AppLive && AppLive.arch ? AppLive.arch() : null, text,
                       context: "listing", origin: { kind: "row", artifact: artifactName(), fn: fnName(), addr: null } }) : false;
  }
  function openPinnedRow() {
    const i = pinnedRow();
    if (i == null || !available()) return false;
    const req = rowRequest(i, rowEl(i));
    return req ? open(req) : false;
  }
  function openCursorLine() {
    return window.InlineAtlas && InlineAtlas.openAtCursor ? InlineAtlas.openAtCursor() : false;
  }
  function why(kind) {
    if (!available()) return "no SASS ISA Viewer for this page (Settings › SASS pane › SASS ISA Viewer base URL)";
    if (kind === "row") return pinnedRow() == null ? "select a SASS row first (click its number)" : "";
    if (kind === "line") return window.InlineAtlas && InlineAtlas.cursorLine && InlineAtlas.cursorLine()
      ? "" : "put the source cursor on a line inside a __sass__ block";
    return "";
  }
  document.addEventListener("kscope:panes-applied", () => { if (!cur) paint(); });
  document.addEventListener("kscope:subject", (e) => {
    const d = e && e.detail;
    if (d && d.phase === "prepare") return;
    if (!cur) {
      const k = artifactName();
      if (k !== browseSubject) { browseSubject = k; browseKey = null; }
      paint(); return;
    }
    const o = cur && cur.req.origin;
    const gone = o && (o.kind === "row" ? (o.fn !== fnName() || o.artifact !== artifactName())
      : o.kind === "line" && window.SrcView && SrcView.currentKey && o.key && o.key !== SrcView.currentKey());
    if (gone) { cur.stale = true; paint(); }
  });

  // POST /api/sass_lint 400 ms after the atlas last changed the row. Advice, never sufficient: the editor's Apply
  // oracle-gates the whole function. A state changing neither line nor writability keeps the lint as it stands.
  // The latest lint wins: a newer one, or a cancel, aborts the one in flight (Panes.latest).
  let lintTimer = null;
  const lintAsk = Panes.latest();
  function scheduleLint() {
    const m = barModel(cur);
    const key = cur && !cur.stale && m.kind === "row" && m.mode === "changed" ? norm(m.now) + "\u0001" + m.notReady : null;
    if (key !== null && cur.lintKey === key) return;
    if (lintTimer) clearTimeout(lintTimer);
    lintTimer = null;
    if (!cur) return;
    cur.lintKey = key;
    cur.lint = null; lintAsk.cancel();   // no earlier line's verdict left on this one; one in flight lands nowhere
    // The atlas already says it does not assemble, or is still checking: no lint.
    if (key === null || m.notReady) return;
    lintTimer = setTimeout(runLint, LINT_MS);
  }
  async function runLint() {
    lintTimer = null;
    const mine = cur, m = barModel(cur), ask = lintAsk.begin();
    if (!mine || m.mode !== "changed" || !Panes.httpPost) { if (mine) mine.lintKey = null; return; }
    // The kernel the row came from, never the one on screen now.
    const name = (mine.req.origin && mine.req.origin.artifact) || null;
    const caps = name && Panes.fetchPatches ? await Panes.fetchPatches(name) : null;
    if (!ask.live() || cur !== mine || mine.stale) return;
    if (!caps || caps.sass_lint_available !== true) {
      mine.lint = { off: (caps && caps.sass_lint_unavailable_why) || "needs a live serve" };
      mine.lintKey = null;
      paint(); return;
    }
    mine.lint = { busy: true, text: m.now, startedAt: performance.now() }; paint();
    const t = await Panes.httpPost("api/sass_lint", { name, function: mine.req.origin.fn,
      lines: [{ n: 1, text: m.now }], lock_wait: 0 }, { signal: ask.signal });
    if (!ask.live() || cur !== mine || mine.stale) return;
    if (t.status === 409) { lintTimer = setTimeout(runLint, 1000); return; }
    const out = t.json, r = out && out.ok === true && Array.isArray(out.results) ? out.results[0] : null;
    mine.lint = !r ? { off: (out && out.error) || "HTTP " + (t.status || "?") }
      : { text: m.now, ok: r.ok === true, canonical: str(r.canonical, 400), error: str(r.error, 400) };
    if (!r) mine.lintKey = null;
    paint();
  }

  function note(text, kind) {
    if (cur) cur.msg = { text, kind: kind || "", startedAt: performance.now() };
    paint();
  }
  // A row from a __sass__ block opens its source line: Apply to line there survives the next build, Apply to row does not.
  // The line must still hold the row's instruction, or a pick would be written over another.
  const mnemonicOf = (text) => {
    const h = /^[A-Za-z_][A-Za-z0-9_]*/.exec(String(text || "").trim().replace(/^@!?\S+\s+/, ""));
    return h ? h[0].toUpperCase() : "";
  };
  function openBlockLine(line) {
    if (!cur) return;
    const f = window.InlineAtlas && InlineAtlas.blockFile ? InlineAtlas.blockFile() : { shown: true, label: null };
    if (!f.shown) {
      note(`Line ${line} is in ${f.label ? f.label + ", " : ""}the file this build patched, not the one on screen: ` +
           "open it in the Source pane, then press this again.", "bad");
      return;
    }
    const op = mnemonicOf(cur.req.text);
    const carry = cur.moved && cur.state && cur.state.route ? cur.state.route : null;
    if (window.SrcView && SrcView.revealLine) SrcView.revealLine(line);
    if (window.InlineAtlas && InlineAtlas.openLine && InlineAtlas.openLine(line, { carry, force: true, mnemonic: op })) return;
    note(`Line ${line} no longer holds this row's ${op || "instruction"} (the source changed since the build): ` +
         "Alt+I on its line opens it here, and Apply to line edits it there.", "bad");
  }
  function reopenLine() {
    const o = cur && cur.req.origin;
    if (!o || o.kind !== "line" || !window.InlineAtlas || !InlineAtlas.openLine) return;
    if (o.key != null && window.SrcView && SrcView.currentKey && SrcView.currentKey() !== o.key) {
      note("That line's file is not on screen: open it in the Source pane, then Reopen.", "bad");
      return;
    }
    if (InlineAtlas.openLine(o.line, { force: true })) return;
    note(`Line ${o.line} holds no __sass__ instruction now: put the source cursor on one and press Alt+I.`, "bad");
  }
  // A following pane re-reads an edited line when the edit is under the cursor and says it changed only if that did
  // not happen; a pinned or paused pane says so at once.
  let goneTimer = null, ownEdit = false;
  function sourceChanged() {
    if (goneTimer) { clearTimeout(goneTimer); goneTimer = null; }
    if (ownEdit) return false;
    if (syncAutoHistory()) return false;                     // Apply to line re-reads its line itself
    const mine = cur, o = mine && mine.req.origin;
    if (!o || o.kind !== "line" || !window.InlineAtlas || !InlineAtlas.lineHolds) return false;
    const mark = () => {
      goneTimer = null;
      if (cur !== mine) return;
      const gone = !InlineAtlas.lineHolds(o);
      if (gone !== !!mine.lineGone) { mine.lineGone = gone; paint(); }
    };
    if (InlineAtlas.lineHolds(o) || !following()) { mark(); return false; }
    goneTimer = setTimeout(mark, GONE_GRACE_MS);
    const at = InlineAtlas.cursorLine ? InlineAtlas.cursorLine() : null;
    return !!at && at.line === o.line;
  }
  async function applyRow() {
    const m = barModel(cur);
    if (!cur || m.kind !== "row" || m.mode !== "changed") return;
    if (!window.SassEditor || !SassEditor.editRow) { note("The SASS editor is not on this page.", "bad"); return; }
    // A pick made while the editor opens (seconds, cold) is another move and stays paused.
    const o = cur.req.origin, mine = cur, key0 = cur.holdKey;
    if (!o.artifact || o.artifact !== artifactName()) {
      note("This row belongs to another kernel; reopen it from the listing.", "bad"); return;
    }
    note("Opening the SASS editor…", "busy");
    let r;
    try {
      r = await SassEditor.editRow({ artifact: o.artifact, fn: o.fn, addr: o.addr, text: m.now, expect: mine.req.text,
                                     base_sha256: o.base_sha256 || null, from: "ISA Atlas" });
    } catch (e) { r = { ok: false, reason: String(e && e.message || e) }; }
    if (cur !== mine) return;
    if (!r || !r.ok) { note((r && r.reason) || "The row could not be changed.", "bad"); return; }
    mine.applied = norm(m.now);
    const auto = SassEditor.autoApply ? SassEditor.autoApply() : null;
    note(`In the SASS editor's draft at ${originLabel(o)}: ` +
         (auto && auto.on ? `auto-apply builds it in ${auto.secs} s` : "the editor's Apply builds it") +
         "; Ctrl/⌘+Z in the editor takes it back.", "ok");
    if (!resetWaiting(mine) && mine.holdKey === key0) mine.hold = false;
    paint();
  }
  const autoHistories = new WeakMap();
  function autoApplyExact(mine) {
    const base = mine && (mine.base ?? mine.first), o = mine?.req.origin;
    const entry = o?.kind === "line" && InlineAtlas.lineInstr(o.expect);
    return typeof base === "string" && !mine.baseLossy && !!entry &&
      base === o.expect.slice(entry.start, entry.end);
  }
  // The setting survives declined lines and carried drafts. Actions describe the
  // current composition separately, and wait for its original reading when needed.
  function autoApplyActing(m) {
    if (m.kind !== "line" || !autoApplyOn) return false;
    if (typeof (cur.base ?? cur.first) !== "string") return null;
    return autoApplyExact(cur) && ((!cur.autoDeclined && cur.autoChecking) || m.mode !== "changed");
  }
  function autoTarget() {
    const o = cur && cur.req.origin;
    const model = o && o.kind === "line" && window.SrcView && SrcView.modelOf(o.key);
    if (!model || o.line < 1 || o.line > model.getLineCount()) return null;
    let lines = autoHistories.get(model);
    if (!lines) { lines = new Map(); autoHistories.set(model, lines); }
    let history = lines.get(o.line);
    if (!history) { history = {steps:[], index:0}; lines.set(o.line, history); }
    return {o, model, history};
  }
  function canAutoUndo() {
    const t = autoTarget(), step = t && t.history.steps[t.history.index - 1];
    return !!(step && t.model.getAlternativeVersionId() === step.after &&
      t.model.getLineContent(t.o.line) === step.newLine && t.model.canUndo());
  }
  // Called only for the frame's explicit edit event, never a state or setting.
  async function applyAtlasEdit(delta, composition) {
    if (!autoApplyOn || !cur || cur.stale || cur.lineGone) return;
    if (!autoApplyExact(cur)) return;
    const m = barModel(cur), t = autoTarget();
    const mine = cur, id = mine.req.id, state = mine.state, attempt = {};
    mine.autoAttempt = attempt;
    mine.autoChecking = false;
    if (!composition || composition.text !== m.now || !t || m.mode !== "changed" || !cur.state || cur.state.ready === false || checking(cur.state) || !m.composable || resetWaiting(cur)) return;
    const entry = InlineAtlas.lineInstr(t.o.expect);
    const splice = entry && window.InlineCopy?.spliceDelta(entry.text, mine.resolved, delta);
    mine.autoDeclined = false;
    if (!splice) { mine.autoDeclined = true; return; }
    mine.autoChecking = true;
    const res = await resolve(mine.req.arch, splice.line, mine.req.context, null);
    if (cur !== mine || mine.autoAttempt !== attempt || mine.req.id !== id) return;
    mine.autoChecking = false;
    if (mine.state?.line === mine.req.text && state.line !== mine.req.text) { paint(); return; }
    if (!autoApplyOn || mine.stale || mine.lineGone || resetWaiting(mine)) { paint(); return; }
    if (!res?.ok || !InlineCopy.deltaMatches(splice.line, res, splice.expected)) {
      mine.autoDeclined = true;
      paint(); return;
    }
    // Use the actual reading of the spliced text for the acknowledgement too.
    const text = splice.line.trim();
    composition = {...composition, display:composition.text, text, r:res,
      host:{context:mine.req.context, guard:res.written.guard || '',
        written:res.written.operands, slots:res.target.slots}};
    const before = t.model.getAlternativeVersionId(), oldLine = t.o.expect;
    let r;
    ownEdit = true;
    try { r = InlineAtlas.replaceLine(t.o, splice.line); } finally { ownEdit = false; }
    if (!r || !r.ok) { note(r && r.reason || "The line could not be applied.", "bad"); return; }
    t.history.steps.splice(t.history.index);
    t.history.steps.push({before, after:t.model.getAlternativeVersionId(), oldLine, newLine:r.line});
    t.history.index++;
    acceptSourceLine(text, r.line, true, composition);
    paint();
  }
  function syncAutoHistory() {
    const t = autoTarget();
    if (!t || !t.history.steps.length) return false;
    const v = t.model.getAlternativeVersionId(), line = t.model.getLineContent(t.o.line);
    // An ordinary Source edit can sit between two Atlas edits. Both ends of each
    // edit identify its undo boundary, including a later edit's starting version.
    let index = t.history.steps.findIndex(s => s.before === v && s.oldLine === line);
    if (index < 0) {
      const after = t.history.steps.findIndex(s => s.after === v && s.newLine === line);
      if (after >= 0) index = after + 1;
    }
    if (index < 0) { paintHeaderActions(); return false; }
    t.history.index = index;
    if (t.o.expect === line) { paintHeaderActions(); return true; }
    const entry = InlineAtlas.lineInstr(line);
    if (!entry) return false;
    t.o.expect = line; cur.req.text = entry.text; cur.req.ic = null;
    cur.req.inline = InlineAtlas.contextOf(t.o);
    cur.req.id = newId(); cur.req.key = requestKey(cur.req);
    cur.state = null; cur.resolved = null; cur.own = null;
    // History identifies this exact Source line, so Undo does not make its base unknown.
    cur.base = entry.text; cur.first = entry.text; cur.baseLossy = false;
    cur.hold = false; cur.moved = false; cur.lineGone = false;
    postOpen(); askOwn(cur, null); paint();
    return true;
  }
  async function undoAuto() {
    if (!canAutoUndo()) return;
    const t = autoTarget();
    await t.model.undo();
    syncAutoHistory(); paint();
  }
  function replaceLine() {
    const m = barModel(cur);
    if (!cur || m.kind !== "line" || m.mode !== "changed") return;
    if (!window.InlineAtlas || !InlineAtlas.replaceLine) { note("The source editor is not on this page.", "bad"); return; }
    let r;
    ownEdit = true;
    try { r = InlineAtlas.replaceLine(cur.req.origin, m.now); } finally { ownEdit = false; }
    if (!r || !r.ok) { note((r && r.reason) || "The line could not be applied.", "bad"); return; }
    acceptSourceLine(m.now, r.line);
    note(`Applied to ${originLabel(cur.req.origin)}. Ctrl/⌘+Z undoes it; the build checks it.`, "ok");
  }
  function acceptSourceLine(text, line, inPlace = false, composition = null) {
    // The frame's reset and picker must use the line just written to Source.
    const mine = cur, previous = { id: cur.req.id, source: cur.req.origin.expect };
    Object.assign(cur.req, { text, ic: null, id: newId() });
    cur.req.origin.expect = line;
    cur.req.inline = InlineAtlas.contextOf(cur.req.origin);
    cur.req.key = requestKey(cur.req);
    endResetWait(cur);
    if (inPlace) {
      cur.base = text; cur.first = text; cur.hold = false; cur.holdKey = null;
      cur.baseLossy = false;
      cur.moved = false; cur.lineGone = false; cur.own = null;
      cur.lint = null; cur.lintKey = null; cur.err = null; cur.msg = null;
      cur.resolved = composition.r;
      cur.state = { ...cur.state, changed: false };
      post({ type: "accept", id: cur.req.id, previous, source: line, text, inline: cur.req.inline, composition });
      askOwn(mine, null);
      return;
    }
    Object.assign(cur, { hold: false, holdKey: null, resetFrom: null, resetId: null, resetLate: false, moved: false, base: undefined, first: undefined, shown: false,
                         resolved: null, own: null, state: null,
                         lint: null, lintKey: null, err: null, msg: null, reopened: false, lineGone: false, carry: null });
    unwatchState();
    endCheckWait(cur);
    postOpen();
    askOwn(mine, null);                  // the replaced text: no bytes stand for it
  }
  async function copyNow() {
    const mine = cur;
    if (!mine) return;
    const m = barModel(mine), key0 = mine.holdKey;
    const text = m.now || m.was;
    const ok = await KChrome.copyText(text);
    if (!resetWaiting(mine) && mine.holdKey === key0) mine.hold = false;
    if (cur !== mine) { paint(); return; }
    note(ok ? "Copied: " + text : "The clipboard is unavailable here; select the line and copy it.", ok ? "ok" : "bad");
  }
  // The frame wrote the clipboard (the press's activation is there); resume following as copyNow does.
  function copiedInFrame(mine, text, ok) {
    if (!resetWaiting(mine)) mine.hold = false;
    note(ok && text ? "Copied: " + text : "The clipboard is unavailable here; select the line and copy it.", ok && text ? "ok" : "bad");
  }
  // Reset: the atlas's own composition is learnt afresh (baseStep), not on the click, since a pick's state may still
  // be on its way. A tagging viewer's first state naming this reset is its answer; otherwise the first state showing
  // the target that is not the picked one.
  function resetPicks() {
    if (!cur || !(cur.moved || cur.resetLate) || frameEditing || resetWaiting(cur)) return;
    cur.resetId = newId();
    post({ type: "reset", id: cur.resetId });
    // Paused until the answer, also after Apply or Copy resumed: a click meanwhile would drop the answer.
    if (frameResetIds) { cur.hold = true; cur.resetWait = true; cur.resetLate = false; watchReset(cur); }
    cur.resetFrom = cur.state ? cur.state.changed + "\u0001" + norm(cur.state.line) : null;
    cur.msg = null;
    paint();
  }

  function reading() { return cur ? (cur.resolved || cur.own) : null; }
  function paint() {
    paintHeader();
    paintBody();
    paintBar();
    paintPin();
  }
  function paintAll() { paint(); if (window.InlineAtlas && InlineAtlas.refresh) InlineAtlas.refresh(); }
  function tierChip(res) {
    const t = res && tierOf(res.confidence);
    if (!t) return "";
    const tip = (differsText(res, 3) || t.tip);
    return `<span class="atl-tier atl-t-${t.cls}" title="${esc(t.label + ": " + tip)}" data-tip="info">${esc(t.label)}</span>`;
  }
  let headerHeld = false, headerDirty = false;
  ctl.addEventListener("pointerdown", () => { headerHeld = true; });
  const headerUp = () => {
    if (!headerHeld) return;
    headerHeld = false;
    if (headerDirty) setTimeout(() => { headerDirty = false; paintHeaderActions(); }, 0);
  };
  document.addEventListener("pointerup", headerUp, true);
  document.addEventListener("pointercancel", headerUp, true);
  function paintHeaderActions() {
    if (headerHeld) { headerDirty = true; return; }
    const m = barModel(cur), st = cur && cur.state;
    const reset = $("atlReset"), apply = $("atlApply"), undo = $("atlUndo");
    const acting = autoApplyActing(m);
    const exactAuto = acting === true, awaitingBase = acting === null;
    // Before any instruction is open there is nothing to reset or apply, so both keep their room unseen (atlaspane.css
    // keeps a hidden action's box) rather than show greyed
    reset.hidden = exactAuto || awaitingBase || !cur;
    apply.hidden = exactAuto || awaitingBase || !cur;
    undo.hidden = !exactAuto;
    undo.disabled = !canAutoUndo() || frameEditing;
    undo.title = "Undo the last Atlas edit in Source";
    undo.setAttribute("aria-label", "Undo the last Atlas edit in Source");
    reset.disabled = !st || !(cur.moved || cur.resetLate) || frameEditing || !!cur.resetWait;
    const vm = verdictModel(m, st, !!(cur && cur.checkWait && cur.checkWait.over));
    const checked = m.pending && !m.late ? {...m, notReady: false, apply: {...m.apply, on: !m.resetting}} : m;
    const why = m.apply && cur ? applyWhyNot(checked, cannotWords(m), vm, false) : "Select an instruction first";
    // The faces say Reset and Apply; the target ("to row" or "to line") is in the name and the tooltip.
    const label = m.apply ? m.apply.label : "Apply to line", resetLabel = m.kind === "row" ? "Reset to row" : "Reset to line";
    apply.setAttribute("aria-label", label);
    reset.setAttribute("aria-label", resetLabel);
    apply.disabled = frameEditing || !m.apply || !!why;
    apply.title = frameEditing ? "Finish the open field first" : why || (m.pending ? "The Atlas is still checking: Apply waits for its verdict" : label + ": write this instruction");
    reset.title = frameEditing ? "Finish the open field first" : resetLabel + ": restore the selected instruction";
  }
  ctl.addEventListener("click", async (e) => {
    const b = e.target.closest("button[data-act]");
    if (!b || b.disabled || applying) return;
    const act = b.dataset.act;
    if (act === "apply") applying = true;
    try { await barAct(act); } finally { if (act === "apply") applying = false; }
    // Reset and Apply hide once the changes are gone: the refit's keepFocus gives their focus to the header
    fitSoon();
  });
  // A viewer this page found on its own computer: the pane names the address it is connected to, with Change.
  function paintSource() {
    const src = $("atlSrc"), found = window.PanesSass?.isaSource?.().source === "found";
    src.hidden = !found;
    const html = found ? `SASS ISA Viewer <code>${esc(currentBase())}</code> ` +
      `<button type="button" class="atl-btn atl-src-change" data-act="settings">Change</button>` : "";
    if (src.dataset.html !== html) { src.innerHTML = html; src.dataset.html = html; }
  }
  function paintHeader() {
    pinBtn.hidden = false;
    paintSource();
    $("atlStale").hidden = !cur || !cur.stale;
    $("atlStale").title = cur?.req.origin?.kind === "line"
      ? "The source moved on: this line belongs to another file or kernel"
      : "The listing moved on: this row belongs to the previous kernel or function";
    paintHeaderActions();
    if (!cur) {
      const arch = browsing() ? browseArch() : null;
      ctx.innerHTML = arch ? `<span class="atl-where">every ${esc(arch)} instruction</span>` +
        `<span class="atl-muted atl-browse-hint" title="${esc(BROWSE_TIP)}" data-tip="help">· click an opcode</span>` : "";
      const href = arch ? IsaLinks.viewerHref(currentBase(), "#arch:" + arch, { from: location.href }) : null;
      $("atlViewer").hidden = !href;
      if (href) { $("atlViewer").href = href; $("atlViewer").title = "Open the SASS ISA Viewer."; }
      $("atlLab").hidden = true;
      return;
    }
    const r = cur.req, res = reading();
    pane.querySelector(".pane-title").title = originLabel(r.origin) + ": " + r.text;
    ctx.innerHTML = `<span class="atl-where">${esc(originLabel(r.origin))}</span>` +
      `<code class="atl-text" title="${esc(r.text)}">${esc(r.text)}</code>` + tierChip(res);
    const base = currentBase();
    const v = $("atlViewer");
    const route = (cur.state && cur.state.route) || (res && res.route) || "#arch:" + r.arch;
    const href = base ? IsaLinks.viewerHref(base, route, { from: location.href }) : null;
    v.hidden = !href;
    if (href) { v.href = href; v.title = "Open this instruction in the SASS ISA Viewer."; v.dataset.tip = "help"; }
    const lab = $("atlLab");
    const op = opcodeOf(r.text);
    const lh = r.ic && base ? IsaLinks.exactHref(base, r.arch, r.ic, { opcode: op }) : null;
    lab.hidden = !lh;
    if (lh) { lab.href = lh; lab.title = "Open in the Encoding lab: the exact encoding of this instruction (Ctrl/⌘-click the opcode)."; lab.dataset.tip = "help"; }
  }
  const opcodeOf = (text) => IsaLinks.normalizeOpcode(String(text || "")
    .replace(/^\s*(?:\{[^{}]*\}\s*)?(?:@!?\S+\s+)?/, "").split(/\s/)[0]);
  function kbd(k) { return `<kbd>${esc(k)}</kbd>`; }
  // This page looks for a viewer on its own computer (panes_sass.js lookForIsaViewer): it is on a loopback address
  // and no viewer is set (not even "off"), a gateway sibling or advertised.
  const localLook = () => !!window.IsaLinks && IsaLinks.loopbackPage(location)
    && ["", "found"].includes(window.PanesSass?.isaSource?.().source ?? "");
  const BROWSE_TIP = "Click a SASS opcode to inspect it. Alt+I opens the selected instruction.";
  function emptyHtml(kind) {
    if (kind === "cuda-only")
      return `<div class="atl-empty"><p>${esc(cudaOnly(browseArch()))}</p></div>`;
    if (kind === "noviewer" && inPreview() && window.KPreview)
      return `<div class="atl-empty"><p>${KPreview.atlasHtml()}</p></div>`;
    if (kind === "noviewer" && localLook() && window.PanesSass?.isLookingForIsa?.())
      // the address on its own line, so the words and their clock stay on one line at any width
      return `<div class="atl-empty"><p>${KElapsed.wait("<b>Looking for a SASS ISA Viewer…</b>", PanesSass.isaLookStartedAt())}` +
        `<br>at <code>${esc(IsaLinks.LOCAL_VIEWER)}</code></p></div>`;
    if (kind === "noviewer" && localLook())
      // the headline and the buttons on the face; how to start one is a fold, as the Execution pane's "how to connect a
      // GPU" is
      return `<div class="atl-empty"><p><b>No SASS ISA Viewer answers at <code>${esc(IsaLinks.LOCAL_VIEWER)}</code>.</b></p>` +
        `<p><button type="button" class="atl-btn" data-act="look">Look again</button> ` +
        `<button type="button" class="atl-btn" data-act="settings">Open settings</button></p>` +
        `<details class="atl-how"><summary>how to start one</summary><p>Start one there with ` +
        `<code>uv run local.py --viewer</code> in a CUDA Explorer checkout, then look again, or set its URL in ` +
        `Settings › SASS pane.</p></details></div>`;
    if (kind === "noviewer")
      return `<div class="atl-empty"><p><b>No SASS ISA Viewer connected.</b> Set its URL in Settings › SASS pane.</p>` +
        `<p><button type="button" class="atl-btn" data-act="settings">Open settings</button></p></div>`;
    if (kind === "down")
      return `<div class="atl-empty"><p><b>The SASS ISA Viewer at <code>${esc(viewerRoot())}</code> ${esc(downWords || "did not answer")}.</b></p>` +
        `` +
        `<p><button type="button" class="atl-btn" data-act="retry">Try again</button> ` +
        `<button type="button" class="atl-btn" data-act="settings">Open settings</button></p></div>`;
    if (kind === "slow")
      return `<div class="atl-empty"><p>${KElapsed.wait("<b>The ISA Atlas is still loading…</b>", frameStartedAt)}</p>` +
        `<p>${slowBusy ? "The SASS ISA Viewer is busy right now. If this lasts, press Try again in a moment. " : ""}` +
        `The pane keeps waiting and shows the instruction as soon as the atlas is ready.</p>` +
        `<p><button type="button" class="atl-btn" data-act="retry">Try again</button> ${viewerLinkHtml()}</p></div>`;
    if (kind === "old")
      return `<div class="atl-empty"><p><b>This SASS ISA Viewer has no embedded atlas yet</b> (an older build).</p>` +
        `<p>${viewerLinkHtml()}</p></div>`;
    return `<div class="atl-empty atl-start"><p><b>Explore an instruction in the ISA Atlas.</b></p>` +
      `<ul><li>Click a SASS opcode, or an instruction inside a <code>__sass__</code> block.</li>` +
      `<li>${kbd("Alt")}+${kbd("I")} on a selected SASS row, or with the source cursor on an inline SASS line.</li>` +
      // a visitor's hover reads nothing until a first open (viewerHeld), so it offers nothing to tell of yet
      (viewerHeld() ? "" : `<li>Hover an opcode inside a <code>__sass__</code> block: <i>Open in ISA Atlas</i>.</li>`) +
      `</ul>` +
      `<p class="atl-muted">${kbd(window.KChrome && KChrome.isMac ? "⌘" : "Ctrl")}+${kbd("K")} “ISA Atlas” finds both from the palette.</p></div>`;
  }
  // The open line in the viewer's own page, in a new tab, or "" when nothing is open.
  function viewerLinkHtml() {
    const r = cur && cur.req, res = reading(), base = currentBase();
    const op = r ? opcodeOf(r.text) : null;
    const lab = r && r.ic ? IsaLinks.exactHref(base, r.arch, r.ic, { opcode: op }) : null;
    const at = r ? IsaLinks.atlasHref(base, (res && res.route) || ("#arch:" + r.arch + (op ? "/" + op : "")), { from: location.href }) : null;
    const href = lab || at;
    return href ? `<a class="atl-btn" href="${esc(href)}" target="_blank" rel="noopener">Open in viewer ${icon("external", 12)}</a>` : "";
  }
  let emptyEl = null;
  function paintBody() {
    const browse = browsing();
    if (browse) { if (!frame) ensureFrame(); postBrowse(); }
    const kind = !cur && cudaOnly(browseArch()) ? "cuda-only"
      : !available() ? "noviewer"
      : frameState === "old" || frameState === "down" || frameState === "slow" ? (cur || browse ? frameState : "start")
      : !cur && !browse ? "start" : null;
    if (frame) frame.hidden = kind === "noviewer" || kind === "old" || kind === "down" || (!cur && !browse);
    // a slow frame keeps loading under the words, laid out (display: none would load it at no size)
    if (frame) frame.classList.toggle("atl-waiting", kind === "slow");
    // with no viewer there is nothing to pin, follow, reset or apply (atlaspane.css)
    pane.classList.toggle("atl-noviewer", kind === "noviewer");
    // the every-instruction page: nothing opened to reset or apply (atlaspane.css)
    pane.classList.toggle("atl-browse", !kind && !cur);
    window.KElapsed?.loading(pane, frameState === "loading", "Opening Atlas");
    if (!kind) { if (emptyEl) { emptyEl.remove(); emptyEl = null; } return; }
    if (!emptyEl) { emptyEl = document.createElement("div"); emptyEl.className = "atl-overlay"; body.appendChild(emptyEl); }
    const html = emptyHtml(kind);
    if (emptyEl.dataset.kind !== kind || emptyEl.dataset.html !== html) {
      emptyEl.innerHTML = html; emptyEl.dataset.kind = kind; emptyEl.dataset.html = html;
    }
  }
  function lintHtml() {
    const L = cur && cur.lint;
    if (!L) return "";
    if (L.off) return `<span class="atl-lint atl-l-off" title="${esc("lint unavailable: " + L.off)}">lint unavailable</span>`;
    if (L.busy) return `<span class="atl-lint atl-l-busy">${KElapsed.wait("checking…", L.startedAt)}</span>`;
    if (L.ok) return `<span class="atl-lint atl-l-ok" title="${esc("the assembler reads it as: " + (L.canonical || ""))}" data-tip="info">assembles ✓${L.canonical && norm(L.canonical) !== norm(L.text) ? " · " + esc(L.canonical) : ""}</span>`;
    return `<span class="atl-lint atl-l-bad" title="${esc(L.error || "")}" data-tip="info">✗ ${esc(L.error || "does not assemble")}</span>`;
  }
  function applyWhyNot(m, cannot, vm, typing) {
    const done = m.kind === "row" && cur.applied && cur.applied === norm(m.now);
    return cur.lineGone ? "The line changed since you opened it: Reopen reads it first"
      : cur.stale ? (m.kind === "line" ? "The source moved on: this line belongs to another file or kernel"
        : "The listing moved on: this row belongs to the previous kernel or function")
      : typing ? ""
      : done ? "This line is in the SASS editor's draft at this row"
      : cannot ? cannot
      : m.resetting ? "Reset is waiting for the atlas to show your line again: Copy still takes the line shown"
      : m.notReady ? verdictTip(vm)
      : !m.apply.on ? `This is the ${m.kind === "line" ? "line" : "row"} as written: pick a modifier, operand or form in the atlas first`
      : "";
  }
  function cannotWords(m) {
    if (m.composable) return "";
    const res = reading(), st = cur.state;
    const what = m.kind === "line" ? "line" : "row", tgt = res && res.target;
    const away = st && (st.arch && st.arch !== cur.req.arch
      ? `The atlas is on ${st.arch}, this ${what} on ${cur.req.arch}: Reset takes it back.`
      : !st.op && tgt && tgt.op
        ? `The atlas shows every ${cur.req.arch} instruction, not this ${what}'s ${tgt.op}: Reset takes it back.`
      : st.op && tgt && tgt.op && st.op !== tgt.op
        ? `The atlas shows ${st.op}, not this ${what}'s ${tgt.op}: Reset takes it back.` : "");
    const overtaken = st && st.changed && st.line == null && !cur.shown;
    return away || (overtaken
      ? `You moved in the atlas while this ${what} was read: Reset opens it.`
      : "The atlas cannot write this form with your operands.");
  }
  // For a frame that draws the buttons beside its own reset (atlas-embed@1 acts): the same buttons and tips, less
  // Reset and the was/now/verdict the frame's banner shows.
  function frameActsModel(m) {
    if (m.mode === "empty" || !available()) return { acts: [], status: [] };
    const st = cur.state, L = cur.lint, acts = [], status = [];
    const acting = autoApplyActing(m);
    if (acting === true) acts.push({act:"undo", label:"Undo", on:canAutoUndo() && !frameEditing, title:"Undo the last Atlas edit in Source"});
    const cannot = cannotWords(m);
    const vm = verdictModel(m, st, !!(cur.checkWait && cur.checkWait.over));
    const where = originLabel(cur.req.origin);
    const block = m.line ? ` (this row comes from the __sass__ block at line ${m.line.block}: Apply to row edits this build only; ` +
      `Apply to line on line ${m.line.block} keeps the change)` : "";
    if (st && (!m.composable || cur.resetWait || cur.resetLate)) {
      if (cannot) status.push({ text: cannot, kind: "muted" });
    }
    if (cur.resetLate) status.push({ text: RESET_LATE_WORDS, kind: "muted" });
    if (cur.lineGone) {
      acts.push({ act: "reopen", label: "Reopen", on: true, primary: true, title: `Read ${where} as it is now` });
      status.push({ text: `The line changed since you opened it: Reopen reads ${where} as it is now.`, kind: "bad" });
    }
    if (m.line)
      acts.push({ act: "line", label: m.line.label, on: true,
        title: "The __sass__ source line this row came from, in the atlas" + (cur.moved ? ", with your picks" : "") + block });
    acts.push({ act: "copy", label: "Copy", on: true, title: `Copy the ${m.mode === "changed" ? "new line" : "line"} as text` });
    if (vm && vm.v === "late") status.push({ text: WAIT_WORDS, kind: "muted" });
    const judged = !!(st && st.check && st.check.verdict === "assembles");
    if (L && !L.off && m.mode === "changed" && !m.notReady) {
      const other = L.ok && L.canonical && norm(L.canonical) !== norm(L.text);
      if (L.busy) { if (!judged) status.push(KElapsed.status("lint: checking…", L.startedAt)); }
      else if (L.ok) { if (!judged || other) status.push({ text: "lint: assembles ✓" + (other ? " · " + L.canonical : ""),
        kind: "ok", title: "the assembler reads it as: " + (L.canonical || "") }); }
      else status.push({ text: "lint: ✗ " + (L.error || "does not assemble"), kind: "bad" });
    }
    const msg = cur.err ? { text: "atlas: " + cur.err, kind: "bad" } : cur.msg;
    if (msg) status.push({ text: msg.text, kind: msg.kind || "", startedAt: msg.startedAt, timeOrigin: performance.timeOrigin });
    return { acts, status, autoApply:{on:autoApplyOn, enabled:false, acting} };
  }
  function postActs(model) {
    const key = JSON.stringify(model);
    if (sentActs && sentActs.key === key) return;
    if (post({ type: "acts", ...model })) sentActs = { key, acts: model.acts };
  }
  function paintBar() {
    if (frameActs && frameState === "ready") {
      bar.hidden = true; bar.innerHTML = "";
      postActs(frameActsModel(barModel(cur)));
      return;
    }
    if (barHeld) { barDirty = true; return; }
    const m = barModel(cur);
    bar.hidden = m.mode === "empty" || !available() || frameWaiting();
    if (bar.hidden) { bar.innerHTML = ""; return; }
    const res = reading(), st = cur.state;
    const parts = [];
    // Only for a viewer too old for the bridge; a live atlas shows its own reading.
    const t = frameState === "old" && res && tierOf(res.confidence);
    const alts = alternativesOf(res);
    const base = currentBase();
    const formNote = res && res.target && cur.req.context === "inline" && res.target.form_from !== "bytes"
      ? "the form may change once built" : "";
    if (t && (res.confidence !== "exact" || formNote)) {
      // an exact reading shows only the form note
      const inexact = res.confidence !== "exact";
      parts.push(`<div class="atl-read">` + (inexact ? tierChip(res) +
        `<span class="atl-differs">${esc(differsText(res, 2) || t.tip)}</span>` : "") +
        (inexact && alts.length ? `<span class="atl-also">also ${alts.map(a => {
          const href = IsaLinks.atlasHref(base, a.route, { from: location.href });
          return href ? `<a class="atl-alt" href="${esc(href)}" target="_blank" rel="noopener" title="In the SASS ISA Viewer's atlas (new tab)">${esc(a.head)}</a>` : "";
        }).join("")}</span>` : "") +
        (formNote ? `<span class="atl-formnote">${esc(formNote)}</span>` : "") + `</div>`);
    }
    const where = esc(originLabel(cur.req.origin));
    const cannot = cannotWords(m);
    if (m.line)
      parts.push(`<div class="atl-block atl-muted">This row comes from the <code>__sass__</code> block at line ${m.line.block}. ` +
                 `Apply to row edits this build only; Apply to line on line ${m.line.block} keeps the change.</div>`);
    if (cur.resetLate) parts.push(`<div class="atl-block atl-muted atl-reset-late">${esc(RESET_LATE_WORDS)}</div>`);
    if (cur.lineGone)
      parts.push(`<div class="atl-block atl-gone">The line changed since you opened it: Reopen reads ${
        esc(originLabel(cur.req.origin))} as it is now.</div>`);
    const vm = verdictModel(m, st, !!(cur.checkWait && cur.checkWait.over));
    if (m.mode === "changed") {
      parts.push(`<div class="atl-lines">` +
        `<div class="atl-ln atl-was"><span class="atl-k">was</span><code title="${esc(m.was)}">${esc(m.was)}</code></div>` +
        `<div class="atl-ln atl-now"><span class="atl-k">now</span><code>${esc(m.now)}</code>${
          m.notReady ? "" : lintHtml()}${
          vm && vm.v === "pending" ? `<span class="atl-verdict atl-v-pending">${KElapsed.wait(esc(vm.label), cur.checkStartedAt ?? cur.startedAt)}</span>` : ""}</div>` +
        checkHtml(vm) + notesHtml(st, vm && vm.v === "unfinished" && !!vm.why, vm && vm.dropped) + `</div>`);
    } else {
      parts.push(`<div class="atl-lines"><div class="atl-ln atl-same">` +
        `<span class="atl-muted">${cannot ? esc(cannot)
          : st && cur.lineGone ? ""
          : st ? `As written: pick in the atlas to change it.`
          : frameState === "old" ? "An older viewer cannot write a new line here."
          : frameState === "down" ? "The atlas did not load: the pane above says why."
          : cur.err ? "" : KElapsed.wait("Opening " + esc(where) + "…", cur.startedAt)}</span></div>` +
        notesHtml(st) + `</div>`);
    }
    const acts = [];
    if (cur.lineGone)
      acts.push(`<button type="button" class="atl-btn atl-primary" data-act="reopen">Reopen</button>`);
    if (m.line)
      acts.push(`<button type="button" class="atl-btn" data-act="line" title="${esc(
        "The __sass__ source line this row came from, in the atlas" +
        (cur.moved ? ", with your picks" : ""))}" data-tip="help">${
        esc(m.line.label)}</button>`);
    acts.push(`<button type="button" class="atl-btn" data-act="copy" title="Copy the ${m.mode === "changed" ? "new line" : "line"} as text" data-tip="help">Copy</button>`);
    parts.push(`<div class="atl-acts">${acts.join("")}</div>`);
    const msg = cur.err ? { text: "atlas: " + cur.err, kind: "bad" } : cur.msg;
    parts.push(`<div class="atl-msg${msg && msg.kind ? " atl-m-" + msg.kind : ""}" role="status" aria-live="polite">${msg ? (msg.kind === "busy" ? KElapsed.wait(esc(msg.text), msg.startedAt) : esc(msg.text)) : ""}</div>`);
    bar.innerHTML = parts.join("");
    if (vm) requestAnimationFrame(tipIfCut);
  }
  // The reason may run long: two lines, and the whole text as a tip only when cut.
  function checkHtml(vm) {
    if (!vm) return "";
    let out = "";
    if (vm.v !== "pending" && vm.v !== "dropped") {
      const also = vm.also ? ` · <span class="atl-vx atl-v-${vm.also.v}">${vm.also.v === "pending" ? KElapsed.wait(esc(vm.also.text), cur.checkStartedAt ?? cur.startedAt) : esc(vm.also.text)}</span>` : "";
      const why = vm.why ? (vm.v === "unfinished" ? " · " : ": ") + `<span class="atl-vw">${esc(vm.why)}</span>` : "";
      out += `<div class="atl-check atl-v-${vm.v}"><span class="atl-vl">${esc(vm.label)}</span>${also}${why}</div>`;
    }
    if (vm.dropped && vm.dropped.length)
      out += `<div class="atl-drop atl-v-${vm.v}">dropped ${vm.dropped.map(d => `<span class="atl-vd"${
        d.why ? ` title="${esc(d.why)}" data-tip="info"` : ""}>${esc(d.label)}</span>`).join(", ")}</div>`;
    return out;
  }
  function tipIfCut() {
    const el = bar.querySelector(".atl-check");
    if (!el) return;
    const text = el.textContent, has = el.getAttribute("title") || el.getAttribute("data-kstip");
    if (el.scrollHeight > el.clientHeight + 1) {
      if (has !== text) { el.title = text; el.dataset.tip = "info"; }
    } else if (has) {
      el.removeAttribute("title"); el.removeAttribute("data-kstip"); el.removeAttribute("data-tip");
    }
  }
  if (typeof ResizeObserver === "function") new ResizeObserver(() => tipIfCut()).observe(bar);
  function notesHtml(st, skipAsked, shown) {
    if (!st) return "";
    const key = (d) => (d.slot || "") + "\u0001" + d.text;
    const named = new Set((shown || []).map(key));
    const notes = [].concat(st.notes || [],
      (st.filled || []).filter(f => !(skipAsked && f.placeholder))
        .map(f => (f.slot ? f.slot + " " : "") + (f.text ? f.text + ": " : "") + (f.why || "filled")),
      (st.dropped || []).filter(d => !named.has(key(d))).map(d => (d.text ? d.text + ": " : "") + (d.why || "dropped")));
    return notes.length ? `<div class="atl-notes">${notes.map(n => `<span>${esc(n)}</span>`).join("")}</div>` : "";
  }
  bar.addEventListener("click", async (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled) return;
    const act = b.dataset.act;
    if (act === "apply" && applying) return;
    if (act === "apply") applying = true;
    try { await barAct(act); } finally { if (act === "apply") applying = false; }
  });
  let applying = false;
  async function barAct(act) {
    if (act === "apply" || act === "copy") {
      const mine = cur, r = await syncFrame();
      if (cur !== mine) return;
      if (r.open) { note(OPEN_WORDS, "bad"); return; }
      if (r.late) { note("The atlas has not answered yet: try again.", "bad"); return; }
    }
    if (act === "undo") { await undoAuto(); return; }
    if (act === "apply") {
      const want = norm(barModel(cur).now);
      if (barModel(cur).pending) {
        const mine = cur;
        note("Waiting for the atlas to check your edit…", "busy");
        await checkSettled(mine, CHECK_SETTLE_MS, want);
        if (cur !== mine) return;
      }
      const m = barModel(cur);
      if (norm(m.now) !== want) { note("The line changed while Apply waited: press Apply again for the new one.", "bad"); paint(); return; }
      const why = applyWhyNot(m, !m.composable ? "The atlas cannot write this form with your operands." : "", verdictModel(m, cur.state, !!(cur.checkWait && cur.checkWait.over)), false);
      if (why) { note(why, "bad"); paint(); return; }
      if (m.kind === "row") await applyRow(); else replaceLine();
    }
    else if (act === "reopen") reopenLine();
    else if (act === "line") { const l = barModel(cur).line; if (l) openBlockLine(l.block); }
    else if (act === "reset") resetPicks();
    else if (act === "copy") copyNow();
  }
  body.addEventListener("click", (e) => {
    const b = e.target.closest("[data-act]");
    if (b && b.dataset.act === "settings" && window.KSettingsDialog)
      KSettingsDialog.open("sass", { focus: "links.isaBase" });
    else if (b && b.dataset.act === "retry") retryFrame();
    else if (b && b.dataset.act === "look") { const look = window.PanesSass?.lookForIsaViewer?.(); paint(); look?.then(paint); }
  });
  // the head's Change (paintSource) sits outside the body
  $("atlSrc").addEventListener("click", (e) => {
    if (e.target.closest("[data-act=settings]") && window.KSettingsDialog) KSettingsDialog.open("sass", { focus: "links.isaBase" });
  });

  // Escape while the frame holds a refused operand field never reaches the frame, so forward it.
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !frameEditing || frameState !== "ready" || e.defaultPrevented) return;
    const t = e.target;
    if (t && t.closest && t.closest("dialog, .monaco-editor")) return;
    post({ type: "escape" });
  });
  // Alt+I outside the code editors; inside the source editor its own action answers.
  document.addEventListener("keydown", (e) => {
    if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.code !== "KeyI") return;
    const t = e.target;
    if (t && t.closest && t.closest(".monaco-editor, input, textarea, select, [contenteditable]")) return;
    e.preventDefault();
    if (openPinnedRow() || openCursorLine()) return;
    if (!available()) { showEmpty(); return; }
    flashNote("Alt+I opens the ISA Atlas: select a SASS row, or put the source cursor on an inline SASS line.");
  });
  function showEmpty() { Panes.setPaneVisible("atlas", true); paint(); }
  let noteEl = null, noteT = null;
  function flashNote(text) {
    if (!noteEl) {
      noteEl = document.createElement("div");
      noteEl.className = "atl-toast"; noteEl.setAttribute("role", "status"); noteEl.setAttribute("aria-live", "polite");
      document.body.appendChild(noteEl);
    }
    noteEl.textContent = text; noteEl.classList.add("on");
    clearTimeout(noteT); noteT = setTimeout(() => noteEl.classList.remove("on"), 2600);
  }

  paint();
  window.AtlasPane = Object.assign({
    available, open, openFromOpcode, openPinnedRow, openCursorLine, why, resolve, peek, resolveGone, sourceChanged,
    follow: (req) => open(req, { follow: true }),
    following: () => following(),
    clickOpen,
    toast: (text) => flashNote(text), showEmpty,
    isVisible: paneVisible,
    // tests only: the dormant writer on or off (tests/atlas_hidden_path.py)
    _autoApply: (on) => { autoApplyOn = !!on; paint(); },
    _state: () => ({ frame: frameState, origin: frameOrigin, src: frame ? frame.dataset.src : null,
                     showPending: !!showTimer, sync: frameSync, editing: frameEditing, acts: frameActs,
                     sentActs: sentActs ? JSON.parse(sentActs.key) : null,
                     cur: cur ? { req: cur.req, state: cur.state, hold: !!cur.hold, moved: !!cur.moved,
                                  autoChecking: !!cur.autoChecking, autoDeclined: !!cur.autoDeclined,
                                  resolved: !!cur.resolved, own: !!cur.own, lineGone: !!cur.lineGone,
                                  lint: cur.lint, msg: cur.msg, err: cur.err } : null }),
    _frame: () => frame,
  }, PURE);
})();
